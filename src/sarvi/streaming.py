"""O(N)-memory 2-pass block-streaming SARVI calculation for CPU (NumPy) and CUDA (PyTorch).

This module evaluates all N * (N - 1) // 2 unordered molecular pairs without ever
materializing an O(N^2) pair array in RAM or VRAM. A compact (< 150 KB) pair-density
summary is attached to the returned :class:`SARVIResult` so ``result.plot()`` can
render all 3 manuscript-style panels directly.
"""

from __future__ import annotations

import numpy as np

from .core import (
    Profile,
    SARVIResult,
    UndefinedProfileError,
    _classification_positions,
    _is_missing_scalar,
    _nan_profile_result,
    _resolve_reducer,
    _validate_density_options,
    _validate_errors,
    _validate_int_param,
    score_profiles,
)

_EPSILON = 1e-12
_BINARY_F32_MAX_DIM = 16_000_000
_MAX_ORDINAL_MATRIX_LEVELS = 50
_DEFAULT_REG_HEX_GRIDSIZE = 80
_DEFAULT_ORD_HEX_GRIDSIZE = 35


def _resolve_float_dtype(dtype) -> np.dtype:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def _hex_grid_bounds(gridsize: int) -> tuple[float, int, int, int, int]:
    """Return ``(radius, q_off, r_off, q_span, r_span)`` bounding x, y in [0, 1]."""
    radius = 1.0 / (np.sqrt(3.0) * float(gridsize))
    q_min = int(np.floor(-float(gridsize) / np.sqrt(3.0))) - 2
    q_max = int(np.ceil(float(gridsize))) + 2
    r_min = -2
    r_max = int(np.ceil(float(gridsize) * 2.0 / np.sqrt(3.0))) + 2
    return radius, -q_min, -r_min, q_max - q_min + 1, r_max - r_min + 1


def _build_hex_cache(
    hex_counts: np.ndarray,
    *,
    radius: float,
    q_off: int,
    r_off: int,
    r_span: int,
    y_min: float,
    y_max: float,
    total_pairs: int,
) -> dict:
    nz = np.nonzero(hex_counts)[0]
    counts = hex_counts[nz]
    qi = nz // r_span
    ri = nz % r_span
    qv = (qi - q_off).astype(np.float64)
    rv = (ri - r_off).astype(np.float64)
    span = y_max - y_min
    hex_x = np.clip(radius * np.sqrt(3.0) * (qv + rv / 2.0), 0.0, 1.0)
    hex_y = np.full_like(rv, y_min) if span <= 0.0 else np.clip(y_min + radius * 1.5 * rv * span, y_min, y_max)
    log10_counts = np.log10(counts.astype(np.float64))
    return {
        "kind": "hexbin",
        "hex_x": hex_x,
        "hex_y": hex_y,
        "log10_counts": log10_counts,
        "total_pairs": int(total_pairs),
    }


def _hist_quantiles(
    hist_2d: np.ndarray,
    *,
    y_min: float,
    y_max: float,
    probs: tuple[float, ...],
) -> np.ndarray:
    """Exact 0-indexed linear quantile interpolation from per-bin delta histograms."""
    n_seg, n_dbins = hist_2d.shape
    out = np.full((len(probs), n_seg), np.nan, dtype=np.float64)
    span = y_max - y_min
    width = span / float(n_dbins) if span > 0.0 else 0.0
    for idx in range(n_seg):
        row = hist_2d[idx]
        total = int(row.sum())
        if total == 0:
            continue
        if span <= 0.0:
            out[:, idx] = y_min
            continue
        cum = np.cumsum(row)
        for p_idx, p in enumerate(probs):
            pos = p * float(total - 1)
            lo = int(np.floor(pos))
            hi = int(np.ceil(pos))
            b_lo = int(np.searchsorted(cum, lo + 1, side="left"))
            if b_lo >= n_dbins:
                b_lo = n_dbins - 1
            v_lo = y_min + (b_lo + 0.5) * width
            if hi == lo:
                out[p_idx, idx] = v_lo
            else:
                b_hi = int(np.searchsorted(cum, hi + 1, side="left"))
                if b_hi >= n_dbins:
                    b_hi = n_dbins - 1
                v_hi = y_min + (b_hi + 0.5) * width
                out[p_idx, idx] = v_lo + (pos - lo) * (v_hi - v_lo)
    return out


def _build_rank_lut(sim_hist: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build tie-preserving equal-count rank bins from the fine similarity histogram."""
    cum = np.cumsum(sim_hist)
    n_pairs = int(cum[-1])
    n_slots = len(sim_hist)
    targets = np.linspace(0, n_pairs, n_bins + 1, dtype=np.int64)[1:-1]

    cut_slots: list[int] = []
    prev_slot = -1
    for target in targets:
        slot = int(np.searchsorted(cum, target, side="left"))
        if slot >= n_slots:
            slot = n_slots - 1
        if slot > prev_slot:
            cut_slots.append(slot)
            prev_slot = slot
    if not cut_slots or cut_slots[-1] != n_slots - 1:
        cut_slots.append(n_slots - 1)

    n_p = len(cut_slots)
    slot_to_pbin = np.empty(n_slots, dtype=np.int64)
    p_counts = np.empty(n_p, dtype=np.int64)
    start_slot = 0
    for b, end_slot in enumerate(cut_slots):
        slot_to_pbin[start_slot : end_slot + 1] = b
        prev_c = int(cum[start_slot - 1]) if start_slot > 0 else 0
        p_counts[b] = int(cum[end_slot]) - prev_c
        start_slot = end_slot + 1

    cum_hi = np.cumsum(p_counts)
    cum_lo = cum_hi - p_counts
    p_x = (cum_lo / float(n_pairs) + cum_hi / float(n_pairs)) / 2.0
    return slot_to_pbin, p_x, p_counts


def _prepare_features(features, similarity: str, *, sigma, ddof: int) -> tuple[np.ndarray, float, bool]:
    arr = np.asarray(features, dtype=np.float64)
    if similarity == "tanimoto":
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise ValueError("features must be a 2D array of shape (N, D) with N >= 2 and D >= 1")
        if not np.isfinite(arr).all():
            raise ValueError("features must be finite")
        is_binary = arr.shape[1] <= _BINARY_F32_MAX_DIM and bool(((arr == 0.0) | (arr == 1.0)).all())
        return arr, 0.0, is_binary

    if similarity == "gaussian":
        if arr.ndim == 1:
            arr_2d = arr[:, None]
        elif arr.ndim == 2:
            arr_2d = arr
        else:
            raise ValueError("features must be 1D (N,) or 2D (N, m) for similarity='gaussian'")
        n, m = arr_2d.shape
        if n < 2 or m < 1:
            raise ValueError("features must contain at least 2 samples and 1 column")
        if not np.isfinite(arr_2d).all():
            raise ValueError("features must be finite")
        if sigma is None:
            if n <= ddof:
                raise ValueError(f"cannot compute standard deviation with N={n} and ddof={ddof}")
            scale = np.std(arr_2d, axis=0, ddof=ddof)
        else:
            scale_arr = np.asarray(sigma, dtype=np.float64)
            if scale_arr.ndim == 0:
                scale = np.full(m, float(scale_arr), dtype=np.float64)
            elif scale_arr.ndim == 1 and len(scale_arr) == m:
                scale = scale_arr
            else:
                raise ValueError(f"sigma must be a positive scalar or 1D array of length {m}")
        if not np.isfinite(scale).all() or np.any(scale <= _EPSILON):
            raise ValueError("property standard deviation / sigma must be finite and strictly positive")
        z = (arr_2d - np.mean(arr_2d, axis=0)) / scale
        return z, 1.0 / (2.0 * m), False

    raise ValueError("similarity must be 'tanimoto' or 'gaussian'")


def _stream_cpu(
    x_f64: np.ndarray,
    y_work: np.ndarray,
    *,
    similarity: str,
    inv_denom: float,
    task: str,
    class_values_used: bool,
    is_ordinal: bool,
    ord_levels: np.ndarray | None,
    use_mean: bool,
    need_hist_2d: bool,
    n_bins: int,
    exponent: float | None,
    use_density: bool,
    block_size: int,
    sim_hist_bins: int,
    delta_hist_bins: int,
    hex_gridsize: int,
    store_density: bool,
    zero_sim: float,
    compute_dtype: np.dtype,
    y_min: float,
    y_max: float,
) -> tuple[Profile, Profile, float, dict | None]:
    n = x_f64.shape[0]
    n_pairs = n * (n - 1) // 2
    x = np.ascontiguousarray(x_f64, dtype=compute_dtype)
    norms = np.einsum("ij,ij->i", x, x)
    raw_edges = np.linspace(0.0, 1.0, n_bins + 1)
    inner_edges = raw_edges[1:-1]
    n_slots = sim_hist_bins + 2
    d_span = y_max - y_min

    track_ord_matrix = bool(store_density and is_ordinal and ord_levels is not None and 2 <= len(ord_levels) <= _MAX_ORDINAL_MATRIX_LEVELS)
    track_hex = bool(store_density and (task == "regression" or (is_ordinal and not track_ord_matrix)))
    ord_midpoints = None if not track_ord_matrix else (ord_levels[:-1] + ord_levels[1:]) / 2.0  # type: ignore[index]

    radius, q_off, r_off, q_span, r_span = _hex_grid_bounds(hex_gridsize)
    hex_counts = np.zeros(q_span * r_span, dtype=np.int64) if track_hex else None
    ord_counts = np.zeros(len(ord_levels) * n_bins, dtype=np.int64) if track_ord_matrix else None  # type: ignore[arg-type]

    sim_hist = np.zeros(n_slots, dtype=np.int64)
    raw_counts = np.zeros(n_bins, dtype=np.int64)
    raw_sum = np.zeros(n_bins, dtype=np.float64) if use_mean else None
    raw_2d = np.zeros(n_bins * delta_hist_bins, dtype=np.int64) if need_hist_2d else None
    sum_s_gamma = 0.0
    power = None if (not use_density or exponent is None) else (int(exponent) if float(exponent).is_integer() else float(exponent))

    tri_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _tile_pairs(i0: int, i1: int, j0: int, j1: int) -> tuple[np.ndarray, np.ndarray]:
        if similarity == "tanimoto":
            dots = x[i0:i1] @ x[j0:j1].T
            denom = norms[i0:i1, None] + norms[None, j0:j1] - dots
            with np.errstate(divide="ignore", invalid="ignore"):
                sim_m = np.where(denom <= _EPSILON, zero_sim, dots / denom)
            sim_m = np.clip(sim_m, 0.0, 1.0)
        else:
            sq = norms[i0:i1, None] + norms[None, j0:j1] - 2.0 * (x[i0:i1] @ x[j0:j1].T)
            np.maximum(sq, 0.0, out=sq)
            sim_m = np.exp(-sq * inv_denom)

        if task == "classification" and not class_values_used:
            del_m = (y_work[i0:i1, None] != y_work[None, j0:j1]).astype(np.float64)
        else:
            del_m = np.abs(y_work[i0:i1, None] - y_work[None, j0:j1])

        if i0 == j0:
            bi = i1 - i0
            if bi not in tri_cache:
                tri_cache[bi] = np.triu_indices(bi, k=1)
            r_idx, c_idx = tri_cache[bi]
            return sim_m[r_idx, c_idx], del_m[r_idx, c_idx]
        return sim_m.ravel(), del_m.ravel()

    def _sim_slots(s: np.ndarray) -> np.ndarray:
        s_f = s.astype(np.float64, copy=False)
        slot = np.clip(np.floor(s_f * sim_hist_bins).astype(np.int64) + 1, 1, sim_hist_bins)
        slot[s_f <= 0.0] = 0
        slot[s_f >= 1.0] = sim_hist_bins + 1
        return slot

    def _delta_bins(d: np.ndarray) -> np.ndarray:
        if d_span <= 0.0:
            return np.zeros(len(d), dtype=np.int64)
        return np.clip(np.floor(((d - y_min) / d_span) * delta_hist_bins).astype(np.int64), 0, delta_hist_bins - 1)

    # Pass 1
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            if i0 == j0 and i1 - i0 < 2:
                continue
            s, d = _tile_pairs(i0, i1, j0, j1)
            if power is not None:
                sum_s_gamma += float(np.sum(s.astype(np.float64) ** power))

            slots = _sim_slots(s)
            sim_hist += np.bincount(slots, minlength=n_slots)

            rb = np.searchsorted(inner_edges, s, side="right")
            raw_counts += np.bincount(rb, minlength=n_bins)
            if raw_sum is not None:
                raw_sum += np.bincount(rb, weights=d, minlength=n_bins)
            if raw_2d is not None:
                db = _delta_bins(d)
                raw_2d += np.bincount(rb * delta_hist_bins + db, minlength=n_bins * delta_hist_bins)

            if hex_counts is not None:
                s_f = s.astype(np.float64, copy=False)
                y_norm = np.zeros_like(d) if d_span <= 0.0 else (d - y_min) / d_span
                qf = ((np.sqrt(3.0) / 3.0) * s_f - (1.0 / 3.0) * y_norm) / radius
                rf = ((2.0 / 3.0) * y_norm) / radius
                yf = -qf - rf
                rx, ry, rz = np.round(qf), np.round(yf), np.round(rf)
                xd, yd, zd = np.abs(rx - qf), np.abs(ry - yf), np.abs(rz - rf)
                xm = (xd > yd) & (xd > zd)
                ym = ~xm & (yd > zd)
                zm = ~(xm | ym)
                rx[xm] = -ry[xm] - rz[xm]
                ry[ym] = -rx[ym] - rz[ym]
                rz[zm] = -rx[zm] - ry[zm]
                qi = np.clip(rx.astype(np.int64) + q_off, 0, q_span - 1)
                ri = np.clip(rz.astype(np.int64) + r_off, 0, r_span - 1)
                hex_counts += np.bincount(qi * r_span + ri, minlength=q_span * r_span)

            if ord_counts is not None and ord_midpoints is not None:
                lv_idx = np.searchsorted(ord_midpoints, d, side="right")
                ord_counts += np.bincount(lv_idx * n_bins + rb, minlength=len(ord_levels) * n_bins)  # type: ignore[arg-type]

    density = 1.0 if power is None else (1.0 - sum_s_gamma / float(n_pairs))
    slot_to_pbin, p_x, p_counts = _build_rank_lut(sim_hist, n_bins)
    n_p = len(p_x)

    p_sum = np.zeros(n_p, dtype=np.float64) if use_mean else None
    p_2d = np.zeros(n_p * delta_hist_bins, dtype=np.int64) if need_hist_2d else None

    # Pass 2
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        for j0 in range(i0, n, block_size):
            j1 = min(j0 + block_size, n)
            if i0 == j0 and i1 - i0 < 2:
                continue
            s, d = _tile_pairs(i0, i1, j0, j1)
            pb = slot_to_pbin[_sim_slots(s)]
            if p_sum is not None:
                p_sum += np.bincount(pb, weights=d, minlength=n_p)
            if p_2d is not None:
                db = _delta_bins(d)
                p_2d += np.bincount(pb * delta_hist_bins + db, minlength=n_p * delta_hist_bins)

    probs = (0.10, 0.25, 0.50, 0.75, 0.90)
    raw_q = None if raw_2d is None else _hist_quantiles(raw_2d.reshape(n_bins, delta_hist_bins), y_min=y_min, y_max=y_max, probs=probs)
    p_q = None if p_2d is None else _hist_quantiles(p_2d.reshape(n_p, delta_hist_bins), y_min=y_min, y_max=y_max, probs=probs)

    if use_mean:
        assert raw_sum is not None and p_sum is not None
        raw_center = np.full(n_bins, np.nan, dtype=np.float64)
        occ_r = raw_counts > 0
        raw_center[occ_r] = raw_sum[occ_r] / raw_counts[occ_r]
        p_center = np.full(n_p, np.nan, dtype=np.float64)
        occ_p = p_counts > 0
        p_center[occ_p] = p_sum[occ_p] / p_counts[occ_p]
    else:
        assert raw_q is not None and p_q is not None
        raw_center = raw_q[2]
        p_center = p_q[2]

    raw_profile = Profile(
        (raw_edges[:-1] + raw_edges[1:]) / 2.0,
        raw_center,
        raw_counts,
        q10=None if raw_q is None else raw_q[0],
        q25=None if raw_q is None else raw_q[1],
        q75=None if raw_q is None else raw_q[3],
        q90=None if raw_q is None else raw_q[4],
    )
    pct_profile = Profile(
        p_x,
        p_center,
        p_counts,
        q10=None if p_q is None else p_q[0],
        q25=None if p_q is None else p_q[1],
        q75=None if p_q is None else p_q[3],
        q90=None if p_q is None else p_q[4],
    )

    density_cache: dict | None = None
    if store_density:
        if hex_counts is not None:
            density_cache = _build_hex_cache(
                hex_counts,
                radius=radius,
                q_off=q_off,
                r_off=r_off,
                r_span=r_span,
                y_min=y_min,
                y_max=y_max,
                total_pairs=n_pairs,
            )
        elif ord_counts is not None and ord_levels is not None:
            density_cache = {
                "kind": "ordinal",
                "levels": ord_levels.copy(),
                "edges": raw_edges.copy(),
                "counts": ord_counts.reshape(len(ord_levels), n_bins),
            }
        else:
            density_cache = {"kind": "binary"}

    return raw_profile, pct_profile, density, density_cache


def _stream_gpu(
    x_f64: np.ndarray,
    y_work: np.ndarray,
    *,
    similarity: str,
    inv_denom: float,
    is_binary: bool,
    task: str,
    class_values_used: bool,
    is_ordinal: bool,
    ord_levels: np.ndarray | None,
    use_mean: bool,
    need_hist_2d: bool,
    n_bins: int,
    exponent: float | None,
    use_density: bool,
    block_size: int,
    sim_hist_bins: int,
    delta_hist_bins: int,
    hex_gridsize: int,
    store_density: bool,
    zero_sim: float,
    compute_dtype: np.dtype,
    y_min: float,
    y_max: float,
    device: str,
) -> tuple[Profile, Profile, float, dict | None]:
    import torch

    from ._gpu import _float32_edges_ge_float64, _no_tf32

    n = x_f64.shape[0]
    n_pairs = n * (n - 1) // 2
    raw_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_slots = sim_hist_bins + 2
    d_span = y_max - y_min
    want_f64 = compute_dtype == np.dtype(np.float64)

    track_ord_matrix = bool(store_density and is_ordinal and ord_levels is not None and 2 <= len(ord_levels) <= _MAX_ORDINAL_MATRIX_LEVELS)
    track_hex = bool(store_density and (task == "regression" or (is_ordinal and not track_ord_matrix)))
    radius, q_off, r_off, q_span, r_span = _hex_grid_bounds(hex_gridsize)
    power = None if (not use_density or exponent is None) else (int(exponent) if float(exponent).is_integer() else float(exponent))

    def _run() -> tuple[Profile, Profile, float, dict | None]:
        dev = torch.device(device)
        x_dt = torch.float32 if ((similarity == "tanimoto" and is_binary) or not want_f64) else torch.float64
        x_np = np.ascontiguousarray(x_f64, dtype=np.float32 if x_dt is torch.float32 else np.float64)
        x = torch.from_numpy(x_np).to(dev)
        if similarity == "tanimoto" and is_binary:
            norms = torch.sum(x, dim=1)
        else:
            norms = torch.sum(x * x, dim=1)
        norms_f64 = norms.to(torch.float64) if (similarity == "tanimoto" and is_binary and want_f64) else norms

        if task == "classification" and not class_values_used:
            y_t = torch.from_numpy(np.ascontiguousarray(y_work, dtype=np.int64)).to(dev)
        else:
            y_t = torch.from_numpy(np.ascontiguousarray(y_work, dtype=np.float64)).to(dev)

        if x_dt is torch.float32 and not (similarity == "tanimoto" and is_binary and want_f64):
            inner_edges_t = torch.from_numpy(_float32_edges_ge_float64(raw_edges[1:-1])).to(dev)
        else:
            inner_edges_t = torch.from_numpy(raw_edges[1:-1]).to(device=dev, dtype=torch.float64)

        sim_hist = torch.zeros(n_slots, dtype=torch.int64, device=dev)
        raw_counts = torch.zeros(n_bins, dtype=torch.int64, device=dev)
        raw_sum = torch.zeros(n_bins, dtype=torch.float64, device=dev) if use_mean else None
        raw_2d = torch.zeros(n_bins * delta_hist_bins, dtype=torch.int64, device=dev) if need_hist_2d else None
        hex_counts = torch.zeros(q_span * r_span, dtype=torch.int64, device=dev) if track_hex else None
        ord_counts = torch.zeros(len(ord_levels) * n_bins, dtype=torch.int64, device=dev) if track_ord_matrix else None  # type: ignore[arg-type]
        ord_mid_t = (
            torch.from_numpy((ord_levels[:-1] + ord_levels[1:]) / 2.0).to(dev)  # type: ignore[index]
            if track_ord_matrix
            else None
        )
        sum_s_gamma = torch.zeros((), dtype=torch.float64, device=dev)
        tri_cache: dict[int, tuple] = {}
        sqrt3_over_3 = float(np.sqrt(3.0) / 3.0)
        one_over_3 = 1.0 / 3.0
        two_over_3 = 2.0 / 3.0
        inv_radius = 1.0 / radius

        def _tile_pairs(i0: int, i1: int, j0: int, j1: int):
            if similarity == "tanimoto":
                dots = x[i0:i1] @ x[j0:j1].T
                if is_binary and want_f64:
                    dots = dots.to(torch.float64)
                    denom = norms_f64[i0:i1, None] + norms_f64[None, j0:j1] - dots
                else:
                    denom = norms[i0:i1, None] + norms[None, j0:j1] - dots
                sim_m = torch.where(denom <= _EPSILON, zero_sim, dots / denom).clamp_(0.0, 1.0)
            else:
                sq = norms[i0:i1, None] + norms[None, j0:j1] - 2.0 * (x[i0:i1] @ x[j0:j1].T)
                sq.clamp_min_(0.0)
                sim_m = torch.exp(-sq * inv_denom)

            if task == "classification" and not class_values_used:
                del_m = (y_t[i0:i1, None] != y_t[None, j0:j1]).to(torch.float64)
            else:
                del_m = torch.abs(y_t[i0:i1, None] - y_t[None, j0:j1])

            if i0 == j0:
                bi = i1 - i0
                if bi not in tri_cache:
                    tri_cache[bi] = torch.triu_indices(bi, bi, offset=1, device=dev)
                idx = tri_cache[bi]
                return sim_m[idx[0], idx[1]], del_m[idx[0], idx[1]]
            return sim_m.reshape(-1), del_m.reshape(-1)

        def _sim_slots(s):
            s_f = s.to(torch.float64)
            slot = torch.floor(s_f * sim_hist_bins).to(torch.int64).add_(1).clamp_(1, sim_hist_bins)
            slot = torch.where(s_f <= 0.0, 0, slot)
            slot = torch.where(s_f >= 1.0, sim_hist_bins + 1, slot)
            return slot

        def _delta_bins(d):
            if d_span <= 0.0:
                return torch.zeros(d.numel(), dtype=torch.int64, device=dev)
            return torch.floor(((d - y_min) / d_span) * delta_hist_bins).to(torch.int64).clamp_(0, delta_hist_bins - 1)

        # Pass 1
        for i0 in range(0, n, block_size):
            i1 = min(i0 + block_size, n)
            for j0 in range(i0, n, block_size):
                j1 = min(j0 + block_size, n)
                if i0 == j0 and i1 - i0 < 2:
                    continue
                s, d = _tile_pairs(i0, i1, j0, j1)
                if power is not None:
                    sum_s_gamma += (s.to(torch.float64) ** power).sum()

                slots = _sim_slots(s)
                sim_hist += torch.bincount(slots, minlength=n_slots)

                rb = torch.searchsorted(inner_edges_t, s, right=True)
                raw_counts += torch.bincount(rb, minlength=n_bins)
                if raw_sum is not None:
                    raw_sum += torch.bincount(rb, weights=d, minlength=n_bins)
                if raw_2d is not None:
                    db = _delta_bins(d)
                    raw_2d += torch.bincount(rb * delta_hist_bins + db, minlength=n_bins * delta_hist_bins)

                if hex_counts is not None:
                    s_f = s.to(torch.float64)
                    y_norm = torch.zeros_like(d) if d_span <= 0.0 else (d - y_min) / d_span
                    qf = (sqrt3_over_3 * s_f - one_over_3 * y_norm) * inv_radius
                    rf = (two_over_3 * y_norm) * inv_radius
                    yf = -qf - rf
                    rx = torch.round(qf)
                    ry = torch.round(yf)
                    rz = torch.round(rf)
                    xd = torch.abs(rx - qf)
                    yd = torch.abs(ry - yf)
                    zd = torch.abs(rz - rf)
                    xm = (xd > yd) & (xd > zd)
                    ym = (~xm) & (yd > zd)
                    zm = ~(xm | ym)
                    rx = torch.where(xm, -ry - rz, rx)
                    rz = torch.where(zm, -rx - ry, rz)
                    qi = (rx.to(torch.int64) + q_off).clamp_(0, q_span - 1)
                    ri = (rz.to(torch.int64) + r_off).clamp_(0, r_span - 1)
                    hex_counts += torch.bincount(qi * r_span + ri, minlength=q_span * r_span)

                if ord_counts is not None and ord_mid_t is not None:
                    lv_idx = torch.searchsorted(ord_mid_t, d, right=True)
                    ord_counts += torch.bincount(lv_idx * n_bins + rb, minlength=len(ord_levels) * n_bins)  # type: ignore[arg-type]

        density = 1.0 if power is None else (1.0 - float(sum_s_gamma.item()) / float(n_pairs))
        sim_hist_cpu = sim_hist.cpu().numpy()
        slot_to_pbin_cpu, p_x, p_counts = _build_rank_lut(sim_hist_cpu, n_bins)
        slot_to_pbin_t = torch.from_numpy(slot_to_pbin_cpu).to(dev)
        n_p = len(p_x)

        p_sum = torch.zeros(n_p, dtype=torch.float64, device=dev) if use_mean else None
        p_2d = torch.zeros(n_p * delta_hist_bins, dtype=torch.int64, device=dev) if need_hist_2d else None

        # Pass 2
        for i0 in range(0, n, block_size):
            i1 = min(i0 + block_size, n)
            for j0 in range(i0, n, block_size):
                j1 = min(j0 + block_size, n)
                if i0 == j0 and i1 - i0 < 2:
                    continue
                s, d = _tile_pairs(i0, i1, j0, j1)
                pb = slot_to_pbin_t[_sim_slots(s)]
                if p_sum is not None:
                    p_sum += torch.bincount(pb, weights=d, minlength=n_p)
                if p_2d is not None:
                    db = _delta_bins(d)
                    p_2d += torch.bincount(pb * delta_hist_bins + db, minlength=n_p * delta_hist_bins)

        raw_counts_cpu = raw_counts.cpu().numpy()
        raw_sum_cpu = None if raw_sum is None else raw_sum.cpu().numpy()
        p_sum_cpu = None if p_sum is None else p_sum.cpu().numpy()
        raw_2d_cpu = None if raw_2d is None else raw_2d.cpu().numpy()
        p_2d_cpu = None if p_2d is None else p_2d.cpu().numpy()
        hex_cpu = None if hex_counts is None else hex_counts.cpu().numpy()
        ord_cpu = None if ord_counts is None else ord_counts.cpu().numpy()

        probs = (0.10, 0.25, 0.50, 0.75, 0.90)
        raw_q = None if raw_2d_cpu is None else _hist_quantiles(raw_2d_cpu.reshape(n_bins, delta_hist_bins), y_min=y_min, y_max=y_max, probs=probs)
        p_q = None if p_2d_cpu is None else _hist_quantiles(p_2d_cpu.reshape(n_p, delta_hist_bins), y_min=y_min, y_max=y_max, probs=probs)

        if use_mean:
            assert raw_sum_cpu is not None and p_sum_cpu is not None
            raw_center = np.full(n_bins, np.nan, dtype=np.float64)
            occ_r = raw_counts_cpu > 0
            raw_center[occ_r] = raw_sum_cpu[occ_r] / raw_counts_cpu[occ_r]
            p_center = np.full(n_p, np.nan, dtype=np.float64)
            occ_p = p_counts > 0
            p_center[occ_p] = p_sum_cpu[occ_p] / p_counts[occ_p]
        else:
            assert raw_q is not None and p_q is not None
            raw_center = raw_q[2]
            p_center = p_q[2]

        raw_profile = Profile(
            (raw_edges[:-1] + raw_edges[1:]) / 2.0,
            raw_center,
            raw_counts_cpu,
            q10=None if raw_q is None else raw_q[0],
            q25=None if raw_q is None else raw_q[1],
            q75=None if raw_q is None else raw_q[3],
            q90=None if raw_q is None else raw_q[4],
        )
        pct_profile = Profile(
            p_x,
            p_center,
            p_counts,
            q10=None if p_q is None else p_q[0],
            q25=None if p_q is None else p_q[1],
            q75=None if p_q is None else p_q[3],
            q90=None if p_q is None else p_q[4],
        )

        density_cache: dict | None = None
        if store_density:
            if hex_cpu is not None:
                density_cache = _build_hex_cache(
                    hex_cpu,
                    radius=radius,
                    q_off=q_off,
                    r_off=r_off,
                    r_span=r_span,
                    y_min=y_min,
                    y_max=y_max,
                    total_pairs=n_pairs,
                )
            elif ord_cpu is not None and ord_levels is not None:
                density_cache = {
                    "kind": "ordinal",
                    "levels": ord_levels.copy(),
                    "edges": raw_edges.copy(),
                    "counts": ord_cpu.reshape(len(ord_levels), n_bins),
                }
            else:
                density_cache = {"kind": "binary"}

        return raw_profile, pct_profile, density, density_cache

    try:
        with torch.no_grad(), _no_tf32(torch):
            return _run()
    finally:
        torch.cuda.empty_cache()


def calculate_sarvi_from_features(
    features,
    targets,
    *,
    task: str,
    similarity: str = "tanimoto",
    reducer: str = "auto",
    class_values=None,
    n_bins: int = 100,
    edge_bins: int = 10,
    density_exponent: int | float | None = 3,
    use_pair_density: bool = True,
    errors: str = "raise",
    device: str = "cpu",
    block_size: int = 1024,
    sim_hist_bins: int = 65536,
    delta_hist_bins: int = 4096,
    hex_gridsize: int | None = None,
    store_density: bool = True,
    zero_vector_similarity: float = 1.0,
    sigma: float | np.ndarray | None = None,
    ddof: int = 0,
    dtype=np.float32,
) -> SARVIResult:
    """Compute SARVI directly from molecule features and targets using O(N)-memory block streaming.

    Evaluates all ``N * (N - 1) // 2`` unordered pairs in 2 passes over upper-triangle
    tiles without ever materializing an ``O(N^2)`` pair array in RAM or VRAM. Works on
    both CPU (NumPy only) and CUDA GPUs (PyTorch, lazy-imported).

    When ``store_density=True`` (default), a compact (< 150 KB) pair-density summary
    (hexbin grid for regression / continuous ordinal, discrete distance matrix for
    ordinal classification) is attached so ``result.plot()`` renders all 3 panels directly.
    """
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    if class_values is not None and task != "classification":
        raise ValueError("class_values is only supported when task='classification'")
    _resolve_reducer(task, reducer)
    n_bins = _validate_int_param(n_bins, "n_bins", 3)
    edge_bins = _validate_int_param(edge_bins, "edge_bins", 1)
    block_size = _validate_int_param(block_size, "block_size", 16)
    sim_hist_bins = _validate_int_param(sim_hist_bins, "sim_hist_bins", n_bins)
    delta_hist_bins = _validate_int_param(delta_hist_bins, "delta_hist_bins", 64)
    exponent, effective_use_density = _validate_density_options(density_exponent, use_pair_density)
    _validate_errors(errors)
    out_dtype = _resolve_float_dtype(dtype)
    zero_sim = float(zero_vector_similarity)
    if not np.isfinite(zero_sim) or not 0.0 <= zero_sim <= 1.0:
        raise ValueError("zero_vector_similarity must be finite and in [0, 1]")

    x_f64, inv_denom, is_binary = _prepare_features(features, similarity, sigma=sigma, ddof=ddof)
    target_arr = np.asarray(targets)
    if target_arr.ndim != 1 or len(target_arr) != x_f64.shape[0]:
        raise ValueError("targets must be a 1D array aligned with features")
    n = len(target_arr)
    if n < 2:
        raise ValueError("at least 2 samples are required to form molecular pairs")

    ord_levels: np.ndarray | None = None
    class_values_used = class_values is not None
    if task == "classification":
        if class_values is None:
            for value in target_arr:
                if _is_missing_scalar(value):
                    raise ValueError("classification labels must not be missing")
            _, y_work = np.unique(target_arr.astype(object), return_inverse=True)
            y_work = y_work.astype(np.int64)
            is_ordinal = False
            y_min, y_max = 0.0, 1.0
        else:
            y_work = _classification_positions(target_arr, class_values)
            u = np.unique(y_work)
            ord_levels = np.unique(np.round(np.abs(u[:, None] - u[None, :]), 12))
            is_ordinal = bool(np.any((ord_levels > 0.0) & (ord_levels < 1.0)))
            y_min = float(ord_levels[0])
            y_max = float(ord_levels[-1])
    else:
        y_work = target_arr.astype(np.float64)
        if not np.isfinite(y_work).all():
            raise ValueError("regression targets must be finite")
        is_ordinal = False
        y_sorted = np.sort(y_work)
        y_min = float(np.min(np.diff(y_sorted)))
        y_max = float(y_sorted[-1] - y_sorted[0])

    n_pairs = n * (n - 1) // 2
    if n_pairs < n_bins:
        if errors == "raise":
            raise UndefinedProfileError(f"p{n_bins} requires at least {n_bins} pairs")
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        empty_raw = Profile((edges[:-1] + edges[1:]) / 2.0, np.full(n_bins, np.nan), np.zeros(n_bins, dtype=np.int64))
        empty_pct = Profile(np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=np.int64))
        return SARVIResult(
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            _nan_profile_result(empty_raw),
            _nan_profile_result(empty_pct),
            n_bins=n_bins,
            edge_bins=edge_bins,
            density_exponent=exponent,
            use_pair_density=effective_use_density,
            task=task,
            is_ordinal=is_ordinal,
        )

    use_mean = (reducer == "mean") or (reducer == "auto" and task == "classification")
    need_hist_2d = (task == "regression") or (not use_mean)
    resolved_hex = (
        int(hex_gridsize)
        if hex_gridsize is not None
        else (_DEFAULT_ORD_HEX_GRIDSIZE if is_ordinal else _DEFAULT_REG_HEX_GRIDSIZE)
    )
    if resolved_hex < 4:
        raise ValueError("hex_gridsize must be >= 4")

    resolved_device = "cpu"
    if device != "cpu":
        from ._gpu import resolve_device

        resolved_device = resolve_device(device)

    common_kwargs = dict(
        similarity=similarity,
        inv_denom=inv_denom,
        task=task,
        class_values_used=class_values_used,
        is_ordinal=is_ordinal,
        ord_levels=ord_levels,
        use_mean=use_mean,
        need_hist_2d=need_hist_2d,
        n_bins=n_bins,
        exponent=exponent,
        use_density=effective_use_density,
        block_size=block_size,
        sim_hist_bins=sim_hist_bins,
        delta_hist_bins=delta_hist_bins,
        hex_gridsize=resolved_hex,
        store_density=store_density,
        zero_sim=zero_sim,
        compute_dtype=out_dtype,
        y_min=y_min,
        y_max=y_max,
    )

    if resolved_device.startswith("cuda"):
        raw_profile, pct_profile, density, density_cache = _stream_gpu(
            x_f64,
            y_work,
            is_binary=is_binary,
            device=resolved_device,
            **common_kwargs,
        )
    else:
        raw_profile, pct_profile, density, density_cache = _stream_cpu(
            x_f64,
            y_work,
            **common_kwargs,
        )

    return score_profiles(
        raw_profile,
        pct_profile,
        pair_density=density,
        edge_bins=edge_bins,
        use_pair_density=effective_use_density,
        n_bins=n_bins,
        density_exponent=exponent,
        errors=errors,
        task=task,
        is_ordinal=is_ordinal,
        _density_cache=density_cache,
    )
