"""Optional PyTorch CUDA backend for exact full-pair SARVI acceleration.

This module is imported lazily only when ``device != "cpu"`` so that CPU-only
usage incurs zero PyTorch import overhead. All GPU intermediate tensors are
freed and ``torch.cuda.empty_cache()`` is invoked in ``finally`` blocks after
every call.
"""

from __future__ import annotations

from contextlib import contextmanager
import math

import numpy as np

_EPSILON = 1e-12
_BINARY_F32_MAX_DIM = 16_000_000


def resolve_device(device: str) -> str:
    """Validate and resolve ``device`` (``'cpu'``, ``'auto'``, ``'cuda'``, or ``'cuda:<idx>'``)."""
    if not isinstance(device, str):
        raise ValueError("device must be 'cpu', 'auto', 'cuda', or 'cuda:<index>'")
    normalized = device.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized == "auto":
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" or (normalized.startswith("cuda:") and normalized[5:].isdigit()):
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "CUDA acceleration requires PyTorch. Install it with: pip install sarvi[gpu]"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this environment")
        if normalized.startswith("cuda:"):
            index = int(normalized[5:])
            count = torch.cuda.device_count()
            if index >= count:
                raise RuntimeError(
                    f"CUDA device index {index} is out of range ({count} device(s) available)"
                )
        return normalized
    raise ValueError(
        f"device must be 'cpu', 'auto', 'cuda', or 'cuda:<index>', got {device!r}"
    )


@contextmanager
def _no_tf32(torch):
    """Disable TF32 during float32 matmuls so Ada/Ampere GPUs preserve full mantissa precision."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def _linear_quantiles_from_sorted(torch, sorted_bucket, probs: tuple[float, ...]) -> list[float]:
    m = int(sorted_bucket.numel())
    if m == 1:
        val = float(sorted_bucket[0].item())
        return [val] * len(probs)
    pos_list = [p * (m - 1) for p in probs]
    idx_list: list[int] = []
    for pos in pos_list:
        idx_list.append(int(math.floor(pos)))
        idx_list.append(int(math.ceil(pos)))
    idx_t = torch.tensor(idx_list, dtype=torch.int64, device=sorted_bucket.device)
    vals = sorted_bucket.index_select(0, idx_t).to(torch.float64).cpu().numpy()
    out: list[float] = []
    for k, pos in enumerate(pos_list):
        lo_val = float(vals[2 * k])
        hi_val = float(vals[2 * k + 1])
        frac = pos - math.floor(pos)
        out.append(lo_val + frac * (hi_val - lo_val))
    return out


def generalized_tanimoto_gpu(
    x_np: np.ndarray,
    *,
    zero_sim: float,
    out_dtype: np.dtype,
    device: str,
    block_size: int = 512,
) -> np.ndarray:
    """Compute condensed upper-triangle generalized Tanimoto similarities on CUDA."""
    import torch

    n, d = x_np.shape
    out = np.empty(n * (n - 1) // 2, dtype=out_dtype)
    is_binary = d <= _BINARY_F32_MAX_DIM and bool(((x_np == 0.0) | (x_np == 1.0)).all())

    def _run() -> None:
        dev = torch.device(device)
        want_f64 = out_dtype == np.dtype(np.float64)
        compute_dtype = torch.float32 if (is_binary or not want_f64) else torch.float64
        x_dev = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32 if compute_dtype is torch.float32 else np.float64)).to(dev)
        if is_binary:
            norms = torch.sum(x_dev, dim=1)
        else:
            norms = torch.sum(x_dev * x_dev, dim=1)
        norms_f64 = norms.to(torch.float64) if (is_binary and want_f64) else norms

        for start in range(0, n - 1, block_size):
            end = min(start + block_size, n - 1)
            dots = x_dev[start:end] @ x_dev[start:].T
            if is_binary and want_f64:
                dots = dots.to(torch.float64)
                denom = norms_f64[start:end, None] + norms_f64[None, start:] - dots
            else:
                denom = norms[start:end, None] + norms[None, start:] - dots
            sim_block = torch.where(denom <= _EPSILON, zero_sim, dots / denom)
            sim_block = sim_block.clamp_(0.0, 1.0)
            block_cpu = sim_block.to(torch.float64 if want_f64 else torch.float32).cpu().numpy()
            for local, row in enumerate(range(start, end)):
                offset = row * (2 * n - row - 1) // 2
                stop = offset + (n - row - 1)
                out[offset:stop] = block_cpu[local, row - start + 1 :]

    try:
        with torch.no_grad(), _no_tf32(torch):
            _run()
    finally:
        torch.cuda.empty_cache()
    return out


def gaussian_similarity_gpu(
    z_np: np.ndarray,
    *,
    inv_denom: float,
    out_dtype: np.dtype,
    device: str,
    block_size: int = 512,
) -> np.ndarray:
    """Compute condensed upper-triangle Gaussian similarities on CUDA."""
    import torch

    n = z_np.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=out_dtype)

    def _run() -> None:
        dev = torch.device(device)
        want_f64 = out_dtype == np.dtype(np.float64)
        np_dt = np.float64 if want_f64 else np.float32
        z_dev = torch.from_numpy(np.ascontiguousarray(z_np, dtype=np_dt)).to(dev)
        norms = torch.sum(z_dev * z_dev, dim=1)

        for start in range(0, n - 1, block_size):
            end = min(start + block_size, n - 1)
            sq_dist = norms[start:end, None] + norms[None, start:] - 2.0 * (z_dev[start:end] @ z_dev[start:].T)
            sq_dist.clamp_min_(0.0)
            sim_block = torch.exp(-sq_dist * inv_denom)
            block_cpu = sim_block.cpu().numpy()
            for local, row in enumerate(range(start, end)):
                offset = row * (2 * n - row - 1) // 2
                stop = offset + (n - row - 1)
                out[offset:stop] = block_cpu[local, row - start + 1 :]

    try:
        with torch.no_grad(), _no_tf32(torch):
            _run()
    finally:
        torch.cuda.empty_cache()
    return out


def _float32_edges_ge_float64(edges_f64: np.ndarray) -> np.ndarray:
    """Return smallest float32 value >= each float64 edge for exact side='left' binning."""
    edges_f32 = edges_f64.astype(np.float32)
    return np.where(
        edges_f32.astype(np.float64) < edges_f64,
        np.nextafter(edges_f32, np.float32(np.inf)),
        edges_f32,
    )


def score_pairs_gpu(
    sim_np: np.ndarray,
    delta_np: np.ndarray,
    *,
    task: str,
    reducer: str,
    n_bins: int,
    edge_bins: int,
    exponent: float | None,
    use_density: bool,
    errors: str,
    is_ordinal: bool,
    device: str,
):
    """Build exact value/rank profiles and pair density on CUDA, then score on CPU."""
    import torch

    from .core import Profile, score_profiles

    use_mean = (reducer == "mean") or (reducer == "auto" and task == "classification")
    need_quantiles = task == "regression"
    need_sort = need_quantiles or not use_mean
    quantile_probs = (0.10, 0.25, 0.50, 0.75, 0.90) if need_quantiles else (0.50,)

    sim_arr = sim_np if np.issubdtype(sim_np.dtype, np.floating) else sim_np.astype(np.float64)
    delta_arr = delta_np if np.issubdtype(delta_np.dtype, np.floating) else delta_np.astype(np.float64)

    def _run() -> tuple[Profile, Profile, float]:
        dev = torch.device(device)
        sim_t = torch.from_numpy(np.ascontiguousarray(sim_arr)).to(dev)
        delta_t = torch.from_numpy(np.ascontiguousarray(delta_arr)).to(dev)
        sim_sorted, order = torch.sort(sim_t)
        delta_sorted = delta_t.index_select(0, order)
        del sim_t, delta_t, order

        n_pairs = int(sim_sorted.numel())
        if not use_density or exponent is None:
            density = 1.0
        else:
            power: int | float = int(exponent) if float(exponent).is_integer() else float(exponent)
            density = 1.0 - float((sim_sorted.to(torch.float64) ** power).mean().item())

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        if sim_sorted.dtype is torch.float32:
            inner_edges = _float32_edges_ge_float64(edges[1:-1])
            edges_t = torch.from_numpy(inner_edges).to(dev)
        else:
            edges_t = torch.from_numpy(edges[1:-1]).to(device=dev, dtype=sim_sorted.dtype)
        boundaries = torch.searchsorted(sim_sorted, edges_t, right=False).cpu().numpy()
        raw_positions = np.concatenate(([0], boundaries, [n_pairs]))

        targets = np.linspace(0, n_pairs, n_bins + 1, dtype=np.int64)[1:-1]
        if targets.size > 0:
            target_idx = torch.from_numpy(targets - 1).to(dev)
            target_vals = sim_sorted.index_select(0, target_idx)
            right_cuts = torch.searchsorted(sim_sorted, target_vals, right=True).cpu().numpy()
            del target_idx, target_vals
        else:
            right_cuts = np.empty(0, dtype=np.int64)
        del sim_sorted, edges_t

        positions = [0]
        for target, right_cut in zip(targets, right_cuts):
            cut = int(target)
            if cut <= positions[-1]:
                continue
            rc = int(right_cut)
            if rc > cut:
                cut = rc
            if cut > positions[-1]:
                positions.append(cut)
        if positions[-1] != n_pairs:
            positions.append(n_pairs)
        positions_arr = np.asarray(positions, dtype=np.int64)

        def _reduce_segments(seg_positions: np.ndarray):
            n_seg = len(seg_positions) - 1
            centers = np.full(n_seg, np.nan, dtype=np.float64)
            qs = np.full((4, n_seg), np.nan, dtype=np.float64) if need_quantiles else None
            for idx, (start, stop) in enumerate(zip(seg_positions[:-1], seg_positions[1:])):
                if stop <= start:
                    continue
                bucket = delta_sorted[int(start) : int(stop)]
                if use_mean and not need_sort:
                    centers[idx] = float(bucket.to(torch.float64).mean().item())
                else:
                    s_bucket, _ = torch.sort(bucket)
                    q_vals = _linear_quantiles_from_sorted(torch, s_bucket, quantile_probs)
                    if need_quantiles:
                        assert qs is not None
                        qs[0, idx] = q_vals[0]
                        qs[1, idx] = q_vals[1]
                        qs[2, idx] = q_vals[3]
                        qs[3, idx] = q_vals[4]
                        if use_mean:
                            centers[idx] = float(s_bucket.to(torch.float64).mean().item())
                        else:
                            centers[idx] = q_vals[2]
                    else:
                        centers[idx] = q_vals[0]
            return centers, qs

        raw_center, raw_q = _reduce_segments(raw_positions)
        p_center, p_q = _reduce_segments(positions_arr)

        raw_profile = Profile(
            (edges[:-1] + edges[1:]) / 2.0,
            raw_center,
            np.diff(raw_positions),
            q10=None if raw_q is None else raw_q[0],
            q25=None if raw_q is None else raw_q[1],
            q75=None if raw_q is None else raw_q[2],
            q90=None if raw_q is None else raw_q[3],
        )
        p_x = (positions_arr[:-1] / n_pairs + positions_arr[1:] / n_pairs) / 2.0
        pct_profile = Profile(
            p_x,
            p_center,
            np.diff(positions_arr),
            q10=None if p_q is None else p_q[0],
            q25=None if p_q is None else p_q[1],
            q75=None if p_q is None else p_q[2],
            q90=None if p_q is None else p_q[3],
        )
        return raw_profile, pct_profile, density

    try:
        with torch.no_grad(), _no_tf32(torch):
            raw_profile, pct_profile, density = _run()
    finally:
        torch.cuda.empty_cache()

    return score_profiles(
        raw_profile,
        pct_profile,
        pair_density=density,
        edge_bins=edge_bins,
        use_pair_density=use_density,
        n_bins=n_bins,
        density_exponent=exponent,
        errors=errors,
        task=task,
        is_ordinal=is_ordinal,
    )
