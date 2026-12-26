"""Core implementation of the Structure-Activity Relationship Validation Index (SARVI).

This module depends only on NumPy and SciPy and does not perform automatic
feature preprocessing, fingerprint generation, or target rescaling.
Regression targets/deltas passed to :func:`calculate_sarvi` or :func:`score_pairs`
must already be on the intended [0, 1] scale (see :func:`sarvi.minmax_scale`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import warnings

import numpy as np
from scipy.stats import spearmanr


class UndefinedProfileError(ValueError):
    """Raised when a similarity-difference profile has insufficient valid variation."""


class SARVIWarning(UserWarning):
    """Warning emitted for ambiguous or degenerate SARVI profile diagnostics."""


def _validate_int_param(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _validate_errors(errors: str) -> str:
    if errors not in {"raise", "nan"}:
        raise ValueError("errors must be 'raise' or 'nan'")
    return errors


def _validate_density_options(
    density_exponent: int | float | None,
    use_pair_density: bool,
) -> tuple[float | None, bool]:
    if not isinstance(use_pair_density, bool):
        raise ValueError("use_pair_density must be a boolean")
    if not use_pair_density or density_exponent is None:
        return None, False
    if isinstance(density_exponent, bool) or not isinstance(density_exponent, (int, float, np.number)):
        raise ValueError("density_exponent must be a positive finite number or None")
    exponent = float(density_exponent)
    if not np.isfinite(exponent) or exponent <= 0:
        raise ValueError("density_exponent must be a positive finite number")
    return exponent, True


def direction_sign(rho_raw: float, rho_percentile: float) -> int:
    """Compute the SARVI direction sign after averaging the two profile correlations."""
    values = np.asarray([rho_raw, rho_percentile], dtype=float)
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError("direction requires two finite correlations in [-1, 1]")
    return int(np.sign(-(values[0] + values[1]) / 2))


@dataclass(frozen=True)
class Profile:
    """Binned pairwise similarity-difference profile."""

    x: np.ndarray
    center: np.ndarray
    counts: np.ndarray
    q10: np.ndarray | None = None
    q25: np.ndarray | None = None
    q75: np.ndarray | None = None
    q90: np.ndarray | None = None


@dataclass(frozen=True)
class ProfileResult:
    """Summary metrics extracted from a single binned profile."""

    profile: Profile
    rho: float
    amplitude: float
    stability: float
    edge_drop: float


@dataclass(frozen=True)
class SARVIResult:
    """Full SARVI decomposition and underlying profile summaries."""

    score: float
    direction: int | float
    direction_correlation: float
    profile_strength: float
    pair_density: float
    raw: ProfileResult
    percentile: ProfileResult
    n_bins: int = 100
    edge_bins: int = 10
    density_exponent: float | None = 3.0
    use_pair_density: bool = True
    task: str | None = None
    is_ordinal: bool = False
    _density_cache: dict | None = field(default=None, repr=False, compare=False)

    @property
    def value_profile(self) -> ProfileResult:
        """Similarity-value profile result (alias for ``raw``)."""
        return self.raw

    @property
    def rank_profile(self) -> ProfileResult:
        """Similarity-rank profile result (alias for ``percentile``)."""
        return self.percentile

    def plot(self, **kwargs):
        """Plot the similarity-difference profiles (and optional pair distribution).

        Delegates to :func:`sarvi.plot_profiles`, importing Matplotlib lazily.
        """
        from .plotting import plot_profiles

        return plot_profiles(self, **kwargs)

    def to_dict(self) -> dict[str, float | int | bool | None]:
        """Return a flat dictionary of scalar metrics for tabular collection."""
        return {
            "score": self.score,
            "direction": self.direction,
            "direction_correlation": self.direction_correlation,
            "profile_strength": self.profile_strength,
            "pair_density": self.pair_density,
            "value_rho": self.raw.rho,
            "value_amplitude": self.raw.amplitude,
            "value_stability": self.raw.stability,
            "value_edge_drop": self.raw.edge_drop,
            "rank_rho": self.percentile.rho,
            "rank_amplitude": self.percentile.amplitude,
            "rank_stability": self.percentile.stability,
            "rank_edge_drop": self.percentile.edge_drop,
            "n_bins": self.n_bins,
            "edge_bins": self.edge_bins,
            "density_exponent": self.density_exponent if self.use_pair_density else None,
            "use_pair_density": self.use_pair_density,
        }


def _nan_profile_result(profile: Profile) -> ProfileResult:
    return ProfileResult(profile, np.nan, np.nan, np.nan, np.nan)


def _profile_terms(profile: Profile, name: str, *, edge_bins: int = 10) -> ProfileResult:
    edge_bins = _validate_int_param(edge_bins, "edge_bins", 1)
    x = np.asarray(profile.x, dtype=float)
    center = np.asarray(profile.center, dtype=float)
    counts = np.asarray(profile.counts)
    if x.ndim != 1 or center.shape != x.shape or counts.shape != x.shape:
        raise ValueError(f"{name}: profile arrays must be matching one-dimensional arrays")
    if not np.isfinite(x).all() or not np.isfinite(counts).all():
        raise ValueError(f"{name}: nonfinite positions/counts")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError(f"{name}: counts must be nonnegative integers")
    occupied = counts > 0
    if not np.isfinite(center[occupied]).all():
        raise ValueError(f"{name}: occupied bins must have finite centers")
    valid_x, valid_y = x[occupied], center[occupied]
    if len(valid_x) >= 2 and np.any(np.diff(valid_x) <= 0):
        raise ValueError(f"{name}: occupied positions must increase strictly")
    if len(valid_x) < 3 or np.unique(valid_y).size < 2:
        raise UndefinedProfileError(f"{name}: insufficient valid profile variation")
    rho = float(spearmanr(valid_x, valid_y).statistic)
    if not np.isfinite(rho):
        raise UndefinedProfileError(f"{name}: undefined Spearman correlation")
    edge_n = min(edge_bins, len(valid_y))
    edge_drop = float(np.median(valid_y[:edge_n]) - np.median(valid_y[-edge_n:]))
    dx, dy = np.diff(valid_x), np.diff(valid_y)
    path = float(np.sum(np.sqrt(dx * dx + dy * dy)))
    chord = float(np.sqrt((valid_x[-1] - valid_x[0]) ** 2 + (valid_y[-1] - valid_y[0]) ** 2))
    if path <= 1e-12:
        raise UndefinedProfileError(f"{name}: zero profile path length")
    return ProfileResult(profile, rho, abs(edge_drop), chord / path, edge_drop)


def score_profiles(
    raw: Profile,
    percentile: Profile,
    *,
    pair_density: float | None = None,
    edge_bins: int = 10,
    use_pair_density: bool = True,
    n_bins: int | None = None,
    density_exponent: float | None = 3.0,
    errors: str = "raise",
    task: str | None = None,
    is_ordinal: bool = False,
    _density_cache: dict | None = None,
) -> SARVIResult:
    """Score pre-built Similarity-value (``raw``) and Similarity-rank (``percentile``) profiles.

    Parameters
    ----------
    raw : Profile
        Equal-width similarity-value profile over [0, 1].
    percentile : Profile
        Equal-count similarity-rank profile (ties kept in the same bin).
    pair_density : float or None, optional
        Precomputed pair density ``1 - mean(s ** gamma)`` across all unordered pairs
        (NOT bin centers). Required when ``use_pair_density=True``.
    edge_bins : int, default=10
        Maximum number of occupied bins at each end used to estimate edge-drop amplitude.
    use_pair_density : bool, default=True
        If ``False``, ``pair_density`` is fixed to ``1.0`` (excluded from the score).
    n_bins : int or None, optional
        Metadata recording the target bin count (defaults to ``len(raw.x)``).
    density_exponent : float or None, default=3.0
        Metadata recording the similarity exponent used for ``pair_density``.
    errors : {'raise', 'nan'}, default='raise'
        How to handle undefined/degenerate profiles. Structural input errors always raise.
    """
    _validate_errors(errors)
    edge_bins = _validate_int_param(edge_bins, "edge_bins", 1)
    if not isinstance(use_pair_density, bool):
        raise ValueError("use_pair_density must be a boolean")
    if use_pair_density:
        if pair_density is None:
            raise ValueError("pair_density is required when use_pair_density=True")
        effective_density = float(pair_density)
        if not np.isfinite(effective_density) or not 0.0 <= effective_density <= 1.0:
            raise ValueError("pair_density must be finite and between 0 and 1")
        recorded_exponent = None if density_exponent is None else float(density_exponent)
    else:
        effective_density = 1.0
        recorded_exponent = None

    resolved_n_bins = len(np.asarray(raw.x)) if n_bins is None else _validate_int_param(n_bins, "n_bins", 3)

    raw_error: UndefinedProfileError | None = None
    pct_error: UndefinedProfileError | None = None
    try:
        raw_result = _profile_terms(raw, "raw100", edge_bins=edge_bins)
    except UndefinedProfileError as exc:
        raw_error = exc
        raw_result = _nan_profile_result(raw)

    try:
        percentile_result = _profile_terms(percentile, "p100", edge_bins=edge_bins)
    except UndefinedProfileError as exc:
        pct_error = exc
        percentile_result = _nan_profile_result(percentile)

    if raw_error is not None or pct_error is not None:
        if errors == "raise":
            raise raw_error if raw_error is not None else pct_error  # type: ignore[misc]
        return SARVIResult(
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            effective_density,
            raw_result,
            percentile_result,
            n_bins=resolved_n_bins,
            edge_bins=edge_bins,
            density_exponent=recorded_exponent,
            use_pair_density=use_pair_density,
            task=task,
            is_ordinal=is_ordinal,
            _density_cache=_density_cache,
        )

    correlation = -(raw_result.rho + percentile_result.rho) / 2
    direction = direction_sign(raw_result.rho, percentile_result.rho)
    if direction == 0:
        warnings.warn(
            f"Neutral SARVI direction (D=0; value_rho={raw_result.rho:+.4f}, "
            f"rank_rho={percentile_result.rho:+.4f}). "
            "Inspect result.value_profile and result.rank_profile alongside result.score.",
            SARVIWarning,
            stacklevel=2,
        )
    elif raw_result.rho * percentile_result.rho < 0:
        warnings.warn(
            f"Opposing profile directions detected (value_rho={raw_result.rho:+.4f}, "
            f"rank_rho={percentile_result.rho:+.4f}; combined D={direction:+d}). "
            "Inspect result.value_profile and result.rank_profile alongside result.score.",
            SARVIWarning,
            stacklevel=2,
        )
    elif raw_result.rho == 0.0 or percentile_result.rho == 0.0:
        warnings.warn(
            f"Zero profile correlation detected (value_rho={raw_result.rho:+.4f}, "
            f"rank_rho={percentile_result.rho:+.4f}; combined D={direction:+d}). "
            "Inspect result.value_profile and result.rank_profile alongside result.score.",
            SARVIWarning,
            stacklevel=2,
        )
    strength = (
        raw_result.amplitude * raw_result.stability
        + percentile_result.amplitude * percentile_result.stability
    ) / 2
    return SARVIResult(
        direction * strength * effective_density,
        direction,
        correlation,
        strength,
        effective_density,
        raw_result,
        percentile_result,
        n_bins=resolved_n_bins,
        edge_bins=edge_bins,
        density_exponent=recorded_exponent,
        use_pair_density=use_pair_density,
        task=task,
        is_ordinal=is_ordinal,
        _density_cache=_density_cache,
    )


def _resolve_reducer(task: str, reducer: str):
    if reducer == "auto":
        return np.mean if task == "classification" else np.median
    if reducer == "median":
        return np.median
    if reducer == "mean":
        return np.mean
    raise ValueError("reducer must be 'auto', 'median', or 'mean'")


def _compute_pair_density(sim: np.ndarray, exponent: float | None, use_density: bool) -> float:
    if not use_density or exponent is None:
        return 1.0
    if sim.size == 0:
        return np.nan
    power: int | float = int(exponent) if float(exponent).is_integer() else float(exponent)
    return 1.0 - float(np.mean(sim.astype(np.float64) ** power))


def score_pairs(
    similarities,
    deltas,
    *,
    task: str,
    reducer: str = "auto",
    n_bins: int = 100,
    edge_bins: int = 10,
    density_exponent: int | float | None = 3,
    use_pair_density: bool = True,
    errors: str = "raise",
    device: str = "cpu",
    _is_ordinal: bool | None = None,
) -> SARVIResult:
    """Score aligned 1D unordered-pair similarity and target-difference arrays.

    Self-pairs and duplicate unordered pairs must already be excluded.

    Parameters
    ----------
    similarities : array-like of shape (M,)
        Pairwise similarities in [0, 1].
    deltas : array-like of shape (M,)
        Pairwise target differences. For ``task='regression'``, non-negative scaled
        absolute differences; for ``task='classification'``, 0 (match) or 1 (mismatch)
        for binary/nominal labels, or normalized ordinal class distances in [0, 1].
    task : {'regression', 'classification'}
        Prediction task type.
    reducer : {'auto', 'median', 'mean'}, default='auto'
        Within-bin summary statistic. ``'auto'`` selects ``'median'`` for regression
        endpoints and ``'mean'`` for classification mismatch rates. Set ``reducer='mean'``
        with ``task='regression'`` for continuous physicochemical property preservation.
    n_bins : int, default=100
        Number of equal-width similarity bins and target equal-count rank bins (>= 3).
    edge_bins : int, default=10
        Maximum number of occupied bins at each end used for edge-drop amplitude (>= 1).
    density_exponent : float or None, default=3
        Similarity exponent ``gamma`` in ``P = 1 - mean(s ** gamma)``. Passing ``None``
        disables the pair-density penalty (equivalent to ``use_pair_density=False``).
    use_pair_density : bool, default=True
        Whether to include the pair-density factor ``P`` (if ``False``, ``P = 1.0``).
    errors : {'raise', 'nan'}, default='raise'
        If ``'raise'``, undefined profiles raise :class:`UndefinedProfileError` (a
        ``ValueError`` subclass). If ``'nan'``, undefined profiles return ``NaN`` metrics.
    device : str, default='cpu'
        Computation device: ``'cpu'``, ``'auto'`` (uses CUDA when PyTorch is available),
        ``'cuda'``, or ``'cuda:<index>'``.
    """
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    reducer_fn = _resolve_reducer(task, reducer)
    n_bins = _validate_int_param(n_bins, "n_bins", 3)
    edge_bins = _validate_int_param(edge_bins, "edge_bins", 1)
    exponent, effective_use_density = _validate_density_options(density_exponent, use_pair_density)
    _validate_errors(errors)

    sim, delta = np.asarray(similarities), np.asarray(deltas)
    if sim.ndim != 1 or delta.shape != sim.shape:
        raise ValueError("similarities/deltas must be matching one-dimensional arrays")
    if sim.size > 0:
        if not np.isfinite(sim).all() or not np.isfinite(delta).all():
            raise ValueError("pair arrays must be finite")
        if np.any((sim < 0) | (sim > 1)) or np.any(delta < 0):
            raise ValueError("similarities must lie in [0, 1] and deltas must be nonnegative")
        if task == "classification" and np.any(delta > 1):
            raise ValueError("classification deltas must lie in [0, 1]")

    is_ordinal = (
        bool(_is_ordinal)
        if _is_ordinal is not None
        else (task == "classification" and sim.size > 0 and bool(np.any((delta > 0) & (delta < 1))))
    )

    if sim.size < n_bins:
        if errors == "raise":
            raise UndefinedProfileError(f"p{n_bins} requires at least {n_bins} pairs")
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        empty_raw = Profile((edges[:-1] + edges[1:]) / 2.0, np.full(n_bins, np.nan), np.zeros(n_bins, dtype=np.int64))
        empty_pct = Profile(np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=np.int64))
        density = _compute_pair_density(sim, exponent, effective_use_density)
        return SARVIResult(
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            density,
            _nan_profile_result(empty_raw),
            _nan_profile_result(empty_pct),
            n_bins=n_bins,
            edge_bins=edge_bins,
            density_exponent=exponent,
            use_pair_density=effective_use_density,
            task=task,
            is_ordinal=is_ordinal,
        )

    if device != "cpu":
        from ._gpu import resolve_device, score_pairs_gpu

        resolved_device = resolve_device(device)
        if resolved_device.startswith("cuda"):
            return score_pairs_gpu(
                sim,
                delta,
                task=task,
                reducer=reducer,
                n_bins=n_bins,
                edge_bins=edge_bins,
                exponent=exponent,
                use_density=effective_use_density,
                errors=errors,
                is_ordinal=is_ordinal,
                device=resolved_device,
            )

    # Preserve incoming floating dtype (e.g. float32 pair caches) for exact historical parity,
    # while promoting integer deltas to float64 for mean/median reductions.
    if not np.issubdtype(delta.dtype, np.floating):
        delta = delta.astype(np.float64)

    order = np.argsort(sim, kind="mergesort")
    sim, delta = sim[order], delta[order]

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    boundaries = np.searchsorted(sim, edges[1:-1], side="left")
    raw_positions = np.concatenate(([0], boundaries, [len(sim)]))
    raw_center = np.full(n_bins, np.nan)
    raw_q = np.full((4, n_bins), np.nan) if task == "regression" else None
    for index, (start, stop) in enumerate(zip(raw_positions[:-1], raw_positions[1:])):
        if stop > start:
            bucket = delta[start:stop]
            raw_center[index] = reducer_fn(bucket)
            if raw_q is not None:
                raw_q[:, index] = np.percentile(bucket, [10, 25, 75, 90])
    raw = Profile(
        (edges[:-1] + edges[1:]) / 2.0,
        raw_center,
        np.diff(raw_positions),
        q10=None if raw_q is None else raw_q[0],
        q25=None if raw_q is None else raw_q[1],
        q75=None if raw_q is None else raw_q[2],
        q90=None if raw_q is None else raw_q[3],
    )

    positions = [0]
    for target in np.linspace(0, len(sim), n_bins + 1, dtype=np.int64)[1:-1]:
        cut = int(target)
        if cut <= positions[-1]:
            continue
        while cut < len(sim) and sim[cut - 1] == sim[cut]:
            cut += 1
        if cut > positions[-1]:
            positions.append(cut)
    if positions[-1] != len(sim):
        positions.append(len(sim))
    positions_arr = np.asarray(positions, dtype=np.int64)
    n_p_bins = len(positions_arr) - 1
    p_center = np.empty(n_p_bins, dtype=float)
    p_q = np.empty((4, n_p_bins), dtype=float) if task == "regression" else None
    for index, (start, stop) in enumerate(zip(positions_arr[:-1], positions_arr[1:])):
        bucket = delta[start:stop]
        p_center[index] = reducer_fn(bucket)
        if p_q is not None:
            p_q[:, index] = np.percentile(bucket, [10, 25, 75, 90])
    # Divide each endpoint first to match the stored manuscript rank positions.
    p_x = (positions_arr[:-1] / len(sim) + positions_arr[1:] / len(sim)) / 2.0
    percentile = Profile(
        p_x,
        p_center,
        np.diff(positions_arr),
        q10=None if p_q is None else p_q[0],
        q25=None if p_q is None else p_q[1],
        q75=None if p_q is None else p_q[2],
        q90=None if p_q is None else p_q[3],
    )
    density = _compute_pair_density(sim, exponent, effective_use_density)
    return score_profiles(
        raw,
        percentile,
        pair_density=density,
        edge_bins=edge_bins,
        use_pair_density=effective_use_density,
        n_bins=n_bins,
        density_exponent=exponent,
        errors=errors,
        task=task,
        is_ordinal=is_ordinal,
    )


def _condensed_deltas(targets: np.ndarray, task: str) -> np.ndarray:
    n = len(targets)
    m = n * (n - 1) // 2
    delta = np.empty(m, dtype=np.float64)
    cursor = 0
    if task == "classification":
        for row in range(n - 1):
            stop = cursor + (n - row - 1)
            delta[cursor:stop] = (targets[row] != targets[row + 1 :]).astype(np.float64)
            cursor = stop
    else:
        for row in range(n - 1):
            stop = cursor + (n - row - 1)
            delta[cursor:stop] = np.abs(targets[row] - targets[row + 1 :])
            cursor = stop
    return delta


def _is_missing_scalar(value) -> bool:
    return value is None or value != value or (isinstance(value, (float, np.floating)) and not np.isfinite(value))


def _classification_positions(target_arr: np.ndarray, class_values) -> np.ndarray:
    """Map classification labels via ``class_values`` to normalized [0, 1] coordinates."""
    if isinstance(class_values, Mapping):
        if len(class_values) < 2:
            raise ValueError("class_values must contain at least 2 classes")
        score_map: dict = {}
        for raw_key, raw_score in class_values.items():
            key = raw_key.item() if isinstance(raw_key, np.generic) else raw_key
            if _is_missing_scalar(key):
                raise ValueError("class_values keys must not be missing or non-finite")
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float, np.number)) or isinstance(raw_score, (np.bool_, complex, np.complexfloating)):
                raise ValueError(f"class_values score for {key!r} must be a finite real number")
            score = float(raw_score)
            if not np.isfinite(score):
                raise ValueError(f"class_values score for {key!r} must be a finite real number")
            score_map[key] = score
    elif isinstance(class_values, (str, bytes)):
        raise ValueError("class_values must be a mapping or sequence of class labels, not a single string")
    else:
        cat_list = [item.item() if isinstance(item, np.generic) else item for item in class_values]
        if len(cat_list) < 2:
            raise ValueError("class_values must contain at least 2 ordered classes")
        score_map = {}
        for index, label in enumerate(cat_list):
            if _is_missing_scalar(label):
                raise ValueError("class_values must not contain missing or non-finite values")
            if label in score_map:
                raise ValueError(f"class_values must not contain duplicate labels: {label!r}")
            score_map[label] = float(index)

    lo = min(score_map.values())
    span = max(score_map.values()) - lo
    if span <= 1e-12:
        raise ValueError("class_values scores must span at least 2 distinct values")

    positions = np.empty(len(target_arr), dtype=np.float64)
    for i, raw_value in enumerate(target_arr):
        value = raw_value.item() if isinstance(raw_value, np.generic) else raw_value
        if _is_missing_scalar(value):
            raise ValueError("classification labels must not be missing")
        if value not in score_map:
            raise ValueError(f"classification label {value!r} is not present in class_values")
        positions[i] = (score_map[value] - lo) / span
    return positions


def _prepare_pair_arrays(
    similarities,
    targets,
    *,
    task: str,
    class_values=None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Validate molecule-level inputs and return aligned 1D ``(pair_sim, delta, is_ordinal)``."""
    if task not in {"regression", "classification"}:
        raise ValueError("task must be 'regression' or 'classification'")
    if class_values is not None and task != "classification":
        raise ValueError("class_values is only supported when task='classification'")

    sim_arr = np.asarray(similarities)
    target_arr = np.asarray(targets)
    if target_arr.ndim != 1:
        raise ValueError("targets must be a one-dimensional array")
    n = len(target_arr)
    if n < 2:
        raise ValueError("at least 2 samples are required to form molecular pairs")

    if sim_arr.ndim == 2:
        if sim_arr.shape != (n, n):
            raise ValueError("similarity matrix must be square and aligned with targets")
        upper = np.triu_indices(n, k=1)
        lower_values = sim_arr[(upper[1], upper[0])]
        if not np.allclose(sim_arr[upper], lower_values, rtol=0, atol=1e-12, equal_nan=False):
            raise ValueError("similarity matrix must be symmetric with finite off-diagonal entries")
        pair_sim = sim_arr[upper]
    elif sim_arr.ndim == 1:
        expected_pairs = n * (n - 1) // 2
        if len(sim_arr) != expected_pairs:
            raise ValueError(
                f"condensed similarity vector length ({len(sim_arr)}) does not match "
                f"N*(N-1)//2 ({expected_pairs}) for N={n} targets"
            )
        pair_sim = sim_arr
    else:
        raise ValueError("similarities must be a 2D square matrix or a 1D condensed pair vector")

    if task == "classification":
        if class_values is None:
            for value in target_arr:
                if _is_missing_scalar(value):
                    raise ValueError("classification labels must not be missing")
            delta = _condensed_deltas(target_arr, "classification")
            is_ordinal = False
        else:
            positions = _classification_positions(target_arr, class_values)
            delta = _condensed_deltas(positions, "regression")
            is_ordinal = bool(np.any((delta > 0.0) & (delta < 1.0)))
    else:
        target_arr = target_arr.astype(np.float64)
        if not np.isfinite(target_arr).all():
            raise ValueError("regression targets must be finite")
        delta = _condensed_deltas(target_arr, "regression")
        is_ordinal = False
    return pair_sim, delta, is_ordinal


def calculate_sarvi(
    similarities,
    targets,
    *,
    task: str,
    reducer: str = "auto",
    class_values=None,
    n_bins: int = 100,
    edge_bins: int = 10,
    density_exponent: int | float | None = 3,
    use_pair_density: bool = True,
    errors: str = "raise",
    device: str = "cpu",
) -> SARVIResult:
    """Calculate SARVI from pairwise similarities and molecule-level target values.

    Parameters
    ----------
    similarities : array-like of shape (N, N) or (N * (N - 1) // 2,)
        Either a symmetric ``N x N`` molecular similarity matrix with entries in [0, 1]
        (diagonal ignored) or a 1D condensed upper-triangle similarity vector matching
        ``scipy.spatial.distance.pdist`` / ``np.triu_indices(N, k=1)`` ordering.
    targets : array-like of shape (N,)
        Molecule-level target values aligned with ``similarities``.
        For ``task='regression'``, targets are NOT scaled automatically and should
        already be scaled to [0, 1] (see :func:`sarvi.minmax_scale`).
        For ``task='classification'``, binary/nominal labels (exact mismatch) or
        ordinal labels mapped via ``class_values`` to normalized distances in [0, 1].
    task : {'regression', 'classification'}
        Prediction task type.
    reducer : {'auto', 'median', 'mean'}, default='auto'
        Within-bin summary statistic (``'auto'`` -> median for regression, mean for
        classification; pass ``'mean'`` for continuous property preservation).
    class_values : mapping or sequence, optional
        Optional ordinal class encoding used only when ``task='classification'``.
        Pass a mapping of ``{label: numeric_score}`` (e.g.,
        ``{"1A": 4, "1B": 3, "2": 2, "NC": 1}``) or an ordered sequence of labels
        (e.g., ``["NC", "2", "1B", "1A"]``). Scores are normalized to [0, 1] over the
        full mapping range so pairwise distances equal
        ``|score(y_i) - score(y_j)| / (max_score - min_score)`` even when a split
        omits an intermediate class. When ``None`` (default), exact mismatch
        ``1[y_i != y_j]`` is used.
    n_bins : int, default=100
        Number of equal-width similarity bins and target equal-count rank bins (>= 3).
    edge_bins : int, default=10
        Maximum number of occupied bins at each end used for edge-drop amplitude (>= 1).
    density_exponent : float or None, default=3
        Similarity exponent ``gamma`` in ``P = 1 - mean(s ** gamma)``.
    use_pair_density : bool, default=True
        Whether to multiply by the pair-density factor ``P`` (if ``False``, ``P = 1.0``).
    errors : {'raise', 'nan'}, default='raise'
        Behavior when a profile is undefined (fewer than ``n_bins`` pairs or < 3 valid bins).
    device : str, default='cpu'
        Computation device: ``'cpu'``, ``'auto'`` (uses CUDA when PyTorch is available),
        ``'cuda'``, or ``'cuda:<index>'``.
    """
    _resolve_reducer(task, reducer) if task in {"regression", "classification"} else None
    n_bins = _validate_int_param(n_bins, "n_bins", 3)
    edge_bins = _validate_int_param(edge_bins, "edge_bins", 1)
    _validate_density_options(density_exponent, use_pair_density)
    _validate_errors(errors)
    pair_sim, delta, is_ordinal = _prepare_pair_arrays(
        similarities,
        targets,
        task=task,
        class_values=class_values,
    )
    return score_pairs(
        pair_sim,
        delta,
        task=task,
        reducer=reducer,
        n_bins=n_bins,
        edge_bins=edge_bins,
        density_exponent=density_exponent,
        use_pair_density=use_pair_density,
        errors=errors,
        device=device,
        _is_ordinal=is_ordinal,
    )
