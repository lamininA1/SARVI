"""Optional similarity and scaling utilities aligned with the SARVI manuscript.

All similarity helpers return 1D condensed upper-triangle vectors of length
``N * (N - 1) // 2`` ordered as ``(0, 1), (0, 2), ..., (N - 2, N - 1)``, which
can be passed directly to :func:`sarvi.calculate_sarvi` or :func:`sarvi.score_pairs`.
"""

from __future__ import annotations

import numpy as np

_EPSILON = 1e-12
_PAIR_BLOCK_SIZE = 256


def _resolve_float_dtype(dtype) -> np.dtype:
    resolved = np.dtype(dtype)
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be numpy.float32 or numpy.float64")
    return resolved


def minmax_scale(
    values,
    *,
    reference=None,
    clip: bool = False,
    dtype=np.float64,
) -> np.ndarray:
    """Min-max scale a 1D continuous target or property vector to [0, 1].

    Parameters
    ----------
    values : array-like of shape (N,)
        Continuous values to scale.
    reference : array-like of shape (M,), optional
        Optional reference array (e.g. training targets) providing the minimum
        and range. Defaults to ``values`` itself.
    clip : bool, default=False
        Whether to clip scaled values to [0, 1] (useful when ``reference`` is given).
    dtype : data-type, default=numpy.float64
        Output floating-point dtype (``np.float64`` or ``np.float32``).
    """
    out_dtype = _resolve_float_dtype(dtype)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.isfinite(arr).all():
        raise ValueError("values must be finite")

    ref = arr if reference is None else np.asarray(reference, dtype=np.float64)
    if ref.ndim != 1 or ref.size == 0:
        raise ValueError("reference must be a non-empty one-dimensional array")
    if not np.isfinite(ref).all():
        raise ValueError("reference must be finite")

    lo = float(np.min(ref))
    span = float(np.max(ref) - lo)
    if span <= _EPSILON:
        raise ValueError("cannot min-max scale a constant array")

    scaled = (arr - lo) / span
    if clip:
        scaled = np.clip(scaled, 0.0, 1.0)
    return scaled.astype(out_dtype)


def scale_features(
    features,
    *,
    reference=None,
    clip: bool = False,
    dtype=np.float64,
) -> np.ndarray:
    """Preprocess a 2D representation matrix following the SARVI manuscript rule.

    * Binary ``{0, 1}`` matrices (checked on ``reference`` if provided, else ``features``)
      are returned unchanged without dropping columns, so generalized Tanimoto equals
      standard Tanimoto similarity.
    * Continuous or count matrices are min-max scaled per column using ``reference``;
      constant columns (range <= 1e-12) map to ``0.0`` and retain their dimension.

    Parameters
    ----------
    features : array-like of shape (N, D)
        Feature matrix to transform.
    reference : array-like of shape (M, D), optional
        Reference matrix (e.g. training set) used to fit column minima and ranges.
    clip : bool, default=False
        Whether to clip transformed non-binary features to [0, 1] (recommended when
        transforming held-out test features with ``reference=X_train``).
    dtype : data-type, default=numpy.float64
        Output floating-point dtype (``np.float64`` or ``np.float32``).
    """
    out_dtype = _resolve_float_dtype(dtype)
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("features must be a non-empty 2D array of shape (N, D)")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")

    ref = x if reference is None else np.asarray(reference, dtype=np.float64)
    if ref.ndim != 2 or ref.shape[0] == 0 or ref.shape[1] != x.shape[1]:
        raise ValueError("reference must be a non-empty 2D array with the same number of columns as features")
    if not np.isfinite(ref).all():
        raise ValueError("reference must be finite")

    if bool(np.isin(ref, (0.0, 1.0)).all()):
        return x.astype(out_dtype)

    minimum = ref.min(axis=0)
    span = ref.max(axis=0) - minimum
    constant = span <= _EPSILON
    safe_span = np.where(constant, 1.0, span)
    scaled = np.where(constant, 0.0, (x - minimum) / safe_span)
    if clip:
        scaled = np.clip(scaled, 0.0, 1.0)
    return scaled.astype(out_dtype)


def generalized_tanimoto(
    features,
    *,
    zero_vector_similarity: float = 1.0,
    dtype=np.float64,
    device: str = "cpu",
) -> np.ndarray:
    """Compute condensed pairwise generalized Tanimoto similarities for an (N, D) matrix.

    No feature scaling is performed inside this function. Continuous or signed descriptor
    matrices should first be scaled to [0, 1] (e.g. via :func:`scale_features`);
    binary ``{0, 1}`` matrices yield ordinary Tanimoto coefficients directly.

    Pairs with denominator ``||x_i||^2 + ||x_j||^2 - x_i . x_j <= 1e-12`` (e.g. two
    all-zero vectors) are assigned ``zero_vector_similarity`` (default ``1.0``), and
    all resulting similarities are clipped to ``[0, 1]``.

    Parameters
    ----------
    features : array-like of shape (N, D)
        Non-empty feature matrix with ``N >= 2`` samples.
    zero_vector_similarity : float, default=1.0
        Similarity assigned when the Tanimoto denominator is <= 1e-12.
    dtype : data-type, default=numpy.float64
        Output floating-point dtype (``np.float64`` or ``np.float32``).
    device : str, default='cpu'
        Computation device: ``'cpu'``, ``'auto'`` (uses CUDA when PyTorch is available),
        ``'cuda'``, or ``'cuda:<index>'``.

    Returns
    -------
    numpy.ndarray of shape (N * (N - 1) // 2,)
        Condensed upper-triangle pairwise similarities in [0, 1].
    """
    out_dtype = _resolve_float_dtype(dtype)
    zero_sim = float(zero_vector_similarity)
    if not np.isfinite(zero_sim) or not 0.0 <= zero_sim <= 1.0:
        raise ValueError("zero_vector_similarity must be finite and in [0, 1]")

    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("features must be a 2D array of shape (N, D) with N >= 2 and D >= 1")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")

    if device != "cpu":
        from ._gpu import generalized_tanimoto_gpu, resolve_device

        resolved = resolve_device(device)
        if resolved.startswith("cuda"):
            return generalized_tanimoto_gpu(
                x,
                zero_sim=zero_sim,
                out_dtype=out_dtype,
                device=resolved,
            )

    n = x.shape[0]
    out = np.empty(n * (n - 1) // 2, dtype=out_dtype)
    norms = np.einsum("ij,ij->i", x, x)

    for start in range(0, n - 1, _PAIR_BLOCK_SIZE):
        end = min(start + _PAIR_BLOCK_SIZE, n - 1)
        dots = x[start:end] @ x[start:].T
        denom = norms[start:end, None] + norms[None, start:] - dots
        with np.errstate(divide="ignore", invalid="ignore"):
            sim_block = np.where(denom <= _EPSILON, zero_sim, dots / denom)
        sim_block = np.clip(sim_block, 0.0, 1.0)
        for local, row in enumerate(range(start, end)):
            # Condensed offset for (row, row + 1)
            offset = row * (2 * n - row - 1) // 2
            stop = offset + (n - row - 1)
            out[offset:stop] = sim_block[local, row - start + 1 :].astype(out_dtype, copy=False)
    return out


def gaussian_similarity(
    values,
    *,
    sigma: float | np.ndarray | None = None,
    ddof: int = 0,
    dtype=np.float64,
    device: str = "cpu",
) -> np.ndarray:
    """Compute condensed pairwise Gaussian similarities for 1D or 2D property values.

    For a single property ``v`` of shape ``(N,)``, computes
    ``exp(-(v_i - v_j)^2 / (2 * sigma^2))``.
    For ``m`` properties ``V`` of shape ``(N, m)``, standardizes each column by ``sigma_k``
    and computes ``exp(-||z_i - z_j||^2 / (2 * m))``, which reduces to the single-property
    expression when ``m = 1``.

    Parameters
    ----------
    values : array-like of shape (N,) or (N, m)
        Property values for ``N >= 2`` molecules.
    sigma : float or array-like of shape (m,), optional
        Bandwidth / standard deviation per property. If ``None``, computed from ``values``
        via ``np.std(..., axis=0, ddof=ddof)`` (default ``ddof=0``, population SD).
    ddof : int, default=0
        Delta degrees of freedom used when ``sigma is None``.
    dtype : data-type, default=numpy.float64
        Output floating-point dtype (``np.float64`` or ``np.float32``).
    device : str, default='cpu'
        Computation device: ``'cpu'``, ``'auto'`` (uses CUDA when PyTorch is available),
        ``'cuda'``, or ``'cuda:<index>'``.

    Returns
    -------
    numpy.ndarray of shape (N * (N - 1) // 2,)
        Condensed upper-triangle pairwise Gaussian similarities in (0, 1].
    """
    out_dtype = _resolve_float_dtype(dtype)
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr_2d = arr[:, None]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise ValueError("values must be a 1D array of shape (N,) or 2D array of shape (N, m)")

    n, m = arr_2d.shape
    if n < 2 or m < 1:
        raise ValueError("values must contain at least 2 samples and 1 property")
    if not np.isfinite(arr_2d).all():
        raise ValueError("values must be finite")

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
    inv_denom = 1.0 / (2.0 * m)

    if device != "cpu":
        from ._gpu import gaussian_similarity_gpu, resolve_device

        resolved = resolve_device(device)
        if resolved.startswith("cuda"):
            return gaussian_similarity_gpu(
                z,
                inv_denom=inv_denom,
                out_dtype=out_dtype,
                device=resolved,
            )

    norms = np.einsum("ij,ij->i", z, z)
    out = np.empty(n * (n - 1) // 2, dtype=out_dtype)

    for start in range(0, n - 1, _PAIR_BLOCK_SIZE):
        end = min(start + _PAIR_BLOCK_SIZE, n - 1)
        sq_dist = norms[start:end, None] + norms[None, start:] - 2.0 * (z[start:end] @ z[start:].T)
        sq_dist = np.maximum(sq_dist, 0.0)
        sim_block = np.exp(-sq_dist * inv_denom)
        for local, row in enumerate(range(start, end)):
            offset = row * (2 * n - row - 1) // 2
            stop = offset + (n - row - 1)
            out[offset:stop] = sim_block[local, row - start + 1 :].astype(out_dtype, copy=False)
    return out
