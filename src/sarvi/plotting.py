"""Publication-grade profile and pair-density plotting matching the SARVI manuscript style.

Matplotlib is imported lazily inside :func:`plot_profiles` so that importing ``sarvi``
remains fast and headless-friendly when only numerical scoring is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import Profile, SARVIResult, _prepare_pair_arrays

_FONT_DIRS = (
    Path("/mnt/c/Windows/Fonts"),
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts/truetype/msttcorefonts"),
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts/Supplemental"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/dejavu"),
)
_FONT_FAMILIES = (
    ("Arial", ("arial.ttf", "Arial.ttf", "arialbd.ttf", "Arial_Bold.ttf", "Arial Bold.ttf")),
    ("Liberation Sans", ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf")),
)
_CACHED_FONT_FAMILY: str | None | bool = False

AXIS_LINE_WIDTH = 0.7
X_AXIS_TITLE_SIZE = 12.0
PROFILE_Y_AXIS_TITLE_SIZE = 9.7
PANEL_TITLE_SIZE = 10.5
PANEL_SIZE = (256.73 / 72.0, 163.20 / 72.0)
MATCH_COLOR = "#DC6654"
MISMATCH_COLOR = "#3F88BD"
REGRESSION_HEX_GRIDSIZE = 80
ORDINAL_HEX_GRIDSIZE = 35
_MAX_BAND_LEVELS = 50
_MAX_LABELED_ORDINAL_LEVELS = 6
PANEL_STYLES = {
    "value": {
        "cmap": "inferno_r",
        "line": "#B91C1C",
        "xlabel": "Similarity (binned)",
        "title": "Similarity-value profile",
    },
    "rank": {
        "cmap": "Blues",
        "line": "#1D4ED8",
        "xlabel": "Similarity rank (binned)",
        "title": "Similarity-rank profile",
    },
}
_VALID_PANEL_MODES = {"auto", "all", "profiles", "distribution", "value", "rank"}


def _discover_font_family(font_manager) -> str | None:
    global _CACHED_FONT_FAMILY
    if _CACHED_FONT_FAMILY is not False:
        return _CACHED_FONT_FAMILY  # type: ignore[return-value]
    for family, names in _FONT_FAMILIES:
        found = False
        for directory in _FONT_DIRS:
            if not directory.is_dir():
                continue
            for name in names:
                path = directory / name
                if path.is_file():
                    font_manager.fontManager.addfont(str(path))
                    found = True
        if found:
            _CACHED_FONT_FAMILY = family
            return family
    _CACHED_FONT_FAMILY = None
    return None


def _style_params(font_manager) -> dict[str, object]:
    params: dict[str, object] = {
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    family = _discover_font_family(font_manager)
    if family is not None:
        params["font.family"] = family
    return params


def _style_axes(ax) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", width=AXIS_LINE_WIDTH)
    for spine in ax.spines.values():
        spine.set_linewidth(AXIS_LINE_WIDTH)


def _axial_round(q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, z = q, r
    y = -x - z
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    x_diff, y_diff, z_diff = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    x_mask = (x_diff > y_diff) & (x_diff > z_diff)
    y_mask = ~x_mask & (y_diff > z_diff)
    z_mask = ~(x_mask | y_mask)
    rx[x_mask] = -ry[x_mask] - rz[x_mask]
    ry[y_mask] = -rx[y_mask] - rz[y_mask]
    rz[z_mask] = -rx[z_mask] - ry[z_mask]
    return rx.astype(np.int32), rz.astype(np.int32)


def _hexbin_cells(
    sim: np.ndarray,
    delta: np.ndarray,
    gridsize: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute hexagonal density cell centers and ``log10(n_pairs)`` purely in NumPy."""
    sim_f = np.asarray(sim, dtype=np.float64)
    delta_f = np.asarray(delta, dtype=np.float64)
    y_min = float(np.nanmin(delta_f))
    y_max = float(np.nanmax(delta_f))
    span = y_max - y_min
    y_norm = np.zeros_like(delta_f) if span <= 0.0 else (delta_f - y_min) / span

    radius = 1.0 / (np.sqrt(3.0) * float(gridsize))
    q_float = ((np.sqrt(3.0) / 3.0) * sim_f - (1.0 / 3.0) * y_norm) / radius
    r_float = ((2.0 / 3.0) * y_norm) / radius
    q, r = _axial_round(q_float, r_float)

    qr = np.column_stack((q, r))
    unique_qr, counts = np.unique(qr, axis=0, return_counts=True)
    qv = unique_qr[:, 0].astype(np.float64)
    rv = unique_qr[:, 1].astype(np.float64)
    hex_x = np.clip(radius * np.sqrt(3.0) * (qv + rv / 2.0), 0.0, 1.0)
    hex_y = np.full_like(rv, y_min) if span <= 0.0 else np.clip(y_min + radius * 1.5 * rv * span, y_min, y_max)
    log10_counts = np.log10(counts.astype(np.float64))
    return hex_x, hex_y, log10_counts


def _discrete_ordinal_matrix(
    sim: np.ndarray,
    delta: np.ndarray,
    n_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin pairwise similarities against discrete normalized ordinal distances."""
    delta_rounded = np.round(np.asarray(delta, dtype=np.float64), 12)
    levels = np.unique(delta_rounded)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_idx = np.clip(
        np.searchsorted(edges[1:-1], np.asarray(sim, dtype=np.float64), side="right"),
        0,
        int(n_bins) - 1,
    )
    level_idx = np.searchsorted(levels, delta_rounded)
    counts = np.zeros((len(levels), int(n_bins)), dtype=np.int64)
    np.add.at(counts, (level_idx, bin_idx), 1)
    return levels, edges, counts


def _resolve_task_and_ordinal(result: SARVIResult) -> tuple[str, bool]:
    if result.task in {"regression", "classification"}:
        return result.task, bool(result.is_ordinal)
    has_quantiles = result.raw.profile.q10 is not None or result.percentile.profile.q10 is not None
    return ("regression" if has_quantiles else "classification"), bool(result.is_ordinal)


def _resolve_pair_arrays(
    *,
    similarities,
    targets,
    deltas,
    task: str,
    class_values,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if similarities is None:
        raise ValueError("similarities must be provided to plot the pair density panel")
    if targets is not None and deltas is not None:
        raise ValueError("pass either targets or deltas, not both")
    if targets is not None:
        return _prepare_pair_arrays(similarities, targets, task=task, class_values=class_values)
    if deltas is not None:
        sim = np.asarray(similarities)
        delta = np.asarray(deltas)
        if sim.ndim != 1 or delta.shape != sim.shape:
            raise ValueError("similarities/deltas must be matching one-dimensional arrays")
        if sim.size == 0:
            raise ValueError("pair arrays must not be empty")
        if not np.isfinite(sim).all() or not np.isfinite(delta).all():
            raise ValueError("pair arrays must be finite")
        if np.any((sim < 0) | (sim > 1)) or np.any(delta < 0):
            raise ValueError("similarities must lie in [0, 1] and deltas must be nonnegative")
        if task == "classification" and np.any(delta > 1):
            raise ValueError("classification deltas must lie in [0, 1]")
        is_ord = task == "classification" and bool(np.any((delta > 0.0) & (delta < 1.0)))
        return sim, delta, is_ord
    raise ValueError("either targets or deltas must be provided alongside similarities")


def _draw_pair_density(
    fig,
    ax,
    hex_x: np.ndarray,
    hex_y: np.ndarray,
    log10_counts: np.ndarray,
    *,
    vmax: float,
    x_label: str,
    y_label: str,
    show_title: bool,
    total_pairs: int | None = None,
) -> None:
    sc = ax.scatter(
        hex_x,
        hex_y,
        c=log10_counts,
        s=5,
        marker="o",
        cmap="inferno_r",
        vmin=0.0,
        vmax=vmax,
        edgecolor="none",
        zorder=2,
    )
    ax.set(
        xlabel=x_label,
        ylabel=y_label,
        xlim=(-0.02, 1.02),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        ylim=(-0.05, 1.05),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    if show_title:
        ax.set_title("Pair density", loc="left", fontsize=PANEL_TITLE_SIZE, weight="bold", pad=3)
        if total_pairs is not None:
            ax.set_title(f"n={int(total_pairs):,}", loc="right", fontsize=8.2, color="#374151", pad=3)
    ax.xaxis.label.set_size(X_AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(PROFILE_Y_AXIS_TITLE_SIZE)
    _style_axes(ax)
    cb = fig.colorbar(sc, ax=ax, fraction=0.055, pad=0.02)
    top_tick = max(1, int(np.floor(vmax)))
    cb.set_ticks(np.arange(0, top_tick + 1, 1))
    cb.set_label(r"log$_{10}$(pair count)", rotation=270, labelpad=13)


def _draw_ordinal_density(
    fig,
    ax,
    levels: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    *,
    vmax: float,
    x_label: str,
    y_label: str,
    show_title: bool,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    total_pairs = int(counts.sum())
    row_totals = counts.sum(axis=1)
    gaps = np.diff(levels)
    min_gap = float(np.min(gaps)) if gaps.size > 0 else 1.0
    half_h = min(0.10, 0.42 * min_gap)

    cmap = plt.get_cmap("inferno_r").copy()
    cmap.set_bad(color="white")

    for row_idx, lv in enumerate(levels):
        row = counts[row_idx]
        with np.errstate(divide="ignore"):
            log_row = np.where(row > 0, np.log10(row.astype(np.float64)), np.nan)
        masked_row = np.ma.masked_invalid(log_row)[None, :]
        ax.pcolormesh(
            edges,
            [float(lv) - half_h, float(lv) + half_h],
            masked_row,
            cmap=cmap,
            vmin=0.0,
            vmax=vmax,
            shading="flat",
            zorder=2,
        )

    use_level_labels = len(levels) <= _MAX_LABELED_ORDINAL_LEVELS
    if use_level_labels:
        ax.set(
            xlabel=x_label,
            ylabel=y_label,
            xlim=(-0.02, 1.02),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            ylim=(float(levels[0]) - half_h - 0.04, float(levels[-1]) + half_h + 0.04),
            yticks=levels,
        )
        ax.set_yticklabels([f"{float(lv):.2f}\n(n={int(cnt):,})" for lv, cnt in zip(levels, row_totals)])
    else:
        ax.set(
            xlabel=x_label,
            ylabel=y_label,
            xlim=(-0.02, 1.02),
            xticks=[0, 0.25, 0.5, 0.75, 1],
            ylim=(-0.05, 1.05),
            yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        )
    if show_title:
        ax.set_title("Pair density", loc="left", fontsize=PANEL_TITLE_SIZE, weight="bold", pad=3)
        ax.set_title(f"n={total_pairs:,}", loc="right", fontsize=8.2, color="#374151", pad=3)
    ax.xaxis.label.set_size(X_AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(PROFILE_Y_AXIS_TITLE_SIZE)
    _style_axes(ax)
    if use_level_labels:
        ax.tick_params(axis="y", labelsize=7.0, pad=2)

    sm = ScalarMappable(cmap="inferno_r", norm=Normalize(vmin=0.0, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.055, pad=0.02)
    top_tick = max(1, int(np.floor(vmax)))
    cb.set_ticks(np.arange(0, top_tick + 1, 1))
    cb.set_label(r"log$_{10}$(pair count)", rotation=270, labelpad=13)


def _draw_binary_violin(
    fig,
    slot,
    raw_profile: Profile,
    *,
    x_label: str,
    show_title: bool,
):
    sub = slot.subgridspec(2, 1, height_ratios=[4.5, 1.0], hspace=0.05)
    ax = fig.add_subplot(sub[0])
    strip = fig.add_subplot(sub[1], sharex=ax)

    x = np.asarray(raw_profile.x, dtype=float)
    counts = np.asarray(raw_profile.counts, dtype=float)
    center = np.asarray(raw_profile.center, dtype=float)
    valid = (counts > 0) & np.isfinite(center)

    safe_center = np.where(valid, center, 0.5)
    match = np.where(valid, counts * (1.0 - safe_center), 0.0)
    mismatch = np.where(valid, counts * safe_center, 0.0)
    gmax = max(float(match.max()), float(mismatch.max()), 1.0)

    for y, series, color in ((0.0, match, MATCH_COLOR), (1.0, mismatch, MISMATCH_COLOR)):
        half = 0.38 * np.log1p(series) / np.log1p(gmax)
        ax.fill_between(x, y - half, y + half, step="mid", color=color, linewidth=0, alpha=0.84)

    ax.set(xlim=(-0.02, 1.02), ylim=(-0.55, 1.55), yticks=[0, 1])
    if show_title:
        ax.set_title("Pair distribution", loc="left", fontsize=PANEL_TITLE_SIZE, weight="bold", pad=3)
        total_pairs = int(round(float(match.sum()) + float(mismatch.sum())))
        ax.set_title(f"n={total_pairs:,}", loc="right", fontsize=8.2, color="#374151", pad=3)
    ax.tick_params(axis="y", labelleft=False, width=AXIS_LINE_WIDTH)
    ax.tick_params(axis="x", bottom=False, labelbottom=False, width=AXIS_LINE_WIDTH)

    for value, label, total in ((0.0, "Match", float(match.sum())), (1.0, "Mismatch", float(mismatch.sum()))):
        ax.text(
            -0.04,
            value,
            f"{label}\n(n={int(round(total)):,})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            multialignment="right",
            fontsize=8.0,
        )

    bin_width = 1.0 / len(x) if len(x) > 0 else 0.01
    for xi, mean_d in zip(x[valid], center[valid]):
        bias = 2.0 * (float(mean_d) - 0.5)
        x0 = float(xi) - bin_width / 2.0
        if bias >= 0.0:
            strip.broken_barh([(x0, bin_width)], (0.0, bias), facecolors=MISMATCH_COLOR, alpha=0.9, linewidth=0)
        else:
            strip.broken_barh([(x0, bin_width)], (bias, -bias), facecolors=MATCH_COLOR, alpha=0.9, linewidth=0)

    strip.axhline(0, color="#111827", lw=0.65)
    strip.set(xlim=(-0.02, 1.02), ylim=(-1.0, 1.0), xticks=[0, 0.25, 0.5, 0.75, 1], yticks=[-1, 0, 1])
    strip.set_yticklabels(["Match", "0", "Mismatch"], fontsize=5.5)
    strip.set_xlabel(x_label, fontsize=X_AXIS_TITLE_SIZE, labelpad=1)
    strip.set_ylabel("Dominance", fontsize=7.0, labelpad=1)
    strip.tick_params(axis="both", length=2, width=AXIS_LINE_WIDTH, pad=1)
    for axis in (ax, strip):
        for spine in axis.spines.values():
            spine.set_linewidth(AXIS_LINE_WIDTH)
    return ax


def _draw_profile_panel(
    ax,
    profile: Profile,
    axis_key: str,
    *,
    task: str,
    vmax: float,
    y_label: str,
    show_title: bool,
) -> None:
    style = PANEL_STYLES[axis_key]
    x = np.asarray(profile.x, dtype=float)
    center = np.asarray(profile.center, dtype=float)
    counts = np.asarray(profile.counts, dtype=float)
    valid = (counts > 0) & np.isfinite(center)

    xv = x[valid]
    yv = center[valid]
    log_n = np.log10(counts[valid])

    if (
        task == "regression"
        and profile.q10 is not None
        and profile.q25 is not None
        and profile.q75 is not None
        and profile.q90 is not None
    ):
        q10 = np.asarray(profile.q10, dtype=float)[valid]
        q25 = np.asarray(profile.q25, dtype=float)[valid]
        q75 = np.asarray(profile.q75, dtype=float)[valid]
        q90 = np.asarray(profile.q90, dtype=float)[valid]
        ax.fill_between(xv, q10, q90, color=style["line"], alpha=0.10, linewidth=0, zorder=0)
        ax.fill_between(xv, q25, q75, color=style["line"], alpha=0.22, linewidth=0, zorder=1)

    ax.scatter(xv, yv, c=log_n, s=14, marker="s", cmap=style["cmap"], vmin=0.0, vmax=vmax, edgecolor="none", zorder=2)
    ax.plot(xv, yv, color=style["line"], lw=0.8, alpha=0.65, zorder=1)
    ax.set(
        xlabel=style["xlabel"],
        ylabel=y_label,
        xlim=(-0.02, 1.02),
        ylim=(-0.05, 1.05),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.5, 1],
    )
    if show_title:
        ax.set_title(style["title"], loc="left", fontsize=PANEL_TITLE_SIZE, weight="bold", pad=3)
    ax.xaxis.label.set_size(X_AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(PROFILE_Y_AXIS_TITLE_SIZE)
    if axis_key == "rank":
        ax.set_xticklabels(["Nth", "Top 75%", "Top 50%", "Top 25%", "1st"])
    _style_axes(ax)


def plot_profiles(
    result: SARVIResult,
    *,
    similarities=None,
    targets=None,
    deltas=None,
    class_values=None,
    panels: str = "auto",
    save_path: str | Path | None = None,
    dpi: int = 300,
    show_title: bool = True,
    title: str | None = None,
    x_label: str = "Similarity",
    y_label: str | None = None,
    hex_gridsize: int | None = None,
    vmax: float | None = None,
    close: bool | None = None,
):
    """Render manuscript-style SARVI pair-distribution and binned-profile figures.

    Parameters
    ----------
    result : SARVIResult
        Result object returned by :func:`calculate_sarvi`, :func:`score_pairs`,
        or :func:`score_profiles`.
    similarities : array-like, optional
        Pairwise similarity matrix ``(N, N)`` or condensed vector ``(N*(N-1)//2,)``.
        Required for the hexbin pair-density panel in regression and ordinal classification.
    targets : array-like, optional
        Molecule-level target values aligned with ``similarities``.
        Pass either ``targets`` or ``deltas`` (not both).
    deltas : array-like, optional
        Precomputed 1D pairwise target differences aligned with condensed ``similarities``.
    class_values : mapping or sequence, optional
        Ordinal class encoding passed to :func:`calculate_sarvi` (when ``targets`` is given).
    panels : {'auto', 'all', 'profiles', 'distribution', 'value', 'rank'}, default='auto'
        Which panels to draw. ``'auto'`` draws 3 panels (distribution, value, rank) when
        raw pair inputs are supplied, and 2 panels (value, rank) otherwise.
    save_path : str or Path, optional
        Destination path (e.g., ``'profile.png'`` or ``'profile.pdf'``). Parent folders
        are created automatically.
    dpi : int, default=300
        Output resolution for raster formats such as PNG.
    show_title : bool, default=True
        Show bold left-aligned panel titles matching Figures 3 and 4 of the manuscript.
    title : str, optional
        Optional overall figure title placed above the panels.
    x_label : str, default='Similarity'
        X-axis label for the distribution panel (e.g., ``'Tanimoto similarity'``).
    y_label : str, optional
        Override Y-axis label. Defaults to ``'Scaled endpoint difference'`` (regression),
        ``'Class mismatch rate'`` (binary classification), or
        ``'Normalized class distance'`` (ordinal classification).
    hex_gridsize : int, optional
        Hexagonal grid resolution for the pair-density panel. Defaults to ``80`` for
        regression and ``35`` for ordinal classification.
    vmax : float, optional
        Upper limit for the ``log10(pair count)`` color scale. When ``None``, computed
        automatically from the displayed panels.
    close : bool, optional
        Whether to close the Matplotlib figure after saving. Defaults to ``True`` when
        ``save_path`` is provided, otherwise ``False``.

    Returns
    -------
    matplotlib.figure.Figure
        The rendered figure object.
    """
    if panels not in _VALID_PANEL_MODES:
        raise ValueError(f"panels must be one of {sorted(_VALID_PANEL_MODES)}, got {panels!r}")

    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    task, is_ordinal = _resolve_task_and_ordinal(result)
    has_pair_inputs = similarities is not None and (targets is not None or deltas is not None)
    cached_density = getattr(result, "_density_cache", None)

    if panels == "auto":
        selected = ["distribution", "value", "rank"] if (has_pair_inputs or cached_density is not None) else ["value", "rank"]
    elif panels == "all":
        selected = ["distribution", "value", "rank"]
    elif panels == "profiles":
        selected = ["value", "rank"]
    else:
        selected = [panels]

    hex_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    ordinal_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    total_pairs_count: int | None = None
    use_binary_violin = task == "classification" and not is_ordinal

    if "distribution" in selected:
        if has_pair_inputs:
            pair_sim, pair_delta, detected_ordinal = _resolve_pair_arrays(
                similarities=similarities,
                targets=targets,
                deltas=deltas,
                task=task,
                class_values=class_values,
            )
            total_pairs_count = int(len(pair_sim))
            if task == "classification" and detected_ordinal:
                is_ordinal = True
                use_binary_violin = False
            if not use_binary_violin:
                if is_ordinal:
                    levels, edges, H = _discrete_ordinal_matrix(pair_sim, pair_delta, n_bins=result.n_bins)
                    if 2 <= len(levels) <= _MAX_BAND_LEVELS:
                        ordinal_data = (levels, edges, H)
                    else:
                        grid = ORDINAL_HEX_GRIDSIZE if hex_gridsize is None else int(hex_gridsize)
                        hex_data = _hexbin_cells(pair_sim, pair_delta, grid)
                else:
                    grid = REGRESSION_HEX_GRIDSIZE if hex_gridsize is None else int(hex_gridsize)
                    hex_data = _hexbin_cells(pair_sim, pair_delta, grid)
        elif cached_density is not None:
            kind = cached_density.get("kind")
            if kind == "hexbin":
                hex_data = (
                    cached_density["hex_x"],
                    cached_density["hex_y"],
                    cached_density["log10_counts"],
                )
                total_pairs_count = int(cached_density["total_pairs"])
                use_binary_violin = False
            elif kind == "ordinal":
                ordinal_data = (
                    cached_density["levels"],
                    cached_density["edges"],
                    cached_density["counts"],
                )
                total_pairs_count = int(cached_density["counts"].sum())
                is_ordinal = True
                use_binary_violin = False
            elif kind == "binary":
                use_binary_violin = True
        elif not use_binary_violin:
            raise ValueError(
                "panels='distribution' or 'all' requires similarities and targets/deltas "
                "for regression and ordinal classification"
            )

    if y_label is None:
        if task == "regression":
            resolved_y_label = "Scaled endpoint difference"
        elif is_ordinal:
            resolved_y_label = "Normalized class distance"
        else:
            resolved_y_label = "Class mismatch rate"
    else:
        resolved_y_label = y_label

    if vmax is not None:
        dist_vmax = float(vmax)
        profile_vmax = float(vmax)
    else:
        if ordinal_data is not None:
            pos_counts = ordinal_data[2][ordinal_data[2] > 0]
            dist_vmax = max(1.0, float(np.max(np.log10(pos_counts)))) if pos_counts.size > 0 else 1.0
        elif hex_data is not None:
            dist_vmax = max(1.0, float(np.max(hex_data[2])))
        else:
            dist_vmax = 1.0
        prof_max = 1.0
        for key in selected:
            if key in {"value", "rank"}:
                prof = result.raw.profile if key == "value" else result.percentile.profile
                occ = np.asarray(prof.counts, dtype=float)
                occ = occ[occ > 0]
                if occ.size > 0:
                    prof_max = max(prof_max, float(np.max(np.log10(occ))))
        profile_vmax = prof_max

    has_labeled_ordinal = ordinal_data is not None and len(ordinal_data[0]) <= _MAX_LABELED_ORDINAL_LEVELS
    has_density_colorbar = ordinal_data is not None or hex_data is not None
    n_panels = len(selected)
    top_margin = 0.78 if title else (0.87 if show_title else 0.96)
    if n_panels == 1:
        fig_w = PANEL_SIZE[0]
        if selected[0] == "distribution" and has_labeled_ordinal:
            left_margin = 0.275
        elif selected[0] == "distribution" and use_binary_violin:
            left_margin = 0.235
        else:
            left_margin = 0.175
        right_margin = 0.96 if (selected[0] == "distribution" and has_density_colorbar) else 0.975
        wspace = 0.0
    elif n_panels == 2:
        fig_w = PANEL_SIZE[0] * 2.0
        left_margin = 0.105
        right_margin = 0.985
        wspace = 0.30
    else:
        fig_w = PANEL_SIZE[0] * 3.0
        if has_labeled_ordinal:
            left_margin = 0.102
        elif use_binary_violin:
            left_margin = 0.088
        else:
            left_margin = 0.070
        right_margin = 0.988
        wspace = 0.35 if has_density_colorbar else 0.31

    fig_h = PANEL_SIZE[1] + (0.28 if title else 0.0)

    with plt.rc_context(_style_params(font_manager)):
        fig = plt.figure(figsize=(fig_w, fig_h))
        gs = fig.add_gridspec(
            1,
            n_panels,
            left=left_margin,
            right=right_margin,
            bottom=0.205,
            top=top_margin,
            wspace=wspace,
        )

        for idx, panel_name in enumerate(selected):
            if panel_name == "distribution":
                if use_binary_violin:
                    _draw_binary_violin(
                        fig,
                        gs[idx],
                        result.raw.profile,
                        x_label=x_label,
                        show_title=show_title,
                    )
                elif ordinal_data is not None:
                    ax = fig.add_subplot(gs[idx])
                    _draw_ordinal_density(
                        fig,
                        ax,
                        ordinal_data[0],
                        ordinal_data[1],
                        ordinal_data[2],
                        vmax=dist_vmax,
                        x_label=x_label,
                        y_label=resolved_y_label,
                        show_title=show_title,
                    )
                else:
                    assert hex_data is not None
                    ax = fig.add_subplot(gs[idx])
                    _draw_pair_density(
                        fig,
                        ax,
                        hex_data[0],
                        hex_data[1],
                        hex_data[2],
                        vmax=dist_vmax,
                        x_label=x_label,
                        y_label=resolved_y_label,
                        show_title=show_title,
                        total_pairs=total_pairs_count,
                    )
            else:
                ax = fig.add_subplot(gs[idx])
                prof = result.raw.profile if panel_name == "value" else result.percentile.profile
                _draw_profile_panel(
                    ax,
                    prof,
                    panel_name,
                    task=task,
                    vmax=profile_vmax,
                    y_label=resolved_y_label,
                    show_title=show_title,
                )

        if title:
            fig.suptitle(title, fontsize=PANEL_TITLE_SIZE + 0.5, weight="bold", y=0.965)

        if save_path is not None:
            dest = Path(save_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(dest, dpi=dpi)

    if close is None:
        close = save_path is not None
    if close:
        plt.close(fig)
    return fig
