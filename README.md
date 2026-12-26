# SARVI

**SARVI** (*Structure–Activity Relationship Validation Index*) is a lightweight, representation-agnostic Python package (`numpy`, `scipy`, and `matplotlib`) that quantifies how strongly pairwise target-property differences decrease as molecular similarity increases across a molecular similarity space.

SARVI operates directly on pairwise similarities rather than raw feature coordinates or trained predictive models, allowing binary fingerprints, continuous physicochemical descriptors, and learned embeddings to be evaluated on a shared framework for both **regression** and **classification** (binary and ordinal) tasks.

---

## Installation

```bash
pip install sarvi
```

Or install directly from source:

```bash
git clone https://github.com/lamininA1/SARVI.git
cd SARVI
pip install .
```

---

## Formulation Overview

Given all $N(N - 1) / 2$ unordered molecular pairs with similarities $s_{ij} \in [0, 1]$ and target differences $\delta_{ij}$ ($`\delta_{ij} = |y_i - y_j|`$ for scaled regression targets; $`\delta_{ij} = \mathbf{1}[y_i \neq y_j]`$ for binary classification; $`\delta_{ij} = |v(y_i) - v(y_j)| / (v_{\max} - v_{\min}) \in [0, 1]`$ for ordinal classification via `class_values`), SARVI constructs two complementary profiles:

1. **Similarity-value profile** (`value_profile` / `raw`): `n_bins` (default `100`) equal-width bins over $[0, 1]$. Empty bins are skipped.
2. **Similarity-rank profile** (`rank_profile` / `percentile`): `n_bins` (default `100`) equal-count rank bins over sorted pairs, keeping tied similarities intact in the same bin.

Within each occupied bin, $\delta_{ij}$ is summarized by the **median** for regression endpoints (`reducer='median'`), the **mean** for classification (`reducer='mean'`: class mismatch rate for binary, mean normalized class distance for ordinal), or the **mean** when evaluating continuous physicochemical property preservation (`task='regression', reducer='mean'`).

SARVI combines four interpretable factors:

$$
\text{SARVI} = D \cdot \frac{A_{\text{value}} S_{\text{value}} + A_{\text{rank}} S_{\text{rank}}}{2} \cdot P
$$

- **Direction ($D \in \{-1, 0, +1\}$)**: $`\mathrm{sgn}\left(-(\rho_{\text{value}} + \rho_{\text{rank}}) / 2\right)`$, where $\rho_q$ is the Spearman rank correlation between bin position and bin summary difference. $D = +1$ indicates decreasing target difference with increasing similarity.
- **Edge-drop amplitude ($A_q$)**: $`|\tilde{z}_{q,\text{low}} - \tilde{z}_{q,\text{high}}|`$, the absolute difference between the medians of the first and last up to `edge_bins` (default `10`) occupied bins.
- **Profile stability ($S_q$)**: $`L_{\text{chord}, q} / L_{\text{path}, q}`$, the Euclidean chord-to-path length ratio across occupied bins.
- **Pair density ($P$)**: $`1 - \frac{1}{N_{\text{pair}}} \sum_{i < j} s_{ij}^{\gamma}`$ (default $\gamma = 3$), penalizing representations that assign uniformly high similarity to nearly all pairs.

---

## Quick Start

### Preparing the Feature Matrix (`X`) and Targets (`y`)

In SARVI, a molecule table splits into two aligned inputs (in the **exact same molecule row order**):

- **Feature columns (`X`, shape `(N, D)`)**: numeric descriptor or fingerprint columns (exclude ID, SMILES, and target columns). `X` is used to compute pairwise molecular similarity $s_{ij}$ (**profile x-axis**).
- **Target column (`y`, shape `(N,)`)**: the endpoint or property column. `y` is used to compute pairwise target difference $\delta_{ij}$ (**profile y-axis**).

**Example 1 — Binary fingerprint + biological endpoint CSV (`fingerprints_endpoint.csv`)** (illustrative values)

| `mol_id` | `fp_0` | `fp_1` | `fp_2` | `fp_3` | `pIC50` | `label` | `grade` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `M1` | 1 | 0 | 1 | 0 | 5.42 | `inactive` | `NC` |
| `M2` | 1 | 0 | 1 | 1 | 5.18 | `inactive` | `2` |
| `M3` | 0 | 1 | 0 | 1 | 7.65 | `active` | `1B` |
| `M4` | 0 | 1 | 1 | 1 | 7.40 | `active` | `1A` |

**Example 2 — Continuous descriptors + biological endpoint CSV (`descriptors_endpoint.csv`)** (illustrative values)

| `mol_id` | `MolWt` | `TPSA` | `HBD` | `SLogP` | `pIC50` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M1` | 180.16 | 63.60 | 1 | 1.31 | 5.42 |
| `M2` | 151.16 | 49.33 | 2 | 1.35 | 5.18 |
| `M3` | 206.28 | 37.30 | 1 | 3.07 | 7.65 |
| `M4` | 194.19 | 61.82 | 0 | −1.03 | 7.40 |

`sarvi.scale_features(X)` min–max scales continuous or count columns to `[0, 1]` while leaving binary `{0, 1}` matrices untouched (so `generalized_tanimoto` reduces to standard Tanimoto).

```python
import pandas as pd

df = pd.read_csv("fingerprints_endpoint.csv")
feature_cols = ["fp_0", "fp_1", "fp_2", "fp_3"]  # exclude mol_id, SMILES, and target columns
X = df[feature_cols].to_numpy(dtype=float)       # (N, D) -> pairwise similarity s_ij (profile x-axis)
y_raw = df["pIC50"].to_numpy(dtype=float)        # (N,)   -> pairwise difference delta_ij (profile y-axis)
```

### 1. Regression Endpoint Evaluation

The self-contained example below uses synthetic `(N, D)` features `X` and `(N,)` targets `y_raw` in the same layout as the tables above.

> **Important (Regression Target Scaling):** `calculate_sarvi` does **not** rescale regression targets automatically because scaling scope depends on study design (e.g., training-set min–max vs. standalone test-set min–max, or `np.log1p` pre-transformation for heavily skewed endpoints). Scale continuous regression targets to $[0, 1]$ with `minmax_scale` first.

```python
import numpy as np
import sarvi

# Example feature matrix (N molecules x D features) and continuous endpoint y
rng = np.random.default_rng(42)
X = rng.random((200, 64))
y_raw = X[:, 0] * 10.0 + rng.normal(0, 1.0, size=200)

# 1) Preprocess features ([0, 1] column min-max; binary {0, 1} matrices are kept unchanged)
X_scaled = sarvi.scale_features(X)

# 2) Compute condensed pairwise generalized Tanimoto similarities of length N*(N-1)//2
sim = sarvi.generalized_tanimoto(X_scaled)

# 3) Scale regression endpoint to [0, 1] and compute SARVI
y_scaled = sarvi.minmax_scale(y_raw)
result = sarvi.calculate_sarvi(sim, y_scaled, task="regression")

print(f"SARVI: {result.score:.4f} (D={result.direction}, P={result.pair_density:.4f})")
print(result.to_dict())
```

`calculate_sarvi` accepts **either** a symmetric `N x N` similarity matrix (diagonal ignored) **or** a 1D condensed upper-triangle vector of length `N * (N - 1) // 2` (`scipy.spatial.distance.pdist` / `np.triu_indices(N, k=1)` order).

### 2. Classification (Binary and Ordinal)

Binary and ordinal labels are both passed to `task="classification"` in the same row order as `sim`. For ordinal labels (e.g., UN GHS carcinogenicity categories: `1A` known, `1B` presumed, `2` suspected, `NC` not classified), `class_values` assigns numeric severity scores and normalizes them to `[0, 1]` over the full mapping range:

| `mol_id` | `label` (binary) | `grade` (GHS carcinogenicity) | `class_values` score | Normalized `[0, 1]` |
| --- | --- | --- | ---: | ---: |
| `M4` | `active` | `1A` | 4 | 1.000 |
| `M3` | `active` | `1B` | 3 | 0.667 |
| `M2` | `inactive` | `2` | 2 | 0.333 |
| `M1` | `inactive` | `NC` | 1 | 0.000 |

```python
# Binary classification (exact pair mismatch: 0 = match, 1 = mismatch)
labels = np.where(y_raw > np.median(y_raw), "active", "inactive")
cls_result = sarvi.calculate_sarvi(sim, labels, task="classification")
print(f"Binary classification SARVI: {cls_result.score:.4f}")

# Ordinal classification: UN GHS carcinogenicity grades via `class_values`
# (normalized to [0, 1] over the full mapping range even if a split omits a class)
grades = np.array(["NC", "2", "1B", "1A"])[np.digitize(y_raw, bins=[3, 6, 9])]
ord_result = sarvi.calculate_sarvi(
    sim,
    grades,
    task="classification",
    class_values={"1A": 4, "1B": 3, "2": 2, "NC": 1},
)
print(f"Ordinal classification SARVI: {ord_result.score:.4f}")

# Equal-spaced shorthand using an ordered sequence of labels
ord_seq = sarvi.calculate_sarvi(
    sim,
    grades,
    task="classification",
    class_values=["NC", "2", "1B", "1A"],
)

# Custom normalized pairwise class distances in [0, 1] via score_pairs
i, j = np.triu_indices(len(grades), k=1)
score_map = {"1A": 4, "1B": 3, "2": 2, "NC": 1}
custom_delta = np.abs(
    np.array([score_map[g] for g in grades[i]]) - np.array([score_map[g] for g in grades[j]])
) / 3.0
custom_ord = sarvi.score_pairs(sim, custom_delta, task="classification")
```

### 3. Physicochemical Property Relevance and Preservation

`prop` is a single `(N,)` descriptor column aligned with the same `N` molecules as `sim` and `y_scaled`:

| `mol_id` | `SLogP` (`prop`) | `pIC50_scaled` |
| --- | ---: | ---: |
| `M1` | 1.31 | 0.097 |
| `M2` | 1.35 | 0.000 |
| `M3` | 3.07 | 1.000 |
| `M4` | −1.03 | 0.899 |

```python
prop = X[:, 0]

# Relevance of a candidate property to an endpoint via Gaussian similarity
prop_sim = sarvi.gaussian_similarity(prop)  # exp(-(v_i - v_j)^2 / (2 * sigma^2))
relevance = sarvi.calculate_sarvi(prop_sim, y_scaled, task="regression")

# Preservation of a continuous property in representation similarity space (mean reducer)
prop_scaled = sarvi.minmax_scale(prop)
preservation = sarvi.calculate_sarvi(sim, prop_scaled, task="regression", reducer="mean")
```

### 4. Customizing Profile Resolution and Pair-Density Penalty

All empirical defaults (`n_bins=100`, `edge_bins=10`, `density_exponent=3`, `use_pair_density=True`) can be adjusted, or the pair-density factor can be excluded (`use_pair_density=False`, fixing $P = 1$):

```python
# Adjust exponent or disable pair-density penalty (D * mean(A * S) only)
no_penalty = sarvi.calculate_sarvi(sim, y_scaled, task="regression", use_pair_density=False)
custom = sarvi.calculate_sarvi(
    sim,
    y_scaled,
    task="regression",
    n_bins=50,
    edge_bins=5,
    density_exponent=2.0,
)
```

> Scores should only be compared across representations evaluated under the **same** dataset, target scaling, and parameter settings. Always report non-default settings alongside SARVI values.

### 5. Plotting Profiles (PNG / PDF)

`result.plot(...)` and `sarvi.plot_profiles(...)` render publication-grade figures matching Figures 3 and 4 of the SARVI manuscript (TrueType editable PDF text with `pdf.fonttype = 42`, Arial/Liberation Sans fallback, quantile bands for regression profiles, binary match/mismatch violin + dominance strip for binary classification, discrete distance-level `inferno_r` density bands on `[0, 1]` with per-level and total pair counts for ordinal classification, and total `n=` pair counts shown on the distribution panel):

```python
# 2-panel profile plot (value + rank profiles) from result alone
result.plot(save_path="sarvi_profile.png", dpi=300)

# 3-panel manuscript-style PDF (pair density + value profile + rank profile)
sarvi.plot_profiles(
    result,
    similarities=sim,
    targets=y_scaled,
    x_label="Tanimoto similarity",
    save_path="sarvi_profile.pdf",
)

# Binary classification 3-panel (pair distribution violin + value + rank)
cls_result.plot(panels="all", save_path="sarvi_cls_profile.pdf")

# Ordinal classification 3-panel (pass class_values when providing targets)
ord_result.plot(
    similarities=sim,
    targets=grades,
    class_values={"1A": 4, "1B": 3, "2": 2, "NC": 1},
    save_path="sarvi_ordinal_profile.png",
)
```

Use `panels` to select `"auto"` (default: 3 panels if raw pair inputs are passed, otherwise 2), `"all"`, `"profiles"`, `"distribution"`, `"value"`, or `"rank"`. Matplotlib is imported lazily when plotting is called.

### 6. Execution Modes: CPU, GPU, Block Streaming, and Manuscript Code

All execution modes evaluate **100% of unordered pairs** (no subsampling). Benchmarks below were measured on an NVIDIA GeForce RTX 4070 Ti SUPER (WSL2); the ~5k points correspond to real TDC benchmarks (`AMES`, `LD50_Zhu`), and 10k–100k points use synthetic binary fingerprints (`D = 1,024–2,048`):

![SARVI execution mode memory and runtime scaling](https://raw.githubusercontent.com/lamininA1/SARVI/main/assets/benchmark_scaling.png)

- **Exact CPU** (`calculate_sarvi` / `score_pairs`, `device="cpu"`): bit-exact `mergesort`, $O(N^2)$ RAM, NumPy + SciPy only — best for $N \lesssim 5{,}000$.
- **Exact CUDA GPU** (`calculate_sarvi` / `score_pairs`, `device="cuda"`): bit-exact (`TF32` off, `torch.cuda.empty_cache()` cleanup), 5–15× faster — best for $N \lesssim 15{,}000$.
- **CPU / CUDA Block Streaming** (`calculate_sarvi_from_features(..., device="cpu" | "cuda")`): $O(N)$ memory (up to $N=50{,}000$ in `1.07 GiB` RAM / `5.8 min` on CPU, and $N=100{,}000$ / 5.0B pairs in **`583 MiB` VRAM / `27.2 s`** on GPU with `0 B` retained) and direct 3-panel `result.plot()`. Pair density ($P$), binary `raw100`, regression hexbin, and ordinal density matrices are **exact**; `p100` rank edges (`sim_hist_bins=65536`) and regression quantiles (`delta_hist_bins=4096`) have histogram quantization error `~10⁻⁶` (classification) / `~5×10⁻⁵` (regression).
- **Manuscript Benchmark Code** (separate `SARVI_paper_code` archive): reproduces all 25 representations, 12 TDC datasets, ROGI-XD, AUC-SALI, read-across, and D-MPNN pipelines (`float32` pair caches match `sarvi.score_pairs` to `0.000e+00`).

```python
# Exact GPU acceleration (PyTorch optional: pip install sarvi[gpu])
sim_gpu = sarvi.generalized_tanimoto(X_scaled, dtype=np.float32, device="cuda")
exact_gpu = sarvi.calculate_sarvi(sim_gpu, y_scaled, task="regression", device="cuda")

# O(N)-memory 2-pass block streaming on CPU (NumPy only) or CUDA GPU
stream_res = sarvi.calculate_sarvi_from_features(
    X_scaled,
    y_scaled,
    task="regression",
    device="cpu",  # or "cuda" / "auto"
)
stream_res.plot(save_path="sarvi_3panel.pdf")  # 3 panels directly, no pair arrays needed
```

PyTorch is imported lazily only when `device != "cpu"`, so CPU-only workflows incur zero startup overhead.

---

## Edge Cases, Limitations, and Scale Notes

- **Undefined / degenerate profiles (`errors='raise'` vs. `errors='nan'`)**:
  If a dataset has fewer than `n_bins` molecular pairs, fewer than 3 occupied bins, or zero variation across occupied bin centers, `calculate_sarvi` and `score_pairs` raise `sarvi.UndefinedProfileError` (a subclass of `ValueError`) rather than silently returning `0.0`. When benchmarking many representations in batch, pass `errors="nan"` to receive a `SARVIResult` with `np.nan` metrics on degenerate profiles (structural input errors such as out-of-range similarities or `NaN` targets always raise `ValueError`).
- **Low occupied-bin counts (`<= edge_bins`)**:
  When a discrete or heavily tied representation produces `k <= edge_bins` occupied bins (`3 <= k <= 10` under default `edge_bins=10`), `edge_n = min(edge_bins, k)` covers all occupied bins at both ends, making `amplitude == 0.0` (and thus that profile's $`A_q S_q = 0`$) even if Spearman correlation is non-zero. Inspect `result.value_profile` and `result.rank_profile` when evaluating coarse integer-valued representations.
- **Opposing or zero profile directions (`SARVIWarning`)**:
  Because $D$ takes the sign of $`-(\rho_{\text{value}} + \rho_{\text{rank}}) / 2`$, `sarvi.SARVIWarning` is emitted automatically whenever `value_rho * rank_rho <= 0` (opposing signs, exact `D == 0` cancellation, or either profile having `rho == 0`). Check `result.value_profile.rho` and `result.rank_profile.rho` alongside `result.score`; use Python's `warnings.filterwarnings("ignore", category=sarvi.SARVIWarning)` to suppress in batch runs if desired.
- **Classification scope**:
  `task="classification"` supports both exact pair mismatch (`class_values=None`, default for binary or nominal labels) and distance-based ordinal classification (`class_values` mapping `{label: score}` or ordered label sequence, normalized to $[0, 1]$, or precomputed distances in $[0, 1]$ via `score_pairs`). Empirical validation in the accompanying SARVI study covers **regression and binary classification** only; for ordinal endpoints, explicitly report your `class_values` scale and `reducer` choice and validate them on the target domain.
- **Dataset size and memory**:
  Materializing pairwise vectors scales as $O(N^2)$ (`N = 10,000` $\approx 5 \times 10^7$ pairs, ~400 MB per `float64` array; `N = 50,000` requires ~28 GB peak for exact sorting). For large datasets (`N > 10,000`), use `calculate_sarvi_from_features(..., device="cpu" | "cuda")` for $O(N)$-memory 2-pass block streaming (including direct 3-panel plotting via `result.plot()`), or pass `dtype=np.float32` condensed similarity vectors when exact sorting is required.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

---

## Reproducing the Manuscript

This repository provides only the standalone `sarvi` calculation library. Full benchmarking pipelines (25 molecular representations, ROGI-XD, AUC-SALI, held-out read-across, and property-conditioned D-MPNN representation learning) and curated datasets are archived separately; see the accompanying article's *Availability of data and materials* section.

## License

Released under the [MIT License](LICENSE).
