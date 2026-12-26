"""Unit tests for the standalone sarvi package."""

from __future__ import annotations

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sarvi  # noqa: E402
from sarvi import (  # noqa: E402
    Profile,
    SARVIWarning,
    UndefinedProfileError,
    calculate_sarvi,
    calculate_sarvi_from_features,
    direction_sign,
    gaussian_similarity,
    generalized_tanimoto,
    minmax_scale,
    plot_profiles,
    scale_features,
    score_pairs,
    score_profiles,
)


class SARVIPackageTests(unittest.TestCase):
    def test_direction_combines_correlations_before_sign(self):
        self.assertEqual(direction_sign(-0.8, 0.2), 1)
        self.assertEqual(direction_sign(0.8, -0.2), -1)
        self.assertEqual(direction_sign(-0.3, 0.3), 0)
        for value in (np.nan, np.inf, 1.1):
            with self.assertRaises(ValueError):
                direction_sign(value, 0)

    def test_sign_not_correlation_magnitude(self):
        x = np.linspace(0.01, 0.99, 100)
        y = 1 - x + 0.05 * np.sin(np.arange(100))
        result = score_profiles(
            Profile(x, y, np.ones(100)),
            Profile(x, y, np.ones(100)),
            pair_density=0.8,
        )
        self.assertEqual(result.direction, 1)
        self.assertNotEqual(result.direction_correlation, 1)
        self.assertAlmostEqual(result.score, result.raw.amplitude * result.raw.stability * 0.8)
        self.assertIs(result.value_profile, result.raw)
        self.assertIs(result.rank_profile, result.percentile)

    def test_negative_direction(self):
        sim = np.linspace(0, 1, 1000)
        self.assertLess(score_pairs(sim, sim, task="regression").score, 0)

    def test_ties_are_not_split(self):
        sim = np.repeat(np.linspace(0, 1, 25), 20)
        result = score_pairs(sim, 1 - sim, task="regression")
        self.assertEqual(len(result.percentile.profile.x), 25)
        np.testing.assert_array_equal(result.percentile.profile.counts, 20)

    def test_order_invariance(self):
        rng = np.random.default_rng(42)
        sim, delta = rng.random(1000), rng.random(1000)
        result = score_pairs(sim, delta, task="regression")
        order = rng.permutation(len(sim))
        self.assertEqual(result.score, score_pairs(sim[order], delta[order], task="regression").score)

    def test_matrix_and_condensed_pairs_agree(self):
        rng = np.random.default_rng(42)
        values = rng.random((30, 30))
        matrix = (values + values.T) / 2
        targets = rng.random(30)
        i, j = np.triu_indices(30, k=1)
        condensed = matrix[i, j]

        res_matrix = calculate_sarvi(matrix, targets, task="regression")
        res_condensed = calculate_sarvi(condensed, targets, task="regression")
        res_pairs = score_pairs(condensed, np.abs(targets[i] - targets[j]), task="regression")

        self.assertEqual(res_matrix.score, res_condensed.score)
        self.assertEqual(res_matrix.score, res_pairs.score)
        np.fill_diagonal(matrix, np.nan)
        self.assertEqual(res_matrix.score, calculate_sarvi(matrix, targets, task="regression").score)

    def test_string_labels(self):
        rng = np.random.default_rng(44)
        matrix = rng.random((40, 40))
        matrix = (matrix + matrix.T) / 2
        strings = np.array(["active", "inactive"] * 20)
        a = calculate_sarvi(matrix, strings, task="classification")
        b = calculate_sarvi(matrix, strings == "active", task="classification")
        self.assertEqual(a.score, b.score)

    def test_tunable_hyperparameters_and_pair_density_exclusion(self):
        rng = np.random.default_rng(7)
        sim = rng.random(500)
        delta = np.clip(1.0 - sim + 0.1 * rng.normal(size=500), 0.0, 1.0)

        default_res = score_pairs(sim, delta, task="regression")
        no_density = score_pairs(sim, delta, task="regression", use_pair_density=False)
        none_exp = score_pairs(sim, delta, task="regression", density_exponent=None)

        self.assertEqual(no_density.pair_density, 1.0)
        self.assertFalse(no_density.use_pair_density)
        self.assertIsNone(no_density.density_exponent)
        self.assertAlmostEqual(no_density.score, default_res.direction * default_res.profile_strength)
        self.assertEqual(no_density.score, none_exp.score)

        # Stronger exponent increases P = 1 - mean(s^gamma) for s in (0, 1)
        exp2 = score_pairs(sim, delta, task="regression", density_exponent=2)
        exp4 = score_pairs(sim, delta, task="regression", density_exponent=4)
        self.assertLess(exp2.pair_density, default_res.pair_density)
        self.assertGreater(exp4.pair_density, default_res.pair_density)

        # Custom n_bins and edge_bins
        custom = score_pairs(sim, delta, task="regression", n_bins=50, edge_bins=5)
        self.assertEqual(custom.n_bins, 50)
        self.assertEqual(custom.edge_bins, 5)
        self.assertEqual(len(custom.raw.profile.x), 50)

    def test_reducer_mean_for_property_preservation(self):
        rng = np.random.default_rng(13)
        sim = rng.random(600)
        # Skewed delta so median != mean within bins
        delta = (1.0 - sim) ** 3
        med_res = score_pairs(sim, delta, task="regression", reducer="median")
        mean_res = score_pairs(sim, delta, task="regression", reducer="mean")
        auto_res = score_pairs(sim, delta, task="regression", reducer="auto")
        self.assertEqual(med_res.score, auto_res.score)
        self.assertNotAlmostEqual(med_res.score, mean_res.score)

    def test_errors_nan_vs_raise(self):
        # Degenerate profiles: UndefinedProfileError (a ValueError) on 'raise', NaN SARVIResult on 'nan'
        degenerate_cases = [
            (np.linspace(0, 1, 99), np.linspace(1, 0, 99), "regression"),  # fewer than n_bins pairs
            (np.linspace(0, 1, 150), np.ones(150), "regression"),          # constant delta
            (np.full(150, 0.5), np.linspace(0, 1, 150), "regression"),     # single occupied bin
        ]
        for sim, delta, task in degenerate_cases:
            with self.assertRaises(UndefinedProfileError):
                score_pairs(sim, delta, task=task, errors="raise")
            nan_res = score_pairs(sim, delta, task=task, errors="nan")
            self.assertTrue(np.isnan(nan_res.score))
            self.assertTrue(np.isnan(nan_res.direction))
            self.assertTrue(np.isnan(nan_res.profile_strength))
            self.assertIn("score", nan_res.to_dict())

        # Structural input violations must ALWAYS raise ValueError even when errors='nan'
        invalid_structural = [
            (np.linspace(-0.1, 1, 150), np.ones(150), "regression"),
            (np.linspace(0, 1, 150), np.arange(150, dtype=float), "classification"),
            (np.linspace(0, 1, 150), np.full(150, np.nan), "regression"),
        ]
        for sim, delta, task in invalid_structural:
            with self.assertRaises(ValueError):
                score_pairs(sim, delta, task=task, errors="nan")

    def test_to_dict_flat_keys(self):
        sim = np.linspace(0.01, 0.99, 200)
        delta = 1.0 - sim
        d = score_pairs(sim, delta, task="regression").to_dict()
        expected_keys = {
            "score", "direction", "direction_correlation", "profile_strength", "pair_density",
            "value_rho", "value_amplitude", "value_stability", "value_edge_drop",
            "rank_rho", "rank_amplitude", "rank_stability", "rank_edge_drop",
            "n_bins", "edge_bins", "density_exponent", "use_pair_density",
        }
        self.assertEqual(set(d.keys()), expected_keys)

    def test_similarity_and_scaling_utilities(self):
        # Binary features -> scale_features leaves {0, 1} intact, generalized_tanimoto == Tanimoto
        binary = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=float)
        np.testing.assert_array_equal(scale_features(binary), binary)
        sim_bin = generalized_tanimoto(binary)
        # Pair (0, 1): 1 / (2 + 2 - 1) = 1/3; (0, 2): 0 / 2 = 0; (1, 2): 0; zero-zero test separately
        np.testing.assert_allclose(sim_bin, [1.0 / 3.0, 0.0, 0.0], atol=1e-12)

        zero_pair = generalized_tanimoto(np.zeros((2, 4)), zero_vector_similarity=1.0)
        np.testing.assert_allclose(zero_pair, [1.0])

        # Continuous features with a constant column + test clipping
        train_x = np.array([[0.0, 5.0, -2.0], [10.0, 5.0, 2.0], [5.0, 5.0, 0.0]])
        test_x = np.array([[-5.0, 9.0, 4.0]])
        scaled_train = scale_features(train_x)
        np.testing.assert_allclose(scaled_train[:, 1], 0.0)
        scaled_test = scale_features(test_x, reference=train_x, clip=True)
        np.testing.assert_allclose(scaled_test, [[0.0, 0.0, 1.0]])

        # minmax_scale 1D + constant rejection
        y = np.array([2.0, 4.0, 6.0])
        np.testing.assert_allclose(minmax_scale(y), [0.0, 0.5, 1.0])
        with self.assertRaises(ValueError):
            minmax_scale([3.0, 3.0, 3.0])

        # Gaussian similarity: 1D matches 2D single-column
        v = np.array([0.0, 1.0, 2.0, 4.0])
        g1 = gaussian_similarity(v)
        g2 = gaussian_similarity(v[:, None])
        np.testing.assert_allclose(g1, g2, atol=1e-12)
        self.assertTrue(np.all((g1 > 0.0) & (g1 <= 1.0)))

        # End-to-end integration with calculate_sarvi
        rng = np.random.default_rng(99)
        feats = scale_features(rng.normal(size=(40, 8)))
        pair_sim = generalized_tanimoto(feats)
        targets = minmax_scale(feats[:, 0] + 0.1 * rng.normal(size=40))
        end_to_end = calculate_sarvi(pair_sim, targets, task="regression")
        self.assertTrue(np.isfinite(end_to_end.score))
        self.assertEqual(sarvi.__version__, "0.1.0")

    def test_classification_ordinal_binary_matches_default(self):
        rng = np.random.default_rng(51)
        feats = scale_features(rng.normal(size=(50, 8)))
        sim = generalized_tanimoto(feats)
        labels = np.where(feats[:, 0] > 0.5, "active", "inactive")

        default_res = calculate_sarvi(sim, labels, task="classification")
        map_res = calculate_sarvi(
            sim, labels, task="classification", class_values={"active": 1, "inactive": 0}
        )
        seq_res = calculate_sarvi(
            sim, labels, task="classification", class_values=["inactive", "active"]
        )

        self.assertEqual(default_res.score, map_res.score)
        self.assertEqual(default_res.score, seq_res.score)

    def test_classification_ordinal_class_values(self):
        rng = np.random.default_rng(52)
        feats = scale_features(rng.normal(size=(60, 8)))
        sim = generalized_tanimoto(feats)
        ranks = np.digitize(feats[:, 0], bins=[0.25, 0.5, 0.75])
        grades = np.array(["NC", "2", "1B", "1A"])[ranks]

        mapping = {"1A": 4, "1B": 3, "2": 2, "NC": 1}
        res_map = calculate_sarvi(sim, grades, task="classification", class_values=mapping)
        res_seq = calculate_sarvi(
            sim, grades, task="classification", class_values=["NC", "2", "1B", "1A"]
        )
        res_rev = calculate_sarvi(
            sim, grades, task="classification", class_values=["1A", "1B", "2", "NC"]
        )
        self.assertEqual(res_map.score, res_seq.score)
        self.assertAlmostEqual(res_map.score, res_rev.score, places=15)

        # Non-uniform custom severity scores
        nonuniform = {"1A": 10, "1B": 4, "2": 2, "NC": 1}
        i, j = np.triu_indices(len(grades), k=1)
        expected_nu = np.abs(
            np.array([nonuniform[g] for g in grades[i]]) - np.array([nonuniform[g] for g in grades[j]])
        ) / 9.0
        res_nu = calculate_sarvi(sim, grades, task="classification", class_values=nonuniform)
        res_nu_pairs = score_pairs(sim, expected_nu, task="classification")
        self.assertEqual(res_nu.score, res_nu_pairs.score)
        self.assertNotAlmostEqual(res_map.score, res_nu.score)

        # Missing intermediate class ('1B' absent) still preserves denominator 4 - 1 = 3
        sparse = np.where(feats[:, 0] > 0.5, "1A", "2")
        expected_sparse = np.abs(
            np.array([mapping[g] for g in sparse[i]]) - np.array([mapping[g] for g in sparse[j]])
        ) / 3.0
        res_sparse = calculate_sarvi(sim, sparse, task="classification", class_values=mapping)
        res_sparse_expected = score_pairs(sim, expected_sparse, task="classification")
        res_sparse_binary = calculate_sarvi(sim, sparse, task="classification")
        self.assertEqual(res_sparse.score, res_sparse_expected.score)
        self.assertNotAlmostEqual(res_sparse.score, res_sparse_binary.score)

        # reducer='auto' defaults to 'mean' and differs from 'median'
        res_mean = calculate_sarvi(sim, grades, task="classification", class_values=mapping, reducer="mean")
        res_median = calculate_sarvi(sim, grades, task="classification", class_values=mapping, reducer="median")
        self.assertEqual(res_map.score, res_mean.score)
        self.assertNotAlmostEqual(res_mean.score, res_median.score)

    def test_classification_ordinal_validation_errors(self):
        rng = np.random.default_rng(53)
        feats = scale_features(rng.normal(size=(20, 6)))
        mat_sim = generalized_tanimoto(feats)
        grades = np.array(["1A", "1B", "2", "NC"] * 5)
        num_targets = np.array([1, 2, 3, 4] * 5, dtype=float)
        mapping = {"1A": 4, "1B": 3, "2": 2, "NC": 1}

        # class_values rejected for regression
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, num_targets, task="regression", class_values=mapping)
        # Bare string, < 2 levels, duplicate sequence labels
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values="1A1B")
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values=["1A"])
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values=["1A", "1A", "NC"])
        # Constant, boolean, or non-numeric mapping values
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values={"1A": 1, "1B": 1, "2": 1, "NC": 1})
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values={"1A": True, "1B": False, "2": 0, "NC": 0})
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values={"1A": "high", "1B": "low"})
        # Unknown label in targets
        with self.assertRaises(ValueError):
            calculate_sarvi(mat_sim, grades, task="classification", class_values={"1A": 2, "NC": 1})
        # Constant targets with valid multi-level class_values -> UndefinedProfileError / NaN
        with self.assertRaises(UndefinedProfileError):
            calculate_sarvi(mat_sim, np.full(20, "1A"), task="classification", class_values=mapping, errors="raise")
        nan_res = calculate_sarvi(mat_sim, np.full(20, "1A"), task="classification", class_values=mapping, errors="nan")
        self.assertTrue(np.isnan(nan_res.score))
        # score_pairs allows [0, 1] floats and rejects < 0 or > 1
        sim = rng.random(150)
        self.assertTrue(np.isfinite(score_pairs(sim, rng.random(150), task="classification").score))
        with self.assertRaises(ValueError):
            score_pairs(sim, -np.ones(150), task="classification", errors="nan")
        with self.assertRaises(ValueError):
            score_pairs(sim, np.full(150, 1.2), task="classification", errors="nan")

    def test_plot_profiles_png_and_pdf(self):
        rng = np.random.default_rng(77)
        feats = scale_features(rng.normal(size=(50, 8)))
        sim = generalized_tanimoto(feats)
        y_reg = minmax_scale(feats[:, 0] * 2.0 + 0.15 * rng.normal(size=50))
        y_bin = np.where(y_reg > np.median(y_reg), "active", "inactive")
        ranks = np.digitize(y_reg, bins=[0.25, 0.5, 0.75])
        y_ord = np.array(["NC", "2", "1B", "1A"])[ranks]
        mapping = {"1A": 4, "1B": 3, "2": 2, "NC": 1}

        reg_res = calculate_sarvi(sim, y_reg, task="regression")
        bin_res = calculate_sarvi(sim, y_bin, task="classification")
        ord_res = calculate_sarvi(sim, y_ord, task="classification", class_values=mapping)

        # Metadata & regression quantile bands
        self.assertEqual(reg_res.task, "regression")
        self.assertFalse(reg_res.is_ordinal)
        self.assertEqual(bin_res.task, "classification")
        self.assertFalse(bin_res.is_ordinal)
        self.assertEqual(ord_res.task, "classification")
        self.assertTrue(ord_res.is_ordinal)
        self.assertIsNone(bin_res.raw.profile.q10)
        for prof in (reg_res.raw.profile, reg_res.percentile.profile):
            occ = prof.counts > 0
            self.assertIsNotNone(prof.q10)
            self.assertTrue(np.all(np.isfinite(prof.q10[occ])))
            self.assertTrue(np.all(prof.q10[occ] <= prof.q25[occ]))
            self.assertTrue(np.all(prof.q25[occ] <= prof.q75[occ]))
            self.assertTrue(np.all(prof.q75[occ] <= prof.q90[occ]))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outputs = [
                (tmp_path / "reg_3p.png", lambda p: plot_profiles(reg_res, similarities=sim, targets=y_reg, save_path=p, dpi=150)),
                (tmp_path / "reg_3p.pdf", lambda p: plot_profiles(reg_res, similarities=sim, targets=y_reg, save_path=p)),
                (tmp_path / "reg_2p.png", lambda p: reg_res.plot(save_path=p, dpi=150)),
                (tmp_path / "bin_3p.png", lambda p: bin_res.plot(panels="all", save_path=p, dpi=150)),
                (tmp_path / "bin_3p.pdf", lambda p: plot_profiles(bin_res, similarities=sim, targets=y_bin, save_path=p)),
                (tmp_path / "ord_3p.png", lambda p: ord_res.plot(similarities=sim, targets=y_ord, class_values=mapping, save_path=p, dpi=150)),
                (tmp_path / "ord_3p.pdf", lambda p: ord_res.plot(similarities=sim, targets=y_ord, class_values=mapping, save_path=p)),
                (tmp_path / "ord_dist_only.png", lambda p: ord_res.plot(similarities=sim, targets=y_ord, class_values=mapping, panels="distribution", save_path=p, dpi=150)),
                (tmp_path / "value_only.png", lambda p: reg_res.plot(panels="value", save_path=p, dpi=150)),
                (tmp_path / "rank_only.pdf", lambda p: reg_res.plot(panels="rank", save_path=p)),
            ]
            # Verify 10-level ordinal renders discrete bands with numeric Y-ticks (<= 50 levels),
            # and continuous-float ordinal deltas (> 50 unique values) fall back cleanly to hexbin.
            levels_10 = [f"L{k}" for k in range(10)]
            y_ord10 = np.array(levels_10)[np.digitize(y_reg, bins=np.linspace(0.1, 0.9, 9))]
            ord10_res = calculate_sarvi(sim, y_ord10, task="classification", class_values=levels_10)
            outputs.append(
                (tmp_path / "ord10_discrete_bands.png", lambda p: ord10_res.plot(similarities=sim, targets=y_ord10, class_values=levels_10, save_path=p, dpi=150))
            )
            cont_deltas = np.clip(rng.random(len(sim)), 0.0, 1.0)
            ord_cont_res = score_pairs(sim, cont_deltas, task="classification")
            outputs.append(
                (tmp_path / "ord_cont_hex_fallback.png", lambda p: ord_cont_res.plot(similarities=sim, deltas=cont_deltas, save_path=p, dpi=150))
            )
            for out_path, fn in outputs:
                fn(out_path)
                self.assertTrue(out_path.is_file())
                self.assertGreater(out_path.stat().st_size, 0)
                if out_path.suffix == ".pdf":
                    self.assertTrue(out_path.read_bytes().startswith(b"%PDF"))

            # Validation errors
            with self.assertRaises(ValueError):
                reg_res.plot(panels="distribution")
            with self.assertRaises(ValueError):
                reg_res.plot(panels="invalid")
            with self.assertRaises(ValueError):
                i, j = np.triu_indices(len(y_reg), k=1)
                plot_profiles(reg_res, similarities=sim, targets=y_reg, deltas=np.abs(y_reg[i] - y_reg[j]))

    def test_gpu_parity_and_memory_cleanup(self):
        rng = np.random.default_rng(101)
        x_cont = scale_features(rng.normal(size=(80, 16)))
        x_bin = (rng.random((80, 32)) > 0.7).astype(np.float64)
        y_reg = minmax_scale(x_cont[:, 0] * 1.5 + 0.2 * rng.normal(size=80))
        y_bin = np.where(y_reg > np.median(y_reg), "active", "inactive")
        ranks = np.digitize(y_reg, bins=[0.25, 0.5, 0.75])
        y_ord = np.array(["NC", "2", "1B", "1A"])[ranks]
        mapping = {"1A": 4, "1B": 3, "2": 2, "NC": 1}

        # Invalid device names always raise ValueError
        sim_cpu = generalized_tanimoto(x_cont)
        for bad_dev in ("mps", "tpu", "cuda:abc", 123):
            with self.assertRaises(ValueError):
                calculate_sarvi(sim_cpu, y_reg, task="regression", device=bad_dev)  # type: ignore[arg-type]

        # device='auto' always returns a finite result matching CPU
        auto_res = calculate_sarvi(sim_cpu, y_reg, task="regression", device="auto")
        cpu_res = calculate_sarvi(sim_cpu, y_reg, task="regression")
        self.assertAlmostEqual(auto_res.score, cpu_res.score, places=12)

        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")

        # Warm up persistent CUDA + cuBLAS context once before checking per-call memory release
        _w = torch.zeros((4, 4), device="cuda")
        _ = _w @ _w
        del _w
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_alloc = torch.cuda.memory_allocated()

        # 1) Similarity parity (binary + continuous, float64 + float32)
        for mat, dt, atol in (
            (x_bin, np.float64, 1e-12),
            (x_bin, np.float32, 1e-6),
            (x_cont, np.float64, 1e-12),
            (x_cont, np.float32, 1e-5),
        ):
            s_cpu = generalized_tanimoto(mat, dtype=dt, device="cpu")
            s_gpu = generalized_tanimoto(mat, dtype=dt, device="cuda")
            self.assertEqual(s_gpu.dtype, dt)
            np.testing.assert_allclose(s_gpu, s_cpu, rtol=0, atol=atol)
            self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)

        g_cpu = gaussian_similarity(x_cont[:, :3], dtype=np.float64, device="cpu")
        g_gpu = gaussian_similarity(x_cont[:, :3], dtype=np.float64, device="cuda")
        np.testing.assert_allclose(g_gpu, g_cpu, rtol=0, atol=1e-12)
        self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)

        # 2) Full-pair SARVI parity (regression + quantiles, mean reducer, binary, ordinal, ties)
        for kwargs in (
            dict(targets=y_reg, task="regression"),
            dict(targets=y_reg, task="regression", reducer="mean"),
            dict(targets=y_bin, task="classification"),
            dict(targets=y_ord, task="classification", class_values=mapping),
        ):
            r_cpu = calculate_sarvi(sim_cpu, device="cpu", **kwargs)
            r_gpu = calculate_sarvi(sim_cpu, device="cuda", **kwargs)
            self.assertAlmostEqual(r_gpu.score, r_cpu.score, places=12)
            self.assertEqual(r_gpu.direction, r_cpu.direction)
            self.assertAlmostEqual(r_gpu.pair_density, r_cpu.pair_density, places=12)
            np.testing.assert_array_equal(r_gpu.raw.profile.counts, r_cpu.raw.profile.counts)
            np.testing.assert_array_equal(r_gpu.percentile.profile.counts, r_cpu.percentile.profile.counts)
            np.testing.assert_allclose(r_gpu.raw.profile.center, r_cpu.raw.profile.center, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(r_gpu.percentile.profile.center, r_cpu.percentile.profile.center, atol=1e-12, equal_nan=True)
            if kwargs["task"] == "regression":
                for q_name in ("q10", "q25", "q75", "q90"):
                    np.testing.assert_allclose(
                        getattr(r_gpu.raw.profile, q_name),
                        getattr(r_cpu.raw.profile, q_name),
                        atol=1e-12,
                        equal_nan=True,
                    )
                    np.testing.assert_allclose(
                        getattr(r_gpu.percentile.profile, q_name),
                        getattr(r_cpu.percentile.profile, q_name),
                        atol=1e-12,
                        equal_nan=True,
                    )
            self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)

        # Tied similarities parity
        sim_tied = np.repeat(np.linspace(0.0, 1.0, 25), 20)
        delta_tied = 1.0 - sim_tied
        t_cpu = score_pairs(sim_tied, delta_tied, task="regression", device="cpu")
        t_gpu = score_pairs(sim_tied, delta_tied, task="regression", device="cuda")
        self.assertAlmostEqual(t_gpu.score, t_cpu.score, places=12)
        np.testing.assert_array_equal(t_gpu.percentile.profile.counts, t_cpu.percentile.profile.counts)
        self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)

        # float32 edge-boundary parity (GPU interpolates linear quantiles in float64 vs NumPy float32)
        sim_f32 = np.linspace(0.0, 1.0, 5000, dtype=np.float32)
        del_f32 = rng.random(5000).astype(np.float32)
        f_cpu = score_pairs(sim_f32, del_f32, task="regression", device="cpu")
        f_gpu = score_pairs(sim_f32, del_f32, task="regression", device="cuda")
        self.assertAlmostEqual(f_gpu.score, f_cpu.score, places=8)
        np.testing.assert_array_equal(f_gpu.raw.profile.counts, f_cpu.raw.profile.counts)
        np.testing.assert_array_equal(f_gpu.percentile.profile.counts, f_cpu.percentile.profile.counts)
        self.assertEqual(torch.cuda.memory_allocated(), baseline_alloc)

    def test_streaming_from_features_cpu_gpu_and_plotting(self):
        rng = np.random.default_rng(202)
        x_bin = (rng.random((120, 48)) > 0.72).astype(np.float64)
        x_cont = scale_features(rng.normal(size=(120, 12)))
        y_reg = minmax_scale(x_cont[:, 0] * 1.8 + 0.15 * rng.normal(size=120))
        y_bin = np.where(y_reg > np.median(y_reg), "active", "inactive")
        ranks = np.digitize(y_reg, bins=[0.25, 0.5, 0.75])
        y_ord = np.array(["NC", "2", "1B", "1A"])[ranks]
        mapping = {"1A": 4, "1B": 3, "2": 2, "NC": 1}

        devices = ["cpu"]
        baseline_alloc = None
        torch_mod = None
        try:
            import torch

            if torch.cuda.is_available():
                torch_mod = torch
                _w = torch.zeros((4, 4), device="cuda")
                _ = _w @ _w
                del _w
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                baseline_alloc = torch.cuda.memory_allocated()
                devices.append("cuda")
        except ImportError:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for dev in devices:
                # 1) Regression (tanimoto)
                sim_r = generalized_tanimoto(x_cont, dtype=np.float64)
                exact_r = calculate_sarvi(sim_r, y_reg, task="regression")
                stream_r = calculate_sarvi_from_features(
                    x_cont, y_reg, task="regression", device=dev, block_size=32, dtype=np.float64
                )
                self.assertAlmostEqual(stream_r.pair_density, exact_r.pair_density, places=12)
                self.assertAlmostEqual(stream_r.score, exact_r.score, delta=2e-3)
                out_r = tmp_path / f"stream_reg_{dev}.png"
                stream_r.plot(save_path=out_r, dpi=120)
                self.assertTrue(out_r.is_file() and out_r.stat().st_size > 0)

                # 2) Regression (gaussian)
                sim_g = gaussian_similarity(x_cont[:, :3], dtype=np.float64)
                exact_g = calculate_sarvi(sim_g, y_reg, task="regression")
                stream_g = calculate_sarvi_from_features(
                    x_cont[:, :3], y_reg, task="regression", similarity="gaussian",
                    device=dev, block_size=32, dtype=np.float64
                )
                self.assertAlmostEqual(stream_g.pair_density, exact_g.pair_density, places=12)
                self.assertAlmostEqual(stream_g.score, exact_g.score, delta=2e-3)

                # 3) Binary classification (binary tanimoto)
                sim_b = generalized_tanimoto(x_bin, dtype=np.float64)
                exact_b = calculate_sarvi(sim_b, y_bin, task="classification")
                stream_b = calculate_sarvi_from_features(
                    x_bin, y_bin, task="classification", device=dev, block_size=32, dtype=np.float64
                )
                self.assertAlmostEqual(stream_b.pair_density, exact_b.pair_density, places=12)
                np.testing.assert_allclose(
                    stream_b.raw.profile.center, exact_b.raw.profile.center, atol=1e-12, equal_nan=True
                )
                out_b = tmp_path / f"stream_bin_{dev}.pdf"
                stream_b.plot(save_path=out_b)
                self.assertTrue(out_b.is_file() and out_b.read_bytes().startswith(b"%PDF"))

                # 4) Ordinal classification (GHS)
                exact_o = calculate_sarvi(sim_b, y_ord, task="classification", class_values=mapping)
                stream_o = calculate_sarvi_from_features(
                    x_bin, y_ord, task="classification", class_values=mapping,
                    device=dev, block_size=32, dtype=np.float64
                )
                self.assertTrue(stream_o.is_ordinal)
                self.assertAlmostEqual(stream_o.pair_density, exact_o.pair_density, places=12)
                np.testing.assert_allclose(
                    stream_o.raw.profile.center, exact_o.raw.profile.center, atol=1e-12, equal_nan=True
                )
                out_o = tmp_path / f"stream_ord_{dev}.png"
                stream_o.plot(save_path=out_o, dpi=120)
                self.assertTrue(out_o.is_file() and out_o.stat().st_size > 0)

                if dev == "cuda" and torch_mod is not None:
                    self.assertEqual(torch_mod.cuda.memory_allocated(), baseline_alloc)

    def test_direction_warnings(self):
        x = np.linspace(0.01, 0.99, 10)
        counts = np.ones(10)
        y_dec = np.linspace(1.0, 0.0, 10)
        y_inc = np.linspace(0.0, 1.0, 10)
        y_weak_inc = np.array([0, 2, 1, 3, 2, 4, 3, 5, 4, 6], dtype=float) / 6.0
        y_zero = np.array([0, 1, 2, 3, 4, 4, 3, 2, 1, 0], dtype=float) / 4.0

        # 1) Opposing signs (D = +1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = score_profiles(Profile(x, y_dec, counts), Profile(x, y_weak_inc, counts), pair_density=0.5)
        self.assertEqual(res.direction, 1)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, SARVIWarning))
        self.assertIn("Opposing profile directions", str(caught[0].message))

        # 2) Exact cancellation (D = 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = score_profiles(Profile(x, y_dec, counts), Profile(x, y_inc, counts), pair_density=0.5)
        self.assertEqual(res.direction, 0)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, SARVIWarning))
        self.assertIn("Neutral SARVI direction", str(caught[0].message))

        # 3) Single zero profile correlation (D = +1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = score_profiles(Profile(x, y_zero, counts), Profile(x, y_dec, counts), pair_density=0.5)
        self.assertEqual(res.direction, 1)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, SARVIWarning))
        self.assertIn("Zero profile correlation", str(caught[0].message))

        # 4) Consistent same-sign profiles emit no SARVIWarning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = score_profiles(Profile(x, y_dec, counts), Profile(x, y_dec, counts), pair_density=0.5)
        self.assertEqual(res.direction, 1)
        self.assertEqual([w for w in caught if issubclass(w.category, SARVIWarning)], [])


if __name__ == "__main__":
    unittest.main()
