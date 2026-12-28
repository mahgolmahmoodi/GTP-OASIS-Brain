import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtbrain import graphs as GR, morphometrics as MM, stats as ST, io as IO  # noqa: E402
from gtbrain.config import Config  # noqa: E402
from gtbrain import pipeline as P  # noqa: E402
import synthetic  # noqa: E402


class TestMorphometrics(unittest.TestCase):
    def test_matches_manual_definition(self):
        rng = np.random.default_rng(0)
        F = rng.normal(size=(5, 12, 6)) * [1, 5, 10, 2, 3, 4] + [0, 3, -2, 8, 1, 0]
        C = MM.msn_stack(F)
        for s in range(5):
            Z = (F[s] - F[s].mean(0)) / F[s].std(0)         # z per feature across regions
            manual = np.corrcoef(Z)                           # Pearson between region profiles
            np.testing.assert_allclose(C[s], manual, atol=1e-10)

    def test_invariant_to_feature_rescaling_and_symmetry(self):
        rng = np.random.default_rng(1)
        F = rng.normal(size=(3, 15, 8))
        C1 = MM.msn_stack(F)
        C2 = MM.msn_stack(F * np.array([1, 100, 0.01, 7, 3, 2, 5, 9]) + np.arange(8))   # affine change of every feature
        np.testing.assert_allclose(C1, C2, atol=1e-9)
        np.testing.assert_allclose(C1, C1.transpose(0, 2, 1))
        self.assertTrue(np.all(np.abs(C1) <= 1 + 1e-12))

    def test_constant_feature_is_safe(self):
        F = np.random.default_rng(2).normal(size=(2, 10, 5)); F[:, :, 2] = 7.0
        C = MM.msn_stack(F)
        self.assertTrue(np.isfinite(C).all())

    def test_threshold_density_exact_edges(self):
        rng = np.random.default_rng(3)
        n = 30
        W = rng.normal(size=(n, n)); W = (W + W.T) / 2; np.fill_diagonal(W, 1)
        for d in (0.05, 0.1, 0.33, 0.9):
            A = MM.threshold_density(W, d)
            self.assertEqual(A.sum() // 2, int(round(d * n * (n - 1) / 2)))
            self.assertTrue((A == A.T).all()); self.assertFalse(A.diagonal().any())
            # the kept edges are the strongest ones
            iu = np.triu_indices(n, 1)
            kept, dropped = W[iu][A[iu]], W[iu][~A[iu]]
            if len(dropped): self.assertGreaterEqual(kept.min(), dropped.max())

    def test_fisher_mean_of_identical_matrices(self):
        rng = np.random.default_rng(4)
        F = rng.normal(size=(1, 9, 6)); C = np.repeat(MM.msn_stack(F), 4, axis=0)
        np.testing.assert_allclose(MM.fisher_mean(C), C[0], atol=1e-6)


class TestStats(unittest.TestCase):
    def test_partial_spearman_reduces_to_spearman(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=80); y = x + rng.normal(size=80)
        r = ST.partial_spearman(x, y)
        ref = sps.spearmanr(x, y)
        self.assertAlmostEqual(r["r"], ref.statistic, places=10); self.assertAlmostEqual(r["p"], ref.pvalue, places=6)

    def test_partial_spearman_removes_confounder(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=400); x = z + 0.3 * rng.normal(size=400); y = z + 0.3 * rng.normal(size=400)
        self.assertGreater(ST.partial_spearman(x, y)["r"], 0.7)
        self.assertLess(abs(ST.partial_spearman(x, y, [z])["r"]), 0.15)

    def test_benjamini_hochberg_known_example(self):
        q = ST.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(q, [0.02, 0.04, 0.04, 0.02])
        self.assertTrue(np.isnan(ST.benjamini_hochberg([np.nan, 0.5])[0]))

    def test_auc_and_mannwhitney(self):
        s = np.array([1, 2, 3, 4, 5, 6.]); l = np.array([0, 0, 0, 1, 1, 1])
        self.assertEqual(ST.auc_binary(s, l), 1.0)
        mw = ST.mann_whitney(s, l); self.assertEqual(mw["auc"], 1.0)
        self.assertEqual(ST.auc_binary(s, 1 - l), 0.0)
        lo, hi = ST.bootstrap_auc_ci(np.r_[np.random.default_rng(0).normal(0, 1, 100), np.random.default_rng(1).normal(1, 1, 100)],
                                     np.r_[np.zeros(100), np.ones(100)], 300, np.random.default_rng(2))
        self.assertTrue(lo < 0.76 < hi)           # true AUC of N(0,1) vs N(1,1) is Phi(1/sqrt2) = 0.76

    def test_icc(self):
        rng = np.random.default_rng(0)
        n = 4000                                              # large n: estimator error << tolerances
        subj = rng.normal(size=n)
        high = np.column_stack([subj + 0.1 * rng.normal(size=n), subj + 0.1 * rng.normal(size=n)])
        low = np.column_stack([subj + 3 * rng.normal(size=n), subj + 3 * rng.normal(size=n)])
        self.assertAlmostEqual(ST.icc_2_1(high), 1 / 1.01, delta=0.02)      # theory: var_s / (var_s + var_e)
        self.assertAlmostEqual(ST.icc_2_1(low), 1 / 10, delta=0.03)
        self.assertAlmostEqual(ST.icc_2_1(np.array([[1., 1], [2, 2], [3, 3]])), 1.0)
        # systematic session shift lowers absolute agreement
        self.assertLess(ST.icc_2_1(high + np.array([0, 2.0])), ST.icc_2_1(high))

    def test_likelihood_ratio_test(self):
        rng = np.random.default_rng(3)
        n = 400; base = rng.normal(size=(n, 2)); signal = rng.normal(size=n); noise = rng.normal(size=n)
        logit = 1.5 * signal + 0.5 * base[:, 0]; y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
        self.assertLess(ST.logistic_lr_test(base, np.c_[base, signal], y)["p"], 1e-6)
        self.assertGreater(ST.logistic_lr_test(base, np.c_[base, noise], y)["p"], 0.01)


class TestGraphIO(unittest.TestCase):
    def test_neighbors_roundtrip(self):
        A = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], bool)
        names = ["lh_a", "lh_b", "rh_c", "rh_d"]
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "n.txt"; GR.write_neighbors_txt(f, A, names)
            txt = f.read_text().splitlines()
            self.assertEqual(txt[0], "lh_a: lh_b, rh_c"); self.assertEqual(txt[3], "rh_d: no neighbor")
            back = GR.read_neighbors_txt(f)
            for i, n in enumerate(names):
                self.assertEqual(sorted(back[n]), sorted(names[j] for j in np.flatnonzero(A[i])))

    def test_stats_parser_uses_header(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "x.stats"
            f.write_text("# ColHeaders  StructName B A\nr1 1 2\nr2 3 4\n")
            df = IO.parse_stats_table(f)
            self.assertEqual(list(df.columns), ["B", "A"]); self.assertEqual(df.loc["r2", "A"], 4)


class TestPipelineOnSyntheticData(unittest.TestCase):
    """The pipeline must work for any number of regions/subjects and respond to every parameter."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "data"
        synthetic.make_dataset(cls.root, n_subjects=40, n_regions=10, n_retest=6, seed=1)
        (cls.root / "oasis_cross-sectional.csv").write_text((cls.root / "meta.csv").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cfg(self, out, **kw):
        base = dict(data_dir=str(self.root), out_dir=str(Path(self.tmp.name) / out), n_boot=60, cv_repeats=2,
                    n_samples=20, density_grid=[0.2, 0.4], graph_density=0.3, age_min=60.0)
        base.update(kw)
        return Config(**base).validate()

    def test_phase1_outputs_and_exclusions(self):
        cfg = self.cfg("o1")
        s = P.run_phase1(cfg, use_cache=False)
        self.assertEqual(s["n_regions"], 20)                     # 10 labels x 2 hemispheres, 'unknown'/'corpuscallosum' dropped
        self.assertEqual(s["n_subjects"], 40)
        self.assertEqual(s["n_edges"], int(round(0.3 * 20 * 19 / 2)))
        nb = GR.read_neighbors_txt(Path(cfg.out_dir) / "graph_neighbors.txt")
        self.assertEqual(len(nb), 20)
        self.assertTrue((Path(cfg.out_dir) / "graph.png").stat().st_size > 10_000)

    def test_phase2_and_parameter_response(self):
        r1 = P.run_phase2(self.cfg("o2", cost=0.3), use_cache=False)
        r2 = P.run_phase2(self.cfg("o3", cost=0.7, graph_density=0.5), use_cache=False)
        self.assertAlmostEqual(r1["pair_game"]["mixed_nash"]["p_row_strategy0"], 0.7)     # 1 - c
        self.assertAlmostEqual(r2["pair_game"]["mixed_nash"]["p_row_strategy0"], 0.3)
        pm = pd.read_csv(Path(self.tmp.name) / "o2" / "payoff_matrix.csv")
        self.assertEqual(len(pm), 4); self.assertEqual(int(pm.pure_nash.sum()), 2)
        self.assertTrue({"outcome", "n_investors", "good_provided", "u_row", "u_col"} <= set(pm.columns))   # outcome and utility kept apart
        self.assertAlmostEqual(pm.loc[(pm.row_strategy == "Invest") & (pm.col_strategy == "Invest"), "u_row"].iloc[0], 0.7)
        e1, e2 = r1["consensus_graph_equilibria"], r2["consensus_graph_equilibria"]
        self.assertEqual(e1["n_edges"], 57); self.assertEqual(e2["n_edges"], 95)
        self.assertLessEqual(e2["gamma"], e1["gamma"])                                    # denser graph -> cheaper cover
        for e in (e1, e2):
            self.assertLessEqual(e["gamma"], e["ind_dom"]); self.assertLessEqual(e["ind_dom"], e["alpha"])
            self.assertAlmostEqual(e["lp_relaxation_primal"], e["lp_relaxation_dual"], places=6)
        out = Path(self.tmp.name) / "o2"
        for f in ("game_output.json", "game_output.csv", "payoff_matrix.csv", "graph_neighbors.txt", "graph.png"):
            self.assertTrue((out / f).exists(), f)
        t3 = pd.read_csv(out / "payoff_matrix_3players.csv")                      # official 3-player payoff table
        self.assertEqual(len(t3), 8); self.assertIn("n_uncovered", t3.columns); self.assertGreaterEqual(int(t3.pure_nash.sum()), 1)
        js = json.loads((out / "game_output.json").read_text())
        self.assertEqual(js["reliability"]["n_pairs"], 6)
        df = pd.read_csv(out / "game_output.csv"); self.assertEqual(len(df), 40)

    def test_focal_pair_override_and_validation(self):
        r = P.run_phase2(self.cfg("o4", focal_pair=["lh_reg0", "rh_reg0"], graph_density=0.6), use_cache=False,
                         with_reliability=False, with_extras=False)
        self.assertEqual(r["pair_game"]["regions"], ["lh_reg0", "rh_reg0"])
        self.assertFalse(r["pair_game"]["config_pair_replaced_by_strongest_edge"])
        prep = P.prepare(self.cfg("o5", graph_density=0.05), use_cache=False)
        W, adj = P.consensus_graph(prep, 0.05)
        i, j = [(a, b) for a in range(len(adj)) for b in range(a + 1, len(adj)) if not adj[a, b]][0]      # a non-edge
        r2 = P.run_phase2(self.cfg("o5", graph_density=0.05, focal_pair=[prep.regions[i], prep.regions[j]]),
                          use_cache=False, with_reliability=False, with_extras=False)
        self.assertTrue(r2["pair_game"]["config_pair_replaced_by_strongest_edge"])   # fell back to the strongest edge
        self.assertNotEqual(r2["pair_game"]["regions"], [prep.regions[i], prep.regions[j]])
        with self.assertRaises(ValueError):                                         # unknown region name
            P.run_phase2(self.cfg("o5b", focal_pair=["lh_nope", "rh_reg0"]), use_cache=False, with_reliability=False,
                         with_extras=False)

    def test_deterministic_given_seed(self):
        a = P.run_phase2(self.cfg("o6"), use_cache=False, with_reliability=False, with_extras=False)
        b = P.run_phase2(self.cfg("o7"), use_cache=False, with_reliability=False, with_extras=False)
        for k in ("gamma_norm", "alpha_norm"):
            self.assertEqual(a["clinical_analysis"]["indices"][k]["partial_spearman_CDR_adj_age_sex"],
                             b["clinical_analysis"]["indices"][k]["partial_spearman_CDR_adj_age_sex"])

    def test_config_validation(self):
        with self.assertRaises(ValueError): Config(cost=1.2).validate()
        with self.assertRaises(ValueError): Config(atlas="foo").validate()
        with self.assertRaises(ValueError): Config(features=["SurfArea"]).validate()


if __name__ == "__main__":
    unittest.main()
