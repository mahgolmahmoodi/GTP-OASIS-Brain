"""Tests of the extensions: sequential game (backward induction), risk attitude, thresholds, cache, permutation test."""
import itertools
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gtbrain import game as G, morphometrics as MM, pipeline as P, stats as ST, analysis as AN  # noqa: E402
from gtbrain.config import Config  # noqa: E402
import synthetic  # noqa: E402


def adj_of(graph):
    return nx.to_numpy_array(graph, dtype=int).astype(bool)


class TestSequentialGame(unittest.TestCase):
    def test_two_players_last_mover_pays(self):
        g = G.PublicGoodsGame.build(adj_of(nx.path_graph(2)), 0.4)
        self.assertEqual(list(G.spe_sequential(g, [0, 1])["profile"]), [0, 1])     # first mover free-rides
        self.assertEqual(list(G.spe_sequential(g, [1, 0])["profile"]), [1, 0])

    def test_path3_center_last_gives_efficient_outcome(self):
        g = G.PublicGoodsGame.build(adj_of(nx.path_graph(3)), 0.4)                 # 0 - 1 - 2, node 1 = centre
        r = G.spe_sequential(g, [0, 2, 1])
        self.assertEqual(list(r["profile"]), [0, 1, 0])                           # only the centre invests
        r2 = G.spe_sequential(g, [1, 0, 2])                                       # centre first: it free-rides, both ends pay
        self.assertEqual(list(r2["profile"]), [1, 0, 1])

    def test_spe_matches_independent_backward_induction_and_is_nash(self):
        """Independent re-implementation of backward induction (explicit recursion on strategy dictionaries)."""
        def bi(game, order, hist=()):
            k = len(hist)
            if k == game.n:
                s = np.zeros(game.n, int); s[order] = hist
                return tuple(s), game.utilities(s)[0]
            opts = [bi(game, order, hist + (a,)) for a in (0, 1)]
            m = order[k]
            return opts[1] if opts[1][1][m] > opts[0][1][m] + 1e-12 else opts[0]
        rng = np.random.default_rng(0)
        for _ in range(60):
            n = int(rng.integers(2, 7))
            g = G.PublicGoodsGame.build(adj_of(nx.gnp_random_graph(n, rng.uniform(.2, .8), seed=int(rng.integers(1e9)))),
                                        rng.uniform(.1, .9))
            order = [int(x) for x in rng.permutation(n)]
            r = G.spe_sequential(g, order)
            prof, pay = bi(g, order)
            self.assertEqual(tuple(r["profile"]), prof); np.testing.assert_allclose(r["payoffs"], pay)
            self.assertTrue(g.is_nash(r["profile"]))        # holds for this game class (empirical property, 1600+ cases in development)

    def test_order_validation(self):
        g = G.PublicGoodsGame.build(adj_of(nx.path_graph(3)), 0.4)
        with self.assertRaises(ValueError): G.spe_sequential(g, [0, 1])
        with self.assertRaises(ValueError): G.spe_sequential(g, [0, 1, 1])


class TestRiskAttitude(unittest.TestCase):
    def test_closed_form_equals_solver(self):
        for c, rho in itertools.product((0.1, 0.4, 0.9), (0.3, 1.0, 2.5)):
            r = G.pair_mixed_equilibrium_risk(c, rho)
            self.assertAlmostEqual(r["p_invest_closed_form"], r["p_invest_solver"], places=10)
            self.assertAlmostEqual(r["p_invest_closed_form"], (1 - c) ** rho, places=12)

    def test_monotone_in_risk_attitude(self):
        p = [G.pair_mixed_equilibrium_risk(0.4, r)["p_invest_closed_form"] for r in (0.5, 1.0, 2.0)]
        self.assertTrue(p[0] > p[1] > p[2])               # risk-averse regions invest more
        self.assertAlmostEqual(p[1], 0.6)


class TestCostRegimes(unittest.TestCase):
    def test_extreme_costs_keep_the_theorem(self):
        A = adj_of(nx.gnp_random_graph(9, 0.35, seed=5))
        ref = None
        for c in (1e-6, 0.5, 1 - 1e-6):
            g = G.PublicGoodsGame.build(A, c); self.assertTrue(g.theory_holds)
            ne = {tuple(np.flatnonzero(s)) for s in G.enumerate_pure_nash(g)}
            ref = ref or ne; self.assertEqual(ne, ref)
        self.assertFalse(G.PublicGoodsGame.build(A, 1.5).theory_holds)

    def test_empty_and_disconnected_graphs(self):
        E = np.zeros((6, 6), bool)
        self.assertEqual(G.equilibrium_indices(E)["gamma"], 6)                        # nobody can be covered by others
        D = adj_of(nx.disjoint_union(nx.complete_graph(3), nx.path_graph(4)))
        r = G.equilibrium_indices(D); self.assertEqual((r["gamma"], r["alpha"]), (1 + 2, 1 + 2))


class TestThresholdAndAdjustment(unittest.TestCase):
    def test_abs_mode_keeps_strong_negative_edges(self):
        W = np.array([[1, .9, -.95, 0], [.9, 1, .1, 0], [-.95, .1, 1, .2], [0, 0, .2, 1]])
        pos = MM.threshold_density(W, 1 / 6, "positive"); ab = MM.threshold_density(W, 1 / 6, "abs")
        self.assertTrue(pos[0, 1] and not pos[0, 2]); self.assertTrue(ab[0, 2] and not ab[0, 1])

    def test_tie_detection(self):
        W = np.ones((4, 4)); self.assertTrue(MM.threshold_has_tie(W, 0.5))
        W2 = np.arange(16, dtype=float).reshape(4, 4); W2 = (W2 + W2.T) / 2
        self.assertFalse(MM.threshold_has_tie(W2, 1 / 3))

    def test_covariate_adjustment_removes_linear_effect(self):
        rng = np.random.default_rng(0)
        n = 300; age = rng.normal(70, 8, n)
        F = rng.normal(size=(n, 5, 3)) + 0.2 * age[:, None, None]
        R = MM.adjust_for_covariates(F, age[:, None])
        for r in range(5):
            for f in range(3):
                self.assertLess(abs(np.corrcoef(R[:, r, f], age)[0, 1]), 1e-9)
        np.testing.assert_allclose(R.mean(0), F.mean(0), atol=1e-9)


class TestPermutationTest(unittest.TestCase):
    def test_permutation_p_close_to_t_p(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=150); x = z + rng.normal(size=150); y = 0.3 * x + z + rng.normal(size=150)
        r = ST.partial_spearman(x, y, [z], n_perm=20000, rng=np.random.default_rng(2))
        self.assertAlmostEqual(r["p"], r["p_perm"], delta=0.02)
        a, b = rng.normal(size=150), rng.normal(size=150)                       # (nearly) null data: both p-values must agree
        null = ST.partial_spearman(a, b, [z], n_perm=20000, rng=np.random.default_rng(3))
        self.assertAlmostEqual(null["p"], null["p_perm"], delta=0.02)


class TestCacheInvalidation(unittest.TestCase):
    def test_changed_file_content_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "data"; synthetic.make_dataset(root, n_subjects=12, n_regions=6, n_retest=0, seed=3)
            (root / "oasis_cross-sectional.csv").write_text((root / "meta.csv").read_text())
            cfg = Config(data_dir=str(root), out_dir=str(Path(t) / "o"), n_boot=10, density_grid=[0.3], graph_density=0.3).validate()
            p1 = P.prepare(cfg)
            sid = p1.cohort.ID.iloc[0]; f = root / f"stats_{sid}" / "lh.aparc.stats"
            lines = f.read_text().splitlines()
            k = next(i for i, l in enumerate(lines) if l.startswith("reg0 "))
            tok = lines[k].split(); tok[2] = "99999.0"                              # SurfArea of reg0 (a used feature)
            lines[k] = " ".join(tok); f.write_text("\n".join(lines) + "\n")       # same ID & settings, different content
            p2 = P.prepare(cfg)
            self.assertFalse(np.allclose(p1.C[0], p2.C[0]))                         # recomputed, not served from the old cache
            p3 = P.prepare(cfg)
            np.testing.assert_allclose(p2.C, p3.C)                                  # unchanged files: cache hit gives the same result

    def test_missing_folder_is_reported(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "data"; synthetic.make_dataset(root, n_subjects=10, n_regions=5, n_retest=0, seed=4)
            (root / "oasis_cross-sectional.csv").write_text((root / "meta.csv").read_text())
            shutil.rmtree(root / "stats_S003_MR1")
            cfg = Config(data_dir=str(root), out_dir=str(Path(t) / "o"), n_boot=10).validate()
            prep = P.prepare(cfg, use_cache=False)
            self.assertIn("S003_MR1", prep.missing_folder_ids); self.assertEqual(len(prep.cohort), 9)


class TestAnalysisPieces(unittest.TestCase):
    def test_group_comparison_and_association_shapes(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "data"; synthetic.make_dataset(root, n_subjects=40, n_regions=8, n_retest=0, seed=7)
            (root / "oasis_cross-sectional.csv").write_text((root / "meta.csv").read_text())
            cfg = Config(data_dir=str(root), out_dir=str(Path(t) / "o"), n_boot=30, n_perm=200, cv_repeats=2,
                         density_grid=[0.2, 0.4], graph_density=0.3).validate()
            prep = P.prepare(cfg, use_cache=False)
            gc = AN.group_comparison(prep, cfg)
            n = len(prep.regions)
            self.assertEqual(gc["diff_matrix"].shape, (n, n)); self.assertEqual(gc["n_edges_tested"], n * (n - 1) // 2)
            wide = AN.wide_means(AN.subject_indices(prep.C, cfg.density_grid, 30), prep.cohort)
            a = AN.association_table(wide, cfg, np.random.default_rng(0))
            self.assertIn("p_perm", a["gamma_norm"]["partial_spearman_CDR_adj_age_sex"])
            self.assertEqual(a["_sample"]["n"], 40)
            self.assertIn("partial_spearman_MMSE_q_BH", a["gamma_norm"])


class TestExtensionsAndVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "data"
        synthetic.make_dataset(root, n_subjects=36, n_regions=10, n_retest=5, seed=21)
        (root / "oasis_cross-sectional.csv").write_text((root / "meta.csv").read_text())
        cls.cfg = Config(data_dir=str(root), out_dir=str(Path(cls.tmp.name) / "o"), n_boot=40, n_perm=100, cv_repeats=2,
                         density_grid=[0.2, 0.4], graph_density=0.3, n_samples=10, n_rewire=3, rewire_densities=[0.1, 0.2]).validate()
        cls.result = P.run_phase2(cls.cfg, use_cache=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_extensions_present_and_well_formed(self):
        e = self.result["extensions"]
        self.assertEqual(set(e), {"weighted_game", "null_model", "incapable_regions", "runtime_seconds"})
        self.assertEqual(len(e["weighted_game"]["summary"]), len(self.cfg.weighted_costs))
        for v in e["weighted_game"]["summary"].values():
            self.assertTrue(0 <= v["mean_density"] <= 1); self.assertGreater(v["mean_gamma_n"], 0)
        self.assertIn("γ/n observed minus null", e["null_model"]["summary"])
        self.assertEqual(set(e["incapable_regions"]["summary"]), {f"z0={z:g}" for z in self.cfg.incapable_z})
        self.assertTrue((Path(self.cfg.out_dir) / "extra" / "fig_extensions.png").exists())

    def test_provenance_log_and_consistency_flag(self):
        m = self.result["meta"]
        self.assertEqual(m["consistency_check"], "passed")
        for k in ("python", "packages", "seed", "data_fingerprint_sha1", "command"): self.assertIn(k, m["provenance"])
        self.assertEqual(len(m["provenance"]["data_fingerprint_sha1"]), 40)
        log = (Path(self.cfg.out_dir) / "extra" / "run_log.txt").read_text()
        self.assertIn("consistency check passed", log); self.assertIn("run started", log)

    def test_verify_outputs_detects_tampering(self):
        from gtbrain.verify import verify_outputs
        out = Path(self.cfg.out_dir)
        self.assertEqual(verify_outputs(out), [])

        def bump_utility(f):
            t = pd.read_csv(f); t.loc[0, "u_row"] += 0.1; t.to_csv(f, index=False)

        def drop_first_line(f):
            f.write_text(f.read_text().split("\n", 1)[1])

        def flip_nash_flag(f):
            t = pd.read_csv(f); t.loc[0, "pure_nash"] = not t.loc[0, "pure_nash"]; t.to_csv(f, index=False)

        for fname, tamper in (("payoff_matrix.csv", bump_utility), ("graph_neighbors.txt", drop_first_line),
                              ("payoff_matrix_3players.csv", flip_nash_flag)):
            f = out / fname; orig = f.read_text()
            try:
                tamper(f); self.assertNotEqual(verify_outputs(out), [], fname)
            finally:
                f.write_text(orig)
        self.assertEqual(verify_outputs(out), [])

    def test_extension_config_validation(self):
        with self.assertRaises(ValueError): Config(weighted_costs=[0.4, 1.2]).validate()
        with self.assertRaises(ValueError): Config(incapable_cost=0.5).validate()


if __name__ == "__main__":
    unittest.main()
