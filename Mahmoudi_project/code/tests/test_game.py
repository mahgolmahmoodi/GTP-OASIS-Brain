"""Verification of the game-theoretic claims against brute force and closed forms."""
import itertools
import math
import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtbrain import game as G  # noqa: E402


def adj_of(graph):
    return nx.to_numpy_array(graph, dtype=int).astype(bool)


def maximal_independent_sets_bruteforce(A):
    n = len(A)
    out = set()
    for mask in range(2 ** n):
        S = [i for i in range(n) if mask >> i & 1]
        if any(A[i, j] for i, j in itertools.combinations(S, 2)):
            continue
        if all(i in S or any(A[i, j] for j in S) for i in range(n)):
            out.add(tuple(S))
    return out


class TestEquilibriumCharacterisation(unittest.TestCase):
    def test_nash_equals_maximal_independent_sets_random_graphs(self):
        rng = np.random.default_rng(1)
        for trial in range(40):
            n = int(rng.integers(2, 11))
            p = rng.uniform(0.1, 0.8)
            A = adj_of(nx.gnp_random_graph(n, p, seed=int(rng.integers(1e9))))
            cost = rng.uniform(0.05, 0.95)
            game = G.PublicGoodsGame.build(A, cost)
            ne = {tuple(np.flatnonzero(s)) for s in G.enumerate_pure_nash(game)}
            self.assertEqual(ne, maximal_independent_sets_bruteforce(A), f"trial {trial}")

    def test_equilibria_independent_of_cost_value(self):
        A = adj_of(nx.path_graph(6))
        sets = []
        for c in (0.05, 0.4, 0.95):
            g = G.PublicGoodsGame.build(A, c)
            sets.append({tuple(np.flatnonzero(s)) for s in G.enumerate_pure_nash(g)})
        self.assertEqual(sets[0], sets[1]); self.assertEqual(sets[1], sets[2])

    def test_brd_always_reaches_nash_and_mis(self):
        rng = np.random.default_rng(2)
        for _ in range(30):
            A = adj_of(nx.gnp_random_graph(int(rng.integers(3, 25)), 0.2, seed=int(rng.integers(1e9))))
            g = G.PublicGoodsGame.build(A, 0.3)
            for s in G.sample_equilibria(g, 10, rng):
                self.assertTrue(g.is_nash(s))
                S = np.flatnonzero(s)
                self.assertFalse(A[np.ix_(S, S)].any())                          # independent
                self.assertTrue(all(s[i] or A[i][S].any() for i in range(g.n)))  # dominating

    def test_high_cost_nodes_never_invest(self):
        A = adj_of(nx.path_graph(3))
        g = G.PublicGoodsGame.build(A, [0.3, 1.5, 0.3])          # middle node too expensive
        ne = {tuple(np.flatnonzero(s)) for s in G.enumerate_pure_nash(g)}
        self.assertEqual(ne, {(0, 2)})                            # the two ends must provide

    def test_counting_matches_bruteforce(self):
        A = adj_of(nx.cycle_graph(7))
        cnt, exact = G.count_maximal_independent_sets(A)
        self.assertTrue(exact)
        self.assertEqual(cnt, len(maximal_independent_sets_bruteforce(A)))


class TestOptimisation(unittest.TestCase):
    def test_closed_forms(self):
        for n in range(3, 15):
            P, C = adj_of(nx.path_graph(n)), adj_of(nx.cycle_graph(n))
            self.assertEqual(G.min_dominating_set(P).sum(), math.ceil(n / 3))
            self.assertEqual(G.min_dominating_set(C).sum(), math.ceil(n / 3))
            self.assertEqual(G.max_independent_set(P).sum(), math.ceil(n / 2))
            self.assertEqual(G.max_independent_set(C).sum(), n // 2)
            self.assertEqual(G.min_independent_dominating_set(P).sum(), math.ceil(n / 3))
        K = adj_of(nx.complete_graph(7))
        self.assertEqual((G.min_dominating_set(K).sum(), G.max_independent_set(K).sum()), (1, 1))
        S = adj_of(nx.star_graph(6))                              # centre + 6 leaves
        self.assertEqual((G.min_dominating_set(S).sum(), G.min_independent_dominating_set(S).sum(),
                          G.max_independent_set(S).sum()), (1, 1, 6))
        E = np.zeros((5, 5), bool)                                # no edges: everybody must invest
        self.assertEqual((G.min_dominating_set(E).sum(), G.max_independent_set(E).sum(),
                          G.min_independent_dominating_set(E).sum()), (5, 5, 5))

    def test_milp_matches_bruteforce_on_random_graphs(self):
        rng = np.random.default_rng(3)
        for _ in range(30):
            A = adj_of(nx.gnp_random_graph(int(rng.integers(3, 12)), rng.uniform(.1, .7), seed=int(rng.integers(1e9))))
            mis = maximal_independent_sets_bruteforce(A)
            sizes = [len(s) for s in mis]
            self.assertEqual(G.min_independent_dominating_set(A).sum(), min(sizes))
            self.assertEqual(G.max_independent_set(A).sum(), max(sizes))
            gam = min(len(S) for k in range(1, len(A) + 1) for S in itertools.combinations(range(len(A)), k)
                      if all(i in S or any(A[i, j] for j in S) for i in range(len(A))))
            self.assertEqual(G.min_dominating_set(A).sum(), gam)

    def test_ordering_and_poa_bounds(self):
        rng = np.random.default_rng(4)
        for _ in range(20):
            A = adj_of(nx.gnp_random_graph(30, 0.1, seed=int(rng.integers(1e9))))
            r = G.equilibrium_indices(A)
            self.assertLessEqual(r["gamma"], r["ind_dom"]); self.assertLessEqual(r["ind_dom"], r["alpha"])
            self.assertGreaterEqual(r["poa"], r["pos"]); self.assertGreaterEqual(r["pos"], 1.0)

    def test_lp_duality(self):
        rng = np.random.default_rng(5)
        for _ in range(15):
            A = adj_of(nx.gnp_random_graph(25, 0.15, seed=int(rng.integers(1e9))))
            primal, dual = G.fractional_domination(A)
            self.assertAlmostEqual(primal, dual, places=7)             # strong duality
            self.assertLessEqual(primal, G.min_dominating_set(A).sum() + 1e-9)


class TestSmallGames(unittest.TestCase):
    def test_pair_game_matrix_and_equilibria(self):
        c = 0.3
        g = G.PublicGoodsGame.build(adj_of(nx.path_graph(2)), c)
        A, B = G.bimatrix_2x2(g)
        np.testing.assert_allclose(A, [[1 - c, 1 - c], [1.0, 0.0]])
        np.testing.assert_allclose(B, A.T)
        sol = G.solve_bimatrix_2x2(A, B)
        self.assertEqual(sorted(sol["pure"]), [(0, 1), (1, 0)])      # one invests, the other free-rides
        self.assertAlmostEqual(sol["mixed"]["p_row_strategy0"], 1 - c)   # Pr(Invest) = 1 - c
        self.assertAlmostEqual(sol["mixed"]["q_col_strategy0"], 1 - c)
        self.assertAlmostEqual(sol["mixed"]["row_payoff"], 1 - c)
        # indifference check of the mixed equilibrium
        p = sol["mixed"]["q_col_strategy0"]
        y = np.array([p, 1 - p])
        self.assertAlmostEqual((A @ y)[0], (A @ y)[1])

    def test_mixed_equilibrium_matches_bruteforce_best_responses(self):
        rng = np.random.default_rng(6)
        for _ in range(200):
            A, B = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
            sol = G.solve_bimatrix_2x2(A, B)
            if sol["mixed"]:
                x = np.array([sol["mixed"]["p_row_strategy0"], 1 - sol["mixed"]["p_row_strategy0"]])
                y = np.array([sol["mixed"]["q_col_strategy0"], 1 - sol["mixed"]["q_col_strategy0"]])
                self.assertAlmostEqual((A @ y)[0], (A @ y)[1]); self.assertAlmostEqual((x @ B)[0], (x @ B)[1])
            for r, c in sol["pure"]:
                self.assertGreaterEqual(A[r, c], A[1 - r, c] - 1e-12)
                self.assertGreaterEqual(B[r, c], B[r, 1 - c] - 1e-12)

    def test_path3_normal_form(self):
        g = G.PublicGoodsGame.build(adj_of(nx.path_graph(3)), 0.4)
        t = G.normal_form_table(g, ["a", "b", "c"])
        ne = t[t.pure_nash]
        self.assertEqual(len(ne), 2)                                   # {b} and {a,c}
        sizes = sorted((ne[["s[a]", "s[b]", "s[c]"]] == "Invest").sum(axis=1))
        self.assertEqual(sizes, [1, 2])


class TestWeightedGame(unittest.TestCase):
    def test_weighted_nash_equals_mis_of_cutoff_graph(self):
        """Theorem: Nash equilibria of the weighted best-shot game = maximal independent sets of {w_ij >= 1-c}."""
        rng = np.random.default_rng(11)
        for _ in range(150):
            m = int(rng.integers(2, 8))
            W = np.triu(rng.uniform(0, 1, (m, m)), 1); W = W + W.T
            c = float(rng.uniform(0.05, 0.95))
            g = G.WeightedBestShotGame.build(W, c)
            P = G.all_profiles(m)
            ne = {tuple(np.flatnonzero(p)) for p in P[g.is_nash_batch(P)]}
            self.assertEqual(ne, maximal_independent_sets_bruteforce(g.equivalent_graph()))

    def test_unit_weights_reduce_to_unweighted_game(self):
        A = adj_of(nx.gnp_random_graph(8, 0.4, seed=2))
        g = G.WeightedBestShotGame.build(A.astype(float), 0.3)
        u = G.PublicGoodsGame.build(A, 0.3)
        P = G.all_profiles(8)
        np.testing.assert_allclose(g.utilities(P), u.utilities(P)); self.assertTrue((g.is_nash_batch(P) == u.is_nash_batch(P)).all())

    def test_cost_sets_the_similarity_needed_to_substitute(self):
        W = np.array([[0, .65, 0], [.65, 0, .3], [0, .3, 0]])
        self.assertTrue(G.WeightedBestShotGame.build(W, 0.4).equivalent_graph()[0, 1])      # 0.65 >= 0.6
        self.assertFalse(G.WeightedBestShotGame.build(W, 0.3).equivalent_graph()[0, 1])     # 0.65 <  0.7
        with self.assertRaises(ValueError): G.WeightedBestShotGame.build(W * 3, 0.4)         # weights must be in [0,1]

    def test_absolute_cutoff_graph_ignores_negative_similarity(self):
        R = np.array([[1, .8, -.9], [.8, 1, .1], [-.9, .1, 1]])
        A = G.absolute_cutoff_graph(R, 0.3)
        self.assertTrue(A[0, 1] and not A[0, 2] and not A.diagonal().any())


if __name__ == "__main__":
    unittest.main()
