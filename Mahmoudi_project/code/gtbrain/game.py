"""Network public-goods game with strategic substitutes (binary 'best-shot' version).

Players   : the nodes of a graph.
Strategies: 1 = Invest (provide the good, pay cost c_i),  0 = Free-ride.
Outcome   : the set S of investors.
Utility   : u_i(s) = 1[ s_i = 1  or  some neighbour invests ]  -  c_i * s_i      (0 < c_i)

Theory (all verified numerically in tests/):
  * For 0 < c_i < 1 the pure Nash equilibria are exactly the maximal independent sets
    (= independent dominating sets) of the graph.  [Bramoulle & Kranton 2007, J. Econ. Theory 135:478;
    Galeotti et al. 2010 (best-shot games); Goddard & Henning 2013 for the graph-theory terminology]
  * Social optimum (min. number of investors that cover everybody) = minimum dominating set, gamma(G).
  * Best Nash = smallest independent dominating set i(G);  worst Nash = maximum independent set alpha(G).
  * Price of anarchy = alpha/gamma, price of stability = i/gamma  [Koutsoupias & Papadimitriou 1999].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

STRATEGY_NAMES = ("Free-ride", "Invest")      # index = strategy value (0, 1)


def _as_adj(adj) -> np.ndarray:
    A = np.asarray(adj).astype(bool)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("adjacency must be square")
    if (A != A.T).any():
        raise ValueError("adjacency must be symmetric")
    if A.diagonal().any():
        raise ValueError("adjacency must have an empty diagonal")
    return A


@dataclass(frozen=True)
class PublicGoodsGame:
    adj: np.ndarray            # [n, n] bool
    cost: np.ndarray           # [n] float, all > 0

    @classmethod
    def build(cls, adj, cost) -> "PublicGoodsGame":
        A = _as_adj(adj)
        c = np.broadcast_to(np.asarray(cost, dtype=float), (A.shape[0],)).copy()
        if (c <= 0).any():
            raise ValueError("costs must be strictly positive")
        return cls(A, c)

    @property
    def n(self) -> int:
        return self.adj.shape[0]

    @property
    def theory_holds(self) -> bool:
        """The equilibrium characterisation (Nash = maximal independent sets) is proved for 0 < c_i < 1.
        Costs >= 1 are allowed (such a region can never profitably invest) but leave that regime."""
        return bool((self.cost < 1.0).all())

    # ----- utilities / equilibrium checks (vectorised over many profiles) --------------
    def utilities(self, S: np.ndarray) -> np.ndarray:
        """S: [n] or [m, n] 0/1 profiles -> utilities of identical shape."""
        S = np.atleast_2d(np.asarray(S, dtype=float))
        nb_invest = (S @ self.adj.astype(float)) > 0              # some neighbour invests?
        covered = (S > 0) | nb_invest
        return covered.astype(float) - self.cost * S

    def is_nash_batch(self, S: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        S = np.atleast_2d(np.asarray(S, dtype=float))
        u = self.utilities(S)
        nb_invest = ((S @ self.adj.astype(float)) > 0).astype(float)
        # utility if i flips its own strategy, others fixed:
        u_alt = np.where(S > 0, nb_invest,                         # investor -> free-rides
                         1.0 - self.cost)                          # free-rider -> invests
        return (u >= u_alt - tol).all(axis=1)

    def is_nash(self, s) -> bool:
        return bool(self.is_nash_batch(np.asarray(s)[None])[0])

    def best_response(self, i: int, s: np.ndarray) -> int:
        """Strict best response (ties -> Free-ride)."""
        if self.adj[i] @ (s > 0):             # a neighbour already invests: free-riding pays 1 > 1-c
            return 0
        return int(1.0 - self.cost[i] > 0.0)

    def brd_equilibrium(self, order: Sequence[int]) -> np.ndarray:
        """Asynchronous best-response dynamics started from 'nobody invests', one update per node in
        `order`.  Terminates in n steps at a pure Nash equilibrium (a maximal independent set when all
        costs are < 1)."""
        s = np.zeros(self.n, dtype=int)
        for i in order:
            s[i] = self.best_response(i, s)
        return s

    def induced(self, nodes: Sequence[int]) -> "PublicGoodsGame":
        nodes = list(nodes)
        return PublicGoodsGame.build(self.adj[np.ix_(nodes, nodes)], self.cost[nodes])


def all_profiles(n: int) -> np.ndarray:
    if n > 20:
        raise ValueError("brute-force enumeration limited to n <= 20")
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)[::-1]) & 1).astype(int)


def enumerate_pure_nash(game: PublicGoodsGame) -> np.ndarray:
    P = all_profiles(game.n)
    return P[game.is_nash_batch(P)]


# --------------------------------------------------------------------------------------
# exact optimisation (MILP via SciPy/HiGHS: Huangfu & Hall 2018) and LP relaxations
# --------------------------------------------------------------------------------------
def _edges(A: np.ndarray) -> np.ndarray:
    return np.argwhere(np.triu(A, 1))


def _edge_matrix(A: np.ndarray) -> np.ndarray:
    E = _edges(A)
    M = np.zeros((len(E), A.shape[0]))
    M[np.arange(len(E)), E[:, 0]] = 1
    M[np.arange(len(E)), E[:, 1]] = 1
    return M


def _solve(c, cons, n, time_limit):
    res = milp(c, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0, "disp": False})
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"MILP not solved to optimality: status={res.status} ({res.message})")
    x = np.rint(res.x).astype(int)
    return x


def min_dominating_set(adj, time_limit: float = 60.0) -> np.ndarray:
    """Social optimum gamma(G): min sum x  s.t. (A+I)x >= 1."""
    A = _as_adj(adj)
    n = len(A)
    cons = [LinearConstraint(A.astype(float) + np.eye(n), lb=np.ones(n))]
    return _solve(np.ones(n), cons, n, time_limit)


def max_independent_set(adj, time_limit: float = 60.0) -> np.ndarray:
    """Worst Nash equilibrium: max sum x  s.t. x_i + x_j <= 1 on every edge."""
    A = _as_adj(adj)
    n = len(A)
    M = _edge_matrix(A)
    cons = [LinearConstraint(M, ub=np.ones(len(M)))] if len(M) else []
    return _solve(-np.ones(n), cons, n, time_limit)


def min_independent_dominating_set(adj, time_limit: float = 60.0) -> np.ndarray:
    """Best Nash equilibrium i(G): smallest maximal independent set."""
    A = _as_adj(adj)
    n = len(A)
    M = _edge_matrix(A)
    cons = [LinearConstraint(A.astype(float) + np.eye(n), lb=np.ones(n))]
    if len(M):
        cons.append(LinearConstraint(M, ub=np.ones(len(M))))
    return _solve(np.ones(n), cons, n, time_limit)


def fractional_domination(adj) -> Tuple[float, float]:
    """LP relaxation and its dual (course topic: LP duality).
    primal: min 1'x  s.t. (A+I)x >= 1, x>=0 ;  dual: max 1'y  s.t. (A+I)y <= 1, y>=0.
    Strong duality => equal optimal values;  value <= gamma(G)."""
    A = _as_adj(adj)
    n = len(A)
    M = A.astype(float) + np.eye(n)
    p = linprog(np.ones(n), A_ub=-M, b_ub=-np.ones(n), bounds=(0, None), method="highs")
    d = linprog(-np.ones(n), A_ub=M, b_ub=np.ones(n), bounds=(0, None), method="highs")
    return float(p.fun), float(-d.fun)


def equilibrium_indices(adj, time_limit: float = 60.0) -> Dict[str, float]:
    """All game-theoretic summary indices of one graph."""
    A = _as_adj(adj)
    n = len(A)
    g = int(min_dominating_set(A, time_limit).sum())
    i = int(min_independent_dominating_set(A, time_limit).sum())
    a = int(max_independent_set(A, time_limit).sum())
    return {
        "n_nodes": n, "n_edges": int(A.sum() // 2),
        "gamma": g, "ind_dom": i, "alpha": a,
        "gamma_norm": g / n, "ind_dom_norm": i / n, "alpha_norm": a / n,
        "poa": a / g, "pos": i / g,
        "n_isolated": int((A.sum(1) == 0).sum()),
    }


def sample_equilibria(game: PublicGoodsGame, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Pure Nash equilibria reached by best-response dynamics from random update orders."""
    out = np.zeros((n_samples, game.n), dtype=int)
    for k in range(n_samples):
        out[k] = game.brd_equilibrium(rng.permutation(game.n))
    return out


def count_maximal_independent_sets(adj, cap: int = 200_000) -> Tuple[int, bool]:
    """Number of pure Nash equilibria (= maximal independent sets), enumerated with Bron-Kerbosch on the
    complement graph.  Returns (count, exact?) - stops at `cap`."""
    import networkx as nx
    A = _as_adj(adj)
    G = nx.from_numpy_array(~A & ~np.eye(len(A), dtype=bool))
    cnt = 0
    for _ in nx.find_cliques(G):
        cnt += 1
        if cnt >= cap:
            return cnt, False
    return cnt, True


# --------------------------------------------------------------------------------------
# small normal-form games (the matrices requested in the assignment)
# --------------------------------------------------------------------------------------
def normal_form_table(game: PublicGoodsGame, labels: Sequence[str]) -> pd.DataFrame:
    """Full payoff table of a (small) game, one row per strategy profile.  OUTCOME columns (who pays, how many
    regions end up uncovered) are kept apart from the UTILITY columns u[...]; last column flags pure Nash."""
    k = game.n
    P = all_profiles(k)
    U = game.utilities(P)
    nash = game.is_nash_batch(P)
    covered = (P > 0) | ((P @ game.adj.astype(float)) > 0)
    df = pd.DataFrame({f"s[{l}]": [STRATEGY_NAMES[v] for v in P[:, j]] for j, l in enumerate(labels)})
    df["n_investors"] = P.sum(axis=1)
    df["n_uncovered"] = (~covered).sum(axis=1)
    for j, l in enumerate(labels):
        df[f"u[{l}]"] = U[:, j]
    df["pure_nash"] = nash
    return df


def bimatrix_2x2(game: PublicGoodsGame) -> Tuple[np.ndarray, np.ndarray]:
    """Row/column payoff matrices of a 2-player game; strategy order = (Invest, Free-ride)."""
    assert game.n == 2
    A = np.zeros((2, 2))
    B = np.zeros((2, 2))
    for r, sr in enumerate((1, 0)):
        for c, sc in enumerate((1, 0)):
            u = game.utilities(np.array([sr, sc]))[0]
            A[r, c], B[r, c] = u[0], u[1]
    return A, B


def solve_bimatrix_2x2(A: np.ndarray, B: np.ndarray, tol: float = 1e-12) -> Dict:
    """All Nash equilibria of a 2x2 bimatrix game (pure by best-response check; the fully mixed one by the
    indifference principle).  p = Pr(row plays strategy 0), q = Pr(column plays strategy 0)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    pure = [(r, c) for r in (0, 1) for c in (0, 1)
            if A[r, c] >= A[1 - r, c] - tol and B[r, c] >= B[r, 1 - c] - tol]
    mixed = None
    dp = B[0, 0] - B[1, 0] - B[0, 1] + B[1, 1]
    dq = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]
    if abs(dp) > tol and abs(dq) > tol:
        p = (B[1, 1] - B[1, 0]) / dp          # makes the column player indifferent
        q = (A[1, 1] - A[0, 1]) / dq          # makes the row player indifferent
        if tol < p < 1 - tol and tol < q < 1 - tol:
            x, y = np.array([p, 1 - p]), np.array([q, 1 - q])
            mixed = {"p_row_strategy0": float(p), "q_col_strategy0": float(q),
                     "row_payoff": float(x @ A @ y), "col_payoff": float(x @ B @ y)}
    return {"pure": pure, "mixed": mixed}


# --------------------------------------------------------------------------------------
# sequential (extensive-form) version: backward induction / subgame-perfect equilibrium
# --------------------------------------------------------------------------------------
def spe_sequential(game: PublicGoodsGame, order: Sequence[int], tol: float = 1e-12) -> Dict:
    """Subgame-perfect equilibrium by backward induction.  Players move one after another in `order`
    (perfect information: every mover sees all earlier moves).  Ties are broken towards Free-ride.
    The tree has 2^(n+1)-1 nodes, so n is limited to 14.

    Returns {'profile', 'payoffs', 'tree'}; tree maps a history (tuple of actions of order[:k]) to
    {'mover', 'choice', 'values'} where values = payoff vector of the equilibrium continuation."""
    order = list(order)
    n = game.n
    if sorted(order) != list(range(n)):
        raise ValueError("order must be a permutation of all players")
    if n > 14:
        raise ValueError("backward induction by full enumeration is limited to n <= 14")
    tree: Dict[Tuple[int, ...], Dict] = {}

    def solve(hist: Tuple[int, ...]):
        k = len(hist)
        if k == n:
            s = np.zeros(n, dtype=int)
            s[order] = hist
            return tuple(s), game.utilities(s)[0]
        res = {a: solve(hist + (a,)) for a in (0, 1)}
        mover = order[k]
        choice = 1 if res[1][1][mover] > res[0][1][mover] + tol else 0
        tree[hist] = {"mover": mover, "choice": choice, "values": res[choice][1]}
        return res[choice]

    profile, payoffs = solve(())
    return {"profile": np.array(profile), "payoffs": payoffs, "tree": tree}


# --------------------------------------------------------------------------------------
# expected-utility (risk attitude) extension of the pair game
# --------------------------------------------------------------------------------------
def power_utility(x, rho: float):
    """U(x) = x^rho on payoffs x >= 0 (U(0)=0, U(1)=1).  rho<1: concave = risk-averse (U''<0);
    rho=1: risk-neutral; rho>1: convex = risk-seeking (von Neumann-Morgenstern utility)."""
    return np.power(np.maximum(np.asarray(x, float), 0.0), rho)


def pair_mixed_equilibrium_risk(cost: float, rho: float) -> Dict:
    """Mixed equilibrium of the 2-region pair game when both regions maximise expected U(payoff).
    Closed form: indifference U(1-c) = q * U(1) gives q = (1-c)^rho (checked against the generic solver)."""
    g = PublicGoodsGame.build(np.array([[0, 1], [1, 0]], bool), cost)
    A, B = bimatrix_2x2(g)
    sol = solve_bimatrix_2x2(power_utility(A, rho), power_utility(B, rho))
    return {"cost": cost, "rho": rho, "p_invest_closed_form": float((1.0 - cost) ** rho),
            "p_invest_solver": None if sol["mixed"] is None else sol["mixed"]["p_row_strategy0"],
            "expected_utility": None if sol["mixed"] is None else sol["mixed"]["row_payoff"],
            "pure": sol["pure"]}


# --------------------------------------------------------------------------------------
# weighted best-shot game (benefit from an investing neighbour = similarity w_ij in (0,1))
# --------------------------------------------------------------------------------------
def weighted_nash_profiles(W: np.ndarray, cost: float) -> set:
    """Brute-force pure Nash equilibria of the weighted game u_i = max(s_i, max_j s_j*w_ij) - c*s_i.
    Theorem (checked in tests): they are exactly the maximal independent sets of the graph {w_ij >= 1-c},
    i.e. the weighted game equals the unweighted game with an absolute similarity cut-off tau = 1-c."""
    W = np.asarray(W, float)
    n = len(W)
    out = set()
    for prof in all_profiles(n):
        nb = np.array([max([prof[j] * W[i, j] for j in range(n) if j != i] + [0.0]) for i in range(n)])
        u = np.where(prof > 0, 1.0 - cost, nb)
        alt = np.where(prof > 0, nb, 1.0 - cost)
        if (u >= alt - 1e-12).all():
            out.add(tuple(np.flatnonzero(prof)))
    return out


# --------------------------------------------------------------------------------------
# weighted best-shot game: the similarity weight enters the utility
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class WeightedBestShotGame:
    """Best-shot game in which a free-rider enjoys the *similarity-weighted* benefit of its best investing neighbour:

        u_i(s) = max( s_i ,  max_j s_j * w_ij )  -  c * s_i ,      w_ij in [0,1] (similarity), 0 < c < 1.

    Theorem (checked by brute force in tests/test_game.py): i invests iff 1 - c > max_j s_j w_ij, so the pure Nash
    equilibria are exactly the maximal independent sets of the *unweighted* graph  {w_ij >= 1 - c}.
    The weighted game is therefore the unweighted game with an ABSOLUTE similarity cut-off tau = 1 - c: the cost
    determines how similar two regions must be to substitute for each other."""
    W: np.ndarray       # symmetric, zero diagonal, entries in [0, 1]
    cost: float

    @classmethod
    def build(cls, W, cost: float) -> "WeightedBestShotGame":
        W = np.asarray(W, float)
        if W.ndim != 2 or W.shape[0] != W.shape[1] or not np.allclose(W, W.T) or np.diag(W).any():
            raise ValueError("W must be a symmetric square matrix with zero diagonal")
        if (W < 0).any() or (W > 1).any():
            raise ValueError("weights must lie in [0, 1]")
        if not 0 < cost < 1:
            raise ValueError("0 < cost < 1 required")
        return cls(W, float(cost))

    @property
    def n(self) -> int:
        return len(self.W)

    def utilities(self, S) -> np.ndarray:
        S = np.atleast_2d(np.asarray(S, float))
        best_nb = (S[:, None, :] * self.W[None, :, :]).max(axis=2)          # max_j s_j w_ij
        return np.maximum(S, best_nb) - self.cost * S

    def is_nash_batch(self, S, tol: float = 1e-12) -> np.ndarray:
        S = np.atleast_2d(np.asarray(S, float))
        best_nb = (S[:, None, :] * self.W[None, :, :]).max(axis=2)
        u = np.maximum(S, best_nb) - self.cost * S
        u_alt = np.where(S > 0, best_nb, 1.0 - self.cost)
        return (u >= u_alt - tol).all(axis=1)

    def equivalent_graph(self) -> np.ndarray:
        """Unweighted adjacency {w_ij >= 1 - c} whose maximal independent sets are the Nash equilibria."""
        A = self.W >= 1.0 - self.cost
        np.fill_diagonal(A, False)
        return A


def absolute_cutoff_graph(sim: np.ndarray, cost: float) -> np.ndarray:
    """Graph of the weighted game for a similarity matrix with entries in [-1, 1]: negative similarity = no
    substitution (weight 0), so the edges are {r_ij >= 1 - c}."""
    A = np.asarray(sim) >= 1.0 - cost
    np.fill_diagonal(A, False)
    return A
