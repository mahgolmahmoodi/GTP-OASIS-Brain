"""Game-definition text, sequential (extensive-form) analysis, risk-attitude extension, subject-graph PDF."""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import game as G, morphometrics as MM, plotting as PL
from .config import Config

log = logging.getLogger("gtbrain")


def game_definition(cfg: Config) -> Dict:
    """Explicit separation of the four components (players, strategies, OUTCOME, UTILITY) + justification."""
    return {
        "classification": "finite, simultaneous-move, n-player, non-zero-sum game (normal form); a sequential "
                          "(extensive-form) variant of small subgames is analysed by backward induction",
        "players": "every brain region = node of the morphometric-similarity graph (66 for the DK atlas); a player's "
                   "'opponents' are its graph neighbours",
        "strategies": {"1": "Invest: actively maintain the region's structural integrity (pays cost c)",
                       "0": "Free-ride: rely on similar neighbour regions"},
        "outcome": {
            "definition": "WHAT happens: the profile s in {0,1}^n induces the investor set S={i: s_i=1}, the coverage "
                          "state cov_i = 1[i in S or some neighbour of i is in S] (is the function of region i maintained?), "
                          "the number of investors |S| and the number of uncovered regions.",
            "examples_pair_game": {"Invest/Invest": "both pay, function provided twice (redundant)",
                                   "Invest/Free-ride": "one pays, both covered (efficient)",
                                   "Free-ride/Free-ride": "nobody pays, both uncovered (function lost)"}},
        "utility": {
            "formula": "u_i(s) = cov_i(s) - c * s_i = 1[s_i=1 or exists j in N(i): s_j=1] - c*s_i,  0 < c < 1",
            "reading": "HOW MUCH each player values an outcome: benefit 1 if its function is covered, minus the maintenance "
                       "cost c if it paid itself.  Utility is a function of the outcome and of the player's own action.",
            "cost_c": cfg.cost,
            "normalisation": "benefit of coverage is normalised to 1; only the order 0 < 1-c < 1 matters for pure equilibria, "
                             "c changes payoffs and the mixed equilibrium (p* = 1-c)"},
        "justification": {
            "economic": "A best-shot public good (Hirshleifer 1983; Bramoulle & Kranton 2007; Galeotti et al. 2010): the good "
                        "is provided if at least one agent in the neighbourhood pays for it; the others benefit for free. "
                        "Contributions are strategic SUBSTITUTES (the opposite of the coordination game in the instructor's example, "
                        "where actions are complements).",
            "scientific": ["A1 (hypothesis): regions with similar morphometric profiles are partly interchangeable, i.e. a form of "
                           "functional redundancy / degeneracy (Tononi, Sporns & Edelman 1999). Plausibility: Seidlitz et al. (2018) "
                           "report that morphometric similarity relates to cytoarchitectonic similarity, gene co-expression and "
                           "connectivity - correlational evidence, not proof of functional interchangeability.",
                           "A2: keeping a region structurally intact is costly (metabolic / trophic maintenance); c is that cost "
                           "relative to the benefit of a maintained function.",
                           "A3: the model is an as-if abstraction of network structure; regions do not decide anything. Equilibria "
                           "describe patterns of mutual dependence/redundancy, not intentions."],
            "why_topology_only": "After proportional thresholding an edge means 'similar enough to substitute'. Using the weight "
                                 "as well would add an arbitrary scale for substitutability; the density sweep (5-30 %) already "
                                 "tests how the result depends on how strong a similarity must be to count (stronger cut-off = "
                                 "lower density).",
            "why_pair_matrix_is_not_the_whole_model": "payoff_matrix.csv is the induced subgame of two adjacent regions "
                                                      "(others removed); the full game has one player per region and is solved "
                                                      "exactly (MILP) in the equilibrium indices",
            "what_is_not_claimed": ["no claim that regions act strategically", "no claim that the indices are diagnostic",
                                    "no causal claim about Alzheimer's disease"]},
        "theory": {"nash_equilibria": "pure Nash equilibria = maximal independent sets (independent dominating sets), proved for "
                                      "0<c_i<1 and verified by brute force in tests",
                   "social_optimum": "minimum dominating set gamma(G)", "best_nash": "i(G) = smallest independent dominating set",
                   "worst_nash": "alpha(G) = independence number", "price_of_anarchy": "alpha/gamma",
                   "price_of_stability": "i/gamma", "mixed_equilibrium_of_pair_game": "each player invests with probability 1-c",
                   "sequential_variant": "backward induction (SPE) selects among the Nash equilibria by move order",
                   "expected_utility_extension": "with power utility U(x)=x^rho the mixed equilibrium is p*=(1-c)^rho"},
    }


# ----------------------------------------------------------------------------------------------
def sequential_outputs(g3: G.PublicGoodsGame, tnames: List[str], cfg: Config, out: Path) -> Dict:
    """Extensive-form analysis of the focal 3-region game: SPE for every move order (backward induction)."""
    rows = []
    for order in itertools.permutations(range(g3.n)):
        r = G.spe_sequential(g3, order)
        inv = [tnames[i] for i in np.flatnonzero(r["profile"])]
        rows.append({"move_order": " -> ".join(tnames[i] for i in order), "spe_investors": ", ".join(inv),
                     "n_investors": int(r["profile"].sum()),
                     **{f"payoff[{tnames[i]}]": float(r["payoffs"][i]) for i in range(g3.n)},
                     "outcome_is_simultaneous_nash": bool(g3.is_nash(r["profile"]))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "extra" / "sequential_spe.csv", index=False, float_format="%.4f")
    order0 = list(range(g3.n))
    r0 = G.spe_sequential(g3, order0)
    leaf = {}
    for hist in itertools.product((0, 1), repeat=g3.n):
        s = np.zeros(g3.n, dtype=int); s[order0] = hist
        leaf[hist] = g3.utilities(s)[0][order0]
    path, h = [], ()
    while len(h) < g3.n:
        h = h + (r0["tree"][h]["choice"],); path.append(h[-1])
    PL.fig_game_tree(out / "extra" / "fig_game_tree.png", r0["tree"], [tnames[i] for i in order0], leaf, path,
                     "Sequential 3-region game in extensive form — orange = backward-induction (subgame-perfect) path")
    return {"orders_analysed": int(len(df)), "table_file": "sequential_spe.csv (written to outputs/extra/ by phase2.py; also in the EXTRA package)",
            "n_investors_by_order": df.n_investors.value_counts().sort_index().to_dict(),
            "all_spe_outcomes_are_simultaneous_nash": bool(df.outcome_is_simultaneous_nash.all()),
            "example_order": {"order": [tnames[i] for i in order0],
                              "spe_investors": [tnames[i] for i in np.flatnonzero(r0["profile"])],
                              "payoffs": r0["payoffs"]},
            "most_efficient_outcome_n_investors": int(df.n_investors.min()),
            "orders_reaching_most_efficient_outcome": df.loc[df.n_investors == df.n_investors.min(), "move_order"].tolist(),
            "reading": "a region that moves early can free-ride when a later neighbour is certain to invest; the move order "
                       "therefore selects which Nash equilibrium is played (equilibrium selection by commitment)"}


def risk_outputs(cfg: Config, out: Path) -> Dict:
    costs = [0.2, 0.4, 0.6, 0.8]
    rhos = np.round(np.linspace(0.3, 3.0, 28), 3)
    rows = [G.pair_mixed_equilibrium_risk(c, float(r)) for c in costs for r in rhos]
    for r in rows:
        assert abs(r["p_invest_closed_form"] - r["p_invest_solver"]) < 1e-9
    pd.DataFrame(rows).drop(columns="pure").to_csv(out / "extra" / "risk_attitude_mixed_equilibrium.csv", index=False, float_format="%.6f")
    PL.fig_risk(out / "extra" / "fig_risk_attitude.png", rows, costs)
    ex = {f"rho={r}": G.pair_mixed_equilibrium_risk(cfg.cost, r) for r in (0.5, 1.0, 2.0)}
    return {"model": "both regions maximise expected U(payoff), U(x)=x^rho (rho<1 risk-averse, concave; rho>1 risk-seeking)",
            "closed_form": "p* = (1-c)^rho (verified against the generic 2x2 solver for every grid point)",
            "examples_at_config_cost": ex}


def subject_pdf(out: Path, prep, cfg: Config, long_df, wide, gc) -> None:
    from . import game as Gm
    cols = {"gamma_norm": np.zeros(len(prep.cohort)), "alpha_norm": np.zeros(len(prep.cohort))}
    for i in range(len(prep.cohort)):
        r = Gm.equilibrium_indices(MM.threshold_density(prep.C[i], cfg.graph_density, cfg.threshold_mode), cfg.ilp_time_limit)
        cols["gamma_norm"][i], cols["alpha_norm"][i] = r["gamma_norm"], r["alpha_norm"]
    PL.subject_contact_sheets(out / "extra" / "all_subject_graphs.pdf", prep.cohort, prep.C, prep.regions, cfg.atlas,
                              cfg.graph_density, cfg.threshold_mode, cols, gc)
