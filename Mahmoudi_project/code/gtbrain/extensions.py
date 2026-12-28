"""Secondary analyses that test the modelling assumptions (all exploratory; none feeds the primary result).

W  weighted game       : the similarity weight enters the utility -> equals the unweighted game with an ABSOLUTE cut-off 1-c
N  degree-preserving   : is the association carried by the geometry of substitutability or by the degree sequence alone?
   null model
I  incapable regions   : regions that cannot invest (cost >= 1) because their cortex is thin; outcome = share of regions
                         left uncovered at equilibrium (the only way a heterogeneous cost changes the equilibria)
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from . import game as G, io as IO, morphometrics as MM, stats as ST
from .config import Config

log = logging.getLogger("gtbrain")


def _boot(x, cohort: pd.DataFrame, extra_covars, n_boot: int, rng: np.random.Generator) -> Dict:
    x = np.asarray(x, float)
    cov = [cohort.Age.to_numpy(float), cohort.SexM.to_numpy(float)] + [np.asarray(e, float) for e in extra_covars]
    yv = cohort.CDR.to_numpy(float)
    est = ST.partial_spearman(x, yv, cov)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        v = ST.partial_spearman(x[i], yv[i], [c[i] for c in cov])["r"]
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (np.quantile(vals, [.025, .975]) if vals else (np.nan, np.nan))
    return {"r": est["r"], "p": est["p"], "lo": float(lo), "hi": float(hi), "n": est["n"]}


def weighted_game_analysis(prep, cfg: Config, rng) -> Dict:
    """Absolute cut-off graphs {r_ij >= 1-c} (= Nash structure of the weighted best-shot game)."""
    co, C, n = prep.cohort, prep.C, len(prep.regions)
    out, rows = {}, []
    for c in cfg.weighted_costs:
        gam, alp, dens = np.zeros(len(co)), np.zeros(len(co)), np.zeros(len(co))
        for s in range(len(co)):
            A = G.absolute_cutoff_graph(C[s], c)
            dens[s] = A.sum() / (n * (n - 1))
            gam[s] = G.min_dominating_set(A, cfg.ilp_time_limit).sum() / n
            alp[s] = G.max_independent_set(A, cfg.ilp_time_limit).sum() / n
        b_g, b_d = _boot(gam, co, [], cfg.n_boot // 2, rng), _boot(dens, co, [], cfg.n_boot // 2, rng)
        b_gd = _boot(gam, co, [dens], cfg.n_boot // 2, rng)
        out[f"c={c:g} (cut-off r>={1 - c:.2f})"] = {
            "cost": c, "cutoff": 1 - c, "mean_density": float(dens.mean()), "density_range": [float(dens.min()), float(dens.max())],
            "mean_gamma_n": float(gam.mean()), "mean_alpha_n": float(alp.mean()), "gamma_n_vs_CDR": b_g,
            "graph_density_vs_CDR": b_d, "gamma_n_vs_CDR_adj_density": b_gd}
        rows.append({"config": f"weighted game c={c:g} (r>={1 - c:.2f}): γ/n", **{k: b_g[k] for k in ("r", "lo", "hi")}})
        rows.append({"config": f"weighted game c={c:g}: γ/n adjusted for graph density", **{k: b_gd[k] for k in ("r", "lo", "hi")}})
    return {"summary": out, "rows": rows,
            "note": "unlike the fixed-density analysis, graph density varies between subjects here; hence the density-adjusted estimate"}


def null_model_analysis(prep, cfg: Config, rng) -> Dict:
    """Compare gamma/n and alpha/n with degree-preserving randomisations of the same graph (Maslov & Sneppen 2002)."""
    co, C, n = prep.cohort, prep.C, len(prep.regions)
    dens = list(cfg.rewire_densities)
    g_obs, g_null, a_obs, a_null = (np.zeros((len(co), len(dens))) for _ in range(4))
    for s in range(len(co)):
        for k, d in enumerate(dens):
            A = MM.threshold_density(C[s], d, cfg.threshold_mode)
            g_obs[s, k] = G.min_dominating_set(A, cfg.ilp_time_limit).sum() / n
            a_obs[s, k] = G.max_independent_set(A, cfg.ilp_time_limit).sum() / n
            Gx = nx.from_numpy_array(A.astype(int)); gv, av = [], []
            for _ in range(cfg.n_rewire):
                H = Gx.copy()
                try:
                    nx.double_edge_swap(H, nswap=10 * H.number_of_edges(), max_tries=10 ** 6, seed=int(rng.integers(1e9)))
                except (nx.NetworkXError, nx.NetworkXAlgorithmError):
                    pass                                                         # too few edges to rewire: keep the graph
                B = nx.to_numpy_array(H, nodelist=range(n)).astype(bool)
                gv.append(G.min_dominating_set(B, cfg.ilp_time_limit).sum() / n)
                av.append(G.max_independent_set(B, cfg.ilp_time_limit).sum() / n)
            g_null[s, k], a_null[s, k] = np.mean(gv), np.mean(av)
    gm, gn_, am, an_ = g_obs.mean(1), g_null.mean(1), a_obs.mean(1), a_null.mean(1)
    items = {"γ/n observed": gm, "γ/n of the degree-preserving null": gn_, "γ/n observed minus null": gm - gn_,
             "α/n observed": am, "α/n observed minus null": am - an_}
    summary, rows = {}, []
    for lab, x in items.items():
        b = _boot(x, co, [], cfg.n_boot // 2, rng)
        summary[lab] = b; rows.append({"config": f"null model: {lab}", **{k: b[k] for k in ("r", "lo", "hi")}})
    summary["mean_gamma_n_observed"] = float(gm.mean()); summary["mean_gamma_n_null"] = float(gn_.mean())
    return {"summary": summary, "rows": rows, "densities": dens, "n_rewire": cfg.n_rewire,
            "reading": "observed - null isolates what the graph's geometry adds beyond its degree sequence"}


def incapable_regions_analysis(prep, cfg: Config, rng) -> Dict:
    """Heterogeneous cost, the only way it changes equilibria: a region whose cortex is >= z0 SD thinner than the healthy
    (CDR=0, leave-one-out) reference cannot invest (cost >= 1).  Outcome: share of regions uncovered at equilibrium."""
    co, n = prep.cohort, len(prep.regions)
    hc = np.flatnonzero((co.CDR == 0).to_numpy())
    if len(hc) < 10:
        return {"summary": {}, "rows": [], "note": "fewer than 10 healthy reference subjects"}
    cfg_t = cfg.updated(features=["ThickAvg", "SurfArea", "GrayVol"], adjust_covariates=False)
    F, regs, used = IO.build_feature_tensor(list(co.ID), cfg_t)
    if regs != prep.regions or used != list(co.ID):
        return {"summary": {}, "rows": [], "note": "region/subject sets differ between feature builds; skipped"}
    T = F[:, :, 0]
    A_all = [MM.threshold_density(prep.C[s], cfg.graph_density, cfg.threshold_mode) for s in range(len(co))]
    out, rows = {}, []
    for z0 in cfg.incapable_z:
        n_inc, unc = np.zeros(len(co)), np.zeros(len(co))
        for s in range(len(co)):
            ref = hc[hc != s]
            mu, sd = T[ref].mean(0), T[ref].std(0, ddof=1)
            z = (mu - T[s]) / np.where(sd > 0, sd, 1.0)
            cost = np.where(z >= z0, cfg.incapable_cost, cfg.cost)
            game = G.PublicGoodsGame.build(A_all[s], cost)
            S = G.sample_equilibria(game, cfg.n_samples, rng)
            covd = (S > 0) | ((S @ A_all[s].astype(float)) > 0)
            unc[s], n_inc[s] = (~covd).mean(), (cost >= 1).sum()
        b_u, b_n = _boot(unc, co, [], cfg.n_boot // 2, rng), _boot(n_inc, co, [], cfg.n_boot // 2, rng)
        b_un = _boot(unc, co, [n_inc], cfg.n_boot // 2, rng)
        out[f"z0={z0:g}"] = {"mean_incapable_regions": float(n_inc.mean()), "mean_uncovered_share": float(unc.mean()),
                             "uncovered_share_vs_CDR": b_u, "n_incapable_vs_CDR": b_n, "uncovered_share_vs_CDR_adj_n_incapable": b_un}
        rows += [{"config": f"incapable regions (z0={z0:g}): uncovered share", **{k: b_u[k] for k in ("r", "lo", "hi")}},
                 {"config": f"incapable regions (z0={z0:g}): number of incapable regions alone", **{k: b_n[k] for k in ("r", "lo", "hi")}},
                 {"config": f"incapable regions (z0={z0:g}): uncovered share | number of incapable regions", **{k: b_un[k] for k in ("r", "lo", "hi")}}]
    return {"summary": out, "rows": rows,
            "caveat": "thickness is also one of the 8 features of the network and defines the incapable regions: this analysis is partly circular "
                      "and is meant to show how the game turns regional atrophy into a coverage loss, not to provide independent evidence"}


def run_extensions(prep, cfg: Config, rng) -> Dict:
    t0 = time.time()
    res = {"weighted_game": weighted_game_analysis(prep, cfg, rng), "null_model": null_model_analysis(prep, cfg, rng),
           "incapable_regions": incapable_regions_analysis(prep, cfg, rng)}
    res["forest_rows"] = res["weighted_game"]["rows"] + res["null_model"]["rows"] + res["incapable_regions"]["rows"]
    res["runtime_seconds"] = round(time.time() - t0, 1)
    log.info("extensions done in %.1fs", res["runtime_seconds"])
    return res
