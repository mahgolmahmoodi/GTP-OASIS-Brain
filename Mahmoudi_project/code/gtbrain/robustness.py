"""Robustness checks of the substitutability hypothesis (all exploratory).

A. Degree-preserving null model (Maslov & Sneppen 2002): does the association survive when only the degree sequence is kept?
B. Weighted game = absolute similarity cut-off (theorem in game.weighted_nash_profiles): graphs {r >= tau}, tau = 1 - c.
C. Heterogeneous costs: costs c_i < 1 never change the equilibria, so only regions that CANNOT invest (c_i >= 1) matter.
   A region is made incapable if its cortical thickness is >= z0 SD below the healthy (CDR=0) reference (leave-one-out for
   healthy subjects); the outcome is the share of regions left uncovered at (best-response) equilibria.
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


def rewire_degree_preserving(A: np.ndarray, rng: np.random.Generator, nswap_factor: int = 10) -> np.ndarray:
    """Randomise a graph keeping every node's degree (double-edge swaps).  Graphs with < 2 edges are returned unchanged."""
    Gx = nx.from_numpy_array(A.astype(int))
    if Gx.number_of_edges() >= 2:
        try:
            nx.double_edge_swap(Gx, nswap=nswap_factor * Gx.number_of_edges(), max_tries=10 ** 6, seed=int(rng.integers(2 ** 31 - 1)))
        except nx.NetworkXAlgorithmError:           # too few valid swaps: keep the partially randomised (still valid) graph
            pass
    return nx.to_numpy_array(Gx, nodelist=range(len(A))).astype(bool)


def _assoc(x, prep, covars, cfg, rng) -> Dict:
    return ST.bootstrap_partial_spearman(x, prep.cohort.CDR, covars, cfg.n_boot, rng)


def null_model(prep, cfg: Config, rng) -> Dict:
    co = prep.cohort; n = len(prep.regions)
    g_obs = np.zeros((len(co), len(cfg.robustness_densities))); g_null = np.zeros_like(g_obs)
    for s in range(len(co)):
        for k, d in enumerate(cfg.robustness_densities):
            A = MM.threshold_density(prep.C[s], d, cfg.threshold_mode)
            g_obs[s, k] = G.min_dominating_set(A, cfg.ilp_time_limit).sum() / n
            g_null[s, k] = np.mean([G.min_dominating_set(rewire_degree_preserving(A, rng), cfg.ilp_time_limit).sum() / n
                                    for _ in range(cfg.n_rewire)])
    cov = [co.Age, co.SexM]
    obs, nul = g_obs.mean(1), g_null.mean(1)
    res = {"densities": cfg.robustness_densities, "n_rewire_per_graph": cfg.n_rewire,
           "mean_gamma_n_observed": float(obs.mean()), "mean_gamma_n_null": float(nul.mean()),
           "gamma_n_observed_vs_CDR": _assoc(obs, prep, cov, cfg, rng),
           "gamma_n_null_vs_CDR": _assoc(nul, prep, cov, cfg, rng),
           "gamma_n_observed_minus_null_vs_CDR": _assoc(obs - nul, prep, cov, cfg, rng)}
    return res


def absolute_cutoff(prep, cfg: Config, rng) -> Dict:
    co = prep.cohort; n = len(prep.regions); cov = [co.Age, co.SexM]; out = {}
    for tau in cfg.robustness_taus:
        gam, dens = np.zeros(len(co)), np.zeros(len(co))
        for s in range(len(co)):
            A = (prep.C[s] >= tau) & ~np.eye(n, dtype=bool)
            dens[s] = A.sum() / (n * (n - 1)); gam[s] = G.min_dominating_set(A, cfg.ilp_time_limit).sum() / n
        out[f"tau={tau:g} (c={1 - tau:.2f})"] = {
            "mean_density": float(dens.mean()), "density_range": [float(dens.min()), float(dens.max())],
            "mean_gamma_n": float(gam.mean()),
            "gamma_n_vs_CDR": _assoc(gam, prep, cov, cfg, rng),
            "density_vs_CDR": _assoc(dens, prep, cov, cfg, rng),
            "gamma_n_vs_CDR_adj_density": _assoc(gam, prep, cov + [pd.Series(dens)], cfg, rng)}
    return out


def incapable_regions(prep, cfg: Config, rng) -> Dict:
    co = prep.cohort; y = (co.CDR > 0).to_numpy()
    cfg_t = cfg.updated(features=["ThickAvg", "SurfArea", "GrayVol"])
    F, regs, used = IO.build_feature_tensor(list(co.ID), cfg_t)
    if regs != prep.regions or used != list(co.ID):
        raise RuntimeError("thickness tensor does not match the similarity matrices")
    T = F[:, :, 0]; hc = np.flatnonzero(~y); cov = [co.Age, co.SexM]; out = {}
    adjs = [MM.threshold_density(prep.C[s], cfg.graph_density, cfg.threshold_mode) for s in range(len(co))]
    for z0 in cfg.incapable_z0:
        n_inc, unc = np.zeros(len(co)), np.zeros(len(co))
        for s in range(len(co)):
            ref = hc[hc != s]                                      # leave-one-out reference for healthy subjects
            mu, sd = T[ref].mean(0), T[ref].std(0, ddof=1)
            z = (mu - T[s]) / np.where(sd > 0, sd, np.inf)         # > 0: thinner than the healthy reference
            cost = np.where(z >= z0, cfg.incapable_cost, cfg.cost)
            S = G.sample_equilibria(G.PublicGoodsGame.build(adjs[s], cost), cfg.n_samples, rng)
            covd = (S > 0) | ((S @ adjs[s].astype(float)) > 0)
            unc[s], n_inc[s] = (~covd).mean(), (cost >= 1).sum()
        out[f"z0={z0:g}"] = {"mean_incapable_regions": float(n_inc.mean()), "mean_uncovered_share": float(unc.mean()),
                             "uncovered_vs_CDR": _assoc(unc, prep, cov, cfg, rng),
                             "n_incapable_vs_CDR": _assoc(n_inc, prep, cov, cfg, rng),
                             "uncovered_vs_CDR_adj_n_incapable": _assoc(unc, prep, cov + [pd.Series(n_inc)], cfg, rng)}
    return out


def forest_rows(res: Dict) -> pd.DataFrame:
    rows = []
    def add(label, d): rows.append({"config": label, "r": d["r"], "lo": d["lo"], "hi": d["hi"]})
    a = res["A_null_model"]
    add("A. γ/n observed", a["gamma_n_observed_vs_CDR"]); add("A. γ/n of degree-preserving null graphs", a["gamma_n_null_vs_CDR"])
    add("A. γ/n observed minus null", a["gamma_n_observed_minus_null_vs_CDR"])
    for k, v in res["B_absolute_cutoff"].items():
        add(f"B. fixed similarity cut-off {k}: γ/n", v["gamma_n_vs_CDR"]); add(f"B. {k}: γ/n adjusted for graph density", v["gamma_n_vs_CDR_adj_density"])
    for k, v in res["C_incapable_regions"].items():
        add(f"C. thin-cortex regions cannot invest ({k}): uncovered share", v["uncovered_vs_CDR"])
        add(f"C. {k}: number of incapable regions alone", v["n_incapable_vs_CDR"])
        add(f"C. {k}: uncovered share adjusted for number incapable", v["uncovered_vs_CDR_adj_n_incapable"])
    return pd.DataFrame(rows)


def run_all(prep, cfg: Config) -> Dict:
    rng = np.random.default_rng(cfg.seed + 7)
    t = time.time(); res = {"status": "exploratory", "note": "all outcomes are partial Spearman rho with CDR adjusted for age and sex"}
    res["A_null_model"] = null_model(prep, cfg, rng); log.info("robustness A (null model) %.0fs", time.time() - t)
    t = time.time(); res["B_absolute_cutoff"] = absolute_cutoff(prep, cfg, rng); log.info("robustness B %.0fs", time.time() - t)
    t = time.time(); res["C_incapable_regions"] = incapable_regions(prep, cfg, rng); log.info("robustness C %.0fs", time.time() - t)
    return res
