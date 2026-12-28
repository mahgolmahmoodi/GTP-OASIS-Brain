"""Subject-level game indices and the statistical analyses built on them."""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import game as G, morphometrics as MM, stats as ST
from .config import Config

log = logging.getLogger("gtbrain")

INDEX_COLS = ["gamma_norm", "ind_dom_norm", "alpha_norm", "poa", "pos", "n_isolated"]
STAT_INDICES = ["gamma_norm", "ind_dom_norm", "alpha_norm", "poa", "n_isolated"]
INDEX_LABELS = {"gamma_norm": "minimum dominating set γ/n", "ind_dom_norm": "best Nash i/n",
                "alpha_norm": "worst Nash α/n", "poa": "price of anarchy α/γ", "n_isolated": "isolated regions"}


# ----------------------------------------------------------------------------------------------
def subject_indices(C: np.ndarray, densities: Sequence[float], time_limit: float, mode: str = "positive") -> pd.DataFrame:
    """Game-theoretic indices of every subject's graph at every density (long format).
    Every MILP is solved to proven optimality (gap 0) or an exception is raised."""
    rows = []
    for s in range(C.shape[0]):
        for d in densities:
            r = G.equilibrium_indices(MM.threshold_density(C[s], d, mode), time_limit)
            rows.append({"idx": s, "density": d, **{k: r[k] for k in ("gamma", "ind_dom", "alpha", *INDEX_COLS)}})
    return pd.DataFrame(rows)


def wide_means(long_df: pd.DataFrame, cohort: pd.DataFrame, densities=None) -> pd.DataFrame:
    df = long_df if densities is None else long_df[long_df.density.isin(list(densities))]
    m = df.groupby("idx")[INDEX_COLS].mean().add_prefix("mean_")
    out = cohort.copy()
    for c in m.columns:
        out[c] = m[c].to_numpy()
    return out


# ----------------------------------------------------------------------------------------------
def association_table(wide: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> Dict:
    """Primary / secondary clinical analyses for every index (mean over the density grid).

    All analyses use the SAME subjects (wide); MMSE is missing for some, so its n is reported.
    Multiple-testing families (Benjamini-Hochberg) are fixed in advance:
      A: 5 indices x CDR;  B: 5 indices x MMSE;  (node-level and edge-level families are separate).
    AUC is 'unadjusted': P(index of a random CDR>0 subject > index of a random CDR=0 subject)."""
    y = (wide.CDR > 0).astype(int).to_numpy()
    if min(y.sum(), (1 - y).sum()) < 5:
        raise ValueError("need at least 5 subjects per clinical group")
    cov = [wide.Age, wide.SexM]
    res = {}
    for name in STAT_INDICES:
        x = wide[f"mean_{name}"].to_numpy()
        mw = ST.mann_whitney(x, y)
        lo, hi = ST.bootstrap_auc_ci(x, y, cfg.n_boot, rng)
        base = wide[["Age", "SexM", "nWBV"]].to_numpy(float)
        full = np.column_stack([base, x])
        lr = ST.logistic_lr_test(base, full, y)
        cv0 = ST.cv_auc(base, y, cfg.cv_repeats, cfg.seed)
        cv1 = ST.cv_auc(full, y, cfg.cv_repeats, cfg.seed)
        res[name] = {
            "label": INDEX_LABELS[name],
            "mean_CDR0": mw["mean_neg"], "mean_CDRpos": mw["mean_pos"],
            "auc_unadjusted_CDRpos_higher": mw["auc"], "auc_ci95": [lo, hi], "mannwhitney_p": mw["p"],
            "partial_spearman_CDR_adj_age_sex": ST.partial_spearman(x, wide.CDR, cov, cfg.n_perm, rng),
            "partial_spearman_MMSE_adj_age_sex": ST.partial_spearman(x, wide.MMSE, cov, cfg.n_perm, rng),
            "spearman_with_age": ST.partial_spearman(x, wide.Age),
            "incremental_over_age_sex_nWBV": {"LR_chi2": lr["chi2"], "LR_p": lr["p"], "coef_std": lr["coef_last"],
                                              "cv_auc_base": cv0[0], "cv_auc_full": cv1[0], "cv_auc_gain": cv1[0] - cv0[0],
                                              "cv_auc_sd_base": cv0[1], "cv_auc_sd_full": cv1[1]},
        }
    for fam, key in (("CDR", "partial_spearman_CDR_adj_age_sex"), ("MMSE", "partial_spearman_MMSE_adj_age_sex")):
        q = ST.benjamini_hochberg([res[k][key]["p"] for k in STAT_INDICES])
        for k, v in zip(STAT_INDICES, q):
            res[k][f"partial_spearman_{fam}_q_BH"] = float(v)
    # direction-aware reference predictors (non game-theoretic), unadjusted AUC for CDR>0
    res["_reference_predictors"] = {
        "nWBV (lower = positive)": ST.auc_binary(-wide["nWBV"], y),
        "Age (higher = positive)": ST.auc_binary(wide["Age"], y),
        "MMSE (lower = positive)": ST.auc_binary(-wide["MMSE"].fillna(wide["MMSE"].median()), y),
    }
    res["_sample"] = {"n": int(len(wide)), "n_CDR0": int((1 - y).sum()), "n_CDRpos": int(y.sum()),
                      "n_with_MMSE": int(wide["MMSE"].notna().sum()),
                      "fdr_families": {"A": "5 game indices x CDR (BH)", "B": "5 game indices x MMSE (BH)",
                                       "C": "66 (or n_regions) node-level tests (BH)", "D": "all edge-wise group tests (BH)"}}
    return res


# ----------------------------------------------------------------------------------------------
def node_level(prep, cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """For every region: how often is it an investor in Nash equilibria reached by random best-response runs?"""
    y = (prep.cohort.CDR > 0).to_numpy()
    n_sub, n = len(prep.cohort), len(prep.regions)
    freq = np.zeros((n_sub, n))
    for s in range(n_sub):
        A = MM.threshold_density(prep.C[s], cfg.graph_density, cfg.threshold_mode)
        freq[s] = G.sample_equilibria(G.PublicGoodsGame.build(A, cfg.cost), cfg.n_samples, rng).mean(0)
    rows = []
    for j, nm in enumerate(prep.regions):
        a, b = freq[y, j], freq[~y, j]
        if a.std() == 0 and b.std() == 0 and a.mean() == b.mean():
            p, auc = 1.0, 0.5
        else:
            mw = ST.mann_whitney(freq[:, j], y.astype(int)); p, auc = mw["p"], mw["auc"]
        rows.append({"node": nm, "invest_prob_CDR0": b.mean(), "invest_prob_CDRpos": a.mean(),
                     "diff": a.mean() - b.mean(), "auc": auc, "p": p})
    df = pd.DataFrame(rows)
    df["q_bh"] = ST.benjamini_hochberg(df.p.to_numpy())
    return df


# ----------------------------------------------------------------------------------------------
def reliability(prep, cfg: Config, rng: np.random.Generator) -> Dict:
    if len(prep.pairs) < 5:
        return {"n_pairs": int(len(prep.pairs)), "note": "too few pairs"}
    L1 = subject_indices(prep.C1, cfg.density_grid, cfg.ilp_time_limit, cfg.threshold_mode)
    L2 = subject_indices(prep.C2, cfg.density_grid, cfg.ilp_time_limit, cfg.threshold_mode)
    m1 = L1.groupby("idx")[INDEX_COLS].mean(); m2 = L2.groupby("idx")[INDEX_COLS].mean()
    icc, pair_df = {}, pd.DataFrame(index=m1.index)
    for k in STAT_INDICES:
        M = np.column_stack([m1[k], m2[k]])
        lo, hi = ST.bootstrap_icc(M, cfg.n_boot, rng)
        icc[k] = {"icc": ST.icc_2_1(M), "lo": lo, "hi": hi}
        pair_df[f"{k}_s1"], pair_df[f"{k}_s2"] = m1[k], m2[k]
    e1, e2 = MM.edge_vectors(prep.C1), MM.edge_vectors(prep.C2)
    n = len(e1)
    within = np.array([np.corrcoef(e1[i], e2[i])[0, 1] for i in range(n)])
    between = np.array([np.corrcoef(e1[i], e2[j])[0, 1] for i in range(n) for j in range(n) if i != j])
    edge_icc = np.array([ST.icc_2_1(np.column_stack([e1[:, k], e2[:, k]])) for k in range(e1.shape[1])])
    return {"n_pairs": int(n), "age_range": [float(prep.pairs.Age.min()), float(prep.pairs.Age.max())],
            "icc_indices": icc, "pair_table": pair_df, "within": within, "between": between,
            "within_mean_r": float(within.mean()), "between_mean_r": float(between.mean()),
            "edge_icc_median": float(np.nanmedian(edge_icc)),
            "edge_icc_quartiles": [float(x) for x in np.nanquantile(edge_icc, [.25, .75])]}


# ----------------------------------------------------------------------------------------------
def group_comparison(prep, cfg: Config) -> Dict:
    """Separate consensus graphs for CDR=0 and CDR>0 and an edge-wise group test (BH-FDR over all edges)."""
    y = (prep.cohort.CDR > 0).to_numpy()
    n = len(prep.regions)
    W0, W1 = MM.fisher_mean(prep.C[~y]), MM.fisher_mean(prep.C[y])
    A0 = MM.threshold_density(W0, cfg.graph_density, cfg.threshold_mode)
    A1 = MM.threshold_density(W1, cfg.graph_density, cfg.threshold_mode)
    iu = MM.upper_idx(n)
    jac = float((A0[iu] & A1[iu]).sum() / max(1, (A0[iu] | A1[iu]).sum()))
    E = MM.edge_vectors(prep.C)
    mw = sps.mannwhitneyu(E[y], E[~y], axis=0)
    q = ST.benjamini_hochberg(mw.pvalue)
    z = np.arctanh(np.clip(E, -0.999999, 0.999999))
    diff = z[y].mean(0) - z[~y].mean(0)
    order = np.argsort(mw.pvalue)[:5]
    names = prep.regions
    return {"W0": W0, "W1": W1, "A0": A0, "A1": A1, "diff_matrix": _sym(diff, n),
            "edge_jaccard_between_group_graphs": jac, "n_edges_tested": int(E.shape[1]),
            "n_edges_fdr05": int((q < 0.05).sum()), "min_q": float(np.nanmin(q)),
            "top_edges": [{"edge": f"{names[iu[0][k]]} -- {names[iu[1][k]]}", "p": float(mw.pvalue[k]), "q": float(q[k]),
                           "mean_z_diff_CDRpos_minus_CDR0": float(diff[k])} for k in order],
            "sig_mask": _sym((q < 0.05).astype(float), n) > 0}


def _sym(v: np.ndarray, n: int) -> np.ndarray:
    M = np.zeros((n, n)); iu = MM.upper_idx(n)
    M[iu] = v; return M + M.T


# ----------------------------------------------------------------------------------------------
def _boot_partial(wide, col, n_boot, rng, covars=("Age", "SexM")):
    r = ST.bootstrap_partial_spearman(wide[col], wide.CDR, [wide[c] for c in covars], n_boot, rng)
    return r["r"], r["lo"], r["hi"]


def run_sensitivity(cfg: Config, prepare_fn, n_boot: int = 500, use_cache: bool = True) -> pd.DataFrame:
    """Re-estimate the primary association (partial Spearman of the primary index with CDR | age, sex)
    under alternative analysis choices.  Variants use cfg.sens_densities so that the 146-region
    Destrieux graphs stay tractable (exact MILP on dense 146-node graphs takes ~2 s per graph)."""
    rng = np.random.default_rng(cfg.seed + 1)
    f0 = list(cfg.features); sd = list(cfg.sens_densities)
    col = f"mean_{cfg.primary_index}"
    variants = [("aparc, all features (reference)", cfg),
                ("aparc, without GrayVol (volume = area x thickness)", cfg.updated(features=[f for f in f0 if f != "GrayVol"])),
                ("aparc, morphometry only (area, vol, thickness)", cfg.updated(features=[f for f in f0 if f in ("SurfArea", "GrayVol", "ThickAvg", "ThickStd")])),
                ("aparc, edges ranked by |r| instead of r", cfg.updated(threshold_mode="abs")),
                ("aparc, features adjusted for age, sex, eTIV", cfg.updated(adjust_covariates=True)),
                ("aparc, age >= 65", cfg.updated(age_min=65.0)),
                ("Destrieux a2005s atlas", cfg.updated(atlas="a2005s"))]
    rows, ref_wide = [], None
    for label, c in variants:
        t = time.time()
        prep = prepare_fn(c, use_cache)
        wide = wide_means(subject_indices(prep.C, sd, c.ilp_time_limit, c.threshold_mode), prep.cohort)
        if ref_wide is None:
            ref_wide = wide
        r, lo, hi = _boot_partial(wide, col, n_boot, rng)
        rows.append({"config": f"{label} [n={len(wide)}, {len(prep.regions)} regions, density {','.join(f'{d:.0%}' for d in sd)}]",
                     "n": len(wide), "regions": len(prep.regions), "r": r, "lo": lo, "hi": hi,
                     "auc": ST.auc_binary(wide[col], (wide.CDR > 0).astype(int))})
        log.info("sensitivity '%s' done in %.1fs", label, time.time() - t)
    for sex, lab in ((0, "females only"), (1, "males only")):
        sub = ref_wide[ref_wide.SexM == sex]
        if sub.CDR.gt(0).sum() >= 8 and sub.CDR.eq(0).sum() >= 8:
            r, lo, hi = _boot_partial(sub, col, n_boot, rng, covars=("Age",))
            rows.append({"config": f"aparc, {lab} [n={len(sub)}, adjusted for age]", "n": len(sub),
                         "regions": len(ref_wide), "r": r, "lo": lo, "hi": hi,
                         "auc": ST.auc_binary(sub[col], (sub.CDR > 0).astype(int))})
    prep = prepare_fn(cfg, use_cache)
    ld = subject_indices(prep.C, cfg.density_grid, cfg.ilp_time_limit, cfg.threshold_mode)
    for lab, sel in (("aparc, full density grid", list(cfg.density_grid)),
                     ("aparc, densities <= 15% only", [d for d in cfg.density_grid if d <= 0.15]),
                     ("aparc, densities >= 20% only", [d for d in cfg.density_grid if d >= 0.20])):
        if not sel: continue
        wide = wide_means(ld, prep.cohort, sel)
        r, lo, hi = _boot_partial(wide, col, n_boot, rng)
        rows.append({"config": f"{lab} [n={len(wide)}, density {','.join(f'{d:.0%}' for d in sel)}]", "n": len(wide),
                     "regions": len(prep.regions), "r": r, "lo": lo, "hi": hi,
                     "auc": ST.auc_binary(wide[col], (wide.CDR > 0).astype(int))})
    return pd.DataFrame(rows)
