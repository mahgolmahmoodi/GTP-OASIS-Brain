"""End-to-end pipeline: data preparation, phase 1 (network) and phase 2 (game + statistics)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import __version__, analysis as AN, extensions as EXT, game as G, graphs as GR, io as IO, morphometrics as MM, plotting as PL, stats as ST
from .config import Config
from .verify import verify_outputs

log = logging.getLogger("gtbrain")

INDEX_COLS, STAT_INDICES, INDEX_LABELS = AN.INDEX_COLS, AN.STAT_INDICES, AN.INDEX_LABELS


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return super().default(o)


def dump_json(obj, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, cls=NpEncoder)


# ----------------------------------------------------------------------------------------------
# data preparation
# ----------------------------------------------------------------------------------------------
@dataclass
class Prepared:
    cfg: Config
    meta: pd.DataFrame
    cohort: pd.DataFrame            # one row per analysed subject (order = rows of C)
    regions: List[str]
    C: np.ndarray                   # [n_subj, n_reg, n_reg] morphometric similarity matrices
    pairs: pd.DataFrame             # test-retest subjects
    C1: np.ndarray                  # session-1 MSNs of the retest subjects
    C2: np.ndarray                  # session-2 MSNs of the retest subjects
    F: Optional[np.ndarray] = None  # raw feature tensor (only when freshly built)
    missing_folder_ids: Optional[List[str]] = None
    unreadable_ids: Optional[List[str]] = None
    redundancy: Optional[pd.DataFrame] = None     # mean between-region correlation of the features (collinearity check)


def _key(cfg: Config, ids: List[str]) -> str:
    blob = json.dumps([cfg.atlas, cfg.features, cfg.exclude_patterns, cfg.session, cfg.retest_session,
                       cfg.age_min, cfg.require_cdr, cfg.adjust_covariates, cfg.adjust_vars if cfg.adjust_covariates else None,
                       ids, IO.fingerprint(cfg, ids)], sort_keys=True)          # settings + file CONTENTS
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def prepare(cfg: Config, use_cache: bool = True) -> Prepared:
    meta = IO.load_metadata(Path(cfg.data_dir) / cfg.metadata_csv)
    cohort = IO.select_cohort(meta, cfg)
    missing = list(cohort.attrs.get("missing_folder_ids", []))
    pairs = IO.retest_pairs(meta, cfg)
    ids_all = list(cohort.ID) + list(pairs.ID1) + list(pairs.ID2)
    key = _key(cfg, ids_all)
    cache = cfg.out_path / "extra" / "cache" / f"msn_{cfg.atlas}_{key}.npz"
    z = np.load(cache, allow_pickle=False) if (use_cache and cache.exists()) else None
    if z is not None and "redundancy" in z.files:
        log.info("using cached similarity matrices (%s)", cache.name)
        p = _assemble(cfg, meta, cohort, pairs, list(z["used"]), list(z["regions"]), z["C_all"])
        p.redundancy = pd.DataFrame(z["redundancy"], index=cfg.features, columns=cfg.features)
    else:
        t0 = time.time()
        uniq = sorted(set(ids_all), key=ids_all.index)
        F, regions, used = IO.build_feature_tensor(uniq, cfg)
        if cfg.adjust_covariates:                       # clinical cohort only; retest scans stay unadjusted
            pos = {sid: i for i, sid in enumerate(used)}
            rows = [pos[i] for i in cohort.ID if i in pos]
            X = cohort.set_index("ID").loc[[used[r] for r in rows], cfg.adjust_vars].to_numpy(float)
            F = F.copy(); F[rows] = MM.adjust_for_covariates(F[rows], X)
        C_all = MM.msn_stack(F)
        log.info("built %d similarity matrices (%d regions, %d features) in %.1fs",
                 len(used), len(regions), len(cfg.features), time.time() - t0)
        red = feature_redundancy(cfg, F[[i for i, sid in enumerate(used) if sid in set(cohort.ID)]])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, key=key, used=np.array(used), regions=np.array(regions), C_all=C_all.astype(np.float32),
                            redundancy=red.to_numpy())
        p = _assemble(cfg, meta, cohort, pairs, used, regions, C_all)
        p.F, p.redundancy = F, red
        p.unreadable_ids = [i for i in uniq if i not in set(used)]
    p.missing_folder_ids = missing
    if p.unreadable_ids is None:                                   # cache hit: derive from what was stored
        stored = set(map(str, p_used_from_cache(cache)))
        p.unreadable_ids = [i for i in dict.fromkeys(ids_all) if i not in stored]
    return p


def p_used_from_cache(cache: Path):
    return np.load(cache, allow_pickle=False)["used"]


def _assemble(cfg, meta, cohort, pairs, used, regions, C_all) -> Prepared:
    pos = {s: i for i, s in enumerate(used)}
    C_all = np.asarray(C_all, dtype=float)
    cohort = cohort[cohort.ID.isin(pos)].reset_index(drop=True)
    C = C_all[[pos[i] for i in cohort.ID]]
    ok = pairs.ID1.isin(pos) & pairs.ID2.isin(pos)
    pairs = pairs[ok].reset_index(drop=True)
    C1 = C_all[[pos[i] for i in pairs.ID1]] if len(pairs) else np.zeros((0, len(regions), len(regions)))
    C2 = C_all[[pos[i] for i in pairs.ID2]] if len(pairs) else np.zeros((0, len(regions), len(regions)))
    return Prepared(cfg, meta, cohort, list(regions), C, pairs, C1, C2)


# ----------------------------------------------------------------------------------------------
# phase 1
# ----------------------------------------------------------------------------------------------
def feature_redundancy(cfg: Config, F: np.ndarray) -> pd.DataFrame:
    """Mean (over subjects) Pearson correlation between features across regions - documents collinearity."""
    sd = F.std(1, keepdims=True)
    Z = (F - F.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)
    nf = F.shape[2]
    M = np.zeros((nf, nf))
    for a in range(nf):
        for b in range(nf):
            M[a, b] = np.nanmean([np.corrcoef(Z[s, :, a], Z[s, :, b])[0, 1] for s in range(F.shape[0])])
    return pd.DataFrame(M, index=cfg.features, columns=cfg.features)


def consensus_graph(prep: Prepared, density: float):
    W = MM.fisher_mean(prep.C)
    return W, MM.threshold_density(W, density, prep.cfg.threshold_mode)


def run_phase1(cfg: Config, use_cache: bool = True) -> Dict:
    out = cfg.out_path
    (out / "extra").mkdir(parents=True, exist_ok=True)
    prep = prepare(cfg, use_cache)
    W, adj = consensus_graph(prep, cfg.graph_density)
    names = prep.regions
    GR.write_neighbors_txt(out / "graph_neighbors.txt", adj, names)
    PL.fig_consensus_graph(out / "graph.png", adj, W, names, cfg.atlas, {"n_subjects": len(prep.cohort), "density": cfg.graph_density})
    PL.fig_msn_overview(out / "extra" / "fig_msn_overview.png", W, names, cfg.atlas, cfg.graph_density)
    pd.DataFrame(W, index=names, columns=names).to_csv(out / "extra" / "consensus_similarity_matrix.csv", float_format="%.5f")
    prep.cohort.drop(columns=["Delay"], errors="ignore").to_csv(out / "extra" / "cohort.csv", index=False)
    red = prep.redundancy
    if red is not None:
        red.to_csv(out / "extra" / "feature_redundancy.csv", float_format="%.3f")
    gc = AN.group_comparison(prep, cfg)
    PL.fig_group_graphs(out / "extra" / "fig_group_graphs.png", gc, names, cfg.atlas, cfg.graph_density,
                        int((prep.cohort.CDR == 0).sum()), int((prep.cohort.CDR > 0).sum()))
    deg = adj.sum(1)
    top = np.argsort(-deg, kind="stable")[:10]
    import networkx as nx
    Gx = nx.from_numpy_array(adj.astype(int))
    n_tie = sum(MM.threshold_has_tie(C, d, cfg.threshold_mode) for C in prep.C for d in cfg.density_grid)
    summary = {
        "n_subjects": len(prep.cohort),
        "cohort_funnel": prep.cohort.attrs.get("funnel"),
        "eligible_without_stats_folder": prep.missing_folder_ids,
        "unreadable_or_inconsistent_scans": prep.unreadable_ids,
        "groups": prep.cohort.Group.value_counts().to_dict(),
        "cdr_levels": {str(k): int(v) for k, v in prep.cohort.CDR.value_counts().sort_index().items()},
        "atlas": cfg.atlas, "n_regions": len(names), "features": cfg.features,
        "threshold_mode": cfg.threshold_mode, "covariate_adjusted": cfg.adjust_covariates,
        "graph_density": cfg.graph_density, "n_edges": int(adj.sum() // 2),
        "n_isolated_nodes": int((deg == 0).sum()), "n_components": nx.number_connected_components(Gx),
        "mean_degree": float(deg.mean()),
        "n_interhemispheric_edges": int(sum(1 for i, j in np.argwhere(np.triu(adj, 1)) if names[i][:2] != names[j][:2])),
        "top_degree_nodes": [{"node": names[i], "degree": int(deg[i])} for i in top],
        "age_by_group": prep.cohort.groupby("Group").Age.agg(["mean", "std", "min", "max"]).round(2).to_dict("index"),
        "sex_by_group": prep.cohort.groupby("Group").SexM.mean().round(3).to_dict(),
        "mean_edge_correlation_between_features": None if red is None else red.round(3).to_dict(),
        "threshold_ties_across_subjects_and_densities": int(n_tie),
        "tie_rule": "stable sort of the upper triangle (row-major pair order); no tie occurred" if n_tie == 0 else
                    "stable sort of the upper triangle (row-major pair order) decides ties at the cut-off",
        "group_graphs": {k: gc[k] for k in ("edge_jaccard_between_group_graphs", "n_edges_tested", "n_edges_fdr05", "min_q", "top_edges")},
        "n_retest_pairs": len(prep.pairs),
    }
    dump_json(summary, out / "extra" / "phase1_summary.json")
    log.info("phase 1 done: %d nodes, %d edges, %d isolated", len(names), summary["n_edges"], summary["n_isolated_nodes"])
    return summary


# ----------------------------------------------------------------------------------------------
# phase 2
# ----------------------------------------------------------------------------------------------
def pick_focal_pair(cfg: Config, adj, W, names):
    """Configured pair if it is an edge; otherwise (with a warning) the strongest edge of the graph."""
    E = np.argwhere(np.triu(adj, 1))
    if len(E) == 0:
        raise ValueError("the graph has no edge: raise graph_density (a game on a graph needs at least one interaction)")
    if cfg.focal_pair:
        try:
            idx = [names.index(n) for n in cfg.focal_pair]
        except ValueError as exc:
            raise ValueError(f"unknown region in focal_pair: {exc}")
        if len(idx) == 2 and idx[0] != idx[1] and adj[idx[0], idx[1]]:
            return idx, False
        log.warning("focal_pair %s is not an edge at density %.2f -> using the strongest edge instead", cfg.focal_pair, cfg.graph_density)
    k = int(np.argmax([W[i, j] for i, j in E]))
    return [int(E[k][0]), int(E[k][1])], bool(cfg.focal_pair)


def pick_focal_triple(adj, W):
    """Induced path a-v-b (a,b non-adjacent) around the highest-degree node; fallback: any connected triple."""
    deg = adj.sum(1)
    for v in np.argsort(-deg, kind="stable"):
        nb = np.flatnonzero(adj[v])
        best, bw = None, -np.inf
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                if not adj[nb[a], nb[b]]:
                    w = W[v, nb[a]] + W[v, nb[b]]
                    if w > bw:
                        best, bw = [int(nb[a]), int(v), int(nb[b])], w
        if best:
            return best
    for v in np.argsort(-deg, kind="stable"):                        # fallback: triangle / any 2-neighbour triple
        nb = np.flatnonzero(adj[v])
        if len(nb) >= 2:
            return [int(nb[0]), int(v), int(nb[1])]
    return None


OUTCOME_TEXT = {(1, 1): "both regions pay: redundant provision (good provided twice)",
                (1, 0): "row region pays, column region free-rides: efficient provision",
                (0, 1): "column region pays, row region free-rides: efficient provision",
                (0, 0): "nobody pays: the good is not provided (both uncovered)"}


def _pair_tables(game_pair: G.PublicGoodsGame, names2, cost):
    """Payoff matrix as one table that keeps OUTCOME (what happens) and UTILITY (its numeric value) apart."""
    A, B = G.bimatrix_2x2(game_pair)
    sol = G.solve_bimatrix_2x2(A, B)
    strat = ["Invest", "Free-ride"]; val = {0: 1, 1: 0}
    rows = []
    for r in (0, 1):
        for c in (0, 1):
            prof = (val[r], val[c])
            rows.append({"cost_c": cost, "row_player": names2[0], "col_player": names2[1],
                         "row_strategy": strat[r], "col_strategy": strat[c],
                         "outcome": OUTCOME_TEXT[prof], "n_investors": sum(prof),
                         "good_provided": bool(sum(prof) > 0),
                         "u_row": A[r, c], "u_col": B[r, c], "pure_nash": (r, c) in sol["pure"]})
    return A, B, sol, pd.DataFrame(rows)


def _run_phase2(cfg: Config, use_cache: bool = True, with_reliability: bool = True, with_extras: bool = True) -> Dict:
    from . import extras as EX
    t0 = time.time()
    out = cfg.out_path
    (out / "extra").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    run_phase1(cfg, use_cache)            # the game is defined on the phase-1 graph: (re)build it with the same config
    prep = prepare(cfg, use_cache)
    names = prep.regions
    W, adj = consensus_graph(prep, cfg.graph_density)
    full = G.PublicGoodsGame.build(adj, cfg.cost)

    # ---- game on the consensus graph ----------------------------------------------------------
    eq = G.equilibrium_indices(adj, cfg.ilp_time_limit)
    sets = {"Social optimum (min. dominating set)": G.min_dominating_set(adj, cfg.ilp_time_limit),
            "Best Nash (smallest independent dominating set)": G.min_independent_dominating_set(adj, cfg.ilp_time_limit),
            "Worst Nash (maximum independent set)": G.max_independent_set(adj, cfg.ilp_time_limit)}
    for lab, S in sets.items():
        if lab.startswith(("Best", "Worst")):
            assert full.is_nash(S), f"{lab} is not a Nash equilibrium"
    n_ne, exact = G.count_maximal_independent_sets(adj)
    lp_primal, lp_dual = G.fractional_domination(adj)
    PL.fig_equilibria(out / "extra" / "fig_equilibria.png", adj, W, names, cfg.atlas,
                      {k: v for k, v in sets.items() if not k.startswith("Social")},
                      "Pure Nash equilibria of the public-goods game on the consensus graph (stars = investors)")

    # ---- the matrices requested in the assignment ---------------------------------------------
    pair, fallback = pick_focal_pair(cfg, adj, W, names)
    pnames = [names[i] for i in pair]
    gp = G.PublicGoodsGame.build(np.array([[0, 1], [1, 0]], bool), cfg.cost)
    A2, B2, sol, pair_tab = _pair_tables(gp, pnames, cfg.cost)
    pair_tab.insert(3, "edge_weight_r", float(W[pair[0], pair[1]]))
    pair_tab.to_csv(out / "payoff_matrix.csv", index=False, float_format="%.6f")
    triple = pick_focal_triple(adj, W)
    triple_info, P3_names, P3_adj, P3_sets, seq = None, [], np.zeros((0, 0), bool), [], None
    if triple:
        g3 = full.induced(triple)
        tnames = [names[i] for i in triple]
        t3 = G.normal_form_table(g3, tnames); t3.insert(0, "cost_c", cfg.cost)
        t3.to_csv(out / "payoff_matrix_3players.csv", index=False, float_format="%.6f")   # official output (3-player game)
        ne3 = [np.flatnonzero(r) for r in G.enumerate_pure_nash(g3)]
        triple_info = {"regions": tnames, "payoff_table_file": "payoff_matrix_3players.csv",
                       "graph": "induced path/triple of the consensus graph (other regions removed)", "n_pure_nash": len(ne3),
                       "pure_nash_investors": [[tnames[i] for i in s] for s in ne3]}
        P3_names, P3_adj, P3_sets = tnames, g3.adj, ne3
        if with_extras:
            seq = EX.sequential_outputs(g3, tnames, cfg, out)
            triple_info["sequential_game"] = seq
    PL.fig_game_overview(out / "extra" / "fig_game_payoff.png", A2, B2, sol["pure"], sol["mixed"], pnames,
                         cfg.cost, P3_names, P3_adj, P3_sets)
    risk = EX.risk_outputs(cfg, out) if with_extras else None

    # ---- subject-level indices & clinical statistics ----------------------------------------------
    t1 = time.time()
    long_df = AN.subject_indices(prep.C, cfg.density_grid, cfg.ilp_time_limit, cfg.threshold_mode)
    log.info("subject-level game indices: %d graphs in %.1fs", len(long_df), time.time() - t1)
    wide = AN.wide_means(long_df, prep.cohort)
    long_ann = long_df.merge(prep.cohort[["Group", "CDR"]], left_on="idx", right_index=True)
    long_out = long_df.merge(prep.cohort[["ID", "Age", "Sex", "CDR", "MMSE", "nWBV"]], left_on="idx", right_index=True)
    long_out.drop(columns="idx").to_csv(out / "extra" / "subject_indices_by_density.csv", index=False, float_format="%.6f")
    cols = ["ID", "Age", "Sex", "CDR", "Group", "MMSE", "nWBV"] + [f"mean_{c}" for c in INDEX_COLS]
    wide[cols].to_csv(out / "game_output.csv", index=False, float_format="%.6f")
    assoc = AN.association_table(wide, cfg, rng)
    prim = cfg.primary_index
    PL.fig_group_indices(out / "extra" / "fig_group_indices.png", long_ann, wide, prim, INDEX_LABELS[prim])
    per_density, y = [], (wide.CDR > 0).astype(int).to_numpy()
    for d in cfg.density_grid:
        sub = AN.wide_means(long_df, prep.cohort, [d])
        pr = ST.partial_spearman(sub[f"mean_{prim}"], sub.CDR, [sub.Age, sub.SexM])
        per_density.append({"density": d, "partial_rho_CDR": pr["r"], "p": pr["p"], "auc": ST.auc_binary(sub[f"mean_{prim}"], y)})

    nodes = AN.node_level(prep, cfg, rng)
    nodes.to_csv(out / "extra" / "node_effects.csv", index=False, float_format="%.6f")
    PL.fig_node_effects(out / "extra" / "fig_node_effects.png", nodes, "Nash investment probability")
    if with_extras:
        gc = AN.group_comparison(prep, cfg)
        EX.subject_pdf(out, prep, cfg, long_df, wide, gc)

    rel = None
    if with_reliability:
        rel = AN.reliability(prep, cfg, rng)
        if "icc_indices" in rel:
            PL.fig_reliability(out / "extra" / "fig_reliability.png", rel["pair_table"], rel["icc_indices"],
                               rel["within"], rel["between"], prim, INDEX_LABELS[prim])
            rel["pair_table"].to_csv(out / "extra" / "reliability_pairs.csv", float_format="%.6f")

    ext = None
    if with_extras and cfg.run_extensions:
        ext = EXT.run_extensions(prep, cfg, rng)
        frows = pd.DataFrame(ext["forest_rows"])
        if len(frows):
            frows.to_csv(out / "extra" / "extensions_forest.csv", index=False, float_format="%.4f")
            PL.fig_forest(out / "extra" / "fig_extensions.png", frows,
                          "partial Spearman ρ with CDR | age, sex  (95% bootstrap CI)",
                          "Extensions: weighted game, degree-preserving null model, regions unable to invest")

    # ---- JSON ------------------------------------------------------------------------------------
    result = {
        "meta": {"software_version": __version__, "config": cfg.to_dict(), "n_subjects": len(prep.cohort),
                 "provenance": provenance(cfg, prep),
                 "groups": prep.cohort.Group.value_counts().to_dict(), "n_regions": len(names),
                 "milp_status": "every MILP was solved to proven optimality (mip gap 0); otherwise the run aborts",
                 "runtime_seconds": round(time.time() - t0, 1)},
        "game_definition": EX.game_definition(cfg),
        "pair_game": {"regions": pnames, "edge_weight_r": float(W[pair[0], pair[1]]), "config_pair_replaced_by_strongest_edge": fallback,
                      "strategy_order": ["Invest", "Free-ride"], "payoff_row": A2, "payoff_col": B2,
                      "outcomes": {f"{r.row_strategy}/{r.col_strategy}": r.outcome for r in pair_tab.itertuples()},
                      "pure_nash": [[["Invest", "Free-ride"][r], ["Invest", "Free-ride"][c]] for r, c in sol["pure"]],
                      "mixed_nash": sol["mixed"],
                      "note": "payoffs do not depend on the edge weight: the game uses the topology only (see game_definition)"},
        "triple_game": triple_info,
        "risk_attitude_extension": risk,
        "consensus_graph_equilibria": {**eq, "n_pure_nash_at_least": n_ne, "n_pure_nash_is_exact": exact,
                                       "lp_relaxation_primal": lp_primal, "lp_relaxation_dual": lp_dual,
                                       "best_nash_investors": [names[i] for i in np.flatnonzero(sets["Best Nash (smallest independent dominating set)"])],
                                       "worst_nash_investors": [names[i] for i in np.flatnonzero(sets["Worst Nash (maximum independent set)"])],
                                       "min_dominating_set": [names[i] for i in np.flatnonzero(sets["Social optimum (min. dominating set)"])]},
        "clinical_analysis": {"primary_index": prim, "primary_hypothesis":
                              "regions are less substitutable in CDR>0 -> larger minimum dominating set (gamma/n)",
                              "status": "exploratory (an earlier exploratory run on the same data informed the design)",
                              "indices": assoc, "primary_index_by_density": per_density,
                              "node_level_significant_FDR05": nodes[nodes.q_bh < 0.05]["node"].tolist()},
        "reliability": None if rel is None else {k: v for k, v in rel.items() if k not in ("pair_table", "within", "between")},
        "extensions": None if ext is None else {k: v for k, v in ext.items() if k != "forest_rows"},
    }
    dump_json(result, out / "game_output.json")
    problems = verify_outputs(out)                      # independent re-computation from the written files
    if problems:
        raise RuntimeError("output consistency check failed:\n- " + "\n- ".join(problems))
    result["meta"]["consistency_check"] = "passed"
    dump_json(result, out / "game_output.json")
    log.info("phase 2 done in %.1fs (consistency check passed)", time.time() - t0)
    return result


def provenance(cfg: Config, prep: Prepared) -> Dict:
    """What is needed to reproduce / audit this run: versions, data fingerprint, seed, command."""
    import importlib.metadata as md, platform, sys
    ids = list(prep.cohort.ID) + list(prep.pairs.ID1) + list(prep.pairs.ID2)
    vers = {p: md.version(p) for p in ("numpy", "scipy", "pandas", "networkx", "scikit-learn", "matplotlib")}
    return {"python": platform.python_version(), "packages": vers, "seed": cfg.seed,
            "data_fingerprint_sha1": IO.fingerprint(cfg, ids),
            "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:])}


class _FileLog:
    """Write the log of one run to outputs/extra/run_log.txt (in addition to the console)."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.h = logging.FileHandler(path, mode="w", encoding="utf-8")
        self.h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))

    def __enter__(self):
        log.addHandler(self.h); log.setLevel(logging.INFO); return self

    def __exit__(self, *exc):
        log.removeHandler(self.h); self.h.close()


def run_phase2(cfg: Config, use_cache: bool = True, with_reliability: bool = True, with_extras: bool = True) -> Dict:
    with _FileLog(cfg.out_path / "extra" / "run_log.txt"):
        log.info("run started; config: %s", json.dumps(cfg.to_dict(), default=str))
        return _run_phase2(cfg, use_cache, with_reliability, with_extras)


def run_sensitivity(cfg: Config, n_boot: int = 500, use_cache: bool = True) -> pd.DataFrame:
    df = AN.run_sensitivity(cfg, prepare, n_boot, use_cache)
    out = cfg.out_path / "extra"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sensitivity.csv", index=False, float_format="%.5f")
    PL.fig_sensitivity(out / "fig_sensitivity.png", df, INDEX_LABELS[cfg.primary_index])
    return df


def run_robustness(cfg: Config, use_cache: bool = True) -> Dict:
    """Exploratory robustness checks (null model, fixed similarity cut-off = weighted game, regions that cannot invest)."""
    from . import robustness as RB
    out = cfg.out_path / "extra"; out.mkdir(parents=True, exist_ok=True)
    prep = prepare(cfg, use_cache)
    res = RB.run_all(prep, cfg)
    res["config"] = {k: cfg.to_dict()[k] for k in ("robustness_densities", "n_rewire", "robustness_taus", "incapable_z0",
                                                   "incapable_cost", "cost", "graph_density", "n_boot", "seed")}
    dump_json(res, out / "robustness_results.json")
    df = RB.forest_rows(res)
    df.to_csv(out / "robustness_forest.csv", index=False, float_format="%.4f")
    PL.fig_forest(out / "fig_robustness.png", df, "partial Spearman ρ with CDR | age, sex   (95% bootstrap CI)",
                  "Exploratory robustness checks of the substitutability hypothesis")
    return res
