"""Automatic consistency check of the delivered output files (independent re-computation from the files themselves)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from . import game as G
from .graphs import read_neighbors_txt


def _adj_from_neighbors(path: Path):
    nb = read_neighbors_txt(path)
    names = list(nb)
    idx = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)), bool)
    problems = []
    for a, lst in nb.items():
        for b in lst:
            if b not in idx:
                problems.append(f"neighbour '{b}' of '{a}' is not a node")
                continue
            A[idx[a], idx[b]] = True
    if (A != A.T).any():
        problems.append("graph_neighbors.txt is not symmetric")
    return names, A, problems


def verify_outputs(out_dir) -> List[str]:
    """Returns a list of problems (empty list = all outputs are mutually consistent)."""
    out = Path(out_dir)
    P: List[str] = []
    names, A, pr = _adj_from_neighbors(out / "graph_neighbors.txt"); P += pr
    js = json.loads((out / "game_output.json").read_text(encoding="utf-8"))
    c = js["game_definition"]["utility"]["cost_c"]
    eq = js["consensus_graph_equilibria"]
    if len(names) != eq["n_nodes"]:
        P.append(f"node count differs: neighbours file {len(names)} vs JSON {eq['n_nodes']}")
    if int(A.sum() // 2) != eq["n_edges"]:
        P.append(f"edge count differs: neighbours file {int(A.sum() // 2)} vs JSON {eq['n_edges']}")
    if not (eq["gamma"] <= eq["ind_dom"] <= eq["alpha"]):
        P.append("gamma <= i <= alpha violated")
    # equilibrium sets recomputed from the neighbours file
    game = G.PublicGoodsGame.build(A, c)
    idx = {n: i for i, n in enumerate(names)}
    for key, size in (("best_nash_investors", eq["ind_dom"]), ("worst_nash_investors", eq["alpha"])):
        S = np.zeros(len(names), int); S[[idx[n] for n in eq[key]]] = 1
        if S.sum() != size: P.append(f"{key}: size {int(S.sum())} != {size}")
        if not game.is_nash(S): P.append(f"{key} is not a Nash equilibrium of the game rebuilt from the files")
    S = np.zeros(len(names), int); S[[idx[n] for n in eq["min_dominating_set"]]] = 1
    if S.sum() != eq["gamma"]: P.append("min_dominating_set size != gamma")
    if not all(S[i] or A[i][S > 0].any() for i in range(len(names))): P.append("min_dominating_set does not dominate the graph")

    # 2-player matrix recomputed from the utility formula
    pm = pd.read_csv(out / "payoff_matrix.csv")
    if len(pm) != 4: P.append("payoff_matrix.csv must have 4 rows")
    val = {"Invest": 1, "Free-ride": 0}
    for r in pm.itertuples():
        sr, sc = val[r.row_strategy], val[r.col_strategy]
        ur = max(sr, sc) - c * sr; uc = max(sr, sc) - c * sc
        if abs(ur - r.u_row) > 1e-9 or abs(uc - r.u_col) > 1e-9:
            P.append(f"payoff_matrix.csv utility mismatch at {r.row_strategy}/{r.col_strategy}")
        if r.n_investors != sr + sc: P.append("payoff_matrix.csv n_investors mismatch")
        ne = (ur >= max(1 - sr, sc) - c * (1 - sr) - 1e-12) and (uc >= max(sr, 1 - sc) - c * (1 - sc) - 1e-12)
        if bool(r.pure_nash) != ne: P.append(f"payoff_matrix.csv Nash flag mismatch at {r.row_strategy}/{r.col_strategy}")
    mixed = js["pair_game"]["mixed_nash"]
    if mixed and abs(mixed["p_row_strategy0"] - (1 - c)) > 1e-9: P.append("mixed equilibrium is not 1-c")
    for pair in (pm.row_player.iloc[0], pm.col_player.iloc[0]):
        if pair not in idx: P.append(f"focal region {pair} not in graph")
    if pm.row_player.iloc[0] in idx and pm.col_player.iloc[0] in idx and pm.row_player.iloc[0] != pm.col_player.iloc[0]:
        if not (js["pair_game"]["config_pair_replaced_by_strongest_edge"] or A[idx[pm.row_player.iloc[0]], idx[pm.col_player.iloc[0]]]):
            P.append("focal pair is not an edge of the graph")

    # 3-player table rebuilt from the graph
    f3 = out / "payoff_matrix_3players.csv"
    if f3.exists():
        t3 = pd.read_csv(f3)
        regs = [col[2:-1] for col in t3.columns if col.startswith("s[")]
        sub = [idx[r] for r in regs]
        g3 = game.induced(sub)
        ref = G.normal_form_table(g3, regs)
        for col in ref.columns:
            if not pd.api.types.is_numeric_dtype(ref[col]) and not pd.api.types.is_bool_dtype(ref[col]):
                if not (ref[col].astype(str).to_numpy() == t3[col].astype(str).to_numpy()).all(): P.append(f"3-player table column {col} differs")
            elif col != "pure_nash":
                if not np.allclose(ref[col].astype(float), t3[col].astype(float), atol=1e-6): P.append(f"3-player table column {col} differs")
        if not (ref["pure_nash"].to_numpy() == t3["pure_nash"].to_numpy()).all(): P.append("3-player Nash flags differ")
        t = js.get("triple_game")
        if t and t["n_pure_nash"] != int(t3.pure_nash.sum()): P.append("3-player Nash count differs between CSV and JSON")

    # subject-level table
    go = pd.read_csv(out / "game_output.csv")
    if len(go) != js["meta"]["n_subjects"]: P.append("game_output.csv rows != n_subjects in JSON")
    if ((go.CDR > 0) != (go.Group == "CDR>0")).any(): P.append("Group labels inconsistent with CDR")
    if not ((go.mean_gamma_norm <= go.mean_ind_dom_norm + 1e-9) & (go.mean_ind_dom_norm <= go.mean_alpha_norm + 1e-9)).all():
        P.append("subject-level gamma <= i <= alpha violated")
    if not ((go.mean_poa >= go.mean_pos - 1e-9) & (go.mean_pos >= 1 - 1e-9)).all(): P.append("subject-level PoA >= PoS >= 1 violated")
    return P
