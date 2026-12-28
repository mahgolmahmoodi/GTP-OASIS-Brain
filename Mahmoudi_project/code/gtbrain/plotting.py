"""Publication-style figures (English labels only; no hard-coded node names or counts)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .graphs import circular_order, node_group, split_name

GROUP_COLORS = {"frontal": "#1b9e77", "cingulate": "#e6ab02", "insula": "#a6761d", "temporal": "#d95f02",
                "parietal": "#7570b3", "occipital": "#e7298a", "gyrus": "#1b9e77", "sulcus": "#7570b3",
                "other": "#666666"}
CLR_HC, CLR_AD = "#2c7fb8", "#d7301f"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 200, "axes.titleweight": "bold"})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _positions(names, atlas):
    order = circular_order(names, atlas)
    n = len(order)
    ang = np.deg2rad(90 + (np.arange(n) + 0.5) * 360.0 / n)
    pos = np.zeros((len(names), 2)); theta = np.zeros(len(names))
    for k, i in enumerate(order):
        pos[i] = (np.cos(ang[k]), np.sin(ang[k])); theta[i] = ang[k]
    return pos, theta


def _bezier(p, q, bend=0.25, m=24):
    t = np.linspace(0, 1, m)[:, None]
    c = (p + q) / 2 * bend
    return (1 - t) ** 2 * p + 2 * (1 - t) * t * c + t ** 2 * q


def draw_circular_graph(ax, adj, W, names, atlas, highlight: Optional[Sequence[int]] = None,
                        label_size: Optional[float] = None, title: str = "", show_labels=True):
    n = len(names)
    pos, theta = _positions(names, atlas)
    iu = np.argwhere(np.triu(adj, 1))
    if len(iu):
        w = np.array([W[i, j] for i, j in iu])
        order = np.argsort(w)
        segs = [_bezier(pos[iu[k][0]], pos[iu[k][1]]) for k in order]
        wn = (w[order] - w.min()) / (np.ptp(w) + 1e-12)
        cols = plt.cm.viridis_r(0.15 + 0.8 * wn); cols[:, 3] = 0.25 + 0.45 * wn
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.5 + 1.0 * wn))
    deg = adj.sum(1)
    groups = [node_group(nm, atlas) for nm in names]
    sizes = 22 + 9 * deg
    ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=[GROUP_COLORS.get(g, "#666") for g in groups],
               edgecolor="white", linewidth=0.6, zorder=3)
    if highlight is not None and len(highlight):
        h = np.asarray(highlight, int)
        ax.scatter(pos[h, 0], pos[h, 1], s=sizes[h] + 70, facecolor="none", edgecolor="black",
                   linewidth=2.0, zorder=4)
        ax.scatter(pos[h, 0], pos[h, 1], s=14, c="black", marker="*", zorder=5)
    if show_labels:
        fs = label_size or max(3.5, min(8.0, 380.0 / n))
        for i, nm in enumerate(names):
            hemi, lab = split_name(nm)
            deg_ = np.rad2deg(theta[i]) % 360
            flip = 90 < deg_ < 270
            ax.text(1.09 * np.cos(theta[i]), 1.09 * np.sin(theta[i]), f"{hemi[0].upper()}·{lab}",
                    rotation=deg_ + (180 if flip else 0), rotation_mode="anchor",
                    ha="right" if flip else "left", va="center", fontsize=fs)
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.55, 1.55); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, pad=2)
    ax.text(-1.5, 1.45, "Left hemisphere", fontsize=8, color="#444", ha="left")
    ax.text(1.5, 1.45, "Right hemisphere", fontsize=8, color="#444", ha="right")


def _lobe_legend(ax, groups):
    present = [g for g in GROUP_COLORS if g in set(groups)]
    handles = [Patch(color=GROUP_COLORS[g], label=g) for g in present]
    ax.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), frameon=False,
              bbox_to_anchor=(0.5, -0.04), fontsize=9)


def fig_consensus_graph(path, adj, W, names, atlas, info: Dict):
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    ttl = (f"Consensus morphometric-similarity graph  (n={info['n_subjects']} subjects, {len(names)} regions, "
           f"density {info['density']:.0%}, {int(adj.sum() // 2)} edges)")
    draw_circular_graph(ax, adj, W, names, atlas, title=ttl)
    _lobe_legend(ax, [node_group(n, atlas) for n in names])
    ax.text(0, -1.52, "node size ∝ degree · edge colour/width ∝ similarity r", ha="center", fontsize=8, color="#444")
    _save(fig, path)


def fig_msn_overview(path, W, names, atlas, density: float):
    order = circular_order(names, atlas)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    im = ax.imshow(W[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("Group-mean morphometric similarity matrix")
    h = sum(n.startswith("lh_") for n in names)
    ax.axhline(h - .5, color="k", lw=.8); ax.axvline(h - .5, color="k", lw=.8)
    ax.set_xticks([h / 2, h + (len(names) - h) / 2]); ax.set_xticklabels(["left hemi", "right hemi"])
    ax.set_yticks([h / 2, h + (len(names) - h) / 2]); ax.set_yticklabels(["left hemi", "right hemi"], rotation=90, va="center")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="similarity r")
    ax = axes[1]
    iu = np.triu_indices(len(names), 1); w = W[iu]
    ax.hist(w, bins=50, color="#6a8caf", edgecolor="white")
    thr = np.sort(w)[-max(1, int(round(density * w.size)))]
    ax.axvline(thr, color=CLR_AD, lw=2); ax.text(thr, ax.get_ylim()[1] * .92, f"  density {density:.0%}\n  r ≥ {thr:.2f}",
                                                  color=CLR_AD, va="top")
    ax.set_xlabel("edge weight r (all region pairs)"); ax.set_ylabel("number of pairs")
    ax.set_title("Edge-weight distribution & threshold")
    fig.tight_layout(); _save(fig, path)


def fig_game_overview(path, A, B, pure, mixed, pair_names, c, P3_names, P3_adj, P3_nash_sets):
    fig = plt.figure(figsize=(12.5, 5.0))
    ax = fig.add_axes([0.03, 0.08, 0.50, 0.82]); ax.axis("off")
    strat = ["Invest", "Free-ride"]
    ax.set_title(f"Payoff matrix of the pair game  (c = {c:g})   [row: {pair_names[0]}, col: {pair_names[1]}]", fontsize=10)
    for r in range(2):
        for cc in range(2):
            ne = (r, cc) in pure
            ax.add_patch(plt.Rectangle((0.22 + cc * 0.38, 0.52 - r * 0.32), 0.38, 0.32,
                                       facecolor="#d9f0d3" if ne else "#f2f2f2", edgecolor="k", lw=1.2))
            ax.text(0.22 + cc * 0.38 + 0.19, 0.52 - r * 0.32 + 0.16, f"({A[r, cc]:.2f}, {B[r, cc]:.2f})",
                    ha="center", va="center", fontsize=12, fontweight="bold" if ne else None)
            if ne:
                ax.text(0.22 + cc * 0.38 + 0.19, 0.52 - r * 0.32 + 0.04, "pure Nash", ha="center", fontsize=8, color="#238b45")
    for k, s in enumerate(strat):
        ax.text(0.22 + k * 0.38 + 0.19, 0.88, s, ha="center", fontsize=11)
        ax.text(0.20, 0.52 - k * 0.32 + 0.16, s, ha="right", va="center", fontsize=11)
    if mixed:
        ax.text(0.22, 0.12, f"mixed Nash: each region invests with prob. {mixed['p_row_strategy0']:.2f} (= 1−c); "
                            f"expected payoff {mixed['row_payoff']:.2f}", fontsize=10, color="#555")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # right: path-of-3 illustration (best vs worst Nash)
    for k, S in enumerate(P3_nash_sets):
        axk = fig.add_axes([0.58 + k * 0.205, 0.30, 0.19, 0.45]); axk.axis("off")
        xs = np.array([0.0, 1.0, 2.0])[:len(P3_names)]; ys = np.zeros(len(xs))
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                if P3_adj[i, j]:
                    axk.plot([xs[i], xs[j]], [0, 0], color="#888", lw=2, zorder=1)
        for i in range(len(xs)):
            inv = i in S
            axk.scatter(xs[i], 0, s=900, c="#fdae61" if inv else "#e0e0e0", edgecolor="k", linewidth=2 if inv else 1, zorder=2)
            axk.text(xs[i], -0.45 if i % 2 == 0 else -0.8, P3_names[i], ha="center", fontsize=7)
        axk.set_xlim(-.5, 2.5); axk.set_ylim(-1, 1)
        axk.set_title(f"Nash #{k + 1}: {len(S)} investor(s)", fontsize=9)
    fig.text(0.58, 0.86, "Equilibria of the focal 3-region path (investors in orange)", fontsize=10, fontweight="bold")
    fig.text(0.58, 0.14, "Different equilibria need different numbers of investors → price of anarchy.", fontsize=9, color="#555")
    _save(fig, path)


def fig_equilibria(path, adj, W, names, atlas, sets: Dict[str, np.ndarray], title: str):
    k = len(sets)
    fig, axes = plt.subplots(1, k, figsize=(8.5 * k, 8.8))
    axes = np.atleast_1d(axes)
    for ax, (lab, S) in zip(axes, sets.items()):
        draw_circular_graph(ax, adj, W, names, atlas, highlight=np.flatnonzero(S),
                            title=f"{lab}: {int(np.sum(S))} investors", label_size=None)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    _save(fig, path)


def fig_group_indices(path, long_df, subj_df, index_name: str, label: str, mmse_available=True):
    import pandas as pd
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    for grp, clr in (("CDR=0", CLR_HC), ("CDR>0", CLR_AD)):
        sub = long_df[long_df.Group == grp].groupby("density")[index_name]
        m, se = sub.mean(), sub.std() / np.sqrt(sub.count())
        ax.errorbar(m.index, m.values, yerr=1.96 * se.values, color=clr, marker="o", capsize=3, label=f"{grp} (n={int(sub.count().iloc[0])})")
    ax.set_xlabel("graph density"); ax.set_ylabel(label); ax.legend(frameon=False); ax.set_title("A. Density sweep (mean ± 95% CI)")
    ax = axes[1]
    cats = [(0.0, "0"), (0.5, "0.5"), (1.0, "≥1")]
    data = [subj_df.loc[(subj_df.CDR == lo) if lo < 1 else (subj_df.CDR >= 1), f"mean_{index_name}"].values for lo, _ in cats]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
    for patch, clr in zip(bp["boxes"], (CLR_HC, "#fdae61", CLR_AD)):
        patch.set_facecolor(clr); patch.set_alpha(0.65)
    rng = np.random.default_rng(0)
    for k, d in enumerate(data):
        ax.scatter(rng.normal(k + 1, 0.06, len(d)), d, s=9, color="k", alpha=0.35, zorder=3)
    ax.set_xticks(range(1, 4)); ax.set_xticklabels([f"CDR {c}\n(n={len(d)})" for (_, c), d in zip(cats, data)])
    ax.set_ylabel(f"{label} (mean over densities)"); ax.set_title("B. By clinical dementia rating")
    ax = axes[2]
    if mmse_available:
        x = subj_df[f"mean_{index_name}"].values; y = subj_df["MMSE"].values
        ax.scatter(x, y, s=14, c=np.where(subj_df.CDR > 0, CLR_AD, CLR_HC), alpha=0.7)
        from scipy.stats import spearmanr
        r, p = spearmanr(x, y)
        ax.set_title(f"C. vs MMSE (unadjusted Spearman ρ={r:.2f}, p={p:.3g})", fontsize=9.5)
        ax.set_xlabel(f"{label} (mean over densities)"); ax.set_ylabel("MMSE")
    fig.tight_layout(); _save(fig, path)


def fig_node_effects(path, node_df, label: str):
    d = node_df.sort_values("auc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.2, max(5, 0.19 * len(d))))
    cols = np.where(d["q_bh"] < 0.05, CLR_AD, "#9ecae1")
    ax.barh(range(len(d)), d["auc"] - 0.5, color=cols)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d["node"], fontsize=6 if len(d) > 80 else 7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("AUC − 0.5   (>0: investor more often in CDR>0)")
    nsig = int((d["q_bh"] < 0.05).sum())
    ax.set_title(f"Per-region change in {label}\n(red = FDR q<0.05; significant regions: {nsig} of {len(d)})")
    _save(fig, path)


def fig_reliability(path, pair_df, icc_rows, within, between, index_name: str, label: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    x, y = pair_df[f"{index_name}_s1"], pair_df[f"{index_name}_s2"]
    ax.scatter(x, y, s=28, color="#3182bd")
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); pad = 0.05 * (hi - lo + 1e-9)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
    r = icc_rows[index_name]
    ax.set_title(f"A. Test–retest of {label}\nICC(2,1)={r['icc']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  (n={len(x)})")
    ax.set_xlabel("session 1"); ax.set_ylabel("session 2")
    ax = axes[1]
    ax.boxplot([within, between], widths=0.5, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#c6dbef"))
    ax.set_xticks([1, 2]); ax.set_xticklabels(["same subject\n(session 1 vs 2)", "different subjects"])
    ax.set_ylabel("correlation of whole MSN edge vectors")
    ax.set_title("B. Individual identifiability of the network")
    fig.tight_layout(); _save(fig, path)


def fig_sensitivity(path, rows, label: str):
    d = rows.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(d) + 1.8))
    y = np.arange(len(d))[::-1]
    ax.errorbar(d["r"], y, xerr=[d["r"] - d["lo"], d["hi"] - d["r"]], fmt="o", color="#08519c", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(d["config"], fontsize=9)
    ax.set_xlabel(f"partial Spearman ρ({label}, CDR | age, sex)  with 95% bootstrap CI")
    ax.set_title("Sensitivity of the primary association to analysis choices")
    _save(fig, path)


# ----------------------------------------------------------------------------------------------
# extensions: game tree, risk attitude, group graphs, per-subject contact sheets
# ----------------------------------------------------------------------------------------------
def fig_game_tree(path, tree, order_names, leaf_payoffs, spe_path, title):
    """Extensive form of the sequential 3-region game; thick orange line = backward-induction (SPE) path."""
    import itertools
    n = len(order_names)
    leaves = sorted(itertools.product((1, 0), repeat=n))           # Invest branch drawn on top
    ypos = {h: float(-i) for i, h in enumerate(leaves)}

    def y(h):
        return ypos[h] if len(h) == n else float(np.mean([y(h + (a,)) for a in (1, 0)]))

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    on_path = {tuple(spe_path[:k]) for k in range(n + 1)}
    def draw(h):
        if len(h) == n:
            return
        for a in (1, 0):
            c = h + (a,)
            hot = h in on_path and c in on_path
            ax.plot([len(h), len(c)], [y(h), y(c)], color="#f16913" if hot else "#9a9a9a", lw=3.2 if hot else 1.2, zorder=1)
            ax.text((len(h) + len(c)) / 2, (y(h) + y(c)) / 2 + 0.12, "Invest" if a else "Free-ride", fontsize=7.5,
                    ha="center", color="#a63603" if hot else "#555", rotation=0)
            draw(c)
    draw(())
    for h, info in tree.items():
        hot = h in on_path
        ax.scatter(len(h), y(h), s=520, c="#fdd0a2" if hot else "#f0f0f0", edgecolor="k", zorder=3)
        ax.text(len(h), y(h), str(len(h) + 1), fontsize=10, fontweight="bold", ha="center", va="center", zorder=4)
    for h in leaves:
        hot = h == tuple(spe_path)
        ax.text(n + 0.08, ypos[h], "(" + ", ".join(f"{v:.2f}" for v in leaf_payoffs[h]) + ")", va="center", fontsize=8.5,
                fontweight="bold" if hot else None, color="#a63603" if hot else "#222")
    legend = "   ".join(f"{k + 1} = {nm}" for k, nm in enumerate(order_names))
    ax.text(0.0, 0.995, "mover (circle number):  " + legend + "\npayoff vectors at the leaves follow the same order",
            transform=ax.transAxes, fontsize=9, va="top", color="#333")
    ax.set_xlim(-0.3, n + 1.5); ax.set_ylim(min(ypos.values()) - 0.6, 1.2); ax.axis("off")
    ax.set_title(title, fontsize=11, pad=22)
    _save(fig, path)


def fig_risk(path, rows, costs):
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for c in costs:
        sub = [r for r in rows if r["cost"] == c]
        ax.plot([r["rho"] for r in sub], [r["p_invest_closed_form"] for r in sub], lw=2, label=f"c = {c:g}")
    ax.axvline(1.0, color="k", ls="--", lw=1); ax.text(1.02, 0.03, "risk-neutral", fontsize=8)
    ax.axvspan(ax.get_xlim()[0], 1.0, color="#deebf7", alpha=0.5, zorder=0)
    ax.set_xlabel("risk attitude ρ in U(x)=x^ρ   (ρ<1 risk-averse, ρ>1 risk-seeking)")
    ax.set_ylabel("equilibrium probability of investing  p* = (1−c)^ρ")
    ax.set_ylim(0, 1.02); ax.legend(frameon=False); ax.set_title("Mixed equilibrium of the pair game under expected utility")
    _save(fig, path)


def fig_group_graphs(path, gc, names, atlas, density, n0, n1):
    fig = plt.figure(figsize=(17, 6.2))
    for k, (A, W, ttl) in enumerate(((gc["A0"], gc["W0"], f"CDR = 0  (n={n0})"), (gc["A1"], gc["W1"], f"CDR > 0  (n={n1})"))):
        ax = fig.add_axes([0.0 + k * 0.30, 0.03, 0.30, 0.9])
        draw_circular_graph(ax, A, W, names, atlas, title=f"{ttl} — {int(A.sum() // 2)} edges", show_labels=False)
    ax = fig.add_axes([0.66, 0.12, 0.30, 0.72])
    order = circular_order(names, atlas)
    D = gc["diff_matrix"][np.ix_(order, order)]
    lim = max(0.05, np.nanmax(np.abs(D)))
    im = ax.imshow(D, cmap="PiYG_r", vmin=-lim, vmax=lim)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines[:].set_visible(False)
    ax.set_title(f"Δ similarity (Fisher z), CDR>0 − CDR=0\nedge Jaccard of the two graphs = {gc['edge_jaccard_between_group_graphs']:.2f};"
                 f" FDR-significant edges: {gc['n_edges_fdr05']} of {gc['n_edges_tested']}", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle(f"Group-wise consensus graphs (density {density:.0%})", fontsize=13, fontweight="bold", y=0.99)
    _save(fig, path)


def subject_contact_sheets(path, cohort, C, names, atlas, density, mode, extra_cols, group_graph_info, per_page=12):
    """Multi-page PDF: one tiny graph per subject (all subjects), sorted by CDR then ID."""
    from matplotlib.backends.backend_pdf import PdfPages
    from . import morphometrics as MM
    order = circular_order(names, atlas)
    n = len(names)
    pos, _ = _positions(names, atlas)
    groups = [node_group(nm, atlas) for nm in names]
    colors = [GROUP_COLORS.get(g, "#666") for g in groups]
    idx = cohort.sort_values(["CDR", "ID"]).index.to_list()
    cols, rows_ = 4, 3
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3)); ax = fig.add_axes([0.05, 0.05, 0.9, 0.9]); ax.axis("off")
        lines = ["All individual morphometric-similarity graphs (one per analysed subject)", "",
                 f"{len(cohort)} subjects · {n} nodes (cortical regions) · each graph keeps the strongest {density:.0%} of region pairs "
                 f"({int(round(density * n * (n - 1) / 2))} edges)", "",
                 "Node colour = lobe, circular layout: left hemisphere on the left, right hemisphere mirrored on the right.",
                 "Title of each cell:  scan ID · CDR · MMSE · γ/n (minimum dominating set / nodes) · α/n (worst Nash / nodes)", "",
                 f"Sorted by CDR (0 → 2) then ID.  Group consensus graphs: edge Jaccard overlap = {group_graph_info['edge_jaccard_between_group_graphs']:.2f}; "
                 f"edges significantly different after FDR: {group_graph_info['n_edges_fdr05']} of {group_graph_info['n_edges_tested']}."]
        ax.text(0, 0.95, "\n".join(lines), va="top", fontsize=11, linespacing=1.6, wrap=True)
        present = [g for g in GROUP_COLORS if g in set(groups)]
        ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in present], loc="lower left", ncol=len(present), frameon=False)
        pdf.savefig(fig); plt.close(fig)
        for p0 in range(0, len(idx), per_page):
            fig, axes = plt.subplots(rows_, cols, figsize=(11.7, 8.3))
            for ax, i in zip(axes.ravel(), idx[p0:p0 + per_page]):
                A = MM.threshold_density(C[i], density, mode)
                segs = [np.vstack([pos[a], pos[b]]) for a, b in np.argwhere(np.triu(A, 1))]
                ax.add_collection(LineCollection(segs, colors="#2c4f8a", linewidths=0.4, alpha=0.45, rasterized=True))
                ax.scatter(pos[:, 0], pos[:, 1], s=7, c=colors, zorder=3, linewidths=0)
                ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect("equal"); ax.axis("off")
                r = cohort.loc[i]
                mm = "NA" if np.isnan(r["MMSE"]) else f"{r['MMSE']:.0f}"
                ax.set_title(f"{r['ID']} · CDR {r['CDR']:g} · MMSE {mm}\nγ/n={extra_cols['gamma_norm'][i]:.3f} · α/n={extra_cols['alpha_norm'][i]:.3f}", fontsize=7.5)
            for ax in axes.ravel()[len(idx[p0:p0 + per_page]):]:
                ax.axis("off")
            fig.suptitle(f"Subject graphs {p0 + 1}–{min(p0 + per_page, len(idx))} of {len(idx)}", fontsize=9, y=0.995)
            fig.tight_layout(rect=(0, 0, 1, 0.97)); pdf.savefig(fig, dpi=130); plt.close(fig)


def fig_forest(path, rows, xlabel, title):
    d = rows.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 0.42 * len(d) + 1.8))
    y = np.arange(len(d))[::-1]
    ax.errorbar(d["r"], y, xerr=[d["r"] - d["lo"], d["hi"] - d["r"]], fmt="o", color="#08519c", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(d["config"], fontsize=8.5)
    ax.set_xlabel(xlabel); ax.set_title(title)
    _save(fig, path)


def fig_forest(path, rows, xlabel, title):
    d = rows.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 0.44 * len(d) + 1.8))
    y = np.arange(len(d))[::-1]
    ax.errorbar(d["r"], y, xerr=[d["r"] - d["lo"], d["hi"] - d["r"]], fmt="o", color="#08519c", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(d["config"], fontsize=8.5)
    ax.set_xlabel(xlabel); ax.set_title(title)
    _save(fig, path)
