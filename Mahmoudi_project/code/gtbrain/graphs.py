"""Graph helpers: neighbour-list file, node grouping (lobes) used for plotting."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

# FreeSurfer lobe convention for the Desikan-Killiany labels (used only for colouring).
LOBES: Dict[str, List[str]] = {
    "frontal": ["caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "paracentral",
                "parsopercularis", "parsorbitalis", "parstriangularis", "precentral",
                "rostralmiddlefrontal", "superiorfrontal", "frontalpole"],
    "parietal": ["inferiorparietal", "postcentral", "precuneus", "superiorparietal", "supramarginal"],
    "temporal": ["bankssts", "entorhinal", "fusiform", "inferiortemporal", "middletemporal",
                 "parahippocampal", "superiortemporal", "temporalpole", "transversetemporal"],
    "occipital": ["cuneus", "lateraloccipital", "lingual", "pericalcarine"],
    "cingulate": ["caudalanteriorcingulate", "isthmuscingulate", "posteriorcingulate",
                  "rostralanteriorcingulate"],
    "insula": ["insula"],
}
LOBE_OF = {lab: lobe for lobe, labs in LOBES.items() for lab in labs}
LOBE_ORDER = ["frontal", "cingulate", "insula", "temporal", "parietal", "occipital", "other"]


def split_name(node: str):
    hemi, label = node.split("_", 1)
    return hemi, label


def node_group(node: str, atlas: str) -> str:
    """Lobe for aparc; for other atlases fall back to gyrus/sulcus type (G_, S_, Pole_, ...)."""
    _, label = split_name(node)
    if atlas == "aparc":
        return LOBE_OF.get(label, "other")
    if label.startswith("G_"):
        return "gyrus"
    if label.startswith("S_"):
        return "sulcus"
    return "other"


def neighbors(adj: np.ndarray, names: Sequence[str]) -> Dict[str, List[str]]:
    return {names[i]: [names[j] for j in np.flatnonzero(adj[i])] for i in range(len(names))}


def write_neighbors_txt(path: Path, adj: np.ndarray, names: Sequence[str]) -> None:
    """Same format as the instructor's example: 'Node: n1, n2' or 'Node: no neighbor'."""
    nb = neighbors(adj, names)
    lines = [f"{k}: {', '.join(sorted(v)) if v else 'no neighbor'}" for k, v in nb.items()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_neighbors_txt(path: Path) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        out[k.strip()] = [] if v == "no neighbor" else [x.strip() for x in v.split(",")]
    return out


def circular_order(names: Sequence[str], atlas: str) -> List[int]:
    """Connectogram order: left hemisphere top->bottom on the left, right hemisphere mirrored,
    grouped by lobe, so homotopic regions face each other."""
    def key(i):
        hemi, label = split_name(names[i])
        g = node_group(names[i], atlas)
        gi = LOBE_ORDER.index(g) if g in LOBE_ORDER else 99
        return gi, label
    lh = sorted([i for i, n in enumerate(names) if n.startswith("lh_")], key=key)
    rh = sorted([i for i, n in enumerate(names) if n.startswith("rh_")], key=key)
    other = [i for i, n in enumerate(names) if not n.startswith(("lh_", "rh_"))]
    return lh + rh[::-1] + other
