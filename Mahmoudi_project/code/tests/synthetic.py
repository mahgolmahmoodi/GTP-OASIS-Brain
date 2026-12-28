"""Generate a small FreeSurfer-like dataset on disk (used to test that the pipeline is data-independent)."""
from pathlib import Path

import numpy as np
import pandas as pd

HEADER = ("# ColHeaders  StructName NumVert SurfArea GrayVol ThickAvg ThickStd MeanCurv GausCurv FoldInd CurvInd\n")


def write_stats(path: Path, labels, rng, latent):
    rows = []
    for k, lab in enumerate(labels):
        base = latent[k]
        vals = base + 0.3 * rng.normal(size=8)
        rows.append(f"{lab} {int(1000 + 100 * vals[0])} {1500 + 300 * vals[1]:.1f} {4000 + 900 * vals[2]:.1f} "
                    f"{2.5 + 0.2 * vals[3]:.3f} {0.5 + 0.05 * vals[4]:.3f} {0.1 + 0.02 * vals[5]:.3f} "
                    f"{0.01 + 0.004 * vals[6]:.4f} {20 + 5 * vals[7]:.1f} {1.0 + 0.2 * vals[0]:.2f}")
    path.write_text("# Table of FreeSurfer cortical parcellation anatomical statistics\n" + HEADER + "\n".join(rows) + "\n")


def make_dataset(root: Path, n_subjects=40, n_regions=10, n_retest=5, seed=0, with_exclusions=True):
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    labels = [f"reg{k}" for k in range(n_regions)]
    extra = ["unknown", "corpuscallosum"] if with_exclusions else []
    latent_base = rng.normal(size=(n_regions, 8))
    meta = []
    for s in range(n_subjects):
        cdr = float(rng.choice([0.0, 0.5, 1.0], p=[.5, .35, .15]))
        age = float(rng.integers(61, 95))
        sid = f"S{s:03d}_MR1"
        meta.append({"ID": sid, "M/F": rng.choice(["M", "F"]), "Hand": "R", "Age": age, "Educ": 3, "SES": 2,
                     "MMSE": 30 - 4 * cdr + rng.normal(), "CDR": cdr, "eTIV": 1400 + 50 * rng.normal(),
                     "nWBV": 0.80 - 0.03 * cdr + 0.01 * rng.normal(), "ASF": 1.2, "Delay": np.nan})
        for hemi in ("lh", "rh"):
            d = root / f"stats_{sid}"; d.mkdir(exist_ok=True)
            lat = latent_base + (0.3 * rng.normal(size=latent_base.shape)) * (1 + cdr)
            write_stats(d / f"{hemi}.aparc.stats", labels + extra, rng,
                        np.vstack([lat] + [rng.normal(size=(1, 8))] * len(extra)))
    for s in range(n_retest):                                  # MR2 scans (no CDR, as in OASIS)
        sid = f"R{s:03d}"
        for sess in ("MR1", "MR2"):
            full = f"{sid}_{sess}"
            meta.append({"ID": full, "M/F": "F", "Hand": "R", "Age": 25.0, "Educ": np.nan, "SES": np.nan, "MMSE": np.nan,
                         "CDR": np.nan, "eTIV": 1500.0, "nWBV": 0.82, "ASF": 1.1, "Delay": np.nan})
            for hemi in ("lh", "rh"):
                d = root / f"stats_{full}"; d.mkdir(exist_ok=True)
                write_stats(d / f"{hemi}.aparc.stats", labels, rng, latent_base)
    pd.DataFrame(meta).to_csv(root / "meta.csv", index=False)
    return labels
