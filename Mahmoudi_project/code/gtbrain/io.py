"""Reading FreeSurfer *.stats files and OASIS metadata."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger("gtbrain")

ATLAS_FILE = {"aparc": "aparc.stats", "a2005s": "aparc.a2005s.stats"}


def parse_stats_table(path: Path) -> pd.DataFrame:
    """Parse the tabular part of a FreeSurfer *.aparc*.stats file.

    Column names are read from the '# ColHeaders' line (never hard-coded positions), so the
    parser keeps working if FreeSurfer adds/reorders columns.
    """
    header: List[str] | None = None
    rows: List[List[str]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("# ColHeaders"):
                header = line.replace("# ColHeaders", "").split()
            elif not line.startswith("#") and line.strip():
                rows.append(line.split())
    if header is None:
        raise ValueError(f"no '# ColHeaders' line in {path}")
    bad = [r for r in rows if len(r) != len(header)]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows do not match header width {len(header)}")
    df = pd.DataFrame(rows, columns=header)
    for c in header[1:]:
        df[c] = pd.to_numeric(df[c])
    return df.set_index(header[0])


def _excluded(name: str, patterns: Sequence[str]) -> bool:
    return any(re.search(p, name, flags=re.IGNORECASE) for p in patterns)


def load_subject_features(subject_dir: Path, cfg: Config) -> pd.DataFrame:
    """Return a (regions x features) frame with index 'lh_<label>' / 'rh_<label>' for one subject."""
    parts = []
    for hemi in ("lh", "rh"):
        f = subject_dir / f"{hemi}.{ATLAS_FILE[cfg.atlas]}"
        t = parse_stats_table(f)
        t = t[[c for c in cfg.features]]
        t = t[[not _excluded(n, cfg.exclude_patterns) for n in t.index]]
        t.index = [f"{hemi}_{n}" for n in t.index]
        parts.append(t)
    return pd.concat(parts)


def load_metadata(csv_path: Path) -> pd.DataFrame:
    meta = pd.read_csv(csv_path)
    meta = meta.rename(columns={"M/F": "Sex"})
    parsed = meta["ID"].str.extract(r"^(?P<Subject>.+)_(?P<Session>MR\d+)$")
    meta["Subject"], meta["Session"] = parsed["Subject"], parsed["Session"]
    if meta["Session"].isna().any():
        raise ValueError("some IDs do not follow <subject>_MR<k>")
    return meta


def subject_dir(cfg: Config, scan_id: str) -> Path:
    return Path(cfg.data_dir) / f"stats_{scan_id}"


def select_cohort(meta: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Primary cohort: first session, age >= age_min, CDR known, stats folder present."""
    m = meta[meta["Session"] == cfg.session].copy()
    n0 = len(m)
    if cfg.require_cdr:
        m = m[m["CDR"].notna()]
    n_cdr = len(m)
    m = m[m["Age"] >= cfg.age_min]
    n_age = len(m)
    has_dir = m["ID"].map(lambda i: subject_dir(cfg, i).is_dir())
    missing = m.loc[~has_dir, "ID"].tolist()
    m = m[has_dir]
    log.info("cohort: %d %s scans -> %d with CDR -> %d aged>=%g -> %d with stats folder",
             n0, cfg.session, n_cdr, n_age, cfg.age_min, len(m))
    m = m.reset_index(drop=True)
    m["Group"] = np.where(m["CDR"] > 0, "CDR>0", "CDR=0")
    m["SexM"] = (m["Sex"] == "M").astype(int)
    m.attrs["missing_folder_ids"] = missing          # eligible by metadata but no stats folder
    m.attrs["funnel"] = {"scans_session": n0, "with_cdr": n_cdr, "age_ok": n_age, "with_stats_folder": len(m)}
    if missing:
        log.warning("%d eligible subjects have no stats folder: %s", len(missing), missing)
    return m


def retest_pairs(meta: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Subjects scanned in both sessions (OASIS-1 reliability design) with both stats folders present."""
    a = meta[meta["Session"] == cfg.session][["Subject", "ID", "Age", "Sex"]].rename(columns={"ID": "ID1"})
    b = meta[meta["Session"] == cfg.retest_session][["Subject", "ID"]].rename(columns={"ID": "ID2"})
    p = a.merge(b, on="Subject")
    ok = [subject_dir(cfg, r.ID1).is_dir() and subject_dir(cfg, r.ID2).is_dir() for r in p.itertuples()]
    return p.loc[np.array(ok, dtype=bool)].reset_index(drop=True)


def build_feature_tensor(ids: Sequence[str], cfg: Config) -> Tuple[np.ndarray, List[str], List[str]]:
    """Stack features of many scans -> array [n_scans, n_regions, n_features].

    Only regions present in *all* scans are kept (reported if any are dropped).
    Scans whose files are missing/corrupt are skipped and reported.
    """
    frames: Dict[str, pd.DataFrame] = {}
    for sid in ids:
        try:
            frames[sid] = load_subject_features(subject_dir(cfg, sid), cfg)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            log.warning("skipping %s: %s", sid, exc)
    if not frames:
        raise RuntimeError("no scans could be read")
    common = None
    for df in frames.values():
        common = set(df.index) if common is None else common & set(df.index)
    first = next(iter(frames.values()))
    regions = [r for r in first.index if r in common]
    dropped = set(first.index) - set(regions)
    if dropped:
        log.warning("regions missing in some scans were dropped: %s", sorted(dropped))
    used = list(frames)
    tensor = np.stack([frames[s].loc[regions, cfg.features].to_numpy(float) for s in used])
    if not np.isfinite(tensor).all():
        raise ValueError("non-finite feature values found")
    return tensor, regions, used


def fingerprint(cfg: Config, ids: Sequence[str]) -> str:
    """SHA-1 over the *contents* of every input file that influences the analysis (so edited or replaced
    files invalidate the cache even if the subject IDs and settings are unchanged)."""
    import hashlib
    h = hashlib.sha1()
    h.update(Path(cfg.data_dir, cfg.metadata_csv).read_bytes())
    for sid in ids:
        for hemi in ("lh", "rh"):
            f = subject_dir(cfg, sid) / f"{hemi}.{ATLAS_FILE[cfg.atlas]}"
            h.update(sid.encode()); h.update(f.read_bytes() if f.exists() else b"<missing>")
    return h.hexdigest()
