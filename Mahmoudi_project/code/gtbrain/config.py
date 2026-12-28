"""Central configuration. Every analysis parameter lives here (no magic numbers in the pipeline)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Optional

ALL_FEATURES = ["SurfArea", "GrayVol", "ThickAvg", "ThickStd",
                "MeanCurv", "GausCurv", "FoldInd", "CurvInd"]

# Labels that are not cortex (or are not parcels) in the FreeSurfer annotation files.
DEFAULT_EXCLUDE = [r"^unknown$", r"^corpuscallosum$", r"medial_wall", r"lat_fissure"]


@dataclass
class Config:
    # ---- input / output -------------------------------------------------
    data_dir: str = "data"                       # folder holding stats_<ID>/ dirs + metadata csv
    metadata_csv: str = "oasis_cross-sectional.csv"
    out_dir: str = "outputs"

    # ---- cohort ---------------------------------------------------------
    session: str = "MR1"                         # primary scan of each subject
    retest_session: str = "MR2"                  # used only for the test-retest reliability analysis
    age_min: float = 60.0                        # CDR>0 subjects are all >=62 y: restrict to common support
    require_cdr: bool = True

    # ---- phase 1: network construction ---------------------------------
    atlas: str = "aparc"                         # 'aparc' (Desikan-Killiany, 66 nodes) or 'a2005s' (Destrieux, 148)
    features: List[str] = field(default_factory=lambda: list(ALL_FEATURES))
    exclude_patterns: List[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDE))
    threshold_mode: str = "positive"             # 'positive': keep the largest r (similarity);  'abs': keep the largest |r|
    adjust_covariates: bool = False              # regress adjust_vars out of every region-feature before building MSNs
    adjust_vars: List[str] = field(default_factory=lambda: ["Age", "SexM", "eTIV"])
    graph_density: float = 0.10                  # density of the *displayed* consensus graph
    density_grid: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20, 0.25, 0.30])

    # ---- phase 2: game ---------------------------------------------------
    cost: float = 0.4                            # investment cost c in (0,1)  (benefit of coverage = 1)
    focal_pair: Optional[List[str]] = None       # e.g. ["lh_entorhinal","lh_parahippocampal"]; None = strongest edge
    n_samples: int = 200                         # random best-response runs per subject (node-level analysis)
    ilp_time_limit: float = 60.0
    robustness_densities: List[float] = field(default_factory=lambda: [0.05, 0.10])   # null-model check
    n_rewire: int = 10                           # degree-preserving rewirings per graph (null model)
    robustness_taus: List[float] = field(default_factory=lambda: [0.5, 0.6, 0.7])     # absolute similarity cut-offs tau = 1 - c
    incapable_z0: List[float] = field(default_factory=lambda: [1.5, 2.0])            # thinning (SD) beyond which a region cannot invest
    incapable_cost: float = 1.5                  # cost (>= 1) of a region that cannot invest
    # ---- extensions (secondary analyses; the primary analysis does not depend on them) ----------
    run_extensions: bool = True
    n_rewire: int = 10                           # degree-preserving randomisations per graph (null model)
    rewire_densities: List[float] = field(default_factory=lambda: [0.05, 0.10])
    weighted_costs: List[float] = field(default_factory=lambda: [0.3, 0.4, 0.5])   # absolute cut-off tau = 1 - c
    incapable_z: List[float] = field(default_factory=lambda: [1.5, 2.0])           # SD below healthy reference
    incapable_cost: float = 1.5                  # cost >= 1: the region can never profitably invest
    sens_densities: List[float] = field(default_factory=lambda: [0.05, 0.10])   # grid used in the sensitivity analysis

    # ---- statistics ------------------------------------------------------
    n_boot: int = 2000
    n_perm: int = 10000                          # permutations for the permutation p-values
    cv_repeats: int = 20
    seed: int = 20240601
    primary_index: str = "gamma_norm"            # pre-specified primary outcome (mean over density_grid)

    # ---------------------------------------------------------------------
    def validate(self) -> "Config":
        for t in self.robustness_taus:
            if not 0.0 < t < 1.0:
                raise ValueError(f"robustness tau {t} must be in (0,1)")
        if self.n_rewire < 1 or self.incapable_cost < 1.0:
            raise ValueError("n_rewire >= 1 and incapable_cost >= 1 are required")
        if any(not 0 < c < 1 for c in self.weighted_costs) or self.incapable_cost < 1:
            raise ValueError("weighted_costs must lie in (0,1) and incapable_cost must be >= 1")
        if self.threshold_mode not in ("positive", "abs"):
            raise ValueError("threshold_mode must be 'positive' or 'abs'")
        if self.atlas not in ("aparc", "a2005s"):
            raise ValueError("atlas must be 'aparc' or 'a2005s'")
        if not 0.0 < self.cost < 1.0:
            raise ValueError("cost must satisfy 0 < cost < 1")
        for d in [self.graph_density, *self.density_grid, *self.sens_densities, *self.robustness_densities]:
            if not 0.0 < d < 1.0:
                raise ValueError(f"density {d} must be in (0,1)")
        if len(self.features) < 3:
            raise ValueError("need at least 3 features to correlate region profiles")
        unknown = set(self.features) - set(ALL_FEATURES)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")
        if self.primary_index not in ("gamma_norm", "ind_dom_norm", "alpha_norm", "poa"):
            raise ValueError("primary_index must be one of gamma_norm, ind_dom_norm, alpha_norm, poa")
        return self

    @property
    def out_path(self) -> Path:
        return Path(self.out_dir)

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        valid = {f.name for f in fields(cls)}
        bad = set(raw) - valid
        if bad:
            raise ValueError(f"unknown config keys: {sorted(bad)}")
        return cls(**raw).validate()

    def updated(self, **overrides) -> "Config":
        """Return a copy with non-None overrides applied (used by the CLI)."""
        d = asdict(self)
        d.update({k: v for k, v in overrides.items() if v is not None})
        return Config(**d).validate()

    def to_dict(self) -> dict:
        return asdict(self)
