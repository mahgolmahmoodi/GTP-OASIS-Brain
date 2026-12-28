#!/usr/bin/env python3
"""Phase 2 - network public-goods game on the phase-1 graph: payoff matrix, Nash equilibria,
subject-level indices, clinical statistics, test-retest reliability (and optional sensitivity analysis).

Example:  python phase2.py --data-dir /path/to/OASIS4students --out-dir ../outputs --cost 0.4
"""
import argparse

from gtbrain.config import Config
from gtbrain.pipeline import run_phase2, run_robustness, run_sensitivity, setup_logging


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--data-dir"); p.add_argument("--out-dir")
    p.add_argument("--atlas", choices=["aparc", "a2005s"]); p.add_argument("--features", nargs="+")
    p.add_argument("--age-min", type=float)
    p.add_argument("--density", type=float, dest="graph_density")
    p.add_argument("--densities", type=float, nargs="+", dest="density_grid")
    p.add_argument("--cost", type=float, help="investment cost c in (0,1)")
    p.add_argument("--focal-pair", nargs=2, dest="focal_pair")
    p.add_argument("--n-samples", type=int); p.add_argument("--n-boot", type=int); p.add_argument("--seed", type=int)
    p.add_argument("--threshold-mode", choices=["positive", "abs"], dest="threshold_mode")
    p.add_argument("--adjust-covariates", action="store_true", default=None, dest="adjust_covariates")
    p.add_argument("--n-perm", type=int, dest="n_perm")
    p.add_argument("--skip-reliability", action="store_true")
    p.add_argument("--no-extensions", action="store_true", help="skip the secondary analyses (weighted game, null model, incapable regions)")
    p.add_argument("--no-extras", action="store_true", help="skip sequential game, risk extension and the subject-graph PDF")
    p.add_argument("--sensitivity", action="store_true", help="also run the sensitivity analysis (slower)")
    p.add_argument("--only-sensitivity", action="store_true")
    p.add_argument("--robustness", action="store_true", help="also run the exploratory robustness checks (null model, fixed cut-off, incapable regions; ~2 min)")
    p.add_argument("--only-robustness", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    setup_logging()
    cfg = Config.from_json(a.config) if a.config else Config()
    cfg = cfg.updated(**{k: getattr(a, k) for k in ("data_dir", "out_dir", "atlas", "features", "age_min", "graph_density",
                                                    "density_grid", "cost", "focal_pair", "n_samples", "n_boot", "seed",
                                                    "threshold_mode", "adjust_covariates", "n_perm")})
    if not (a.only_sensitivity or a.only_robustness):
        run_phase2(cfg, use_cache=not a.no_cache, with_reliability=not a.skip_reliability, with_extras=not a.no_extras)
    if a.sensitivity or a.only_sensitivity:
        run_sensitivity(cfg, use_cache=not a.no_cache)
    if a.robustness or a.only_robustness:
        run_robustness(cfg, use_cache=not a.no_cache)


if __name__ == "__main__":
    main()
