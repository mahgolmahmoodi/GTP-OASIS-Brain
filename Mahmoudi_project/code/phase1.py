#!/usr/bin/env python3
"""Phase 1 - build the morphometric-similarity brain network and export graph.png + graph_neighbors.txt.

Example:  python phase1.py --data-dir /path/to/OASIS4students --out-dir ../outputs
"""
import argparse
from pathlib import Path

from gtbrain.config import Config
from gtbrain.pipeline import run_phase1, setup_logging


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="JSON config (defaults used if omitted)")
    p.add_argument("--data-dir"); p.add_argument("--out-dir")
    p.add_argument("--atlas", choices=["aparc", "a2005s"])
    p.add_argument("--features", nargs="+"); p.add_argument("--age-min", type=float)
    p.add_argument("--density", type=float, dest="graph_density", help="density of the displayed graph")
    p.add_argument("--threshold-mode", choices=["positive", "abs"], dest="threshold_mode")
    p.add_argument("--adjust-covariates", action="store_true", default=None, dest="adjust_covariates")
    p.add_argument("--no-cache", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    setup_logging()
    cfg = Config.from_json(a.config) if a.config else Config()
    cfg = cfg.updated(data_dir=a.data_dir, out_dir=a.out_dir, atlas=a.atlas, features=a.features,
                      age_min=a.age_min, graph_density=a.graph_density,
                      threshold_mode=a.threshold_mode, adjust_covariates=a.adjust_covariates)
    run_phase1(cfg, use_cache=not a.no_cache)


if __name__ == "__main__":
    main()
