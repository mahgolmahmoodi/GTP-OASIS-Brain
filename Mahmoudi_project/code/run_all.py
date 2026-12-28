#!/usr/bin/env python3
"""One command for the whole project: phase 1, phase 2 (+extensions), optional sensitivity analysis, consistency check.

    python run_all.py --data-dir <OASIS4students folder> [--sensitivity] [--out-dir ../outputs] [any phase-2 option]
"""
import sys

import phase2
from gtbrain.verify import verify_outputs

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--config" not in argv:
        argv = ["--config", "config.json"] + argv
    phase2.main(argv)                                              # phase 1 is executed inside phase 2
    out = argv[argv.index("--out-dir") + 1] if "--out-dir" in argv else "../outputs"
    problems = verify_outputs(out)
    print("ALL OUTPUTS CONSISTENT" if not problems else "PROBLEMS:\n- " + "\n- ".join(problems))
    sys.exit(1 if problems else 0)
