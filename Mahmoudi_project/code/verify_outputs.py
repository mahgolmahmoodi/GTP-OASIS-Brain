#!/usr/bin/env python3
"""Check that all result files in an outputs folder are mutually consistent.   Usage: python verify_outputs.py ../outputs"""
import sys
from gtbrain.verify import verify_outputs

if __name__ == "__main__":
    problems = verify_outputs(sys.argv[1] if len(sys.argv) > 1 else "../outputs")
    print("ALL OUTPUTS CONSISTENT" if not problems else "PROBLEMS:\n- " + "\n- ".join(problems))
    sys.exit(1 if problems else 0)
