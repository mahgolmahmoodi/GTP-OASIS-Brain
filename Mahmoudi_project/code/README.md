# gtbrain – morphometric-similarity brain networks + a network public-goods game (OASIS-1)

```
code/
  phase1.py        # network:  -> outputs/graph.png, outputs/graph_neighbors.txt
  phase2.py        # game:     -> outputs/payoff_matrix.csv (2 players), payoff_matrix_3players.csv, game_output.json/csv
  config.json      # every parameter (cost c, densities, atlas, features, age filter, seed, focal pair ...)
  gtbrain/         # config, io, morphometrics, graphs, game, stats, analysis, extras, plotting, pipeline
  run_all.py       # ONE command: phase 1 + phase 2 + extensions (+ sensitivity) + consistency check
  verify_outputs.py# re-computes the result files from themselves and checks that they agree
  tests/           # 53 unit / end-to-end tests (incl. a synthetic FreeSurfer-like data set)
outputs/           # required results: graph.png, graph_neighbors.txt, payoff_matrix.csv (2-player), payoff_matrix_3players.csv, game_output.json/csv
```
**Run** (from `code/`; `--data-dir` = folder that contains the `stats_<ID>/` folders and `oasis_cross-sectional.csv`):
```
pip install -r requirements.txt
python run_all.py --data-dir <OASIS4students folder> [--sensitivity]      # everything, ~4 min on one CPU (+2.5 min sensitivity)
# or step by step:
python phase1.py --config config.json --data-dir <OASIS4students folder>
python phase2.py --config config.json --data-dir <OASIS4students folder> [--no-extensions] [--sensitivity]
python verify_outputs.py ../outputs
python -m unittest discover -s tests -t .
```
Any parameter can be overridden on the command line (`--cost 0.6 --density 0.15 --atlas a2005s --threshold-mode abs
--adjust-covariates --focal-pair lh_entorhinal rh_entorhinal ...`). `phase2.py` also writes figures, tables and a PDF with
all individual graphs to `outputs/extra/` (these are delivered in the separate EXTRA package).
The code has no data-set specific constants: regions, subjects and sizes are discovered from the files, and cached
similarity matrices are keyed by the *contents* of the input files, so replaced files can never be served from a stale cache.

## The game in one paragraph
Players = brain regions (nodes). Strategy = Invest (maintain the region, cost c) or Free-ride. Outcome = the set of investors and which regions are
covered (a region is covered if it or a neighbour invests). Utility = `1[covered] − c·1[invest]`, 0 < c < 1. This is a best-shot public-goods
game (strategic substitutes). Pure Nash equilibria = maximal independent sets; the social optimum = a minimum dominating set
(solved exactly with MILP). A sequential version of small subgames is solved by backward induction (subgame-perfect equilibrium), and the
mixed equilibrium of the pair game is extended to expected utility with a risk attitude. Three secondary analyses test the model's own
assumptions: the similarity-weighted game (equal to the unweighted game with cut-off r ≥ 1−c), a degree-preserving null model, and regions that
cannot invest. Each run records package versions, a SHA-1 fingerprint of the input files, the seed and the command in `game_output.json`.
