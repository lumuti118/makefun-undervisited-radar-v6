# Undervisited Radar

A gradient-boosted logistic model (LOG-GBM, 80 depth-4 trees, learning rate
0.08) trained on 25 snapshot features — 18 per game (shrunk log-visit slope,
up-day fraction, spike, level versus the 30-day gap, favorite rate, session
length, age, recent-slope and acceleration terms) plus 7 per-week market
features (ineligible-game drift, breakout counts, projected top gains).
Inference is pure standard library: the fitted trees are inlined into
`main.py` as a compact literal, so a run reads one snapshot and writes a
ranked list in milliseconds. A week-level drift gate answers an empty list
when the market is dying, and otherwise the list length is set to the
rounded sum of predicted breakout probabilities (never more than 10 games
and never an ineligible one, i.e. `visits >= 25000`). Training
(`--train`), cross-validation (`--cv`) and the dev self-test (`--dev`)
import numpy lazily and are not part of the inference path.

Competition: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
