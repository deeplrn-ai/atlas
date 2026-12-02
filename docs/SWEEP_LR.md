# LR Sweep — Option B (E × W/b grid)

Status: complete. Verdict LOCK (E 0.03, W 0.03); see Verdict section below.

## Grid definition

E-LR {0.01, 0.03, 0.1} × W/b-LR {0.003, 0.01, 0.03} = 9 cells.
Log-spaced ~3× rungs around the known-good single-LR point (0.03 → G2 0.5250).
Contains the PHASE4.md §10 prior (E 0.03 / W 0.01) as an interior cell.
Rationale recorded in session: dense W/b travel ~16× farther per epoch than
sparse E at equal LR (update-count mechanism); W optimum expected below E's;
hh-split deferred unless diagnostics show hh-concentrated churn.

## Method

- `/tmp` copies of the tree per cell (workspace untouched); only the main
  `hparams` initializer varied (`.lr_E`, `.lr_W`); `smol_hp` (G7) held at
  0.03/0.03 to keep the certificate canonical.
- Build: `gcc -O2 -std=c11 -Wall -Wextra -Iinclude` + 11-file link set + `-lm`.
- Run from the copy root (for `../data/data.txt`); two `run_once` passes per
  binary as usual; record G2 init/final/ratio + G4/G5 guardrails + G1 checksum.
- Control expectation: cell (0.03, 0.03) must reproduce G2 0.5250 /
  checksum ce3f5498bc170db6.

## Results

| E \\ W | 0.003 | 0.01 | 0.03 |
|---|---|---|---|
| 0.01 | 0.9381 · G4✓ G5✗ | 0.8287 · G4✓ G5✗ | 0.6301 · G4✓ G5✗ |
| 0.03 | 0.6479 · ✓✓ | 0.7074 · ✓✓ | **0.5250** · ✓✓ (control, reproduces) |
| 0.1 | 0.7514 · ✓✓ | 0.5711 · ✓✓ | 0.7527 · ✓✓ |

All cells: G2 passed, G4 passed, both runs bit-identical (distinct checksums
per cell as expected). init=5395.799084 everywhere.
Reads: E=0.01 row is degenerate (G5 fails throughout — E LR too small to move
embeddings past quant thresholds). Best cell (0.03, 0.03) sits on the W-edge;
E=0.1 row prefers middle-W (0.5711 at W=0.01). Landscape non-monotonic.

## Follow-up row (W=0.1, testing the W-edge)

| E \ W=0.1 | ratio | G5 |
|---|---|---|
| 0.01 | 0.8664 | FAIL |
| 0.03 | 0.8099 | pass |
| 0.1 | 0.8496 | pass |

Uniformly worse than (0.03, 0.03) — the edge did not continue outward.
Higher-W degrades (clip-slamming territory as predicted); E=0.01 stays
degenerate throughout.

## Verdict: LOCK (E 0.03, W 0.03)

Best cell 0.5250 with descent confirmed on all explored sides (W=0.1 worse
above, E=0.01 degenerate below, E=0.1 worse-or-equal around). This equals the
current defaults — no harness change required; the sweep validates the status
quo as optimal within the explored region. Runner-up (0.1, 0.01)=0.5711 noted
but not pursued (within noise of structural non-monotonicity; chasing it
would be a third round with low expected value).
Per-tensor split retained (E=0.01-row degeneracy proves the split matters
even though the locked values coincide).

## Follow-up: full factorial seq x negs x temp x LR (24 cells, /tmp)

seq{5,10} x n_negs{3,8} x temp{0.5,1.0,2.0} x (E,W){(0.03,0.03),(0.03,0.01)}.
All 24 ALL GATES PASSED. Best per (seq,negs,temp) shown (E,W) in order:

| seq | negs | temp | (0.03,0.03) | (0.03,0.01) |
|---|---|---|---|---|
| 5 | 3 | 0.5 | 0.5418 | 0.7294 |
| 5 | 3 | 1.0 | 0.5250 | 0.7074 |
| 5 | 3 | 2.0 | 0.6145 | 0.6533 |
| 5 | 8 | 0.5 | 0.5687 | 0.6026 |
| 5 | 8 | 1.0 | 0.5019 | 0.5946 |
| 5 | 8 | 2.0 | 0.5804 | 0.6854 |
| 10 | 3 | 0.5 | 0.5011 | 0.5145 |
| 10 | 3 | 1.0 | 0.4362 | 0.5163 |
| 10 | 3 | 2.0 | 0.5407 | 0.6247 |
| 10 | 8 | 0.5 | 0.4325 | 0.6072 |
| 10 | 8 | 1.0 | 0.4376 | 0.5606 |
| 10 | 8 | 2.0 | 0.4908 | 0.5673 |

Findings: (1) equal-LR (0.03,0.03) wins all 12 comparisons — the earlier
(0.03,0.01) lock does not generalize beyond its tuning context; LR optima
are conditional on temp/horizon (interactions dominate). Locked point
validated, split retained in plumbing. (2) seq 10 dominates seq 5 nearly
everywhere (horizons = biggest lever, ~0.09). (3) temp 0.5 helps at S10;
negs 8 helps modestly. Best overall: S10/N8/T0.5/(0.03,0.03) = 0.4325.
