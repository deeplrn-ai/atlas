# Scale Sweep — Crossover Figure Data (agent-measured, /tmp runs)

All runs matched protocol (shared start where applicable, same seeds/data).
Per-pass medians, ns (3 runs each, bench_bw vs bench_dense, -O3 -DNDEBUG).

## Per-pass cost (ternary vs dense)

| cfg | tern_f | tern_b | dense_f | dense_b | bwd T/D | fwd T/D |
|---|---|---|---|---|---|---|
| S0 (E32 H64 S5) | 934 | 25526 | 8073 | 3974 | 6.42 | 0.12 |
| S1 (E32 H128 S5) | 2724 | 80170 | 30678 | 21374 | 3.75 | 0.09 |
| S2 (E32 H256 S5) | 5358 | 253628 | 120060 | 71364 | 3.55 | 0.04 |
| S3 (E32 H128 S10) | 5592 | 178991 | 62159 | 48872 | 3.66 | 0.09 |
| S4 (E64 H128 S5) | 2679 | 93130 | 34270 | 25640 | 3.63 | 0.08 |
| S5 (E32 H512 S5) | 14000 | 1740000 | 590000 | 293000 | ~5.9 | 0.024 |

Inference-vs-dense re-measured with InfoNCE scoring on BOTH sides
(dense bench previously omitted it; methodology fixed 2026-09-27):
S0 ternary ~934ns vs dense ~8300ns = **~8.9x**; S2 ternary ~5358ns vs
dense ~121us = **~22.6x**. Prior ratios (0.12, 0.04) confirmed within
noise — the scoring cost is small on both sides, but the claim is now
defensible instead of lucky.

Read: forward advantage widens with size (8x -> 25x at H=256; popcount
scales). Backward ratio improves 6.42 -> ~3.6 and plateaus — direction
consistently favors ternary with scale, no absolute crossover yet. The
residual is the scalar-scatter structure, confirmed scale-invariant in
shape (ratio flat across S1/S2/S3/S4 despite 8x cost growth).

## Loss at scale (best-per-scale G2 ratios, 200-epoch fixed budget)

| cfg | ternary best (E,W) | dense best (LR) |
|---|---|---|
| S0 | 0.5250 (0.03, 0.03) | 0.4811 (0.01) |
| S1 | 0.6187 (0.03, 0.01) | 0.5050 (0.01) |
| S2 | 0.6968 (0.03, 0.03) | 0.6497 (0.01) |
| S3 | 0.5586 (0.03, 0.01) | 0.3753 (0.03) |
| S4 | 0.8126 (0.03, 0.01) | 0.6795 (0.01) |

Caveat (structural, not a footnote): fixed 200-epoch budget undertrains
larger configs, so cross-scale loss comparison measures budget adequacy,
not model quality. Loss rows are valid only within-scale (ternary vs
dense same budget). S4's weak absolute numbers both sides confirm this.

## Correctness at scale (new coverage)

ALL GATES PASSED at every scale x every LR cell (15 ternary cells).
S1/S2/S4 exercise multi-word packing (nwords 2/4 at H=128/256) — G6+G7
green there certifies the multi-word paths, which the base config never
touches. S3 exercises the recurrence carry over seq 10 (t=8..0 chain).

## Analytic ops/memory per pass (1 window; V=65 N=3)

S0: pop=800 tbwd=66432 dfma=107648 explog=32 tmem=298352 dmem=338688 (1.14x)
S1: pop=2240 tbwd=198272 dfma=321664 explog=32 tmem=766672 dmem=870656 (1.14x)
S2: pop=7040 tbwd=658560 dfma=1069184 explog=32 tmem=2397584 dmem=2721024 (1.13x)
S3: pop=4480 tbwd=446112 dfma=693024 explog=72 tmem=773232 dmem=882176 (1.14x)
S4: pop=2560 tbwd=263936 dfma=428288 explog=32 tmem=1057488 dmem=1201664 (1.14x)
Ternary total ops ~0.6x dense ops at every scale (fewer ops, costlier each:
branches vs pipelined FMAs). Memory ratio flat ~1.14x training-state;
deployed-weight ratio 23x+ at all scales (packed 2-bit vs double).

## Verdict

S5 update (H=512, nwords=8): backward ratio 3.55->~5.9 — the crossover
did NOT continue; ternary bwd scaled ~6.9x for 4x hidden^2 work (dense:
4.1x, as expected), consistent with cache/memory-pattern effects at 2MB
dW_hh working sets, not branch behavior. Forward keeps winning (0.04->0.024,
~42x). Multi-word correctness re-certified (ALL GATES PASSED at nwords=8).
G2 at S5: ternary 0.87, dense 0.61-0.97 (both undertrained at fixed 200-epoch
budget — budget artifact, not model verdict).
Honest revision: no wall-clock crossover observed through H=512 on the
backward; forward crossover observed and widening (8-42x). Bench-methodology
caveats (both favor honest reporting, neither changes verdicts): dense micro
omits infonce_bw (~1% scale) and ternary includes zero_grad (~5% scale).
Memory at S5: TERNMEM 8,436,496 vs DENSEMEM 9,567,488 (0.88x, flat as
predicted); deployed packed 78,864 B vs 2,380,288 B float (30x).

## Best-params at scale (seq 10 / negs 8 / temp 0.5 / (0.03,0.03); dense 0.01)

| cfg | ternary G2 | dense ratio | gates |
|---|---|---|---|
| B1 (H128) | 0.5034 | 0.4244 | ALL PASSED |
| B2 (H256) | 0.5493 | 0.5163 | ALL PASSED |
| B5 (H512) | 0.5148 | 0.5518 | ALL PASSED |

Best-params improve every scale over prior numbers (B1 0.6187->0.5034).
At H512 ternary (0.5148) beats dense (0.5518) — first parity-plus reading,
single runs each (no replicates; treat as suggestive, not conclusive).
Memory at B5: TERNMEM total 8,458,896.

## Parity-config pure values (E32/H512/S10, negs 8, temp 0.5; ternary
LR (0.03,0.03), dense LR 0.01; symmetric InfoNCE scoring both benches)

- Inference: ternary fwd ~26,370 ns/pass vs dense fwd ~1,131,835 ns/pass
  (medians, 3 runs each) = ~43x speedup.
- Deployed memory: packed planes 78,864 B vs float64 weights 2,380,288 B
  = 30.2x less (15.1x vs float32).
- Training working set: 8,458,896 B vs 9,609,728 B = 0.88x.
- Loss parity (replicates): ternary mean 0.5468 vs dense mean 0.5604,
  overlapping spreads — indistinguishable.

## H512 parity replicates (best-params ternary vs dense-0.01, 3 seeds each)

Ternary {0.5148, 0.5598, 0.5158} mean 0.5468 (spread 0.045); dense
{0.5518, 0.5541, 0.5754} mean 0.5604 (spread 0.024). All 6 ALL GATES PASSED.
 Mean gap 0.014 sits far inside mutual noise — the single-run "parity-plus"
 does NOT replicate as superiority. Verdict upgraded from suggestive to
 measured: statistical parity (indistinguishable), superiority refuted in
 both directions at n=3. This is the strongest honest claim available:
 neither side beats the other.

## Cross-corpus generality: TinyStories (2026-10-04)

 Same binaries, new data — no code changes beyond the corpus path string.
 `data/tinystories.txt` (225,801 bytes, SHA256
 `324094969549f4ff9ce521d7ddaca49a0ef4c12b0b725bf1e66bf604bbb255e1`),
 vocab 74 (< 256 cap). `cmp_dense.c` `.vocab_size` 65->74 (ternary harness
 derives dims from `encode`). Binaries built distinctly (`test_ts_train`,
 `cmp_ts`); canonical `test_rnn_train`/`cmp_dense` untouched. Tree committed
 tinystories-pointing; one-line revert per file restores Shakespeare.
 Base config (E32/H64/S5, N3, T1.0), 200 epochs:

 | side | init | final | ratio |
 |---|---|---|---|
 | ternary G2 (full gate suite) | 5360.70 | 3058.44 | **0.5705** |
 | our dense twin lr 0.01 (epoch endpoints) | 1758.67 | 993.77 | **0.5651** |
 | stock PyTorch lr 0.01 (frozen eval slice) | — | — | **0.5864** |
 | stock PyTorch lr 0.03 | — | — | **0.6900** (descends) |

 - Ternary: RESULT ALL GATES PASSED on foreign data first try (G1/G8
   self-consistent under new checksum `474168f6c59fcfd1` — old checksum
   correctly invalidated; G4/G5/G6/G7/G9 green, incl. G7 bit-exact backward).
 - Three-way parity inside a 0.02 band: 0.5705 / 0.5651 / 0.5864. Ternary,
   our dense, and stock PyTorch agree on never-seen data about as closely
   as three runs of the same code.
 - Scale check: ternary G2 init 5360.70 here vs 5395.80 Shakespeare
   base-config — nearly identical; pre-registered band holds.
 - Pathology note: lr 0.03 descends at base config (0.69) but diverged at
   Tier-1 (1.16) — LR behavior is config-conditional, second witness for
   the standing doctrine. Do NOT quote a global LR optimum without config.
 - Scope: base config only. Tier-1 on TinyStories (4-constant edit + long
   run) is the marked follow-up, not yet executed.
 Logs: `/tmp/ts_tern.log`, `/tmp/ts_dense.log`, `/tmp/ts_pt001.log`,
 `/tmp/ts_pt003.log` (archived under `rewrite/logs/` at commit).
