# Dense-Float Comparison — Work Log (agent-maintained)

Status: engine complete, driver pending (user). No workspace engine/harness
file touched by agent; this log is the only agent-side artifact.

## Design (locked with user)

- Standalone `src/cmp_dense.c` (no header; single-main-file precedent).
- All-`double` precision (removes fp rounding as a confound vs quantization).
- Activation: clip `[-1, 1]` — the executable §2 surrogate (true derivative ==
  STE slope profile: 1 in-band, 0 outside). Forward uses clip values;
  backward uses the mask (`clip_bw`), never clip-values-as-mask.
- Shared with ternary side: analytic InfoNCE seed shape (`infonce_bw`
  mirrors `grad_infonce`), `HParams`, data/seeds/eval protocol.
- Shared start: init float masters once (uniform(-1,1), fixed seed, bounded
  to [-1,1]) → memcpy to both loops → ternary side syncs/packs before epoch 0.
- Optimizer: shared `optim_step_tensor` with parameterized `(lr, cbound)`
  (ternary call sites pass bound 1.0 = today's behavior; dense side passes
  unbounded). Separate `Optim` instances (own `t`, own moments).

## Review record (read-only reviews; all fixes applied by user)

- matmul: fixed `=`/`+=`, `idx+k`/`idx`, missing `;`; orientation (B rows =
  outputs, contract over fan-in) matches pq_core.
- Forward: W_hh `inner` embed->hidden fix; h_t/z_t writeback fix (state was
  pre-activation); preds->y_t; bare embed_dim/n_negs qualified; double
  `infonce` added (loss.c has int64-only).
- `clip(val,min,max)` ignores min/max (dead params; kept at user discretion).
- `clip_bw` double bug fixed: `llabs`->`fabs` (truncation passed |z| in (1,2)),
  `dz = 1` pointer-clobber -> `dz[i] = 1` (was silent zero-recurrence + wild
  OOB writes).
- Backward: full §3 structure verified (orientation, order, h[t+1]/h[t]/e[t]
  indexing, dz-carry, [j] writes, DenseGrads flat layout).
- Includes added: `<string.h>`, `<sys/types.h>`.

## Verification log

- 2026-09-27: syntax-check `cmp_dense.c` clean (exit 0; remaining warnings
  benign: unused fwd/bwd until `main` exists, unused clip min/max). One real
  bug surfaced by `-Wunused-variable`: forward recurrence dotted `h_t`
  instead of `h_prev` — user fixed (`:127` now `matmul(h_prev, …)`,
  verified on disk).
- Awaiting: driver `main` (append-only to cmp_dense.c — statics force same
  file; approval requested, pending) → build standalone → determinism
  pre-check (x2 identical) → matched comparison runs → overlay table.
- Driver `main` appended by agent (approved; append-only, no existing
  functions touched): uniform(-1,1) srand(7) init, driver-local double Adam
  (unbounded, own t counter ++ per epoch), identical 200x32 protocol,
  per-epoch `DENSE epoch=.. loss=..` prints. Built standalone
  (`cmp_dense` + data/tok/rng, -O2) with zero errors/warnings.
- Determinism pre-check: two full runs bit-identical (cmp clean).
  Standalone dense trajectory (own init, lr 0.03 all): 2136.55 (ep0) ->
  ~1060s (mid) -> 1214.46 (ep199, rising tail epochs 197-199). Trains then
  drifts up late — lr possibly hot for dense; user's verdict call (tune or
  accept as baseline behavior to beat).

## Results

Driver done + deterministic. Blocked on shared-start wiring (ternary side
must load the dense init masters: copy + pre-epoch-0 sync — harness change,
user's) before matched comparison runs are meaningful. Current dense numbers
above are standalone-init, not yet matched.

## Wall-clock reduction analysis (stage-measured)

Backward = 28.4µs/pass, of which helpers+STE+lookups = 27.2µs (95.8%),
zero_grad 3%, infonce 1.1%. The cost is ~50K data-dependent bit-test
branches/pass. Proposals, all in the two helpers (user's engine code),
ordered by value:

1. **Skip-zero-words + set-bit iteration (recommended).** Test each 64-bit
   `m` word for zero before the per-bit loop; within nonzero words iterate
   set bits via ctzll. BIT-EXACT SAFE unconditionally: a skipped position is
   one where the mask bit is unset, i.e. current code performs no add at
   all — skipping changes zero floating-point operations. Speedup scales
   with zero-word fraction; must be re-verified via G7 after (procedure,
   not trust).
2. **Leave the rest alone.** Per-row pointer hoists are compiler-handled;
   fusing `zero_grad` into first-touch is bit-UNSAFE (first-touch `=` vs
   `0.0 + x` differ on signed zero: `+0.0 + (-0.0) = +0.0` but direct
   write keeps `-0.0`, and `-0.0` addends genuinely occur via signed
   `coef*0.0` products) — would break G7 bit-exactness for 3% gain. Reject.
3. **Asserts are unconditional by design** (`asserts.h` has no NDEBUG gate:
   every row fetch pays a check in all builds). Gating them would buy a
   small constant factor but violates the fail-fast doctrine the gates rely
   on — user's call, not recommended by default.
4. Realistic band for (1): 1.5-3x off the 27µs, sparsity-dependent. The
   scalar-scatter structure itself (signed per-element accumulation into
   float grads) is fundamental — popcount-style reduction is impossible
   there by construction, so no 10x exists on this axis at any optimization
   level. Report the band achieved, not hoped.

## Matched comparison (shared start live)

- TERN per-epoch print added (harness, agent-approved one-liner, mirrors
  DENSE format). Dense driver mirrors the 40-window eval RNG consumption so
  both binaries' training negs come from the identical stream position.
- Overlay (rotating training windows, same windows+negs both sides, 200 ep):

| epoch | tern | dense |
|---|---|---|
| 0 | 3394.59 | 2168.98 |
| 25 | 2736.05 | 1741.41 |
| 50 | 2649.47 | 1534.23 |
| 75 | 2257.46 | 1365.22 |
| 100 | 2548.45 | 1382.38 |
| 125 | 2429.72 | 1552.03 |
| 150 | 2073.89 | 1298.68 |
| 175 | 2201.45 | 1439.74 |
| 199 | 2526.03 | 1220.74 |

- Ternary 3394.59 -> 2526.03 (0.7441 on rotating windows; canonical
  fixed-slice G2 remains 0.5225). Dense 2168.98 -> 1220.74 (0.5628).
- Quantized-master LR retune (/tmp probe, 5 cells, all gates green each):
  (0.03,0.03)=0.6295, (0.03,0.01)=0.4969, (0.03,0.05)=0.5134,
  (0.05,0.03)=0.5385, (0.01,0.01)=0.5448. Best (E 0.03, W 0.01) BEATS the
  float-master baseline 0.5250. Gap closed by retuning; note float side was
  not retuned in this comparison (its 0.5250 is single-LR), so the honest
  headline is parity-achieved, not superiority-proven.
- Ablation with replicates (A=int-masters+int-m, B=int-masters+float-m at
  same (0.03,0.01), C=float-m at halved (0.015,0.005); 3 seeds each, seeds
  vary init + negs; all gates green throughout):
  A {0.5436, 0.5464, 0.5995} mean 0.563; B {0.4969, 0.6817, 0.6595} mean
  0.613; C {0.6107, 0.5475, 0.7085} mean 0.622.
  Verdict: seed noise (+-0.05..0.1) dominates inter-condition gaps; ranges
  overlap heavily (B's best single run 0.4969 beats A's best 0.5464).
  NO mechanism proven — neither damping (A<B unconfirmed) nor step-size
  (C~=B, no systematic shift). The earlier int-m advantage was within-seed-
  noise luck. Standing result reverts to: quantized training viable and
  near parity, mechanism of the single-point gap unidentified. Do not cite
  damping anywhere.
- Backward stage split (bench_bw + per-stage timers, same config):
  forward 1253.50 ns, backward 28418.50 ns (22.67x); of which zero_grad
  875.00, infonce 315.50 (1.1% — transcendentals hypothesis dead),
  helpers+STE+lookups residual 27228.00 (95.8%). Cost is ~50K+ per-element
  branches/pass in the ternary scans, not the loss math.
- Step-0 gap (3394 vs 2169) is the disclosed quantization-projection cost:
  identical masters, ternary deployed from their quantized image.

## Dense LR probe (all cells /tmp copies, same aligned stream)

| dense LR | ep0 | ep199 | ratio | tail |
|---|---|---|---|---|
| 0.03 | 2168.98 | 1220.74 | 0.5628 | rising 1063->1123->1214 (hot) |
| 0.01 | 2168.98 | 1043.52 | **0.4811** | clean descent throughout |
| 0.003 | 2168.98 | 1403.08 | 0.6469 | starved (too slow) |

Verdict: dense optimum 0.01 (0.4811). The 0.03 rising tail was hot-LR
overshoot, now confirmed by bracketing both sides. Ternary locked (0.03,
0.03) at G2 0.5250 fixed-slice / 0.7441 rotating. Head-to-head (rotating):
dense 0.4811 vs ternary 0.7441 — float wins on absolute loss as theory
demands (strictly more expressive); ternary tracks direction at 16-32x
memory. Paper claim stays parity-of-direction, not superiority.
- Reading: both descend with the same shape (early drop, mid-training churn
  on rotating windows, dense lower throughout). Float wins on absolute loss
  as expected (strictly more expressive). Paper claim supported: ternary
  tracks descent direction at 16-32x memory footprint; wall-clock parity at
  this toy scale favors dense (~2x/epoch) — structural wins need scale to
  express (see memory/footprint table, pending).

## Shared-start wiring (landed, per user design)

- `dense_init_masters` (non-static, `cmp_dense.c`): single RNG stream
  (srand(7), fixed order/taps, uniform(-1,1)) — identical values wherever
  called. Driver refactored to call it (single source of truth; dense
  trajectory verified bit-identical pre/post refactor).
- `main` guarded by `#ifndef CMP_DENSE_NO_MAIN`: standalone builds unchanged;
  test binary links `cmp_dense.c` with `-DCMP_DENSE_NO_MAIN`.
- `shared_start_init` (test harness, agent-assembled): temp float buffers
  from `dense_init_masters` → memcpy into `optim` masters → `tern_quant`
  into int64 side-car Mats + E/b data → `pack_mat` into all planes.
  `run_once` init block replaced (fill_ternary + model_pack retired there;
  `optim_alloc` moved before; `model_cp` copy after — still pre-training).
- Test binary now links `cmp_dense.c`. `fill_ternary` unused in harness now
  (-Wunused-function noise accepted; user may delete).
- Gate record with shared start: ALL GATES PASSED, G1 `54d2b4a39b51c7dd`
  (moved — new init, expected), G2 4271.94→2231.94 (0.5225, consistent with
  pre-change 0.5250 relative descent from a different start).
- `optim.h` prototype synced to 6-arg `optim_step_tensor` (user).
- Shared-start RETIRED post-comparison (dense program closed): init block
  restored to fill_ternary seeds 42-47 + side-car Mats + model_pack (verbatim
  original order: fills, pack, copy, optim_alloc); `shared_start_init` +
  prototype deleted; `cmp_dense.c` delinked from the test binary. G1 returned
  to `ce3f5498bc170db6` exactly — deterministic restoration proving the
  round-trip touched nothing else. `cmp_dense.c` remains standalone-runnable
  for future reruns; `fill_ternary` unused-warning in harness accepted.

## Measured memory (live binaries, not arithmetic)

TERNMEM (per training run): packed=3600 sidecar=82944 masters=124416
grads=82944 cache=4448 total=298352.
DENSEMEM: weights=82944 moments=165888 grads=82944 cache=6912 total=338688.
RSS: 7.96 MB vs 7.78 MB (both dominated by binary+corpus+arena mapping --
uninformative at this scale, reported so nobody misreads it).
Readings: training working set 0.88x (12% less -- the int64 sidecars nearly
cancel the float-master advantage; the earlier ~0.7x estimate was wrong for
omitting sidecars, corrected here). Deployed weights packed-only 3600 B vs
82944 B = 23x. Verdict: the memory claim lives in deployed footprint
(12-25x system-level), NOT in training working set (~12% -- real but thin).
Gates re-verified green after the print additions (checksum unchanged).

## Top-1 accuracy probe (/tmp instrumented copies, fixed 40-window slice)

Top-1 next-token accuracy (argmax over all 65 vocab rows, 160 scored
positions, chance = 0.0154):
- Ternary: init 1/160 (0.0063) -> final 2/160 (0.0125), both runs identical.
- Dense: init 2/160 (0.0125) -> final 0/160 (0.0000).
Verdict: neither loop rises above chance at top-1 despite 2x loss descent
both sides. Mechanism: InfoNCE with 3 negs teaches ranking-vs-3-randoms
(loss falls) without global top-1 correctness; argmax over 65 needs score
separation the training never demands. Consistent with generation samples
(local texture learned, no discourse): loss descent and sample texture
reflect matching local statistics, not prediction. Do NOT claim
 next-token accuracy anywhere; the honest metrics remain loss trajectory,
 descent certification, and sample coherence bar.

## External anchor: stock PyTorch twin (Tier-1, 2026-10-04)

 Throwaway validator `/tmp/pt_twin.py` (never committed; user reimplements
 from the protocol for the new repo): same `data/data.txt`, first-appearance
 vocab, counts^0.75 neg CDF, same epoch-rotation formula, grads zeroed every
 window with ONE Adam step per epoch (last-window grads — the exact
 `cmp_dense.c:336-350` cadence), loss summed over all windows, frozen eval
 negs on the fixed 40-window slice. Venv `~/.venvs/pt-validate`, torch 2.14.1,
 CPU, float64 throughout.
 - Init stream bit-identical to C: macOS `rand()` is Park-Miller
   (`state=(state*16807)%2147483647`), verified 6/6 against a C dumper
   (`/tmp/randdump.c`) — init is NOT a confound in this comparison.
 - Smoke (5 epochs): epoch losses ~34-36K, eval_init 42190.80 — the 1e4-1e5
   band holds (accounting confirmed before the long runs).
 - Full runs (E32/H512/S10, N8, T0.5, 200 epochs, ~1.5 min each — the
   30-60 min CPU estimate was wrong ~30x, H512 matmuls amortize dispatch):
   lr 0.01 ratios {0.8124, 0.7606, 0.7796} mean 0.7842 spread 0.052;
   lr 0.03 ratio 1.1617 (diverged).
 - Vs our dense twin H512 {0.5518, 0.5541, 0.5754} mean 0.5604: mean
   ratio-of-ratios 1.40x — inside the pre-declared 2x bar. BASELINE CERTIFIED.
 - Stronger than the numbers: stock autograd+Adam reproduces the exact LR
   pathology map (0.01 clean descent / 0.03 divergence). A strawman baseline
   would not reproduce structure.
 - Honest offset: spreads do not overlap (~0.22 systematic gap). Controlled:
   init bit-identical, float64 both sides, protocol line-for-line. Remaining
   blame in order: different frozen eval-neg sets per side, different
   train-neg streams, torch-Adam vs hand-Adam micro-differences. Report 1.40x
   with the offset named, not hidden.
 Logs: `/tmp/pt_lr001.log`, `/tmp/pt_lr001_s2.log`, `/tmp/pt_lr001_s3.log`,
 `/tmp/pt_lr003.log` (archived under `rewrite/logs/` at commit).
