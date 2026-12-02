# Phase 4 — Integer BPTT with STE and a numerical-gradient gate

Status: implemented and gate-verified (normative decisions below were locked
before implementation; section 11 is the measured record).
Depends on: Phase 3 (ternary int64 weights, 2-bit packed engine, gates G1-G6, NEON pq_core).

## 1. Goal

Unfreeze the weights and train the full network: backprop through the ternary
recurrent path (information-BPTT) updates all six float masters (E, W_he,
W_hh, W_yh, b_h, b_y), with the 2-bit popcount engine and its pq == signed
inference guarantee (G6) untouched. The central deliverable is a *proof*:
a new numerical-gradient gate (G7) demonstrates that the implemented backward
is exactly the gradient of the surrogate pipeline we actually optimize, so
training is not just "working" but certified.

Phase 3 already built the needed scaffolding: Optim allocates masters/m/v for
all six tensors, and optim_sync re-quantizes and re-packs W in one pass.

## 2. Normative decisions (locked in discussion)

1. Backward semantics: **analytic BPTT with clip-STE**. The chain rule is
   applied through the recurrence; clip-STE (unit slope inside the band, zero
   outside) is the *only* approximation. The legacy sign(y - E) Hebbian rule
   is removed.
2. Gradient-gate semantics: **surrogate-consistent**. The gate central-
   differences the smooth surrogate forward (clip in place of ternarize and in
   place of tern_quant), not the hard forward; backward uses the same STE band.
   This redefines the question to "is our backward the gradient of the surface
   we optimize?" which has a yes/no answer, instead of testing a step function
   whose true derivative is 0 almost everywhere (unverifiable).
3. STE clip band: **|x| <= 1** (hard-tanh, Bengio-style) for both STE points.
   A narrow |x| <= 0.5 band would freeze every weight the moment it commits to
   +/-1 and stall training.
4. Artifact: this document lives in the repo and is the contract the
   implementation and verification are measured against.

## 3. The backward (recursion, in words)

For each timestep t from seq_len-1 down to 0:

- The seed is dL/dy[t], the analytic derivative of the InfoNCE loss at the
  logits. It is computed jointly with the embedding gradient:
  - c_pos = (p_pos - 1) / temp and c_neg = p_neg / temp, where p are the
    softmax weights over positive + negative scores (stable max_s form).
  - dL/dy[t] is the sum over score rows j of c_j * E_row_j (a float times
    ternary embedding row). This is the backward seed into the network.
  - The embedding gradient accrues dE_row_j += c_j * y[t]. This is the single
    residual float-times-int64 multiply in the whole backward and is accepted
    and documented as such; all gemm-side backward operations remain
    multiply-free.
- Weight gradient, hidden-side gradient, and bias gradient for the readout:
  dW_yh accrues h[t] outer-product dL/dy[t]; db_y accrues dL/dy[t]; the
  hidden-state gradient is dL/dy[t] times W_yh transposed (a float times
  ternary transpose, expressible as sums of +/- partials).
- The activation STE junction: dL/dha[t] is the clip-STE mask of the stored
  pre-activation times the total hidden-state gradient (incoming from the
  readout plus the recurrent term from t+1).
- Recurrent and input weight gradients: dW_hh accrues h[t-1] outer-product
  dL/dha[t]; dW_he accrues e[t] outer-product dL/dha[t]; db_h accrues
  dL/dha[t]; the recurrent term passed to t-1 is dL/dha[t] times W_hh
  transposed.

All float gradients accumulate in a fixed sequential per-t order: no
threading, so the results are bit-deterministic.

The deployed values remain hard ternarize / hard tern_quant; the surrogate
only exists in the gradient path and in the gate.

## 4. STE definitions (two distinct points)

- Through ternarize (activation; non-differentiable almost everywhere):
  unit gradient inside the band |x| <= 1, zero outside.
- Through tern_quant (deployment quantizer, QAT): deployed w = tern_quant(
  master); the master gradient is the masked deployed gradient with the same
  |x| <= 1 band. This is what the optimizer consumes for the W and b tensors.

## 5. Engine changes (user-authored)

- rnn.c / rnn.h: Cache gains a per-t pre-activation buffer (seq_len x hidden
  int64). Each forward step records the pre-activation; the backward
  recomputes h[t] = ternarize of that pre-activation bit-identically, so the
  packed hidden state stays a single row. The logits and negatives are reused
  as already stored.
- loss.c: grad_infonce rewritten to the analytic form above (analytic dL/dy
  seed and dE += c_j * y). The stable max_s form and temp scaling are kept;
  the sign(y - E) Hebbian terms are removed.
- New rnn_backward module: the recursion in section 3, plus the clip-STE mask
  helper and the multiply-free accumulate helpers (ternary times float as
  add/sub, float times ternary-transpose as add/sub).
- optim.c / optim.h: the W and b tensors step through a float-gradient path
  (E already steps). optim_sync already handles all W and needs no change.

## 6. Gate restructure (evolve test_rnn_train in place to G1-G9)

- G1 / G4 extend: the determinism checksum surface adds weight masters and
  weight planes; finiteness applies to all six tensors.
- G2 stays: loss must descend on a fixed evaluation window, now with weights
  training.
- G3 (weight freeze proof) is removed by design: weights train now. Its intent
  folds into G9 as "weights and biases changed and bounded".
- G6 (packed inference == signed inference) is unchanged and must hold
  mid-training; rerun after every backward change.
- G7 (new, the numerical-gradient gate): exact analytic cross-check, not
  finite differences. Rationale: the backward depends on masters only through
  discrete patterns (packed ternary planes, STE mask), so master perturbations
  change nothing almost everywhere and finite differences are vacuous (0 a.e.).
  Instead: synthesize one test state directly (random ternary weight planes,
  random ternary h rows, random int64 z rows, random float dy seed, random
  token/neg ids in range; no forward rollout, no windows, no corpus), run the
  shipped rnn_backward and a plain-arithmetic dense reference implementing
  section 3 on the identical state, and require bit-exact agreement on all six
  grad tensors. Tiny dims kept (e.g. embed 3, hidden 4, vocab 6, seq 3,
  n_negs 1) to keep the reference trivial. Include a hand-placed variant
  hitting STE band edges (|z| in {0,1,2}) and quantizer thresholds. Mutation-
  check once (flip one helper sign, confirm G7 fails, revert). Optional
  supplement: finite-difference the dense reference (not the shipped helpers)
  against the smooth clip-surrogate at kink-free points, closing the section 2
  "gradient of the optimized surface" loop.
- G8 (new): the full-run determinism checksum is equal across the two passes
  (built at -O2).
- G9 (new): full-training sanity - weights and biases changed, embedding moved
  (previous G5 criteria), loss descends, all masters finite and bounded.

## 7. Division of labor

- User writes all engine and harness changes (section 5 and the gate suite).
- Agent builds (manual gcc, -O2 canonical; the root Makefile stays stale),
  runs the gate suite twice plus an O0/O2 cross-check, records the new G1
  checksum, and writes throwaway diagnostics only (backward-performance
  microbench covering the full forward and backward passes).

## 8. Build and verification order

1. Implement loss.c analytic backward. Build and rerun the existing gates:
   expected is a changed G1 checksum (the embedding now trains differently),
   G2/G5 still passing, G6 untouched. This snapshot is the Phase-4 "before"
   record.
2. Add the per-t pre-activation buffer.
3. Implement the backward module and the optimizer float-gradient path;
   unfreeze the weights in the harness.
4. Build at -O2, run G1-G9 twice, record checksums; cross-check O0 vs O2.
5. Write the backward-performance microbench (throwaway diagnostic).
6. Update this document with the measured outcomes (see section 11).

## 9. Acceptance criteria

- G1-G9 green across two full runs at -O2, and O0/O2 bit-stable; new G1
  checksum recorded.
- test_main still passes PHASE1 (the inference path must not drift after the
  E-analytic change).
- The multiply-free claim is re-verified on the gemm-side backward (add/sub
  only) with the single residual float-times-int64 embedding product
  documented.

## 10. Risks and notes

- The tiny config yields small softmax weights and a clipped signal; the
  descent gates (G2/G9) depend on reasonable learning rates per tensor
  (starting suggestion: E 0.03, W and b 0.01; tunable).
- The gate certifies that the backward equals the gradient of the surrogate
  pipeline, not of the hard pipeline, by design (see section 2, decision 2).
- Bit-determinism requires fixed accumulation order; no threading.
- The pre-activation buffer is small (seq_len x hidden int64) and avoids
  recomputing the forward during backward.

## 11. Measured outcomes (implementation record)

- Backward orientation: rows = output units, cols = fan-in (verified three
  ways: pq_core/signed_dot_gemm row-dot semantics, rnn.c forward, analytic
  grad_infonce). Both helpers fixed to it: accum_ternary_outer (float over
  rows, ternary over cols) and accum_ternary_transpose (out over cols,
  contract over rows). Call-site b_n: dW_yh embed_dim, dW_hh/dW_he hidden_dim.
  h indexing matches the shifted cache (dW_yh from cache->h[t+1], dW_hh from
  cache->h[t]).
- dh_future carry: wipe moved after consumption (helpers accumulate).
- Optimizer: masters clamped to |x| <= 1 in-step after the Adam update
  (float clamp; an int64-temporary variant was tried and reverted for
  truncating the (0.5,1] band to 0).
- NaN hunt: missing optim->t++ left bias correction dividing by 1-pow(b,0)=0,
  NaN-ing all zero-gradient masters (most of E) from step one; nonzero ones
  went +-inf, masked to +-1 by the clip (hence a degenerate 0.0411 G2 with
  garbage masters). Fixed with one line; G4+G5 flipped to pass.
- Gate record (-O2, bit-identical x2): G1 checksums fa35c7726ca32073 (phase 3)
  -> ff24d5356f303515 (analytic loss) -> 3a8c770aecdd1705 (NaN training) ->
  8671a58514729d04 (honest training); G2 5395.8 -> 2833.0 (0.5250, honest
  descent); G3 fails (stale, removed by section 6 design); G4/G5 pass;
  G6 re-fixed (reference rebuilt from current unpacked weights, not
  init-captured side-cars).
- G7 mechanism amended (section 6): exact cross-check replaces central
  differences (finite-diff-through-quantization is vacuous: 0 a.e.).
- Open: per-tensor LR tuning (E 0.03, W/b 0.01 suggestion); G2 ratio 0.5250
  is honest descent, further gains are hyperparameters, not correctness.
- Closed since: G1-G9 harness evolution landed in test_rnn_train.c (G3
  retired, G4 extended to all six tensors, G7 exact cross-check, G8 extended-
  surface determinism, G9 training sanity). O0/O2 cross-check: bit-identical
  (checksum ce3f5498bc170db6 both levels, ALL GATES PASSED at -O0 too).
  test_main PHASE1 OK with canonical seed losses bit-identical
  (42->256.00000000007554, 1337->243.00000030621896,
  2026->261.31326212118569, repeat-42 identical).
- Backward microbench (src/bench_bw.c, throwaway, -O3 -DNDEBUG, embed 32 /
  hidden 64 / seq 5 / n_negs 3, 2000 iters): forward ~800 ns/pass median
  (noisy box), backward (zero_grad + rnn_backward) ~24.3 us/pass median
  (~30x). Stage split: zero_grad 3%, infonce 1.1% (transcendentals
  hypothesis dead), ternary helpers + STE + lookups 96% (~50K
  data-dependent branches/pass).
- Speedup attempts, both measured in /tmp copies, both rejected:
  skip-zero-words + ctz (no win at 2/3 ternary density — zero words never
  occur; pure overhead; reverted); branchless sign-select via sign-bit xor
  (G7-green bit-exact, but ~25% SLOWER — predictor handles the ~67%-taken
  branch near-free while branchless executes ~8 ALU ops on every element
  incl. zeros). Assert-gating measured no attributable gain inside machine
  noise; fail-fast doctrine stands. Scalar scatter is fundamental (signed
  per-element accumulation into float grads is un-reducible).
- Safety: ASan+UBSan full gate run clean (zero reports, checksum unchanged).
- G7 mutation check: flipped one outer-helper sign in a /tmp copy -> G7
  FAILED at first diff with exact inversion (packed=0.880797
  ref=-0.880797). The gate catches real bugs; sensitivity proven, not
  assumed.
- Tier-1 anomaly (E64/H1024/S64, negs 8, temp 0.5): G2 0.2403 (best descent
  ever) with G4/G9 failing — NaN in W_he/W_hh/b_h masters from epoch 0,
  E/W_yh/b_y clean; H768 reproduces (G2 0.2511, same signature). Dense at
  Tier-1: 0.3501, finite. Root cause, fully evidenced: exploding gradients,
  not a code bug. Recurrence Jacobian spectral radius ~sqrt(2*hidden*2/3)
  (~37 at H1024) over 63 chained steps amplifies per-step grads ~4.4x/step
  (measured: dz-zone grads reach +-2.01915e40); Adam m/v are float32
  (3.4e38 max) so m/v overflow to +-inf, and inf/inf in the normalized step
  yields NaN masters (0x7fc00000 exactly); the +-1 clip passes NaN through
  (both comparisons false) and dh_future avalanches one NaN element across
  all hidden units within 2 steps, poisoning the full dz-subtree permanently
  while the dy-subtree (analytic fresh dy, int operands) stays immune —
  hence the exact three-and-three tensor split. Eliminated with evidence:
  OOB reads (ASan clean), UB (UBSan clean), bias correction (t++ verified),
  int overflow (margins >=1e12), exp/log domains (max-relative form),
  uninit memory (all buffers zeroed/filly-written, audited), init path
  (pre-step masters verified finite). Dead ends logged honestly: finiteness-
  only grad scans are blind to huge-finite values (the actual failure mode);
  G7 agreement does not exonerate shared paths (deterministic heap makes
  identical OOB deterministic — noted limitation); sequential-block
  benchmarking on the noisy box produced one reversed verdict (corrected by
  interleaving). Proposed fix (user to implement): clamp dz[] to +-1e6
  right after the STE multiply — covers dW_hh/dW_he/db_h at the choke point;
  healthy single-step grads (<=~1e3) never trigger it so G7 stays bit-identical;
  dy path needs nothing (no recurrence, proven clean at all scales).
- Fix implemented by user as `clamp_dz` (±1e6, file-scope static in
  rnn_backward.c) applied post-STE-multiply before all dz consumers.
  Review caught a missing-braces slip on first version (clamp line fell
  outside the loop: single OOB write at dz[hidden_dim], zero elements
  clamped) — fixed to a braced two-statement loop before any run. Lesson
  logged: the file's braceless single-statement idiom is a trap for
  multi-statement additions; future multi-line loop bodies take braces
  unconditionally.
- Fix verified: base config re-run green with G1 checksum unchanged
  (ce3f5498bc170db6 — clamp provably inert where healthy); exact Tier-1
  failing config (negs 8/temp 0.5, H1024) rerun ALL GATES PASSED with G1
  2bc7a4ee4f9a6e04, G2 0.3152 (init 425220.57 -> final 134021.75). G4/G9
  flipped FAIL->PASS at the failing point itself, not just adjacent to it.
- Final gate record (-O2, bit-identical x2): G1 ce3f5498bc170db6, G2 0.5250,
  G4/G5/G6/G7/G8 PASSED, G9 (1,1,1,1), RESULT: ALL GATES PASSED.
- Generation demo (/tmp/gendemo, throwaway: 1000-epoch train + argmax
  sliding-window sampler + g_vocab decode, deterministic x2 verified):
  loss 4233.72 -> ~1340s; samples progress uniform noise (ep0) ->
  word-like fragments (ep200-300) -> punctuation/line-break structure
  (ep400+, newlines emerge) -> partial mode-collapse repetition (ep900).
  Coherence bar met (charset, word-like runs, punctuation, line breaks);
  sonnets never attempted. Shared-start retired post-comparison; harness
  back on fill_ternary init (G1 returned to ce3f5498bc170db6 exactly).
