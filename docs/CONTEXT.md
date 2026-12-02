# Atlas Rewrite — Working Context

Last updated: 2026-10-03. Purpose: everything a future session needs to pick
up the project. Learning-material discussion (courses, platforms, roadmaps)
is deliberately excluded.

## 1. Objective

Prove integer-weighted learning: a recurrent net whose deployed weights are
ternary integers in {-1, 0, 1}, stored packed at 2 bits/element, run through a
multiplier-free popcount gemm, with float masters for quantization-aware
training. Standing goal: minimal compute, fastest training and inference
(2-bit ops, 0 imuls on the gemm side).

Model core: embedding E, three weight tensors (W_he = hidden x embed,
W_hh = hidden x hidden, W_yh = embed x hidden), two int64 biases (b_h, b_y).

## 2. State of the phases

- Phase 3A: float-master training + ternary int64 deploy weights, gates pass.
- Phase 3B: packed 2-bit storage (M/S bit-planes) + popcount gemm, bit-exact
  vs 3A by gate. Complete.
- Phase 3C: NEON vectorization of the popcount kernel, gates green. Complete.
- Phase 4: integer BPTT with STE + gradient gate. Implemented and gate-
  verified (see rewrite/PHASE4.md, status implemented; section 11 is the
  measured record). Units landed in order: loss.c analytic backward, per-t
  pre-activation cache, rnn_backward module, optimizer float-gradient path +
  master clip, harness G7/G8/G9, agent verification + backward microbench.
- Phase 5 (pending): per-tensor LR tuning, then scale/depth/deployment
  scoping (user to pick one direction).

## 3. Locked Phase-4 decisions (from discussion)

1. Backward semantics: analytic BPTT with clip-STE. The chain rule runs
   through the recurrence; the STE is the only approximation. The legacy
   sign(y-E) Hebbian rule in grad_infonce is removed.
2. Gate semantics: surrogate-consistent, verified by exact cross-check
   (amended from central differences: finite-diff-through-quantization is
   vacuous — master perturbations change nothing a.e., and threshold
   crossings measure jumps, not slopes). G7 runs the shipped packed backward
   and a plain-arithmetic dense reference (user-written, shares no backward
   logic) on identical synthesized ternary state and requires bit-exact
   agreement on all six grad tensors. Values ternary + bands from clip is
   what makes the comparison well-defined.
3. STE clip band: |x| <= 1 (hard-tanh) for both STE points (through
   ternarize, and through tern_quant for master updates).
4. Plan artifact: rewrite/PHASE4.md is the contract.

## 4. Formulae (as implemented / as planned)

- tern_quant(master): >0.5 -> 1, <-0.5 -> -1, else 0.
- ternarize(data): <0 -> -1, >0 -> +1, else 0.
- Packing: M plane (nonzero) + S plane (negative), 64 elements per u64 word,
  pq_words(cols) = (cols+63)>>6. Decode is S-first: S bit -> -1, else M bit
  -> +1, else 0.
- Popcount dot (exact, zero multiplications): x.w =
  popcnt(Mx&Mw) - 2*popcnt(Mx&Mw&(Sx^Sw)) summed over words.
- Packed forward per timestep t: ha = e[t].W_he + h[t-1].W_hh + b_h;
  h[t] = ternarize(ha); y[t] = h[t].W_yh + b_y; loss += InfoNCE(y[t]).
- InfoNCE per step = logsumexp(scores/temp) - s_pos/temp, computed in stable
  max_s form. Integer logits make every per-token loss an integer plus
  ln(sum of exp of non-positive integers).
- Phase-4 backward (as implemented in src/rnn_backward.c): dL/dy[t] = sum
  over score rows j of c_j * E_row_j with c_pos=(p_pos-1)/temp,
  c_neg=p_neg/temp (softmax credit; the backward seed); dE_row_j += c_j *
  y[t] (the single residual float-times-int64 multiply, accepted and
  documented); recurrence via dp/dt chains through the STE mask 1(|z| <= 1);
  all gemm-side ops (outer products, transposes) as ternary add/sub only.
- Orientation convention (verified three ways: pq_core/signed_dot_gemm
  row-dot semantics, rnn.c forward, analytic grad_infonce): matrix rows =
  output units, cols = fan-in. Outer helper: float spans rows, ternary spans
  cols. Transpose helper: out over cols, contract over rows. dW_yh b_n =
  embed_dim, dW_hh/dW_he b_n = hidden_dim.
- cache->h is index-shifted: cache->h[t] = state entering step t (= h[t-1]),
  cache->h[t+1] = state produced (= h[t]); cache->h[0] = zeros. Hence dW_yh
  uses h[t+1], dW_hh uses h[t], no t>0 guard needed. dh_future carry is
  consumed into dh before being wiped and refilled (helpers accumulate).

## 5. Gates and measured numbers

- G1 determinism: FNV checksum (surface extended in Phase 4: epoch losses,
  all six master arrays, packed planes, biases): ce3f5498bc170db6, bit-
  identical x2 at -O2 and identical at -O0. Trajectory: fa35c7726ca32073
  (phase 3) -> ff24d5356f303515 (analytic loss) -> 3a8c770aecdd1705 (NaN
  training) -> 8671a58514729d04 (honest training) -> ce3f5498bc170db6
  (extended surface).
- G2 descent on a fixed 40-window slice: 5395.799084 -> 2832.956969
  (ratio 0.5250, honest Adam descent; a transient 0.0411 came from inf-
  slamming before the t++ fix and was degenerate).
- G3 freeze: retired (weights train by design); raw diffs kept as G9 input.
- G4 sanity: all losses finite and non-negative; all six master arrays
  finite, |.| <= 100.
- G5 E moved: >1% of E changed with zero-to-nonzero and nonzero-to-zero
  transitions observed.
- G6 equivalence: pq_core == signed_dot_gemm (memcmp zero), plus forward
  y/h/loss byte-identical between packed and signed paths; reference rebuilt
  from current unpacked weights (init side-cars went stale once W trained).
- G7 exact backward cross-check (new): shipped packed vs plain dense
  reference, bit-exact on all six grad tensors x 2 state variants (random +
  |z| in {0,+-1,+-2,+-3} edges) x 2 fixed windows, plus comparator self-
  check (intentional corruption must report mismatch). PASSED.
- G8 full-run determinism on the extended surface: PASSED.
- G9 training sanity (changed + all-masters |.|<=1 bounded + moved + desc):
  (1,1,1,1). RESULT: ALL GATES PASSED.
- main.c (embed 64, hidden 128, seq 5): gate_a sampling worst z 2.66 (<= 5.0
  allowed); gate_b losses seed 42 -> 256.00000000007554, seed 1337 ->
  243.00000030621896, seed 2026 -> 261.31326212118569, repeat 42 identical.
  PHASE1 OK.
- Bench (single-thread, -O3 -DNDEBUG, harness shapes): NEON kernels he
  24.16ns (16.6x), hh 22.29ns (34.4x), yh 11.21ns (34.7x); full forward seq
  5: 816.9ns vs 8177.7ns signed = 10.0x. nwords sweep {1,2,3} all eq=YES,
  18-35x. Scalar (pre-NEON) numbers: he 41.7ns/9.2x, hh 38.6ns/18.8x,
  yh 19.5ns/18.7x, forward 1067ns/7.3x.
- Backward microbench src/bench_bw.c (throwaway, -O3 -DNDEBUG, harness
  shapes, 2000 iters): forward ~800 ns/pass median (noisy box), backward
  (zero_grad + rnn_backward) ~24.3 us/pass median (~30x). Stage split:
  zero_grad 3%, infonce 1.1% (transcendentals hypothesis dead), ternary
  helpers + STE + lookups 96% (~50K data-dependent branches/pass).
  Dense twin src/bench_dense.c (throwaway): dense fwd for the crossover
  figure (symmetric InfoNCE scoring both sides).

## 6. Repo and build facts

- Tree: rewrite/src has ae, bench, bench_bw, bench_dense, cmp_dense, data,
  gemm_backward, gemm_neon, loss, main, mat, model, optim, rng, rnn,
  rnn_backward, test_rnn_train, tok (.c); headers in rewrite/include.
  Deleted: test_diag.c, test_optim.c, rewrite/new.c and the test_diag binary.
  ref_backward (plain dense reference for G7, user-written) lives in
  test_rnn_train.c next to the SignModel/SignCache locals; SignCache gained
  a z row. cmp_dense.c is the standalone dense-float twin (own main;
  test binary links it with -DCMP_DENSE_NO_MAIN for dense_init_masters).
  Binaries: test_rnn_train, test_main, bench, bench_bw, cmp_dense.
- Root Makefile is stale; builds are manual gcc. Canonical test binaries are
  built at -O2: rewrite/test_rnn_train, rewrite/test_main. Bench binary:
  rewrite/bench (bench.c + gemm_neon.c + mat.c + model.c + rnn.c + loss.c).
- The harness build list drops ae.c and gemm_backward.c.
- Standing division: user writes engine + harness code; agent builds, runs,
  verifies, and writes throwaway diagnostics only (bench.c precedent).
  Standing directive: do not touch existing engine files without asking first.
- Pre-existing cosmetic warnings: gemm_neon.c const-discard at the signed
  dot call, unused ctx/nwords, tok.c unused lookup.
- Known macro quirk: arena_alloc appends a trailing semicolon, which breaks
  compound-literal initializers (pmat_create was rewritten to statement form).
- Configs: gate harness uses embed 32 / hidden 64 / seq 5 / vocab 65 /
  n_negs 3 / temp 1.0, 200 epochs x 32 windows, seeds; main.c uses embed 64 /
  hidden 128. Bench shapes follow the harness (32/64). G7 tiny config:
  embed 3 / hidden 4 / vocab 6 / seq 3 / n_negs 1, two fixed windows
  ({0,0,1}/{2,4} and {3,2,5}/{1,0}), synthesized dual-written state, no
  forward rollout.
- Optimizer clip band: masters clamped to |x| <= 1 in-step after the Adam
  update (float clamp; an int64-temporary variant was tried and reverted for
  truncating the (0.5,1] band to 0). Missing optim->t++ once zeroed Adam
  bias correction (1-pow(b,0)=0 -> 0/0 NaN on all zero-gradient masters,
  +-inf masked to +-1 by the clip); one-line fix, verified by G4+G5
  flipping to pass.
- Per-tensor LR plumbing (locked 0.03/0.03; split retained, see SWEEP_LR.md
  verdict): `optim_step_tensor` takes explicit `(lr, cbound)` params;
  `optim_step_model` keeps its signature and dispatches `hp->lr_E` /
  `hp->lr_W`; `HParams.lr` replaced by `lr_E`/`lr_W`; all four harness/driver
  initializers set both (main + smol_hp + cmp_dense driver + bench_bw).

## 7. Prior art (implementation lineage, not learning material)

- Bengio et al. 2013, gradients through stochastic/quantized neurons:
  the clip-STE origin for the |x| <= 1 choice.
- BinaryConnect (Courbariaux et al. 2015): ternary/binary weight training
  with STE and float masters; closest ancestor of the Phase-3B architecture.
- XNOR-Net (Rastegari et al. 2016): popcount dot product for binary weights;
  ancestor of the pq_core identity and the NEON kernel.
- TAB (Zhu et al. 2022): unified ternary/binary inference with bitwise dot
  products on CPU/GPU; benchmarking context for Phase 5.

## 8. Open items

- Literal 3A-vs-3B loss diff is impossible (3A losses were never saved);
  superseded by gates + checksum + bench.
- Known follow-ups: LR tuning LOCKED (Option-B sweep + W=0.1 follow-up +
  quantized retune: (0.03,0.03), best overall S10/N8/T0.5 = 0.4325; LR optima
  proven conditional on temp/horizon — quote with context, see SWEEP_LR.md);
  Phase-5 direction pending (scale vs depth vs deployment, user to pick one);
  NEON throughput headroom (j-interleaving accumulators, packed memory order)
  deferred. Dense LR locked 0.01 (probe: 0.4811, clean tail; 0.03 diverges
  late, 0.003 starves).
- Standing labor rule (user-stated): user owns everything that builds
  understanding of the system (engine, gates, verdicts); agent does
  labor-without-learning (scaffolding, measurement, execution, write-ups)
  and never engine/harness logic or verdicts. Agent-authored this session:
  cmp_dmat + G7 driver/comparison, masters_bounded + G8/G9 assembly,
  bench_bw.c, all at explicit user direction.