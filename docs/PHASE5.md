# Phase 5+ Program — From Certified Ternary Training to the Full Thesis

Status: draft roadmap (decision points marked DECIDE; normative only after
user approval). Depends on: Phase 4 complete (gates G1-G9 green, G7 exact
certificate, determinism, microbench baselines; see PHASE4.md section 11).

## 0. Where we stand (entry state)

- Ternary RNN trains end-to-end (G2 0.5250 fixed-slice, LRs locked 0.03/0.03).
- Backward certified bit-exact (G7); determinism across runs and -O0/-O2.
- Inference 10x vs signed path; deployed ~3.3 KB (12-25x vs float).
- Training ~2x/epoch slower than dense at toy scale (32/64/seq-5); backward
  27x its own forward, 96% in scalar ternary scans.
- Dense comparison live (shared start, overlay table in CMP_DENSE.md):
  dense wins absolute loss as theory demands; ternary tracks direction.

## 1. Phase 5A — Wall-clock parity (ternary training speed)

Goal: close the ~2x/epoch gap without breaking bit-exactness.
Steps: skip-zero-words + set-bit iteration in both helpers (order-preserving,
G7 re-verified after); branchless accumulation only if the first win still
leaves a gap worth the readability cost (re-audit no-imul claim line by
line); assert-gating only on explicit doctrine change (default: no).
Entry: Phase-4 gate table green. Exit: bench_bw re-measured + full gates
green (G7 bit-exactness is the acceptance proof; any divergence = revert,
not debate) + numbers recorded here.
Expected band: 1.5-3x off the backward; scalar scatter is fundamental, so no
10x exists on this axis at any optimization level.

## 2. Phase 5B — Scale sweep and the crossover figure

Goal: find where physics favors ternary (bandwidth/popcount dominate
constants) and publish the crossover, not just the toy-scale deficit.
Steps: wider configs (hidden/embed sweep at fixed task), per-config matched
ternary-vs-dense runs (shared-start protocol as established), wall-clock +
memory + loss recorded per size; plot epoch-cost ratio vs size, locate
crossover; confirm loss-gap narrows with width (quantization noise
amortizes) or report honestly if it doesn't.
Entry: 5A landed (else scale confounds optimizer-speed artifacts with
size effects). Exit: crossover figure + table (config, ratio, loss delta).
Risk: corpus/task may need to grow with width to stay meaningful (DECIDE:
scale data alongside, or hold data fixed and note it).

## 3. Phase 5C — Integer-native optimizer (SPIKE PASSED 2026-09-27)

Spike (agent, /tmp copy only, workspace untouched): master storage quantized
to the int16 grid (scale x256, round-half-even) as a post-clamp step in
`optim_step_tensor`; values stay float-typed but are always
int16-representable (multiples of 2^-8 in [-1,1] are exact in float32), so
dynamics equal true int16 storage bit-for-bit. Moments/grads/adders untouched.
Verdict vs pre-declared criteria: builds clean ✓; G2 0.6295 vs 0.5225
baseline (trains reliably, ~20% relative degradation, same order — LR
untuned for quantized regime); determinism x2 ✓ (G1+G8); wall-clock
identical (0.39s vs 0.39-0.42s full runs) ✓. Full gate table green.
Premise viable: master quantization preserves training.
Extension (moments): momentum m quantized to int16 grid (x256), variance
v untouched (float) — G2 0.5436, ALL GATES PASSED, checksum b6e58643c4fe0a69.
Quantized momentum BEAT masters-only (0.5436 < 0.6295), approaching the
float baseline 0.5250. Mechanism unproven (candidate: coarser m damps
overshoot — do not over-theorize without ablation).
Variance formats (all /tmp, all gates green): log-domain v 0.5506 (near
float-v 0.5148 — best quantized-v result); block-mantissa v 0.7125;
frozen-scale variants 0.6802 (clipped) / 0.8663 (unclipped).
Probe-bug note: first blockv runs diverged from a spurious /32767 in the
mantissa read (v-hat ~32767x too small); caught on re-read, fixed, re-run —
numbers above are post-fix. All v-quantized variants trail float-v at the
float-tuned LR (0.03,0.03); LR re-lock under quantized v not yet run, so no
format ranking is licensed (all n=1).
Lion optimizer probe (/tmp, H512 best-params config): diverges at LR 0.03
(1.0887, gate failure — predicted overshoot: no normalization, Adam-scale
stride too long); trains at LR 0.01 (0.5880, all gates green). Verdict:
variance-free updates viable but strictly trail Adam+log-v (0.5506) at
measured points; Lion stays a fallback, not the lead 5C direction.
Q-format deliberation (locked): Q8.8 for masters+momentum is exactly the
tested int16-grid configuration (8 fractional bits = 1/256 resolution;
±128 range is dead space post-clip) — adopted as the locked numeric format,
no further probing needed there. Fixed-point v in ANY Qm.n width is dead
on decades arithmetic (1e-8..1 range unrepresentable uniformly — width
cannot fix log-spread; verified by reasoning, no runs spent). Remaining
format questions: narrower-than-Q8.8 masters (untested, could surprise),
variance representation (log-domain leads; block-scaled trails; float
concession stands as fallback).
Open for full 5C: integer grads, G7-as-bounded-divergence criteria,
per-tensor LR re-lock under quantization.

### Full 5C (remaining scope; original plan below unchanged)

Goal: remove the last float core — quantized momentum, fixed-point
variance, integer masters/moments/grads end to end.
Why last, not first: it re-opens every gate (new arithmetic, new rounding
semantics, new STE-band interplay); doing it before 5A/5B wastes the
baselines they establish.
Steps: fixed-point Adam design (user; word widths + rounding modes are
design decisions with gate consequences) -> implement alongside (not
replacing) the float path -> extend G7 with integer-vs-float trajectory
bounds (exact match impossible across precisions; agreement becomes
bounded-divergence criteria, defined before implementation) -> full gate
re-verification.
Entry: 5B crossover published internally. Exit: all gates green on integer
optimizer + memory table showing training state approaching deployed
footprint. Cost: weeks; largest engine item remaining. DECIDE: fixed-point
widths and whether moments stay wider than masters.

## 4. Phase 5D — Energy / hardware mapping estimate

Goal: move the efficiency claim from bytes to joules.
Steps: analytic op-count model first (pops/counts/adds per pass from shapes
— cheap, agent-side) -> LUT/power synthesis estimate for popcount-dot +
ternary scatter (FPGA tooling or careful analytic modeling; new skill area,
highest uncertainty) -> measured or modeled energy-per-epoch ternary vs
dense baseline.
Entry: 5B numbers (energy modeling needs the scale story to target the
right operating point). Exit: joules-per-epoch table, or a documented
decision that analytic ops suffice for the paper. DECIDE: tooling route
vs analytic-only, before any labor.

## 5. Phase 5E — Dense comparison at scale + writeup

Goal: the paper headline with all confounds closed.
Steps: rerun the shared-start comparison at the 5B operating point (both
LRs re-locked there — tuning does not transfer across scales unexamined) ->
trajectory overlay, final-loss delta, wall-clock, memory, energy (from 5D)
-> writeup with the honest frame (parity-of-direction at fraction of
resources; superiority claims only where numbers support them).
Entry: 5B + (5C or explicit deferral) + 5D-or-analytic. Exit: submission-
ready results section. DECIDE: venue target (workshop vs conference sets
the bar for significance testing and ablations).

## 6. Sequencing and non-goals

Order: 5A -> 5B -> (5C, 5D in either order) -> 5E. 5A feeds everything
(wall-clock is a covariate in every later measurement); 5B fixes the
operating point everything later assumes; 5C/5D are independent of each
other; 5E closes.
Non-goals carried forward: per-tensor hh LR split (revisit only on
diagnosed hh-churn); assert-gating (doctrine); `2*`->`<<1` cosmetic pass
(fold into nearest engine touch, never standalone); single-file rewrite +
video (after baseline + comparison freeze; see session record).
