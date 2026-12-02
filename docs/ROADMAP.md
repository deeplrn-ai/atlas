# Atlas Roadmap — Locked Post-Paper R&D Plan

Locked: 2026-10-04. Status: canonical. Supersedes the open Phase-5
direction question (see PHASE5.md): the direction is edge-vision product
carried by engine R&D, transformer parked indefinitely.

## Goal (one sentence)

CPU training that is actually faster and leaner — ternary backward
beating dense backward per-step, ternary working set decisively below
dense — demonstrated where it matters (edge detectors on real hardware).

## Doctrine (applies to every phase below)

- No phase demos what isn't measured; nothing ships what isn't gated.
- Every milestone carries pre-declared exit criteria AND a kill gate.
- Numbers are quoted with scope (config, baseline, machine) or not at all.
- One track at a time; solo-founder pace; background threads only where noted.

## The spine: engine phases (execution order; each unlocks the next)

### Phase D — Correctness lock (gate, first; days)

Close tonight's temp-credit finding end-to-end: four-token fix verified
(`loss.c:40,43`, `cmp_dense.c:102,105`), Tier-1 ternary + dense + PT
reruns at T0.5, old-vs-new distortion quantified, anchor re-run, doc
errata corrected, G7 credit cross-check (independent derivation of the
credit formula — the mapped certification gap) designed into the rewrite.

- Exit: whitepaper numbers final, zero open errata.
- Kill gate: reruns contradict the parity structure → stop, diagnose
  before building on it. (Not expected: credit signs were right.)

### Phase A — Backward speed: erase the 3–6× deficit (weeks; first resources)

Branchless ternary helpers → NEON-vectorized backward → measured per-step
parity with dense float backward, then advantage. Current record to beat:
bwd T/D 3.5–6.4× across configs (SCALE.md crossover table), ~50K
data-dependent branches per pass, 96% of backward time in helpers/STE.

- Exit: per-pass backward ≤1.0× dense (parity); stretch ≤0.5×.
- Kill gate: branchless restructuring alone misses parity → deficit is
  structural (memory-bound, not branch-bound); stage-split profile before
  further investment. This milestone gates the vision: no fast backward,
  no honest CPU-training showcase.

### Phase B — Training working set: 0.88× → sub-0.5× (weeks)

Masters precision reduction (fp32→fp16/bf16 with guarded accumulation),
sidecar elimination (pack-on-the-fly vs stored int64), ternary-path
checkpointing equivalents. Current record: 8.46MB vs 9.61MB (0.88×).

- Exit: measured working set ≤0.5× dense with H512 parity replicates
  re-run — the parity claim must survive the diet (spreads are the bar).
- Kill gate: trajectory degradation beyond replicate spreads →
  precision bought with accuracy is no purchase; revert, redesign.

### Phase C — Activation quantization science (parallel with A/B)

SiLU/ReLU → ternary-compatible activations with measured accuracy-cost
curves. Serves both masters (engine training dynamics + detector port
viability). Read the LSQ/PACT lineage as incumbents to beat-or-borrow.

- Exit: activation scheme with bounded accuracy cost on a reference conv
  stack, written up as a design note.
- Kill gate: no scheme within the mAP band (see proving ground) after
  two approaches → revisit before any hardware spend.

## The proving ground: product track (consumes phase exits as entries)

### P1 — Conv transfer, desktop, no hardware

im2col + packed conv via the popcount core; G6-style equivalence vs
float conv; real YOLOv8n backbone layers for accuracy parity + desktop-CPU
speedup vs ONNX. Exit: equivalence proven + measured speedup + written
conv-mapping note. Kill gate: parity fails → kernel mapping diagnosed
before a dollar of hardware spend.

### P2 — YOLOv8n fine-tune on CPU, vs PyTorch-CPU wall-clock

Pretrained COCO weights → ternary adaptation (PTQ first, QAT if short),
tens of epochs. The honest CPU-training showcase: same machine, same
model, ternary fine-tune faster than dense. mAP band pre-declared with
mentor before running (proposed: ≤3 points for demo viability).
Exit: band met + wall-clock win on CPU. Kill gate: miss twice (PTQ+QAT)
→ activation strategy revisited, not hardware.

### P3 — MCU deployment, one model, one board

Phase-2 winner on ESP32-S3 or STM32H7 (decided at phase start): bare-metal
demo, FPS + power + flash/RAM vs TFLite Micro INT8 same board.
Exit: 30-second demo (video + numbers table; footprint won, FPS honest).
Kill gate: lose on the metrics that matter → hungrier target or leaner
model before any outreach.

### P4 — Productization (ongoing)

Early-access pilots (1–2 robotics startups: their model, their board),
hardened one-command model→binary pipeline, first commercial license
(AGPL leverage converts here). Exit: revenue or signed LOIs; support
feeds the next engine cycle.

## Explicit non-goals

Transformer port parked indefinitely. No LLM-scale work. No second model
or second board until P3 exits. No custom silicon conversations before P3
numbers exist. No hardware purchase before revenue (rent GPU spikes;
the Mac mini is the lab).

## Timeline shape

Release → break (non-negotiable) → D → A/B (+C) → P1 → P2 → P3 → P4.
Roughly: D days, A–C weeks, P1 weeks, P2–P3 a quarter combined at solo
pace, P4 open-ended. Fundraising artifacts: P1 (transfer note), P3 (demo
video), P4 (revenue). Mentor update per phase exit — decision points,
never status reports.

## Relation to prior record

- Efficiency asymmetry (fwd 8–43× won / deployed 30×·15× won / working
  set 0.88× neutral / backward 3–6× lost) is the baseline every phase
  measures against; see SCALE.md, CMP_DENSE.md.
- Temp-credit finding and G7 credit gap: see CMP_DENSE.md external-anchor
  section; closure is Phase D.
- Prior art positioning (BinaryConnect/TAB table) and publication plan
  ride with the whitepaper, ahead of this roadmap's execution.
