# Equivalence Results

Date: 2026-12-02

## Build and run

```
make
make test
make fwd-test
```

`make` builds `tests/equiv_test` and `tests/fwd_test`. Run from the repository
root on arm64 (NEON). The only build warning is the unused `compare_rel`
helper.

## Configuration

This is the configuration from the original `atlas-rewrite/rewrite` harness.

```c
Config cfg = {
    .embed_dim = 32,
    .hidden_dim = 64,
    .seq_len = 5,
    .vocab_size = 65,
};
HParams hparams = {
    .ref = 0,
    .max_dist = 0,
    .n_negs = 3,
    .temp = 1.0,
    .beta1 = 0.9,
    .beta2 = 0.999,
    .eps = 1e-8,
    .lr_E = 0.03f,
    .lr_W = 0.03f,
};
```

| Field | Value |
|---|---|
| Corpus | `data/shakespeare.txt` (1,115,394 bytes, vocab 65) |
| Seed | 42 |
| Training | 200 epochs x 32 windows |
| Schedule | Grads accumulated over all 32 windows, one optimizer step per epoch |
| lr / cbound | 0.03 (E and W) / 1.0 |

The original harness zeroes gradients inside its window loop before each
backward, so only the last window contributes to its epoch update. This test
intentionally accumulates over all 32 windows instead; the G2 number below is
therefore not directly comparable to the original's 0.5250.

## Results

| Stage | Result |
|---|---|
| Stage F (forward equivalence) | PASS |
| Stage B (backward equivalence) | PASS |
| Stage T (G9 training sanity) | PASS |

Stage T details: loss_init = 4998.309988, loss_final = 570.909824,
ratio = 0.1142; changed = 1, bounded = 1, moved = 1, descent = 1.

Two consecutive runs produced byte-identical output, so the determinism check
is satisfied for the current surface (per-stage verdicts and the fixed-slice
loss trajectory). The multi-word GEMM path was also verified at
`hidden_dim = 128` and `129` (even/odd output counts, with word and output
tails); the canonical config was restored afterward.

Caveat: the fixed-slice eval overlaps the training windows. G2/G9 descent is
measured on seen data and is not evidence of held-out generalisation.

## Engine fixes required to reach these results

- `sync_packed()` in `src/optim.c` marked the sign plane for positive
  ternaries (`tern > 0`) while `pack_row()` in `src/pmat.c` marks it for
  negative ternaries (`in_row[i] < 0`). Every optimizer step therefore
  inverted the sign of all negative packed weights. Corrected to `tern < 0`.
- `tern_outer()` and `tern_transpose()` in `src/rnn_bwd.c` assigned gradient
  contributions instead of accumulating them, losing all but the last
  timestep.
- `tern_outer()` was called for `dW_he` with `cfg->embed_dim` as the row count
  instead of `cfg->hidden_dim`, leaving half the hidden rows untrained.
- `b_y` is now added to the logits in both `src/rnn_fwd.c` and
  `ref/signed_rnn.c`, matching the original harness. Both paths change
  identically, so Stage F/B remain bit-exact.
- `HParams` gained the original `ref`, `max_dist`, `lr_E` and `lr_W` fields;
  `optim_step()` now applies `lr_E` to embeddings and `lr_W` to weights and
  biases, matching the original harness.

## Forward-path optimizations

- The hidden projection accumulates directly into `cache->z` through
  `tgemm` and `tgemm_acc`; the `ha`/`hr` scratch buffers and their extra add
  pass are gone.
- `tgemm_bias()` folds `b_y` into the output projection, removing a separate
  bias loop.
- Ternarization and packing are fused into the hidden-bias loop; `PMat` rows
  are cleared with a correctly sized `nwords` memset before their M/S bits are
  OR-ed.
- `tgemm_impl()` shares one body across overwrite, accumulate and bias modes.
  For `nwords > 1` it interleaves adjacent outputs and reuses the loaded `pa`
  M/S words; horizontal popcount reductions are deferred into `uint16x8_t`
  accumulators and reduced once per accumulator. `nwords == 1` keeps the
  scalar `tdot_word` path; a microbenchmark found no gain from a NEON
  single-word dot.
- InfoNCE scores are cached in `INCECache` so backward does not recompute
  them. The packed path computes scores from the packed `E` planes in one
  pass over `embed_dim`, reusing each logit across positive and negative
  rows; the signed reference keeps `signed_dot`.
- The final timestep is skipped in both forward paths because it feeds no
  loss and no backward step; Stage F comparisons cover only the written rows.
- `pmat_create()` zeroes both bit planes, so packed state rows start clean.
