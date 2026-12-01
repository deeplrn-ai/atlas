# Equivalence Results

Date: 2026-12-02

## Build and run

```
cc -O2 -std=c11 -Wall -Wextra -Iinclude -Iref \
  tests/equiv_test.c src/data.c src/gemm_neon.c src/loss.c src/model.c \
  src/optim.c src/pmat.c src/rng.c src/rnn_bwd.c src/rnn_fwd.c src/token.c \
  ref/signed_rnn.c -lm -o tests/equiv_test
./tests/equiv_test
```

Run from the repository root on arm64 (NEON). The only build warning is the
unused `compare_rel` helper.

## Configuration

| Field | Value |
|---|---|
| Corpus | `data/shakespeare.txt` (1,115,394 bytes, vocab 65) |
| Config | embed 32 / hidden 64 / seq_len 10 |
| HParams | n_negs 8, temp 0.5, beta1 0.9, beta2 0.999, eps 1e-8 |
| Seed | 42 |
| Training | 200 epochs x 32 windows |
| lr / cbound | 0.005 / 1.0 |

The learning rate is 0.005 rather than the previously locked 0.03. In this
rewrite, float masters are seeded from ternary weights, i.e. exactly at the
`-1`/`+1` clamp boundary. At 0.03 the clamp rectifies nearly every update,
drives the deployed weights toward zero and the fixed-slice loss rises
(ratio 2.9473 at seq 10 / 8 negs / temp 0.5). At 0.01 `b_h` trains but loss
still rises; at 0.003 loss falls but `b_h` never crosses the 0.5 quantisation
threshold. 0.005 is the tested point where all four G9 bits hold.

## Results

| Stage | Result |
|---|---|
| Stage F (forward equivalence) | PASS |
| Stage B (backward equivalence) | PASS |
| Stage T (G9 training sanity) | PASS |

Stage T details: loss_init = 30696.067040, loss_final = 14170.173479,
ratio = 0.4616; changed = 1, bounded = 1, moved = 1, descent = 1.

Two consecutive runs produced byte-identical output, so the determinism check
is satisfied for the current surface (per-stage verdicts and the fixed-slice
loss trajectory).

Caveat: the fixed-slice eval overlaps the training windows. G2/G9 descent is
measured on seen data and is not evidence of held-out generalisation.

## Engine fixes required to reach these results

- `tern_outer()` and `tern_transpose()` in `src/rnn_bwd.c` assigned gradient
  contributions instead of accumulating them, losing all but the last
  timestep.
- `tern_outer()` was called for `dW_he` with `cfg->embed_dim` as the row count
  instead of `cfg->hidden_dim`, leaving half the hidden rows untrained.
