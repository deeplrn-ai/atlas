# atlas

Ternary-weight recurrent network research harness: 2-bit packed weights, a
multiplier-free popcount GEMM, and float-master quantization-aware training,
with a byte-exact equivalence check against a plain `int64_t` reference.

## What it is

The deployed model uses weights in `{-1, 0, 1}` stored as two bit planes
(M = nonzero, S = negative) at 2 bits per element. Forward and backward run
through the packed representation; float masters are updated with Adam and
requantized after every step. `tests/equiv_test.c` verifies three stages:

- **Stage F** — packed forward matches the signed reference bit-for-bit.
- **Stage B** — packed backward matches the signed reference bit-for-bit on all
  six gradient tensors.
- **Stage T** — training sanity: weights moved and stayed bounded, embeddings
  moved, and fixed-slice loss descended.

## Requirements

- ARM64 host with NEON (`<arm_neon.h>` is required; there is no x86 fallback).
- A C11 compiler with `math.h` and POSIX `mmap`.
- The Shakespeare corpus at `data/shakespeare.txt` (1,115,394 bytes, byte-level
  vocabulary of 65). It is intentionally **not** tracked by git; you must supply
  it locally before running the tests.

## Build and run

Run from the repository root:

```
make            # build both test binaries
make test       # build and run the equivalence gate
make fwd-test   # build and run the dense smoke test
make clean      # remove the test binaries
```

Compiler and flags can be overridden on the command line, for example
`make CFLAGS="-O0 -std=c11 -Wall -Wextra -Iinclude -Iref" test`.

Expected `make test` output:

```
stage_t: loss_init=4998.309988 loss_final=570.909824 ratio=0.1142
equiv_test: OK
```

Two consecutive runs are byte-identical. The only build warning is an unused
`compare_rel` diagnostic helper.

## Configuration

The harness uses the original research configuration:

```c
Config cfg = { .embed_dim = 32, .hidden_dim = 64, .seq_len = 5, .vocab_size = 65 };
HParams hp = {
    .ref = 0, .max_dist = 0, .n_negs = 3, .temp = 1.0,
    .beta1 = 0.9, .beta2 = 0.999, .eps = 1e-8,
    .lr_E = 0.03f, .lr_W = 0.03f,
};
```

Training runs 200 epochs over 32 rotating windows per epoch, with gradients
accumulated across those windows and one optimizer step per epoch. The fixed
40-window evaluation slice overlaps the training data, so the descent number is
not evidence of held-out generalization.

## Repository layout

| Path | Contents |
|---|---|
| `Makefile` | Builds both test binaries and provides `test`, `fwd-test`, and `clean` targets. |
| `include/` | Public structs and prototypes (arena, config, data, GEMM, loss, model, optimizer, packed matrix, RNG, RNN, tokenizer). |
| `src/` | Engine implementation: tokenizer, corpus/CDF sampling, NEON popcount GEMM, InfoNCE, packed RNN forward/backward, Adam optimizer. |
| `ref/` | Independent signed-`int64_t` reference RNN and a float dense reference. |
| `tests/` | `equiv_test.c` (the equivalence gate) and `fwd_test.c` (dense smoke test). |
| `docs/` | Equivalence results, working context, Phase 4/5 notes, roadmap, LR sweep, scale sweep, dense comparison, and evaluation notes. |

There is no root-level driver program; `tests/equiv_test.c` is the entry point.

## Documentation

- `docs/EQUIV_RESULTS.md` — current harness results and required engine fixes.
- `docs/CONTEXT.md` — project objective, conventions, gates, and locked decisions.
- `docs/PHASE4.md` — integer BPTT contract and measured outcomes.
- `docs/PHASE5.md`, `docs/ROADMAP.md` — future engine and product direction.
- `docs/SWEEP_LR.md`, `docs/SCALE.md`, `docs/CMP_DENSE.md`, `docs/EVAL_GENERATION.md` — hyperparameter, scale, comparison, and generation records.

Most of the numbers in `docs/` other than `EQUIV_RESULTS.md` were measured on
the original `atlas-rewrite/rewrite` tree and are research context, not
reproducible results for this harness.

## License

Atlas is licensed under the **GNU Affero General Public License v3.0 or
later** ([AGPL-3.0-or-later](https://www.gnu.org/licenses/agpl-3.0.html)).
See [LICENSE](LICENSE) for the full text.

**Commercial licensing:** if you want to embed Atlas in a proprietary
product, or offer it as a hosted service, without AGPL copyleft
obligations, commercial licenses are available. Contact Atharva
at atharvaxcode@proton.me.
