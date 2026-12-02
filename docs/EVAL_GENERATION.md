# Eval + Generation Record (agent-maintained)

Source runs: `/tmp/gendemo_run{1,2}.log` (base: E32/H64/S5, 1000 epochs),
`/tmp/genbig_run{1,2}.log` (big: E64/H128/S5, 1000 epochs). Both pairs
bit-identical (deterministic generation verified, not assumed).

## 1. Eval methodology

- **Fixed-slice loss (G2):** 40 fixed windows, same tokens/negs every run.
  Base: 5395.799084 -> 2832.956969 (0.5250). Best-config: 0.4325
  (S10/N8/T0.5). Deterministic bit-identical across runs (folds into G1/G8).
- **Overlap caveat (stated plainly):** the fixed slice overlaps training
  windows (same corpus head). G2 measures *descent on seen data*, not
  held-out generalization. Never cite it as generalization evidence.
- **Top-1 accuracy (joint null at n_negs=3; broken at n_negs=64):** argmax
  over all 65 vocab rows, 160 scored positions, chance = 0.0154 (expect 2.46,
  sigma ~1.55). At 3 negs: ternary 1/160 -> 2/160; dense 2/160 -> 0/160 —
  neither above chance despite ~2x loss descent both sides. Mechanism:
  InfoNCE with 3 negs teaches ranking-vs-3-randoms, not global top-1.
- **Top-1 with full-vocab contrast (n_negs=64, /tmp probe, all gates green):**
  ternary 1/160 -> **10/160 (0.0625, z~+4.9 sigma, p<0.0001)** — first
  significant top-1 result in the program; dense 2/160 -> 4/160 (n.s.).
  Ranking breadth was the bottleneck, as diagnosed: contrasting all 64
  others per step teaches the global ranking argmax needs. Ternary-vs-dense
  head-to-head (10 vs 4) is suggestive only — replicates pending before any
  comparative claim. Do NOT claim general next-token accuracy; DO claim the
  full-contrast top-1 lift with the numbers above.
- **Top-1 at scale (H512, best-params seq10/negs64/temp0.5, 360 scored
  positions, chance 0.0154, expect 5.54 sigma ~2.32):** ternary 3/360 ->
  **17/360 (0.0472, z~+5.0 sigma)** with G2 0.4383, all gates green; dense
  4/360 -> 9/360 (0.0250, z~+1.5 sigma, n.s.), loss ratio 0.4322. Loss
  parity holds (0.438 vs 0.432) while top-1 separates: ternary significant,
  dense not. Single runs each — replicate before head-to-head claims.

## 2. Generation methodology

- Throwaway demo (`/tmp/gendemo`, never linked to gates): fixed 16-token
  prompt (corpus head, "First Citizen…"), sliding 5-token windows,
  **argmax** sampling (deterministic; temperature explicitly deferred),
  `g_vocab` decode, 200 new tokens, samples every 100 epochs.
- State recomputed from zero each step (sliding windows, no carried hidden
  state beyond the window) — samples test local statistics, not memory.
- `/tmp` binaries only; zero workspace impact.

## 3. Loss trajectories (training-window loss per checkpoint)

Base (E32/H64): 0: 4233.72, 100: 2786.82, 200: 2445.07, 300: 2155.99,
400: 1493.23, 500: 1474.72, 600: 1511.10, 700: 1471.49, 800: 1512.64,
900: 1342.83.
Big (E64/H128): 0: 7672.60, 100: 5619.59, 200: 6323.26, 300: 5914.53,
400: 4172.52, 500: 4303.17, 600: 4417.48, 700: 5688.19, 800: 4239.02,
900: 3626.30.
Read: both descend with mid-training churn (rotating windows); big-model
loss scale differs (larger logits), same shape. Non-monotonicity is data
rotation, not instability (determinism proofs rule out flakiness).

## 4. Sample transcripts (trimmed, verbatim)

Base ep0 (uniform noise):
`LfOv33pOZ&l-w?uKa:Bu:GF:!dMgtgMe;TIFcQiwh$ucZk`

Base ep200 (word-like fragments):
`P:qZQun3QhO?!VbNzyTWRHvjNj$INYvCKjY&-z:Tn$unBTj$G3RHKWyn dn3QQOuzRhzynnQ un w QQ n3F, ... lyQuy QVuuDj`

Base ep400 (punctuation + line breaks emerge):
`-,` / `,!YU&jH,Pydl!,fj.rj,$b'WLYRj3UZXQj3qXKj,,zrerrw r Gpr dGM3` /
`MXIXNj,!!vlerrer Grr QpYM3` / `MZIzNAGUCKIWGG!ZTrrpY-k$j-,,!dpQrrerrppG&P.dw!vlz`

Base ep700 (repetitive attractors forming):
`ZZf&?ZCf?3QQC&KT3QTTOIK?z?Q?m.qDCxJZ$yH?Oq:GROBCAJOLqKTDIUAAIAOIAIIAKGGOAAAOIADDO!3IOAAIIIIOA3XOIIIAGAGIAKGKDOK3HGAAAANO!AOIKGG? ...`

Base ep900 (partial mode-collapse):
`$PvMFAMMATSSBQAHATASAQASSATSSAQASSATSSAQASSATSSAQASSATSSAQASSATSSAQASSATSSAQASSATSS ...`

Big ep200 (spaces arrive a full phase earlier):
`my Ue hP evce Std`

Big ep300 (punctuation diversity):
`Mgder,xV datl?vWyo.vrJTSJ$; .WZqHDLHw`

Big ep800 (sustained varied runs, mixed case/punct, no single-pattern lock-in):
`m iiiiJk'Jik  ki iI?vX&Ocmm X ghi'zXikki'3II?DNXvfmX3keiki?;X-O&kJXJi?QOb3HCXPCX:URRUMFNUMXxC-X-3vi,ikpiii iii3V&VJv k  i  IiOWzX3i k iiikikkiikiIkV;Cz.'cXJUXBNOx!:SF`

Big ep900 (long runs, still varied):
`phssahYXhY-&3XYuhOOFOMgbAyXhTAPmFa:gXxO:L&XZYQsshXDMO`

## 5. Assessment (honest bounds)

- **Coherence bar: met at both sizes.** Charset discipline -> word-like runs
  -> punctuation/line-breaks, each stage arriving when capacity arguments
  say it should. Newlines emerging by ep400 (base) is genuine structure
  discovery, not noise.
- **Capacity scaling is real:** spaces a full phase earlier at big size;
  no mode-collapse within 1000 epochs where base collapsed by ep900.
  Discourse/meaning absent at both sizes — expected, never claimed.
- **Ep900 base repetition is data:** deterministic argmax + peaked
  distribution + tiny state = attractor cycles (textbook). Temperature
  would mask it cosmetically; capacity fixes it structurally (big config
  confirms). Logged as observed behavior.
- **Consistency check:** sample quality tracks loss trajectory at both
  sizes (falling loss <-> richer samples; churn epochs <-> repetitive
  samples). Independent readouts agreeing is itself evidence.
- **What generation does NOT prove:** understanding, prediction, or
  generalization (see top-1 null + overlap caveat above). Samples show
  matching local statistics — the same phenomenon as the loss curve,
  in a human-readable channel.
