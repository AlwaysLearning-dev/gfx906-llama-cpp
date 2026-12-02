# gfx906-llama-cpp (dual MI50 tensor split)

llama.cpp for **two AMD Instinct MI50 32 GB** cards (gfx906): Qwen3.8-27B at full **Q8_0** with a DFlash2
speculative drafter and **tensor split** across both cards.

> **This is the `dev_v2` branch:** everything in `dev` plus the Q8_0 weight repack (layout from
> [mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp)) and, since 2026-12-01, the Q8_0 weights in 64-row tiles with the kernels from
> [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906). Since 2026-12-02 the small steps of the
> recurrent layers also run as merged kernels. **~75 tokens/s** average over the task suite (62 at 20k context),
> **~480 tokens/s** prompt processing (20k prompt) and about 110 tokens/s in total with two users, same
> quality. It is the recommended branch and the one the reference box runs. Experiments that brought no gain are on [`dev_v3`](../../tree/dev_v3).

## Which branch?

All run the same model, quality and settings (Qwen3.8-27B Q8_0, DFlash2 drafter, tensor split). Speeds are tokens/s
on the reference box.

| Branch | What it adds | Avg generation (40-task suite) | Generation at 20k context | Prompt processing (20k prompt) | Two users at once, total |
|---|---|---|---|---|---|
| [`main`](../../tree/main) | first published state: tensor split, upstream prefill table, aligned Q8_0 reads | 49.6 | 43.0 | 344 | ~50 |
| [`dev`](../../tree/dev) | `main` + faster verify kernel, two-user kernel, two-fan cooling | 58.1 | 50.4 | 346 | 63-65 |
| [`dev_v2`](../../tree/dev_v2) | `dev` + Q8_0 weight repack (layout from [mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp)), probabilistic draft sampling, faster slot switches and, since 2026-12-01, the Q8_0 weights in 64-row tiles with the kernels from [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906); since 2026-12-02 merged kernels for the small steps of the recurrent layers (recommended) | **75.1** | **61.8** | **482** | **~110** |
| [`dev_v3`](../../tree/dev_v3) | `dev_v2` + experiments that brought no gain for this setup, kept for reference: chunked graph capture (off by default), a converter for AMD's MXFP4 files, upstream GCN tuning for the standard prompt path | as `dev_v2` | as `dev_v2` | as `dev_v2` | as `dev_v2` |

- Pick **`dev_v2`** for the fastest build: against `dev`, the task suite runs 29% faster, prompt processing 39% faster, and two users get about 70% more in total.
- Pick **`dev`** for the same generation speed without the weight repack.
- **`dev_v3`** is `dev_v2` plus experiments; it is no faster for Q8_0. Its log lists what was tried.
- Pick **`main`** for the smallest set of changes on top of milpster's fork.

Credit: the gfx906 kernels and DFlash2 come from [milpster/gfx906-llama-cpp](https://github.com/milpster/gfx906-llama-cpp),
the base from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), and the weight repack in `dev_v2` from
[mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp) (Q8_0 path contributed there by DENEB1312). The 64-row Q8_0 tile
kernels come from [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906). Details under [Credit](#credit).

Quality is the same on all of them: KLD 0.000596 against the gfx906-turbo baseline, same top token 99.42%, task suite
40/40.

## Results side by side

Same model (Qwen3.8-27B Q8_0), same settings and the same tests in every column. Speeds are tokens/s.

| Test | gfx906-turbo, layer split, no drafter | milpster fork + DFlash2, layer split | `main`: + tensor split | `dev` | `dev_v2` on 2026-11-16 | **`dev_v2` now (2026-12-02)** | `dev_v2` on 2026-11-16 vs `dev` (same session) |
|---|---|---|---|---|---|---|---|
| **Average over the 40-task suite** | 19.0 | 36.3 | 49.6 | 58.1 | 58.5 | **75.1** | same |
| One user, short prompt | - | ~36 | 50.5 | 55.8 | 58.7 | **76.8** | same (58.1 -> 58.7) |
| One user, 20k context | - | 30.5 | 43.0 | 50.4 | 53.0 | **61.8** | +6% (50.1 -> 53.0) |
| One user, 60k context | - | 26.5 | 36.3 | 42.7 | 41.7 | **52.8** | same (42.5 -> 41.7) |
| One user, re-generating an existing file | - | 43.7 | 62.8 | 69.9 | 72.6 | **90.7** | +3% (70.3 -> 72.6) |
| Two users at once, total | - | ~36 (18 each) | ~50 (25 each) | 63-65 (31-34 each) | 65-67 (32-35 each) | **110-120 (53-62 each)** | same |
| Prompt processing, 20k-token prompt | - | - | 344 | 346 | 434 | **482** | **+25%** |
| Prompt processing, 2.5k / 40k-token prompt | - | - | - | 309 / 282 | 366 / 341 | **460 / 370** | **+18% / +21%** |
| Quality: KLD vs gfx906-turbo (lower is closer) | 0 (reference) | - | 0.000596 | 0.000596 | 0.000596 | see below | same |
| Quality: same top token as gfx906-turbo | 100% (reference) | - | 99.42% | 99.42% | 99.42% | see below | same |
| Quality: task suite score | 39/40 | 40/40 | 40/40 | 40/40 | 40/40 | see below | same |

"-" = not measured for that setup. One-user rows are 3-seed averages with the drafter at depth 4. `dev_v2` is **3.1x** the
gfx906-turbo starting point on the suite average.

The `dev` column is from its own full check; the last column compares `dev` and `dev_v2` measured back to back in one
session (the numbers in brackets), which is the fair comparison because speeds drift a few percent between sessions.

The first `dev_v2` column is the state of 2026-11-16 (greedy draft sampling, two-plane repack), measured in the same
session as `dev`. The second is the branch as it is now: probabilistic draft sampling, the 64-row tiles (2026-12-01)
and the merged recurrent-layer kernels (2026-12-02); its output was checked against the build before each change
(sections below), not again against gfx906-turbo. For the tiles alone: suite average 71.4, short prompt
68.1, 20k context 63.0, 60k context 51.1, re-generating a file 87.4, two users about 100. The tokens/s of a single
test moves by several percent with the text that happens to be generated, which is why the 20k figure is lower with
the faster build; the time per drafter round is the like-for-like measure and is in the sections below. (This page
gave 61.2 as the suite average of the tile build for a day. That run was not reproduced: the same build measures
71.4 in the same session as the 75.1.) Details under
[Q8_0 weights in 64-row tiles](#q8_0-weights-in-64-row-tiles-2026-12-01) and
[Merged kernels for the recurrent layers](#merged-kernels-for-the-recurrent-layers-2026-12-02).

### Tests behind the `dev` column (2026-11-16)

| Test | How | Result |
|---|---|---|
| Speed, one user | `REPS=3 mi50/bench/bench2.py PORT label -1 0 20000 60000` | 69.9 / 55.8 / 50.4 / 42.7 t/s (replay / short / 20k / 60k) |
| Speed, two users | `mi50/bench/np2-check.py PORT`, 3 runs | 63.4 / 64.0 / 65.4 t/s total |
| Task suite, one user | `mi50/bench/qual-suite.py PORT label 5 out.json` (40 tasks) | 40/40, 58.1 t/s average |
| Task suite, two users at once | two copies of the suite in parallel (80 tasks) | 79/80, 32 t/s each (the miss is a logic puzzle that gfx906-turbo also misses 1 in 5) |
| KLD vs gfx906-turbo | `llama-perplexity -sm tensor --kl-divergence-base turbo.kld --kl-divergence` | mean 0.000596, same top token 99.42% (identical to `main`) |
| KLD, every pass forced to 10 tokens (the two-user path) | same with `-b 10 -ub 10` | 0.000632 / 99.34%: the same to the last digit as `main` with 5-token passes |
| Verify kernel on / off | temp-0 output at draft depth 4, 5, 6, 7 | identical text |
| Heat, 6000-token answer | junction temperature and clock every 5 s | GPU0 peaks at 81 C, GPU1 at 77 C, both hold 1725 MHz (before the second fan: 99-101 C and throttling) |

### Tests behind the `dev_v2` column (2026-11-16)

| Test | How | Result |
|---|---|---|
| Speed, one user | `REPS=3 mi50/bench/bench2.py PORT label -1 0 20000 60000` | 72.6 / 58.7 / 53.0 / 41.7 t/s (replay / short / 20k / 60k); prompt processing 366 / 434 / 341 t/s at 2.5k / 20k / 40k |
| Speed, two users | `mi50/bench/np2-check.py PORT`, 3 runs | 65.4 / 67.1 / 67.4 t/s total |
| Task suite, one user | `mi50/bench/qual-suite.py PORT label 5 out.json` (40 tasks) | 40/40, 58.5 t/s average |
| Task suite, two users at once | two copies of the suite in parallel (80 tasks) | 79/80, 33 t/s each (the miss is the same logic puzzle as on `dev`) |
| KLD vs gfx906-turbo | `llama-perplexity -sm tensor --kl-divergence-base turbo.kld --kl-divergence` | mean 0.000596, same top token 99.42% (identical to `dev` and `main`) |
| KLD, every pass forced to 10 or 5 tokens | same with `-b 10 -ub 10`, `-b 5 -ub 5` | 0.000628 / 99.41% (`dev`: 0.000632 / 99.34%) |
| Raw speed, no drafter | `llama-bench -p 512 -n 128`, tensor split | pp512 545 (`dev`: 430 with the same command), tg128 30.7 (`dev`: 30.4) |
| Image request | one chat request with an image | works |
| VRAM | used memory per card after load | unchanged from `dev` |

### What `dev` adds to `main`

| Change | Effect |
|---|---|
| **Verify kernel** (LDS-staged Q8_0 mat-vec for the 5-8 token check pass, `ggml/src/ggml-cuda/mmvq.cu`) | one user **+9 to +11%**, output identical |
| **Two-user kernel** (9-14 token passes on the same kernel instead of the tiled fallback) | two users at once **+28 to +34%** total |
| **Two fans, one per card, junction-based curve with smoothing and ramp limits** (`mi50/setup/fan/gpu-fan.sh`) | no thermal throttling: GPU0 81-87 C instead of 99-101 C, +2.5% on long answers |
| `DRAFT_DEV` option in `mi50/run-server.sh` | drafter on either card (same speed, better VRAM balance on GPU1) |

**Start here: [mi50/README.md](mi50/README.md)** (requirements, quick start, settings, benchmarks, docs).

## Optimizations since the first version

After tensor split, every further idea was measured on the same box and settings (results, method and dead ends:
[mi50/docs/optimization-log.md](mi50/docs/optimization-log.md)). Two made it into `main`:

| Change | Effect | Quality |
|---|---|---|
| **Upstream GCN prefill table** ([ggml-org/llama.cpp#30021](https://github.com/ggml-org/llama.cpp/pull/30021)) instead of milpster's vega MMQ table (`-DGGML_CUDA_VEGA_TUNE_MMQ=OFF`) | prompt processing **+8.5-10%**: pp512 332 -> 361, pp4096 357 -> 393, a 20k-token prompt 317 -> 344 t/s | KLD unchanged (0.000596) |
| **Aligned Q8_0 weight reads** in the mat-vec kernel (dword loads + `v_alignbyte` instead of 16-bit load pairs) | generation without the drafter **+5.2%** (28.9 -> 30.4 t/s); with the drafter unchanged | output bit-identical |

Tried and dropped (all measured, details in the log): queuing both GPUs from two CPU threads, mat-vec launch-shape
tuning, the tiled MMQ kernel for 2-8 token batches (2.5x slower), a load-once multi-token mat-vec path, an
LDS-staged multi-token kernel, HIP graphs off, RCCL, plain upstream llama.cpp (crashes with DFlash + tensor split).

Branches that were tried, brought no improvement and were deleted (results are in the log):

| Branch | What it tried | Outcome |
|---|---|---|
| `opt/a1-allreduce-wait` | queue both GPUs' work from two CPU threads | no gain |
| `opt/a2f-mmvq-multicol` | load-once and LDS-staged multi-token mat-vec kernels | 3-10% slower |
| `opt/k2-graph-cache_v6` | checked whether HIP graph recordings are reused | they already are (97%); graphs on or off measure the same |
| `opt/s1-drafting-sweep_v2` | lookup drafters with DFlash2, draft cut-off (p-min), MTP drafting at depth 2-4 | nothing beats DFlash2 depth 4 overall; `ngram-mod` + DFlash2 is +13% only when re-emitting files and 4-7% slower otherwise |
| first `dev_v3` (2026-11-16; the name is in use again, see below) | on top of `dev_v2`: the verify kernel adapted to the repacked layout, mx-llama.cpp's whole-token graph capture (measured on its own build), other lane shapes for the 4-8 token kernel, and a runtime overclock | kernel 4-20% slower; token graph about +2% with the drafter, not ported; no better lane shape; overclock +1.5-2% with the drafter, not adopted |

The verify kernel and the two-user kernel are described at the top of this page; before / after for the verify kernel
alone (3 seeds, same build and session): replay 64.0 -> 70.5, short 52.9 -> 58.6, 20k 45.1 -> 49.4, 60k 38.4 -> 41.7.

### `dev_v2`: Q8_0 weight repack

Builds on `dev`. Weights are repacked on the card into two planes (quants, then scales), using the layout and kernels
from [mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp) (its `q8_repack` code; the Q8_0 path there was contributed by DENEB1312). 3 seeds, same session:

| Test | `dev` | with repack | Change |
|---|---|---|---|
| Prompt processing, 2.5k / 20k / 40k prompt | 309 / 346 / 282 | 366 / 434 / 341 | **+18% / +25% / +21%** |
| Generation: replay / short / 20k / 60k | 70.3 / 58.1 / 50.1 / 42.5 | 72.6 / 58.7 / 53.0 / 41.7 | +3% / same / +6% / same |
| Two users at once, total | 63-68 | 65-67 | same |
| Quality: KLD / same top token / suite | 0.000596 / 99.42% / 40/40 | 0.000596 / 99.42% / 40/40 | same |

VRAM use is unchanged (the repack is done in place). Turn it off with `GGML_CUDA_Q8_REPACK=0`.

### Q8_0 weights in 64-row tiles (2026-12-01)

The Q8_0 weights now use the 64-row tile layout and kernels from
[rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906) v0.8.0 (`mmvq-q8-tiles.cu`, MIT), a fork tuned for
one MI50. That fork does not run with tensor split or the DFlash2 drafter, so its tile code was ported into this tree
and is fed from the existing repack step. Its fused gate/up step and its caches of quantized inputs are not ported.
Same build, same session, tiles on against tiles off (the two-plane layout from mx-llama.cpp):

| Test (tensor split, DFlash2 drafter, 3 seeds) | Tiles on | Tiles off | Change |
|---|---|---|---|
| Generation: replay / short / 20k / 60k | 87.4 / 68.1 / 63.0 / 51.1 t/s | 73.7 / 57.4 / 51.8 / 43.8 t/s | +19% / +19% / +22% / +17% |
| Two users at once | 48-53 t/s each, about 100 total | 34-35 each, 69 total | +45% |
| Prompt reading at 20k | 485 t/s | 440 t/s | +10% |
| llama-bench, no drafter: pp512 / pp4096 | 550 / 576 t/s | 485 / 520 t/s | +13% / +11% |
| llama-bench, no drafter: 5-token / 8-token batch | 131 / 173 t/s | 111 / 141 t/s | +17% / +23% |
| llama-bench, no drafter: tg128 | 31.5 t/s | 32.5 t/s | -3% |

The gain comes from the batches of 2 to 16 tokens, which is what every drafter round sends to the main model.
Single-token generation without a drafter is slightly slower. Output check: KL divergence of the logits against the
tiles-off build is 0.00060-0.00065 at batch widths 512, 100, 48, 12, 8, 5, 3, 2 and 1 (same top token 99.38-99.45%),
and the tiles-off build against itself at another batch width gives 0.00066, so the difference is rounding order.
Task suite 39/40 (the miss is the puzzle that also fails now and then on the older builds); the image-on-second-slot
and displaced-conversation tests pass. Turn the tiles off with `GGML_CUDA_Q8_T64=0`.

Fix of 2026-12-02: a program that frees a context and creates a new one (llama-bench does, between its tests)
could abort with a GPU page fault, in 4 of 16 cycles of six contexts. The counters of the split-K kernels were looked
up by context address alone, and a new context can get the address of a freed one on the other card. They are now
keyed by context and device (0 of 16). A server creates its contexts once at start and was not affected.
Also measured that day, with no gain (see the [log](mi50/docs/optimization-log.md)): that fork's fused gate/up/GLU
kernel on the tiles, a build with ROCm 10.1, and the memory clock pinned at its top step.

### Merged kernels for the recurrent layers (2026-12-02)

Three quarters of this model's layers are recurrent (gated delta net, GDN) layers, and next to its mat-vecs each of
them ran about two dozen small kernels per token: norms, scales, copies of the layer state, a short convolution, the
gate activations. On gfx906 a kernel launch costs a few microseconds whatever its size, and at around 2,000 launches
per pass that was an estimated tenth of the time. [rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906)
showed how much there is to win: on one card it launches half as many kernels per token, and with its fusion
switched off it generates 11% slower (24.9 -> 22.2 t/s). Its fused kernels assume one card, so the ones here were written for this tree, where
every card holds half of a layer's heads (`ggml/src/ggml-cuda/gdn-fuse.cu`):

| Merged into one kernel | Launches before | Output against the separate kernels |
|---|---|---|
| q/k normalization: RMS norm, scale, RMS norm, scale | 4 | bit-identical |
| Gate: two 24-row mat-vecs with their quantizations, add, softplus + mul, sigmoid | 7 | rounding level (see below) |
| Convolution step: read the state, transpose, concat, write the new state, convolution + SiLU | 5 | bit-identical |
| Residual add + RMS norm + weight, twice per layer | 2 | bit-identical |
| One quantization for mat-vecs that read the same input (q/k/v, gate/up, the GDN projections) | 1 per extra reader | bit-identical |

Same build and session, everything on against everything off (`GGML_CUDA_GDN_FUSE=0 GGML_CUDA_Q8_T64_YCACHE=0`):

| Test (tensor split) | On | Off | Change |
|---|---|---|---|
| Time per drafter round, replay / short / 20k / 60k | 49.1 / 47.9 / 52.6 / 61.2 ms | 51.8 / 50.5 / 55.2 / 63.8 ms | -4 to -5% |
| Time per drafter round, all single-user requests | 52.5 ms | 54.9 ms | -4.5% |
| Task suite, 40 tasks, tokens/s over wall time | 75.1 | 71.4 | +5% |
| llama-bench, no drafter: tg128 | 35.2 t/s | 31.7 t/s | +11% |
| Prompt processing at 20k | 481 t/s | 484 t/s | same |

Generation in tokens/s for one prompt (replay / short / 20k / 60k: 90.8 / 75.3 / 61.7 / 51.8 against
87.9 / 67.9 / 64.5 / 51.9) follows the text that is generated, so one test can come out lower on the faster build.

Output check: KL divergence of the logits against the same build with everything off, at batch widths 5, 12, 512
and 1. Four of the five changes give exactly 0 with the same top token in 100% of positions. The gate kernel reads
the weights against the float activations where the separate mat-vecs first round the activations to 8 bits, so it
differs at rounding level: KLD 0.00047-0.00051, same top token 99.3-99.4%, the size of any other kernel change here.
Task suite 40/40 with everything off and 38/40 on, both misses the logic puzzle that fails now and then on every
build; run 30 times on its own it passes 27 times with everything on, 25 times with everything off and 22 times
with the four bit-identical changes alone, so the puzzle's result is sampling noise. Image on the second slot, the
displaced-conversation test and 16 cycles of freeing and creating contexts pass. `GGML_CUDA_GDN_FUSE` is a bit mask
(1 q/k norm, 2 gate, 4 convolution step, 8 add + norm; default all), `GGML_CUDA_Q8_T64_YCACHE=0` turns the shared
quantization off.

The convolution step merges only when a batch holds one sequence; with two users in one batch that step runs as
before. Not merged yet: the copy of the layer state into the GDN kernel, the gated norm after it, and the
norm + rotation steps of the attention layers, a few launches per layer in total.

### `dev_v2`: probabilistic draft sampling (2026-11-17)

An optional switch, `--spec-draft-sampling probabilistic` (`SAMPLING=probabilistic` with `mi50/run-server.sh`; the default
stays `greedy`). The drafter samples each drafted token at the request's temperature instead of always taking its top
choice, and the target verifies by rejection sampling, which keeps the target's output distribution. It is a port of
upstream llama.cpp [#27694](https://github.com/ggml-org/llama.cpp/pull/27694) and
[#30663](https://github.com/ggml-org/llama.cpp/pull/30663). Same binary, each mode run twice, alternating:

| Test (temperature 0.6) | greedy | probabilistic |
|---|---|---|
| Draft tokens accepted | 67.0% | 69.0% |
| Generation over the whole run | 55.6 t/s | 56.9 t/s (+2.0-2.5%) |
| Generation at 20k / 60k context | 49.3 / 42.1 t/s | 52.1 / 43.9 t/s |
| Generation, short prompt | 57.0 t/s | 56.3 t/s |
| Two users at once, total | 64.8-66.9 t/s | 66.5-69.0 t/s |
| 40-task coding suite | 40/40, 40/40 | 39/40, 39/40 |

Both misses were on one logic puzzle. Run alone 40 times per mode it passed 33 and 34 times, so that is the puzzle's
own failure rate. There is no effect at temperature 0.

### `dev_v2`: shared context checkpoints and slot id (2026-11-18)

Ports of upstream llama.cpp [#30137](https://github.com/ggml-org/llama.cpp/pull/30137) and
[#28554](https://github.com/ggml-org/llama.cpp/pull/28554). A conversation saved to the prompt cache now shares its
context checkpoints with the slot instead of copying them, and `/v1/messages` passes a client's `id_slot` through.
Old build / new build, same session:

| Test | before | after |
|---|---|---|
| Pause when another conversation takes a slot | 1.6-1.9 s | 0.9-1.0 s |
| Pause when the first conversation comes back | 0.95-1.07 s | 0.63-0.65 s |
| Peak host RAM in that test | 7.81 GB | 6.78 GB |
| `id_slot` on `/v1/messages` | ignored | honoured |

Tokens/s and the task suite are unchanged. Measured along the way: a conversation that loses its slot is saved at about
73 MiB per 1,000 tokens (3.9 GB at 53k tokens) and comes back only if it fits in `--cache-ram`. With 4096, three small
requests pushed a 53k-token conversation out and its next turn re-read everything (141 s); with 8192 it was back in
3 s. The reference box now runs `--cache-ram 8192`; `mi50/run-server.sh` keeps 4096 as the safe default for 30 GB of
host RAM (`CACHE_RAM=8192` to change it). Details: [server-flags.md](mi50/docs/server-flags.md#host-memory-system-ram-not-vram).

### `dev_v3`: experiments (2026-11-18)

On the [`dev_v3`](../../tree/dev_v3) branch, on top of `dev_v2`. Each was measured against `dev_v2` in the same session;
the full numbers are in that branch's [optimization log](../../blob/dev_v3/mi50/docs/optimization-log.md).

| Experiment | Result | Status |
|---|---|---|
| Dropping old thinking from the prompt (`--no-reasoning-preserve`) | 4-5x more prompt tokens to process per session, wall time 53-63 s against 34-42 s, context no smaller | no gain, default kept |
| Chunked graph capture (upstream [#30804](https://github.com/ggml-org/llama.cpp/pull/30804), `GGML_CUDA_GRAPH_CHUNK_SIZE`) | chunk sizes 512 and 128 measure the same as one graph; output identical | no gain, code kept, off by default |
| MXFP4 target instead of Q8_0 (AMD's `amd/Qwen3.8-27B-Quark-AWQ-MXFP4`, converted without loss by `mi50/tools/mxfp4/`) | one user +1-5%, two users 20-25% slower, prompt processing 20-30% slower, further from Q8_0 than the Q4 files (same top token 94.0%); saves about 12 GB of VRAM | no gain, converter kept |
| Upstream GCN stream-k tuning ([#30022](https://github.com/ggml-org/llama.cpp/pull/30022)) | standard prompt path +12-22% (pp512 430 -> 486), but the Q8_0 repack bypasses that path and is still ahead (553) | kept for other quant types and `GGML_CUDA_Q8_REPACK=0` |

Looked at and not ported: upstream's few-row kernel ([#31533](https://github.com/ggml-org/llama.cpp/pull/31533)) is
NVIDIA-only, and its slot scheduler ([#32154](https://github.com/ggml-org/llama.cpp/pull/32154)) does not change which
slot is picked.

### Host memory leak in the ROCm 7.1.1 runtime (2026-11-18)

During a 63k-token agent session the server grew to 24 GB of its own memory plus 10 GB pinned on a 30 GB host, went
into swap, and generation fell from 52 to 17-39 tokens/s. Traced with an allocation tracer
([mi50/tools/memtrace](mi50/tools/memtrace)): the ROCm 7.1.1 runtime keeps host memory for every recorded HIP graph
and for an event the tensor-split AllReduce records, about 0.5 GB per 2,500 written tokens in total.

| | ROCm 7.1.1 runtime | 7.1.1, graph recording off | ROCm 7.2.4 runtime |
|---|---|---|---|
| Heap growth per 2,500 written tokens | about 510 MB | about 140 MB | none |
| Generation over the test run | 56.5 t/s | 57.2 t/s | 57.4 t/s |
| Output | reference | identical | identical |

The fix is to load the four ROCm 7.2.4 runtime libraries from a side folder (`mi50/setup/03-rocm-runtime.sh`, no
sudo, the system ROCm stays 7.1.1); `mi50/run-server.sh` uses them when the folder exists and otherwise turns graph
recording off. Five workarounds inside the 7.1.1 runtime did not release the memory; they are in the
[optimization log](mi50/docs/optimization-log.md).

### Full re-reads in agent sessions (2026-11-20)

A coding agent (omp) working on one long conversation kept waiting 5 to 13 minutes while the server read the whole
conversation again: four times in one session (60k to 98k tokens), four times in another (about 160k each). The
server log and the agent's session file gave three causes and one bug.

| Cause | What happens | Fix |
|---|---|---|
| Saved state larger than the prompt cache | The agent sends small side requests (captions and widgets for background jobs, summaries for compaction). With two slots they take the conversation's slot. The server keeps a displaced conversation only if its saved state fits `--cache-ram`: about 73 MiB per 1,000 tokens, so 5.0 GB at 60k, 7.3 GB at 98k, 11.1 GB at 157k. Over the limit it is dropped (`prompt state size ... exceeds cache size limit` in the log) and the next turn reads everything | `--cache-ram` sized for the longest conversation the agent is allowed to reach: 8192 for about 100k tokens, 12288 for a 128k cap. Possible on a 30 GB host since the [runtime leak](#host-memory-leak-in-the-rocm-711-runtime-2026-11-18) is gone |
| The agent's side requests | Two extra requests to the main model for every background job | In the agent's settings: `async.widgets: false` |
| Compaction that stores history as images | omp's default method on a model with vision archives old history as bitmap images. A screenshot read later changed the prompt at the first of those images (14% into a 98k-token conversation) and everything after it was read again; that compaction had also dropped 230,000 characters | `compaction.methodOrder: [soft]` (a text summary written by the model) and `compaction.thresholdTokens: 128000` so the conversation stays inside the cache |
| Bug: image on the second slot | An image request on slot 1 failed with HTTP 500 (`failed to process speculative batch`) whenever slot 0 held a longer conversation: the drafter's zero-fill for the image span built its batch without sequence ids, so it was checked against slot 0's positions | Fixed in `common/speculative.cpp` |

Measured after the fixes: a 50.5k-token conversation displaced by two concurrent side requests continued after reading
20 tokens in 2 s (before: 179 s for 60k); a 1568x882 image on slot 1 while slot 0 held 25.7k tokens was answered in
5.6 s. In a scripted agent session with the two settings there were no widget requests, compaction used the text
method, and reading an image after it cost 1,409 tokens. `mi50/tools/slottest/evict-test.py` repeats the server-side
test.

Two things to expect. A text summary is written by the model in the background shortly before the threshold, so the
session shares the GPUs for a few minutes around each compaction. And the cache holds one conversation of the capped
size: two large sessions that displace each other still re-read.

The agent's own speed figure is the reply's tokens divided by the whole turn, prompt reading included, so short
tool-call turns show 20 to 30 tokens/s while the server writes at 45 to 55.

### Long conversations and host memory (2026-11-17)

One slot grown step by step to 171k tokens, drafter on, prose replies (code is faster at every size):

| Context | 16k | 35k | 55k | 81k | 111k | 143k | 171k |
|---|---|---|---|---|---|---|---|
| Generation t/s | 39.8 | 38.3 | 36.5 | 33.2 | 30.8 | 29.5 | 29.3 |
| Reading new tokens, t/s | 435 | 370 | 318 | 274 | 233 | 202 | 178 |

Host RAM at 171k: 13.7 GB in total. That needs `--ctx-checkpoints 6 --cache-ram 4096` (the defaults in
`mi50/run-server.sh`): with 30 checkpoints per slot, long agent sessions grew the server to 29 GB and it was killed on
a 30 GB host. Details: [server-flags.md](mi50/docs/server-flags.md#host-memory-system-ram-not-vram).

### Compared with mx-llama.cpp (2026-11-17)

[mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp) (`cdc81da`) is the fork the weight repack comes from. Both builds were run back to back on the reference
box with the same model, DFlash2 drafter (depth 4) and settings. Speeds are tokens/s.

| Test | mx-llama.cpp | `dev_v2` |
|---|---|---|
| No drafter: prompt processing, 512 / 4096 tokens | **604 / 576** | 550 / 536 |
| No drafter: generation | **34.2** | 32.2 |
| Drafter, 2 x 65K context: generation, short / 20k / 60k | 52.4 / 46.7 / 39.9 | **59.0 / 53.1 / 42.0** |
| Drafter, 2 x 65K: re-generating an existing file | 67.7 | **73.0** |
| Drafter, 2 x 65K: two users at once, total | 38-40 | **66-68** |
| Drafter, 2 x 65K: prompt processing, 2.5k / 20k / 40k prompt | **385 / 454 / 350** | 367 / 431 / 339 |
| Host RAM after the 2 x 65K run | 22.3 GB | **11.2 GB** |
| One slot of 200K: generation, short / 20k / 60k / 120k | 48.8 / 45.5 / 37.7 / out of host memory | **59.5 / 53.1 / 40.6 / 35.9** |
| One slot of 200K: host RAM | 22.9 GB right after loading | **10.0 GB** at the end of the run |

- mx-llama.cpp is still ahead on prompt processing (3-5% with the drafter, 8-10% without) and on generation without a
  drafter. Two parts of its repack are not ported here: the row padding (it needs a larger buffer than an in-place
  repack has) and the fused single-token path.
- On this box (30 GB of host RAM, two cards without peer-to-peer access) mx-llama.cpp needs
  `-DGGML_CUDA_NO_PEER_COPY=ON`, cannot run 2 x 200K with the drafter, and reserves about 23 GB of host RAM for one
  200K slot. Its 200K numbers were taken with `--cache-ram 0 --ctx-checkpoints 6`. On hosts with more RAM, or cards
  with peer access, its results may differ.
- Method and raw numbers: [mi50/docs/optimization-log.md](mi50/docs/optimization-log.md).

### Branches

| Branch | Contents |
|---|---|
| `main` | first published state: tensor split, prefill table, aligned reads + docs |
| **`dev`** | `main` + the verify kernel (**+9-11% generation**), the two-user kernel (**two users: +28-34% total**) and the two-fan cooling |
| **`dev_v2`** | `dev` + the Q8_0 weight repack (**prompt processing +18-25%**), probabilistic draft sampling, the 64-row tiles (**generation +17-22%, two users +45%**) and the merged recurrent-layer kernels (**4.5% less time per drafter round**): the current fastest build, with the full test results on this page |

Each step was developed on its own `opt/<topic>` branch (`opt/a3-upstream-sync`, `opt/a2-mmvq-tune`,
`opt/k1-verify-kernel_v4`, `opt/m1-two-user-batch_v6`). Those branches were folded into `main` and `dev` and are no
longer published; the log still refers to them by name.

## Tested environment

Everything needed to reproduce the results by hand, without the `mi50/` scripts.

**Hardware**

| Part | Tested with | Notes |
|---|---|---|
| GPUs | 2x AMD Instinct MI50 32 GB (gfx906) | two different vBIOS versions; power cap 225 W each |
| PCIe | 4.0 x8 / x8, both on CPU lanes | |
| Board / BIOS | Gigabyte X570 (AM4) | **Above 4G Decoding on, CSM off**, Re-Size BAR off |
| CPU / RAM | AMD Ryzen 9 (12 cores, Zen 2), 32 GB | |
| Display | separate UEFI (GOP) card | needed so the board POSTs with CSM off (no iGPU) |

**Software**

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 LTS |
| Kernel | 7.0 (HWE) |
| Kernel parameters | `amdgpu.rebar=0 amdgpu.runpm=0` (+ `processor.max_cstate=1` only for an idle-freeze fix) |
| GPU driver | in-kernel `amdgpu` (no amdgpu-dkms) |
| ROCm | 7.1.1 (`rocm 7.1.1.70101-38~24.04`) from `repo.radeon.com/rocm/apt/7.1.1` + `amdgpu/30.20.1` repos |
| HIP / rocBLAS / hipBLAS | 7.1.52802 / 5.1.1 / 3.1.0 |
| Compiler | ROCm clang 20.0.0git (roc-7.1.1), gcc 13.3.0, cmake 3.28.3 |
| llama.cpp source | this repo = milpster/gfx906-llama-cpp `1373e889` + the changes under [What this repo adds](#what-this-repo-adds) |

**Models** (exact files, sha256 in [mi50/models.sha256](mi50/models.sha256))

| File | Hugging Face repo @ revision |
|---|---|
| `Qwen3.8-27B-Q8_0.gguf` + `mmproj-Qwen3.8-27B-Q8_0.gguf` | `ggml-org/Qwen3.8-27B-GGUF` @ `0669b98607d4` |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` (drafter) | `z-lab/Qwen3.8-27B-DFlash2-GGUF` @ `2d9571f8ce46` |

**Build** (cmake options)

```
-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906
-DCMAKE_HIP_COMPILER=/opt/rocm-7.1.1/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-7.1.1
-DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_VULKAN=OFF -DCMAKE_BUILD_TYPE=Release
-DGGML_CUDA_VEGA_TUNE=ON -DGGML_CUDA_VEGA_TUNE_FATTN=ON -DGGML_CUDA_VEGA_TUNE_MMQ=OFF
-DGGML_CUDA_VEGA_TUNE_TOPK=ON -DGGML_CUDA_VEGA_TUNE_GRAPHS=ON
-DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_GRAPHS=ON
-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
```

**Run**

| Setting | Value |
|---|---|
| Environment | `HSA_OVERRIDE_GFX_VERSION=9.0.6 HIP_VISIBLE_DEVICES=0,1 HSA_XNACK=0 LLAMA_DFLASH_MIRROR_OUTPUT=1 GGML_CUDA_FATTN_PATH=force_convert GGML_CUDA_CUBLAS_COMPUTE_TYPE=f16 GPU_SINGLE_ALLOC_PERCENT=100 GPU_MAX_ALLOC_PERCENT=100 HSA_ENABLE_SDMA=1 HIP_GRAPH=1` |
| Split | `--device ROCm0,ROCm1 -sm tensor -mg 0 --pipeline-parallel off` |
| Drafter | `-md Qwen3.8-27B-DFlash2-Q8_0.gguf --spec-type draft-dflash --spec-draft-n-max 4 --spec-draft-override-tensor .*=ROCm0 --spec-draft-device ROCm0 -ngld 99` |
| Context | `--parallel 2 -c 409600` (2 x 204,800), f16 KV cache |
| Batching | `-fa on -ngl 999 -b 2048 -ub 384 --ctx-checkpoints 6 --cache-ram 4096` (the last two limit host RAM, see [server-flags.md](mi50/docs/server-flags.md#host-memory-system-ram-not-vram)) |
| Loading | `--load-mode none` (this fork has no `--no-mmap`) |
| Model / sampling | `--jinja --reasoning on --reasoning-budget 8192 --chat-template-kwargs '{"reasoning_effort":"medium"}' --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0` |

The full command is in [mi50/run-server.sh](mi50/run-server.sh); every flag is explained in
[mi50/docs/server-flags.md](mi50/docs/server-flags.md).

## Credit

This is not original llama.cpp work. Almost all of the code comes from these projects:

- **[milpster/gfx906-llama-cpp](https://github.com/milpster/gfx906-llama-cpp)**: the gfx906 (Radeon VII / MI50 / MI60)
  fork with wave64 kernel tuning, DFlash2 speculative decoding and the drafter output-head mirror. This repo is a
  snapshot of it at commit
  [`1373e889`](https://github.com/milpster/gfx906-llama-cpp/commit/1373e889a4d5c69f453fe82c96332585f3d2b960).
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)**, which milpster's fork is built on.
- **[mxxm-t/mx-llama.cpp](https://github.com/mxxm-t/mx-llama.cpp)**: the Q8_0 weight repack layout and its mat-vec and
  tiled kernels (`ggml/src/ggml-cuda/rp-common.cuh`, `rp-kernels.cuh`; the Q8_0 path there was contributed by
  DENEB1312). MIT licensed. Used on the `dev_v2` branch.
- **[rayakame/llama.cpp-gfx906](https://github.com/rayakame/llama.cpp-gfx906)**: the idea of merging the small kernels of the recurrent layers (2026-12-02), and the 64-row tile layout for Q8_0
  weights and its mat-vec and GEMM kernels (`ggml/src/ggml-cuda/mmvq-q8-tiles.cu`, from its v0.8.0). MIT licensed.

All are MIT licensed. The [LICENSE](LICENSE), [AUTHORS](AUTHORS) and [licenses/](licenses/) are kept unchanged.

## What this repo adds

- **Source changes** (all measured):
  - **Upstream GCN prefill table** (`ggml/src/ggml-cuda/mmq-config-gcn.cuh` from ggml-org/llama.cpp#30021), used via
    `-DGGML_CUDA_VEGA_TUNE_MMQ=OFF` (prefill +8.5-10%).
  - **Aligned Q8_0 weight reads** in `ggml/src/ggml-cuda/vecdotq.cuh` / `mmvq.cu` (generation +5% without drafter,
    bit-identical), plus mat-vec tuning knobs at the top of `mmvq.cu`.
  - **Verify kernel and two-user kernel** in `ggml/src/ggml-cuda/mmvq.cu` (LDS-staged Q8_0 mat-vec for 5-8 token
    passes; 9-14 token passes as two launches of it): one user +9-11%, two users at once +28-34%.
  - **In-place Q8_0 weight repack** (`ggml/src/ggml-cuda/rp.cu`, written for this fork; the layout and the kernels in
    `rp-common.cuh` / `rp-kernels.cuh` come from mx-llama.cpp): prompt processing +18-25%. With the repack on, 2-16
    token passes run mx-llama.cpp's mat-vec kernel in place of the verify and two-user kernels above, which stay
    as the path for `GGML_CUDA_Q8_REPACK=0`.
  - **Q8_0 weights in 64-row tiles** (`ggml/src/ggml-cuda/mmvq-q8-tiles.cu` from rayakame/llama.cpp-gfx906, fed from
    the repack step in `rp.cu`): generation with the drafter +17-22%, two users +45%, prompt processing +10%. With the
    tiles on they replace the two-plane layout; `GGML_CUDA_Q8_T64=0` goes back to it.
  - **Merged kernels for the small steps of the recurrent layers** (`ggml/src/ggml-cuda/gdn-fuse.cu`, written for this
    fork) and one quantization per mat-vec input on the tiles: 4.5% less time per drafter round, +11% generation
    without a drafter.
- **One fix** in `src/llama-context.cpp`: the DFlash2 drafter's output-head mirror verified its copy with
  partial reads, which tensor-split buffers don't support, so `-sm tensor` with a drafter aborted at startup. It now
  verifies with one full read. Also available as [mi50/mirror-verify-tensor-split.patch](mi50/mirror-verify-tensor-split.patch).
- **[mi50/](mi50/)**: OS and ROCm setup, build script, pinned model downloads, the tested server settings, a systemd
  unit, benchmark and quality tools, and docs.

## What was left out

To keep the repo small, only what's needed to build and run the server on MI50s is included (~56 MB, no history):

- milpster's own test scripts, journals, experiment patches, chat templates and results files;
- upstream's tests and test vocab files, examples, docs, Python converters (`convert_*.py`, `gguf-py`), CI and
  packaging files.

Get any of those from milpster's fork or upstream llama.cpp. To convert models yourself, use upstream llama.cpp's tools.
