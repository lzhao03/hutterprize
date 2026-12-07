# Byte Transformer prediction experiments

This directory contains independent byte-level full-attention Transformer experiments inspired by the full-distribution input idea in Vladimir Ivanov's [fx2-cmix transformer writeup](https://github.com/astOwOlfo/fx2-cmix-transformer-v1/blob/main/writeup.md). It is not a reproduction of fx2-cmix-T, PPMd, cmix, Kimi linear attention, the leaderboard submission, or their weights/training recipe.

The original plain and `--variant ppm` experiments use the following setup.

- The model here uses ordinary causal full self-attention through the repository's pre-norm SDPA/GELU `Block`; it does not use Kimi Delta Attention or sliding-window/linear attention.
- Bytes are raw unsigned byte tokens. The PPM variant adds transformed quantized PPM features as input evidence; it does not transform the corpus bytes or use retokenized text.
- The feature source is the repository's interpolated Witten-Bell PPM orders 0-4, not full PPMd.
- The PPM distribution is never added directly to output logits. It is only projected and added to the input representation.
- These are prediction-only in-sample experiments. There is no entropy coder, compressed archive, codec verification, weight quantization, or Hutter Prize claim.

## Width-256 loop with PPMd and context matches

`loop_ppmd_match` trains the shared RoPE loop on the final 100 MB of raw enwik9 and scores the preceding 10 MB. Each target receives the cmix-neif PPMd distribution and the best context match's byte and length bucket, all computed from earlier bytes. The adapter maps the cached 208-symbol alphabet back to the loop's 256 raw output classes, floors missing or rounded-zero probabilities at 1e-9, and normalizes each row. Classical history starts independently on each split and continues across the 1,024-byte neural windows.

The loop projects the centered log probabilities into its input, looks up embeddings for the match byte and length, and learns a scalar at each position to add the log prior to the output logits. The four new matrices start at zero. Passing a byte-only parent checkpoint copies its weights and starts a fresh cautious ANVIL optimizer at the parent's final learning rate. Omit `--parent-run` to train from scratch with the original exponential schedule.

```sh
modal run scripts/modal_experiments.py::loop_ppmd_match --run-name loop-ppmd-match-100mb --epochs 2 --parent-run attn-loop5-100mb-cautious-20261204T183636Z
```

Use `--smoke --epochs 1` for 131,073 bytes per split. Training and evaluation reuse the prepared Modal feature cache. Arithmetic decoding would require the decoder to reproduce the same PPMd and match state from previously decoded bytes.

For the parameter-count comparison with cmix-neif-2.0, use `--ffn-width 3912 --epochs 1 --prefetch 4 --fuse-adapter-updates`. The loop retains four stored blocks and residual width 256. The full model has 9,286,944 parameters including the feature adapters. Add `--pilot-1mb` to time one epoch on the first 1,000,000 bytes of the usual training slice. The pilot and full run start independently. Both time training after compilation and optimizer warmup, with weights and optimizer state restored before the first measured update.

Use `--layers 6 --ffn-width 1024` to keep the original MLP width and repeat the four middle blocks. The model has six stored blocks and visits them in the order `1, 2, 3, 4, 5, 2, 3, 4, 5, 6` on each forward pass.
Add `--loop-middle-pairs` to repeat each adjacent pair before moving to the next one, giving `1, 2, 3, 2, 3, 4, 5, 4, 5, 6` with the same weights and ten visits.

Use `--prefetch 4` to stage up to four batches of compact PPMd and match inputs ahead of training. At batch 16 and context 1,024, the four slots hold 26.1 MiB in GPU memory and 26.1 MiB in pinned host memory. The default depth of zero loads each batch on demand. Evaluation uses the sequential loader.

Add `--fuse-adapter-updates` to the Modal training command to update the PPMd gate and both match embeddings together. A Triton kernel updates the momentum buffers of all three matrices, a CUDA graph replays their individual ANVIL spectral operations, and a second Triton kernel applies cautious decay and updates the weights.

The following one-epoch comparison trains the fused loop twice on the same L40S. The second model groups its six layer visits into three pairs. Learned queries mix the embedding, completed block outputs, and current partial block across depth at each byte position. Repeated visits share the same queries. Both checkpoints are scored on the training and held-out splits, and the second checkpoint gets an additional held-out pass with uniform depth weights. [Inkling 2 reference implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py#L803-L825)

```sh
modal run scripts/modal_profile_loop_features.py::measure_fused_epoch --run-name loop-block-attention-residuals-100mb --block-attention-residuals
```

Use `--qk-l2-norm` on the same entry point to compare three standard-residual loops from matching initial weights. The baseline uses the usual scaled dot product on projected queries and keys. The Inkling-style variant learns a per-channel query gain and caps the L2 norm of each query and key before RoPE. A cap of 16 on our 64-dimensional heads preserves the maximum RMS of 2 from Inkling 2 Small’s 128-dimensional heads. The unit-length variant normalizes each query and key and multiplies their cosine by 8 before softmax. Both variants use the original value projections. [Inkling 2 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py#L124-L176) · [Released configuration](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8/blob/main/config.json)

## ANVIL II strict matrix-only optimizer

`--optimizer anvil2-only` uses the portable PyTorch ANVIL II optimizer-rule port in `anvil2.py`. The algorithmic reference is the pinned upstream [modded-nanogpt `train_gpt.py`](https://github.com/KellerJordan/modded-nanogpt/blob/4f5270e5753b432a10d012bef3b2c4ca2d933707/train_gpt.py) (ANVIL map/cascade, rail equalizer, and rail schedule); upstream is MIT licensed, copyright Keller Jordan 2024, and attribution is retained in `anvil2.py`. This is not a port of the CUDA implementation, distributed sharding, CUDA graphs, per-bank learning-rate multipliers, complete speedrun recipe, or any weight averaging/EMA.

Settled local adaptation recorded for reproducibility:

- strict matrix-only grouping identical to the local Muon-only experiment: every unique 2D matrix, including both embeddings with the tied token/output embedding once, is trained; all non-2D gains/biases are frozen at initialization;
- zero-based fast-rail warmup over 240 steps, engagement at local step 514, and cooldown during the final 50 local steps;
- flat nominal LR 3e-4 by default; the four-layer `--lr-schedule exp` replay uses 1e-3 to 5e-5;
- neural update scale `0.2 * sqrt(max(shape))`;
- cautious/sign-gated weight decay using the local eta-squared rule `shrink = lr * 0.01 * (lr / 3e-4)` for new runs. This is not upstream ANVIL. It matches the historical linear decay magnitude at the fixed 3e-4 reference LR, while half the LR gives one-quarter the shrinkage; historical run metadata is not rewritten;
- FP32 weights and optimizer state, BF16 spectral-map intermediates;
- same-shaped matrices may be batched together to reduce MPS kernel launches, without changing the mathematical rule;
- no Adam/SGD fallback and no special per-bank multipliers.

By default, each weight decays only when `weight * slow_gradient >= 0`. The
four-layer 0.8367 bpb run used this default. For an update-aligned comparison,
pass `--cautious-decay` with `--optimizer anvil2-only`. This **replaces** the
gate with `weight * update > 0`, where `update` is the final direction ANVIL
subtracts. A zero or opposing update gets no shrinkage. The coefficient,
LR-squared scaling and optimization of matrices only are unchanged.

**Decay policy for the loop experiments.** Keep η² decay enabled for every matrix that ANVIL trains, including the tied embedding/output weights, the PPMd and match adapters, and the block attention residual queries. Biases and normalization gains are frozen by the matrix-only optimizer. The cautious gate still decides which individual weights shrink on each step.

Use the radial ratio to interpret weight norms. The AdamC equilibrium derivation assumes a small signed radial contribution. On our 10-epoch byte-only loop with cautious ANVIL, the cumulative outward radial contribution was between 22.5 and 27.2 times the update-energy term. Beam also applied its squared decay schedule across its regularized parameters. [Historical measurements](../../runs/byte_transformer/matrix-statistics-overview/anvil-10epoch-radial-bounds.json) · [Beam training settings, p. 8](https://reflection.ai/documents/beam-model-tech-report.pdf#page=8) · [Equilibrium derivation, pp. 148–149](https://reflection.ai/documents/beam-model-tech-report.pdf#page=148)

On the 100 MB PPMd+match loop, one sampled update per 32 gave a pooled outward radial contribution of 27.6 times the update energy. Tracking every step added 6.0 ms (+45%) on an L40S. Sampling once per 32 had no detectable overhead in six paired timing rounds. In the block-residual variant, a depth-query norm jumped from 0.24 to 3,671 between sampled steps 145 and 178. This makes its full-epoch radial estimate unreliable. [Per-matrix measurements](../../runs/byte_transformer/loop-radial-100mb-20261205a/matrix-ratios.json) · [Timing data](../../runs/byte_transformer/loop-radial-100mb-20261205a/radial.json)

Reproducible three-epoch command:

```sh
.venv/bin/python -u -m experiments.byte_transformer.train \
  --variant plain \
  --optimizer anvil2-only \
  --epochs 3 \
  --offset 990000000 \
  --bytes 10000000 \
  --context 1024 \
  --batch-size 1 \
  --eval-every 200 \
  --probe-blocks 64 \
  --train-log-every 10 \
  --output-dir runs/byte_transformer/plain-anvil2-only-10mb-ctx1024-3epochs
```

## Inkling-style dynamic causal K/V taps

`--variant inkling-kv` is an isolated mechanism ablation inspired by `Inkling2DynamicShortConvolution` in Hugging Face Transformers ([`modeling_inkling2.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py)); the official Inkling2 Small configuration uses kernel size 4. It is not the complete Inkling2 architecture, not a raw embedding Hadamard product, and not a Walsh-Hadamard transform.

Every local attention layer remains full causal attention. After the ordinary QKV projection and before causal SDPA, keys and values are independently passed through separate four-tap dynamic causal mixers; queries are untouched. For raw head tensor `z` at time `t`, tap lag `i`, static per-channel coefficient `s[i]`, and dynamic gate `w[t,i]` projected from the same normalized attention-branch input used for QKV, the implemented equation is:

```text
out[t] = (z[t] + sum_i z[t-i] * (s[i] + w[t,i])) / sqrt(2*K+1)
```

with `K=4`. Positions before the row start are zero/unavailable, never wrapped and never allowed to cross the independent row's zero-BOS causal boundary. Static coefficients are trainable matrices initialized to zero; dynamic gate projections use normal `nn.Linear` initialization. The modules are attached only after all vanilla model initialization, so shared parameter initialization and state-dict names match the plain model exactly. The strict ANVIL matrix-only optimizer therefore includes the new 2D static/gate matrices while still freezing all non-2D parameters. The full context-1024 variant adds 61,440 parameters for 5,128,192 total.

## RoPE position encoding

`--variant rope` replaces the learned absolute position table with rotary position encoding. It does not augment or optimize a position table: the historical table initialization draw is performed only to preserve downstream RNG compatibility, then the table is discarded. Rows reset at zero BOS/context position 0. Q and K in every layer are rotated in adjacent pairs using theta 10000 and FP32-constructed sin/cos tables; V is not rotated. This is a local full-attention RoPE ablation, not Inkling/PPM or a different attention recipe.

## Unlooped quadratic/KDA timing pilot

`ByteTransformer(layers=4, position_encoding="rope", mixer="qkda")` applies
four distinct blocks once each: quadratic, KDA, quadratic, KDA. Only the
quadratic blocks use RoPE. The KDA blocks use unit-length SiLU queries/keys,
a bounded per-key-channel log forget gate, a single delta strength per head,
and RMS-normalized, output-gated reads. For decayed state `D`, the update is
`S = D + beta * outer(k, v - k @ D)`. Tying the erase/write coefficients in
the portable chunkwise solver implements this KDA recurrence; the independent
erase/write gates of the older GDN-2 blocks are not used. This is a local
KDA block design, not a pretrained Kimi layer or an optimized FLA kernel.

The `qkda_one_epoch` Modal function times exactly 611 ANVIL updates over the
last 10,000,000 raw bytes, batch 16, context 1024, with the first epoch of
the winning 40-epoch exponential LR and momentum schedule. The worker uses
eager CUDA BF16 with FP32 recurrent math. It reports setup, training, a
synchronized steady-state step rate, and separate full-slice evaluation.
Its 40-epoch estimate is training only, not a longer run or a quality forecast.
The previous all-quadratic baseline was compiled, so a timing difference
between them is not solely an architectural effect.

Pass `--bf16-compiled` to `qkda_one_epoch` for BF16 KDA chunk matmuls and
stored recurrent intermediates; log-decay prefix and normalizations stay FP32.
Inductor compiles the 610 full training batches; the six-row tail and FP32
evaluation are eager. Block triangular substitution avoids the large
alternating intermediate terms of a direct nilpotent BF16 expansion.
`first_update_seconds` includes lazy forward/backward compilation, not just
compiler time. The flag changes precision and compilation together.

`parallel_attention_pilot` submits two independent one-epoch L40S jobs under
the same protocol, from seed 42 (not from already-trained checkpoints). One
trains Q/KDA/Q/KDA with FLA `chunk_kda` from `fla-core==0.4.2`, using the
existing gates and scale, BF16 Q/K/V and scalar-per-head beta. Before training,
the worker checks output and all five input gradients against an explicit FP32
recurrence. A failed check aborts that arm; there is no portable training
fallback. Inductor compiles around the external Triton kernels. The other
trains the original four quadratic blocks in order `1,2,3,2,3,4`; middle
weights are reused, not cloned. Both use the same full-slice FP32 evaluation
as their controls. Setup includes the FLA preflight; first-update time may
still include compilation/autotuning. Compare warm timings separately.

`parallel_attention_extended` starts the same two arms from seed 42, with
10 **total** epochs for the naive quadratic loop and 20 for specialized KDA.
The one-epoch pilots did not save ANVIL's optimizer state. Both extended runs
reshuffle once per epoch from the same seeded RNG stream as the plain control
and retain its 24,440-update schedule. Full-slice FP32 bpb is recorded after
epoch 1 and every fifth epoch. `epochs.jsonl` stores training time separately
from evaluation, the global step/LR, and a digest of each epoch's row order.
The final model and optimizer/RNG states are saved separately.

To collect tensor statistics on every update of a fresh 10-epoch loop run:

```sh
modal run scripts/modal_experiments.py::attention_pilot_worker \
  --run-name loop10-with-stats --arm loop-quadratic --epochs 10 --stats-every 1
```

`tensor_stats.jsonl` contains one record per sampled update with the batch loss,
learning rate, global pre-clip gradient norm and clip scale. Each named trainable
tensor records the distribution of its pre-update weights, unclipped gradients,
and actual changes after ANVIL, plus the update-to-weight L2 ratio. Gradients for
the reused middle blocks include both applications. A larger `--stats-every`
samples less often and still captures the first and last updates. The default
`0` disables logging. Training timings for instrumented runs include the cost of
collecting and writing the stats.

Add `--cautious-decay` to use the final ANVIL update direction for the weight
decay gate. The run summary and optimizer checkpoint record the selected gate.

Pass `--probe-windows 64` on a fresh quadratic-loop run to measure individual
training windows at initialization and after each epoch. The probe draws fixed
complete rows using a separate seed and computes exact FP32 gradients of each
window's mean next-byte loss. `window_gradients.jsonl` contains the loss,
gradient norms, and gradient cosines to initialization and the previous epoch.
The worker reports probe time separately from training and full-slice scoring.

`resume_loop40` continues the verified epoch-10 loop checkpoint in a **new**
directory. It restores ANVIL with its original 24,440-update horizon and the
PCG64 state for the next epoch's permutation, and trains steps 6,111 through
24,440. The curve includes the original first ten rows; `segment_train_seconds`
and `segment_updates` describe only the continuation. No KDA run is started
by this command.

## RoPE-GDN2 mixer

`--variant rope-gdn2` replaces all six causal softmax attention mixers with a locally specified Gated DeltaNet-2-style chunkwise recurrence. It is a reference-rule ablation against full softmax attention, not KDA, not an upstream pretrained model, and not an optimized kernel. Q/K use RoPE; V is unrotated. Each block adds one bias-free `width -> 4*width` gate projection (decay, erase, write, output gate), initialized after all shared baseline weights. Short convolution and architecture-size matching are omitted. The portable FP32 chunkwise implementation uses zero initial state per row/layer and no per-token GPU recurrence; CPU recurrence is validation-only. Full width-256/context-1024 parameter count is 6,377,472.

## Commands

Run the plain control first:

```sh
.venv/bin/python -u -m experiments.byte_transformer.train \
  --variant plain \
  --output-dir runs/byte_transformer/plain-10mb-ctx1024
```

Then run the PPM-input variant:

```sh
.venv/bin/python -u -m experiments.byte_transformer.train \
  --variant ppm \
  --output-dir runs/byte_transformer/ppm-10mb-ctx1024
```

Defaults select `[990000000,1000000000)` from enwik9, context 1024, batch size 1, two shuffled epochs, 200-step diagnostic cadence, and 64 probe rows. Every byte is targeted exactly twice. The final partial row has 640 valid bytes and 384 right-padding positions; padding is excluded from loss, metrics, effective targets, and saved probabilities.

The plain variant neither computes nor loads PPM features. For the PPM variant, features are quantized unsigned byte surprisals for all 256 possible next bytes. They are generated in one continuous causal left-to-right pass reset once at the start of the selected slice: the prediction for byte `t` uses only bytes before `t`, never byte `t` or later bytes. Copy-table evidence is not fed to the model.

The default optimizer is AdamW. `--optimizer muon-only` is a strict Muon-only ablation: every unique two-dimensional parameter matrix, including both embedding matrices and the tied token/output embedding once, is optimized by `torch.optim.Muon(lr=3e-4, adjust_lr_fn="match_rms_adamw", weight_decay=0.01)`; every non-two-dimensional parameter, including LayerNorm gains/biases and linear biases, has gradients disabled and remains frozen at its initialized value. This deliberately differs from record-style mixed Muon recipes that use AdamW or another optimizer for embeddings, scalars, and gains; no fallback optimizer is used here.

Example:

```sh
.venv/bin/python -u -m experiments.byte_transformer.train \
  --variant plain \
  --optimizer muon-only \
  --output-dir runs/byte_transformer/plain-muon-only-10mb-ctx1024
```

The bulk generator is a local C++ helper validated against the direct Python `PPMPredictor` on random and repetitive inputs. The raw causal cache is `N * 256` bytes (about 2.56 GB for 10 MB) under `runs/byte_transformer/cache/`, keyed by the selected data SHA-256, PPM order/cap, and quantizer version. Partial-row feature padding is uniform `q=64`, corresponding to probability `1/256`, and is masked out of metrics.

Each run writes checkpoints, diagnostics, natural-order true-label probabilities, `summary.json`, and `mixer.json`. The `hnet` key inside raw mixer totals is only the mixture implementation's neural-expert field; here it means ByteTransformer, not an H-Net.

Local training still completes the mixer inline by default. With `--defer-mixer`,
training stops after the probability export and `training.json`; finish separately
with `.venv/bin/python -m experiments.byte_transformer.finalize_mixer RUN_DIR`.
Modal training uses this handoff automatically so PPM/copy scoring is not billed
as L40S work. See the [Modal runner](../../scripts/README.md#cpu-mixer-handoff).

Local Trackio monitoring is enabled by default in project `hutter-hnet`; pass `--no-trackio` to disable it. A localhost dashboard can be run as documented in `experiments/hnet/MEMORIZE.md`. When enabled, `train/batch_bits_per_byte` is logged at step 1 and every `--train-log-every` steps (default 10; 0 disables it). That raw pre-update single-batch loss varies with the sampled row. The probe curve evaluates a fixed sample of training rows, not held-out data; the full curve scores the entire training slice. At diagnostic steps the raw batch value is merged into the same Trackio row rather than duplicated.
