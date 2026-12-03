# Byte Transformer prediction experiments

This directory contains independent byte-level full-attention Transformer experiments inspired by the full-distribution input idea in Vladimir Ivanov's [fx2-cmix transformer writeup](https://github.com/astOwOlfo/fx2-cmix-transformer-v1/blob/main/writeup.md). It is not a reproduction of fx2-cmix-T, PPMd, cmix, Kimi linear attention, the leaderboard submission, or their weights/training recipe.

Important distinctions:

- The model here uses ordinary causal full self-attention through the repository's pre-norm SDPA/GELU `Block`; it does not use Kimi Delta Attention or sliding-window/linear attention.
- Bytes are raw unsigned byte tokens. The PPM variant adds transformed quantized PPM features as input evidence; it does not transform the corpus bytes or use retokenized text.
- The feature source is the repository's interpolated Witten-Bell PPM orders 0-4, not full PPMd.
- The PPM distribution is never added directly to output logits. It is only projected and added to the input representation.
- These are prediction-only in-sample experiments. There is no entropy coder, compressed archive, codec verification, weight quantization, or Hutter Prize claim.

## ANVIL II strict matrix-only optimizer

`--optimizer anvil2-only` uses the portable PyTorch ANVIL II optimizer-rule port in `anvil2.py`. The algorithmic reference is the pinned upstream [modded-nanogpt `train_gpt.py`](https://github.com/KellerJordan/modded-nanogpt/blob/4f5270e5753b432a10d012bef3b2c4ca2d933707/train_gpt.py) (ANVIL map/cascade, rail equalizer, and rail schedule); upstream is MIT licensed, copyright Keller Jordan 2024, and attribution is retained in `anvil2.py`. This is not a port of the CUDA implementation, distributed sharding, CUDA graphs, per-bank learning-rate multipliers, complete speedrun recipe, or any weight averaging/EMA.

Settled local adaptation recorded for reproducibility:

- strict matrix-only grouping identical to the local Muon-only experiment: every unique 2D matrix, including both embeddings with the tied token/output embedding once, is trained; all non-2D gains/biases are frozen at initialization;
- zero-based fast-rail warmup over 240 steps, engagement at local step 514, and cooldown during the final 50 local steps;
- flat nominal LR 3e-4;
- neural update scale `0.2 * sqrt(max(shape))`;
- cautious/sign-gated weight decay using the local eta-squared rule `shrink = lr * 0.01 * (lr / 3e-4)` for new runs. This is not upstream ANVIL. It matches the historical linear decay magnitude at the fixed 3e-4 reference LR, while half the LR gives one-quarter the shrinkage; historical run metadata is not rewritten;
- FP32 weights and optimizer state, BF16 spectral-map intermediates;
- same-shaped matrices may be batched together to reduce MPS kernel launches, without changing the mathematical rule;
- no Adam/SGD fallback and no special per-bank multipliers.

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

Local Trackio monitoring is enabled by default in project `hutter-hnet`; pass `--no-trackio` to disable it. A localhost dashboard can be run as documented in `experiments/hnet/MEMORIZE.md`. When enabled, `train/batch_bits_per_byte` is logged at step 1 and every `--train-log-every` steps (default 10; 0 disables it). That raw pre-update single-batch loss varies with the sampled row. The probe curve evaluates a fixed sample of training rows, not held-out data; the full curve scores the entire training slice. At diagnostic steps the raw batch value is merged into the same Trackio row rather than duplicated.
