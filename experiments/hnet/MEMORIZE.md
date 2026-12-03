# H-Net in-sample prediction and standalone verification

This experiment uses a deliberately small enwik9 byte slice, `[200000000, 200004096)` by default. The byte count must be a positive multiple of 64. It is an intentional in-sample/offline-training measurement: the model is optimized on the same bytes later evaluated or coded. It is not out-of-sample compression, not a general enwik9 compression result, and not a Hutter Prize claim.

The workflow is split into two independent commands:

1. `memorize.py` — prediction/training only. It does not import or use the codec, cache, gzip, or subprocesses and performs no codec-dependent work.
2. `verify.py` — CPU-only encoding and standalone decode verification of a saved run. It does no training, creates no optimizer, does not read enwik9, and does not require a GPU.

## 1. Prediction training

Run:

```sh
.venv/bin/python -m experiments.hnet.memorize \
  --steps 2000 \
  --output-dir runs/hnet/predict-split-demo
```

The output directory must be fresh. If `--output-dir` is omitted, a fresh `runs/hnet/predict-<datetime-with-microseconds>` path is chosen and printed at startup. CLI knobs are `--offset`, `--bytes`, `--steps`/`--epochs`, `--eval-every`, `--probe-blocks`, and `--output-dir`.

The prediction command:

1. Reads only the requested enwik9 slice and rejects a short read.
2. Seeds torch and the sampling RNG with 42.
3. Arranges bytes as rows of 64 targets with a known zero BOS prepended.
4. Samples random row indices with replacement in batches of 16; it does not use absolute block IDs, retrieval, or an external predictor.
5. In the original random-step mode, evaluates the full slice in batches of at most 16 at steps 0, 1, each `--eval-every` multiple, and the final step.
6. Writes exactly `diagnostics.csv`, `diagnostics.png`, `step0.pt`, `trained.pt`, `original.bin`, and `summary.json`.

Training elapsed time is accumulated only around optimization steps and synchronized before measurement on MPS/CUDA. For the default random-step schedule, reported throughput is `steps * 16 * 64 / elapsed_s` effective processed target bytes per second. Diagnostic evaluation time is not included in that accumulator.

`estimated_bits_per_byte` is the final in-sample cross-entropy estimate. It is a prediction metric, not a compressed stream size and not a verified compression claim.

### Epoch schedule and probe evaluation

`--steps` and `--epochs` are mutually exclusive; omitting both selects the original default of 2000 random steps. `--context` and `--batch-size` default to 64 and 16. Epoch mode visits every row exactly once per epoch in a seeded permutation, including one partial final batch when the row count is not divisible by the batch size. It runs `epochs * ceil(rows / batch_size)` optimization steps, so effective targets are exactly `epochs * bytes` with no duplicated rows to fill a partial batch. If the final data row is shorter than the context, its right-padding target is `-100`; padding is excluded from cross-entropy, routing ratios, accuracy, boundary counts, and effective-target accounting while the row's real bytes remain trained and evaluated.

Example:

```sh
.venv/bin/python -u -m experiments.hnet.memorize \
  --offset 990000000 \
  --bytes 10000000 \
  --epochs 2 \
  --eval-every 200 \
  --probe-blocks 1024 \
  --output-dir runs/hnet/predict-10mb-2epochs
```

With `--probe-blocks N`, up to `N` fixed rows are sampled without replacement by the independent seed-123 RNG and preloaded. In epoch/probe mode the step-0, epoch-boundary, and final diagnostics evaluate the full slice; other diagnostic steps evaluate only the probe rows. Evaluation batches contain at most 64 rows in the original context-64 mode. `diagnostics.csv` labels each row with `scope` (`full` or `probe`) and `evaluated_bytes`; bits/byte, accuracy, and bytes/chunk use that row's actual evaluated byte count. `diagnostics.png` uses distinct full/probe markers. The final diagnostic is always full-slice, so summary `estimated_bits_per_byte` and `top1_accuracy` are full-slice in-sample metrics.

Long-context prediction-only example:

```sh
.venv/bin/python -u -m experiments.hnet.memorize \
  --offset 990000000 \
  --bytes 10000000 \
  --context 1024 \
  --batch-size 1 \
  --smoothing scan \
  --epochs 2 \
  --eval-every 200 \
  --probe-blocks 64 \
  --save-probs \
  --output-dir runs/hnet/predict-10mb-ctx1024-2epochs
```

`--smoothing scan` assigns the parallel prefix-scan implementation only to that experiment instance. It is mathematically equivalent to the default sequential loop, though floating-point reduction order can differ. The scan selection is stored as checkpoint metadata outside the model config and in `summary.json`; it is not a model architecture or codec format change. This remains prediction-only, and the current standalone codec/verification path is limited to the original context-64 workflow.

With `--save-probs`, the final full evaluation additionally writes `hnet-probs.npy`. It contains one probability per original byte in natural row order, gathered from the same final logits used for diagnostics with zero BOS at the start of every row; padded positions are excluded and no extra inference pass is run. Evaluation uses at most `max(1, min(64, 4096 // context))` rows per batch.

### Strict matrix-only ANVIL II H-Net

`--optimizer anvil2-only` uses the shared portable ANVIL II implementation documented in `experiments/byte_transformer/README.md`. The grouping is strict and matrix-only: every unique 2D H-Net parameter matrix is enrolled exactly once, including both embeddings, all attention/feed-forward matrices, and router `q`/`k`; every non-2D LayerNorm gain/bias and linear bias is frozen at initialization. The objective remains exactly `ce + 0.03 * ratio`; there is no weight averaging, codec coupling, Adam/SGD fallback, per-bank multiplier, or recipe change. The strict ANVIL settings use flat nominal LR 3e-4, zero-based engagement step 514, 240-step rail warmup, 50-step terminal cooldown, FP32 weights/state, and BF16 spectral maps.


`--target-bytes N` selects the routing objective's average chunk-size encouragement. The ratio term is `N*r*s + N/(N-1)*(1-r)*(1-s)`, where `r` is the hard-boundary rate and `s` is mean soft boundary probability. It is an average encouragement, not a forced boundary constraint: achieved bytes/chunk can miss the target and should be reported as observed. The historical default is `N=4`; values must be greater than 1, and an explicitly supplied value may not exceed the context. `target_bytes` is training-only metadata stored outside the model config in checkpoints, summary, and Trackio.

Three-epoch long-context prediction-only command:

```sh
.venv/bin/python -u -m experiments.hnet.memorize \
  --optimizer anvil2-only \
  --offset 990000000 \
  --bytes 10000000 \
  --context 1024 \
  --batch-size 1 \
  --smoothing scan \
  --epochs 3 \
  --eval-every 200 \
  --probe-blocks 64 \
  --train-log-every 10 \
  --save-probs \
  --output-dir runs/hnet/hnet-anvil2-only-10mb-ctx1024-3epochs
```

When Trackio is enabled, `train/batch_bits_per_byte` is the raw pre-update classification CE only, not the combined routing objective. It is intentionally noisy because it is one sampled batch. Probe rows are a fixed subset, while full rows are sparse whole-slice diagnostics; do not interpret probe time-to-loss as full-slice time-to-loss. Batch metrics are merged into diagnostic Trackio rows when steps collide.


### Cosine-router decay comparison

`--router-decay fixed` and `--router-decay eta2` are AdamW-only cosine router Q/K experiments. Nonrouter parameters always use flat LR 3e-4 and weight decay 0.01. Router Q/K LR decreases linearly from 3e-4 to 3e-5 across the one-indexed optimizer updates. In `fixed`, router weight decay remains the reference 0.01; in `eta2`, weight decay is multiplied by the same LR factor. Because AdamW's per-step multiplicative shrink is `lr * weight_decay`, fixed shrink scales linearly with the LR factor while eta2 shrink scales with the factor squared. This controls applied shrink only through the optimizer; no extra manual shrink is used. Step-0 diagnostics report initial magnitudes and the coefficients planned for the first update; later diagnostic rows report coefficients used by that update. The historical default `--router-decay legacy` leaves the prior optimizer behavior unchanged.

### Local Trackio monitoring

Prediction runs use local Trackio monitoring by default (`--trackio`); pass `--no-trackio` to disable it. Metrics are written to the local `hutter-hnet` project at the same steps as the existing CSV/PNG diagnostics, using `full/` or `probe/` metric prefixes. No corpus bytes, model weights, or checkpoint contents are logged. If `TRACKIO_SPACE_ID` or `TRACKIO_SERVER_URL` is set, an enabled run refuses to start rather than risking cloud upload.

The Trackio CLI in the installed 0.46.x series does not expose a `--port` option, so set Gradio's port explicitly and bind localhost only:

```sh
GRADIO_SERVER_PORT=7860 .venv/bin/trackio show --project hutter-hnet --host 127.0.0.1
```

To import an existing completed run without recomputing predictions:

```sh
.venv/bin/python -m experiments.hnet.tracking runs/hnet/predict-10mb-ctx1024-2epochs
```

The replay reads only `summary.json` and `diagnostics.csv` and appends `-imported` to the run name.

## 2. Standalone encode/decode verification

After a prediction run, verify the trained checkpoint with:

```sh
.venv/bin/python -m experiments.hnet.verify \
  --run-dir runs/hnet/predict-split-demo \
  --compare-step0
```

`--run-dir` is required. It can name either a new prediction run or an older combined memorization run containing `trained.pt` and `original.bin`. By default the checkpoint is `RUN/trained.pt`; `--checkpoint` selects another checkpoint path relative to the current working directory or an absolute path. `--output-dir` defaults to `RUN/verification` and must not already exist.

Verification uses only the saved `original.bin`, selected CPU weights, and the standalone decoder. When the run summary records `bytes` or `original_sha256`, both are validated against `original.bin` when present. Empty or missing input bytes are rejected.

The encoder flags are:

```text
--encode-mode {prefix,onepass}   default: prefix
--encode-threads {1,2,4}         default: 1
--compare-step0                  optional step-0 baseline
--step0-cache PATH               default: runs/hnet/step0-cache
--seed-step0-from RUN            optional cache import source
```

The canonical reference is `--encode-mode prefix --encode-threads 1`, which dispatches to the single-threaded `codec.py` encoder. This is the conservative reference for any single-core/prize-oriented comparison. Multi-threaded or one-pass measurements are implementation-performance experiments and do not change the decoder format, model, bundle accounting, or the in-sample/offline-training caveat.

Verification stages the candidate in a temporary sibling directory, writes exactly this decoder bundle inside the stage:

```text
bundle/weights.pt
bundle/payload.bin
bundle/codec.py
bundle/model.py
```

It then runs `codec.py decode` in a fresh Python process from inside the bundle with `PYTHONPATH` removed and bytecode writing disabled. Only if the recovered bytes exactly equal `original.bin` does it write `summary.json` and atomically publish the staged directory as the requested output. A failed experimental encode leaves no published output, success summary, or leftover bundle.

A successful verification output contains the bundle, `recovered.bin`, `summary.json`, and optionally `payload-step0.bin` outside the bundle. The summary records byte equality, payload/bundle sizes, gzip size, hashes, encode mode/threads, encode/decode elapsed times, and optional step-0 cache fields.

## Stream and bundle cost interpretation

`payload.bin` is the complete coded stream: an 8-byte `HNR1` header containing the original byte count, the 32-bit little-endian final rANS state, and reversed renormalization bytes. Its bits/byte cost is `8 * payload_size / original_size`.

The decoder bundle size is the sum of the actual sizes of exactly `weights.pt`, `payload.bin`, `codec.py`, and `model.py`. The uncompressed model weights dominate this tiny prototype bundle. Encoder-only files, prediction diagnostics, original data, checkpoints outside `weights.pt`, and optional step-0 payloads are not part of the decoder bundle. A standard Python runtime and installed PyTorch are assumed and not counted; this limited prototype does not attempt to minimize or portably package those dependencies. The codec stores only the original byte length as stream metadata and reads no corpus during decode.

## Step-0 payload cache

Step-0 comparison in `verify.py` uses `--step0-cache` and optional `--seed-step0-from`; the prediction command has no cache interaction. Cache entries are single files named by a SHA256 key. The key is SHA256 over versioned canonical JSON covering the exact data bytes, model config, sorted state-dict names/dtypes/shapes/tensor-content hashes, the current `codec.py` and `model.py` hashes, torch version, machine, and platform. Each entry stores a raw 32-byte SHA256 digest followed by the payload; corrupt or truncated entries are refused rather than decoded.

The status meanings are:

- `encoded`: no cache entry existed and the step-0 payload was encoded normally.
- `imported`: no cache entry existed, but a seed run whose `original.bin`, config, state keys, dtypes, shapes, and tensor values matched exactly supplied its prior `payload-step0.bin`; that payload was decoded once against the current initial state before import.
- `hit`: the cache entry already existed, so both step-0 encoding and validation decoding were skipped.

The preserved warm 4K entry was originally bootstrapped from `runs/hnet/memory-4k` without re-encoding that baseline. It remains usable by new prediction runs because their data, initial weights, codec, model, torch version, and platform key inputs match.

## Encoder implementation variants

The `prefix` implementation replays one causal prefix per column. The `onepass` implementation evaluates full 64-byte rows in tiles and then emits only true symbols in the canonical column-major order. Floating-point causal logits need not quantize identically across execution shapes or thread counts, so alternate modes are not universally interchangeable encoder specifications. Verification never falls back or treats an incompatible stream as successful.

The existing 4K benchmark illustrates this: all prefix variants and all trained-checkpoint variants round-tripped, but the step-0 one-pass stream differed and failed standalone decode. The mismatch was traced to near-tied logits whose tiny execution-shape floating-point differences flip the frequency-table argmax adjustment. Consequently `onepass` is a benchmark candidate, not a universally compatible replacement for the canonical prefix encoder.

## Benchmarks and legacy artifacts

The smoothing benchmark uses the preserved old combined-run artifacts under `runs/hnet/memory-4k`:

```sh
.venv/bin/python -m experiments.hnet.bench_smoothing
```

It assigns `smooth_scan` only to benchmark instances; `HNet.smooth` remains the sequential loop for normal training and decoding. Both benchmark paths include HNet's existing host synchronization for maximum chunk count, so no host-sync removal is claimed.

The encoder benchmark defaults to the preserved old combined-run artifacts under `runs/hnet/memory-4k-cached`:

```sh
.venv/bin/python -m experiments.hnet.bench_encode
```

That script expects legacy combined-run reference files such as `payload-trained.bin` and `payload-step0.bin`; new split prediction runs do not contain those reference payload files. It benchmarks all six `(prefix,onepass) x (1,2,4)` variants for both step-0 and trained checkpoints with one warmup per variant and three timed repetitions in forward/reverse/rotated order. Its JSON records timings, medians, payload sizes/hashes, repeat stability, reference-payload equality, and standalone decode validation.

## Codec tests

```sh
.venv/bin/python -m unittest experiments.hnet.test_codec experiments.hnet.test_fast_encode experiments.hnet.test_verify
```

The tests cover positive/normalized frequency tables, rANS extreme frequencies and renormalization, truncated streams, bad headers, end-to-end arbitrary-byte round trips, encoder thread restoration, verification failure cleanup, overwrite refusal, and verification without a step-0 checkpoint.
