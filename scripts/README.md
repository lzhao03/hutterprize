# Modal experiment runner scaffold

`modal_experiments.py` packages the existing byte-level Transformer and H-Net trainers for isolated Modal runs. It deliberately mounts only explicit source files/directories: `download.sh`, `train.py`, `corpus.py`, and trusted source/support files under `experiments/` excluding Python bytecode caches; local `data/`, `runs/`, secrets, caches, and unrelated repository files are not uploaded.

This scaffold does not include Trackio. Cloud runs pass `--no-trackio`; use Modal logs instead. It performs prediction training only: no archive/codec verification and no Hutter Prize size claim. H-Net `--save-probs` writes probability vectors, but downstream PPM/copy mixture scoring is not run by the H-Net trainer itself.

## One-time local setup

Do not install Modal into the repository's training environment unless desired. A separate environment is sufficient:

```sh
python3 -m venv .venv-modal
.venv-modal/bin/pip install 'modal>=1.7,<2'
.venv-modal/bin/modal token new
```

The token command is the only credential setup step. Creating volumes or starting functions incurs remote resources/costs; even the small default smoke run is billable. Timing on Modal L4 is not comparable to local Apple-silicon timing.

## Corpus preparation

Prepare the 1 GB enwik9 corpus once using a CPU-only container:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::prepare_data
```

The preparation image contains only curl/unzip and `download.sh`. The script verifies both exact size and SHA1 before publishing; an already correct corpus is reused.

## Smoke training

Defaults are a deliberately small 4 KiB, one-epoch RoPE smoke:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::train
```

Explicit small smoke with a shell-safe label:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::train \
  --model rope \
  --optimizer anvil2-only \
  --run-name rope-smoke-001 \
  --nbytes 4096 \
  --offset 990000000 \
  --epochs 1 \
  --context 64 \
  --batch-size 1
```

Labels must match `[A-Za-z0-9][A-Za-z0-9_-]{0,79}`. Existing remote output directories are refused rather than overwritten or resumed. If a process fails after creating files, the scaffold still commits the runs volume to preserve partial diagnostics. Avoid reusing a label accidentally.

## Precision

Modal `train` and `batch_sweep` default to `--precision bf16`; use `--precision fp32` to opt out. BF16 is training-forward autocast only on CUDA devices with native BF16 support. Evaluation and saved probabilities remain FP32, model parameters and AdamW/Muon/ANVIL optimizer state types are unchanged, and the optimizers' intentional internal spectral BF16 is unaffected. Local trainer invocations and direct local `bench_gdn2_batches.main()` remain FP32 by default. Future BF16 runs/sweeps need distinct artifact labels and must not be directly compared with historical FP32 results without labeling that difference.

For example, a future FP32 batch sweep would use:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::batch_sweep \
  --variant rope-gdn2 \
  --precision fp32
```

## Representative full commands

RoPE full-attention, three epochs on the usual final 10 MB:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::train \
  --model rope \
  --optimizer anvil2-only \
  --run-name rope-modal-10mb-3epochs \
  --nbytes 10000000 \
  --offset 990000000 \
  --epochs 3 \
  --context 1024 \
  --batch-size 1
```

RoPE-GDN2, three epochs:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::train \
  --model rope-gdn2 \
  --optimizer anvil2-only \
  --run-name rope-gdn2-modal-10mb-3epochs \
  --nbytes 10000000 \
  --offset 990000000 \
  --epochs 3 \
  --context 1024 \
  --batch-size 1
```

H-Net target-4 example, three epochs:

```sh
.venv-modal/bin/modal run scripts/modal_experiments.py::train \
  --model hnet \
  --optimizer adamw \
  --run-name hnet-modal-10mb-3epochs \
  --nbytes 10000000 \
  --offset 990000000 \
  --epochs 3 \
  --context 1024 \
  --batch-size 1 \
  --target-bytes 4
```

Supported byte-Transformer variants are `plain`, `ppm`, `inkling-kv`, `rope`, and `rope-gdn2`; optimizers are `adamw`, `muon-only`, and `anvil2-only`. H-Net supports `adamw` and `anvil2-only`. The remote PyTorch pin is CUDA torch 2.9.1, which includes the required Muon implementation. The PPM variant can create an approximately 2.56 GB causal feature cache for 10 MB under the persistent runs volume; the image includes clang/clang++ for that existing helper.

## Logs and artifacts

`modal run` streams logs. For long jobs, use `.venv-modal/bin/modal run --detach scripts/modal_experiments.py::train ...`; use `.venv-modal/bin/modal app logs <app-id>` with the app identifier printed by the run.

Download one completed byte-Transformer artifact directory into a fresh local path:

```sh
.venv-modal/bin/modal volume get hutter-runs \
  byte_transformer/rope-modal-10mb-3epochs \
  ./modal-artifacts/rope-modal-10mb-3epochs
```

For H-Net replace the family prefix:

```sh
.venv-modal/bin/modal volume get hutter-runs \
  hnet/hnet-modal-10mb-3epochs \
  ./modal-artifacts/hnet-modal-10mb-3epochs
```

Choose a fresh local destination. Large probability/cache files can make downloads substantial; the runner does not stream or return large files through the function result.

## Limits

- L4 training requests 1 CPU core and 2 GiB of host RAM, with no explicit CPU or memory cap. Extra capacity may be available but is not guaranteed; GPU memory is separate.
- No local launchd Trackio integration or cloud metrics writer.
- The corpus volume is mounted read-only for training; the runs volume remains writable.
- No automatic volume deletion, cost control, archival compression, codec verification, or downstream scoring.
- `target_bytes` is accepted only for H-Net.
- No remote jobs are started merely by importing, byte-compiling, or reading these files.
