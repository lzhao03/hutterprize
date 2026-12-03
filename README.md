# Hutter Prize enwik9 tiny language model

This workspace downloads the full 1,000,000,000-byte `enwik9` corpus and trains a tiny byte-level Transformer language model as a smoke-test baseline. The official data source is [Matt Mahoney's data compression page](https://mattmahoney.net/dc/enwik9.zip), part of the [Hutter Prize](https://prize.hutter1.net/) ecosystem.

The top-level trainer reports prediction loss. The experimental codecs under `experiments/` also produce arithmetic-coded files and test byte-exact decoding on corpus slices. See [the experiment tracker](EXPERIMENTS.md) for the distinction between coded-file and checkpoint-inclusive sizes.

Git tracks the research code, tests, experiment notes and small run summaries. The corpus, virtualenv, binary checkpoints, probability caches and coded payloads stay local. [Artifact checksums](ARTIFACTS.sha256) identify saved checkpoints and research archives; checksums do not back up those files. To reproduce a run that starts from frozen weights, restore its exact checkpoint to the listed path before running the experiment.

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Download data

```sh
bash download.sh
```

The script verifies both the exact byte size (`1000000000`) and SHA-1 digest (`2996e86fb978f93cca8f566cc56998923e7fe581`) before installing `data/enwik9`.

## Train

```sh
.venv/bin/python train.py
```

Useful options:

```sh
.venv/bin/python train.py --steps 200 --batch-size 16 --device auto
```

The final model state dict is written to `runs/tiny.pt`.

## Experiments

- [Experiment tracker: current baseline, results, and open tests](EXPERIMENTS.md)
- [Modal experiment runner scaffold](scripts/README.md)
- [Lightweight H-Net experiment](experiments/hnet/README.md)
- [Prediction-only PPM/copy/H-Net comparison](experiments/predictors/README.md)
- [Byte Transformer full-attention/PPM-input experiments](experiments/byte_transformer/README.md)

## Corpus slices

Both trainers support `--offset-mb` and `--slice-mb`, measured in decimal megabytes. Examples run from the repository root:

```sh
.venv/bin/python train.py --slice-mb 1 --steps 25 --output runs/slice-smoke/base.pt
.venv/bin/python train.py --slice-mb 10 --offset-mb 200 --output runs/slices/base-offset200-10mb.pt
```

The 99/1 train/validation split is computed within the selected byte slice. Slice bounds and RNG seeds are deterministic; training samples random windows rather than making a full pass, so a fixed number of steps performs the same amount of compute regardless of slice size. Slices are memory-mapped in place without copying data. Omitting slice options preserves the original full-corpus behavior. Use a separate `--output` path for each slice or experiment to avoid overwriting checkpoints.
