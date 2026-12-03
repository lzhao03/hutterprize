# Lightweight H-Net experiment

This directory contains an isolated, small H-Net-inspired byte-level experiment. It uses causal Transformer blocks implemented with explicit `scaled_dot_product_attention(is_causal=True)` rather than the paper's optimized recurrence implementation. See the H-Net paper at <https://arxiv.org/abs/2507.07955> for the original architecture and scaling context.

Run commands from the repository root so `data/enwik9` and the root environment are available.

## Train

Default run:

```sh
.venv/bin/python -m experiments.hnet.train --steps 200
```

Vary the target chunk size while writing separate checkpoints:

```sh
.venv/bin/python -m experiments.hnet.train --steps 200 --target-bytes 4 --output runs/hnet/target4.pt
.venv/bin/python -m experiments.hnet.train --steps 200 --target-bytes 8 --output runs/hnet/target8.pt
```

Useful knobs include `--batch-size`, `--context`, `--width`, `--heads`, `--inner-layers`, `--ratio-weight`, `--device`, and `--output`. For example:

```sh
.venv/bin/python -m experiments.hnet.train \
  --steps 200 \
  --batch-size 16 \
  --context 64 \
  --width 48 \
  --heads 4 \
  --inner-layers 1 \
  --target-bytes 4 \
  --ratio-weight 0.03 \
  --device auto \
  --output runs/hnet/tiny-muon.pt
```

## Inspect chunks

```sh
.venv/bin/python -m experiments.hnet.inspect_chunks \
  --checkpoint runs/hnet/tiny-muon.pt \
  --text 'hello world'
```

The inspector rejects empty input and inputs whose UTF-8 encoding exceeds the model context; it never silently truncates.

## Tests

```sh
.venv/bin/python -m unittest experiments.hnet.test_model
```


For longer runs that only need occasional diagnostics and a final plot:

```sh
.venv/bin/python -m experiments.hnet.train --steps 2000 --log-every 10 --plot-every 0
```

This example only controls measurement and plotting cadence; it does not imply any unmeasured speedup.

## Memorization codec experiment

See [MEMORIZE.md](MEMORIZE.md) for the split 4K in-sample workflow: prediction-only `experiments.hnet.memorize` followed by standalone encode/decode `experiments.hnet.verify`, plus bundle layout and metric caveats.

## Metric interpretation

`sampled val bits/byte` is next-byte cross-entropy converted to bits. `val bytes/chunk` is the mean number of input bytes per hard router boundary over the same validation batches. These are distinct diagnostics: the former is predictive modeling loss and the latter describes segmentation granularity. This experiment does not implement entropy coding or produce a decodable compressed archive, so neither metric is a Hutter Prize compression result or prize claim.

## Corpus slices

The H-Net trainer supports the shared `--offset-mb` and `--slice-mb` interface, measured in decimal megabytes. Examples run from the repository root:

```sh
.venv/bin/python -m experiments.hnet.train --slice-mb 1 --steps 25 --output runs/slice-smoke/hnet.pt
.venv/bin/python -m experiments.hnet.train --slice-mb 10 --offset-mb 200 --output runs/slices/hnet-offset200-10mb.pt
```

The 99/1 train/validation split is computed within the selected byte slice. Slice bounds and RNG seeds are deterministic; training samples random windows rather than making a full pass, so a fixed number of steps performs the same amount of compute regardless of slice size. Slices are memory-mapped in place without copying data. Omitting slice options preserves the original full-corpus behavior. Use a separate `--output` path for each slice or experiment to avoid overwriting checkpoints.

## Optimizers and loss curves

`--optimizer muon` is the default, and `--lr` defaults to `3e-4`. Muon training splits parameters by type: every `torch.nn.Linear` weight matrix is optimized by `torch.optim.Muon` at the selected learning rate with `adjust_lr_fn='match_rms_adamw'` and `weight_decay=0.01`; embeddings, LayerNorms, and biases are optimized by an auxiliary AdamW optimizer fixed at `lr=3e-4` independently of `--lr`. `--optimizer adamw` instead uses one AdamW optimizer at the selected learning rate for all parameters.

`--optimizer normuon` uses the single-device NorMuon implementation in `normuon.py`, adapted from <https://github.com/zichongli5/NorMuon>. It keeps fixed momentum coefficients beta=beta2=0.95, row-wise second moments, and the PyTorch `match_rms_adamw` shape-scaling rule so its updates can be compared with `torch.optim.Muon`; the auxiliary AdamW optimizer remains fixed at `lr=3e-4`.

When `--output` is omitted, Muon writes `runs/hnet/tiny-muon.pt`, NorMuon writes `runs/hnet/tiny-normuon.pt`, and AdamW writes `runs/hnet/tiny.pt`. For an output `NAME.pt`, the trainer also writes `NAME.csv` and `NAME.png`, creating the output directory before training. The CSV has header `step,optimizer,objective,ce,ratio,lr`. `--log-every` controls pre-update metric sampling at step 1, every N steps, and the final step (the default 1 records every step). `--plot-every` controls plot/print refresh at step 1 and every N steps when positive; 0 refreshes the plot only at the final step, which is always rendered. The default is 25.

To compare against an existing metrics CSV while training:

```sh
.venv/bin/python -u -m experiments.hnet.train \
  --optimizer muon \
  --width 256 --heads 4 --inner-layers 4 --context 64 --batch-size 16 --steps 200 \
  --compare-csv runs/hnet/standalone-5m.csv \
  --output runs/hnet/standalone-5m-muon.pt
```

The comparison CSV must be different from the output CSV. A standalone plot can also be regenerated with:

```sh
.venv/bin/python -m experiments.hnet.loss_plot runs/hnet/standalone-5m.png runs/hnet/standalone-5m.csv
```

### Lower-learning-rate 5M comparison

The two 200-step comparison runs used the same 5M configuration and lowered only the matrix optimizer learning rate to `1e-4`:

```sh
.venv/bin/python -u -m experiments.hnet.train --optimizer muon --lr 1e-4 --width 256 --heads 4 --inner-layers 4 --context 64 --batch-size 16 --steps 200 --compare-csv runs/hnet/standalone-5m-muon.csv --output runs/hnet/standalone-5m-muon-1e4.pt
.venv/bin/python -u -m experiments.hnet.train --optimizer normuon --lr 1e-4 --width 256 --heads 4 --inner-layers 4 --context 64 --batch-size 16 --steps 200 --compare-csv runs/hnet/standalone-5m-muon.csv --output runs/hnet/standalone-5m-normuon-1e4.pt
```

Their combined loss chart can be regenerated with:

```sh
.venv/bin/python -m experiments.hnet.loss_plot runs/hnet/standalone-5m-lr-comparison.png runs/hnet/standalone-5m.csv runs/hnet/standalone-5m-muon.csv runs/hnet/standalone-5m-muon-1e4.csv runs/hnet/standalone-5m-normuon-1e4.csv
```
