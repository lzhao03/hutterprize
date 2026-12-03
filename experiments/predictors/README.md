# Prediction-only byte predictor comparison

`compare.py` evaluates four causal next-byte predictors on one selected enwik9 slice without training, optimization, archive generation, or entropy coding:

- `hnet`: frozen H-Net control
- `ppm`: online interpolated Witten-Bell backoff PPM variant, not full PPMd
- `ppm_copy`: PPM plus fixed eight-byte copy continuation evidence
- `mix`: online availability-gated mixture of `ppm_copy` and frozen H-Net

The reported values are estimated prediction-only negative log-likelihoods. They are not compressed archive sizes, not verified compression, and not Hutter Prize claims.

## Command

Default evaluation uses the frozen 5M-parameter H-Net trained on samples from the first 990 MB. It scores the first 1 MB of the remaining 10 MB, starting at byte 990,000,000:

```sh
.venv/bin/python -m experiments.predictors.compare \
  --checkpoint runs/hnet/standalone-5m.pt \
  --offset 990000000 \
  --bytes 1000000
```

All options except `--output` have those defaults. If `--output` is omitted, a timestamped path under `runs/predictors/` is selected. Byte count must be positive, offset nonnegative, the interval must be inside enwik9, and existing outputs are never overwritten. `--device` defaults to `auto`; the checkpoint and input hash, parameter count, device, hyperparameters, timings, and raw bit totals are recorded in JSON. Larger byte counts such as 10 MB use the same interface but are prediction estimates only. No checkpoint-specific train/validation claim applies to arbitrary checkpoint or slice arguments.

## Causality and reset behavior

All online state resets completely at the start of each evaluated slice. H-Net is frozen and used only by batched teacher forcing. For slice-relative byte position `r`, the model input is the preceding raw byte (`0` at the slice start), never the unshifted target. Rows are context-length blocks, so the predecessor continues across block boundaries. Final partial rows are zero-padded only after the available bytes and gathered probabilities are truncated back to the slice. The first byte is always assigned uniform probability `1/256` because it has no predecessor in the slice. Only correct-label probabilities are retained as float64; full sequential vocabulary evaluation is avoided.

The online scorers query only history before the current byte. After the byte has been priced, PPM contexts and the copy table are updated using that same pre-byte history and the true byte. Thus future bytes cannot affect earlier predictions.

## Online models

PPM uses orders 0 through 4 with interpolated Witten-Bell backoff. It starts from the uniform distribution and successively interpolates populated suffix contexts using `(count + distinct * lower) / (total + distinct)`. Each order has a FIFO table capped at 65,536 contexts, implemented with `OrderedDict.popitem(last=False)`.

The copy table stores the last observed continuation byte after an exact preceding eight-byte suffix. It is capped at 131,072 FIFO keys. Repeating a key overwrites the continuation without refreshing insertion order. When a candidate exists, the copy-adjusted probability is `0.2 * ppm + 0.8 * 1[candidate == target]`; otherwise it is just PPM. This fixed rule remains a normalized distribution.

The H-Net mixture has two online weights indexed only by copy-candidate availability, both initially 0.5. For the active availability gate it prices `mix = (1-w) * ppm_copy + w * hnet` and then applies the prescribed Bayesian posterior with a 1% uniform share. Correctness does not choose the gate.

## Metrics

JSON contains raw bit totals as well as bits/byte for every model, overall and split into `copy_correct`, `copy_wrong`, and `no_candidate` buckets. It also records copy attempts, unconditional hit rate, coverage, accuracy on attempts, `copy_bits_saved_vs_ppm`, and `mix_bits_saved_vs_hnet`. Bucket totals reconcile to the overall totals. These savings are prediction-loss differences, not archive size differences.

## Tests

```sh
.venv/bin/python -m unittest experiments.predictors.test_compare
```

The tests cover normalized hand-populated PPM distributions, exact cold-start counts, copy misses/zero continuations/FIFO overwrite behavior, HNet prefix invariance across a context boundary and padded partial block, bucket reconciliation, and degenerate no-attempt/no-hit cases.

## Rolling-window training

`endpoint_trial.py` compares **window selection** separately from **which positions get a loss**. By default (`--sample-loss window`), a uniform or hard anchor `e` selects the targets `max(0, e-1023)..e`, inclusive. Each logit uses only preceding bytes. Every valid position is evaluated with the same conditional objective as disjoint blocks: zero direct loss on confident hits, exclude the guessed token on confident misses, and use the full vocabulary otherwise. Hard anchors do not mask their neighbors or reweight the whole window. Use `--sample-loss endpoint` only to reproduce the earlier final-target-only ablation.

Given the frozen pilot checkpoint and cached training stream/routes, use a fresh output directory:

```sh
.venv/bin/python -m experiments.predictors.endpoint_trial train runs/predictors/new-dense-run \
  --prepared-from runs/predictors/rolling-endpoints-60s
.venv/bin/python -m experiments.predictors.endpoint_trial verify runs/predictors/new-dense-run
```

Without cached routes, run `prepare` on the new directory first and omit `--prepared-from`. The held-out codec is identical for all arms; `verified.json` measures actual file sizes, while `panel.json` estimates payload rates on a larger slice.
