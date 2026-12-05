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

For the **in-sample** comparison on the saved dense-window pilot, run
`.venv/bin/python -m experiments.predictors.encode_training_slice` from the project
root. This takes hours on CPU. It checks the three checkpoint hashes and exact
1,000,000-byte training slice before starting. It refuses to reuse an existing
output directory. Look in `runs/predictors/rolling-dense-windows-60s/arithmetic-train-1mb/`:
each arm writes `encode.log`, then `encoded.json` with the measured file size,
then `decode.log` and `verified.json` after an independent decode and raw-byte
comparison. The top-level `verified.json` ranks the three actual files once all
checks pass. The original held-out reports and payloads are not overwritten.

For fast **training-slice** iteration, `python -m experiments.predictors.fast_train_panel prepare`
caches the fixed hit/miss cost and a reproducible sample of 1,024 confident misses
and 7,168 low-confidence positions. Run `score` to batch the neural work on MPS
(or CPU) with the same rolling context and integer-CDF rules. Use `--output` with
a fresh JSON path for another score; the matching `.npz` holds paired per-position
costs. Reported rates are stratified estimates of body bits per original byte, not
arithmetic files. Paired intervals measure sampling uncertainty for these frozen
models and this slice, not variability across training runs. GPU and reference CPU
tables need not be bit-identical.

## Capacity experiments

Use a fresh output path for each command. The progress trial trains two arms from
the same pretrained weights with equal synchronized wall-clock budgets. After
an initial uniform round, the progress arm draws half its windows uniformly and
the other half from a fixed pool proportional to positive recent improvement in
conditional neural bits per valid token. The GPU training-slice panel is scored
afterward; its sampled positions are not used to select windows.

```sh
.venv/bin/python -m experiments.predictors.progress_trial runs/predictors/new-progress
.venv/bin/python -m experiments.predictors.capacity_trial residual runs/predictors/new-residual --steps 600
.venv/bin/python -m experiments.predictors.capacity_trial specialist runs/predictors/new-specialist --steps 600
```

The last two are launch commands, not measured full runs. Add `--smoke` to train
only two tiny CPU batches. Both use uniform dense windows and fine-tune the
pretrained backbone plus a new head. The residual model learns a logit correction
to the entire classical distribution, without the 80% gate. Its full training
driver temporarily needs about 873 MB of float32 priors at this pilot scale; these
are local training inputs and are never needed by the decoder. The specialist
keeps the conditional gate and adds three rank-8 adapters selected by the preceding
transformed byte (markup, digit, other). Compare against classical-only for the
residual and the unmodified conditional model for the specialist; count added
checkpoint bytes separately.

The reference codec reads **transformed** bytes and regenerates the priors/routes.
It takes `encode|decode CHECKPOINT SOURCE OUTPUT`:

```sh
.venv/bin/python -m experiments.predictors.capacity_codec encode "$CKPT" "$WIKI" "$PAYLOAD"
.venv/bin/python -m experiments.predictors.capacity_codec decode "$CKPT" "$PAYLOAD" "$RESTORED"
```
