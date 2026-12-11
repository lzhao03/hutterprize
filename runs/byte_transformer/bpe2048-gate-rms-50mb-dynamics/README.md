# BPE-2048 training dynamics on two 50 MB slices of enwik9

The fresh run trained on raw byte offsets [0, 50,000,000). The continuation restored the full one-epoch model, optimizer, and loss scaler, then trained on [50,000,000, 100,000,000). Both used two 16-row microbatches per update and 1,024 tokens per row. The fresh learning rate warmed up from 0.0001 to 0.001 over 50 updates. The continuation used 0.001. ANVIL's internal schedule used a full-epoch horizon for each run.

Within each arm's result directory:

- `steps.jsonl` has one row per successful optimizer update. Divide bits by raw_bytes for that update's BPB. recent20_bpb uses the sum of bits divided by the sum of bytes over the last 20 updates or all available updates at the start. retries is cumulative for this run.
- `tensors.jsonl` has one snapshot per selected update. The weight RMS is measured before the update. Gradient RMS is reconstructed before global norm clipping. The update RMS includes cautious decay. decay_fraction counts coordinates for which the weight and spectral direction have the same sign. relative_update is null for a zero initial RMS.
- `probes.jsonl` holds normal and forced-open attention output gate scores on 64 fixed 1,024-token windows sampled from raw bytes [100,000,000, 101,000,000). These windows were seen in the original full epoch. Difficulty groups are frozen using the starting continuation checkpoint. Token frequency ranks use each arm's training slice. Visit diagnostics use the first 16 windows, and activation quantiles use subsampled coordinates. Ordered quantiles are p01, p50, p99, p99.9, and sampled maximum. Gate bypass measures reliance of the existing weights on the gates.
- `initial-weight-counts.json` and `final-weight-counts.json` record element, nonzero, and positive counts and RMS for floating-point state tensors at the endpoints.
- `progress.json` includes cumulative online training BPB and fixed-checkpoint BPB from fast-scoring every raw byte in that arm's slice. `latest.pt` stores the final model and optimizer.
- `comparison.json` in the parent directory summarizes both runs. Its interval resamples the 64 paired probe windows with replacement, weighted by their byte lengths. It measures variation among those windows only.

Timing includes measurement overhead. For performance comparisons, use an uninstrumented run.
