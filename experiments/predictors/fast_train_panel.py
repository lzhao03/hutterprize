"""Estimate in-sample BRG1 costs without running a serial decoder."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import TOTAL, configure_deterministic_cpu, load_rope_checkpoint
from experiments.byte_transformer.conditional_codec import binary_gate_cdf, classical_gate, compact_miss_cdf, full_neural_cdf
from experiments.byte_transformer.rolling_codec import check_rolling_model, endpoint_logits, numpy_endpoint_logits
from .classical_ensemble import Ensemble
from .conditional_trial import TRAIN_LEN, TRAIN_SHA, digest, write_json
from .endpoint_trial import as_long, windows


RUN = Path("runs/predictors/rolling-dense-windows-60s")
DEST = RUN / "train-panel"
ARMS = ("uniform", "hard", "blocks")
SEED = 481
SIZES = (1024, 7168)  # Confident misses, low confidence; no neural term on hits.


def read_inputs():
    meta = json.loads((RUN / "prep.json").read_text())
    src = Path(meta["reused_from"])
    data = np.memmap(src / "train.wiki", dtype="u1", mode="r")
    tags = np.memmap(src / "routes.i16", dtype="<i2", mode="r")
    assert meta["train_raw_bytes"] == TRAIN_LEN and meta["train_sha256"] == TRAIN_SHA
    assert len(tags) == len(data) == meta["transformed_bytes"]
    assert digest(data) == meta["stream_sha256"] and digest(tags) == meta["routes_sha256"]
    return meta, data, tags


def prepare():
    meta, a, tags = read_inputs()
    DEST.mkdir(exist_ok=False)
    start = perf_counter()
    state = Ensemble()
    high = tags >= 0
    hit = high & (a == tags)
    miss = high & ~hit
    assert [hit.sum(), miss.sum(), (~high).sum()] == [meta[k] for k in ("hits","misses","low")]
    raw = a.tobytes()
    boundaries = np.zeros(len(a), dtype="<u2")
    for i, y in enumerate(raw):
        h = raw[max(0, i-8):i]
        if high[i]:
            g, p, confident = classical_gate(state.distribution(h))
            assert confident and g == tags[i]
            boundaries[i] = binary_gate_cdf(p)[1]
        state.observe(h, y)
    gate_bits = float(np.log2(TOTAL / boundaries[hit].astype("d")).sum()
                      + np.log2(TOTAL / (TOTAL - boundaries[miss].astype("d"))).sum())
    rng = np.random.default_rng(SEED)
    pools = [np.flatnonzero(miss), np.flatnonzero(~high)]
    pos = np.concatenate([np.sort(rng.choice(pool, n, replace=False)) for pool, n in zip(pools, SIZES)])
    with (DEST/"sample.npy").open("xb") as f:
        np.save(f, pos.astype("<i8"))
    info = dict(raw_bytes=TRAIN_LEN, transformed_sha256=meta["stream_sha256"], routes_sha256=meta["routes_sha256"],
                positions_sha256=digest(pos.astype("<i8")), pool_sizes=[len(p) for p in pools],
                sample_sizes=SIZES, seed=SEED, gate_bits=gate_bits, preparation_seconds=perf_counter()-start)
    write_json(DEST/"prep.json", info)
    print("Cached training panel and full fixed cost:", info, flush=True)


def neural_bits(logits, y, guess):
    cdf = full_neural_cdf(logits) if guess < 0 else compact_miss_cdf(logits, guess)
    rank = y if guess < 0 else y - int(y > guess)
    return math.log2(TOTAL / int(cdf[rank+1]-cdf[rank]))


def estimate(cost, counts, sizes):
    """Stratified total / raw bytes, and finite-population sampling standard error."""
    strata = np.split(cost, np.cumsum(sizes)[:-1])
    mean = sum(N * s.mean() for N, s in zip(counts, strata)) / TRAIN_LEN
    var = sum(N**2 * (1-len(s)/N) * s.var(ddof=1)/len(s) for N, s in zip(counts, strata))
    return float(mean), math.sqrt(var)/TRAIN_LEN


@torch.inference_mode()
def score(output, run=RUN, arms=ARMS, batch_size=16):
    if output.exists():
        raise FileExistsError(output)
    start = perf_counter()
    meta, a, tags = read_inputs()
    panel = json.loads((DEST/"prep.json").read_text())
    pos = np.load(DEST/"sample.npy", allow_pickle=False)
    sizes, counts = panel["sample_sizes"], panel["pool_sizes"]
    assert panel["transformed_sha256"] == meta["stream_sha256"] and panel["routes_sha256"] == meta["routes_sha256"]
    assert digest(pos) == panel["positions_sha256"] and len(np.unique(pos)) == len(pos) == sum(sizes)
    assert (tags[pos[:sizes[0]]] >= 0).all() and (tags[pos[sizes[0]:]] < 0).all() and (tags[pos] != a[pos]).all()
    configure_deterministic_cpu()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Use the standard fast GPU kernels for the screen, not reference CPU numerics.
    if device.type == "mps":
        torch.use_deterministic_algorithms(False)
    ref = np.r_[np.linspace(0, sizes[0]-1, 16, dtype=int),
                np.linspace(sizes[0], len(pos)-1, 16, dtype=int)]
    training = json.loads((run/"training.json").read_text())
    results, costs = {}, {}
    for arm in arms:
        path = run / arm / "model.pt"
        model, sha = load_rope_checkpoint(path, allow_kv_taps=True)
        check_rolling_model(model)
        assert sha.hex() == training["arms"][arm]["checkpoint_sha256"]
        model.to(device)
        t = perf_counter()
        c = np.empty(len(pos))
        for i in range(0, len(pos), batch_size):
            ix = pos[i:i+batch_size]
            x, end = windows(a, ix, model.context)
            logits = endpoint_logits(model, as_long(x,device), as_long(end,device)).cpu().numpy()
            for j, (k, row) in enumerate(zip(ix, logits), i):
                c[j] = neural_bits(row, int(a[k]), int(tags[k]))
        elapsed = perf_counter()-t
        model.cpu()
        cpu = np.array([neural_bits(numpy_endpoint_logits(model, a[max(0,k-model.context):k].tobytes()),
                                   int(a[k]), int(tags[k])) for k in pos[ref]])
        residual, se = estimate(c, counts, sizes)
        costs[arm] = c
        results[arm] = dict(estimated_body_bpb=panel["gate_bits"]/TRAIN_LEN+residual, sampling_se_bpb=se,
                            score_seconds=elapsed, checkpoint_sha256=sha.hex(),
                            cpu_spotcheck_n=len(ref), max_abs_spotcheck_delta_bits=float(abs(cpu-c[ref]).max()))
        print(arm, results[arm], flush=True)
    differences = {}
    for x, y in combinations(arms, 2):
        diff, se = estimate(costs[x]-costs[y], counts, sizes)
        differences[f"{x} minus {y}"] = dict(bpb=diff, approx_95pct_sampling_interval=[diff-1.96*se,diff+1.96*se])
    with output.with_suffix(".npz").open("xb") as f:
        np.savez(f, positions=pos, **costs)
    report = dict(method="in-sample estimated body bits / original byte; no archive, header or weights",
                  raw_bytes=TRAIN_LEN, device=str(device), cached_gate_bits=panel["gate_bits"],
                  sample_sizes=sizes, pool_sizes=counts, preparation_seconds=panel["preparation_seconds"],
                  scoring_wall_seconds=perf_counter()-start, arms=results, paired_differences=differences)
    write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    parser.add_argument("--output", type=Path, default=DEST/"summary.json")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        score(args.output)
