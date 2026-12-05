"""Verify the continuation's artifacts and compare the full-slice curves."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import torch


def verify():
    out = Path(__file__).resolve().parent
    root = out.parent
    saved = json.loads((out / "summary.json").read_text())
    parent = json.loads((root / "attn-loop10-kda20-v1-loop-quadratic/summary.json").read_text())
    kda = json.loads((root / "attn-loop10-kda20-v1-fla-kda/summary.json").read_text())
    plain = root / "rope4-l40s-exp-lr-10mb-v1"
    base = json.loads((plain / "summary.json").read_text())
    curve = [json.loads(line) for line in (out / "epochs.jsonl").read_text().splitlines()]
    with (plain / "diagnostics.csv").open() as f:
        ref = {int(row["step"])//611: row for row in csv.DictReader(f) if row["scope"] == "full"}
    assert saved["parent_sha256"] == parent["checkpoint_sha256"]
    assert saved["config"] == parent["config"] and saved["config"]["loop_middle"]
    assert saved["seed"] == 42 and saved["gpu"] == "NVIDIA L40S" and saved["compiled_full_batches"]
    assert saved["sha256"] == base["original_sha256"] == kda["sha256"] == parent["sha256"]
    assert (saved["raw_bytes"], saved["parameters"], saved["effective_targets"]) == (10_000_000, 3_225_088, 400_000_000)
    assert saved["application_order"] == [1, 2, 3, 2, 3, 4] and saved["eval_precision"] == "fp32"
    assert (saved["segment_first_step"], saved["segment_updates"], saved["steps"], saved["lr_schedule_horizon"]) == (6111, 18330, 24440, 24440)
    assert len(curve) == 40 and curve == saved["epoch_curve"] and curve[:10] == parent["epoch_curve"]
    assert math.isclose(saved["segment_train_seconds"], saved["train_seconds"] - parent["train_seconds"])
    rng = np.random.default_rng(42)
    series = []
    for i, row in enumerate(curve, 1):
        assert (row["epoch"], row["step"], row["lr"]) == (i, i*611, float(ref[i]["update_lr"]))
        assert hashlib.sha256(rng.permutation(9766).astype("<i8", copy=False).tobytes()).hexdigest() == row["order_sha256"]
        if i == 1 or i % 5 == 0:
            assert row["evaluated_bytes"] == int(ref[i]["evaluated_bytes"]) == saved["raw_bytes"]
            bpb = row["full_train_block_bpb"]
            ref_bpb = float(ref[i]["train_slice_bpb"]) if i != 40 else base["estimated_bits_per_byte"]
            assert math.isfinite(bpb)
            series.append(dict(epoch=i, loop=bpb, plain=ref_bpb, delta_bpb=bpb-ref_bpb,
                               kda=kda["epoch_curve"][i-1]["full_train_block_bpb"] if i <= 20 else None))
    digest = hashlib.sha256((out / "trained.pt").read_bytes()).hexdigest()
    assert saved["checkpoint_sha256"] == digest
    ck = torch.load(out / "trained.pt", map_location="cpu", weights_only=True)
    opt = torch.load(out / "optimizer.pt", map_location="cpu", weights_only=True)
    assert ck["config"] == saved["config"] and all(torch.isfinite(w).all() for w in ck["model"].values())
    assert opt["checkpoint_sha256"] == digest and opt["order_rng_state"] == rng.bit_generator.state
    group, = opt["optimizer_state_dict"]["param_groups"]
    assert group["step"] == opt["step"] == 24440 and group["lr"] == saved["last_lr"] == 5e-5
    assert len(opt["optimizer_state_dict"]["state"]) == 17
    times = [float(ref[i]["elapsed_s"]) for i in range(1,41)]
    plain_warm = median(b-a for a,b in zip(times, times[1:]))
    warm = median(r["train_seconds"] for r in curve[11:])
    return dict(scores=series, sha256_model=digest, sha256_parent=parent["checkpoint_sha256"],
                parameters=saved["parameters"], warm_loop_seconds=warm, warm_plain_seconds=plain_warm,
                warm_loop_over_plain=warm/plain_warm, relative_bpb_reduction=-series[-1]["delta_bpb"]/series[-1]["plain"],
                continuation_train_s=saved["segment_train_seconds"], continuation_worker_s=saved["total_worker_seconds"],
                scope="Same-epoch in-sample FP32 block prediction bpb; no archive or held-out score.")


if __name__ == "__main__":
    result = verify()
    text = json.dumps(result, indent=2, allow_nan=False)
    with Path(__file__).with_name("comparison.json").open("x") as f:
        print(text, file=f)
    print(text)
