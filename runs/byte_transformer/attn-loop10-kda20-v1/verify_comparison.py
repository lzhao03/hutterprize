"""Verify the downloaded extended runs against the original slice and control."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import torch


def verify():
    here = Path(__file__).resolve().parent
    control = here.parent / "rope4-l40s-exp-lr-10mb-v1"
    plain = json.loads((control / "summary.json").read_text())
    with (control / "diagnostics.csv").open() as f:
        base = {int(r["step"]) // 611: r for r in csv.DictReader(f) if r["scope"] == "full"}
    with (here.parents[2] / "data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        sha = hashlib.sha256(f.read(10_000_000)).hexdigest()
    assert sha == plain["original_sha256"]
    times = [float(base[i]["elapsed_s"]) for i in range(1, 41)]
    out = dict(sha256=sha, plain_run=control.name, plain_warm_epoch_s=median(
        b-a for a, b in zip(times, times[1:])), arms={}, scope="Full-slice in-sample FP32 prediction loss per raw byte.")
    for arm, epochs, order in [("loop-quadratic", 10, [1, 2, 3, 2, 3, 4]), ("fla-kda", 20, [1, 2, 3, 4])]:
        path = here.parent / f"{here.name}-{arm}"
        s = json.loads((path / "summary.json").read_text())
        assert (s["gpu"], s["epochs"], s["steps"], s["raw_bytes"], s["sha256"], s["effective_targets"]) == (
            "NVIDIA L40S", epochs, epochs*611, 10_000_000, sha, epochs*10_000_000)
        assert (s["application_order"], s["seed"], s["lr_schedule_horizon"], s["eval_precision"],
                s["optimizer"], s["config"]["context"], s["batch"]) == (order, 42, 24440, "fp32", "anvil2-only", 1024, 16)
        assert s["compiled_full_batches"] and s["first_lr"] == .001
        if arm == "fla-kda":
            assert s["config"]["kda_kernel"] == "fla" and s["parameters"] == 3489280
            checks = s["kernel_preflight"]["checks"]
            assert len(checks) == 6 and all(v["relative_l2"] < .06 and v["cosine"] > .995 for v in checks.values())
        else:
            assert s["config"]["loop_middle"] and s["parameters"] == plain["parameters"]
        curve = [json.loads(l) for l in (path / "epochs.jsonl").read_text().splitlines()]
        assert curve == s["epoch_curve"] and len(curve) == epochs
        scores, rng = {}, np.random.default_rng(42)
        for epoch, row in enumerate(curve, 1):
            assert row["order_sha256"] == hashlib.sha256(rng.permutation(9766).astype("<i8").tobytes()).hexdigest()
            assert (epoch, epoch * 611, float(base[epoch]["update_lr"])) == (row["epoch"], row["step"], row["lr"])
            if epoch == 1 or epoch % 5 == 0:
                assert row["evaluated_bytes"] == int(base[epoch]["evaluated_bytes"]) == 10_000_000
                bpb, ref = row["full_train_block_bpb"], float(base[epoch]["train_slice_bpb"])
                assert math.isfinite(bpb)
                scores[epoch] = dict(bpb=bpb, plain_bpb=ref, delta_bpb=bpb-ref,
                                     train_seconds=row["cumulative_train_seconds"])
        assert scores[epochs]["bpb"] == s["full_train_block_bpb"]
        sha_model = hashlib.sha256((path / "trained.pt").read_bytes()).hexdigest()
        assert sha_model == s["checkpoint_sha256"]
        ck = torch.load(path / "trained.pt", map_location="cpu", weights_only=True)
        assert ck["config"] == s["config"] and all(torch.isfinite(w).all() for w in ck["model"].values())
        saved = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
        group, = saved["optimizer_state_dict"]["param_groups"]
        assert group["step"] == saved["step"] == s["steps"] and group["lr"] == s["last_lr"]
        assert saved["order_rng_state"] == rng.bit_generator.state and saved["checkpoint_sha256"] == sha_model
        out["arms"][arm] = dict(scores=scores, parameters=s["parameters"], sha256_model=sha_model,
                                median_warm_epoch_s=median(r["train_seconds"] for r in curve[1:]),
                                train_seconds=s["train_seconds"], worker_seconds=s["total_worker_seconds"])
    return out


if __name__ == "__main__":
    result = verify()
    text = json.dumps(result, indent=2, allow_nan=False)
    with Path(__file__).with_name("comparison.json").open("x") as f:
        print(text, file=f)
    print(text)
