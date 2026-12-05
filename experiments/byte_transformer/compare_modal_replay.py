"""Compare the matched L4/L40S RoPE replay using completed, local run artifacts."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from .model import ByteTransformer


GPU_RATE = {"L4": .000206, "L40S": .000553}
HOST_RATE = .0000131 + 2 * .00000222
LOSS_TARGET = 1.0
MATCH = ("original_sha256", "slice", "bytes", "epochs", "steps", "batch_size", "config",
         "optimizer", "nominal_lr", "compiled_full_training_batches", "train_precision",
         "eval_precision", "eval_cadence", "probe_blocks", "effective_targets", "parameters")


def read_json(path):
    return json.loads(path.read_text())


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def checkpoint_check(run, summary, corpus):
    t = summary["config"]["context"]
    with corpus.open("rb") as f:
        f.seek(summary["slice"][0])
        data = f.read(summary["bytes"])
    if len(data) != summary["bytes"] or hashlib.sha256(data).hexdigest() != summary["original_sha256"]:
        raise ValueError("corpus does not match the trained slice")
    probs = np.load(run/"probs.npy", mmap_mode="r", allow_pickle=False)
    if probs.shape != (len(data),) or not np.all((probs > 0) & (probs <= 1)):
        raise ValueError("invalid probability export")
    bpb = float(-np.log2(probs).mean(dtype=np.float64))
    if abs(bpb-summary["estimated_bits_per_byte"]) > 1e-4:
        raise ValueError(f"exported probabilities give {bpb} bpb, not the reported loss")
    ck = torch.load(run/"trained.pt", map_location="cpu", weights_only=True)
    assert ck["config"] == summary["config"]
    model = ByteTransformer(**ck["config"]).cpu().eval()
    model.load_state_dict(ck["model"], strict=True)
    # First, middle and last (possibly padded) disjoint rows, as in training.
    rows = [0, (len(data)//t)//2, (len(data)-1)//t]
    err, total = 0., 0
    for r in rows:
        y = torch.tensor(list(data[r*t:(r+1)*t]), dtype=torch.long)
        x = torch.zeros((1,t), dtype=torch.long)
        x[0,1:len(y)] = y[:-1]
        pred = model(x)[0,:len(y)].log_softmax(dim=-1).gather(1,y[:,None]).squeeze(1)
        diff = np.abs(pred.numpy()/math.log(2) - np.log2(probs[r*t:r*t+len(y)]))
        err, total = max(err, float(diff.max())), total+len(y)
    if err > .025:
        raise ValueError(f"CPU checkpoint and exported GPU predictions disagree by up to {err} bits")
    return dict(checkpoint_sha256=hash_file(run/"trained.pt"), export_bpb=bpb,
                local_checked_rows=rows, local_checked_tokens=total, max_abs_bit_difference=err)


def performance(run, summary, gpu):
    with (run/"diagnostics.csv").open() as f:
        full = [r for r in csv.DictReader(f) if r["scope"] == "full"]
    assert len(full) == summary["epochs"]+1 and int(full[-1]["step"]) == summary["steps"]
    assert all(int(r["evaluated_bytes"]) == summary["bytes"] for r in full)
    assert abs(float(full[-1]["train_slice_bpb"])-summary["estimated_bits_per_byte"]) < 1e-6
    s = np.array([float(r["elapsed_s"]) for r in full])
    assert np.all(np.diff(s) > 0) and abs(s[-1]-summary["train_elapsed_s"]) < .001
    train, overall = summary["train_elapsed_s"], summary["overall_elapsed_s"]
    # Legacy/inline runs held the GPU through mixing; split runs release it.
    separate_cpu = summary.get("mixer_execution") == "separate_cpu"
    gpu_stage = summary["training_stage_elapsed_s"] if separate_cpu else overall
    rate = GPU_RATE[gpu]
    warm_epoch = statistics.median(np.diff(s)[1:])
    threshold = next((r for r in full if float(r["train_slice_bpb"]) <= LOSS_TARGET), None)
    c = summary["config"]
    d, l, t = c["width"], c["layers"], c["context"]
    # Forward/backward linear layers (including vocab head) and triangular QK/AV.
    useful_flops_per_token = 6 * (l*12*d*d + 256*d + l*d*(t+1))
    return dict(run=run.name, gpu_price_per_second=rate, bpb=summary["estimated_bits_per_byte"],
                accuracy=summary["top1_accuracy"], train_seconds=train, workload_seconds=overall,
                mixer_seconds=summary["mixture_elapsed_s"], other_nontrain_seconds=overall-train-summary["mixture_elapsed_s"],
                warm_median_epoch_seconds=warm_epoch, targets_per_second=summary["effective_targets"]/train,
                warm_estimated_model_tflops=useful_flops_per_token * summary["bytes"]/warm_epoch/1e12,
                gpu_stage_seconds=gpu_stage, mixer_on_separate_cpu=separate_cpu,
                gpu_usd_train=rate*train, gpu_usd_workload=rate*gpu_stage,
                gpu_and_requested_host_usd_workload=rate*gpu_stage+HOST_RATE*overall,
                first_full_epoch_at_or_below_target=(None if threshold is None else dict(
                    epoch=full.index(threshold), bpb=float(threshold["train_slice_bpb"]),
                    train_seconds=float(threshold["elapsed_s"]), train_gpu_usd=rate*float(threshold["elapsed_s"]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("l4", type=Path)
    parser.add_argument("l40s", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik9"))
    args = parser.parse_args()
    base, replay = [read_json(p/"summary.json") for p in (args.l4,args.l40s)]
    assert all(base[k] == replay[k] for k in MATCH)
    assert replay["effective_targets"] == replay["epochs"]*replay["bytes"] == 400_000_000
    assert replay["nominal_lr"] == replay["optimizer_details"]["weight_decay_reference_lr"]
    assert "GPU: NVIDIA L40S" in (args.l40s/"modal.log").read_text()
    a, b = performance(args.l4,base,"L4"), performance(args.l40s,replay,"L40S")
    report = dict(source="https://modal.com/pricing", timing="trainer clocks, not Modal billing or client wall time",
                  requested_host_usd_per_second=HOST_RATE, quality_target_bpb=LOSS_TARGET,
                  bpb_definition="neural in-sample prediction loss, not an archive",
                  useful_tflops_definition="analytical dense train FLOPs / warm median epoch; not counters or measured DRAM bandwidth",
                  matched_fields=list(MATCH), L4=a, L40S=b,
                  speedup_train=a["train_seconds"]/b["train_seconds"],
                  speedup_workload=a["workload_seconds"]/b["workload_seconds"],
                  l40s_over_l4_gpu_cost_train=b["gpu_usd_train"]/a["gpu_usd_train"],
                  l40s_over_l4_gpu_cost_workload=b["gpu_usd_workload"]/a["gpu_usd_workload"],
                  l40s_check=checkpoint_check(args.l40s,replay,args.corpus))
    with (args.l40s/"comparison.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
