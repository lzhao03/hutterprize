"""Check a full-slice exponential-LR replay against the saved flat-LR L40S run."""

import argparse
import csv
import json
import math
from pathlib import Path

from .compare_modal_replay import MATCH, checkpoint_check, read_json


def compare(base_dir, exp_dir, corpus):
    base, exp = [read_json(p / "summary.json") for p in (base_dir, exp_dir)]
    matched = [k for k in MATCH if k != "nominal_lr"]
    if any(base[k] != exp[k] for k in matched):
        raise ValueError("unmatched replay: " + ", ".join(k for k in matched if base[k] != exp[k]))
    steps, epochs = exp["steps"], exp["epochs"]
    if (steps != 24440 or epochs != 40 or base["optimizer_details"]["flat_lr"] != 3e-4
            or exp["optimizer_details"] != {k: v for k, v in base["optimizer_details"].items() if k != "flat_lr"}
            or exp["lr_schedule"] != dict(name="exp", first_update_lr=.001, last_update_lr=.00005, updates=steps)):
        raise ValueError("unexpected optimizer or schedule")
    series = []
    for directory, meta in ((base_dir, base), (exp_dir, exp)):
        with (directory / "diagnostics.csv").open() as f:
            rows = list(csv.DictReader(f))
        full = {}
        for row in rows:
            step = int(row["step"])
            if directory == exp_dir and step:
                wanted = math.exp(math.log(.001) + (step-1)/(steps-1) * math.log(.05))
                if not math.isclose(float(row["update_lr"]), wanted, rel_tol=1e-12):
                    raise ValueError(f"incorrect LR at update {step}")
            if row["scope"] == "full":
                if int(row["evaluated_bytes"]) != meta["bytes"] or step in full:
                    raise ValueError("duplicate or incomplete full-slice evaluation")
                full[step] = float(row["train_slice_bpb"])
        if (list(full) != list(range(0, steps+1, steps//epochs))
                or abs(full[steps]-meta["estimated_bits_per_byte"]) > 1e-6):
            raise ValueError("missing epoch evaluations or final score mismatch")
        series.append(full)
    old, new = series
    if old[0] != new[0]:
        raise ValueError("different step-zero loss")
    if "GPU: NVIDIA L40S" not in (exp_dir / "modal.log").read_text():
        raise ValueError("L40S not confirmed")
    check = checkpoint_check(exp_dir, exp, corpus)
    delta = exp["estimated_bits_per_byte"] - base["estimated_bits_per_byte"]
    return dict(baseline=base_dir.name, replay=exp_dir.name, matched_fields=matched,
                schedule=exp["lr_schedule"], epoch_bpb=[dict(epoch=ep, flat=old[t], exp=new[t])
                    for ep,t in enumerate(old)], first_epoch_at_or_below_one_bpb={
                    name: next((ep for ep,v in enumerate(vals.values()) if v <= 1), None)
                    for name,vals in (("flat",old),("exp",new))},
                flat_final_bpb=base["estimated_bits_per_byte"], exp_final_bpb=exp["estimated_bits_per_byte"],
                delta_bpb=delta, estimated_body_delta_bytes=delta*exp["bytes"]/8,
                flat_accuracy=base["top1_accuracy"], exp_accuracy=exp["top1_accuracy"],
                train_seconds=exp["train_elapsed_s"], checkpoint_check=check,
                scope="In-sample prediction bits per original byte; no arithmetic archive or model bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik9"))
    args = parser.parse_args()
    result = compare(args.baseline, args.replay, args.corpus)
    with (args.replay / "comparison.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "epoch_bpb"}, indent=2))
    print([r for r in result["epoch_bpb"] if r["epoch"] % 10 == 0])
