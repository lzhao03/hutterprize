import argparse
import csv
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

PROJECT = "hutter-hnet"
CLOUD_ENV_VARS = ("TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL")


def diagnostic_metrics(scope, bpb, accuracy, bytes_per_chunk, elapsed, evaluated_bytes):
    return {
        f"{scope}/bits_per_byte": bpb,
        f"{scope}/top1_accuracy": accuracy,
        f"{scope}/bytes_per_chunk": bytes_per_chunk,
        "training_elapsed_s": elapsed,
        "evaluated_bytes": evaluated_bytes,
    }


def batch_metrics_for_step(enabled, every, step, ce):
    if not enabled or every == 0 or not (step == 1 or step % every == 0):
        return None
    return {"train/batch_bits_per_byte": ce.detach().item() / math.log(2)}


@contextmanager
def local_trackio(enabled, name, config):
    if not enabled:
        yield lambda metrics, step: None
        return
    cloud_vars = [name for name in CLOUD_ENV_VARS if os.environ.get(name)]
    if cloud_vars:
        raise RuntimeError(
            "local Trackio refused cloud routing environment variables: "
            + ", ".join(cloud_vars)
        )
    import trackio

    trackio.init(
        project=PROJECT,
        name=name,
        config=config,
        capture_console=False,
        auto_log_gpu=False,
        auto_log_cpu=False,
    )

    def log(metrics, step):
        trackio.log(metrics, step=step)

    try:
        yield log
    finally:
        trackio.finish()


def tracking_config_from_summary(summary):
    return {
        "context": summary.get("context", 64),
        "batch_size": summary.get("batch_size", 16),
        "target_bytes": summary.get("target_bytes", 4),
        "lr": 3e-4,
        "optimizer": summary.get("optimizer", "adamw"),
        "router_decay": summary.get("router_decay", "legacy"),
        "train_precision": summary.get("train_precision", "fp32"),
        "eval_precision": summary.get("eval_precision", "fp32"),
        "router_lr_range": summary.get("router_lr_range"),
        "router_reference_weight_decay": summary.get("router_reference_weight_decay"),
        "offset": summary["slice"][0],
        "bytes": summary["bytes"],
        "steps": summary.get("steps"),
        "epochs": summary.get("epochs"),
        "smoothing": summary.get("smoothing", "loop"),
        "eval_cadence": summary.get("eval_cadence"),
    }


def replay_run(run_dir):
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    rows = list(csv.DictReader((run_dir / "diagnostics.csv").open()))
    name = f"{run_dir.name}-imported"
    with local_trackio(
        True, name=name, config=tracking_config_from_summary(summary)
    ) as log:
        for row in rows:
            log(
                diagnostic_metrics(
                    row["scope"],
                    float(row["train_slice_bpb"]),
                    float(row["top1_accuracy"]),
                    float(row["bytes_per_chunk"]),
                    float(row["elapsed_s"]),
                    int(row["evaluated_bytes"]),
                ),
                step=int(row["step"]),
            )
    return name, len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Replay an existing memorization diagnostics CSV into local Trackio."
    )
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    name, count = replay_run(args.run_dir)
    print(f"imported {count} diagnostic rows as Trackio run: {name}")


if __name__ == "__main__":
    main()
