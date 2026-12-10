import argparse
import csv
import hashlib
import math
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from train import resolve_device

from experiments.precision import train_autocast

from experiments.hnet.memorize import build_xy, epoch_batches, synchronize_if_needed
from experiments.hnet.tracking import local_trackio

from .anvil2 import Anvil2
from .finalize_mixer import finalize, publish_json
from .model import ByteTransformer
from .optimizers import (
    make_optimizer,
    matrix_parameters_and_freeze,
    optimizer_details,
    optimizer_group_counts,
)
from .ppm_features import get_feature_cache


def byte_classification_sums(logits, batch_y):
    valid = batch_y != -100
    ce = F.cross_entropy(
        logits.flatten(0, 1),
        batch_y.flatten(),
        reduction="sum",
        ignore_index=-100,
    )
    correct = ((logits.argmax(-1) == batch_y) & valid).sum()
    return ce, correct, valid.sum()


class PPMFeatureProvider:
    def __init__(self, path, byte_count, context, device):
        self.features = np.memmap(
            path, dtype=np.uint8, mode="r", shape=(byte_count, 256)
        )
        self.byte_count = byte_count
        self.context = context
        self.device = device

    def rows(self, indices):
        output = np.full((len(indices), self.context, 256), 64, dtype=np.uint8)
        for destination, row in enumerate(indices):
            row = int(row)
            start = row * self.context
            end = min(start + self.context, self.byte_count)
            if start < end:
                output[destination, : end - start] = self.features[start:end]
        return torch.from_numpy(output).to(self.device)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train byte Transformer prediction variants on an enwik9 slice."
    )
    parser.add_argument("--variant", choices=("plain", "ppm", "inkling-kv", "rope", "rope-gdn2"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=990_000_000)
    parser.add_argument("--bytes", type=int, default=10_000_000, dest="nbytes")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--defer-mixer", action="store_true",
                        help="write training.json and the exports for a separate CPU mixer")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr-schedule", choices=("flat", "exp", "cosine"), default="flat",
                        help="flat uses 3e-4, exp and cosine decay from 1e-3 to 5e-5")
    parser.add_argument("--cautious-decay", action="store_true",
                        help="ANVIL only: gate decay by the final update rather than the slow gradient")
    parser.add_argument(
        "--optimizer", choices=("adamw", "muon-only", "anvil2-only"), default="adamw"
    )
    parser.add_argument(
        "--anvil-spectral-precision", choices=("bf16", "fp16"), default="bf16",
        help="Use normalized FP16 spectral maps for ANVIL II on CUDA",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--probe-blocks", type=int, default=64)
    parser.add_argument("--train-log-every", type=int, default=10)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument(
        "--trackio", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    if args.cautious_decay and args.optimizer != "anvil2-only":
        parser.error("--cautious-decay requires --optimizer anvil2-only")
    if args.anvil_spectral_precision == "fp16" and args.optimizer != "anvil2-only":
        parser.error("--anvil-spectral-precision fp16 requires --optimizer anvil2-only")
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    for name in ("nbytes", "context", "layers", "batch_size", "epochs", "eval_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.probe_blocks <= 0:
        parser.error("--probe-blocks must be positive")
    if args.train_log_every < 0:
        parser.error("--train-log-every must be nonnegative")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    return args


def diagnostic_step(step, steps, eval_every):
    return step == 0 or step == 1 or step % eval_every == 0 or step == steps


def update_lr(schedule: str, step: int, total_steps: int, *,
              start_lr: float = 1e-3, end_lr: float = 5e-5) -> float:
    """Base LR for a one-based optimizer update, not a diagnostic or epoch."""
    if not 1 <= step <= total_steps:
        raise ValueError("optimizer step outside training run")
    if schedule == "flat":
        return 3e-4
    if schedule not in ("exp", "cosine"):
        raise ValueError(f"unknown LR schedule: {schedule}")
    if step == 1:
        return start_lr
    if step == total_steps:
        return end_lr
    progress = (step - 1) / (total_steps - 1)
    if schedule == "cosine":
        return end_lr + (start_lr - end_lr) * (1 + math.cos(math.pi * progress)) / 2
    return start_lr * (end_lr / start_lr) ** progress


def lr_metadata(
    optimizer, schedule, steps, *, cautious_decay=False, anvil_spectral_precision="bf16",
):
    start = update_lr(schedule, 1, steps)
    end = update_lr(schedule, steps, steps)
    details = optimizer_details(
        optimizer, cautious_decay=cautious_decay,
        anvil_spectral_precision=anvil_spectral_precision,
    )
    if schedule != "flat":
        details.pop("flat_lr", None)
    return dict(nominal_lr=start, lr_schedule=dict(name=schedule, first_update_lr=start,
                last_update_lr=end, updates=steps), optimizer_details=details)


def trackio_metrics(scope, bpb, accuracy, elapsed, evaluated_bytes):
    return {
        f"{scope}/bits_per_byte": bpb,
        f"{scope}/top1_accuracy": accuracy,
        "training_elapsed_s": elapsed,
        "evaluated_bytes": evaluated_bytes,
    }


def batch_metrics_for_step(enabled, every, step, ce):
    if not enabled or every == 0 or not (step == 1 or step % every == 0):
        return None
    return {"train/batch_bits_per_byte": ce.detach().item() / math.log(2)}


def run(args, log_diagnostic):
    device = resolve_device("auto")
    amp = train_autocast(device, args.precision)
    anvil_spectral_precision = getattr(args, "anvil_spectral_precision", "bf16")
    if anvil_spectral_precision == "fp16" and device.type != "cuda":
        raise RuntimeError("FP16 ANVIL II spectral maps require a CUDA GPU")
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    overall_start = perf_counter()
    with open("data/enwik9", "rb") as corpus:
        corpus.seek(args.offset)
        data = corpus.read(args.nbytes)
    if len(data) != args.nbytes:
        raise SystemExit(
            f"short read: requested {args.nbytes} bytes at offset {args.offset}, "
            f"got {len(data)}"
        )
    original_sha256 = hashlib.sha256(data).hexdigest()

    feature_status = "not_used"
    feature_elapsed = 0.0
    feature_provider = None
    feature_cache_path = None
    if args.variant == "ppm":
        feature_cache_path, feature_status, feature_elapsed = get_feature_cache(
            data, Path("runs/byte_transformer/cache")
        )
        print(
            f"ppm feature cache: {feature_status} "
            f"elapsed={feature_elapsed:.3f}s path={feature_cache_path}",
            flush=True,
        )
        feature_provider = PPMFeatureProvider(
            feature_cache_path, len(data), args.context, device
        )

    config = {
        "context": args.context,
        "width": 256,
        "heads": 4,
        "layers": args.layers,
        "ppm_input": args.variant == "ppm",
        "kv_taps": 4 if args.variant == "inkling-kv" else 0,
        "position_encoding": (
            "rope" if args.variant in ("rope", "rope-gdn2") else "learned"
        ),
        "mixer": "gdn2" if args.variant == "rope-gdn2" else "attention",
    }
    torch.manual_seed(42)
    model = ByteTransformer(**config).to(device)
    initial_row_count = (len(data) + args.context - 1) // args.context
    initial_steps_per_epoch = (
        initial_row_count + args.batch_size - 1
    ) // args.batch_size
    initial_total_steps = args.epochs * initial_steps_per_epoch
    cautious_decay = getattr(args, "cautious_decay", False)
    schedule = getattr(args, "lr_schedule", "flat")
    opt = make_optimizer(
        model, args.optimizer, total_steps=initial_total_steps,
        cautious_decay=cautious_decay,
        anvil_spectral_precision=anvil_spectral_precision,
    )
    train_forward = torch.compile(model, fullgraph=True, dynamic=False) if args.compile_model else model
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    group_counts = optimizer_group_counts(model, args.optimizer)

    torch.save(
        {
            "config": config,
            "model": model.state_dict(),
            "variant": args.variant,
            "optimizer": args.optimizer,
            "train_precision": args.precision,
            "eval_precision": "fp32",
        },
        args.output_dir / "step0.pt",
    )

    x, y = build_xy(data, args.context, device)
    row_count = len(y)
    steps_per_epoch = (row_count + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_epoch
    eval_batch_rows = max(1, min(64, 4096 // args.context))

    probe_count = min(args.probe_blocks, row_count)
    probe_indices = np.sort(
        np.random.default_rng(123).choice(row_count, size=probe_count, replace=False)
    )
    probe_index_tensor = torch.as_tensor(probe_indices, dtype=torch.long, device=device)
    probe_x = x[probe_index_tensor].clone()
    probe_y = y[probe_index_tensor].clone()
    probe_features = (
        feature_provider.rows(probe_indices) if feature_provider is not None else None
    )

    def evaluate(scope, capture_probabilities=False):
        model.eval()
        ce_parts = []
        correct_parts = []
        valid_parts = []
        saved = []
        row_total = row_count if scope == "full" else len(probe_indices)
        with torch.no_grad():
            for start in range(0, row_total, eval_batch_rows):
                end = min(start + eval_batch_rows, row_total)
                if scope == "full":
                    batch_x = x[start:end]
                    batch_y = y[start:end]
                    batch_features = (
                        feature_provider.rows(np.arange(start, end))
                        if feature_provider is not None
                        else None
                    )
                else:
                    batch_x = probe_x[start:end]
                    batch_y = probe_y[start:end]
                    batch_features = (
                        probe_features[start:end]
                        if probe_features is not None
                        else None
                    )
                logits = model(batch_x, batch_features)
                ce, correct, valid_count = byte_classification_sums(logits, batch_y)
                ce_parts.append(ce)
                correct_parts.append(correct)
                valid_parts.append(valid_count)
                if capture_probabilities:
                    chosen = (
                        F.log_softmax(logits, dim=-1)
                        .gather(-1, batch_y.clamp_min(0).unsqueeze(-1))
                        .squeeze(-1)
                    )
                    saved.append(
                        chosen[batch_y != -100].detach().cpu().double().exp().numpy()
                    )
        ce_total = torch.stack(ce_parts).cpu().double().sum().item()
        correct = int(torch.stack(correct_parts).cpu().double().sum().item())
        evaluated_bytes = int(torch.stack(valid_parts).cpu().double().sum().item())
        probabilities = np.concatenate(saved) if capture_probabilities else None
        model.train()
        return (
            ce_total / evaluated_bytes / math.log(2),
            correct / evaluated_bytes,
            evaluated_bytes,
            probabilities,
        )

    diagnostics_rows = []
    final_probabilities = None

    def diagnostic_scope(step):
        if step == 0 or step == total_steps:
            return "full"
        if step % steps_per_epoch == 0:
            return "full"
        return "probe"

    def write_diagnostic(csv_file, writer, step, elapsed, batch_metrics=None):
        nonlocal final_probabilities
        scope = diagnostic_scope(step)
        capture = step == total_steps and scope == "full"
        bpb, accuracy, evaluated_bytes, probabilities = evaluate(scope, capture)
        if capture:
            final_probabilities = probabilities
        if not math.isfinite(bpb) or not math.isfinite(accuracy):
            raise FloatingPointError(
                f"non-finite diagnostic at step {step}: bpb={bpb} accuracy={accuracy}"
            )
        row = [step, elapsed, bpb, accuracy, scope, evaluated_bytes]
        writer.writerow(
            [
                step,
                f"{elapsed:.6f}",
                f"{bpb:.6f}",
                f"{accuracy:.6f}",
                scope,
                evaluated_bytes,
                opt.param_groups[0]["lr"] if step else "",
            ]
        )
        csv_file.flush()
        diagnostics_rows.append(row)
        print(
            f"step {step}: scope={scope} evaluated_bytes={evaluated_bytes} "
            f"elapsed={elapsed:.3f}s bpb={bpb:.6f} accuracy={accuracy:.6f}",
            flush=True,
        )
        log_diagnostic(
            trackio_metrics(scope, bpb, accuracy, elapsed, evaluated_bytes)
            | (batch_metrics or {}),
            step=step,
        )

    rng = np.random.default_rng(42)
    train_elapsed = 0.0
    segment_start = perf_counter()
    model.train()
    diagnostics_path = args.output_dir / "diagnostics.csv"
    with diagnostics_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "step",
                "elapsed_s",
                "train_slice_bpb",
                "top1_accuracy",
                "scope",
                "evaluated_bytes",
                "update_lr",
            ]
        )
        write_diagnostic(csv_file, writer, 0, 0.0)
        segment_start = perf_counter()
        epoch_iterator = epoch_batches(row_count, args.epochs, args.batch_size, rng)
        for step in range(1, total_steps + 1):
            batch_indices = next(epoch_iterator)
            idx = torch.as_tensor(batch_indices, device=device)
            batch_x = x[idx]
            batch_y = y[idx]
            batch_features = (
                feature_provider.rows(batch_indices)
                if feature_provider is not None
                else None
            )
            with amp:
                # Keep the short final batch eager rather than compiling a second graph.
                forward = train_forward if len(batch_indices) == args.batch_size else model
                logits = forward(batch_x, batch_features)
                ce = F.cross_entropy(
                    logits.float().flatten(0, 1), batch_y.flatten(), ignore_index=-100
                )
            batch_metrics = batch_metrics_for_step(
                args.trackio, args.train_log_every, step, ce
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(ce).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            if schedule != "flat":
                lr = update_lr(schedule, step, total_steps)
                for group in opt.param_groups:
                    group["lr"] = lr
            scaler.step(opt)
            scaler.update()

            is_epoch_boundary = step % steps_per_epoch == 0
            if diagnostic_step(step, total_steps, args.eval_every) or is_epoch_boundary:
                synchronize_if_needed(device)
                train_elapsed += perf_counter() - segment_start
                write_diagnostic(
                    csv_file, writer, step, train_elapsed, batch_metrics=batch_metrics
                )
                segment_start = perf_counter()
            elif batch_metrics is not None:
                log_diagnostic(batch_metrics, step=step)

    torch.save(
        {
            "config": config,
            "model": model.state_dict(),
            "variant": args.variant,
            "optimizer": args.optimizer,
            "train_precision": args.precision,
            "eval_precision": "fp32",
        },
        args.output_dir / "trained.pt",
    )

    if final_probabilities is None or final_probabilities.shape != (len(data),):
        raise RuntimeError("final probability capture missing or has wrong shape")
    probabilities_path = args.output_dir / "probs.npy"
    np.save(probabilities_path, final_probabilities)

    fig, ax = plt.subplots()
    for scope, marker in (("full", "o"), ("probe", "x")):
        rows = [row for row in diagnostics_rows if row[4] == scope]
        if rows:
            ax.plot(
                [row[0] for row in rows],
                [row[2] for row in rows],
                marker=marker,
                label=scope,
            )
    ax.set_xlabel("Training step")
    ax.set_ylabel("In-sample train slice bits/byte")
    ax.set_title(f"Byte Transformer {args.variant} diagnostics")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(args.output_dir / "diagnostics.png")
    plt.close(fig)

    (args.output_dir / "original.bin").write_bytes(data)

    effective_targets = args.epochs * len(data)
    summary = {
        "workflow": "prediction",
        "model": "byte_transformer",
        "variant": args.variant,
        "slice": [args.offset, args.offset + len(data)],
        "bytes": len(data),
        "original_sha256": original_sha256,
        "steps": total_steps,
        "epochs": args.epochs,
        "eval_cadence": args.eval_every,
        "probe_blocks": args.probe_blocks,
        "train_log_every": args.train_log_every,
        "context": args.context,
        "batch_size": args.batch_size,
        "config": config,
        "parameters": parameter_count,
        "compiled_full_training_batches": args.compile_model,
        "optimizer": args.optimizer,
        "train_precision": args.precision,
        "eval_precision": "fp32",
        **lr_metadata(
            args.optimizer, schedule, total_steps, cautious_decay=cautious_decay,
            anvil_spectral_precision=anvil_spectral_precision,
        ),
        "adjust_lr_fn": "match_rms_adamw" if args.optimizer == "muon-only" else None,
        **group_counts,
        "device": str(device),
        "feature_cache": str(feature_cache_path) if feature_cache_path else None,
        "feature_cache_status": feature_status,
        "feature_elapsed_s": feature_elapsed,
        "train_elapsed_s": train_elapsed,
        "probability_values_sha256": hashlib.sha256(final_probabilities).hexdigest(),
        "effective_targets": effective_targets,
        "targets_per_s": effective_targets / train_elapsed,
        "estimated_bits_per_byte": diagnostics_rows[-1][2],
        "top1_accuracy": diagnostics_rows[-1][3],
        "probabilities": str(probabilities_path),
    }
    summary["training_stage_elapsed_s"] = perf_counter() - overall_start
    publish_json(args.output_dir / "training.json", summary)

    print(f"estimated in-sample bits/byte: {summary['estimated_bits_per_byte']:.6f}")
    print(f"top1 accuracy: {summary['top1_accuracy']:.6f}")
    print(f"training elapsed: {train_elapsed:.6f}s")
    print(f"feature elapsed: {feature_elapsed:.6f}s")
    print(f"throughput: {summary['targets_per_s']:.2f} targets/s")
    if args.defer_mixer:
        print("Training export complete; mixer deferred.")
    else:
        completed = finalize(args.output_dir, execution="inline")
        print(f"mixture elapsed: {completed['mixture_elapsed_s']:.6f}s")
        print(f"overall elapsed: {completed['overall_elapsed_s']:.6f}s")


def tracking_name(args):
    return args.output_dir.name


def main():
    args = parse_args()
    print(f"output directory: {args.output_dir}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    row_count = (args.nbytes + args.context - 1) // args.context
    steps_per_epoch = (row_count + args.batch_size - 1) // args.batch_size
    metadata_config = {
        "context": args.context,
        "width": 256,
        "heads": 4,
        "layers": args.layers,
        "ppm_input": args.variant == "ppm",
        "kv_taps": 4 if args.variant == "inkling-kv" else 0,
        "position_encoding": (
            "rope" if args.variant in ("rope", "rope-gdn2") else "learned"
        ),
        "mixer": "gdn2" if args.variant == "rope-gdn2" else "attention",
    }
    group_counts = optimizer_group_counts(
        ByteTransformer(**metadata_config), args.optimizer
    )
    config = {
        "variant": args.variant,
        "layers": args.layers,
        "compiled_full_training_batches": args.compile_model,
        "kv_taps": 4 if args.variant == "inkling-kv" else 0,
        "position_encoding": (
            "rope" if args.variant in ("rope", "rope-gdn2") else "learned"
        ),
        "mixer": "gdn2" if args.variant == "rope-gdn2" else "attention",
        "context": args.context,
        "batch_size": args.batch_size,
        "lr": update_lr(args.lr_schedule, 1, args.epochs * steps_per_epoch),
        **lr_metadata(
            args.optimizer, args.lr_schedule, args.epochs * steps_per_epoch,
            cautious_decay=args.cautious_decay,
            anvil_spectral_precision=args.anvil_spectral_precision,
        ),
        "optimizer": args.optimizer,
        "train_precision": args.precision,
        "eval_precision": "fp32",
        "adjust_lr_fn": "match_rms_adamw" if args.optimizer == "muon-only" else None,
        **group_counts,
        "offset": args.offset,
        "bytes": args.nbytes,
        "steps": args.epochs * steps_per_epoch,
        "epochs": args.epochs,
        "eval_cadence": args.eval_every,
        "probe_blocks": args.probe_blocks,
        "train_log_every": args.train_log_every,
    }
    with local_trackio(
        args.trackio, name=tracking_name(args), config=config
    ) as log_diagnostic:
        run(args, log_diagnostic)


if __name__ == "__main__":
    main()
