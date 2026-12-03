import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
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

from experiments.byte_transformer.optimizers import (
    make_optimizer,
    optimizer_details,
    optimizer_group_counts,
)

from .model import HNet, smooth_scan
from .router_decay import (
    apply_router_coefficients,
    make_router_adamw,
    router_coefficients,
)
from .tracking import batch_metrics_for_step, diagnostic_metrics, local_trackio

CONTEXT = 64
BATCH_SIZE = 16


def epoch_batches(n, epochs, bs, rng):
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            yield perm[start : start + bs]


def build_xy(data, context, device):
    row_count = (len(data) + context - 1) // context
    padded = np.full((row_count, context), -100, dtype=np.int64)
    padded.reshape(-1)[: len(data)] = np.frombuffer(data, dtype=np.uint8).copy()
    y = torch.from_numpy(padded).long().to(device)
    x = torch.zeros_like(y)
    x[:, 0] = 0
    x[:, 1:] = y[:, :-1].clamp_min(0)
    return x, y


def classification_sums(logits, batch_y, b):
    valid = batch_y != -100
    ce = F.cross_entropy(
        logits.flatten(0, 1),
        batch_y.flatten(),
        reduction="sum",
        ignore_index=-100,
    )
    correct = ((logits.argmax(-1) == batch_y) & valid).sum()
    boundary_count = (b & valid).sum()
    return ce, correct, boundary_count, valid.sum()


def objective_parts(logits, p, b, batch_y, mask_padding, target_bytes=4):
    if mask_padding:
        valid = (batch_y != -100).to(dtype=p.dtype)
        valid_count = valid.sum()
        ce = F.cross_entropy(logits.flatten(0, 1), batch_y.flatten(), ignore_index=-100)
        r = (b.to(dtype=p.dtype) * valid).sum() / valid_count
        s = (p * valid).sum() / valid_count
    else:
        ce = F.cross_entropy(logits.flatten(0, 1), batch_y.flatten())
        r = b.float().mean()
        s = p.mean()
    ratio = target_bytes * r * s + target_bytes / (target_bytes - 1) * (1 - r) * (1 - s)
    return ce, ratio


def parse_args():
    parser = argparse.ArgumentParser(
        description="Overfit a small enwik9 slice and measure in-sample prediction."
    )
    parser.add_argument("--offset", type=int, default=200_000_000)
    parser.add_argument("--bytes", type=int, default=4096, dest="nbytes")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--target-bytes", type=int, default=None)
    parser.add_argument("--smoothing", choices=("loop", "scan"), default="loop")
    parser.add_argument("--optimizer", choices=("adamw", "anvil2-only"), default="adamw")
    parser.add_argument("--router-decay", choices=("legacy", "fixed", "eta2"), default="legacy")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--steps", type=int, default=None)
    schedule.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--probe-blocks", type=int, default=None)
    parser.add_argument("--train-log-every", type=int, default=10)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument(
        "--trackio", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    explicit_target_bytes = args.target_bytes is not None
    if args.target_bytes is None:
        args.target_bytes = 4
    if args.steps is None and args.epochs is None:
        args.steps = 2000
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    if args.nbytes <= 0:
        parser.error("--bytes must be positive")
    if args.context <= 0:
        parser.error("--context must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.target_bytes <= 1:
        parser.error("--target-bytes must be greater than 1")
    if args.router_decay != "legacy" and args.optimizer != "adamw":
        parser.error("--router-decay fixed/eta2 requires --optimizer adamw")
    if explicit_target_bytes and args.target_bytes > args.context:
        parser.error("explicit --target-bytes must not exceed --context")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.probe_blocks is not None and args.probe_blocks <= 0:
        parser.error("--probe-blocks must be positive")
    if args.eval_every <= 0:
        parser.error("--eval-every must be positive")
    if args.train_log_every < 0:
        parser.error("--train-log-every must be nonnegative")
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.output_dir = Path("runs/hnet") / f"predict-{stamp}"
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    return args


def synchronize_if_needed(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def diagnostic_step(step, steps, eval_every):
    return step == 0 or step == 1 or step % eval_every == 0 or step == steps


def run(args, log_diagnostic):
    device = resolve_device("auto")
    amp = train_autocast(device, args.precision)

    overall_start = perf_counter()
    with open("data/enwik9", "rb") as corpus:
        corpus.seek(args.offset)
        data = corpus.read(args.nbytes)
    if len(data) != args.nbytes:
        raise SystemExit(
            f"short read: requested {args.nbytes} bytes at offset {args.offset}, "
            f"got {len(data)}"
        )

    config = {
        "context": args.context,
        "width": 256,
        "heads": 4,
        "inner_layers": 4,
    }
    torch.manual_seed(42)
    model = HNet(**config).to(device)
    if args.smoothing == "scan":
        model.smooth = smooth_scan
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    step0_path = args.output_dir / "step0.pt"
    trained_path = args.output_dir / "trained.pt"

    x, y = build_xy(data, args.context, device)
    target_count = len(data)
    row_count = len(y)
    padding_count = row_count * args.context - len(data)
    partial_row_index = row_count - 1 if padding_count else None
    steps_per_epoch = (row_count + args.batch_size - 1) // args.batch_size
    epoch_mode = args.epochs is not None
    total_steps = args.epochs * steps_per_epoch if epoch_mode else args.steps
    if args.router_decay == "legacy":
        opt = make_optimizer(model, args.optimizer, total_steps=total_steps)
    else:
        opt = make_router_adamw(model)
    group_counts = optimizer_group_counts(model, args.optimizer)
    torch.save(
        {
            "config": config,
            "model": model.state_dict(),
            "smoothing": args.smoothing,
            "optimizer": args.optimizer,
            "target_bytes": args.target_bytes,
            "router_decay": args.router_decay,
            "train_precision": args.precision,
            "eval_precision": "fp32",
        },
        step0_path,
    )
    eval_batch_rows = max(1, min(64, 4096 // args.context))

    probe_x = None
    probe_y = None
    if args.probe_blocks is not None:
        probe_count = min(args.probe_blocks, row_count)
        probe_indices = np.sort(
            np.random.default_rng(123).choice(
                row_count, size=probe_count, replace=False
            )
        )
        probe_index_tensor = torch.as_tensor(
            probe_indices, dtype=torch.long, device=device
        )
        probe_x = x[probe_index_tensor].clone()
        probe_y = y[probe_index_tensor].clone()

    default_legacy_eval = (
        not epoch_mode
        and probe_x is None
        and padding_count == 0
        and args.context == CONTEXT
        and args.batch_size == BATCH_SIZE
        and not args.save_probs
    )
    optimized_eval = not default_legacy_eval

    def evaluate_full_legacy():
        model.eval()
        ce_total = 0.0
        correct = 0
        boundary_count = 0
        with torch.no_grad():
            for start in range(0, row_count, BATCH_SIZE):
                batch_x = x[start : start + BATCH_SIZE]
                batch_y = y[start : start + BATCH_SIZE]
                logits, _, b = model(batch_x)
                ce_total += F.cross_entropy(
                    logits.flatten(0, 1), batch_y.flatten(), reduction="sum"
                ).item()
                correct += int((logits.argmax(-1) == batch_y).sum().item())
                boundary_count += int(b.sum().item())
        model.train()
        return (
            ce_total / target_count / math.log(2),
            correct / target_count,
            target_count / boundary_count,
            target_count,
        )

    def evaluate_optimized(eval_x, eval_y, capture_probabilities=False):
        model.eval()
        ce_parts = []
        correct_parts = []
        boundary_parts = []
        valid_parts = []
        saved = []
        with torch.no_grad():
            for start in range(0, len(eval_y), eval_batch_rows):
                batch_x = eval_x[start : start + eval_batch_rows]
                batch_y = eval_y[start : start + eval_batch_rows]
                logits, _, b = model(batch_x)
                ce, correct, boundary_count, valid_count = classification_sums(
                    logits, batch_y, b
                )
                ce_parts.append(ce)
                correct_parts.append(correct)
                boundary_parts.append(boundary_count)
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
        boundary_count = int(torch.stack(boundary_parts).cpu().double().sum().item())
        evaluated_bytes = int(torch.stack(valid_parts).cpu().double().sum().item())
        probabilities = np.concatenate(saved) if capture_probabilities else None
        model.train()
        return (
            ce_total / evaluated_bytes / math.log(2),
            correct / evaluated_bytes,
            evaluated_bytes / boundary_count,
            evaluated_bytes,
            probabilities,
        )

    diagnostics_path = args.output_dir / "diagnostics.csv"
    diagnostics_rows = []
    final_hnet_probabilities = None

    def diagnostic_scope(step):
        if step == 0 or step == total_steps:
            return "full"
        if epoch_mode and step % steps_per_epoch == 0:
            return "full"
        if probe_x is not None:
            return "probe"
        return "full"

    def write_diagnostic(csv_file, writer, step, elapsed, batch_metrics=None):
        nonlocal final_hnet_probabilities
        scope = diagnostic_scope(step)
        capture = args.save_probs and step == total_steps and scope == "full"
        if optimized_eval:
            eval_x, eval_y = (x, y) if scope == "full" else (probe_x, probe_y)
            (
                bpb,
                accuracy,
                bytes_per_chunk,
                evaluated_bytes,
                probabilities,
            ) = evaluate_optimized(eval_x, eval_y, capture)
            if capture:
                final_hnet_probabilities = probabilities
        else:
            bpb, accuracy, bytes_per_chunk, evaluated_bytes = evaluate_full_legacy()
        if not all(
            math.isfinite(value) for value in (bpb, accuracy, bytes_per_chunk)
        ):
            raise FloatingPointError(
                f"non-finite diagnostic at step {step}: bpb={bpb} "
                f"accuracy={accuracy} bytes_per_chunk={bytes_per_chunk}"
            )
        router_values = {}
        if args.router_decay != "legacy":
            coefficients = router_coefficients(
                max(step, 1), total_steps, args.router_decay
            )
            router_values = {
                "router_q_norm": float(model.q.weight.norm().item()),
                "router_k_norm": float(model.k.weight.norm().item()),
                "router_lr": coefficients["lr"],
                "router_wd": coefficients["weight_decay"],
                "router_shrink": coefficients["shrink"],
            }
        row = [step, elapsed, bpb, accuracy, bytes_per_chunk, scope, evaluated_bytes]
        writer.writerow(
            [
                step,
                f"{elapsed:.6f}",
                f"{bpb:.6f}",
                f"{accuracy:.6f}",
                f"{bytes_per_chunk:.6f}",
                scope,
                evaluated_bytes,
                f"{router_values.get('router_q_norm', 0.0):.8f}" if router_values else "",
                f"{router_values.get('router_k_norm', 0.0):.8f}" if router_values else "",
                f"{router_values.get('router_lr', 0.0):.10f}" if router_values else "",
                f"{router_values.get('router_wd', 0.0):.10f}" if router_values else "",
                f"{router_values.get('router_shrink', 0.0):.10f}" if router_values else "",
            ]
        )
        csv_file.flush()
        diagnostics_rows.append(row)
        print(
            f"step {step}: scope={scope} evaluated_bytes={evaluated_bytes} "
            f"elapsed={elapsed:.3f}s bpb={bpb:.6f} "
            f"accuracy={accuracy:.6f} bytes/chunk={bytes_per_chunk:.6f}",
            flush=True,
        )
        log_diagnostic(
            diagnostic_metrics(
                scope, bpb, accuracy, bytes_per_chunk, elapsed, evaluated_bytes
            )
            | (batch_metrics or {})
            | router_values,
            step=step,
        )

    rng = np.random.default_rng(42)
    train_elapsed = 0.0
    sampled_padding = 0
    segment_start = perf_counter()
    model.train()
    with diagnostics_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "step",
                "elapsed_s",
                "train_slice_bpb",
                "top1_accuracy",
                "bytes_per_chunk",
                "scope",
                "evaluated_bytes",
                "router_q_norm",
                "router_k_norm",
                "router_lr",
                "router_wd",
                "router_shrink",
            ]
        )
        write_diagnostic(csv_file, writer, 0, 0.0)
        segment_start = perf_counter()
        epoch_iterator = (
            epoch_batches(row_count, args.epochs, args.batch_size, rng)
            if epoch_mode
            else None
        )
        for step in range(1, total_steps + 1):
            if epoch_mode:
                batch_indices = next(epoch_iterator)
            else:
                batch_indices = rng.integers(0, row_count, size=args.batch_size)
            batch_has_partial = partial_row_index is not None and bool(
                np.any(batch_indices == partial_row_index)
            )
            if batch_has_partial:
                sampled_padding += padding_count * int(
                    np.count_nonzero(batch_indices == partial_row_index)
                )
            idx = torch.as_tensor(batch_indices, device=device)
            batch_y = y[idx]
            with amp:
                logits, p, b = model(x[idx])
                ce, ratio = objective_parts(
                    logits.float(),
                    p.float(),
                    b,
                    batch_y,
                    mask_padding=batch_has_partial,
                    target_bytes=args.target_bytes,
                )
            batch_metrics = batch_metrics_for_step(
                args.trackio, args.train_log_every, step, ce
            )
            opt.zero_grad(set_to_none=True)
            (ce + 0.03 * ratio).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            if args.router_decay != "legacy":
                apply_router_coefficients(opt, step, total_steps, args.router_decay)
            opt.step()

            is_epoch_boundary = epoch_mode and step % steps_per_epoch == 0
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
            "smoothing": args.smoothing,
            "optimizer": args.optimizer,
            "target_bytes": args.target_bytes,
            "router_decay": args.router_decay,
            "train_precision": args.precision,
            "eval_precision": "fp32",
        },
        trained_path,
    )

    probabilities_path = None
    if args.save_probs:
        if final_hnet_probabilities is None:
            raise RuntimeError(
                "final full evaluation did not capture HNet probabilities"
            )
        if final_hnet_probabilities.shape != (len(data),):
            raise RuntimeError(
                "captured HNet probability shape mismatch: "
                f"{final_hnet_probabilities.shape}, expected ({len(data)},)"
            )
        probabilities_path = args.output_dir / "hnet-probs.npy"
        np.save(probabilities_path, final_hnet_probabilities)

    fig, ax = plt.subplots()
    for scope, marker in (("full", "o"), ("probe", "x")):
        rows = [row for row in diagnostics_rows if row[5] == scope]
        if rows:
            ax.plot(
                [row[0] for row in rows],
                [row[2] for row in rows],
                marker=marker,
                label=scope,
            )
    ax.set_xlabel("Training step")
    ax.set_ylabel("In-sample train slice bits/byte")
    ax.set_title("H-Net memorization diagnostics")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(args.output_dir / "diagnostics.png")
    plt.close(fig)

    (args.output_dir / "original.bin").write_bytes(data)
    original_sha256 = hashlib.sha256(data).hexdigest()
    schedule = "epochs" if epoch_mode else "random_steps"
    if epoch_mode:
        effective_targets = args.epochs * len(data)
    else:
        effective_targets = (
            total_steps * args.batch_size * args.context - sampled_padding
        )
    summary = {
        "workflow": "prediction",
        "slice": [args.offset, args.offset + args.nbytes],
        "bytes": len(data),
        "original_sha256": original_sha256,
        "steps": total_steps,
        "epochs": args.epochs,
        "schedule": schedule,
        "eval_cadence": args.eval_every,
        "probe_blocks": args.probe_blocks,
        "train_log_every": args.train_log_every,
        "context": args.context,
        "batch_size": args.batch_size,
        "target_bytes": args.target_bytes,
        "smoothing": args.smoothing,
        "config": config,
        "parameters": parameter_count,
        "optimizer": args.optimizer,
        "router_decay": args.router_decay,
        "train_precision": args.precision,
        "eval_precision": "fp32",
        "router_lr_range": [3e-4, 3e-5] if args.router_decay != "legacy" else None,
        "router_reference_weight_decay": 0.01 if args.router_decay != "legacy" else None,
        "router_final_stats": (
            {
                "q_norm": float(model.q.weight.norm().item()),
                "k_norm": float(model.k.weight.norm().item()),
                **router_coefficients(total_steps, total_steps, args.router_decay),
            }
            if args.router_decay != "legacy"
            else None
        ),
        "nominal_lr": 3e-4,
        "optimizer_details": optimizer_details(args.optimizer),
        **group_counts,
        "device": str(device),
        "train_elapsed_s": train_elapsed,
        "overall_elapsed_s": perf_counter() - overall_start,
        "effective_targets": effective_targets,
        "targets_per_s": effective_targets / train_elapsed,
        "estimated_bits_per_byte": diagnostics_rows[-1][2],
        "top1_accuracy": diagnostics_rows[-1][3],
        "bytes_per_chunk": diagnostics_rows[-1][4],
    }
    if probabilities_path is not None:
        summary["hnet_probabilities"] = str(probabilities_path)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"estimated in-sample bits/byte: {summary['estimated_bits_per_byte']:.6f}")
    print(f"top1 accuracy: {summary['top1_accuracy']:.6f}")
    print(f"bytes/chunk: {summary['bytes_per_chunk']:.6f}")
    print(f"training elapsed: {train_elapsed:.6f}s")
    print(f"overall elapsed: {summary['overall_elapsed_s']:.6f}s")
    print(f"throughput: {summary['targets_per_s']:.2f} targets/s")


def main():
    args = parse_args()
    print(f"output directory: {args.output_dir}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    row_count = (args.nbytes + args.context - 1) // args.context
    steps_per_epoch = (row_count + args.batch_size - 1) // args.batch_size
    configured_steps = (
        args.epochs * steps_per_epoch if args.epochs is not None else args.steps
    )
    metadata_config = {
        "context": args.context,
        "width": 256,
        "heads": 4,
        "inner_layers": 4,
    }
    group_counts = optimizer_group_counts(HNet(**metadata_config), args.optimizer)
    tracking_config = {
        "context": args.context,
        "batch_size": args.batch_size,
        "target_bytes": args.target_bytes,
        "lr": 3e-4,
        "optimizer": args.optimizer,
        "router_decay": args.router_decay,
        "train_precision": args.precision,
        "eval_precision": "fp32",
        "router_lr_range": [3e-4, 3e-5] if args.router_decay != "legacy" else None,
        "router_reference_weight_decay": 0.01 if args.router_decay != "legacy" else None,
        "optimizer_details": optimizer_details(args.optimizer),
        **group_counts,
        "offset": args.offset,
        "bytes": args.nbytes,
        "steps": configured_steps,
        "epochs": args.epochs,
        "smoothing": args.smoothing,
        "eval_cadence": args.eval_every,
        "probe_blocks": args.probe_blocks,
        "train_log_every": args.train_log_every,
        "save_probs": args.save_probs,
    }
    with local_trackio(
        args.trackio, name=args.output_dir.name, config=tracking_config
    ) as log_diagnostic:
        run(args, log_diagnostic)


if __name__ == "__main__":
    main()
