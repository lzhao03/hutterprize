import argparse
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .model import HNet, smooth_scan

CONTEXT = 64
BATCH_SIZE = 16
BATCH_COUNT = 25
CHECKPOINTS = ("step0.pt", "trained.pt")
ORDERS = (("loop", "scan"), ("scan", "loop"), ("loop", "scan"), ("scan", "loop"))


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def objective_terms(model, batch):
    batch_x, batch_y = batch
    logits, p, b = model(batch_x)
    ce = F.cross_entropy(logits.flatten(0, 1), batch_y.flatten())
    r = b.float().mean()
    s = p.mean()
    ratio = 4 * r * s + 4 / 3 * (1 - r) * (1 - s)
    return logits, p, b, ce + 0.03 * ratio


def complete_step(model, optimizer, batch):
    logits, p, b, objective = objective_terms(model, batch)
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
    optimizer.step()
    return logits, p, b


def load_pair(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    models = {}
    optimizers = {}
    for name in ("loop", "scan"):
        model = HNet(**checkpoint["config"])
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        model.train()
        if name == "scan":
            model.smooth = smooth_scan
        models[name] = model
        optimizers[name] = torch.optim.AdamW(model.parameters(), lr=0.0)
    return checkpoint["config"], models, optimizers


def tensor_metrics(actual, expected):
    difference = (actual - expected).detach()
    max_abs = float(difference.abs().max().item())
    denominator = float(expected.detach().norm().item())
    relative_l2 = float(difference.norm().item()) / denominator if denominator else 0.0
    return max_abs, relative_l2


def correctness_check(models, batch):
    results = {}
    errors = []
    gradients = {}
    for name in ("loop", "scan"):
        model = models[name]
        for parameter in model.parameters():
            parameter.grad = None
        logits, p, b, objective = objective_terms(model, batch)
        objective.backward()
        results[name] = (logits, p, b)
        gradients[name] = {
            parameter_name: parameter.grad.detach().clone()
            for parameter_name, parameter in model.named_parameters()
        }

    loop_logits, loop_p, loop_b = results["loop"]
    scan_logits, scan_p, scan_b = results["scan"]
    logit_max_abs, logit_relative_l2 = tensor_metrics(scan_logits, loop_logits)
    prob_max_abs, prob_relative_l2 = tensor_metrics(scan_p, loop_p)
    for label, actual, expected, rtol, atol in (
        ("logits", scan_logits, loop_logits, 1e-4, 1e-4),
        ("router_probs", scan_p, loop_p, 1e-4, 1e-4),
    ):
        try:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        except AssertionError as error:
            errors.append(f"{label}: {error}")
    boundaries_exact = bool(torch.equal(scan_b, loop_b))
    if not boundaries_exact:
        errors.append("boundary booleans differ")

    gradient_entries = []
    worst_gradient = {"max_abs": 0.0, "relative_l2": 0.0, "parameter": None}
    for name, loop_gradient in gradients["loop"].items():
        scan_gradient = gradients["scan"][name]
        if loop_gradient is None or scan_gradient is None:
            if (loop_gradient is None) != (scan_gradient is None):
                errors.append(f"gradient presence differs at {name}")
            continue
        max_abs, relative_l2 = tensor_metrics(scan_gradient, loop_gradient)
        gradient_entries.append(
            {
                "parameter": name,
                "max_abs": max_abs,
                "relative_l2": relative_l2,
            }
        )
        if max_abs > worst_gradient["max_abs"]:
            worst_gradient = {
                "max_abs": max_abs,
                "relative_l2": relative_l2,
                "parameter": name,
            }
        try:
            torch.testing.assert_close(
                scan_gradient, loop_gradient, rtol=1e-3, atol=1e-4
            )
        except AssertionError as error:
            errors.append(f"gradient {name}: {error}")

    metrics = {
        "logits": {"max_abs": logit_max_abs, "relative_l2": logit_relative_l2},
        "router_probs": {"max_abs": prob_max_abs, "relative_l2": prob_relative_l2},
        "boundaries_exact": boundaries_exact,
        "worst_gradient": worst_gradient,
        "gradients": gradient_entries,
    }
    if errors:
        raise AssertionError(
            "smoothing correctness check failed; metrics="
            + json.dumps(metrics, indent=2)
            + "\nerrors=\n"
            + "\n".join(errors)
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark sequential and prefix-scan H-Net smoothing."
    )
    parser.add_argument("--run-dir", type=Path, default=Path("runs/hnet/memory-4k"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/hnet/smoothing-benchmark.json")
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"output already exists: {args.output}")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_note = "mps"
    else:
        device = torch.device("cpu")
        device_note = "cpu fallback because MPS is unavailable"
    if torch.get_default_dtype() != torch.float32:
        raise SystemExit("benchmark requires float32 default dtype")

    data = (args.run_dir / "original.bin").read_bytes()
    y = torch.tensor(list(data), dtype=torch.long).reshape(-1, CONTEXT).to(device)
    x = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
    rng = np.random.default_rng(42)
    batches = []
    for _ in range(BATCH_COUNT):
        indices = torch.as_tensor(
            rng.integers(0, len(y), size=BATCH_SIZE), device=device
        )
        batches.append((x[indices], y[indices]))

    result = {
        "device": device_note,
        "dtype": "float32",
        "checkpoint_replay": (
            "separate same-value loop/scan copies use AdamW(lr=0.0); complete "
            "zero_grad/backward/clip/optimizer-step work is timed, but weights "
            "remain fixed and every implementation replays the same fixed batches"
        ),
        "host_sync_note": (
            "the benchmark times full HNet forward/backward/optimizer work; both "
            "paths retain HNet's existing host synchronization for the maximum "
            "chunk count, so no host-sync removal is measured or claimed"
        ),
        "batch_count": BATCH_COUNT,
        "batch_size": BATCH_SIZE,
        "order": [" ".join(order) for order in ORDERS],
        "checkpoints": {},
    }

    try:
        for checkpoint_name in CHECKPOINTS:
            checkpoint_path = args.run_dir / checkpoint_name
            config, models, optimizers = load_pair(checkpoint_path, device)
            correctness = correctness_check(models, batches[0])
            for name in ("loop", "scan"):
                optimizers[name].zero_grad(set_to_none=True)
                for batch in batches[:5]:
                    complete_step(models[name], optimizers[name], batch)
            synchronize(device)

            rounds = []
            for round_index, order in enumerate(ORDERS, start=1):
                for implementation in order:
                    synchronize(device)
                    started = perf_counter()
                    for batch in batches:
                        complete_step(
                            models[implementation], optimizers[implementation], batch
                        )
                    synchronize(device)
                    elapsed = perf_counter() - started
                    rounds.append(
                        {
                            "round": round_index,
                            "implementation": implementation,
                            "steps": len(batches),
                            "elapsed_s": elapsed,
                            "ms_per_step": elapsed * 1000 / len(batches),
                        }
                    )

            medians = {
                implementation: statistics.median(
                    row["ms_per_step"]
                    for row in rounds
                    if row["implementation"] == implementation
                )
                for implementation in ("loop", "scan")
            }
            result["checkpoints"][checkpoint_name] = {
                "config": config,
                "correctness": correctness,
                "rounds": rounds,
                "median_ms_per_step": medians,
            }
    except Exception:
        result["error"] = sys.exc_info()[1].__str__()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        raise

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["checkpoints"], indent=2))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
