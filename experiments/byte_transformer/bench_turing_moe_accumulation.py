"""Benchmark CUDA graph microbatch accumulation for the Turing top-1 MoE."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .bench_turing_moe import BenchmarkArm, check_expert_mlp, check_linear, check_routes
from .train_turing_loop import CONTEXT, Corpus, save_json
from .turing_moe import _CutlassExpertLinear


def run(data: Path, checkpoint: Path, destination: Path, *, backend: str, batch_size: int,
        accumulation: int, windows: int, updates_per_window: int) -> None:
    corpus = Corpus(data)
    warm_steps = 8
    count = warm_steps + windows * updates_per_window * accumulation
    rows_needed = count * batch_size
    if corpus.full_rows < rows_needed:
        raise ValueError(f"The benchmark needs {rows_needed:,} complete contexts")
    rows = np.random.default_rng(42).permutation(corpus.full_rows)[:rows_needed].reshape(-1, batch_size)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    check_routes()
    numerical_check = (check_expert_mlp(backend) if backend == "cutlass_gelu"
                       else check_linear(_CutlassExpertLinear))
    print("Verified expert kernels", numerical_check, flush=True)
    torch.manual_seed(42)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arm = BenchmarkArm("moe", saved, backend, fused_anvil=True, compile_loss=True, compile_spectral=True)
    del saved
    for row in rows[:warm_steps]:
        x, y, _ = corpus.batch(row, batch_size)
        arm.step(x, y)

    resident = torch.from_numpy(np.array(corpus.full)).cuda()
    index = torch.from_numpy(rows).cuda()
    static_rows = index[warm_steps].clone()
    parameters = tuple(p for p in arm.model.parameters() if p.requires_grad)

    def backward():
        y = resident.index_select(0, static_rows).long()
        x = torch.zeros_like(y)
        x[:, 1:] = y[:, :-1]
        with torch.autocast("cuda", dtype=torch.float16):
            loss = arm.loss(x, y)
        arm.scaler.scale(loss / accumulation).backward()
        return loss

    # Keep leaf gradient buffers alive so replay adds into the same addresses.
    check_rows = index[-2:]
    arm.optimizer.zero_grad(set_to_none=False)
    reference_losses = []
    for index_row in check_rows:
        static_rows.copy_(index_row)
        reference_losses.append(backward().item())
    reference_gradients = [p.grad.detach().cpu() for p in parameters]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        arm.optimizer.zero_grad(set_to_none=False)
        for _ in range(3):
            backward()
    torch.cuda.current_stream().wait_stream(stream)
    arm.optimizer.zero_grad(set_to_none=False)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static_loss = backward()

    arm.optimizer.zero_grad(set_to_none=False)
    for index_row, reference_loss in zip(check_rows, reference_losses, strict=True):
        static_rows.copy_(index_row)
        graph.replay()
        assert abs(static_loss.item() - reference_loss) < 1e-6
    grad_errors = []
    for p, expected in zip(parameters, reference_gradients, strict=True):
        grad = p.grad.detach().cpu()
        assert grad.isfinite().all().item()
        grad_errors.append(((grad - expected).norm() / expected.norm().clamp_min(1e-12)).item())
    assert max(grad_errors) < 0.002, max(grad_errors)
    print("Verified graph accumulation", max(grad_errors), flush=True)

    samples = []
    bytes_per_update = batch_size * accumulation * CONTEXT
    for window in range(windows):
        torch.cuda.synchronize()
        wall = perf_counter()
        for update in range(updates_per_window):
            start = warm_steps + (window * updates_per_window + update) * accumulation
            prev = arm.group["step"]
            for _ in range(8):
                arm.optimizer.zero_grad(set_to_none=False)
                for index_row in index[start:start + accumulation]:
                    static_rows.copy_(index_row)
                    graph.replay()
                arm.scaler.unscale_(arm.optimizer)
                torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 1.0)
                arm.scaler.step(arm.optimizer)
                arm.scaler.update()
                loss = static_loss.item()
                assert math.isfinite(loss)
                if arm.group["step"] == prev + 1:
                    break
                arm.retries += 1
            else:
                raise FloatingPointError("A graphed step failed")
        torch.cuda.synchronize()
        ms = (perf_counter() - wall) * 1000 / updates_per_window
        row = dict(
            step_ms=ms,
            active_model_tflops=arm.flops_per_byte * bytes_per_update / (ms * 1e9),
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
            last_loss_nats=loss,
            cumulative_retries=arm.retries,
        )
        print(window, row, flush=True)
        samples.append(row)

    x, _, _ = corpus.batch(rows[-1], batch_size)
    routing = arm.routing_counts(x)
    assert all(sum(row) == batch_size * CONTEXT for row in routing)
    assert arm.group["step"] == warm_steps + windows * updates_per_window
    assert all(p.isfinite().all().item() for p in parameters)
    assert all(value.isfinite().all().item()
               for state in arm.optimizer.state.values()
               for value in state.values() if torch.is_tensor(value))
    destination.parent.mkdir(parents=True, exist_ok=True)
    rates = [row["active_model_tflops"] for row in samples]
    save_json(destination, {
        "gpu": torch.cuda.get_device_name(), "backend": backend, "optimizer": "anvil2-only",
        "data": str(data), "microbatch_size": batch_size, "context": CONTEXT,
        "accumulation": accumulation, "effective_batch_size": batch_size * accumulation,
        "target_bytes_per_update": bytes_per_update,
        "updates": arm.group["step"], "timed_steps": windows * updates_per_window,
        "loss_scaling_retries": arm.retries, "checkpoint": str(checkpoint),
        "median_active_model_tflops": median(rates),
        "min_active_model_tflops": min(rates),
        "tail_median_active_model_tflops": median(rates[-4:]),
        "timed_seconds": sum(row["step_ms"] for row in samples) * updates_per_window / 1000,
        "fp16_accumulation": False, "fp16_reduced_precision_reduction": False,
        "expert_numerical_check": numerical_check, "graph_gradient_max_relative_l2": max(grad_errors),
        "routing_counts_by_visit": routing, "windows": samples,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cutlass", "cutlass_gelu"), default="cutlass")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--updates-per-window", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.accumulation, args.windows, args.updates_per_window) < 1:
        parser.error("batch size, accumulation, windows and updates per window must be positive")
    run(args.data, args.checkpoint, args.out, backend=args.backend, batch_size=args.batch_size,
        accumulation=args.accumulation, windows=args.windows, updates_per_window=args.updates_per_window)


if __name__ == "__main__":
    main()
