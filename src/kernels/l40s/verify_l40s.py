"""Numerical verification and L40S latency/MFU benchmark for the persistent megakernel."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer, matrix_parameters_and_freeze

from .wrapper import (
    LoopedRoPEL40SModule,
    load_extension,
    megakernel_loss_and_grads,
)

L40S_BF16_PEAK_TFLOPS = 362.05


def _tensor_error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    a = actual.detach().float()
    b = reference.detach().float()
    diff = a - b
    denom = b.norm().item()
    distance = diff.norm().item()
    rel_l2 = distance / denom if denom > 0 else (0.0 if distance == 0 else math.inf)
    return {
        "relative_l2": rel_l2,
        "max_abs": diff.abs().max().item(),
    }


def _make_model(device: torch.device, seed: int = 42) -> ByteTransformer:
    torch.manual_seed(seed)
    model = ByteTransformer(
        context=1024,
        width=256,
        heads=4,
        layers=4,
        position_encoding="rope",
        mixer="attention",
        loop_middle=True,
    ).to(device)
    # Match ANVIL II training: freeze all 1D biases and LayerNorm parameters.
    matrix_parameters_and_freeze(model)
    return model


def _estimate_step_flops(batch_size: int, seq_len: int) -> float:
    # Same useful-model FLOPs as bench_loop_batch256; do not credit recomputation.
    width = 256
    per_application = 12 * width**2 + width * (seq_len + 1)
    return 6 * batch_size * seq_len * (6 * per_application + 256 * width)


def verify_correctness(
    device: torch.device,
    *,
    checkpoint: Path | None = None,
    cases: tuple[tuple[int, int, int, bool], ...] = (
        (2, 80, 1, True),  # Partial 64-row attention/GEMM tiles.
        (2, 64, 1, True),
        (4, 256, 2, True),
        (16, 1024, 4, False),
        (16, 1024, 2, True),
    ),
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for batch_size, seq_len, wave_size, with_ignore in cases:
        model_ref = _make_model(device, seed=42)
        if checkpoint is not None:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if not ck["config"].get("loop_middle", False):
                raise ValueError("Expected a checkpoint with shared middle blocks")
            model_ref.load_state_dict(ck["model"], strict=True)
        model_mk = _make_model(device, seed=42)
        model_mk.load_state_dict(model_ref.state_dict())

        gen = torch.Generator(device=device).manual_seed(1000 + batch_size * 31 + seq_len)
        x = torch.randint(0, 256, (batch_size, seq_len), device=device, generator=gen, dtype=torch.int64)
        y = torch.randint(0, 256, (batch_size, seq_len), device=device, generator=gen, dtype=torch.int64)
        if with_ignore:
            y[:, -7:] = -100
            y[0] = -100  # An ignored sequence still contributes logits, not gradients.

        # Reference PyTorch BF16 autocast forward + CE loss + backward
        model_ref.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref_logits = model_ref(x)
            ref_loss = F.cross_entropy(ref_logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
        ref_loss.backward()

        # L40S persistent megakernel
        model_mk.zero_grad(set_to_none=True)
        mk_loss, mk_logits = megakernel_loss_and_grads(
            model_mk, x, y, wave_size=wave_size, return_logits=True
        )
        torch.cuda.synchronize()

        assert mk_logits is not None
        logits_err = _tensor_error(mk_logits, ref_logits)
        loss_diff = abs(mk_loss.item() - ref_loss.item())

        grad_errors: dict[str, dict[str, float]] = {}
        for (name, p_ref), (_, p_mk) in zip(
            model_ref.named_parameters(), model_mk.named_parameters(), strict=True
        ):
            if not p_ref.requires_grad:
                continue
            assert p_ref.grad is not None and p_mk.grad is not None
            grad_errors[name] = _tensor_error(p_mk.grad, p_ref.grad)

        worst_grad = max(e["relative_l2"] for e in grad_errors.values())
        passed = (
            math.isfinite(mk_loss.item())
            and loss_diff < 5e-4
            and logits_err["relative_l2"] < 5e-3
            and len(grad_errors) == 17
            and all(e["relative_l2"] < 0.03 for e in grad_errors.values())
        )
        results.append(
            {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "wave_size": wave_size,
                "with_ignore": with_ignore,
                "ref_loss": ref_loss.item(),
                "mk_loss": mk_loss.item(),
                "loss_abs_diff": loss_diff,
                "logits": logits_err,
                "worst_grad_relative_l2": worst_grad,
                "grads": grad_errors,
                "passed": passed,
            }
        )
        if not passed:
            raise RuntimeError(f"Megakernel correctness check failed: {json.dumps(results[-1], indent=2)}")
    return results


def verify_concurrent_calls(device: torch.device) -> None:
    """Ensure an all-padding call cannot disturb another stream's loss or gradients."""
    models = [_make_model(device, seed=s) for s in (27, 39)]
    x = torch.arange(160, device=device).reshape(2, 80)
    targets = [x.flip((1,)), torch.full_like(x, -100)]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = F.cross_entropy(models[0](x).float().flatten(0, 1), targets[0].flatten())
    streams = [torch.cuda.Stream(device=device) for _ in models]
    losses = []
    for model, target, stream in zip(models, targets, streams, strict=True):
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            loss, _ = megakernel_loss_and_grads(model, x, target, wave_size=1)
            losses.append(loss)
    for stream in streams:
        torch.cuda.current_stream(device).wait_stream(stream)
    torch.testing.assert_close(losses[0], expected.detach(), rtol=0, atol=5e-4)
    if not losses[1].isnan().item() or any(
        p.grad is None or p.grad.count_nonzero().item() for p in models[1].parameters() if p.requires_grad
    ):
        raise RuntimeError("All-padding mean CE must produce NaN loss and zero matrix gradients")


def verify_two_anvil_steps(device: torch.device, wave_size: int = 4) -> dict[str, Any]:
    """Exercise the autograd API with the external optimizer; not a convergence test."""
    model_ref = _make_model(device, seed=7)
    model_mk = _make_model(device, seed=7)
    model_mk.load_state_dict(model_ref.state_dict())
    opt_ref = make_optimizer(model_ref, "anvil2-only", total_steps=100, cautious_decay=True)
    opt_mk = make_optimizer(model_mk, "anvil2-only", total_steps=100, cautious_decay=True)
    mk_mod = LoopedRoPEL40SModule(model_mk, wave_size=wave_size)

    gen = torch.Generator(device=device).manual_seed(99)
    step_reports = []
    for step in range(2):
        x = torch.randint(0, 256, (16, 1024), device=device, generator=gen, dtype=torch.int64)
        y = torch.randint(0, 256, (16, 1024), device=device, generator=gen, dtype=torch.int64)

        opt_ref.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref_loss = F.cross_entropy(model_ref(x).float().flatten(0, 1), y.flatten(), ignore_index=-100)
        ref_loss.backward()
        ref_norm = torch.nn.utils.clip_grad_norm_(model_ref.parameters(), 1.0).item()
        opt_ref.step()

        opt_mk.zero_grad(set_to_none=True)
        mk_loss, _ = mk_mod.forward_loss(x, y, return_logits=(step == 0))
        mk_loss.backward()
        mk_norm = torch.nn.utils.clip_grad_norm_(model_mk.parameters(), 1.0).item()
        if not (math.isfinite(mk_loss.item()) and math.isfinite(mk_norm) and mk_norm > 0):
            raise RuntimeError(f"Non-finite loss or invalid gradient norm at step {step}")
        old_emb = model_mk.emb.weight.detach().clone()
        opt_mk.step()
        if not all(torch.isfinite(p).all().item() for p in model_mk.parameters()) or torch.equal(
            old_emb, model_mk.emb.weight
        ):
            raise RuntimeError(f"Invalid optimizer update at step {step}")

        step_reports.append(
            {
                "step": step,
                "ref_loss": ref_loss.item(),
                "mk_loss": mk_loss.item(),
                "ref_grad_norm": ref_norm,
                "mk_grad_norm": mk_norm,
            }
        )
    return {"wave_size": wave_size, "steps": step_reports}


def benchmark_l40s(
    device: torch.device,
    *,
    checkpoint: Path | None = None,
    wave_sizes: tuple[int, ...] = (1, 2, 4, 8, 16),
    warmup: int = 8,
    repeats: int = 20,
    windows: int = 5,
) -> dict[str, Any]:
    ext = load_extension()
    model_mk = _make_model(device, seed=42)
    if checkpoint is not None:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not ck["config"].get("loop_middle", False):
            raise ValueError("Expected a checkpoint with shared middle blocks")
        model_mk.load_state_dict(ck["model"], strict=True)
    model_ref = _make_model(device, seed=42)
    model_ref.load_state_dict(model_mk.state_dict())
    compiled_ref = torch.compile(model_ref, fullgraph=True, dynamic=False)

    gen = torch.Generator(device=device).manual_seed(1234)
    x = torch.randint(0, 256, (16, 1024), device=device, generator=gen, dtype=torch.int64)
    y = torch.randint(0, 256, (16, 1024), device=device, generator=gen, dtype=torch.int64)

    def run_compiled_ref() -> None:
        model_ref.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(compiled_ref(x).float().flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()

    # Warm up compiled baseline and every wave size.
    for _ in range(warmup):
        run_compiled_ref()
    for w in wave_sizes:
        for _ in range(warmup):
            megakernel_loss_and_grads(model_mk, x, y, wave_size=w)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    arms: dict[str, Any] = {"compiled_bf16_ref": run_compiled_ref}
    for w in wave_sizes:
        arms[f"megakernel_w{w}"] = lambda w=w: megakernel_loss_and_grads(model_mk, x, y, wave_size=w)

    samples: dict[str, list[float]] = {name: [] for name in arms}
    names = list(arms)
    for win in range(windows):
        order = names[win % len(names) :] + names[: win % len(names)]
        for name in order:
            fn = arms[name]
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / repeats)

    step_flops = _estimate_step_flops(16, 1024)
    summary: dict[str, Any] = {}
    for name, ms_list in samples.items():
        med_ms = median(ms_list)
        tflops = step_flops / (med_ms * 1e9)
        entry: dict[str, Any] = {
            "median_ms": med_ms,
            "windows_ms": ms_list,
            "estimated_tflops": tflops,
            "estimated_mfu_percent": 100.0 * tflops / L40S_BF16_PEAK_TFLOPS,
            "tokens_per_s": 16384.0 / (med_ms * 1e-3),
        }
        if name.startswith("megakernel_w"):
            w = int(name.removeprefix("megakernel_w"))
            entry["workspace_mib"] = ext.workspace_bytes(w, 1024) / (1024 * 1024)
        summary[name] = entry

    ref_ms = summary["compiled_bf16_ref"]["median_ms"]
    for name, entry in summary.items():
        if name != "compiled_bf16_ref":
            entry["speedup_vs_compiled_ref"] = ref_ms / entry["median_ms"]

    return {
        "gpu": torch.cuda.get_device_name(device),
        "scope": "Warmed forward, mean cross-entropy and backward; no clipping or optimizer. Synthetic bytes.",
        "weights": str(checkpoint) if checkpoint is not None else "seeded initialization",
        "warmup_per_arm": warmup,
        "repetitions_per_window": repeats,
        "timing_windows": windows,
        "torch": torch.__version__,
        "batch_size": 16,
        "seq_len": 1024,
        "step_flops_estimate": step_flops,
        "results": summary,
    }


def run_all(
    out_dir: Path | None = None, verbose_build: bool = False,
    checkpoint: Path | None = None, verify_only: bool = False,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    device = torch.device("cuda")
    if "L40S" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Run the L40S validation/benchmark on an NVIDIA L40S")
    load_extension(verbose=verbose_build)
    verify_concurrent_calls(device)
    report = {
        "gpu": torch.cuda.get_device_name(device),
        "concurrent_and_all_ignored": "passed",
        "correctness_weights": str(checkpoint) if checkpoint is not None else "seeded initialization",
        "correctness": verify_correctness(device, checkpoint=checkpoint),
        "two_step_anvil": verify_two_anvil_steps(device, wave_size=4),
    }
    if not verify_only:
        report["benchmark"] = benchmark_l40s(device, checkpoint=checkpoint)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "report.json").open("x") as f:
            f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and benchmark the L40S persistent megakernel")
    parser.add_argument("--out", type=Path, default=None, help="Optional output directory for report.json")
    parser.add_argument("--verbose-build", action="store_true", help="Print nvcc build output")
    parser.add_argument("--checkpoint", type=Path, help="Use trained.pt for parity checks and timing")
    parser.add_argument("--verify-only", action="store_true", help="Skip timing after numerical checks")
    args = parser.parse_args()
    report = run_all(args.out, args.verbose_build, args.checkpoint, args.verify_only)
    print(json.dumps(report.get("benchmark", report["correctness"]), indent=2))


if __name__ == "__main__":
    main()
