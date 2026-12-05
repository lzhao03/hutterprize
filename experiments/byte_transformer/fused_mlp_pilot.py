"""L40S microbenchmark for the width-256 loop's dense MLP, including backward."""

import json
import math
from pathlib import Path
from statistics import median
from typing import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _linear_gelu_kernel(X, W, Bias, Out, Pre, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(K // BK):
        x = tl.load(X + rows[:, None] * K + k * BK + ks[None, :])
        w = tl.load(W + cols[:, None] * K + k * BK + ks[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    # Match the original BF16 Linear output rounding *before* the exact (erf) GELU.
    pre = (acc + tl.load(Bias + cols)[None, :]).to(tl.bfloat16)
    a = pre.to(tl.float32)
    y = (0.5 * a) * (1.0 + tl.erf(a * 0.7071067811865475))
    tl.store(Pre + rows[:, None] * N + cols[None, :], pre)
    tl.store(Out + rows[:, None] * N + cols[None, :], y)


@torch.library.custom_op("hutter_width_pilot::linear_gelu", mutates_args=())
def _linear_gelu(x: torch.Tensor, weight: torch.Tensor,
                 bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    n = weight.shape[0]
    if (m, n, k) != (16384, 1024, 256) or not all(
        t.is_cuda and t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, weight, bias)
    ) or weight.shape[1] != k or bias.shape != (n,):
        raise ValueError("This profiling kernel specializes in the contiguous BF16 width-256 training batch.")
    out = x.new_empty((m, n))
    pre = torch.empty_like(out)
    grid = lambda meta: (m // meta["BM"], n // meta["BN"])
    _linear_gelu_kernel[grid](x, weight, bias, out, pre, m, n, k)
    return out, pre


@_linear_gelu.register_fake
def _linear_gelu_fake(x: torch.Tensor, weight: torch.Tensor,
                      bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (x.shape[0], weight.shape[0])
    return x.new_empty(shape), x.new_empty(shape)


def _save_context(ctx: object, inputs: tuple[torch.Tensor, ...], output: tuple[torch.Tensor, ...]) -> None:
    x, weight, _ = inputs
    _, pre = output
    ctx.save_for_backward(x, weight, pre)
    ctx.mark_non_differentiable(pre)
    ctx.set_materialize_grads(False)


def _backward(ctx: object, grad: torch.Tensor, grad_aux: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
    x, weight, pre = ctx.saved_tensors
    dpre = torch.ops.aten.gelu_backward.default(grad, pre, approximate="none")
    return dpre @ weight, dpre.T @ x, dpre.sum(dim=0) if ctx.needs_input_grad[2] else None


_linear_gelu.register_autograd(_backward, setup_context=_save_context)


def _baseline(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor,
              w2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    return F.linear(F.gelu(F.linear(x, w1, b1), approximate="none"), w2, b2)


def _fused(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor,
           w2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    y, _ = _linear_gelu(x.bfloat16(), w1.bfloat16(), b1.bfloat16())
    return F.linear(y, w2, b2)


def _error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    diff = actual.float() - reference.float()
    return dict(relative_l2=(diff.norm() / reference.float().norm()).item(),
                max_abs=diff.abs().max().item(), identical_fraction=actual.eq(reference).float().mean().item())


def run(out: Path) -> dict[str, object]:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise RuntimeError(f"Expected L40S, got {gpu}")
    torch.manual_seed(42)
    batch = 16 * 1024
    x = torch.randn(batch, 256, device="cuda", requires_grad=True)
    # The pilot uses the same shapes and frozen (nonzero) biases as the training MLP.
    fc1 = torch.nn.Linear(256, 1024, device="cuda")
    fc2 = torch.nn.Linear(1024, 256, device="cuda")
    fc1.bias.requires_grad_(False)
    fc2.bias.requires_grad_(False)
    inputs = (x, fc1.weight, fc1.bias, fc2.weight, fc2.bias)
    trainable = (x, fc1.weight, fc2.weight)
    dy = torch.randn(batch, 256, device="cuda").bfloat16()

    def training_step(fn: Callable, events: list[torch.cuda.Event] | None = None) -> tuple[torch.Tensor, ...]:
        if events:
            events[0].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = fn(*inputs)
        if events:
            events[1].record()
        grads = torch.autograd.grad(output, trainable, dy)
        if events:
            events[2].record()
        return (output.detach(), *grads)

    compiled = {
        name: torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True)
        for name, fn in (("original", _baseline), ("fused", _fused))
    }
    ref, candidate = (training_step(fn) for fn in compiled.values())
    names = ("mlp_output", "input_gradient", "up_weight_gradient", "down_weight_gradient")
    errors = {n: _error(a, b) for n, a, b in zip(names, candidate, ref, strict=True)}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref_pre = F.linear(x, fc1.weight, fc1.bias)
        act, pre = _linear_gelu(x.bfloat16(), fc1.weight.bfloat16(), fc1.bias.bfloat16())
        errors["saved_preactivation"] = _error(pre, ref_pre)
        errors["activation"] = _error(act, F.gelu(ref_pre))
    limit = 0.01
    finite = all(math.isfinite(v) for item in errors.values() for v in item.values())
    accepted = finite and all(item["relative_l2"] <= limit for item in errors.values())

    timings: dict[str, list[float]] = {name: [] for name in compiled}
    for fn in compiled.values():
        for _ in range(8):
            training_step(fn)
    torch.cuda.synchronize()
    windows = ("original", "fused", "fused", "original") * 3
    for name in windows:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(25):
            training_step(compiled[name])
        end.record()
        end.synchronize()
        timings[name].append(start.elapsed_time(end) / 25)

    phases: dict[str, dict[str, float]] = {}
    for name, fn in compiled.items():
        events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(30)]
        for row in events:
            training_step(fn, row)
        events[-1][-1].synchronize()
        phases[name] = dict(forward_ms=median(e[0].elapsed_time(e[1]) for e in events),
                            backward_ms=median(e[1].elapsed_time(e[2]) for e in events))
    medians = {name: median(values) for name, values in timings.items()}
    result = dict(gpu=gpu, torch=str(torch.__version__), triton=triton.__version__,
                  rows=batch, width=256, expanded_width=1024, seed=42, exact_gelu=True,
                  operation="Single MLP forward and backward on fixed synthetic normalized-scale activations and upstream gradient; includes both projections, input/weight gradients, and frozen biases.",
                  candidate="Triton up-projection and exact-erf GELU in one kernel; saves rounded BF16 preactivation for backward.",
                  comparison="BF16 autocast with FP32 input and master weights. Both paths use fullgraph Inductor.",
                  numerical_errors_vs_original=errors, max_relative_l2_allowed=limit, numerical_check_passed=accepted,
                  warm_window_ms=timings, median_step_ms=medians, median_phase_ms=phases,
                  fused_over_original=medians["fused"] / medians["original"])
    (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)
    return result
