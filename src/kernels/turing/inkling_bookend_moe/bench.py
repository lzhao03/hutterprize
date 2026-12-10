"""Fast parity and training-step benchmark for the consolidated SM75 kernels."""

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

KERNEL_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HUTTER_TURING_GROUPED_LIB", str(KERNEL_DIR / "hutter_grouped.so"))

KERNEL_MODULES = (
    "turing_qk_rope",
    "turing_moe",
    "turing_anvil",
    "turing_attention",
    "turing_depth_read",
    "turing_weight_grad",
)
_loaded_kernel_modules = {}
for _name in KERNEL_MODULES:
    _module = importlib.import_module(f"src.kernels.turing.inkling_bookend_moe.{_name}")
    _loaded_kernel_modules[_name] = _module
    sys.modules[f"experiments.byte_transformer.{_name}"] = _module
for _name, _module in _loaded_kernel_modules.items():
    assert _module.__file__ is not None
    assert Path(_module.__file__).resolve().is_relative_to(KERNEL_DIR), (_name, _module.__file__)

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.bench_turing_moe import BenchmarkArm
from experiments.byte_transformer.train_turing_bpe_moe import OverlappedBackward, capture_backward
from experiments.byte_transformer.train_turing_loop import MODEL_CONFIG
from experiments.byte_transformer.model import BlockAttentionResidual, InklingLoopMessageGate
from src.kernels.turing.inkling_bookend_moe.turing_attention import (
    _FusedSinkLinear,
    _fused_normalize_with_sink,
    _normalize_with_sink,
    _sink_grad,
    _sink_grad_fused,
)
from src.kernels.turing.inkling_bookend_moe.turing_depth_read import _FusedDepthReadNorm
from src.kernels.turing.inkling_bookend_moe.turing_message_gate import fused_loop_message_gate
from src.kernels.turing.inkling_bookend_moe.turing_moe import (
    _CutlassCappedExpertMLP,
    _CutlassCappedExpertMLPScattered,
    _FusedRouter,
    inkling_capped_swiglu,
)

CONTEXT = 1024
MICROBATCH = 16
ACCUMULATION = 2
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
TOKENS_PER_UPDATE = EFFECTIVE_BATCH * CONTEXT
DATA = Path("/home/leon/Projects/hutterprize/runs/byte_transformer/enwik9-raw-bpe1024-fullgb-bookend-inkling-capped-swiglu-moe-b16x2-3ep-20261208a/data")


def relative_l2(got: torch.Tensor, expected: torch.Tensor) -> float:
    return ((got.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).item()


def torch_capped_reference(x, up, up_bias, down, down_bias, offsets):
    parts = []
    bounds = offsets.cpu().tolist()
    for expert, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        # PyTorch FP16 GEMMs feed the SwiGLU, whose nonlinear activation is evaluated in FP32.
        pre = torch.matmul(x[begin:end], up[expert].mT) + up_bias
        hidden = inkling_capped_swiglu(pre)
        parts.append(torch.matmul(hidden, down[expert].mT) + down_bias)
    return torch.cat(parts, dim=0)


def unit_parity() -> dict:
    torch.manual_seed(1234)
    rows, width, hidden = 16384, 256, 680
    sizes = (3901, 4312, 3819, 4352)
    assert sum(sizes) == rows
    offsets = torch.tensor((0, *np.cumsum(sizes).tolist()), device="cuda", dtype=torch.int32)
    scale = 0.08
    x = torch.randn((rows, width), device="cuda", dtype=torch.float16) * scale
    up = torch.randn((4, 2 * hidden, width), device="cuda", dtype=torch.float16) * scale
    down = torch.randn((4, width, hidden), device="cuda", dtype=torch.float16) * scale
    up_bias = torch.randn((2 * hidden,), device="cuda", dtype=torch.float16) * scale
    down_bias = torch.randn((width,), device="cuda", dtype=torch.float16) * scale
    dy = torch.randn((rows, width), device="cuda", dtype=torch.float16) * scale

    reference_x = x.clone().requires_grad_()
    reference_up = up.clone().requires_grad_()
    reference_down = down.clone().requires_grad_()
    reference_out = torch_capped_reference(reference_x, reference_up, up_bias, reference_down, down_bias, offsets)
    reference_dx, reference_d_up, reference_d_down = torch.autograd.grad(
        reference_out, (reference_x, reference_up, reference_down), dy,
    )

    kernel_x = x.clone().requires_grad_()
    kernel_up = up.clone().requires_grad_()
    kernel_down = down.clone().requires_grad_()
    kernel_out = _CutlassCappedExpertMLP.apply(kernel_x, kernel_up, up_bias, kernel_down, down_bias, offsets)
    kernel_dx, kernel_d_up, kernel_d_down = torch.autograd.grad(
        kernel_out, (kernel_x, kernel_up, kernel_down), dy,
    )

    result = {
        "output": relative_l2(kernel_out, reference_out),
        "dx": relative_l2(kernel_dx, reference_dx),
        "d_up": relative_l2(kernel_d_up, reference_d_up),
        "d_down": relative_l2(kernel_d_down, reference_d_down),
    }
    assert all(value < 0.002 for value in result.values()), result

    order = torch.empty(rows, device="cuda", dtype=torch.int64)
    start = 0
    for size in sizes:
        order[start:start + size] = torch.randperm(size, device="cuda") + start
        start += size
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(rows, device="cuda")
    router_scale_ref = (torch.rand(rows, device="cuda", dtype=torch.float16) * 0.75 + 1.0).half().requires_grad_()
    reference_sx = x.clone().requires_grad_()
    reference_sup = up.clone().requires_grad_()
    reference_sdown = down.clone().requires_grad_()
    packed_reference = torch_capped_reference(
        reference_sx, reference_sup, up_bias, reference_sdown, down_bias, offsets,
    )
    reference_scattered = packed_reference.index_select(0, inverse) * router_scale_ref[:, None]
    reference_sdx, reference_sd_up, reference_sd_down, reference_d_scale = torch.autograd.grad(
        reference_scattered, (reference_sx, reference_sup, reference_sdown, router_scale_ref), dy,
    )
    kernel_scale = router_scale_ref.detach().clone().requires_grad_()
    kernel_sx = x.clone().requires_grad_()
    kernel_sup = up.clone().requires_grad_()
    kernel_sdown = down.clone().requires_grad_()
    kernel_scattered = _CutlassCappedExpertMLPScattered.apply(
        kernel_sx, kernel_sup, up_bias, kernel_sdown, down_bias, offsets, order, kernel_scale,
    )
    kernel_sdx, kernel_sd_up, kernel_sd_down, kernel_d_scale = torch.autograd.grad(
        kernel_scattered, (kernel_sx, kernel_sup, kernel_sdown, kernel_scale), dy,
    )
    result.update({
        "scattered_output": relative_l2(kernel_scattered, reference_scattered),
        "scattered_dx": relative_l2(kernel_sdx, reference_sdx),
        "scattered_d_up": relative_l2(kernel_sd_up, reference_sd_up),
        "scattered_d_down": relative_l2(kernel_sd_down, reference_sd_down),
        "scattered_d_scale": relative_l2(kernel_d_scale, reference_d_scale),
    })
    assert all(result[key] < 0.002 for key in (
        "scattered_output", "scattered_dx", "scattered_d_up", "scattered_d_down", "scattered_d_scale",
    )), result

    torch.manual_seed(123)
    router_x = (torch.randn((rows, width), device="cuda", dtype=torch.float16) * 0.5).requires_grad_()
    router_w = (torch.randn((4, width), device="cuda", dtype=torch.float16) * 0.05).requires_grad_()
    router_grad = torch.randn((rows,), device="cuda", dtype=torch.float16) * 0.1
    reference_probs = torch.nn.functional.linear(router_x, router_w).float().softmax(dim=-1)
    reference_selected, reference_expert = reference_probs.max(dim=-1)
    reference_scale = (4 * reference_selected).to(torch.float16)
    (reference_scale * router_grad).sum().backward()
    reference_router_dx = router_x.grad.clone()
    reference_router_dw = router_w.grad.clone()
    router_x.grad = router_w.grad = None

    kernel_expert, kernel_scale = _FusedRouter.apply(router_x, router_w)
    (kernel_scale * router_grad).sum().backward()
    top2 = reference_probs.topk(2, dim=-1).values
    nontied = (top2[:, 0] - top2[:, 1]) > 1e-6
    expert_mismatch = (kernel_expert[nontied] != reference_expert[nontied]).float().mean().item()
    result.update({
        "router_expert_mismatch": expert_mismatch,
        "router_scale": relative_l2(kernel_scale, reference_scale),
        "router_dx": relative_l2(router_x.grad, reference_router_dx),
        "router_dw": relative_l2(router_w.grad, reference_router_dw),
    })
    # Attention-sink projection, normalization, and sink-gradient parity.
    torch.manual_seed(321)
    sink_x = torch.randn((2, 1024, width), device="cuda", dtype=torch.float16, requires_grad=True)
    sink_w = (torch.randn((4, width), device="cuda", dtype=torch.float32) * 0.02).requires_grad_()
    sink_y = _FusedSinkLinear.apply(sink_x, sink_w)
    reference_sx = sink_x.detach().clone().requires_grad_()
    reference_sw = sink_w.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.float16):
        reference_sy = F.linear(reference_sx, reference_sw)
    sink_grad = torch.randn_like(sink_y)
    torch.autograd.backward((sink_y, reference_sy), (sink_grad, sink_grad))
    result["sink_linear_output"] = relative_l2(sink_y, reference_sy)
    result["sink_linear_dx"] = relative_l2(sink_x.grad, reference_sx.grad)
    result["sink_linear_dw"] = relative_l2(sink_w.grad, reference_sw.grad)

    raw_attention = torch.randn((2, 1024, 4, 64), device="cuda", dtype=torch.float16)
    attention_out = raw_attention.transpose(1, 2)
    attention_lse = torch.randn((2, 4, 1024), device="cuda", dtype=torch.float32)
    sink_logits = torch.randn((2, 4, 1024), device="cuda", dtype=torch.float16)
    fused_out, fused_lse, fused_mass = _fused_normalize_with_sink(attention_out, attention_lse, sink_logits)
    reference_out_sink, reference_lse_sink, reference_mass = _normalize_with_sink(
        attention_out, attention_lse, sink_logits,
    )
    result["sink_norm_output"] = relative_l2(fused_out, reference_out_sink)
    result["sink_norm_lse"] = relative_l2(fused_lse, reference_lse_sink)
    result["sink_norm_mass"] = relative_l2(fused_mass, reference_mass)
    sink_dy = torch.randn_like(reference_out_sink)
    result["sink_dsink"] = relative_l2(
        _sink_grad_fused(sink_dy, fused_out, fused_mass),
        _sink_grad(sink_dy, reference_out_sink, reference_mass),
    )

    # Loop-message gate plus frozen LayerNorm parity.
    torch.manual_seed(432)
    gate_rows = 4096
    gate = InklingLoopMessageGate(width).cuda()
    ln_w = torch.ones(width, device="cuda")
    ln_b = torch.zeros(width, device="cuda")
    gate_current = (torch.randn((gate_rows, width), device="cuda", dtype=torch.float16) * 0.3).requires_grad_()
    gate_message = (torch.randn((gate_rows, width), device="cuda", dtype=torch.float16) * 0.3).requires_grad_()
    gate_dy = torch.randn((gate_rows, width), device="cuda", dtype=torch.float16) * 0.2
    reference_gc = gate_current.detach().clone().requires_grad_()
    reference_gm = gate_message.detach().clone().requires_grad_()
    for parameter in gate.parameters():
        parameter.grad = None
    with torch.autocast("cuda", dtype=torch.float16):
        reference_mixed = gate(reference_gc, reference_gm)
    reference_gate_out = F.layer_norm(reference_mixed, (width,), ln_w, ln_b, 1e-5).half()
    reference_gate_out.backward(gate_dy)
    reference_gates = [parameter.grad.clone() for parameter in gate.parameters()]
    reference_dc, reference_dm = reference_gc.grad.clone(), reference_gm.grad.clone()

    kernel_gc = gate_current.detach().clone().requires_grad_()
    kernel_gm = gate_message.detach().clone().requires_grad_()
    for parameter in gate.parameters():
        parameter.grad = None
    with torch.autocast("cuda", dtype=torch.float16):
        kernel_gate_out = fused_loop_message_gate(gate, kernel_gc, kernel_gm, ln_w, ln_b)
    kernel_gate_out.backward(gate_dy)
    kernel_gates = [parameter.grad.clone() for parameter in gate.parameters()]
    result["gate_output"] = relative_l2(kernel_gate_out, reference_gate_out)
    result["gate_dcurrent"] = relative_l2(kernel_gc.grad, reference_dc)
    result["gate_dmessage"] = relative_l2(kernel_gm.grad, reference_dm)
    result["gate_ddown"] = relative_l2(kernel_gates[0], reference_gates[0])
    result["gate_dout"] = relative_l2(kernel_gates[1], reference_gates[1])

    depth_errors = {
        "depth_norm_output": 0.0,
        "depth_norm_dquery": 0.0,
        "depth_norm_dpartial": 0.0,
        "depth_norm_dsources": 0.0,
    }
    for queries in (1, 3):
        for source_count in range(1, 5):
            torch.manual_seed(1000 + queries * 10 + source_count)
            batch, time = 2, 1024
            query0 = torch.randn((width, queries), device="cuda", dtype=torch.float32) * 0.02
            partial0 = torch.randn((batch, time, width), device="cuda", dtype=torch.float16) * 0.1
            sources0 = [
                torch.randn((batch, time, width), device="cuda", dtype=torch.float16) * 0.1
                for _ in range(source_count)
            ]
            ln_w = torch.ones(width, device="cuda")
            ln_b = torch.zeros(width, device="cuda")
            dy = torch.randn((batch, time, width), device="cuda", dtype=torch.float16) * 0.1

            reference_module = BlockAttentionResidual(width, queries).cuda()
            with torch.no_grad():
                reference_module.query.copy_(query0)
            reference_partial = partial0.clone().requires_grad_()
            reference_sources = [value.clone().requires_grad_() for value in sources0]
            raw_outputs = reference_module(tuple(reference_sources), reference_partial)
            reference_outputs = [
                F.layer_norm(value, (width,), ln_w.half(), ln_b.half(), 1e-5)
                for value in raw_outputs
            ]
            reference_grads = torch.autograd.grad(
                reference_outputs,
                [reference_module.query, reference_partial, *reference_sources],
                [dy] * len(reference_outputs),
            )

            kernel_query = query0.clone().requires_grad_()
            kernel_partial = partial0.clone().requires_grad_()
            kernel_sources = [value.clone().requires_grad_() for value in sources0]
            kernel_outputs = list(_FusedDepthReadNorm.apply(
                kernel_query, ln_w, ln_b, *kernel_sources, kernel_partial,
            ).unbind(0))
            kernel_grads = torch.autograd.grad(
                kernel_outputs,
                [kernel_query, kernel_partial, *kernel_sources],
                [dy] * len(kernel_outputs),
            )
            depth_errors["depth_norm_output"] = max(
                depth_errors["depth_norm_output"],
                relative_l2(torch.stack(kernel_outputs), torch.stack(reference_outputs)),
            )
            depth_errors["depth_norm_dquery"] = max(
                depth_errors["depth_norm_dquery"], relative_l2(kernel_grads[0], reference_grads[0]),
            )
            depth_errors["depth_norm_dpartial"] = max(
                depth_errors["depth_norm_dpartial"], relative_l2(kernel_grads[1], reference_grads[1]),
            )
            depth_errors["depth_norm_dsources"] = max(
                depth_errors["depth_norm_dsources"],
                *(relative_l2(got, want) for got, want in zip(
                    kernel_grads[2:], reference_grads[2:], strict=True,
                )),
            )
    result.update(depth_errors)
    assert expert_mismatch == 0.0, result
    assert all(value < 0.002 for value in result.values()), result
    torch.cuda.synchronize()
    return result


class First256Rows:
    """The first 256 training-order rows, loaded without copying the full token corpus."""

    def __init__(self, source: Path):
        metadata = json.loads((source / "dataset.json").read_text())
        train = metadata["splits"]["train"]
        self.bos = metadata["bos_id"]
        token_count = train["tokens"]
        row_count = math.ceil(token_count / CONTEXT)
        order = np.random.default_rng(42).permutation(row_count)[:256]
        tokens = np.memmap(source / train["filename"], dtype="<u2", mode="r")
        rows = np.empty((len(order), CONTEXT), dtype=np.int16)
        for destination, row in enumerate(order):
            rows[destination] = tokens[row * CONTEXT:(row + 1) * CONTEXT]
        self.data = torch.from_numpy(rows).cuda()

    def batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        targets = self.data.index_select(0, indices).long()
        inputs = torch.full_like(targets, self.bos)
        inputs[:, 1:] = targets[:, :-1]
        return inputs, targets


def training_config(gates_and_sinks: bool = False, untie_bookend: bool = False) -> dict:
    config = dict(
        MODEL_CONFIG,
        bookend_loop=True,
        bookend_window=256,
        vocab_size=1024,
        expert_activation="inkling_capped_swiglu",
        block_attention_residuals=True,
        attn_res_boundary_only=False,
        attn_res_window_query=True,
        qk_l2_mode="inkling_clip",
    )
    if gates_and_sinks:
        config.update(inkling_attention_sink=True, inkling_loop_message_gates=True, bookend_passes=2)
    if untie_bookend:
        config["layers"] = 5
    return config


def training_update(arm, overlapped, microbatches, inv_tokens, step: int):
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(6))
    fb0, fb1, uc0, uc1, op0, op1 = events
    step_nats = torch.zeros((), device="cuda")
    wall_start = perf_counter()
    for _ in range(8):
        step_nats.zero_()
        fb0.record()
        overlapped.replay(microbatches, step_nats)
        fb1.record()
        uc0.record()
        arm.scaler.unscale_(arm.optimizer)
        torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 1.0)
        uc1.record()
        op0.record()
        spectral_shapes = len({p.shape for p in arm.group["params"] if p.requires_grad})
        spectral_compile_limit = max(torch._dynamo.config.recompile_limit, spectral_shapes)
        with torch._dynamo.config.patch(recompile_limit=spectral_compile_limit):
            arm.scaler.step(arm.optimizer)
        arm.scaler.update()
        op1.record()
        if arm.group["step"] == step:
            break
        arm.retries += 1
    else:
        raise FloatingPointError(f"Loss scaling gave up at step {step}")
    nats = step_nats.item()
    if not math.isfinite(nats):
        raise FloatingPointError(f"Nonfinite training loss at step {step}")
    return nats, perf_counter() - wall_start, events


def end_to_end(gates_and_sinks: bool = False, untie_bookend: bool = False) -> dict:
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    corpus = First256Rows(DATA)
    total_updates = 13829
    arm = BenchmarkArm(
        "moe", {"config": training_config(gates_and_sinks, untie_bookend)}, "cutlass_gelu", fused_anvil=True,
        compile_loss=True, compile_spectral=True, total_steps=total_updates,
        loss_reduction="sum", turing_depth_reads=True,
    )
    indices = torch.arange(256, device="cuda", dtype=torch.long).reshape(8, ACCUMULATION, MICROBATCH)
    capture = capture_backward(arm, corpus, indices[0, 0], overwrite_gradients=True)
    overlapped = OverlappedBackward(arm, corpus, indices[0], capture, overwrite_gradients=True)
    graph_error = overlapped.graph_error
    overlap_error = overlapped.gradient_error
    assert graph_error < 0.002, graph_error
    assert overlap_error < 0.002, overlap_error
    del capture
    inv_tokens = torch.full((), 1.0 / TOKENS_PER_UPDATE, device="cuda")

    torch.cuda.reset_peak_memory_stats()
    all_records = []
    window_nats = []
    window_wall = []
    step = 0

    def run_one():
        nonlocal step
        step += 1
        if step < 50:
            arm.group["lr"] = 1e-4 + (step - 1) / 49 * (1e-3 - 1e-4)
        else:
            arm.group["lr"] = 1e-3
        inv_tokens.fill_(1.0 / TOKENS_PER_UPDATE)
        return training_update(arm, overlapped, indices[(step - 1) % len(indices)], inv_tokens, step)

    for _ in range(6):
        run_one()
    torch.cuda.synchronize()

    for _ in range(4):
        start = perf_counter()
        nats = 0.0
        records = []
        for _ in range(10):
            update_nats, wall, events = run_one()
            nats += update_nats
            records.append((wall, events))
        torch.cuda.synchronize()
        window_wall.append(perf_counter() - start)
        window_nats.append(nats)
        all_records.extend(records)

    torch.cuda.synchronize()
    window_ms = [wall * 1e3 / 10.0 for wall in window_wall]
    median_ms = median(window_ms)
    median_tflops = TOKENS_PER_UPDATE * arm.flops_per_byte / (median_ms * 1e9)
    phase_totals = [0.0, 0.0, 0.0]
    for _, (fb0, fb1, uc0, uc1, op0, op1) in all_records:
        phase_totals[0] += fb0.elapsed_time(fb1)
        phase_totals[1] += uc0.elapsed_time(uc1)
        phase_totals[2] += op0.elapsed_time(op1)
    count = len(all_records)
    return {
        "loop_order": arm.model.loop_order,
        "parameters": sum(p.numel() for p in arm.model.parameters()),
        "window_ms": window_ms,
        "loss_scaling_retries": arm.retries,
        "graph_error": graph_error,
        "overlap_error": overlap_error,
        "median_ms": median_ms,
        "median_tflops": median_tflops,
        "mfu_vs_17_33_pct": median_tflops / 17.33 * 100.0,
        "mfu_vs_18_20_pct": median_tflops / 18.20 * 100.0,
        "phase_ms": {
            "fwd_bwd_merge": phase_totals[0] / count,
            "unscale_clip": phase_totals[1] / count,
            "optimizer": phase_totals[2] / count,
        },
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "first_window_bits_per_token": window_nats[0] / (10 * TOKENS_PER_UPDATE * math.log(2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run only the unit parity check")
    parser.add_argument("--skip-check", action="store_true", help="Skip the unit parity check before benchmarking")
    parser.add_argument("--gates-and-sinks", action="store_true", help="Enable Inkling attention sinks and loop message gates")
    parser.add_argument("--untie-bookend", action="store_true", help="Use an independent final block")
    args = parser.parse_args()
    if args.check and args.skip_check:
        raise ValueError("--check and --skip-check are mutually exclusive")

    parity = unit_parity() if not args.skip_check else None
    if args.check:
        print(json.dumps({"unit_parity": parity}, separators=(",", ":")), flush=True)
        return
    result = end_to_end(args.gates_and_sinks, args.untie_bookend)
    summary = {"unit_parity": parity, **result}
    print(json.dumps(summary, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
