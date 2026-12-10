"""Opt-in Triton fusion around the reference ANVIL II spectral update."""

import math
from collections import defaultdict
from collections.abc import Callable
from types import MethodType

import torch
import triton
import triton.language as tl

from .anvil2 import DECAY_REFERENCE_LR, Anvil2, schedule, spectral_equalized_update
from .turing_anvil import BatchedSpectralUpdate


@triton.jit
def _blend_tile(grad_ptr, fast_ptr, slow_ptr, output, offset, fast_weight, momentum, blend,
                slow_blend, SIZE: tl.constexpr):
    grad = tl.load(grad_ptr + offset, mask=offset < SIZE, other=0.)
    fast = tl.load(fast_ptr + offset, mask=offset < SIZE, other=0.)
    slow = tl.load(slow_ptr + offset, mask=offset < SIZE, other=0.)
    # Match FP32 lerp and preserve the two eager blend multiplications.
    fast = tl.fma(fast_weight, grad - fast, fast)
    slow = tl.fma(0.02, grad - slow, slow)
    mixed = blend * fast + slow_blend * slow
    g = tl.fma(1. - momentum, grad - mixed, mixed)
    tl.store(fast_ptr + offset, fast, mask=offset < SIZE)
    tl.store(slow_ptr + offset, slow, mask=offset < SIZE)
    tl.store(output + offset, g, mask=offset < SIZE)


@triton.jit
def _blend_kernel(gradients, fast_states, slow_states, packed, fast_weight, momentum,
                  blend, slow_blend, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    matrix = tl.program_id(1)
    for i in tl.static_range(len(gradients)):
        if matrix == i:
            _blend_tile(gradients[i], fast_states[i], slow_states[i], packed + i * SIZE,
                        offset, fast_weight, momentum, blend, slow_blend, SIZE)


@triton.jit
def _apply_kernel(weights, lanes, direction, packed_lane, shrink, alpha,
                  ROWS: tl.constexpr, COLS: tl.constexpr, STRIDE_R: tl.constexpr,
                  STRIDE_C: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    matrix = tl.program_id(1)
    size = ROWS * COLS
    lanes_per_matrix = max(ROWS, COLS)
    for i in tl.static_range(len(weights)):
        if matrix == i:
            w = tl.load(weights[i] + offset, mask=offset < size, other=0.)
            at = i * size + (offset // COLS) * STRIDE_R + (offset % COLS) * STRIDE_C
            u = tl.load(direction + at, mask=offset < size, other=0.)
            gated = tl.where(w * u > 0., w, 0.)
            # Each FMA corresponds to one in-place eager operation.
            decayed = tl.fma(shrink, gated, w)
            tl.store(weights[i] + offset, tl.fma(alpha, u, decayed), mask=offset < size)
            lane = tl.load(packed_lane + i * lanes_per_matrix + offset,
                           mask=offset < lanes_per_matrix, other=0.)
            tl.store(lanes[i] + offset, lane, mask=offset < lanes_per_matrix)


def _apply_batch(batch, direction, shrink, lr):
    params, lanes, lane, grid, versioned = batch
    rows, cols = params[0].shape
    _apply_kernel[grid](params, lanes, direction, lane, -shrink,
                        -lr * 0.2 * math.sqrt(max(rows, cols)), rows, cols,
                        direction.stride(1), direction.stride(2), 256, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(versioned)


@torch.no_grad()
def _step(opt: Anvil2, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    for group in opt.param_groups:
        lr = group["lr"]
        shrink = lr * group["weight_decay"] * (lr / DECAY_REFERENCE_LR)
        momentum, fast_beta, blend = schedule(group["step"], group["total_steps"])
        by_shape: dict[torch.Size, list[torch.Tensor]] = defaultdict(list)
        for p in group["params"]:
            if p.grad is not None:
                by_shape[p.shape].append(p)

        batched_spectral = opt._batched_spectral if group["spectral_precision"] == "fp16" else None
        pending, packed, packed_lanes = [], [], []
        for (rows, cols), params in by_shape.items():
            states = [opt._initialize_state(p) for p in params]
            fast = tuple(state["fast"] for state in states)
            slow = tuple(state["slow"] for state in states)
            lanes = tuple(state["lane"] for state in states)
            g = params[0].new_empty((len(params), rows, cols))
            grid = (triton.cdiv(rows * cols, 256), len(params))
            grads = tuple(p.grad.contiguous() for p in params)
            _blend_kernel[grid](grads, fast, slow, g, 1. - fast_beta, momentum,
                                blend, 1. - blend, rows * cols, 256, enable_fp_fusion=False)
            lane = torch.stack(lanes)
            batch = (tuple(params), lanes, lane, grid, (*params, *fast, *slow, *lanes))
            if batched_spectral is not None and batched_spectral.supports(g):
                pending.append(batch)
                packed.append(g)
                packed_lanes.append(lane)
                continue
            direction = opt._fused_spectral_update(g, lane, group["spectral_precision"])
            _apply_batch(batch, direction, shrink, lr)
        if pending:
            for batch, direction in zip(pending, batched_spectral(packed, packed_lanes), strict=True):
                _apply_batch(batch, direction, shrink, lr)
        group["step"] += 1
    return loss


def enable_fused_anvil(optimizer: Anvil2, *, compile_spectral: bool = False) -> None:
    """Enable the pilot kernels on a matrix-only, cautious-decay CUDA optimizer."""
    if not isinstance(optimizer, Anvil2):
        raise TypeError("The fused pilot needs an ANVIL II optimizer")
    for group in optimizer.param_groups:
        if not group["cautious_decay"] or any(
            not p.is_cuda or p.ndim != 2 or p.dtype != torch.float32 or not p.is_contiguous()
            for p in group["params"]
        ):
            raise ValueError("The pilot needs cautious decay and contiguous FP32 matrices on CUDA")
    optimizer._fused_spectral_update = (
        torch.compile(spectral_equalized_update, fullgraph=True, dynamic=False)
        if compile_spectral else spectral_equalized_update
    )
    optimizer._batched_spectral = None
    if compile_spectral:
        parameter = next((p for group in optimizer.param_groups for p in group["params"]), None)
        if parameter is not None:
            optimizer._batched_spectral = BatchedSpectralUpdate.from_library(parameter.device)
    optimizer.step = MethodType(torch.optim.Optimizer.profile_hook_step(_step), optimizer)
