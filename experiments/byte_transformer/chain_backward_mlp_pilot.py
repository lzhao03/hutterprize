"""Batch-16 MLP with both input-gradient GEMMs chained on one tile."""

import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from .chain_mlp_pilot import _chain_kernel
from .model import ByteTransformer


@triton.autotune(configs=[
    triton.Config({"BM": 16, "BE": 16, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 16, "BE": 32, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 32, "BE": 32, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 32, "BE": 64, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 64, "BE": 64, "BK": 32}, num_warps=8, num_stages=1),
], key=["D", "E", "DYM", "DYN"])
@triton.jit
def _chain_dx_kernel(DY, W2, PRE, W1, DX, DPRE, DYM: tl.constexpr, DYN: tl.constexpr,
                     D: tl.constexpr, E: tl.constexpr, BM: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    inner = tl.arange(0, BK)
    dx = tl.full((BM, D), 0, tl.float32)
    for panel in tl.range(E // BE, num_stages=1):
        expanded = panel * BE + tl.arange(0, BE)
        da = tl.full((BM, BE), 0, tl.float32)
        for k in tl.static_range(D // BK):
            kk = k * BK + inner
            dy = tl.load(DY + rows[:, None] * DYM + kk[None, :] * DYN)
            w2 = tl.load(W2 + kk[:, None] * E + expanded[None, :])
            da = tl.dot(dy, w2, da)
        z = tl.load(PRE + rows[:, None] * E + expanded[None, :]).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.erf(z * 0.7071067811865475))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * z * z)
        # Match both BF16 boundaries between the two ordinary GEMMs.
        dpre = (da.to(tl.bfloat16).to(tl.float32) * (cdf + z * pdf)).to(tl.bfloat16)
        tl.store(DPRE + rows[:, None] * E + expanded[None, :], dpre)
        w1 = tl.load(W1 + expanded[:, None] * D + cols[None, :])
        dx = tl.dot(dpre, w1, dx)
    tl.store(DX + rows[:, None] * D + cols[None, :], dx)


@torch.library.custom_op("hutter_width_pilot::chain_input_gradient", mutates_args=())
def _chain_input_gradient(dy: Tensor, w2: Tensor, pre: Tensor, w1: Tensor) -> tuple[Tensor, Tensor]:
    rows, width = dy.shape
    dx = dy.new_empty((rows, width))
    dpre = torch.empty_like(pre)
    _chain_dx_kernel[lambda meta: (rows // meta["BM"],)](
        dy, w2, pre, w1, dx, dpre, *dy.stride(), width, w1.shape[0],
    )
    return dx, dpre


@_chain_input_gradient.register_fake
def _fake_gradient(dy: Tensor, w2: Tensor, pre: Tensor, w1: Tensor) -> tuple[Tensor, Tensor]:
    return dy.new_empty(dy.shape), torch.empty_like(pre)


@torch.library.custom_op("hutter_width_pilot::chain_saved_mlp", mutates_args=())
def _chain_saved_mlp(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    rows, width = x.shape
    expanded = w1.shape[0]
    if (rows, width, expanded) != (16384, 256, 1024) or not all(
        t.is_cuda and t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, w1, b1, w2, b2)
    ):
        raise ValueError("Expected the contiguous BF16 width-256, 16384-token workload")
    out = torch.empty_like(x)
    pre = x.new_empty((rows, expanded))
    act = torch.empty_like(pre)
    _chain_kernel[lambda meta: (rows // meta["BM"],)](x, w1, b1, w2, b2, out, pre, act, True, width, expanded)
    return out, pre, act


@_chain_saved_mlp.register_fake
def _fake_forward(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    pre = x.new_empty((x.shape[0], w1.shape[0]))
    return torch.empty_like(x), pre, torch.empty_like(pre)


def _save(ctx: object, inputs: tuple[Tensor, ...], output: tuple[Tensor, ...]) -> None:
    x, w1, _, w2, _ = inputs
    _, pre, act = output
    ctx.save_for_backward(x, w1, w2, pre, act)
    ctx.mark_non_differentiable(pre, act)
    ctx.set_materialize_grads(False)


def _backward(ctx: object, dy: Tensor, grad_pre: Tensor | None, grad_act: Tensor | None) -> tuple[Tensor | None, ...]:
    x, w1, w2, pre, act = ctx.saved_tensors
    dx, dpre = _chain_input_gradient(dy, w2, pre, w1)
    return (dx, dpre.T @ x, dpre.sum(0) if ctx.needs_input_grad[2] else None,
            dy.T @ act, dy.sum(0) if ctx.needs_input_grad[4] else None)


_chain_saved_mlp.register_autograd(_backward, setup_context=_save)


class _ChainBothMLP(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        up, _, down = self
        out, _, _ = _chain_saved_mlp(x.reshape(-1, x.size(-1)).bfloat16(), up.weight.bfloat16(), up.bias.bfloat16(),
                                     down.weight.bfloat16(), down.bias.bfloat16())
        return out.reshape_as(x)


def enable_chain_backward_mlp(model: ByteTransformer) -> None:
    """Use tile-chained forward and input gradients with ordinary full-batch weight gradients."""
    for block in model.blocks:
        block.ff = _ChainBothMLP(*block.ff)
