"""Batch-16 L40S pilot that holds each up-projection tile through the down-projection."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .model import ByteTransformer


@triton.autotune(configs=[
    triton.Config({"BM": 16, "BE": 16, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 16, "BE": 32, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 32, "BE": 32, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 32, "BE": 64, "BK": 32}, num_warps=4, num_stages=1),
    triton.Config({"BM": 64, "BE": 64, "BK": 32}, num_warps=8, num_stages=1),
], key=["D", "E", "SAVE_ACT"])
@triton.jit
def _chain_kernel(X, W1, B1, W2, B2, Y, PRE, ACT, SAVE_ACT: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
                  BM: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    inner = tl.arange(0, BK)
    output = tl.full((BM, D), 0, tl.float32)
    for panel in tl.range(E // BE, num_stages=1):
        expanded = panel * BE + tl.arange(0, BE)
        up = tl.full((BM, BE), 0, tl.float32)
        for k in tl.static_range(D // BK):
            kk = k * BK + inner
            x = tl.load(X + rows[:, None] * D + kk[None, :])
            w = tl.load(W1 + expanded[:, None] * D + kk[None, :])
            up = tl.dot(x, tl.trans(w), up)
        pre = (up + tl.load(B1 + expanded)[None, :]).to(tl.bfloat16)
        tl.store(PRE + rows[:, None] * E + expanded[None, :], pre)
        z = pre.to(tl.float32)
        act = ((0.5 * z) * (1.0 + tl.erf(z * 0.7071067811865475))).to(tl.bfloat16)
        if SAVE_ACT:
            tl.store(ACT + rows[:, None] * E + expanded[None, :], act)
        down = tl.load(W2 + cols[:, None] * E + expanded[None, :])
        output = tl.dot(act, tl.trans(down), output)
    tl.store(Y + rows[:, None] * D + cols[None, :], output + tl.load(B2 + cols)[None, :])


@torch.library.custom_op("hutter_width_pilot::chain_mlp", mutates_args=())
def _chain_mlp(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
               b2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    expanded = w1.shape[0]
    if ((rows, width, expanded) != (16384, 256, 1024) or
        not all(t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous() for t in (x, w1, w2, b1, b2))):
        raise ValueError("The MLP pilot requires the contiguous width-256, 16384-token BF16 workload")
    out = torch.empty_like(x)
    pre = x.new_empty((rows, expanded))
    _chain_kernel[lambda meta: (rows // meta["BM"],)](x, w1, b1, w2, b2, out, pre, pre, False, width, expanded)
    return out, pre


@_chain_mlp.register_fake
def _fake(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
          b2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), x.new_empty((x.shape[0], w1.shape[0]))


def _save(ctx: object, inputs: tuple[torch.Tensor, ...], output: tuple[torch.Tensor, ...]) -> None:
    x, w1, _, w2, _ = inputs
    _, pre = output
    ctx.save_for_backward(x, w1, w2, pre)
    ctx.mark_non_differentiable(pre)
    ctx.set_materialize_grads(False)


def _backward(ctx: object, grad: torch.Tensor, grad_aux: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    x, w1, w2, pre = ctx.saved_tensors
    dpre = torch.ops.aten.gelu_backward.default(grad @ w2, pre, approximate="none")
    dw2 = grad.T @ F.gelu(pre, approximate="none")
    return (dpre @ w1, dpre.T @ x, dpre.sum(0) if ctx.needs_input_grad[2] else None,
            dw2, grad.sum(0) if ctx.needs_input_grad[4] else None)


_chain_mlp.register_autograd(_backward, setup_context=_save)


class _ChainMLP(torch.nn.Sequential):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, _, down = self
        flat = x.reshape(-1, x.size(-1)).bfloat16()
        out, _ = _chain_mlp(flat, up.weight.bfloat16(), up.bias.bfloat16(), down.weight.bfloat16(), down.bias.bfloat16())
        return out.reshape_as(x)


def enable_chain_mlp(model: ByteTransformer) -> None:
    for block in model.blocks:
        block.ff = _ChainMLP(*block.ff)
