"""Batch-16 training pilot fusing the down-projection input gradient and exact GELU backward."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn

from .model import ByteTransformer


@triton.autotune(
    configs=[
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 64}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _dpre_kernel(
    DY, Weight, Pre, DPre, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    DYM: tl.constexpr, DYK: tl.constexpr, WK: tl.constexpr, WN: tl.constexpr,
    PM: tl.constexpr, PN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # All benchmark dimensions are divisible by the tile sizes and eight row tiles.
    pid = tl.program_id(0)
    group = 8 * (N // BN)
    rows = (pid // group * 8 + pid % 8) * BM + tl.arange(0, BM)
    cols = (pid % group // 8) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    grad = DY + rows[:, None] * DYM + ks[None, :] * DYK
    weight = Weight + ks[:, None] * WK + cols[None, :] * WN
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(K // BK):
        acc = tl.dot(tl.load(grad), tl.load(weight), acc)
        grad += BK * DYK
        weight += BK * WK

    # The ordinary BF16 matrix product rounds before the exact-erf GELU derivative.
    da = acc.to(tl.bfloat16).to(tl.float32)
    z = tl.load(Pre + rows[:, None] * PM + cols[None, :] * PN).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.erf(z * 0.7071067811865475))
    pdf = 0.3989422804014327 * tl.exp(-0.5 * z * z)
    tl.store(DPre + rows[:, None] * N + cols[None, :], da * (cdf + z * pdf))


@torch.library.triton_op("hutter_width_pilot::down_dx_gelu_backward", mutates_args=())
def _down_dx_gelu_backward(dy: Tensor, weight: Tensor, pre: Tensor) -> Tensor:
    m, k = dy.shape
    n = weight.shape[1]
    dpre = pre.new_empty((m, n))

    def grid(meta: dict[str, int]) -> tuple[int]:
        return ((m // meta["BM"]) * (n // meta["BN"]),)

    torch.library.wrap_triton(_dpre_kernel)[grid](
        dy, weight, pre, dpre, m, n, k, *dy.stride(), *weight.stride(), *pre.stride(),
    )
    return dpre


class _GeluDown(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, pre: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        activation = F.gelu(pre, approximate="none")
        ctx.save_for_backward(pre, weight, activation)
        return F.linear(activation, weight, bias)

    @staticmethod
    def backward(ctx: object, dy: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        pre, weight, activation = ctx.saved_tensors
        dpre = _down_dx_gelu_backward(dy, weight, pre)
        return dpre, dy.T @ activation, dy.sum(0) if ctx.needs_input_grad[2] else None


class _EpilogueMLP(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        up, gelu, down = self
        pre = up(x)
        if (pre.device.type != "cuda" or pre.dtype != torch.bfloat16 or
                pre.shape != (16, 1024, 1024)):
            return down(gelu(pre))
        out = _GeluDown.apply(pre.flatten(0, 1), down.weight.bfloat16(), down.bias.bfloat16())
        return out.reshape_as(x)


def enable_epilogue_mlp(model: ByteTransformer) -> None:
    """Use the full-size backward epilogue in all six applications of the four FFNs."""
    for block in model.blocks:
        up, gelu, down = block.ff
        if (up.in_features, up.out_features, down.out_features, gelu.approximate) != (256, 1024, 256, "none"):
            raise ValueError("Expected a width-256 MLP with exact GELU")
        block.ff = _EpilogueMLP(*block.ff)
