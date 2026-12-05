"""Row-tiled, exact-GELU MLP pilot for the loop's matrix-only BF16 training."""

import torch
import torch.nn.functional as F

from .model import ByteTransformer


@torch.library.custom_op("hutter_tiled_mlp::forward", mutates_args=())
def _forward(
    x: torch.Tensor, up: torch.Tensor, up_bias: torch.Tensor, down: torch.Tensor,
    down_bias: torch.Tensor, tile_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pre = x.new_empty((x.size(0), up.size(0)))
    y = x.new_empty((x.size(0), down.size(0)))
    # Write the two GEMM outputs directly into the slices retained by the caller.
    for start in range(0, x.size(0), tile_rows):
        rows = slice(start, start + tile_rows)
        torch.addmm(up_bias, x[rows], up.T, out=pre[rows])
        act = F.gelu(pre[rows], approximate="none")
        torch.addmm(down_bias, act, down.T, out=y[rows])
    return y, pre


@_forward.register_fake
def _forward_fake(
    x: torch.Tensor, up: torch.Tensor, up_bias: torch.Tensor, down: torch.Tensor,
    down_bias: torch.Tensor, tile_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty((x.size(0), down.size(0))), x.new_empty((x.size(0), up.size(0)))


def _accumulate_dw(
    result: torch.Tensor, left: torch.Tensor, right: torch.Tensor, first: bool,
) -> None:
    beta = 0 if first else 1
    if left.is_cuda:
        # BF16 GEMM inputs, FP32 dot products and cross-tile accumulation.
        torch.ops.aten.addmm.dtype_out(result, left, right, torch.float32, beta=beta, out=result)
    else:
        result.addmm_(left.float(), right.float(), beta=beta)


@torch.library.custom_op("hutter_tiled_mlp::backward", mutates_args=())
def _backward(
    dy: torch.Tensor, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
    pre: torch.Tensor, tile_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x)
    dup = torch.empty_like(up, dtype=torch.float32)
    ddown = torch.empty_like(down, dtype=torch.float32)
    for start in range(0, x.size(0), tile_rows):
        rows = slice(start, start + tile_rows)
        upstream = dy[rows]
        z = pre[rows]
        act = F.gelu(z, approximate="none")
        _accumulate_dw(ddown, upstream.T, act, first=start == 0)
        dact = upstream @ down
        dz = torch.ops.aten.gelu_backward.default(dact, z, approximate="none")
        torch.mm(dz, up, out=dx[rows])
        _accumulate_dw(dup, dz.T, x[rows], first=start == 0)
    return dx, dup.to(up.dtype), ddown.to(down.dtype)


@_backward.register_fake
def _backward_fake(
    dy: torch.Tensor, x: torch.Tensor, up: torch.Tensor, down: torch.Tensor,
    pre: torch.Tensor, tile_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(up), torch.empty_like(down)


def _setup_context(ctx: object, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, up, _, down, _, tile_rows = inputs
    _, pre = output
    ctx.save_for_backward(x, up, down, pre)
    ctx.tile_rows = tile_rows
    ctx.mark_non_differentiable(pre)
    ctx.set_materialize_grads(False)


def _autograd_backward(
    ctx: object, dy: torch.Tensor, dpre: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    dx, dup, ddown = _backward(dy, *ctx.saved_tensors, ctx.tile_rows)
    return dx, dup, None, ddown, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


def enable_tiled_mlp(model: ByteTransformer, tile_rows: int) -> None:
    if tile_rows <= 0:
        raise ValueError("Expected a positive MLP tile size")

    class TiledMLP(torch.nn.Sequential):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            up, _, down = self
            if not torch.is_autocast_enabled(x.device.type) or torch.get_autocast_dtype(x.device.type) != torch.bfloat16:
                return super().forward(x)
            y, _ = _forward(x.reshape(-1, x.size(-1)).bfloat16(), up.weight.bfloat16(),
                            up.bias.bfloat16(), down.weight.bfloat16(), down.bias.bfloat16(), tile_rows)
            return y.reshape(*x.shape[:-1], down.out_features)

    for block in model.blocks:
        up, activation, down = block.ff
        if (not isinstance(activation, torch.nn.GELU) or activation.approximate != "none"
                or up.bias is None or down.bias is None or up.bias.requires_grad or down.bias.requires_grad):
            raise ValueError("This pilot requires exact GELU and frozen linear biases")
        block.ff = TiledMLP(*block.ff)
