"""Split weight gradients for the width-256 byte-only RoPE loop on Turing."""

import torch
import torch.nn.functional as F
from torch import nn

from experiments.byte_transformer.model import ByteTransformer


class _SplitWeightGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, splits):
        ctx.save_for_backward(x, weight)
        ctx.splits = splits
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        grad = grad_output.reshape(-1, weight.size(0)).contiguous()
        inputs = x.reshape(-1, weight.size(1)).contiguous()
        splits = ctx.splits
        grad_chunks = grad.unflatten(0, (splits, -1)).transpose(1, 2)
        input_chunks = inputs.unflatten(0, (splits, -1))
        partials = torch.bmm(grad_chunks, input_chunks, out_dtype=torch.float32)
        grad_weight = partials.sum(dim=0).to(weight.dtype)
        grad_bias = grad.sum(dim=0) if ctx.needs_input_grad[2] else None
        return (grad @ weight).reshape_as(x), grad_weight, grad_bias, None


class _SplitWeightLinear(nn.Linear):
    def __init__(self, linear: nn.Linear, splits: int):
        super().__init__(linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta")
        self.weight = linear.weight
        self.bias = linear.bias
        self.splits = splits
        self.train(linear.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.numel() // self.in_features
        if (
            self.training and x.is_cuda and x.dtype == torch.float16
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
            and rows >= self.splits and rows % self.splits == 0
        ):
            bias = self.bias.half() if self.bias is not None else None
            return _SplitWeightGrad.apply(x, self.weight.half(), bias, self.splits)
        return super().forward(x)


def enable_turing_split_weight_grad(model: ByteTransformer) -> None:
    """Apply the batch-64 Turing split counts before compiling the model."""
    if not model.fp16_residual or model.width != 256 or any(block.ff[0].out_features != 1024 for block in model.blocks):
        raise ValueError("Turing split weight gradients require the width-256 FP16 residual loop with 1,024 MLP features")
    for block in model.blocks:
        block.out = _SplitWeightLinear(block.out, splits=32)
        block.ff[0] = _SplitWeightLinear(block.ff[0], splits=16)
        block.ff[2] = _SplitWeightLinear(block.ff[2], splits=16)
