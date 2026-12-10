"""Reproduce one attention backward call from the batch-64 Turing trace."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def main() -> None:
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    batch, context, heads, depth = 64, 1024, 4, 64
    options = dict(device="cuda", dtype=torch.float16)
    query, key = [
        torch.randn(batch, heads, context, depth, **options).requires_grad_()
        for _ in range(2)
    ]
    packed = torch.randn(batch, context, 3, heads, depth, **options)
    value = packed[:, :, 2].transpose(1, 2).requires_grad_()
    grad_output = torch.randn(batch, context, heads, depth, **options).transpose(1, 2)

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        torch.autograd.grad(output, (query, key, value), grad_output, retain_graph=True)
        torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        with torch.cuda.nvtx.range("attention_backward"):
            gradients = torch.autograd.grad(output, (query, key, value), grad_output)
        end.record()
        end.synchronize()

    if not all(torch.isfinite(grad).all().item() for grad in gradients):
        raise FloatingPointError("Nonfinite attention gradients")
    print(f"Attention backward CUDA event time {start.elapsed_time(end):.3f} ms")


if __name__ == "__main__":
    main()
