"""Optional SM75 attention backward for the byte-only 1,024-token loop."""

from importlib import import_module

import torch

from .model import ByteTransformer, RotaryBlock
from .turing_qk_rope import clip_and_rotate


def _normalize_with_sink(output, lse, sink):
    real_lse = lse[..., :sink.size(-1)]
    combined = torch.logaddexp(real_lse, sink.float())
    real_mass = (real_lse - combined).exp()
    sink_mass = (sink.float() - combined).exp()
    # The efficient kernel may pad the logsumexp buffer to a multiple of 32.
    adjusted_lse = torch.cat((combined, lse[..., sink.size(-1):]), dim=-1)
    return (output.float() * real_mass[..., None]).to(output.dtype), adjusted_lse, sink_mass


def _sink_grad(grad_output, output, sink_mass):
    delta = (grad_output.float() * output.float()).sum(-1)
    return -sink_mass * delta


class _TuringCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window, sink):
        output, lse, *_ = torch.ops.aten._efficient_attention_forward(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            None, None, None, None, None, 0.0, 1, True, window_size=window,
        )
        output = output.transpose(1, 2)
        sink_mass = None
        if sink is not None:
            output, lse, sink_mass = _normalize_with_sink(output, lse, sink)
            ctx.sink_dtype = sink.dtype
        ctx.save_for_backward(q, k, v, output, lse, sink_mass)
        ctx.window_left = -1 if window is None else window - 1
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, output, lse, sink_mass = ctx.saved_tensors
        # Legacy backward recomputes the real weights from the combined LSE and
        # uses the renormalized output for the softmax gradient's row sum.
        dq, dk, dv, _ = torch.ops.flash_attn_legacy.backward(
            grad_output, q, k, v, output, lse, 0.125, True, ctx.window_left, 0, 0.0, None,
        )
        dsink = None if sink_mass is None else _sink_grad(grad_output, output, sink_mass).to(ctx.sink_dtype)
        return dq, dk, dv, None, dsink


@torch.library.custom_op("hutter_turing_attention::relative_backward", mutates_args=())
def _relative_backward(
    grad: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
    out: torch.Tensor, lse: torch.Tensor, seed: torch.Tensor, offset: torch.Tensor,
    rows_q: int, rows_k: int, window: int | None, scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # The CUDA kernel accepts window_size. PyTorch's fake implementation does not.
    grads = torch.ops.aten._efficient_attention_backward(
        grad, q, k, v, bias, out, None, None, rows_q, rows_k, lse, 0.0, seed, offset,
        1, True, scale=scale, window_size=window,
    )
    return tuple(g.contiguous() for g in grads)


@_relative_backward.register_fake
def _relative_backward_fake(grad, q, k, v, bias, out, lse, seed, offset, rows_q, rows_k, window, scale):
    return tuple(x.new_empty(x.shape) for x in (q, k, v, bias))


class _TuringRelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, window, scale, sink):
        out, lse, seed, offset, rows_q, rows_k = torch.ops.aten._efficient_attention_forward(
            q, k, v, bias, None, None, None, None, 0.0, 1, True, scale=scale, window_size=window,
        )
        sink_mass = None
        if sink is not None:
            out, lse, sink_mass = _normalize_with_sink(out.transpose(1, 2), lse, sink)
            out = out.transpose(1, 2)
            ctx.sink_dtype = sink.dtype
        ctx.save_for_backward(q, k, v, bias, out, lse, seed, offset, sink_mass)
        ctx.rows_q, ctx.rows_k = rows_q, rows_k
        ctx.window, ctx.scale = window, scale
        return out

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, bias, out, lse, seed, offset, sink_mass = ctx.saved_tensors
        dq, dk, dv, dbias = _relative_backward(
            grad_output, q, k, v, bias, out, lse, seed, offset, ctx.rows_q, ctx.rows_k, ctx.window, ctx.scale)
        dsink = None if sink_mass is None else _sink_grad(
            grad_output.transpose(1, 2), out.transpose(1, 2), sink_mass).to(ctx.sink_dtype)
        return dq, dk, dv, dbias, None, None, dsink


class _TuringRotaryBlock(RotaryBlock):
    def _prepare_qk(self, q, k, cos, sin):
        if (
            self.training and self.qk_l2_mode == "inkling_clip" and cos is not None
            and q.is_cuda and q.dtype == k.dtype == torch.float16 and q.shape[-2:] == (1024, 64)
            and k.shape == q.shape and q.stride(-1) == k.stride(-1) == 1
            and self.qk_query_scale.dtype == torch.float32
        ):
            q, k = clip_and_rotate(q, k, self.qk_query_scale, cos, sin)
            return q, k, None
        return super()._prepare_qk(q, k, cos, sin)

    def _causal_attention(self, q, k, v, scale):
        if self.training and q.is_cuda and q.dtype == torch.float16 and q.shape[-2:] == (1024, 64) and scale is None:
            window = self.attention_window if 0 < self.attention_window < q.size(-2) else None
            return _TuringCausalAttention.apply(q, k, v, window, None)
        return super()._causal_attention(q, k, v, scale)

    def _relative_attention(self, q, k, v, bias, scale):
        if q.is_cuda and q.dtype == torch.float16 and q.size(-2) % 8 == 0:
            window = self.attention_window or None
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
            return _TuringRelativeAttention.apply(q, k, v, bias.contiguous(), window, scale, None).transpose(1, 2)
        return super()._relative_attention(q, k, v, bias, scale)

    def _attention_with_sink(self, q, k, v, sink, scale, bias=None):
        if q.is_cuda and q.dtype == torch.float16:
            window = self.attention_window if 0 < self.attention_window < q.size(-2) else None
            if bias is None and q.shape[-2:] == (1024, 64) and scale is None:
                return _TuringCausalAttention.apply(q, k, v, window, sink)
            if bias is not None and q.size(-2) % 8 == 0:
                q, k, v = (x.transpose(1, 2) for x in (q, k, v))
                return _TuringRelativeAttention.apply(q, k, v, bias.contiguous(), window, scale, sink).transpose(1, 2)
        return super()._attention_with_sink(q, k, v, sink, scale, bias)


def enable_turing_attention_backward(model: ByteTransformer) -> None:
    """Enable the patched FlashAttention Legacy kernel before torch.compile."""
    if not model.fp16_residual or (model.width, model.heads, model.context) != (256, 4, 1024):
        raise ValueError("Turing attention requires the width-256 byte-only FP16 residual loop at context 1,024")
    device = model.emb.weight.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("Move the model to an SM75 CUDA device before enabling Turing attention")

    try:
        extension = import_module("flash_attn_legacy_cuda")
        import_module("flash_attn_legacy")  # Registers fake implementations for torch.compile.
    except ImportError as exc:
        raise RuntimeError("Build FlashAttention Legacy v1.1.0 with turing_attention_legacy.patch") from exc
    if not getattr(extension, "hutter_sm75_causal_backward", False):
        raise RuntimeError("Build FlashAttention Legacy v1.1.0 with turing_attention_legacy.patch")

    for block in model.blocks:
        block.__class__ = _TuringRotaryBlock
