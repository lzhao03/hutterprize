"""Optional SM75 attention backward for the byte-only 1,024-token loop."""

from importlib import import_module

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from experiments.byte_transformer.model import ByteTransformer, RotaryBlock
from .turing_qk_rope import clip_and_rotate



@triton.jit
def _sink_linear_forward_kernel(X, W, Out, ROWS, WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < ROWS
    acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for part in tl.static_range(WIDTH // BLOCK_K):
        cols = part * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(X + rows[:, None] * WIDTH + cols[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        acc0 += tl.sum(x * tl.load(W + cols).to(tl.float32)[None, :], 1)
        acc1 += tl.sum(x * tl.load(W + WIDTH + cols).to(tl.float32)[None, :], 1)
        acc2 += tl.sum(x * tl.load(W + 2 * WIDTH + cols).to(tl.float32)[None, :], 1)
        acc3 += tl.sum(x * tl.load(W + 3 * WIDTH + cols).to(tl.float32)[None, :], 1)
    tl.store(Out + rows * 4, acc0.to(tl.float16), mask)
    tl.store(Out + rows * 4 + 1, acc1.to(tl.float16), mask)
    tl.store(Out + rows * 4 + 2, acc2.to(tl.float16), mask)
    tl.store(Out + rows * 4 + 3, acc3.to(tl.float16), mask)


@triton.jit
def _sink_linear_backward_kernel(DY, X, W, Dx, DW, ROWS, WIDTH: tl.constexpr,
                                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, REDUCTION_CTAS: tl.constexpr):
    column_part = tl.program_id(0)
    reduction = tl.program_id(1)
    cols = column_part * BLOCK_N + tl.arange(0, BLOCK_N)
    heads = tl.arange(0, 16)
    valid_head = heads < 4
    weights = tl.load(W + heads[:, None] * WIDTH + cols[None, :], mask=valid_head[:, None], other=0.0).to(tl.float16)
    dw = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    tiles = tl.cdiv(ROWS, BLOCK_M)
    tile = reduction
    while tile < tiles:
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = rows < ROWS
        dy = tl.load(DY + rows[:, None] * 4 + heads[None, :], mask=mask[:, None] & valid_head[None, :], other=0.0)
        x = tl.load(X + rows[:, None] * WIDTH + cols[None, :], mask=mask[:, None], other=0.0)
        dx = tl.dot(dy, weights)
        tl.store(Dx + rows[:, None] * WIDTH + cols[None, :], dx.to(tl.float16), mask[:, None])
        dw += tl.dot(tl.trans(dy), x)
        tile += REDUCTION_CTAS
    partial = DW + reduction * 4 * WIDTH
    tl.store(partial + heads[:, None] * WIDTH + cols[None, :], dw, valid_head[:, None])


@triton.jit
def _sink_reduce_kernel(Partial, Out, CTAS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    reduction = 0
    while reduction < CTAS:
        total += tl.load(Partial + reduction * 4 * WIDTH + head * WIDTH + cols)
        reduction += 1
    tl.store(Out + head * WIDTH + cols, total.to(tl.float16))


@torch.library.triton_op("hutter_turing_attention::sink_linear_forward", mutates_args=())
def _sink_linear_forward(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x, weight = x.contiguous(), weight.contiguous()
    rows = x.size(0)
    out = torch.empty((rows, 4), device=x.device, dtype=torch.float16)
    torch.library.wrap_triton(_sink_linear_forward_kernel)[(triton.cdiv(rows, 64),)](
        x, weight, out, rows, 256, 64, 64, num_warps=4,
    )
    return out


@torch.library.triton_op("hutter_turing_attention::sink_linear_backward", mutates_args=())
def _sink_linear_backward(dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dy, x, weight = dy.contiguous(), x.contiguous(), weight.contiguous()
    rows = x.size(0)
    dx = torch.empty_like(x)
    ctas = 64
    partial = torch.empty((ctas, 4, 256), device=x.device, dtype=torch.float32)
    torch.library.wrap_triton(_sink_linear_backward_kernel)[(4, ctas)](
        dy, x, weight, dx, partial, rows, 256, 64, 64, ctas, num_warps=4,
    )
    dw = torch.empty((4, 256), device=x.device, dtype=torch.float16)
    torch.library.wrap_triton(_sink_reduce_kernel)[(4, 4)](partial, dw, ctas, 256, 64, num_warps=2)
    return dx, dw


class _FusedSinkLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        flat = x.reshape(-1, x.size(-1))
        out = _sink_linear_forward(flat, weight)
        ctx.save_for_backward(flat, weight)
        ctx.shape = x.shape
        return out.reshape(*x.shape[:-1], 4)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx, dw = _sink_linear_backward(grad.reshape(-1, 4), x, weight)
        return dx.reshape(ctx.shape), dw.to(weight.dtype)


@triton.jit
def _sink_normalize_kernel(OutIn, LseIn, Sink, Out, LseOut, SinkMass,
                           SB, ST, SH, TOTAL, T: tl.constexpr, PADDED: tl.constexpr,
                           D: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < TOTAL
    t = rows % PADDED
    bh = rows // PADDED
    b = bh // H
    h = bh % H
    cols = tl.arange(0, D)
    lse = tl.load(LseIn + rows, mask=row_mask, other=0.0)
    valid = (t < T) & row_mask
    sink = tl.load(Sink + (b * H + h) * T + t, mask=valid, other=0.0).to(tl.float32)
    combined = tl.log(tl.exp(lse) + tl.exp(sink))
    real_mass = tl.exp(lse - combined)
    sink_mass = tl.exp(sink - combined)
    adjusted = tl.where(t < T, combined, lse)
    tl.store(LseOut + rows, adjusted, row_mask)
    source = b[:, None] * SB + t[:, None] * ST + h[:, None] * SH + cols[None, :]
    values = tl.load(OutIn + source, mask=valid[:, None], other=0.0).to(tl.float32)
    tl.store(Out + source, (values * real_mass[:, None]).to(tl.float16), valid[:, None])
    tl.store(SinkMass + bh * T + t, sink_mass, valid)


@torch.library.triton_op("hutter_turing_attention::sink_normalize", mutates_args=())
def _sink_normalize(output: torch.Tensor, lse: torch.Tensor, sink: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, h, t, d = output.shape
    padded = lse.size(-1)
    out = torch.empty_strided(output.shape, output.stride(), device=output.device, dtype=output.dtype)
    adjusted = torch.empty_like(lse)
    sink_mass = torch.empty((b, h, t), device=output.device, dtype=torch.float32)
    torch.library.wrap_triton(_sink_normalize_kernel)[(triton.cdiv(b * h * padded, 8),)](
        output, lse, sink.contiguous(), out, adjusted, sink_mass,
        output.stride(0), output.stride(2), output.stride(1),
        b * h * padded, t, padded, d, h, 8, num_warps=4,
    )
    return out, adjusted, sink_mass


@triton.jit
def _sink_grad_kernel(DY, Out, SinkMass, DSink,
                      DYB, DYT, DYH, OB, OT, OH, TOTAL,
                      T: tl.constexpr, D: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < TOTAL
    t = rows % T
    bh = rows // T
    b = bh // H
    h = bh % H
    cols = tl.arange(0, D)
    dy_source = b[:, None] * DYB + t[:, None] * DYT + h[:, None] * DYH + cols[None, :]
    out_source = b[:, None] * OB + t[:, None] * OT + h[:, None] * OH + cols[None, :]
    dy = tl.load(DY + dy_source, mask=row_mask[:, None], other=0.0).to(tl.float32)
    out = tl.load(Out + out_source, mask=row_mask[:, None], other=0.0).to(tl.float32)
    mass = tl.load(SinkMass + rows, mask=row_mask, other=0.0)
    tl.store(DSink + rows, -mass * tl.sum(dy * out, 1), row_mask)


@torch.library.triton_op("hutter_turing_attention::sink_grad", mutates_args=())
def _sink_grad_fused(grad_output: torch.Tensor, output: torch.Tensor, sink_mass: torch.Tensor) -> torch.Tensor:
    b, h, t, d = output.shape
    dsink = torch.empty_like(sink_mass)
    torch.library.wrap_triton(_sink_grad_kernel)[(triton.cdiv(b * h * t, 8),)](
        grad_output, output, sink_mass.contiguous(), dsink,
        grad_output.stride(0), grad_output.stride(2), grad_output.stride(1),
        output.stride(0), output.stride(2), output.stride(1),
        b * h * t, t, d, h, 8, num_warps=4,
    )
    return dsink


def _fused_normalize_with_sink(output, lse, sink):
    return _sink_normalize(output, lse, sink)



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
            output, lse, sink_mass = _fused_normalize_with_sink(output, lse, sink)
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
        dsink = None if sink_mass is None else _sink_grad_fused(grad_output, output, sink_mass).to(ctx.sink_dtype)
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
            out, lse, sink_mass = _fused_normalize_with_sink(out.transpose(1, 2), lse, sink)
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
        dsink = None if sink_mass is None else _sink_grad_fused(
            grad_output.transpose(1, 2), out.transpose(1, 2), sink_mass).to(ctx.sink_dtype)
        return dq, dk, dv, dbias, None, None, dsink


class _TuringRotaryBlock(RotaryBlock):
    _turing_fast_score = False

    def _prepare_qk(self, q, k, cos, sin):
        if (
            (self.training or self._turing_fast_score) and self.qk_l2_mode == "inkling_clip" and cos is not None
            and q.is_cuda and q.dtype == k.dtype == torch.float16 and q.shape[-2:] == (1024, 64)
            and k.shape == q.shape and q.stride(-1) == k.stride(-1) == 1
            and self.qk_query_scale.dtype == torch.float32
        ):
            q, k = clip_and_rotate(q, k, self.qk_query_scale, cos, sin)
            return q, k, None
        return super()._prepare_qk(q, k, cos, sin)

    def _causal_attention(self, q, k, v, scale):
        if ((self.training or self._turing_fast_score) and q.is_cuda and q.dtype == torch.float16
                and q.shape[-2:] == (1024, 64) and scale is None):
            window = self.attention_window if 0 < self.attention_window < q.size(-2) else None
            return _TuringCausalAttention.apply(q, k, v, window, None)
        return super()._causal_attention(q, k, v, scale)

    def _relative_attention(self, q, k, v, bias, scale):
        if q.is_cuda and q.dtype == torch.float16 and q.size(-2) % 8 == 0:
            window = self.attention_window or None
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
            return _TuringRelativeAttention.apply(q, k, v, bias.contiguous(), window, scale, None).transpose(1, 2)
        return super()._relative_attention(q, k, v, bias, scale)

    def attention(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  inputs: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        b, t, _ = x.shape
        if inputs is None:
            h = self.n1(x)
            q, k, v = (
                self.qkv(h)
                .reshape(b, t, 3, self.heads, self.width // self.heads)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            if hasattr(self, "k_mix"):
                k = self.k_mix(h, k.transpose(1, 2)).transpose(1, 2)
                v = self.v_mix(h, v.transpose(1, 2)).transpose(1, 2)
        else:
            h, key_input, value_input = (self.n1(source) for source in inputs)
            q, k, v = (
                F.linear(source, weight, bias).reshape(b, t, self.heads, -1).transpose(1, 2)
                for source, weight, bias in zip((h, key_input, value_input), self.qkv.weight.chunk(3),
                                                self.qkv.bias.chunk(3), strict=True)
            )
        relative = hasattr(self, "relative_position_bias")
        q, k, scale = self._prepare_qk(q, k, None if relative else cos[:t], None if relative else sin[:t])
        if self.value_rms_norm:
            v = F.rms_norm(v.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
        bias = self.relative_position_bias(h) if relative else None
        if hasattr(self, "attention_sink"):
            if ((self.training or self._turing_fast_score) and h.is_cuda and h.dtype == torch.float16
                    and h.size(-1) == 256 and self.heads == 4):
                sink = _FusedSinkLinear.apply(h, self.attention_sink.weight).transpose(1, 2)
            else:
                sink = self.attention_sink(h).transpose(1, 2)
            a = self._attention_with_sink(q, k, v, sink, scale, bias)
        elif relative:
            a = self._relative_attention(q, k, v, bias, scale)
        else:
            a = self._causal_attention(q, k, v, scale)
        return self.out(a.transpose(1, 2).reshape(b, t, self.width))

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
