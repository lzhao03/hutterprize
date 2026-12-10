"""Fused FP16 query/key clipping and rotary transforms for SM75 training."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as tl


@gluon.jit
def _round_half(value):
    return value.to(tl.float16).to(tl.float32)


@gluon.jit
def _load_pair(X, rows, cols, head, T: tl.constexpr, SB: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr):
    offsets = ((rows // T) * SB + (rows % T) * ST + head * SH)[:, None] + 2 * cols[None, :]
    return tl.load(X + offsets).to(tl.float32), tl.load(X + offsets + 1).to(tl.float32)


@gluon.jit
def _store_pair(X, even, odd, rows, cols, head, HEADS: tl.constexpr):
    offsets = (rows * HEADS + head)[:, None] * 64 + 2 * cols[None, :]
    tl.store(X + offsets, even)
    tl.store(X + offsets + 1, odd)


@gluon.jit
def _trig(Cos, Sin, rows, cols, T: tl.constexpr):
    offsets = (rows % T)[:, None] * 32 + cols[None, :]
    return _round_half(tl.load(Cos + offsets)), _round_half(tl.load(Sin + offsets))


@gluon.jit
def _clip_rotate_forward(
    X, Gain, Cos, Sin, Out, Stats, T: tl.constexpr, HEADS: tl.constexpr, BATCH: tl.constexpr,
    SB: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr, QUERY: tl.constexpr, ROWS: tl.constexpr,
):
    layout: tl.constexpr = tl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS, layout=tl.SliceLayout(1, layout))
    head = tl.program_id(1)
    cols = tl.arange(0, 32, layout=tl.SliceLayout(0, layout))
    even, odd = _load_pair(X, rows, cols, head, T, SB, SH, ST)
    if QUERY:
        even *= tl.load(Gain + head * 64 + 2 * cols)[None, :]
        odd *= tl.load(Gain + head * 64 + 2 * cols + 1)[None, :]

    norm = tl.sqrt(tl.sum(even * even + odd * odd, axis=1))
    inv = 1.0 / (norm + 1e-6)
    scale = tl.minimum(1.0, 16.0 * inv)
    # Save both coefficients of the clipping Jacobian for backward.
    correction = tl.where(scale < 1, scale * inv / tl.maximum(norm, 1e-12), 0.0)
    offsets = rows * HEADS + head
    tl.store(Stats + offsets, scale)
    tl.store(Stats + BATCH * T * HEADS + offsets, correction)

    even = _round_half(even * scale[:, None])
    odd = _round_half(odd * scale[:, None])
    cos, sin = _trig(Cos, Sin, rows, cols, T)
    # Match the FP16 clipping output and FP16 products in the rotary transform.
    q_even = _round_half(even * cos) - _round_half(odd * sin)
    q_odd = _round_half(even * sin) + _round_half(odd * cos)
    _store_pair(Out, q_even, q_odd, rows, cols, head, HEADS)


@gluon.jit
def _clip_rotate_backward(
    X, Gain, Cos, Sin, DY, Stats, DX, Partials, T: tl.constexpr, HEADS: tl.constexpr, BATCH: tl.constexpr,
    SB: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr, GB: tl.constexpr, GH: tl.constexpr,
    GT: tl.constexpr, QUERY: tl.constexpr, ROWS: tl.constexpr,
):
    layout: tl.constexpr = tl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    block = tl.program_id(0)
    rows = block * ROWS + tl.arange(0, ROWS, layout=tl.SliceLayout(1, layout))
    head = tl.program_id(1)
    cols = tl.arange(0, 32, layout=tl.SliceLayout(0, layout))
    dy_even, dy_odd = _load_pair(DY, rows, cols, head, T, GB, GH, GT)
    cos, sin = _trig(Cos, Sin, rows, cols, T)
    grad_even = _round_half(dy_even * cos) + _round_half(dy_odd * sin)
    grad_odd = _round_half(dy_odd * cos) - _round_half(dy_even * sin)

    offsets = rows * HEADS + head
    scale = tl.load(Stats + offsets)
    correction = tl.load(Stats + BATCH * T * HEADS + offsets)
    raw_even, raw_odd = _load_pair(X, rows, cols, head, T, SB, SH, ST)
    if QUERY:
        gain_even = tl.load(Gain + head * 64 + 2 * cols)
        gain_odd = tl.load(Gain + head * 64 + 2 * cols + 1)
        even = raw_even * gain_even[None, :]
        odd = raw_odd * gain_odd[None, :]
    else:
        even, odd = raw_even, raw_odd

    dot = tl.sum(grad_even * even + grad_odd * odd, axis=1) * correction
    dx_even = grad_even * scale[:, None] - even * dot[:, None]
    dx_odd = grad_odd * scale[:, None] - odd * dot[:, None]
    if QUERY:
        dest = (block * HEADS + head) * 64 + 2 * cols
        tl.store(Partials + dest, tl.sum(dx_even * raw_even, axis=0))
        tl.store(Partials + dest + 1, tl.sum(dx_odd * raw_odd, axis=0))
        dx_even *= gain_even[None, :]
        dx_odd *= gain_odd[None, :]
    _store_pair(DX, dx_even, dx_odd, rows, cols, head, HEADS)


def _attention_layout(x):
    batch, heads, tokens, width = x.shape
    return x.new_empty((batch, tokens, heads, width)).transpose(1, 2)


@torch.library.custom_op("hutter_turing_qk_rope::forward", mutates_args=())
def _forward(
    q: torch.Tensor, k: torch.Tensor, gain: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, tokens, _ = q.shape
    out_q, out_k, q_stats, k_stats = _forward_shape(q, k, gain, cos, sin)
    gain, cos, sin = gain.contiguous(), cos.contiguous(), sin.contiguous()
    rows = 8
    for src, out, stats, query in ((q, out_q, q_stats, True), (k, out_k, k_stats, False)):
        _clip_rotate_forward[(batch * tokens // rows, heads)](
            src, gain, cos, sin, out, stats, tokens, heads, batch, *src.stride()[:3], query, rows,
            enable_fp_fusion=False,
        )
    return out_q, out_k, q_stats, k_stats


@_forward.register_fake
def _forward_shape(q, k, gain, cos, sin):
    batch, heads, tokens, _ = q.shape
    return _attention_layout(q), _attention_layout(k), gain.new_empty((2, batch, tokens, heads)), gain.new_empty(
        (2, batch, tokens, heads),
    )


@torch.library.custom_op("hutter_turing_qk_rope::backward", mutates_args=())
def _backward(
    q: torch.Tensor, k: torch.Tensor, gain: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    dq: torch.Tensor, dk: torch.Tensor, q_stats: torch.Tensor, k_stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, tokens, _ = q.shape
    dx_q, dx_k, partials = _backward_shape(q, k, gain, cos, sin, dq, dk, q_stats, k_stats)
    gain, cos, sin = gain.contiguous(), cos.contiguous(), sin.contiguous()
    rows = 16
    for src, grad, stats, dest, query in ((q, dq, q_stats, dx_q, True), (k, dk, k_stats, dx_k, False)):
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        _clip_rotate_backward[(batch * tokens // rows, heads)](
            src, gain, cos, sin, grad, stats, dest, partials, tokens, heads, batch,
            *src.stride()[:3], *grad.stride()[:3], query, rows, enable_fp_fusion=False,
        )
    return dx_q, dx_k, partials


@_backward.register_fake
def _backward_shape(q, k, gain, cos, sin, dq, dk, q_stats, k_stats):
    batch, heads, tokens, width = q.shape
    return _attention_layout(q), _attention_layout(k), gain.new_empty((batch * tokens // 16, heads, width))


class _ClipRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, gain, cos, sin):
        out_q, out_k, q_stats, k_stats = _forward(q, k, gain, cos, sin)
        ctx.save_for_backward(q, k, gain, cos, sin, q_stats, k_stats)
        return out_q, out_k

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, gain, cos, sin, q_stats, k_stats = ctx.saved_tensors
        dq, dk, partials = _backward(q, k, gain, cos, sin, dq, dk, q_stats, k_stats)
        return dq, dk, partials.sum(0), None, None


def clip_and_rotate(q, k, gain, cos, sin):
    return _ClipRotate.apply(q, k, gain, cos, sin)
