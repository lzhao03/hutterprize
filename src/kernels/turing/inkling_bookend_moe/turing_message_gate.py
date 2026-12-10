"""Fused Inkling loop-message gate pre/post kernels for SM75 training."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_pre_forward_kernel(Current, Message, Gate, InvC, InvM, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    current = tl.load(Current + row * W + cols).to(tl.float32)
    message = tl.load(Message + row * W + cols).to(tl.float32)
    inv_c = tl.rsqrt(tl.sum(current * current, 0) / W + 1e-6)
    inv_m = tl.rsqrt(tl.sum(message * message, 0) / W + 1e-6)
    tl.store(InvC + row, inv_c)
    tl.store(InvM + row, inv_m)
    tl.store(Gate + row * (2 * W) + cols, (current * inv_c).to(tl.float16))
    tl.store(Gate + row * (2 * W) + W + cols, (message * inv_m).to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::pre_forward", mutates_args=())
def _gate_pre_forward(current: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    current, message = current.contiguous(), message.contiguous()
    rows, width = current.shape
    gate = torch.empty((rows, 2 * width), device=current.device, dtype=torch.float16)
    inv_c = torch.empty((rows,), device=current.device, dtype=torch.float32)
    inv_m = torch.empty_like(inv_c)
    torch.library.wrap_triton(_gate_pre_forward_kernel)[(rows,)](
        current, message, gate, inv_c, inv_m, width, num_warps=2,
    )
    return gate, inv_c, inv_m


@triton.jit
def _gate_pre_backward_kernel(DGate, Current, Message, InvC, InvM, DCurrent, DMessage, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    current = tl.load(Current + row * W + cols).to(tl.float32)
    message = tl.load(Message + row * W + cols).to(tl.float32)
    inv_c = tl.load(InvC + row)
    inv_m = tl.load(InvM + row)
    dy_c = tl.load(DGate + row * (2 * W) + cols).to(tl.float32)
    dy_m = tl.load(DGate + row * (2 * W) + W + cols).to(tl.float32)
    y_c = current * inv_c
    y_m = message * inv_m
    dc = (dy_c - y_c * (tl.sum(dy_c * y_c, 0) / W)) * inv_c
    dm = (dy_m - y_m * (tl.sum(dy_m * y_m, 0) / W)) * inv_m
    tl.store(DCurrent + row * W + cols, dc.to(tl.float16))
    tl.store(DMessage + row * W + cols, dm.to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::pre_backward", mutates_args=())
def _gate_pre_backward(
    dgate: torch.Tensor, current: torch.Tensor, message: torch.Tensor, inv_c: torch.Tensor, inv_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dgate, current, message = dgate.contiguous(), current.contiguous(), message.contiguous()
    dc = torch.empty_like(current)
    dm = torch.empty_like(message)
    rows, width = current.shape
    torch.library.wrap_triton(_gate_pre_backward_kernel)[(rows,)](
        dgate, current, message, inv_c.contiguous(), inv_m.contiguous(), dc, dm, width, num_warps=2,
    )
    return dc, dm


class _GatePre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, message):
        gate, inv_c, inv_m = _gate_pre_forward(current, message)
        ctx.save_for_backward(current, message, inv_c, inv_m)
        return gate

    @staticmethod
    def backward(ctx, dgate):
        current, message, inv_c, inv_m = ctx.saved_tensors
        dc, dm = _gate_pre_backward(dgate, current, message, inv_c, inv_m)
        return dc, dm


@triton.jit
def _gate_mix_norm_forward_kernel(Raw, Current, Message, LnW, LnB, Out, Rstd, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    forget = (2.0 * tl.sigmoid(2.0 * tl.load(Raw + row * (2 * W) + cols).to(tl.float32)) - 1.0)
    receive = (2.0 * tl.sigmoid(2.0 * tl.load(Raw + row * (2 * W) + W + cols).to(tl.float32)) - 1.0)
    current = tl.load(Current + row * W + cols).to(tl.float32)
    message = tl.load(Message + row * W + cols).to(tl.float32)
    mixed = (1.0 - forget) * current + receive * message
    mean = tl.sum(mixed, 0) / W
    centered = mixed - mean
    rstd = tl.rsqrt(tl.sum(centered * centered, 0) / W + 1e-5)
    lw = tl.load(LnW + cols).to(tl.float32)
    lb = tl.load(LnB + cols).to(tl.float32)
    tl.store(Rstd + row, rstd)
    tl.store(Out + row * W + cols, (centered * rstd * lw + lb).to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::mix_norm_forward", mutates_args=())
def _gate_mix_norm_forward(
    raw: torch.Tensor, current: torch.Tensor, message: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw, current, message = raw.contiguous(), current.contiguous(), message.contiguous()
    rows, width = current.shape
    out = torch.empty_like(current)
    rstd = torch.empty((rows,), device=current.device, dtype=torch.float32)
    torch.library.wrap_triton(_gate_mix_norm_forward_kernel)[(rows,)](
        raw, current, message, ln_w.contiguous(), ln_b.contiguous(), out, rstd, width, num_warps=2,
    )
    return out, rstd


@triton.jit
def _gate_mix_norm_backward_kernel(DY, Out, Rstd, Raw, Current, Message, LnW, LnB,
                                   DRaw, DCurrent, DMessage, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    lw = tl.load(LnW + cols).to(tl.float32)
    lb = tl.load(LnB + cols).to(tl.float32)
    dy = tl.load(DY + row * W + cols).to(tl.float32) * lw
    yhat = (tl.load(Out + row * W + cols).to(tl.float32) - lb) / lw
    rstd = tl.load(Rstd + row)
    mean_g = tl.sum(dy, 0) / W
    mean_gy = tl.sum(dy * yhat, 0) / W
    dmixed = (dy - mean_g - yhat * mean_gy) * rstd

    forget = (2.0 * tl.sigmoid(2.0 * tl.load(Raw + row * (2 * W) + cols).to(tl.float32)) - 1.0)
    receive = (2.0 * tl.sigmoid(2.0 * tl.load(Raw + row * (2 * W) + W + cols).to(tl.float32)) - 1.0)
    current = tl.load(Current + row * W + cols).to(tl.float32)
    message = tl.load(Message + row * W + cols).to(tl.float32)
    d_forget = dmixed * (-current) * (1.0 - forget * forget)
    d_receive = dmixed * message * (1.0 - receive * receive)
    tl.store(DRaw + row * (2 * W) + cols, d_forget.to(tl.float16))
    tl.store(DRaw + row * (2 * W) + W + cols, d_receive.to(tl.float16))
    tl.store(DCurrent + row * W + cols, (dmixed * (1.0 - forget)).to(tl.float16))
    tl.store(DMessage + row * W + cols, (dmixed * receive).to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::mix_norm_backward", mutates_args=())
def _gate_mix_norm_backward(
    dy: torch.Tensor, out: torch.Tensor, rstd: torch.Tensor, raw: torch.Tensor,
    current: torch.Tensor, message: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy, out, raw, current, message = (x.contiguous() for x in (dy, out, raw, current, message))
    draw = torch.empty_like(raw)
    dc = torch.empty_like(current)
    dm = torch.empty_like(message)
    rows, width = current.shape
    torch.library.wrap_triton(_gate_mix_norm_backward_kernel)[(rows,)](
        dy, out, rstd.contiguous(), raw, current, message, ln_w.contiguous(), ln_b.contiguous(),
        draw, dc, dm, width, num_warps=2,
    )
    return draw, dc, dm


class _GateMixNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, current, message, ln_w, ln_b):
        out, rstd = _gate_mix_norm_forward(raw, current, message, ln_w, ln_b)
        ctx.save_for_backward(raw, current, message, out, rstd, ln_w, ln_b)
        return out

    @staticmethod
    def backward(ctx, dy):
        raw, current, message, out, rstd, ln_w, ln_b = ctx.saved_tensors
        draw, dc, dm = _gate_mix_norm_backward(dy, out, rstd, raw, current, message, ln_w, ln_b)
        return draw, dc, dm, None, None


@triton.jit
def _rms16_forward_kernel(X, Out, Inv, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    x = tl.load(X + row * W + cols).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / W + 1e-6)
    tl.store(Inv + row, inv)
    tl.store(Out + row * W + cols, (x * inv).to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::rms16_forward", mutates_args=())
def _rms16_forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    rows, width = x.shape
    out = torch.empty_like(x, dtype=torch.float16)
    inv = torch.empty((rows,), device=x.device, dtype=torch.float32)
    torch.library.wrap_triton(_rms16_forward_kernel)[(rows,)](x, out, inv, width, num_warps=2)
    return out, inv


@triton.jit
def _rms16_backward_kernel(DY, X, Inv, DX, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    x = tl.load(X + row * W + cols).to(tl.float32)
    dy = tl.load(DY + row * W + cols).to(tl.float32)
    inv = tl.load(Inv + row)
    y = x * inv
    dx = (dy - y * (tl.sum(dy * y, 0) / W)) * inv
    tl.store(DX + row * W + cols, dx.to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::rms16_backward", mutates_args=())
def _rms16_backward(dy: torch.Tensor, x: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    dy, x = dy.contiguous(), x.contiguous()
    dx = torch.empty_like(x)
    rows, width = x.shape
    torch.library.wrap_triton(_rms16_backward_kernel)[(rows,)](dy, x, inv.contiguous(), dx, width, num_warps=2)
    return dx


class _MessageRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out, inv = _rms16_forward(x)
        ctx.save_for_backward(x, inv)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, inv = ctx.saved_tensors
        return _rms16_backward(dy, x, inv)


def fused_message_rms(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    return _MessageRMS.apply(x.reshape(-1, shape[-1])).reshape(shape)


@triton.jit
def _gate_pre_backward_add_kernel(DGate, Current, Message, InvC, InvM, AddC, AddM,
                                  DCurrent, DMessage, W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, W)
    current = tl.load(Current + row * W + cols).to(tl.float32)
    message = tl.load(Message + row * W + cols).to(tl.float32)
    inv_c = tl.load(InvC + row)
    inv_m = tl.load(InvM + row)
    dy_c = tl.load(DGate + row * (2 * W) + cols).to(tl.float32)
    dy_m = tl.load(DGate + row * (2 * W) + W + cols).to(tl.float32)
    y_c = current * inv_c
    y_m = message * inv_m
    dc = (dy_c - y_c * (tl.sum(dy_c * y_c, 0) / W)) * inv_c
    dm = (dy_m - y_m * (tl.sum(dy_m * y_m, 0) / W)) * inv_m
    dc += tl.load(AddC + row * W + cols).to(tl.float32)
    dm += tl.load(AddM + row * W + cols).to(tl.float32)
    tl.store(DCurrent + row * W + cols, dc.to(tl.float16))
    tl.store(DMessage + row * W + cols, dm.to(tl.float16))


@torch.library.triton_op("hutter_turing_gate::pre_backward_add", mutates_args=())
def _gate_pre_backward_add(
    dgate: torch.Tensor, current: torch.Tensor, message: torch.Tensor,
    inv_c: torch.Tensor, inv_m: torch.Tensor, add_c: torch.Tensor, add_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dgate, current, message, add_c, add_m = (x.contiguous() for x in (dgate, current, message, add_c, add_m))
    dc = torch.empty_like(current)
    dm = torch.empty_like(message)
    rows, width = current.shape
    torch.library.wrap_triton(_gate_pre_backward_add_kernel)[(rows,)](
        dgate, current, message, inv_c.contiguous(), inv_m.contiguous(), add_c, add_m,
        dc, dm, width, num_warps=2,
    )
    return dc, dm


class _FusedLoopMessageGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, message, down_weight, out_weight, ln_w, ln_b):
        gate_input, inv_c, inv_m = _gate_pre_forward(current, message)
        hidden = torch.nn.functional.linear(gate_input, down_weight)
        raw = torch.nn.functional.linear(hidden, out_weight)
        out, rstd = _gate_mix_norm_forward(raw, current, message, ln_w, ln_b)
        ctx.save_for_backward(current, message, gate_input, hidden, raw, out, rstd,
                              inv_c, inv_m, down_weight, out_weight, ln_w, ln_b)
        return out

    @staticmethod
    def backward(ctx, dy):
        (current, message, gate_input, hidden, raw, out, rstd,
         inv_c, inv_m, down_weight, out_weight, ln_w, ln_b) = ctx.saved_tensors
        draw, dc_mix, dm_mix = _gate_mix_norm_backward(
            dy.contiguous(), out, rstd, raw, current, message, ln_w, ln_b)
        dhidden = torch.mm(draw, out_weight.to(torch.float16))
        d_out_weight = torch.mm(draw.t(), hidden)
        dgate = torch.mm(dhidden, down_weight.to(torch.float16))
        grad_chunks = dhidden.unflatten(0, (32, -1)).transpose(1, 2)
        input_chunks = gate_input.unflatten(0, (32, -1))
        d_down_weight = torch.bmm(grad_chunks, input_chunks, out_dtype=torch.float32).sum(dim=0)
        dcurrent, dmessage = _gate_pre_backward_add(
            dgate, current, message, inv_c, inv_m, dc_mix, dm_mix)
        return (dcurrent, dmessage, d_down_weight.to(down_weight.dtype),
                d_out_weight.to(out_weight.dtype), None, None)


def fused_loop_message_gate(gate, current: torch.Tensor, message: torch.Tensor,
                            ln_w: torch.Tensor, ln_b: torch.Tensor) -> torch.Tensor:
    """FP16 tensor-core message gate followed immediately by frozen LayerNorm."""
    original_shape = current.shape
    width = original_shape[-1]
    flat_current = current.reshape(-1, width)
    flat_message = message.reshape(-1, width)
    return _FusedLoopMessageGate.apply(
        flat_current, flat_message, gate.down.weight, gate.out.weight, ln_w, ln_b).reshape(original_shape)
