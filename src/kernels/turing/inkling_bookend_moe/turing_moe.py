"""A four-expert, top-1 MLP pilot with packed, variable expert segments."""

import ctypes
import os
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn
from triton.language.extra.cuda import libdevice


EXPERTS = 4

# Measured tile and CTA counts for the width-256 SwiGLU experts at 16,384 rows.
_CAPPED_SWIGLU_TILES = {
    (0, 256, 680, 1): (1, 180),
    (1, 680, 256, 1): (2, 60),
    (1, 256, 1360, 1): (1, 60),
    (2, 1360, 256, 2): (1, 120),
    (2, 256, 680, 2): (2, 120),
}
_TUNED_SWIGLU_TILES = {
    (0, 256, 680, 1): (4, 60),
    (0, 1360, 256, 1): (4, 60),
    (1, 680, 256, 1): (4, 60),
    (1, 256, 1360, 1): (4, 60),
    (2, 1360, 256, 1): (1, 60),
    (2, 256, 680, 1): (5, 60),
}


_ROUTER_WIDTH = 256
_ROUTER_FORWARD_BLOCK_M = 64
_ROUTER_BACKWARD_BLOCK_M = 64
_ROUTER_REDUCTION_CTAS = 64
_ROUTER_BLOCK_K = 64
_ROUTER_BLOCK_N = 64


@triton.jit
def _router_forward_kernel(X, W, Expert, Scale, Probs, ROWS,
                           WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < ROWS
    acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for part in tl.static_range(WIDTH // BLOCK_K):
        cols = part * BLOCK_K + tl.arange(0, BLOCK_K)
        values = tl.load(X + rows[:, None] * WIDTH + cols[None, :], mask=row_mask[:, None], other=0.0)
        values = values.to(tl.float32)
        w0 = tl.load(W + cols).to(tl.float32)
        w1 = tl.load(W + WIDTH + cols).to(tl.float32)
        w2 = tl.load(W + 2 * WIDTH + cols).to(tl.float32)
        w3 = tl.load(W + 3 * WIDTH + cols).to(tl.float32)
        acc0 += tl.sum(values * w0[None, :], 1)
        acc1 += tl.sum(values * w1[None, :], 1)
        acc2 += tl.sum(values * w2[None, :], 1)
        acc3 += tl.sum(values * w3[None, :], 1)

    # Match the FP16 logits produced by the eager linear layer before the FP32 softmax.
    logit0 = acc0.to(tl.float16).to(tl.float32)
    logit1 = acc1.to(tl.float16).to(tl.float32)
    logit2 = acc2.to(tl.float16).to(tl.float32)
    logit3 = acc3.to(tl.float16).to(tl.float32)
    highest = tl.maximum(tl.maximum(logit0, logit1), tl.maximum(logit2, logit3))
    z0 = tl.exp(logit0 - highest)
    z1 = tl.exp(logit1 - highest)
    z2 = tl.exp(logit2 - highest)
    z3 = tl.exp(logit3 - highest)
    total = z0 + z1 + z2 + z3
    prob0 = z0 / total
    prob1 = z1 / total
    prob2 = z2 / total
    prob3 = z3 / total

    expert = tl.zeros((BLOCK_M,), dtype=tl.int32)
    selected = prob0
    take = prob1 > selected
    expert = tl.where(take, 1, expert)
    selected = tl.where(take, prob1, selected)
    take = prob2 > selected
    expert = tl.where(take, 2, expert)
    selected = tl.where(take, prob2, selected)
    take = prob3 > selected
    expert = tl.where(take, 3, expert)
    selected = tl.where(take, prob3, selected)

    tl.store(Expert + rows, expert.to(tl.int64), row_mask)
    tl.store(Scale + rows, (4.0 * selected).to(tl.float16), row_mask)
    tl.store(Probs + rows * 4, prob0.to(tl.float16), row_mask)
    tl.store(Probs + rows * 4 + 1, prob1.to(tl.float16), row_mask)
    tl.store(Probs + rows * 4 + 2, prob2.to(tl.float16), row_mask)
    tl.store(Probs + rows * 4 + 3, prob3.to(tl.float16), row_mask)


@triton.jit
def _router_backward_kernel(DScale, Expert, Probs, X, W, Dx, DW, ROWS,
                            WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                            REDUCTION_CTAS: tl.constexpr):
    column_part = tl.program_id(0)
    reduction = tl.program_id(1)
    cols = column_part * BLOCK_N + tl.arange(0, BLOCK_N)
    experts = tl.arange(0, 16)
    valid_expert = experts < 4
    weights = tl.load(W + experts[:, None] * WIDTH + cols[None, :],
                      mask=valid_expert[:, None], other=0.0)
    dw = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    tiles = tl.cdiv(ROWS, BLOCK_M)
    tile = reduction
    while tile < tiles:
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < ROWS
        expert = tl.load(Expert + rows, mask=row_mask, other=0).to(tl.int32)
        probs = tl.load(Probs + rows[:, None] * 4 + experts[None, :],
                        mask=row_mask[:, None] & valid_expert[None, :], other=0.0).to(tl.float32)
        dscale = tl.load(DScale + rows, mask=row_mask, other=0.0).to(tl.float32)
        selected = experts[None, :] == expert[:, None]
        selected_prob = tl.sum(tl.where(selected, probs, 0.0), 1)
        scaled = 4.0 * dscale * selected_prob
        dlogit = scaled[:, None] * (selected.to(tl.float32) - probs)
        dlogit = tl.where(valid_expert[None, :], dlogit, 0.0).to(tl.float16)
        values = tl.load(X + rows[:, None] * WIDTH + cols[None, :], mask=row_mask[:, None], other=0.0)
        dx = tl.dot(dlogit, weights)
        tl.store(Dx + rows[:, None] * WIDTH + cols[None, :], dx.to(tl.float16), row_mask[:, None])
        dw += tl.dot(tl.trans(dlogit), values)
        tile += REDUCTION_CTAS

    partial = DW + reduction * 4 * WIDTH
    tl.store(partial + experts[:, None] * WIDTH + cols[None, :], dw, valid_expert[:, None])


@triton.jit
def _router_reduce_kernel(Partial, Out, CTAS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    column_part = tl.program_id(0)
    expert = tl.program_id(1)
    cols = column_part * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    reduction = 0
    while reduction < CTAS:
        total += tl.load(Partial + reduction * 4 * WIDTH + expert * WIDTH + cols)
        reduction += 1
    tl.store(Out + expert * WIDTH + cols, total.to(tl.float16))


@torch.library.triton_op("hutter_turing_moe::router_forward", mutates_args=())
def _router_forward(x: Tensor, weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    x, weight = x.contiguous(), weight.contiguous()
    rows = x.size(0)
    expert = torch.empty((rows,), device=x.device, dtype=torch.int64)
    scale = torch.empty((rows,), device=x.device, dtype=torch.float16)
    probs = torch.empty((rows, EXPERTS), device=x.device, dtype=torch.float16)
    torch.library.wrap_triton(_router_forward_kernel)[(triton.cdiv(rows, _ROUTER_FORWARD_BLOCK_M),)](
        x, weight, expert, scale, probs, rows, _ROUTER_WIDTH, _ROUTER_FORWARD_BLOCK_M, _ROUTER_BLOCK_K,
        num_warps=4,
    )
    return expert, scale, probs


@torch.library.triton_op("hutter_turing_moe::router_backward", mutates_args=())
def _router_backward(
    dscale: Tensor, expert: Tensor, probs: Tensor, x: Tensor, weight: Tensor,
) -> tuple[Tensor, Tensor]:
    dscale, probs, x, weight = dscale.contiguous(), probs.contiguous(), x.contiguous(), weight.contiguous()
    expert = expert.contiguous()
    rows = x.size(0)
    dx = torch.empty_like(x)
    partial = torch.empty((_ROUTER_REDUCTION_CTAS, EXPERTS, _ROUTER_WIDTH), device=x.device, dtype=torch.float32)
    torch.library.wrap_triton(_router_backward_kernel)[
        (_ROUTER_WIDTH // _ROUTER_BLOCK_N, _ROUTER_REDUCTION_CTAS)
    ](
        dscale, expert, probs, x, weight, dx, partial, rows,
        _ROUTER_WIDTH, _ROUTER_BACKWARD_BLOCK_M, _ROUTER_BLOCK_N, _ROUTER_REDUCTION_CTAS,
        num_warps=4,
    )
    dw = torch.empty((EXPERTS, _ROUTER_WIDTH), device=x.device, dtype=torch.float16)
    torch.library.wrap_triton(_router_reduce_kernel)[(_ROUTER_WIDTH // 64, EXPERTS)](
        partial, dw, _ROUTER_REDUCTION_CTAS, _ROUTER_WIDTH, 64,
        num_warps=2,
    )
    return dx, dw


class _FusedRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        expert, scale, probs = _router_forward(x, weight)
        ctx.save_for_backward(expert, probs, x, weight)
        return expert, scale

    @staticmethod
    def backward(ctx, grad_expert, grad_scale):
        expert, probs, x, weight = ctx.saved_tensors
        if grad_scale is None:
            grad_scale = torch.zeros_like(x[:, 0])
        dx, dw = _router_backward(grad_scale, expert, probs, x, weight)
        return dx, dw


@triton.jit
def _route_count_and_rank(Expert, Rank, Counts, ROWS: tl.constexpr, BLOCKS: tl.constexpr,
                          BLOCK: tl.constexpr):
    block = tl.program_id(0)
    rows = block * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Expert + rows, rows < ROWS, other=-1).to(tl.int32)
    rank = tl.full((BLOCK,), 0, tl.int32)
    for index in tl.static_range(4):
        selected = expert == index
        local = tl.cumsum(selected.to(tl.int32)) - 1
        rank = tl.where(selected, local, rank)
        tl.store(Counts + index * BLOCKS + block, tl.sum(selected.to(tl.int32), 0))
    tl.store(Rank + rows, rank, rows < ROWS)


@triton.jit
def _route_prefix(Counts, Prefix, Offsets, BLOCKS: tl.constexpr, PADDED: tl.constexpr):
    expert = tl.arange(0, 4)
    block = tl.arange(0, PADDED)
    address = expert[:, None] * BLOCKS + block[None, :]
    counts = tl.load(Counts + address, block[None, :] < BLOCKS, other=0)
    totals = tl.sum(counts, 1)
    starts = tl.cumsum(totals) - totals
    prefix = tl.cumsum(counts, 1) - counts + starts[:, None]
    tl.store(Prefix + address, prefix, block[None, :] < BLOCKS)
    tl.store(Offsets + expert, starts)
    tl.store(Offsets + 4, tl.sum(totals, 0))


@triton.jit
def _route_permutations(Expert, Rank, Prefix, Order, Inverse, ROWS: tl.constexpr,
                         BLOCKS: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    rows = block * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Expert + rows, rows < ROWS, other=0).to(tl.int32)
    prefix = tl.load(Prefix + expert * BLOCKS + block, rows < ROWS, other=0)
    rank = tl.load(Rank + rows, rows < ROWS, other=0)
    packed = prefix + rank
    tl.store(Order + packed, rows, rows < ROWS)
    tl.store(Inverse + rows, packed, rows < ROWS)


@torch.library.triton_op("hutter_turing_moe::pack_routes", mutates_args=())
def _pack_routes(expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    rows = expert.numel()
    block = 256
    blocks = triton.cdiv(rows, block)
    rank = expert.new_empty((rows,), dtype=torch.int32)
    counts = expert.new_empty((EXPERTS * blocks,), dtype=torch.int32)
    prefix = torch.empty_like(counts)
    offsets = expert.new_empty((EXPERTS + 1,), dtype=torch.int32)
    order = torch.empty_like(expert)
    inverse = torch.empty_like(expert)
    torch.library.wrap_triton(_route_count_and_rank)[(blocks,)](expert, rank, counts, rows, blocks, block)
    torch.library.wrap_triton(_route_prefix)[(1,)](counts, prefix, offsets, blocks, triton.next_power_of_2(blocks))
    torch.library.wrap_triton(_route_permutations)[(blocks,)](
        expert, rank, prefix, order, inverse, rows, blocks, block,
    )
    return order, inverse, offsets


class _PermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, order, inverse):
        ctx.save_for_backward(inverse)
        return rows.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        inverse, = ctx.saved_tensors
        # Every row has exactly one source, so the gradient is an inverse gather.
        return grad.index_select(0, inverse), None, None


@triton.jit
def _expert_matmul(
    X, W, Offsets, Y, N: tl.constexpr, K: tl.constexpr,
    WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    groups = tl.arange(0, 4)
    sizes = tl.load(Offsets + groups + 1) - tl.load(Offsets + groups)
    tiles = tl.cdiv(sizes, BM)
    tile = tl.program_id(0)
    expert = tl.sum((tile >= tl.cumsum(tiles)).to(tl.int32), 0)
    if expert < 4:
        first_tile = tl.sum(tl.where(groups < expert, tiles, 0), 0)
        begin = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        rows = begin + (tile - first_tile) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        product = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            ks = block * BK + inner
            left = tl.load(X + rows[:, None] * K + ks[None, :],
                           (rows[:, None] < end) & (ks[None, :] < K), other=0)
            right = tl.load(W + expert * WE + ks[:, None] * WK + cols[None, :] * WN,
                            (ks[:, None] < K) & (cols[None, :] < N), other=0)
            product = tl.dot(left, right, product)
        tl.store(Y + rows[:, None] * N + cols[None, :], product,
                 (rows[:, None] < end) & (cols[None, :] < N))


@triton.jit
def _expert_weight_grad(
    DY, X, Offsets, Partials, N: tl.constexpr, K: tl.constexpr, SPLITS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, BT: tl.constexpr,
):
    expert = tl.program_id(2) // SPLITS
    split = tl.program_id(2) % SPLITS
    begin = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    blocks = tl.cdiv(end - begin, SPLITS * BT)
    start = begin + split * blocks * BT
    last = tl.minimum(end, start + blocks * BT)
    ns = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.program_id(1) * BK + tl.arange(0, BK)
    inner = tl.arange(0, BT)
    grad = tl.full((BN, BK), 0, tl.float32)
    for row in range(start, last, BT):
        rows = row + inner
        left = tl.load(DY + rows[None, :] * N + ns[:, None],
                       (ns[:, None] < N) & (rows[None, :] < last), other=0)
        right = tl.load(X + rows[:, None] * K + ks[None, :],
                        (rows[:, None] < last) & (ks[None, :] < K), other=0)
        grad = tl.dot(left, right, grad)
    address = (split * 4 + expert) * N * K + ns[:, None] * K + ks[None, :]
    tl.store(Partials + address, grad, (ns[:, None] < N) & (ks[None, :] < K))


@torch.library.triton_op("hutter_turing_moe::matmul", mutates_args=())
def _matmul(x: Tensor, weight: Tensor, offsets: Tensor) -> Tensor:
    rows, inner = x.shape
    features = weight.shape[1]
    out = x.new_empty((rows, features))
    bm, bn, bk = 64, 64, 32
    # The only padding is the final tile within each expert's segment.
    tiles = (triton.cdiv(rows, bm) + EXPERTS - 1, triton.cdiv(features, bn))
    torch.library.wrap_triton(_expert_matmul)[tiles](
        x, weight, offsets, out, features, inner, *weight.stride(), bm, bn, bk,
        num_warps=4, num_stages=2,
    )
    return out


@torch.library.triton_op("hutter_turing_moe::weight_gradient", mutates_args=())
def _weight_gradient(dy: Tensor, x: Tensor, offsets: Tensor) -> Tensor:
    features, inner = dy.shape[1], x.shape[1]
    splits = 8
    bn, bk, bt = 64, 64, 32
    partial = x.new_empty((splits, EXPERTS, features, inner), dtype=torch.float32)
    tiles = (triton.cdiv(features, bn), triton.cdiv(inner, bk), EXPERTS * splits)
    torch.library.wrap_triton(_expert_weight_grad)[tiles](
        dy, x, offsets, partial, features, inner, splits, bn, bk, bt,
        num_warps=4, num_stages=2,
    )
    return partial.sum(0).to(x.dtype)


class _ExpertLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets):
        ctx.save_for_backward(x, weight, offsets)
        return _matmul(x, weight, offsets)

    @staticmethod
    def backward(ctx, dy):
        x, weight, offsets = ctx.saved_tensors
        dy = dy.contiguous()
        return (_matmul(dy, weight.transpose(1, 2), offsets),
                _weight_gradient(dy, x, offsets), None)


@lru_cache(maxsize=1)
def _load_grouped_library():
    path = os.environ.get("HUTTER_TURING_GROUPED_LIB")
    if not path:
        raise RuntimeError("Set HUTTER_TURING_GROUPED_LIB to the compiled SM75 grouped GEMM library")
    return ctypes.CDLL(path)


@lru_cache(maxsize=1)
def _load_grouped_gemm():
    library = _load_grouped_library()
    launch = library.hutter_grouped_gemm
    launch.argtypes = [ctypes.c_int, *([ctypes.c_void_p] * 6), *([ctypes.c_int] * 5), ctypes.c_void_p]
    launch.restype = ctypes.c_int
    launch.tuned_swiglu = hasattr(library, "hutter_grouped_gemm_tuned_swiglu")
    return launch


@torch.compiler.assume_constant_result
def _has_tuned_swiglu_gemm() -> bool:
    return _load_grouped_gemm().tuned_swiglu


@lru_cache(maxsize=1)
def _load_capped_swiglu_backward():
    launch = getattr(_load_grouped_library(), "hutter_capped_swiglu_backward", None)
    if launch is not None:
        launch.argtypes = [ctypes.c_void_p] * 7
        launch.restype = ctypes.c_int
    return launch


@torch.compiler.assume_constant_result
def _has_capped_swiglu_backward() -> bool:
    return _load_capped_swiglu_backward() is not None


@torch.library.custom_op("hutter_turing_moe::capped_swiglu_backward", mutates_args=())
def _capped_swiglu_backward(dy: Tensor, weight: Tensor, pre: Tensor, bias: Tensor, offsets: Tensor) -> Tensor:
    dy, weight, pre, bias = dy.contiguous(), weight.contiguous(), pre.contiguous(), bias.contiguous()
    d_pre = torch.empty_like(pre)
    launch = _load_capped_swiglu_backward()
    status = launch(dy.data_ptr(), weight.data_ptr(), pre.data_ptr(), bias.data_ptr(),
                    d_pre.data_ptr(), offsets.data_ptr(), torch.cuda.current_stream(dy.device).cuda_stream)
    if status:
        raise RuntimeError(f"SM75 SwiGLU backward epilogue failed with status {status}")
    return d_pre


@_capped_swiglu_backward.register_fake
def _capped_swiglu_backward_shape(dy, weight, pre, bias, offsets):
    return torch.empty_like(pre, memory_format=torch.contiguous_format)


@lru_cache(maxsize=1)
def _load_down_scatter_forward():
    launch = getattr(_load_grouped_library(), "hutter_down_scatter_forward", None)
    if launch is not None:
        launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_void_p]
        launch.restype = ctypes.c_int
    return launch


@torch.compiler.assume_constant_result
def _has_down_scatter_forward() -> bool:
    return _load_down_scatter_forward() is not None


@torch.library.custom_op("hutter_turing_moe::down_scatter_forward", mutates_args=())
def _down_scatter_forward(
    hidden: Tensor, weight: Tensor, bias: Tensor, offsets: Tensor,
    order: Tensor, scale: Tensor, tile: int,
) -> Tensor:
    hidden, weight, bias = hidden.contiguous(), weight.contiguous(), bias.contiguous()
    order, scale = order.contiguous(), scale.contiguous()
    out = torch.empty((hidden.size(0), weight.size(1)), device=hidden.device, dtype=hidden.dtype)
    launch = _load_down_scatter_forward()
    status = launch(
        hidden.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(),
        order.data_ptr(), scale.data_ptr(), offsets.data_ptr(), tile,
        torch.cuda.current_stream(hidden.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"SM75 down-scatter epilogue failed with status {status}")
    return out


@_down_scatter_forward.register_fake
def _down_scatter_forward_shape(hidden, weight, bias, offsets, order, scale, tile):
    return torch.empty((hidden.size(0), weight.size(1)), device=hidden.device, dtype=hidden.dtype)


@torch.library.triton_op("hutter_turing_moe::gather_scale_dscale", mutates_args=())
def _gather_scale_dscale(
    dy: Tensor, out: Tensor, scale: Tensor, order: Tensor,
) -> tuple[Tensor, Tensor]:
    dy, out, scale, order = dy.contiguous(), out.contiguous(), scale.contiguous(), order.contiguous()
    rows, width = dy.shape
    d_packed = torch.empty_like(dy)
    d_scale = torch.empty_like(scale)
    block_rows = 4
    torch.library.wrap_triton(_gather_scale_dscale_kernel)[(triton.cdiv(rows, block_rows),)](
        dy, out, scale, order, d_packed, d_scale, rows, width, block_rows, num_warps=4,
    )
    return d_packed, d_scale


def _grouped_output_shape(a: Tensor, b: Tensor, operation: int, splits: int) -> tuple[int, ...]:
    if operation == 2:
        return splits, EXPERTS, a.size(1), b.size(1)
    return a.size(0), b.size(1 if operation == 0 else 2)


@torch.library.custom_op("hutter_turing_moe::cutlass_gemm", mutates_args=())
def _cutlass_gemm(a: Tensor, b: Tensor, offsets: Tensor, operation: int, splits: int,
                  source: Tensor | None = None) -> Tensor:
    a, b = a.contiguous(), b.contiguous()
    source = source.contiguous() if source is not None else None
    dtype = torch.float32 if operation == 2 else a.dtype
    out = a.new_empty(_grouped_output_shape(a, b, operation, splits), dtype=dtype)
    workspace = offsets.new_empty((9 * EXPERTS * splits,), dtype=torch.int64)
    launch = _load_grouped_gemm()
    n, k = out.shape[-2:] if operation == 2 else (out.size(1), a.size(1))
    tile, blocks = 0, 60
    if a.size(0) >= 65536:
        if operation in (1, 3) and n == 1024:
            blocks = 120
        elif operation == 2:
            tile, blocks = 1, 30 if n == 256 else 120
    elif a.size(0) == 16384 and (n, k) in ((256, 1024), (1024, 256)):
        if operation == 2:
            tile, blocks = 1, 240
        elif operation in (0, 1):
            tile = 1
    elif a.size(0) == 16384:
        schedule = _TUNED_SWIGLU_TILES if launch.tuned_swiglu else _CAPPED_SWIGLU_TILES
        tile, blocks = schedule.get((operation, n, k, splits), (tile, blocks))
    status = launch(
        operation, a.data_ptr(), b.data_ptr(), source.data_ptr() if source is not None else None,
        out.data_ptr(), offsets.data_ptr(),
        workspace.data_ptr(), n, k, splits, tile, blocks, torch.cuda.current_stream(a.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"SM75 grouped GEMM failed with status {status}")
    return out


@_cutlass_gemm.register_fake
def _fake_cutlass_gemm(a, b, offsets, operation, splits, source=None):
    dtype = torch.float32 if operation == 2 else a.dtype
    return a.new_empty(_grouped_output_shape(a, b, operation, splits), dtype=dtype)


class _CutlassExpertLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets):
        ctx.save_for_backward(x, weight, offsets)
        return _cutlass_gemm(x, weight, offsets, 0, 1)

    @staticmethod
    def backward(ctx, dy):
        x, weight, offsets = ctx.saved_tensors
        dx = _cutlass_gemm(dy, weight, offsets, 1, 1)
        splits = 8 if x.size(0) >= 65536 and dy.size(1) == 256 else 4
        dw = _cutlass_gemm(dy, x, offsets, 2, splits).sum(0).to(x.dtype)
        return dx, dw, None


def inkling_capped_swiglu(gate_up: Tensor) -> Tensor:
    gate, up = gate_up.float().chunk(2, dim=-1)
    capped_gate = 4.0 * torch.tanh(gate / 4.0)
    capped_up = 25.0 * torch.tanh(up / 25.0)
    return (capped_gate * gate.sigmoid() * capped_up).to(gate_up.dtype)


@triton.jit
def _gather_scale_dscale_kernel(
    DY, Out, Scale, Order, DPacked, DScale, ROWS: tl.constexpr, W: tl.constexpr, BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    valid = rows < ROWS
    original = tl.load(Order + rows, mask=valid, other=0)
    scale = tl.load(Scale + original, mask=valid, other=1.0).to(tl.float32)
    cols = tl.arange(0, W)
    dy = tl.load(DY + original[:, None] * W + cols[None, :], mask=valid[:, None], other=0).to(tl.float32)
    out = tl.load(Out + original[:, None] * W + cols[None, :], mask=valid[:, None], other=0).to(tl.float32)
    tl.store(DPacked + rows[:, None] * W + cols[None, :], dy * scale[:, None], mask=valid[:, None])
    tl.store(DScale + original, tl.sum(dy * out, axis=1) / scale, mask=valid)


@triton.jit
def _capped_swiglu_grad(Pre, Bias, Grad, Out, N: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    col = index % H
    pre_index = (index // H) * (2 * H) + col
    gate = tl.load(Pre + pre_index, valid, other=0).to(tl.float32)
    up = tl.load(Pre + pre_index + H, valid, other=0).to(tl.float32)
    # Match the FP16 bias addition in forward before evaluating the derivatives.
    gate = (gate + tl.load(Bias + col).to(tl.float32)).to(tl.float16).to(tl.float32)
    up = (up + tl.load(Bias + col + H).to(tl.float32)).to(tl.float16).to(tl.float32)
    dy = tl.load(Grad + index, valid, other=0).to(tl.float32)
    gate_tanh = libdevice.tanh(gate * 0.25)
    up_tanh = libdevice.tanh(up * 0.04)
    sigmoid = tl.sigmoid(gate)
    activated_gate = 4.0 * gate_tanh * sigmoid
    gate_grad = sigmoid * (1.0 - gate_tanh * gate_tanh) + activated_gate * (1.0 - sigmoid)
    tl.store(Out + pre_index, dy * (25.0 * up_tanh) * gate_grad, valid)
    tl.store(Out + pre_index + H, dy * activated_gate * (1.0 - up_tanh * up_tanh), valid)


class _CutlassCappedExpertMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, up_bias, down, down_bias, offsets):
        pre = _cutlass_gemm(x, up, offsets, 0, 1)
        hidden = inkling_capped_swiglu(pre + up_bias)
        ctx.save_for_backward(x, up, up_bias, down, pre, hidden, offsets)
        return _cutlass_gemm(hidden, down, offsets, 0, 1) + down_bias

    @staticmethod
    def backward(ctx, dy):
        x, up, bias, down, pre, hidden, offsets = ctx.saved_tensors
        tuned_shape = (x.size(0), x.size(1), hidden.size(1)) == (16384, 256, 680)
        if tuned_shape and _has_capped_swiglu_backward():
            d_pre = _capped_swiglu_backward(dy, down, pre, bias, offsets)
        else:
            d_hidden = _cutlass_gemm(dy, down, offsets, 1, 1)
            d_pre = torch.empty_like(pre)
            elements = hidden.numel()
            _capped_swiglu_grad[(triton.cdiv(elements, 512),)](
                pre, bias, d_hidden, d_pre, elements, hidden.size(1), 512,
            )
        dx = _cutlass_gemm(d_pre, up, offsets, 1, 1)
        if tuned_shape:
            up_splits = down_splits = 1 if _has_tuned_swiglu_gemm() else 2
        else:
            up_splits = 4
            down_splits = 8 if x.size(0) >= 65536 and dy.size(1) == 256 else 4
        d_up = _cutlass_gemm(d_pre, x, offsets, 2, up_splits).sum(0).to(x.dtype)
        d_down = _cutlass_gemm(dy, hidden, offsets, 2, down_splits).sum(0).to(x.dtype)
        return dx, d_up, None, d_down, None, None


class _CutlassCappedExpertMLPScattered(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, up_bias, down, down_bias, offsets, order, scale):
        pre = _cutlass_gemm(x, up, offsets, 0, 1)
        hidden = inkling_capped_swiglu(pre + up_bias)
        out = _down_scatter_forward(hidden, down, down_bias, offsets, order, scale, 0)
        ctx.save_for_backward(x, up, up_bias, down, pre, hidden, offsets, order, scale, out)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, up, bias, down, pre, hidden, offsets, order, scale, out = ctx.saved_tensors
        d_result, d_scale = _gather_scale_dscale(dy, out, scale, order)
        d_pre = _capped_swiglu_backward(d_result, down, pre, bias, offsets)
        dx = _cutlass_gemm(d_pre, up, offsets, 1, 1)
        splits = 1 if _has_tuned_swiglu_gemm() else 2
        d_up = _cutlass_gemm(d_pre, x, offsets, 2, splits).sum(0).to(x.dtype)
        d_down = _cutlass_gemm(d_result, hidden, offsets, 2, splits).sum(0).to(x.dtype)
        return dx, d_up, None, d_down, None, None, None, d_scale


class _CutlassExpertMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, up_bias, down, down_bias, offsets):
        pre = _cutlass_gemm(x, up, offsets, 0, 1) + up_bias
        activation = F.gelu(pre)
        result = _cutlass_gemm(activation, down, offsets, 0, 1) + down_bias
        ctx.save_for_backward(x, up, down, pre, activation, offsets)
        return result

    @staticmethod
    def backward(ctx, dy):
        x, up, down, pre, activation, offsets = ctx.saved_tensors
        d_pre = _cutlass_gemm(dy, down, offsets, 3, 1, pre)
        dx = _cutlass_gemm(d_pre, up, offsets, 1, 1)
        d_up = _cutlass_gemm(d_pre, x, offsets, 2, 4).sum(0).to(x.dtype)
        splits = 8 if x.size(0) >= 65536 else 4
        d_down = _cutlass_gemm(dy, activation, offsets, 2, splits).sum(0).to(x.dtype)
        return dx, d_up, None, d_down, None, None


@torch.library.custom_op("hutter_turing_moe::cublas_forward", mutates_args=())
def _cublas_forward(
    x: Tensor, up: Tensor, up_bias: Tensor, down: Tensor, down_bias: Tensor, offsets: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    bounds = offsets.tolist()
    pre = x.new_empty((x.size(0), up.size(1)))
    result = torch.empty_like(x)
    for expert, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if begin < end:
            torch.addmm(up_bias, x[begin:end], up[expert].T, out=pre[begin:end])
    activation = F.gelu(pre)
    for expert, (begin, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if begin < end:
            torch.addmm(down_bias, activation[begin:end], down[expert].T, out=result[begin:end])
    return result, pre, activation


@_cublas_forward.register_fake
def _fake_cublas_forward(x, up, up_bias, down, down_bias, offsets):
    pre = x.new_empty((x.size(0), up.size(1)))
    return torch.empty_like(x), pre, torch.empty_like(pre)


def _cublas_weight_grad(destination: Tensor, dy: Tensor, x: Tensor, split_weights: bool) -> None:
    rows = x.size(0)
    splits = triton.cdiv(rows, 1024) if split_weights else 1
    if splits == 1:
        torch.mm(dy.T, x, out=destination)
        return
    tile = triton.cdiv(rows, splits * 128) * 128
    padding = tile * splits - rows
    dy_chunks = F.pad(dy, (0, 0, 0, padding)).view(splits, tile, dy.size(1)).transpose(1, 2)
    x_chunks = F.pad(x, (0, 0, 0, padding)).view(splits, tile, x.size(1))
    partials = torch.bmm(dy_chunks, x_chunks, out_dtype=torch.float32)
    destination.copy_(partials.sum(0))


@torch.library.custom_op("hutter_turing_moe::cublas_backward", mutates_args=())
def _cublas_backward(
    dy: Tensor, x: Tensor, up: Tensor, down: Tensor, pre: Tensor, activation: Tensor, offsets: Tensor,
    split_weights: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    bounds = offsets.tolist()
    segments = tuple(zip(bounds[:-1], bounds[1:], strict=True))
    d_activation = torch.empty_like(activation)
    dx = torch.empty_like(x)
    d_up = torch.empty_like(up)
    d_down = torch.empty_like(down)
    for expert, (begin, end) in enumerate(segments):
        if begin < end:
            torch.mm(dy[begin:end], down[expert], out=d_activation[begin:end])
            _cublas_weight_grad(d_down[expert], dy[begin:end], activation[begin:end], split_weights)
        else:
            d_down[expert].zero_()
    d_pre = torch.ops.aten.gelu_backward.default(d_activation, pre, approximate="none")
    for expert, (begin, end) in enumerate(segments):
        if begin < end:
            torch.mm(d_pre[begin:end], up[expert], out=dx[begin:end])
            _cublas_weight_grad(d_up[expert], d_pre[begin:end], x[begin:end], split_weights)
        else:
            d_up[expert].zero_()
    return dx, d_up, d_down


@_cublas_backward.register_fake
def _fake_cublas_backward(dy, x, up, down, pre, activation, offsets, split_weights):
    return torch.empty_like(x), torch.empty_like(up), torch.empty_like(down)


class _CuBLASExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, up, up_bias, down, down_bias, offsets, split_weights):
        out, pre, activation = _cublas_forward(x, up, up_bias, down, down_bias, offsets)
        ctx.save_for_backward(x, up, down, pre, activation, offsets)
        ctx.split_weights = split_weights
        return out

    @staticmethod
    def backward(ctx, dy):
        dx, d_up, d_down = _cublas_backward(dy.contiguous(), *ctx.saved_tensors, ctx.split_weights)
        return dx, d_up, None, d_down, None, None, None


class Top1ExpertMLP(nn.Module):
    """Replace a dense MLP with four top-1 routed experts."""

    def __init__(self, dense: nn.Sequential, *, backend: str = "cublas"):
        super().__init__()
        if backend not in ("triton", "cublas", "cublas_splitk", "cutlass", "cutlass_gelu", "cutlass_capped_swiglu"):
            raise ValueError("Unsupported expert backend")
        self.backend = backend
        up, _, down = dense
        self.router = nn.Linear(up.in_features, EXPERTS, bias=False, device=up.weight.device)
        nn.init.normal_(self.router.weight, std=0.01)
        up_weight = up.weight.detach()
        down_weight = down.weight.detach()
        up_bias = up.bias.detach()
        if backend == "cutlass_capped_swiglu":
            # Match the original two matrices with three projections aligned for SM75 GEMMs.
            hidden = 8 * (2 * up.out_features // (3 * 8))
            if not hidden:
                raise ValueError("Capped SwiGLU needs at least eight aligned hidden features")
            # Draw the added gate on the CPU so the CUDA router initialization stays matched.
            gate = nn.Linear(up.in_features, hidden, bias=False, device="cpu", dtype=up_weight.dtype)
            up_weight = torch.cat((gate.weight.detach().to(up_weight.device), up_weight[:hidden]), dim=0)
            up_bias = torch.cat((up_bias.new_zeros(hidden), up_bias[:hidden]))
            down_weight = down_weight[:, :hidden] * (down.in_features / hidden) ** 0.5
        # Keep separate matrices so ANVIL's spectral updates stay per expert.
        self.up = nn.ParameterList(nn.Parameter(up_weight.clone()) for _ in range(EXPERTS))
        self.down = nn.ParameterList(nn.Parameter(down_weight.clone()) for _ in range(EXPERTS))
        self.up_bias = nn.Parameter(up_bias.clone(), requires_grad=False)
        self.down_bias = nn.Parameter(down.bias.detach().clone(), requires_grad=False)

    def route(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if (x.is_cuda and x.dtype == torch.float16 and x.size(-1) == _ROUTER_WIDTH
                and self.router.weight.shape == (EXPERTS, _ROUTER_WIDTH)
                and os.environ.get("HUTTER_TURING_FUSED_ROUTER", "1") != "0"):
            return _FusedRouter.apply(x, self.router.weight.half())
        probabilities = self.router(x).float().softmax(dim=-1)
        selected, expert = probabilities.max(dim=-1)
        return expert, (EXPERTS * selected).to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        flat = x.reshape(-1, x.shape[-1]).to(torch.float16)
        expert, scale = self.route(flat)
        device_packing = self.backend.startswith("cutlass")
        if device_packing:
            order, inverse, offsets = _pack_routes(expert.contiguous())
            packed = _PermuteRows.apply(flat, order, inverse)
        else:
            order = expert.to(torch.int32).argsort(stable=True)
            counts = torch.stack([(expert == index).sum(dtype=torch.int32) for index in range(EXPERTS)])
            offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
            inverse = torch.empty_like(order).scatter_(
                0, order, torch.arange(order.numel(), device=order.device))
            packed = flat.index_select(0, order)
        up = torch.stack([weight.half() for weight in self.up])
        down = torch.stack([weight.half() for weight in self.down])
        if self.backend == "cutlass_gelu":
            result = _CutlassExpertMLP.apply(packed, up, self.up_bias.half(), down, self.down_bias.half(), offsets)
        elif self.backend == "cutlass_capped_swiglu":
            if (
                flat.size(0) == 16384 and flat.size(1) == 256 and up.size(1) == 1360
                and os.environ.get("HUTTER_TURING_DOWN_SCATTER", "1") != "0"
                and _has_down_scatter_forward()
            ):
                return _CutlassCappedExpertMLPScattered.apply(
                    packed, up, self.up_bias.half(), down, self.down_bias.half(), offsets,
                    order, scale,
                ).reshape_as(x)
            result = _CutlassCappedExpertMLP.apply(
                packed, up, self.up_bias.half(), down, self.down_bias.half(), offsets,
            )
        elif self.backend in ("triton", "cutlass"):
            linear = _ExpertLinear if self.backend == "triton" else _CutlassExpertLinear
            hidden = F.gelu(linear.apply(packed, up, offsets) + self.up_bias.half())
            result = linear.apply(hidden, down, offsets) + self.down_bias.half()
        else:
            result = _CuBLASExperts.apply(packed, up, self.up_bias.half(), down, self.down_bias.half(),
                                          offsets, self.backend == "cublas_splitk")
        ordered = (_PermuteRows.apply(result, inverse, order) if device_packing
                   else result.index_select(0, inverse))
        return (ordered * scale[:, None]).reshape_as(x)
