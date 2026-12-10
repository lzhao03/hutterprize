"""Fused attention residual reads for the width-256 SM75 training loop."""

import operator

import torch
import torch.nn.functional as F
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from triton.experimental import gluon
from triton.experimental.gluon import language as tl

from experiments.byte_transformer.model import BlockAttentionResidual, ByteTransformer

from .turing_attention import _FusedSinkLinear, _TuringRotaryBlock
from .turing_message_gate import fused_loop_message_gate, fused_message_rms


_FORWARD_ROWS = 4
_BACKWARD_ROWS = 8


@gluon.jit
def _states(Sources, Partial, offsets, W: tl.constexpr, S: tl.constexpr):
    raw = tl.load(Partial + offsets).to(tl.float32)
    inverse_rms = tl.rsqrt(tl.sum(raw * raw, axis=1) / W + 1e-6)
    normal = raw * inverse_rms[:, None]
    # The reference rounds the current RMS-normalized state to FP16 before the read.
    values = ()
    for i in tl.static_range(S - 1):
        values += (tl.load(Sources[i] + offsets).to(tl.float32),)
    values += (normal.to(tl.float16).to(tl.float32),)
    return values, normal, inverse_rms


@gluon.jit
def _depth_forward(
    S0, S1, S2, S3, Partial, Query, Out, Prob, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    # Keep the feature reduction inside a warp and vectorize consecutive channels.
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = tl.program_id(0) * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    values, _, _ = _states((S0, S1, S2, S3), Partial, offsets, W, S)
    for q in tl.static_range(Q):
        query = tl.load(Query + channels * Q + q) * (W ** -0.5)
        scores = ()
        maximum = tl.full((R,), float("-inf"), tl.float32, tl.SliceLayout(1, layout))
        for i in tl.static_range(S):
            logit = tl.sum(query[None, :] * values[i], axis=1)
            maximum = tl.maximum(maximum, logit)
            scores += (logit,)
        total = tl.full((R,), 0, tl.float32, tl.SliceLayout(1, layout))
        numerators = ()
        for i in tl.static_range(S):
            exp = tl.exp(scores[i] - maximum)
            numerators += (exp,)
            total += exp
        result = tl.full((R, W), 0, tl.float32, layout)
        for i in tl.static_range(S):
            p = numerators[i] / total
            tl.store(Prob + (q * S + i) * N + rows, p)
            result += p[:, None] * values[i]
        tl.store(Out + q * N * W + offsets, result)


@gluon.jit
def _depth_norm_forward(
    S0, S1, S2, S3, Partial, Query, LnW, LnB, Out, Prob, Rstd, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = tl.program_id(0) * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    ln_w = tl.load(LnW + channels).to(tl.float32)
    ln_b = tl.load(LnB + channels).to(tl.float32)
    values, _, _ = _states((S0, S1, S2, S3), Partial, offsets, W, S)
    for q in tl.static_range(Q):
        query = tl.load(Query + channels * Q + q) * (W ** -0.5)
        scores = ()
        maximum = tl.full((R,), float("-inf"), tl.float32, tl.SliceLayout(1, layout))
        for i in tl.static_range(S):
            logit = tl.sum(query[None, :] * values[i], axis=1)
            maximum = tl.maximum(maximum, logit)
            scores += (logit,)
        total = tl.full((R,), 0, tl.float32, tl.SliceLayout(1, layout))
        numerators = ()
        for i in tl.static_range(S):
            exp = tl.exp(scores[i] - maximum)
            numerators += (exp,)
            total += exp
        result = tl.full((R, W), 0, tl.float32, layout)
        for i in tl.static_range(S):
            p = numerators[i] / total
            tl.store(Prob + (q * S + i) * N + rows, p)
            result += p[:, None] * values[i]
        mean = tl.sum(result, axis=1) / W
        centered = result - mean[:, None]
        rstd = tl.rsqrt(tl.sum(centered * centered, axis=1) / W + 1e-5)
        normed = centered * rstd[:, None]
        tl.store(Rstd + q * N + rows, rstd)
        tl.store(Out + q * N * W + offsets, normed * ln_w[None, :] + ln_b[None, :])


@gluon.jit
def _depth_backward(
    S0, S1, S2, S3, Partial, Query, Prob, DY, DX0, DX1, DX2, DX3, DX4, DQ,
    Add0, Add1, Add2, Add3, Add4, ADD_MASK: tl.constexpr, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    block = tl.program_id(0)
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = block * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    values, normal, inverse_rms = _states((S0, S1, S2, S3), Partial, offsets, W, S)
    d_values = ()
    for i in tl.static_range(S):
        d_values += (tl.full((R, W), 0, tl.float32, layout),)
    for q in tl.static_range(Q):
        query = tl.load(Query + channels * Q + q) * (W ** -0.5)
        g = tl.load(DY + q * N * W + offsets).to(tl.float32)
        probs = ()
        dots = ()
        expected = tl.full((R,), 0, tl.float32, tl.SliceLayout(1, layout))
        for i in tl.static_range(S):
            p = tl.load(Prob + (q * S + i) * N + rows)
            dot = tl.sum(g * values[i], axis=1)
            expected += p * dot
            probs += (p,)
            dots += (dot,)
        # Combine the query and state gradients while their weights are resident.
        d_query = tl.full((R, W), 0, tl.float32, layout)
        updated = ()
        for i in tl.static_range(S):
            p = probs[i]
            d_score = p * (dots[i] - expected)
            d_query += d_score[:, None] * values[i]
            updated += (d_values[i] + p[:, None] * g + d_score[:, None] * query[None, :],)
        d_values = updated
        tl.store(DQ + (block * Q + q) * W + channels, tl.sum(d_query, axis=0) * (W ** -0.5))
    DX = (DX0, DX1, DX2, DX3, DX4)
    additions = (Add0, Add1, Add2, Add3, Add4)
    # Round the depth gradient to FP16 before adding the other contribution.
    # This matches a store followed by aten.add.Tensor in the backward graph.
    for i in tl.static_range(S - 1):
        grad = d_values[i]
        if ADD_MASK & (1 << i):
            grad = grad.to(tl.float16).to(tl.float32) + tl.load(additions[i] + offsets).to(tl.float32)
        tl.store(DX[i] + offsets, grad)
    dz = d_values[S - 1].to(tl.float16).to(tl.float32)
    drms = tl.sum(normal * dz, axis=1) / W
    grad_partial = (dz - normal * drms[:, None]) * inverse_rms[:, None]
    if ADD_MASK & (1 << (S - 1)):
        grad_partial = grad_partial.to(tl.float16).to(tl.float32) + tl.load(additions[S - 1] + offsets).to(tl.float32)
    tl.store(DX[S - 1] + offsets, grad_partial)


@gluon.jit
def _depth_norm_backward(
    S0, S1, S2, S3, Partial, Query, Prob, Rstd, NormedOut, LnW, LnB, DY,
    DX0, DX1, DX2, DX3, DX4, DQ,
    Add0, Add1, Add2, Add3, Add4, ADD_MASK: tl.constexpr, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    block = tl.program_id(0)
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = block * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    ln_w = tl.load(LnW + channels).to(tl.float32)
    ln_b = tl.load(LnB + channels).to(tl.float32)
    values, normal, inverse_rms = _states((S0, S1, S2, S3), Partial, offsets, W, S)
    d_values = ()
    for i in tl.static_range(S):
        d_values += (tl.full((R, W), 0, tl.float32, layout),)
    for q in tl.static_range(Q):
        g = tl.load(DY + q * N * W + offsets).to(tl.float32) * ln_w[None, :]
        y_hat = (tl.load(NormedOut + q * N * W + offsets).to(tl.float32) - ln_b[None, :]) / ln_w[None, :]
        mean_g = tl.sum(g, axis=1) / W
        mean_gy = tl.sum(g * y_hat, axis=1) / W
        rstd = tl.load(Rstd + q * N + rows)
        g = (g - mean_g[:, None] - y_hat * mean_gy[:, None]) * rstd[:, None]
        query = tl.load(Query + channels * Q + q) * (W ** -0.5)
        probs = ()
        dots = ()
        expected = tl.full((R,), 0, tl.float32, tl.SliceLayout(1, layout))
        for i in tl.static_range(S):
            p = tl.load(Prob + (q * S + i) * N + rows)
            dot = tl.sum(g * values[i], axis=1)
            expected += p * dot
            probs += (p,)
            dots += (dot,)
        d_query = tl.full((R, W), 0, tl.float32, layout)
        updated = ()
        for i in tl.static_range(S):
            p = probs[i]
            d_score = p * (dots[i] - expected)
            d_query += d_score[:, None] * values[i]
            updated += (d_values[i] + p[:, None] * g + d_score[:, None] * query[None, :],)
        d_values = updated
        tl.store(DQ + (block * Q + q) * W + channels, tl.sum(d_query, axis=0) * (W ** -0.5))
    DX = (DX0, DX1, DX2, DX3, DX4)
    additions = (Add0, Add1, Add2, Add3, Add4)
    for i in tl.static_range(S - 1):
        grad = d_values[i]
        if ADD_MASK & (1 << i):
            grad = grad.to(tl.float16).to(tl.float32) + tl.load(additions[i] + offsets).to(tl.float32)
        tl.store(DX[i] + offsets, grad)
    dz = d_values[S - 1].to(tl.float16).to(tl.float32)
    drms = tl.sum(normal * dz, axis=1) / W
    grad_partial = (dz - normal * drms[:, None]) * inverse_rms[:, None]
    if ADD_MASK & (1 << (S - 1)):
        grad_partial = grad_partial.to(tl.float16).to(tl.float32) + tl.load(additions[S - 1] + offsets).to(tl.float32)
    tl.store(DX[S - 1] + offsets, grad_partial)


@torch.library.custom_op("hutter_turing_depth::forward", mutates_args=())
def _forward(query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    width, queries = query.shape
    rows = partial.numel() // width
    result, probs = _forward_shape(query, partial, sources)
    _depth_forward[(rows // _FORWARD_ROWS,)](
        *sources, *((partial,) * (4 - len(sources))), partial, query, result, probs,
        rows, width, len(sources) + 1, queries, _FORWARD_ROWS, 4, 2, num_warps=4)
    return result, probs


@_forward.register_fake
def _forward_shape(query, partial, sources):
    width, queries = query.shape
    rows = partial.numel() // width
    return partial.new_empty((queries, *partial.shape)), partial.new_empty(
        (queries, len(sources) + 1, rows), dtype=torch.float32)


def _launch_backward(query, partial, sources, probs, grad, additions, add_mask):
    width, queries = query.shape
    rows = partial.numel() // width
    *state_grads, partial_query_grad = _backward_shape(query, partial, sources, probs, grad)
    vector = 4 if queries == 3 and len(sources) >= 3 else 2
    _depth_backward[(rows // _BACKWARD_ROWS,)](
        *sources, *((partial,) * (4 - len(sources))), partial, query, probs, grad,
        *state_grads, *((state_grads[-1],) * (5 - len(state_grads))), partial_query_grad,
        *additions, add_mask, rows, width, len(sources) + 1, queries, _BACKWARD_ROWS, 4, vector,
        num_warps=4)
    return [*state_grads, partial_query_grad]


@torch.library.custom_op("hutter_turing_depth::backward", mutates_args=())
def _backward(query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
              probs: torch.Tensor, grad: torch.Tensor) -> list[torch.Tensor]:
    return _launch_backward(query, partial, sources, probs, grad, (partial,) * 5, 0)


@_backward.register_fake
def _backward_shape(query, partial, sources, probs, grad):
    width, queries = query.shape
    rows = partial.numel() // width
    return [*(x.new_empty(x.shape) for x in (*sources, partial)),
            partial.new_empty((rows // _BACKWARD_ROWS, queries, width), dtype=torch.float32)]


@torch.library.custom_op("hutter_turing_depth::backward_add", mutates_args=())
def _backward_add(query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
                  probs: torch.Tensor, grad: torch.Tensor, additions: list[torch.Tensor],
                  add_mask: int) -> list[torch.Tensor]:
    additions = [value.contiguous() if add_mask & (1 << i) else partial
                 for i, value in enumerate(additions)]
    return _launch_backward(query, partial, sources, probs, grad, additions, add_mask)


@_backward_add.register_fake
def _backward_add_shape(query, partial, sources, probs, grad, additions, add_mask):
    return _backward_shape(query, partial, sources, probs, grad)


@torch.library.custom_op("hutter_turing_depth::norm_forward", mutates_args=())
def _norm_forward(
    query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
    ln_w: torch.Tensor, ln_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width, queries = query.shape
    rows = partial.numel() // width
    result, probs, rstd = _norm_forward_shape(query, partial, sources, ln_w, ln_b)
    _depth_norm_forward[(rows // _FORWARD_ROWS,)](
        *sources, *((partial,) * (4 - len(sources))), partial, query, ln_w, ln_b,
        result, probs, rstd, rows, width, len(sources) + 1, queries, _FORWARD_ROWS, 4, 2,
        num_warps=4)
    return result, probs, rstd


@_norm_forward.register_fake
def _norm_forward_shape(query, partial, sources, ln_w, ln_b):
    width, queries = query.shape
    rows = partial.numel() // width
    return (
        partial.new_empty((queries, *partial.shape)),
        partial.new_empty((queries, len(sources) + 1, rows), dtype=torch.float32),
        partial.new_empty((queries, rows), dtype=torch.float32),
    )


def _norm_backward_rows(queries: int, sources: list[torch.Tensor]) -> int:
    return 4 if queries == 3 and len(sources) >= 4 else _BACKWARD_ROWS


def _norm_backward_output_shapes(query, partial, sources):
    width, queries = query.shape
    rows = partial.numel() // width
    rows_per_cta = _norm_backward_rows(queries, sources)
    return [*(x.new_empty(x.shape) for x in (*sources, partial)),
            partial.new_empty((rows // rows_per_cta, queries, width), dtype=torch.float32)]


def _launch_norm_backward(
    query, partial, sources, probs, rstd, normed_out, ln_w, ln_b, grad, additions, add_mask,
):
    width, queries = query.shape
    rows = partial.numel() // width
    *state_grads, partial_query_grad = _norm_backward_output_shapes(query, partial, sources)
    vector = 4 if queries == 3 and len(sources) >= 3 else 2
    rows_per_cta = _norm_backward_rows(queries, sources)
    _depth_norm_backward[(rows // rows_per_cta,)](
        *sources, *((partial,) * (4 - len(sources))), partial, query, probs, rstd,
        normed_out, ln_w, ln_b, grad,
        *state_grads, *((state_grads[-1],) * (5 - len(state_grads))), partial_query_grad,
        *additions, add_mask, rows, width, len(sources) + 1, queries, rows_per_cta, 4, vector,
        num_warps=4)
    return [*state_grads, partial_query_grad]


@torch.library.custom_op("hutter_turing_depth::norm_backward", mutates_args=())
def _norm_backward(
    query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
    probs: torch.Tensor, rstd: torch.Tensor, normed_out: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, grad: torch.Tensor,
) -> list[torch.Tensor]:
    return _launch_norm_backward(
        query, partial, sources, probs, rstd, normed_out, ln_w, ln_b, grad,
        (partial,) * 5, 0)


@torch.library.custom_op("hutter_turing_depth::norm_backward_add", mutates_args=())
def _norm_backward_add(
    query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
    probs: torch.Tensor, rstd: torch.Tensor, normed_out: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, grad: torch.Tensor,
    additions: list[torch.Tensor], add_mask: int,
) -> list[torch.Tensor]:
    additions = [value.contiguous() if add_mask & (1 << i) else partial
                 for i, value in enumerate(additions)]
    return _launch_norm_backward(
        query, partial, sources, probs, rstd, normed_out, ln_w, ln_b, grad,
        additions, add_mask)


@_norm_backward.register_fake
def _norm_backward_shape(query, partial, sources, probs, rstd, normed_out, ln_w, ln_b, grad):
    return _norm_backward_output_shapes(query, partial, sources)


@_norm_backward_add.register_fake
def _norm_backward_add_shape(
    query, partial, sources, probs, rstd, normed_out, ln_w, ln_b, grad, additions, add_mask,
):
    return _norm_backward_output_shapes(query, partial, sources)


def fuse_depth_gradient_additions(graph: torch.fx.Graph) -> None:
    """Fold ready FP16 gradient contributions into the depth-read writeback."""
    positions = {node: i for i, node in enumerate(graph.nodes)}
    backward_ops = {
        torch.ops.hutter_turing_depth.backward.default: torch.ops.hutter_turing_depth.backward_add.default,
        torch.ops.hutter_turing_depth.norm_backward.default: torch.ops.hutter_turing_depth.norm_backward_add.default,
    }
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in backward_ops:
            continue
        outputs = list(node.users)
        if any(output.target is not operator.getitem for output in outputs):
            continue
        indices = [output.args[1] for output in outputs]
        if any(not isinstance(index, int) for index in indices) or len(set(indices)) != len(indices):
            continue
        _, partial, sources = node.args[:3]
        additions = [partial] * 5
        add_mask = 0
        merged = []
        for output, index in zip(outputs, indices, strict=True):
            if not 0 <= index <= len(sources) or len(output.users) != 1:
                continue
            add, = output.users
            if add.target != torch.ops.aten.add.Tensor or len(add.args) != 2 or add.kwargs:
                continue
            left, right = add.args
            other = right if left is output else left
            if not isinstance(other, torch.fx.Node) or positions[other] >= positions[node]:
                continue
            value, contribution = output.meta.get("val"), other.meta.get("val")
            if not (isinstance(value, torch.Tensor) and isinstance(contribution, torch.Tensor)
                    and value.dtype == contribution.dtype == torch.float16 and value.shape == contribution.shape):
                continue
            additions[index] = other
            add_mask |= 1 << index
            merged.append((output, add))
        if merged:
            node.target = backward_ops[node.target]
            node.args = (*node.args, additions, add_mask)
            node.meta.pop("eager_input_vals", None)
            for output, add in merged:
                add.replace_all_uses_with(output)
                graph.erase_node(add)


class FuseDepthGradientAdditions(CustomGraphPass):
    def __call__(self, graph: torch.fx.Graph) -> None:
        fuse_depth_gradient_additions(graph)

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,))


class _FusedDepthRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, *sources_and_partial):
        *sources, partial = (x.contiguous() for x in sources_and_partial)
        output, probabilities = _forward(query, partial, sources)
        ctx.save_for_backward(query, partial, probabilities, *sources)
        return output

    @staticmethod
    def backward(ctx, grad):
        query, partial, probabilities, *sources = ctx.saved_tensors
        *state_grads, partial_query_grad = _backward(query, partial, sources, probabilities, grad.contiguous())
        return partial_query_grad.sum(dim=0).t().contiguous(), *state_grads


class _FusedDepthReadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, ln_w, ln_b, *sources_and_partial):
        *sources, partial = (x.contiguous() for x in sources_and_partial)
        ln_w = ln_w.contiguous()
        ln_b = ln_b.contiguous()
        output, probabilities, rstd = _norm_forward(query, partial, sources, ln_w, ln_b)
        ctx.save_for_backward(query, partial, probabilities, rstd, output, ln_w, ln_b, *sources)
        return output

    @staticmethod
    def backward(ctx, grad):
        query, partial, probabilities, rstd, output, ln_w, ln_b, *sources = ctx.saved_tensors
        *state_grads, partial_query_grad = _norm_backward(
            query, partial, sources, probabilities, rstd, output, ln_w, ln_b, grad.contiguous())
        return partial_query_grad.sum(dim=0).t().contiguous(), None, None, *state_grads


def _fused_depth_norm_active(module: BlockAttentionResidual, partial: torch.Tensor, completed: tuple[torch.Tensor, ...]) -> bool:
    ln = getattr(module, "_turing_layernorm", None)
    return bool(
        ln is not None
        and (module.training or getattr(module, "_turing_fast_score", False))
        and partial.is_cuda and partial.dtype == torch.float16
        and partial.size(-1) == 256 and partial.numel() % (_BACKWARD_ROWS * 256) == 0
        and 1 <= len(completed) <= 4 and all(x.dtype == partial.dtype for x in completed)
        and module.query.shape[1] in (1, 3) and module.query.dtype == torch.float32
        and tuple(ln.normalized_shape) == (256,) and ln.eps == 1e-5
        and ln.weight is not None and ln.bias is not None
        and not ln.weight.requires_grad and not ln.bias.requires_grad
    )


class _TuringDepthRead(BlockAttentionResidual):
    _turing_fast_score = False

    def forward(self, completed: tuple[torch.Tensor, ...], partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if _fused_depth_norm_active(self, partial, completed):
            ln = self._turing_layernorm
            if self._turing_fast_score:
                sources = tuple(x.contiguous() for x in completed)
                out, _, _ = _norm_forward(self.query, partial.contiguous(), sources,
                                          ln.weight.contiguous(), ln.bias.contiguous())
                return out.unbind(0)
            return _FusedDepthReadNorm.apply(self.query, ln.weight, ln.bias, *completed, partial).unbind(0)
        return self.forward_unfused(completed, partial)

    def forward_unfused(self, completed: tuple[torch.Tensor, ...], partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if (
            (self.training or self._turing_fast_score) and partial.is_cuda and partial.dtype == torch.float16
            and partial.size(-1) == 256 and partial.numel() % (_BACKWARD_ROWS * 256) == 0
            and 1 <= len(completed) <= 4 and self.query.shape[1] in (1, 3)
            and self.query.dtype == torch.float32 and all(s.dtype == partial.dtype for s in completed)
        ):
            if self._turing_fast_score:
                sources = tuple(x.contiguous() for x in completed)
                out, _ = _forward(self.query, partial.contiguous(), sources)
                return out.unbind(0)
            return _FusedDepthRead.apply(self.query, *completed, partial).unbind(0)
        return super().forward(completed, partial)


def _attention_already_normed(block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                              inputs: tuple[torch.Tensor, ...] | None) -> torch.Tensor:
    """Rotary attention input projection whose inputs already passed through the frozen LN."""
    b, t, _ = x.shape
    if inputs is None:
        h = x
        q, k, v = (
            block.qkv(h)
            .reshape(b, t, 3, block.heads, block.width // block.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if hasattr(block, "k_mix"):
            k = block.k_mix(h, k.transpose(1, 2)).transpose(1, 2)
            v = block.v_mix(h, v.transpose(1, 2)).transpose(1, 2)
    else:
        h, key_input, value_input = inputs
        q, k, v = (
            F.linear(source, weight, bias).reshape(b, t, block.heads, -1).transpose(1, 2)
            for source, weight, bias in zip((h, key_input, value_input), block.qkv.weight.chunk(3),
                                            block.qkv.bias.chunk(3), strict=True)
        )
    relative = hasattr(block, "relative_position_bias")
    q, k, scale = block._prepare_qk(q, k, None if relative else cos[:t], None if relative else sin[:t])
    if block.value_rms_norm:
        v = F.rms_norm(v.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
    bias = block.relative_position_bias(h) if relative else None
    if hasattr(block, "attention_sink"):
        if ((block.training or getattr(block, "_turing_fast_score", False)) and h.is_cuda and h.dtype == torch.float16
                and h.size(-1) == 256 and block.heads == 4):
            sink = _FusedSinkLinear.apply(h, block.attention_sink.weight).transpose(1, 2)
        else:
            sink = block.attention_sink(h).transpose(1, 2)
        a = block._attention_with_sink(q, k, v, sink, scale, bias)
    elif relative:
        a = block._relative_attention(q, k, v, bias, scale)
    else:
        a = block._causal_attention(q, k, v, scale)
    return block.out(a.transpose(1, 2).reshape(b, t, block.width))


def _loop_attn_res_with_norm_state(model: ByteTransformer, h: torch.Tensor) -> tuple[torch.Tensor, bool]:
    completed: tuple[torch.Tensor, ...] = ()
    message = None
    for visit, index in enumerate(model.loop_order):
        if model.inkling_loop_message_gates:
            if visit == 2:
                loop_entry = completed, h
            elif visit in model.loop_message_starts:
                # Keep the message in the FP16 storage format consumed by the
                # fused gates; RMS statistics are still computed in FP32 here.
                message = (fused_message_rms(h) if h.dtype == torch.float16 and h.is_cuda else F.rms_norm(h.float(), (model.width,), eps=1e-6).to(h.dtype))
                completed, h = loop_entry
            elif visit == len(model.loop_order) - 1:
                message = None
        block = model.blocks[index]
        if visit:
            if message is not None:
                reader = block.attn_res_qkv
                if hasattr(reader, "forward_unfused"):
                    inputs = reader.forward_unfused(completed, h)
                else:
                    inputs = reader(completed, h)
                *attention_gates, mlp_gate = block.loop_message_gates
                inputs = tuple(
                    fused_loop_message_gate(gate, current, message, block.n1.weight, block.n1.bias)
                    for gate, current in zip(attention_gates, inputs, strict=True)
                )
                if len(inputs) == 1:
                    update = _attention_already_normed(block, inputs[0], model.rope_cos, model.rope_sin, None)
                else:
                    update = _attention_already_normed(block, h, model.rope_cos, model.rope_sin, inputs)
            else:
                inputs = block.attn_res_qkv(completed, h)
                fused_qkv = _fused_depth_norm_active(block.attn_res_qkv, h, completed)
                if len(inputs) == 1:
                    if fused_qkv:
                        update = _attention_already_normed(block, inputs[0], model.rope_cos, model.rope_sin, None)
                    else:
                        update = block.attention(inputs[0], model.rope_cos, model.rope_sin, None)
                elif fused_qkv:
                    update = _attention_already_normed(block, h, model.rope_cos, model.rope_sin, inputs)
                else:
                    update = block.attention(h, model.rope_cos, model.rope_sin, inputs)
        else:
            update = block.attention(h, model.rope_cos, model.rope_sin)
        if visit % model.attn_res_block_size == 0:
            storage_dtype = h.dtype if model.fp16_residual else torch.float32
            completed = (*completed, F.rms_norm(h.float(), (model.width,), eps=1e-6).to(storage_dtype))
            partial = update.to(storage_dtype)
        else:
            partial = h + update
        if message is not None:
            reader = block.attn_res_mlp
            if hasattr(reader, "forward_unfused"):
                mlp_input, = reader.forward_unfused(completed, partial)
            else:
                mlp_input, = reader(completed, partial)
            mlp_input = fused_loop_message_gate(
                mlp_gate, mlp_input, message, block.n2.weight, block.n2.bias,
            )
            h = partial + block.ff(mlp_input)
        else:
            mlp_input, = block.attn_res_mlp(completed, partial)
            if _fused_depth_norm_active(block.attn_res_mlp, partial, completed):
                h = partial + block.ff(mlp_input)
            else:
                h = partial + block.ff(block.n2(mlp_input))
    result, = model.final_attn_res(completed, h)
    return result, _fused_depth_norm_active(model.final_attn_res, h, completed)


class _TuringDepthNormModel(ByteTransformer):
    _turing_fast_score = False

    def set_fast_scoring(self, enabled: bool) -> None:
        for module in self.modules():
            if isinstance(module, (_TuringDepthNormModel, _TuringDepthRead, _TuringRotaryBlock)):
                module._turing_fast_score = enabled

    def _loop_attn_res(self, h: torch.Tensor) -> torch.Tensor:
        return _loop_attn_res_with_norm_state(self, h)[0]

    def forward(
        self, x: torch.Tensor, ppm_q: torch.Tensor | None = None, *,
        ppmd_log_probs: torch.Tensor | None = None, match_byte: torch.Tensor | None = None,
        match_length: torch.Tensor | None = None, return_hidden: bool = False,
    ) -> torch.Tensor:
        h = self.emb(x)
        if (
            self.fp16_residual and (self.training or self._turing_fast_score) and h.is_cuda
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        ):
            h = h.half()
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.size(1), device=x.device))
        if self.ppm_input:
            if ppm_q is None:
                raise ValueError("ppm_q is required when ppm_input=True")
            f = ppm_q.float() / 8.0
            f = (f.mean(-1, keepdim=True) - f) / 8.0
            h = h + 0.05 * self.ppm_proj(f)
        if self.ppmd_match:
            if ppmd_log_probs is None or match_byte is None or match_length is None:
                raise ValueError("ppmd_match requires ppmd_log_probs, match_byte, and match_length")
            if (ppmd_log_probs.shape != (*x.shape, 256)
                    or match_byte.shape != x.shape or match_length.shape != x.shape):
                raise ValueError("PPMd and match features must align with the raw byte targets")
            centered = ppmd_log_probs - ppmd_log_probs.mean(dim=-1, keepdim=True)
            h = h + self.ppmd_proj(centered.to(h.dtype))
            h = h + self.match_byte_emb(match_byte) + self.match_length_emb(match_length)
        elif ppmd_log_probs is not None or match_byte is not None or match_length is not None:
            raise ValueError("Set ppmd_match=True to use PPMd and match features")
        already_normed = False
        if self.attn_res_boundary_only:
            h = self._loop_boundary_attn_res(h)
        elif self.block_attention_residuals:
            h, already_normed = _loop_attn_res_with_norm_state(self, h)
        elif self.loop_middle:
            for index in self.loop_order:
                h = self.blocks[index](h, self.rope_cos, self.rope_sin)
        elif self.position_encoding in ("rope", "inkling_relative"):
            for block in self.blocks:
                h = block(h, self.rope_cos, self.rope_sin)
        else:
            h = self.blocks(h)
        if not already_normed:
            h = self.norm(h)
        if return_hidden:
            return h
        logits = F.linear(h, self.emb.weight)
        if self.ppmd_match:
            logits = (logits + self.ppmd_gate(h) * centered).to(logits.dtype)
        return logits


def enable_turing_depth_reads(model: ByteTransformer) -> None:
    """Install the SM75 kernel before compiling the training loss."""
    device = model.emb.weight.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("Turing depth reads require an SM75 CUDA model")
    for module in model.modules():
        if isinstance(module, BlockAttentionResidual):
            module.__class__ = _TuringDepthRead
    if model.block_attention_residuals and not model.attn_res_boundary_only:
        for block in model.blocks:
            if hasattr(block, "attn_res_qkv"):
                block.attn_res_qkv._turing_layernorm = block.n1
            if hasattr(block, "attn_res_mlp"):
                block.attn_res_mlp._turing_layernorm = block.n2
        model.final_attn_res._turing_layernorm = model.norm
        model.__class__ = _TuringDepthNormModel
