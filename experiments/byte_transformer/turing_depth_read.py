"""Fused attention residual reads for the width-256 SM75 training loop."""

import operator

import torch
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from triton.experimental import gluon
from triton.experimental.gluon import language as tl

from .model import BlockAttentionResidual, ByteTransformer


_FORWARD_ROWS = 4
_BACKWARD_ROWS = 8
_MAX_COMPLETED = 5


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
    S0, S1, S2, S3, S4, Partial, Query, Out, Prob, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    # Keep the feature reduction inside a warp and vectorize consecutive channels.
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = tl.program_id(0) * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    values, _, _ = _states((S0, S1, S2, S3, S4), Partial, offsets, W, S)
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
def _depth_backward(
    S0, S1, S2, S3, S4, Partial, Query, Prob, DY, DX0, DX1, DX2, DX3, DX4, DX5, DQ,
    Add0, Add1, Add2, Add3, Add4, Add5, ADD_MASK: tl.constexpr, N: tl.constexpr, W: tl.constexpr,
    S: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, WARPS: tl.constexpr, VECTOR: tl.constexpr,
):
    block = tl.program_id(0)
    layout: tl.constexpr = tl.BlockedLayout([1, VECTOR], [1, 32], [WARPS, 1], [1, 0])
    rows = block * R + tl.arange(0, R, layout=tl.SliceLayout(1, layout))
    channels = tl.arange(0, W, layout=tl.SliceLayout(0, layout))
    offsets = rows[:, None] * W + channels[None, :]
    values, normal, inverse_rms = _states((S0, S1, S2, S3, S4), Partial, offsets, W, S)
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
    DX = (DX0, DX1, DX2, DX3, DX4, DX5)
    additions = (Add0, Add1, Add2, Add3, Add4, Add5)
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


@torch.library.custom_op("hutter_turing_depth::forward", mutates_args=())
def _forward(query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    width, queries = query.shape
    rows = partial.numel() // width
    result, probs = _forward_shape(query, partial, sources)
    _depth_forward[(rows // _FORWARD_ROWS,)](
        *sources, *((partial,) * (_MAX_COMPLETED - len(sources))), partial, query, result, probs,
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
        *sources, *((partial,) * (_MAX_COMPLETED - len(sources))), partial, query, probs, grad,
        *state_grads, *((state_grads[-1],) * (_MAX_COMPLETED + 1 - len(state_grads))), partial_query_grad,
        *additions, add_mask, rows, width, len(sources) + 1, queries, _BACKWARD_ROWS, 4, vector,
        num_warps=4)
    return [*state_grads, partial_query_grad]


@torch.library.custom_op("hutter_turing_depth::backward", mutates_args=())
def _backward(query: torch.Tensor, partial: torch.Tensor, sources: list[torch.Tensor],
              probs: torch.Tensor, grad: torch.Tensor) -> list[torch.Tensor]:
    return _launch_backward(query, partial, sources, probs, grad, (partial,) * (_MAX_COMPLETED + 1), 0)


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


def fuse_depth_gradient_additions(graph: torch.fx.Graph) -> None:
    """Fold ready FP16 gradient contributions into the depth-read writeback."""
    positions = {node: i for i, node in enumerate(graph.nodes)}
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != torch.ops.hutter_turing_depth.backward.default:
            continue
        outputs = list(node.users)
        if any(output.target is not operator.getitem for output in outputs):
            continue
        indices = [output.args[1] for output in outputs]
        if any(not isinstance(index, int) for index in indices) or len(set(indices)) != len(indices):
            continue
        _, partial, sources, _, _ = node.args
        additions = [partial] * (_MAX_COMPLETED + 1)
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
            node.target = torch.ops.hutter_turing_depth.backward_add.default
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


class _TuringDepthRead(BlockAttentionResidual):
    def forward(self, completed: tuple[torch.Tensor, ...], partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if (
            self.training and partial.is_cuda and partial.dtype == torch.float16
            and partial.size(-1) == 256 and partial.numel() % (_BACKWARD_ROWS * 256) == 0
            and 1 <= len(completed) <= _MAX_COMPLETED and self.query.shape[1] in (1, 3)
            and self.query.dtype == torch.float32 and all(s.dtype == partial.dtype for s in completed)
        ):
            return _FusedDepthRead.apply(self.query, *completed, partial).unbind(0)
        return super().forward(completed, partial)


def enable_turing_depth_reads(model: ByteTransformer) -> None:
    """Install the SM75 kernel before compiling the training loss."""
    device = model.emb.weight.device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("Turing depth reads require an SM75 CUDA model")
    for module in model.modules():
        if isinstance(module, BlockAttentionResidual):
            module.__class__ = _TuringDepthRead
