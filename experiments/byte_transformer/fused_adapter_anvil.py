"""CUDA fast path for the loop model's three singleton PPMd/match ANVIL matrices."""

import math

import torch
import triton
import triton.language as tl

from .anvil2 import MAPS, Anvil2, DirectionObserver, spectral_equalized_update
from .fused_anvil_pilot import _blend_kernel, _blend_tile


@triton.jit
def _gate_step(weight, grad, fast, slow, lane, observed_direction, observed_mask,
               fast_weight, momentum, blend, slow_blend, shrink, alpha,
               CAUTIOUS: tl.constexpr, COEFFS: tl.constexpr, OBSERVE: tl.constexpr):
    i = tl.arange(0, 256)
    w = tl.load(weight + i)
    v = tl.load(grad + i)
    f = tl.load(fast + i)
    s = tl.load(slow + i)
    f = tl.fma(fast_weight, v - f, f)
    s = tl.fma(0.02, v - s, s)
    mixed = blend * f + slow_blend * s
    x = tl.fma(1. - momentum, v - mixed, mixed).to(tl.bfloat16).to(tl.float32)

    norm = tl.sqrt_rn(tl.sum(x * x, 0))
    denominator = norm * 1.05 + 1e-6
    sigma = tl.div_rn(norm, denominator)
    scale = 1.
    for k in tl.static_range(len(COEFFS)):
        a, b, c = COEFFS[k]
        sq = sigma * sigma
        factor = a + sq * (b + c * sq)
        sigma = sigma * factor
        scale = scale * factor
    x = (tl.div_rn(x, denominator) * scale).to(tl.bfloat16).to(tl.float32)

    lp = x * x
    prev = tl.load(lane + i)
    rail = tl.fma(0.1, lp - prev, prev)
    gain = tl.rsqrt(tl.maximum(rail, 1e-10))
    pre = tl.sqrt_rn(tl.sum(lp, 0))
    post = tl.maximum(tl.sqrt_rn(tl.sum(lp * (gain * gain), 0)), 1e-10)
    multiplier = tl.div_rn(gain * pre, post).to(tl.bfloat16).to(tl.float32)
    update = (x * multiplier).to(tl.bfloat16).to(tl.float32)
    if CAUTIOUS:
        aligned = w * update > 0.
    else:
        aligned = w * s >= 0.
    if OBSERVE:
        tl.store(observed_direction + i, update)
        tl.store(observed_mask + i, aligned)
    decayed = tl.fma(shrink, tl.where(aligned, w, 0.), w)
    tl.store(weight + i, tl.fma(alpha, update, decayed))
    tl.store(fast + i, f)
    tl.store(slow + i, s)
    tl.store(lane + i, rail)


@triton.jit
def _apply_tile(weight, slow, direction, i, shrink, alpha, CAUTIOUS: tl.constexpr,
                ROWS: tl.constexpr, COLS: tl.constexpr, STRIDE_R: tl.constexpr, STRIDE_C: tl.constexpr):
    mask = i < ROWS * COLS
    w = tl.load(weight + i, mask=mask, other=0.)
    at = (i // COLS) * STRIDE_R + (i % COLS) * STRIDE_C
    u = tl.load(direction + at, mask=mask, other=0.)
    if CAUTIOUS:
        aligned = w * u > 0.
    else:
        s = tl.load(slow + i, mask=mask, other=0.)
        aligned = w * s >= 0.
    decayed = tl.fma(shrink, tl.where(aligned, w, 0.), w)
    tl.store(weight + i, tl.fma(alpha, u, decayed), mask=mask)


@triton.jit
def _apply_embedding(weight, slow, direction, shrink, alpha, CAUTIOUS: tl.constexpr,
                     ROWS: tl.constexpr, COLS: tl.constexpr, STRIDE_R: tl.constexpr,
                     STRIDE_C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _apply_tile(weight, slow, direction, i, shrink, alpha, CAUTIOUS, ROWS, COLS, STRIDE_R, STRIDE_C)


@triton.jit
def _grouped_blend(grads, fast, slow, outputs, fast_weight, momentum, blend, slow_blend,
                   STARTS: tl.constexpr):
    row = tl.program_id(0)
    for k in tl.static_range(len(STARTS) - 1):
        if (row >= STARTS[k]) & (row < STARTS[k + 1]):
            offset = (row - STARTS[k]) * 256 + tl.arange(0, 256)
            _blend_tile(grads[k], fast[k], slow[k], outputs[k], offset, fast_weight, momentum,
                        blend, slow_blend, (STARTS[k + 1] - STARTS[k]) * 256)


@triton.jit
def _grouped_apply(weights, slow, directions, shrink, alphas, CAUTIOUS: tl.constexpr,
                   STARTS: tl.constexpr, STRIDES: tl.constexpr):
    row = tl.program_id(0)
    for k in tl.static_range(len(STARTS) - 1):
        if (row >= STARTS[k]) & (row < STARTS[k + 1]):
            offset = (row - STARTS[k]) * 256 + tl.arange(0, 256)
            _apply_tile(weights[k], slow[k], directions[k], offset, shrink, alphas[k], CAUTIOUS,
                        STARTS[k + 1] - STARTS[k], 256, STRIDES[k][0], STRIDES[k][1])


class _SpectralGraph:
    def __init__(self, weights: tuple[torch.Tensor, ...], lanes: tuple[torch.Tensor, ...]) -> None:
        self.lanes = lanes
        self.inputs = tuple(p.new_zeros((1, *p.shape)) for p in weights)
        # Initialize the cuBLAS workspaces before capture. The real lane is an
        # in-place graph input and must see exactly one update per replay.
        for g, lane in zip(self.inputs, lanes):
            spectral_equalized_update(g, torch.zeros_like(lane).unsqueeze(0))
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.directions = tuple(spectral_equalized_update(g, lane.unsqueeze(0))
                                    for g, lane in zip(self.inputs, lanes))
        self.strides = tuple(d.stride()[1:] for d in self.directions)


class _AdapterStep:
    shapes = ((1, 256), (16, 256), (257, 256))
    row_starts = (0, 1, 17, 274)

    def __init__(self, fuse_gate: bool, group_adapters: bool) -> None:
        self.fuse_gate = fuse_gate
        self.group_adapters = group_adapters
        self.graphs: dict[tuple[torch.Tensor, ...], _SpectralGraph] = {}

    def _graph(self, weights: tuple[torch.Tensor, ...], lanes: tuple[torch.Tensor, ...]) -> _SpectralGraph:
        graph = self.graphs.get(weights)
        if graph is None or any(a is not b for a, b in zip(graph.lanes, lanes)):
            with torch.cuda.device(weights[0].device):
                self.graphs[weights] = graph = _SpectralGraph(weights, lanes)
        return graph

    def grouped(self, entries: list[tuple[torch.Tensor, dict[str, torch.Tensor]]], fast_beta: float,
                momentum: float, blend: float, lr: float, shrink: float, cautious: bool,
                observe: DirectionObserver | None = None) -> None:
        weights = tuple(p for p, _ in entries)
        fast, slow, lanes = (tuple(state[k] for _, state in entries) for k in ("fast", "slow", "lane"))
        graph = self._graph(weights, lanes)
        grads = tuple(p.grad.contiguous() for p in weights)
        alphas = tuple(-lr * 0.2 * math.sqrt(max(shape)) for shape in self.shapes)
        grid = (self.row_starts[-1],)
        _grouped_blend[grid](grads, fast, slow, graph.inputs, 1. - fast_beta, momentum, blend,
                             1. - blend, self.row_starts, enable_fp_fusion=False)
        graph.graph.replay()
        if observe is not None:
            for p, s, d in zip(weights, slow, graph.directions):
                u = d[0]
                observe(p, u, p * u > 0 if cautious else p * s >= 0, lr, shrink)
        _grouped_apply[grid](weights, slow, graph.directions, -shrink, alphas, cautious,
                             self.row_starts, graph.strides, enable_fp_fusion=False)
        torch.autograd.graph.increment_version((*weights, *fast, *slow, *lanes))

    def __call__(self, p: torch.Tensor, state: dict[str, torch.Tensor], fast_beta: float,
                 momentum: float, blend: float, lr: float, shrink: float, cautious: bool,
                 observe: DirectionObserver | None = None) -> None:
        rows, cols = p.shape
        fast, slow, lane = (state[k] for k in ("fast", "slow", "lane"))
        grad = p.grad.contiguous()
        alpha = -lr * 0.2 * math.sqrt(max(rows, cols))
        if rows == 1 and self.fuse_gate:
            u = torch.empty_like(p) if observe is not None else p
            mask = torch.empty_like(p, dtype=torch.bool) if observe is not None else p
            _gate_step[(1,)](p, grad, fast, slow, lane, u, mask, 1. - fast_beta, momentum,
                             blend, 1. - blend, -shrink, alpha, cautious, MAPS, observe is not None,
                             enable_fp_fusion=False)
            if observe is not None:
                observe(p, u, mask, lr, shrink)
        else:
            graph = self._graph((p,), (lane,))
            grid = (triton.cdiv(rows * cols, 256),)
            _blend_kernel[(*grid, 1)]((grad,), (fast,), (slow,), graph.inputs[0], 1. - fast_beta,
                                     momentum, blend, 1. - blend, rows * cols, 256,
                                     enable_fp_fusion=False)
            graph.graph.replay()
            direction = graph.directions[0]
            if observe is not None:
                u = direction[0]
                observe(p, u, p * u > 0 if cautious else p * slow >= 0, lr, shrink)
            _apply_embedding[grid](p, slow, direction, -shrink, alpha, cautious, rows, cols,
                                   direction.stride(1), direction.stride(2), 256,
                                   enable_fp_fusion=False)
        torch.autograd.graph.increment_version((p, fast, slow, lane))


def enable_fused_adapter_anvil(optimizer: Anvil2, *, fuse_gate: bool = False,
                               group_adapters: bool = False) -> None:
    """Fuse adapter updates using the reference spectral reductions in CUDA graphs.

    The experimental `fuse_gate=True` uses a single Triton kernel for the
    1×256 gate. Its reduction order can change rounding at BF16 boundaries.
    With `group_adapters=True` the three matrices share the blend launch,
    one reference spectral graph, and the final weight-update launch.
    """
    if not isinstance(optimizer, Anvil2):
        raise TypeError("Adapter fusion requires Anvil2")
    if group_adapters and fuse_gate:
        raise ValueError("Grouped adapter fusion requires the reference gate reduction")
    for group in optimizer.param_groups:
        for p in group["params"]:
            if tuple(p.shape) in _AdapterStep.shapes and not (
                p.is_cuda and p.dtype == torch.float32 and p.is_contiguous()
            ):
                raise ValueError("Adapter fusion requires contiguous FP32 adapter matrices on CUDA")
    optimizer._adapter_step = _AdapterStep(fuse_gate, group_adapters)
