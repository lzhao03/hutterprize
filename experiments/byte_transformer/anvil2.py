"""Portable PyTorch port of the ANVIL II matrix-update rule.

Algorithmic reference: modded-nanogpt train_gpt.py at
https://github.com/KellerJordan/modded-nanogpt/blob/4f5270e5753b432a10d012bef3b2c4ca2d933707/train_gpt.py
(lines 213-317, with rail equalization and scheduling adapted as documented in
experiments/byte_transformer/README.md). This file ports the optimizer rule only;
it does not port CUDA code, distributed sharding, or the complete speedrun recipe.

Upstream license attribution:

MIT License

Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
from collections import defaultdict
from collections.abc import Callable

import torch

DECAY_REFERENCE_LR = 3e-4
DirectionObserver = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float, float], None]

MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)


def schedule(t, total_steps):
    progress = min(
        1.0,
        t / 240.0,
        max(0.0, (total_steps - t) / 50.0),
    )
    momentum = 0.85 + (0.93 - 0.85) * progress
    engaged = t >= 514
    fast_beta = 0.85 if engaged else momentum
    blend_weight = 0.4385 if engaged else 1.0
    return momentum, fast_beta, blend_weight


def _addmm_portable(input_tensor, mat1, mat2, *, beta, alpha):
    if input_tensor.ndim == 2:
        return torch.addmm(input_tensor, mat1, mat2, beta=beta, alpha=alpha)
    return torch.baddbmm(input_tensor, mat1, mat2, beta=beta, alpha=alpha)


def _normalize_spectral_fp16(x):
    # Normalize in FP32 before narrowing to protect small gradients.
    d = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True) * 1.05 + 1e-6
    return (x / d).half().contiguous()


def _equalize_lanes(x, lane, fp16):
    rows, cols = x.shape[-2:]
    red = -1 if rows >= cols else -2
    lp = x.float().square().mean(dim=red, keepdim=True)
    lane.lerp_(lp, 0.1)
    gain = lane.clamp_min(1e-10).rsqrt()
    lane_length = (rows, cols)[red]
    pre = (lp.sum((-2, -1), keepdim=True) * lane_length).sqrt()
    post = (
        (lp * lane_length * gain.square())
        .sum((-2, -1), keepdim=True)
        .sqrt()
        .clamp_min(1e-10)
    )
    scale = gain * pre / post
    if fp16:
        return x.float() * scale
    return (x * scale.bfloat16()).float()


def spectral_equalized_update(g, lane, spectral_precision="bf16"):
    rows, cols = g.shape[-2:]
    fp16 = spectral_precision == "fp16"
    if min(rows, cols) == 1:
        # A row or column has a single singular value, its Frobenius norm.
        # BF16 rounding near 1/1.05 can push it outside the polynomial's
        # stable interval. Evaluate the same polynomial on that scalar in FP32.
        x = g if fp16 else g.bfloat16().float()
        norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
        denominator = norm * 1.05 + 1e-6
        sigma = norm / denominator
        scale = torch.ones_like(sigma)
        for a, b, c in MAPS:
            square = sigma.square()
            factor = a + square * (b + c * square)
            sigma = sigma * factor
            scale = scale * factor
        x = (x / denominator) * scale
        if not fp16:
            x = x.bfloat16()
    else:
        transposed = rows > cols
        x = g.mT if transposed else g
        if fp16:
            x = _normalize_spectral_fp16(x)
            A = x @ x.mT
        else:
            x = x.bfloat16().contiguous()
            A = x @ x.mT
            d = (
                A.diagonal(dim1=-2, dim2=-1)
                .float()
                .sum(-1, keepdim=True)
                .unsqueeze(-1)
                .sqrt()
                * 1.05
                + 1e-6
            )
            x = (x.float() / d).bfloat16()
            A = (A.float() / d.square()).bfloat16()
        for k, (a, b, c) in enumerate(MAPS):
            if k:
                A = x @ x.mT
            B = _addmm_portable(A, A, A, beta=b, alpha=c)
            x = _addmm_portable(x, B, x, beta=a, alpha=1.0)
        if transposed:
            x = x.mT

    return _equalize_lanes(x, lane, fp16)


class Anvil2(torch.optim.Optimizer):
    """Strict matrix-only portable ANVIL II optimizer.

    Parameters must be two-dimensional FP32 tensors. Weights and optimizer state
    are FP32. Spectral maps default to BF16 and support FP16 after FP32
    normalization. The zero-based step is stored in the parameter group.
    """

    def __init__(
        self, params, *, total_steps, lr=3e-4, weight_decay=0.01,
        cautious_decay=False, spectral_precision="bf16",
    ):
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if lr <= 0:
            raise ValueError("lr must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        if spectral_precision not in ("bf16", "fp16"):
            raise ValueError("spectral_precision must be bf16 or fp16")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "cautious_decay": cautious_decay,
            "total_steps": int(total_steps),
            "step": 0,
            "spectral_precision": spectral_precision,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.ndim != 2:
                    raise ValueError("Anvil2 only accepts two-dimensional parameters")

    def _initialize_state(self, parameter):
        state = self.state[parameter]
        if state:
            return state
        rows, cols = parameter.shape
        lane_shape = (rows, 1) if rows >= cols else (1, cols)
        state["fast"] = torch.zeros_like(parameter, dtype=torch.float32)
        state["slow"] = torch.zeros_like(parameter, dtype=torch.float32)
        state["lane"] = torch.zeros(
            lane_shape, device=parameter.device, dtype=torch.float32
        )
        return state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            t = group["step"]
            lr = group["lr"]
            observe = getattr(self, "_direction_observer", None)
            shrink = lr * group["weight_decay"] * (lr / DECAY_REFERENCE_LR)
            momentum, fast_beta, blend_weight = schedule(t, group["total_steps"])
            spectral_precision = group.get("spectral_precision", "bf16")
            entries_by_shape = defaultdict(list)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.ndim != 2:
                    raise ValueError("Anvil2 gradients must be two-dimensional")
                state = self._initialize_state(parameter)
                entries_by_shape[tuple(parameter.shape)].append((parameter, state))

            adapter_step = getattr(self, "_adapter_step", None)
            if adapter_step is not None and adapter_step.group_adapters and all(
                len(entries_by_shape.get(shape, ())) == 1 for shape in adapter_step.shapes
            ):
                entries = [entries_by_shape[shape][0] for shape in adapter_step.shapes]
                if all(p.device == entries[0][0].device for p, _ in entries):
                    adapter_step.grouped(entries, fast_beta, momentum, blend_weight, lr, shrink,
                                         group.get("cautious_decay", False), observe)
                    for shape in adapter_step.shapes:
                        del entries_by_shape[shape]

            for shape, entries in entries_by_shape.items():
                rows, cols = shape
                if adapter_step is not None and len(entries) == 1 and shape in adapter_step.shapes:
                    parameter, state = entries[0]
                    adapter_step(parameter, state, fast_beta, momentum, blend_weight, lr, shrink,
                                 group.get("cautious_decay", False), observe)
                    continue
                grad = torch.stack(
                    [parameter.grad.detach().float() for parameter, _ in entries]
                )
                fast = torch.stack([state["fast"] for _, state in entries])
                slow = torch.stack([state["slow"] for _, state in entries])
                lane = torch.stack([state["lane"] for _, state in entries])

                fast.lerp_(grad, 1.0 - fast_beta)
                slow.lerp_(grad, 0.02)
                g = torch.lerp(
                    grad,
                    blend_weight * fast + (1.0 - blend_weight) * slow,
                    momentum,
                )
                update = spectral_equalized_update(g, lane, spectral_precision)

                weights = torch.stack([parameter.detach() for parameter, _ in entries])
                # The optimizer subtracts update. Match decay to that direction
                # before either term changes the weights; leave zero updates alone.
                if group.get("cautious_decay", False):
                    aligned = (update * weights) > 0
                else:
                    aligned = (slow * weights) >= 0
                if observe is not None:
                    for index, (parameter, _) in enumerate(entries):
                        observe(parameter, update[index], aligned[index], lr, shrink)
                weights.addcmul_(
                    weights,
                    aligned.to(weights.dtype),
                    value=-shrink,
                )
                weights.add_(
                    update,
                    alpha=-lr * 0.2 * math.sqrt(max(rows, cols)),
                )

                for index, (parameter, state) in enumerate(entries):
                    state["fast"].copy_(fast[index])
                    state["slow"].copy_(slow[index])
                    state["lane"].copy_(lane[index])
                    parameter.copy_(weights[index])

            group["step"] += 1
        return loss
