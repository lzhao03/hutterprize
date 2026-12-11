"""ANVIL II with a running left Gram matrix of its blended momentum."""
from collections import defaultdict
from types import MethodType

import torch
import triton

from experiments.byte_transformer import fused_anvil_pilot as fused
from experiments.byte_transformer.anvil2 import _equalize_lanes, schedule, DECAY_REFERENCE_LR

BETA = 0.95
RIDGE = 1e-10


def direction(momentum, state, step):
    rows = momentum.shape[0]
    if "momentum_gram" not in state:
        state["momentum_gram"] = momentum.new_zeros(rows, rows)
    gram = state["momentum_gram"]
    gram.addmm_(momentum, momentum.T, beta=BETA, alpha=1-BETA)
    eigenvalues, basis = torch.linalg.eigh(gram)
    gain = (eigenvalues.clamp_min(0) / (1 - BETA**step) + RIDGE).rsqrt()
    return basis @ (gain[:, None] * (basis.T @ momentum))


@torch.no_grad()
def step(opt, closure=None):
    assert closure is None
    group, = opt.param_groups
    t = group["step"]
    momentum, fast_beta, blend = schedule(t, group["total_steps"])
    lr = group["lr"]
    shrink = lr * group["weight_decay"] * (lr / DECAY_REFERENCE_LR)
    shapes = defaultdict(list)
    for p in group["params"]:
        if p.grad is not None:
            shapes[p.shape].append(p)
    for (rows, cols), params in shapes.items():
        states = [opt._initialize_state(p) for p in params]
        fast, slow, lanes = [tuple(s[key] for s in states) for key in ("fast", "slow", "lane")]
        blended = params[0].new_empty(len(params), rows, cols)
        grid = (triton.cdiv(rows * cols, 256), len(params))
        fused._blend_kernel[grid](tuple(p.grad.contiguous() for p in params), fast, slow, blended,
                                  1-fast_beta, momentum, blend, 1-blend, rows*cols, 256,
                                  enable_fp_fusion=False)
        directions = torch.stack([direction(m, s, t+1) for m, s in zip(blended, states)])
        lane = torch.stack(lanes)
        directions = _equalize_lanes(directions, lane, True)
        batch = (tuple(params), lanes, lane, grid, (*params, *fast, *slow, *lanes))
        fused._apply_batch(batch, directions, shrink, lr)
    group["step"] += 1


def install(optimizer):
    optimizer.step = MethodType(torch.optim.Optimizer.profile_hook_step(step), optimizer)
