from collections import defaultdict
from types import MethodType

import torch
import triton

from experiments.byte_transformer import fused_anvil_pilot as fused
from experiments.byte_transformer.anvil2 import _equalize_lanes, schedule, DECAY_REFERENCE_LR

BETA = 0.95
RIDGE = 1e-10


from momentum_gram import direction
import json

apply_candidate = fused._apply_batch
TOLERANCE = 1e-5


def candidate(params, lane_states, packed_lane, grid, u, shrink, lr):
    weights = tuple(p.clone() for p in params)
    apply_candidate((weights, lane_states, packed_lane, grid, weights), u, shrink, lr)
    return torch.stack(weights)


def matrix_norm(x):
    return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True, dtype=torch.float64)


@torch.no_grad()
def step(opt, closure=None):
    assert closure is None
    group, = opt.param_groups
    t = group["step"]
    momentum, fast_beta, blend = schedule(t, group["total_steps"])
    lr = group["lr"]
    shrink = lr * group["weight_decay"] * (lr / DECAY_REFERENCE_LR)
    diagnostics, names = [], []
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
        for p, state in zip(params, states):
            if "reference_lane" not in state:
                state["reference_lane"] = torch.zeros_like(state["lane"])
        ref_lanes = tuple(state["reference_lane"] for state in states)
        packed_ref_lane = torch.stack(ref_lanes)
        batched = opt._batched_spectral
        if batched is not None and batched.supports(blended):
            reference, = batched([blended], [packed_ref_lane])
        else:
            reference = opt._fused_spectral_update(blended, packed_ref_lane, group["spectral_precision"])
        w = torch.stack(params)
        base_weights = candidate(params, ref_lanes, packed_ref_lane, grid, reference, shrink, lr)
        base = base_weights - w
        trial = candidate(params, lanes, lane, grid, directions, shrink, lr) - w
        target, nominal = matrix_norm(base), matrix_norm(trial)
        safe_target = target.clamp_min(1e-30)
        proposed = w + trial * (target / nominal.clamp_min(1e-30)).float()
        err = (matrix_norm(proposed-w) - target).abs() / safe_target
        fallback = (err > TOLERANCE) | ((nominal == 0) & (target != 0))
        actual_weights = torch.where(fallback, base_weights, proposed)
        torch._foreach_copy_(params, list(actual_weights.unbind()))
        actual = actual_weights - w
        error = (matrix_norm(actual) - target).abs() / safe_target
        cosine = (actual * base).sum((-2,-1), keepdim=True, dtype=torch.float64) / safe_target.square()
        diagnostics.append(torch.cat([target, nominal, error, cosine, fallback.double()],dim=-1).squeeze(1))
        names.extend(opt.matrix_names[id(p)] for p in params)
    values = torch.cat(diagnostics).cpu()
    assert torch.isfinite(values).all() and values[:,2].max() <= TOLERANCE
    with opt.metrics_path.open('a') as f:
        f.write(json.dumps(dict(step=t+1,matrices=dict(zip(names,values.tolist()))))+'\n')
    group["step"] += 1


def install(optimizer, output, model):
    optimizer.metrics_path = output / "norms.jsonl"
    optimizer.matrix_names = {id(p): n for n,p in model.named_parameters()}
    optimizer.step = MethodType(torch.optim.Optimizer.profile_hook_step(step), optimizer)
