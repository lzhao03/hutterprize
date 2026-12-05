"""Shared-gradient preflight for the three ANVIL feature adapter shapes."""

from collections.abc import Callable
from copy import deepcopy
from io import BytesIO
from itertools import product
from typing import Any
from unittest.mock import Mock

import torch
from torch import nn
from torch.optim import Optimizer

from .anvil2 import MAPS, schedule
from .train import update_lr

Factory = Callable[[nn.Module], Optimizer]
ADAPTERS = ("ppmd_gate", "match_length_emb", "match_byte_emb")
RTOL, ATOL = 2e-6, 1e-10


def _adapter_copy(model: nn.Module) -> nn.Module:
    clone = nn.Module()
    for name in ADAPTERS:
        clone.add_module(name, deepcopy(model.get_submodule(name)))
    return clone


def _gate_midpoint_distance(g: torch.Tensor) -> torch.Tensor:
    # Reproduce the reference rank-one polynomial up to its BF16 output cast.
    x = g.bfloat16().float()
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    denominator = norm * 1.05 + 1e-6
    sigma = norm / denominator
    scale = torch.ones_like(sigma)
    for a, b, c in MAPS:
        square = sigma.square()
        factor = a + square * (b + c * square)
        sigma = sigma * factor
        scale = scale * factor
    value = ((x / denominator) * scale).abs()
    _, exponent = torch.frexp(value)
    ulps = torch.ldexp(value, 8 - exponent)  # BF16 has eight significant binary digits.
    return (ulps.frac() - 0.5).abs().amin((-2, -1))


@torch.no_grad()
def _stress_gate(model: nn.Module, factories: tuple[Factory, Factory], real_norm: torch.Tensor) -> dict[str, Any]:
    steps, start = 512, 257
    horizon = start + steps
    gates = [deepcopy(model.get_submodule("ppmd_gate")) for _ in factories]
    opts = [factory(gate) for factory, gate in zip(factories, gates, strict=True)]
    p, q = [gate.weight for gate in gates]
    raw = model.get_parameter("ppmd_gate.weight").grad
    base = raw * (1. / (real_norm + 1e-6)).clamp(max=1.)
    rms = base.square().mean().sqrt().clamp_min(1e-8)
    generator = torch.Generator(device=p.device).manual_seed(1977)
    # Generate independent candidate directions around each measured gradient.
    draws = torch.randn((steps, 8, *p.shape), device=p.device, generator=generator)
    draws = (draws * rms + 0.5 * base)
    draws[::2].neg_()
    for offset, multiplier in enumerate((1., 0.3, 3., 0.03, 1e-4, 10., 0.1)):
        draws[offset::7].mul_(multiplier)
    draws[1::4, :, :, ::4] = 0
    draws[2::4, :, :, ::2] = 0
    draws[3::4, :, :, 1::2] = 0
    draws[3::4, :, :, 2::4] = 0
    draws[3::4, :, :, 4::8] = 0
    draws[13::23] = base
    draws[12::31].zero_()
    draws.div_(torch.linalg.vector_norm(draws, dim=(-2, -1), keepdim=True).clamp_min(1.))
    fields = ("weight", "fast", "slow", "lane")
    history = p.new_empty((steps, 2, len(fields), *p.shape))
    distances = []
    for i, candidates in enumerate(draws):
        t = start + i
        grad = candidates[0]
        if i % 8 == 0:
            momentum, beta, blend = schedule(t, horizon)
            state = opts[0].state[p]
            fast, slow = ((state["fast"], state["slow"]) if state else
                          (torch.zeros_like(p), torch.zeros_like(p)))
            mixed = blend * fast.lerp(candidates, 1. - beta) + (1. - blend) * slow.lerp(candidates, 0.02)
            distance = _gate_midpoint_distance(torch.lerp(candidates, mixed, momentum))
            grad = candidates.index_select(0, distance.argmin().reshape(1))[0]
            distances.append(distance.min())
        p.grad = q.grad = grad
        lr = update_lr("exp", t + 1, horizon)
        for arm, (opt, weight) in enumerate(zip(opts, (p, q), strict=True)):
            for group in opt.param_groups:
                group.update(step=t, lr=lr, total_steps=horizon)
            opt.step()
            state = opt.state[weight]
            torch.stack((weight, state["fast"], state["slow"], state["lane"]), out=history[i, arm])
    eager, candidate = history.unbind(1)
    diff = (eager - candidate).abs()
    bits = (eager.view(torch.int32) != candidate.view(torch.int32)).any((-2, -1))
    outside = (~(diff <= ATOL + RTOL * eager.abs())).any((-2, -1))
    ts = torch.arange(steps, device=p.device)[:, None]
    first = torch.where(bits, ts, steps).amin(0).tolist()
    first_out = torch.where(outside, ts, steps).amin(0).tolist()
    max_abs = torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf")).amax((0, 2, 3)).tolist()
    distance = torch.stack(distances)
    return dict(scope="gate_alone", steps=steps, start_step=start, last_step=horizon - 1, lr_first=update_lr("exp", start + 1, horizon),
                lr_last=update_lr("exp", horizon, horizon), real_clipped_rms=float(base.square().mean().sqrt()),
                midpoint_probes=len(distances), within_1_over_1024_ulp=int((distance <= 1 / 1024).sum()),
                closest_midpoint_ulps=float(distance.min()), exact=all(t == steps for t in first),
                passed=all(t == steps for t in first_out),
                per_field={f: dict(max_abs=d, first_bit_difference=None if t == steps else start + t,
                                   first_outside_tolerance=None if bad == steps else start + bad)
                           for f, d, t, bad in zip(fields, max_abs, first, first_out, strict=True)})


@torch.no_grad()
def _stress_group(model: nn.Module, factories: tuple[Factory, Factory], real_norm: torch.Tensor,
                  horizon: int) -> dict[str, Any]:
    arms = [_adapter_copy(model) for _ in factories]
    opts = [factory(arm) for factory, arm in zip(factories, arms, strict=True)]
    params = [dict(arm.named_parameters()) for arm in arms]
    backend = getattr(opts[1], "_adapter_step", None)
    grouped_call = Mock(wraps=backend.grouped) if backend is not None else Mock()
    if backend is not None:
        backend.grouped = grouped_call
    device = real_norm.device
    clip = (1. / (real_norm + 1e-6)).clamp(max=1.)
    actual = {name: model.get_parameter(name).grad * clip for name in params[0]}
    rms = {name: g.square().mean().sqrt().clamp_min(1e-8) for name, g in actual.items()}
    generator = torch.Generator(device=device).manual_seed(6621)
    missing = "match_length_emb.weight"
    start, reload_step, absent_step = 500, 516, 523
    keys = list(product(actual, ("weight", "fast", "slow", "lane")))
    per_step, skip_checks = [], []
    reloaded = counters_ok = True
    for t in range(start, start + 32):
        if t == reload_step:
            for opt, arm in zip(opts, params, strict=True):
                old_state = [opt.state[p]["lane"] for p in arm.values()]
                with BytesIO() as checkpoint:
                    torch.save(opt.state_dict(), checkpoint)
                    checkpoint.seek(0)
                    opt.load_state_dict(torch.load(checkpoint, weights_only=True))
                reloaded &= all(old.data_ptr() != opt.state[p]["lane"].data_ptr() and
                                torch.equal(old, opt.state[p]["lane"])
                                for old, p in zip(old_state, arm.values(), strict=True))
        for name, base in actual.items():
            g = base
            if t % 4:
                noise = torch.randn(base.shape, device=device, generator=generator)
                g = base * (-1 if t % 2 else 1) + noise * rms[name] * (0.3 if t % 3 else 3.)
                g[:, t % 4::4] = 0
            params[0][name].grad = params[1][name].grad = None if (name == missing and t == absent_step) else g
        before = []
        if t == absent_step:
            for opt, arm in zip(opts, params, strict=True):
                p = arm[missing]
                before.append([v.clone() for v in (p, *opt.state[p].values())])
        for opt in opts:
            for group in opt.param_groups:
                if t == start:
                    group["step"] = t
                counters_ok &= group["step"] == t
                group["lr"] = update_lr("exp", t + 1, horizon)
            opt.step()
            counters_ok &= all(group["step"] == t + 1 for group in opt.param_groups)
        for original, opt, arm in zip(before, opts, params):
            p = arm[missing]
            skip_checks.extend(torch.equal(a, b) for a, b in zip(original, (p, *opt.state[p].values()), strict=True))
        stats = []
        for name, field in keys:
            p, q = (arm[name] for arm in params)
            a, b = ((p, q) if field == "weight" else (opts[0].state[p][field], opts[1].state[q][field]))
            delta = (a - b).abs()
            stats.append(torch.stack((torch.nan_to_num(delta, nan=float("inf"), posinf=float("inf")).max(),
                                      (a.view(torch.int32) != b.view(torch.int32)).any(),
                                      (~(delta <= ATOL + RTOL * a.abs())).any())))
        per_step.append(torch.stack(stats))
    errors, bits, outside = torch.stack(per_step).unbind(-1)
    ts = torch.arange(start, start + 32, device=device)[:, None]
    first = torch.where(bits.bool(), ts, start + 32).amin(0).tolist()
    first_out = torch.where(outside.bool(), ts, start + 32).amin(0).tolist()
    unchanged = bool(skip_checks) and all(skip_checks)
    integrity = reloaded and unchanged and counters_ok and grouped_call.call_count == 31
    return dict(scope="all_three_adapters", steps=32, all_grads_present_steps=31, absent_step=absent_step,
                grouped_dispatches=grouped_call.call_count,
                absent_parameter=missing, absent_weight_and_state_unchanged=unchanged, reload_before=reload_step,
                reload_replaced_lane_storage=reloaded, counters_ok=counters_ok,
                passed=integrity and all(t == start + 32 for t in first_out),
                exact=integrity and all(t == start + 32 for t in first),
                per_field={f"{name}/{field}": dict(max_abs=d, first_bit_difference=None if t == start + 32 else t,
                                                   first_outside_tolerance=None if bad == start + 32 else bad)
                           for (name, field), d, t, bad in zip(keys, errors.amax(0).tolist(), first, first_out, strict=True)})


@torch.no_grad()
def _check_gates(model: nn.Module, factories: tuple[Factory, Factory]) -> dict[str, Any]:
    # Comparing zero and amplified decay makes even a one-coordinate gate error
    # observable in the final FP32 weights. The gate itself is independent of wd.
    masks = []
    for factory in factories:
        outputs = []
        for decay in (0., 0.5):
            clone = _adapter_copy(model)
            opt = factory(clone)
            for group in opt.param_groups:
                group.update(step=514, lr=3e-4, weight_decay=decay)
            generator = torch.Generator(device=next(clone.parameters()).device).manual_seed(71)
            for p in clone.parameters():
                i = torch.arange(p.numel(), device=p.device).reshape_as(p)
                p.copy_(2 * (i % 2) - 1)
                p.grad = torch.randn(p.shape, device=p.device, generator=generator)
                p.grad[:, ::8] = 0
            opt.step()
            outputs.append([p.detach().clone() for p in clone.parameters()])
        masks.append([(plain - decayed).abs() > 7.5e-5
                      for plain, decayed in zip(*outputs, strict=True)])
    return {name: {"aligned": int(a.sum()), "elements": a.numel(),
                   "mismatches": int((a != b).sum())}
            for name, a, b in zip(ADAPTERS, *masks, strict=True)}


@torch.no_grad()
def validate_adapter_anvil(model: nn.Module, make_eager: Factory, make_candidate: Factory,
                           *, total_steps: int | None = None, group_adapters: bool = False) -> dict[str, Any]:
    """Call after a real backward, before clipping. The caller's model stays untouched."""
    factories = (make_eager, make_candidate)
    arms = [_adapter_copy(model) for _ in factories]
    opts = [factory(arm) for factory, arm in zip(factories, arms, strict=True)]
    actual = {name: model.get_parameter(name).grad for name, _ in arms[0].named_parameters()}
    if any(g is None for g in actual.values()):
        raise ValueError("All three adapter gradients are required from a real backward pass")
    real_norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
    horizon = total_steps or int(opts[0].param_groups[0]["total_steps"])
    if horizon <= 516 or (group_adapters and horizon < 532):
        raise ValueError("ANVIL horizon is too short for the requested preflight schedule probes")
    for opt in opts:
        if not all(g.get("cautious_decay") for g in opt.param_groups):
            raise ValueError("Expected cautious decay for the adapter preflight")
    device = next(arms[0].parameters()).device
    generator = torch.Generator(device=device).manual_seed(68)
    signed = {name: torch.randn(p.shape, device=device, generator=generator)
              for name, p in arms[0].named_parameters()}
    keys = list(product(actual, ("weight", "fast", "slow", "lane")))
    cases = ((0, "zero"), (1, "tiny"), (2, "real"), (513, "signed"),
             (514, "opposite"), (515, "real"), (horizon - 2, "cooldown"),
             (horizon - 1, "real"))
    rows = []
    exact = passed = True
    peak = {name: {} for name in actual}
    for t, case in cases:
        lr = update_lr("exp", t + 1, horizon)
        clip_norms = []
        for arm, opt in zip(arms, opts, strict=True):
            for group in opt.param_groups:
                group.update(step=t, lr=lr, total_steps=horizon)
            for name, p in arm.named_parameters():
                if case == "real":
                    p.grad = actual[name].clone()
                else:
                    scale = {"zero": 0., "tiny": 1e-11, "signed": 1.,
                             "opposite": -1., "cooldown": 0.1}[case]
                    p.grad = signed[name] * scale
                    p.grad[:, ::8] = 0
            if case == "real":
                # Preserve the full transformer's global clipping scale for this subset.
                torch.nn.utils.clip_grads_with_norm_(arm.parameters(), 1., real_norm)
                clip_norms.append(real_norm)
            else:
                clip_norms.append(torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.))
        clip_equal = (torch.equal(*clip_norms) and
                      all(torch.equal(a.grad, b.grad) for a, b in zip(
                          arms[0].parameters(), arms[1].parameters(), strict=True)))
        for opt in opts:
            opt.step()
        differences, acceptable = [], []
        for name, field in keys:
            p, q = (arm.get_parameter(name) for arm in arms)
            a, b = ((p, q) if field == "weight" else (opts[0].state[p][field], opts[1].state[q][field]))
            diff = (a - b).abs()
            differences.append(torch.nan_to_num(diff, nan=float("inf"), posinf=float("inf")).max())
            acceptable.append((diff <= ATOL + RTOL * a.abs()).all())
        maxima = torch.stack(differences).tolist()
        within = torch.stack(acceptable).tolist()
        for (name, field), error in zip(keys, maxima, strict=True):
            peak[name][field] = max(peak[name].get(field, 0.), error)
        failures = [f"{name}/{field}" for (name, field), ok in zip(keys, within, strict=True) if not ok]
        counters_equal = all(g["step"] == t + 1 for opt in opts for g in opt.param_groups)
        rows.append(dict(step=t, case=case, lr=lr, preclip_norm=float(clip_norms[0]),
                         clipped_grads_equal=clip_equal, counters_equal=counters_equal,
                         max_abs=max(maxima), exact=all(err == 0 for err in maxima),
                         outside_tolerance=failures))
        passed &= clip_equal and counters_equal and not failures
        exact &= clip_equal and counters_equal and all(err == 0 for err in maxima)
    gates = _check_gates(model, factories)
    gates_ok = all(0 < g["aligned"] < g["elements"] and not g["mismatches"] for g in gates.values())
    stress = _stress_gate(model, factories, real_norm)
    grouped = _stress_group(model, factories, real_norm, horizon) if group_adapters else None
    return dict(passed=bool(passed and gates_ok and stress["passed"] and (grouped is None or grouped["passed"])),
                exact=bool(exact and gates_ok and stress["exact"] and (grouped is None or grouped["exact"])),
                rtol=RTOL, atol=ATOL, per_adapter_max_abs=peak, steps=rows, cautious_decay_gates=gates,
                rank_one_stress=stress, grouped_stress=grouped)
