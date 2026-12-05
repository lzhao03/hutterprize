"""Paired end-to-end and identical-gradient ANVIL fusion pilot on one L40S."""

import copy
import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.profiler import ProfilerActivity, profile

from experiments.hnet.memorize import build_xy
from .bench_qkda_epoch import BATCH, CONFIG, CONTEXT, N, OFFSET, SHA
from .fused_anvil_pilot import enable_fused_anvil
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train import update_lr


@dataclass
class Arm:
    model: ByteTransformer
    forward: Callable[[Tensor], Tensor]
    optimizer: torch.optim.Optimizer


def errors(expected: list[Tensor], actual: list[Tensor]) -> dict[str, float | bool]:
    ref = torch.cat([v.flatten() for v in expected]).double()
    value = torch.cat([v.flatten() for v in actual]).double()
    diff = value - ref
    return dict(
        bitwise_equal=torch.equal(value, ref),
        relative_l2=(diff.norm() / ref.norm().clamp_min(1e-30)).item(),
        max_abs=diff.abs().max().item(),
    )


def run(out: Path) -> dict[str, object]:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise ValueError("Expected L40S")
    with Path("data/enwik9").open("rb") as source:
        source.seek(OFFSET)
        data = source.read(N)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected enwik9 training slice")
    torch.manual_seed(42)
    config = dict(CONFIG, width=256, heads=4, mixer="attention", loop_middle=True)
    x, y = build_xy(data, CONTEXT, torch.device("cuda"))
    order = np.random.default_rng(42).permutation(len(y))
    batches = torch.as_tensor(order, device="cuda").split(BATCH)
    horizon = len(batches) * 5
    model = ByteTransformer(**config).cuda().train()

    def arm(network: ByteTransformer) -> Arm:
        optimizer = make_optimizer(
            network, "anvil2-only", total_steps=horizon, cautious_decay=True
        )
        return Arm(
            network,
            torch.compile(network, backend="inductor", fullgraph=True, dynamic=False),
            optimizer,
        )

    base, fused = arm(model), arm(copy.deepcopy(model))
    enable_fused_anvil(fused.optimizer)
    arms = {"eager": base, "fused": fused}

    def same_state() -> None:
        fused.model.load_state_dict(base.model.state_dict())
        fused.optimizer.load_state_dict(copy.deepcopy(base.optimizer.state_dict()))

    def backward(a: Arm, step: int) -> Tensor:
        a.optimizer.param_groups[0]["lr"] = update_lr("cosine", step, horizon)
        idx = batches[step - 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = a.forward(x[idx])
            loss = F.cross_entropy(
                logits.float().flatten(0, 1), y[idx].flatten(), ignore_index=-100
            )
        a.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(a.model.parameters(), 1.0)
        return loss.detach()

    def checked_update(step: int) -> dict[str, object]:
        same_state()
        loss = backward(base, step)
        fused.optimizer.param_groups[0]["lr"] = base.optimizer.param_groups[0]["lr"]
        p0, p1 = [a.optimizer.param_groups[0]["params"] for a in (base, fused)]
        before = [p.detach().clone() for p in p0]
        for p, q in zip(p0, p1, strict=True):
            q.grad = p.grad.detach().clone()
        base.optimizer.step()
        fused.optimizer.step()
        with torch.no_grad():
            delta = errors(
                [p - v for p, v in zip(p0, before, strict=True)],
                [p - v for p, v in zip(p1, before, strict=True)],
            )
            states = {
                key: errors(
                    [base.optimizer.state[p][key] for p in p0],
                    [fused.optimizer.state[p][key] for p in p1],
                )
                for key in ("fast", "slow", "lane")
            }
        return dict(step=step, loss=loss.item(), delta=delta, state=states)

    checks = []
    for step in range(1, 516):
        if step in (1, 240, 515):
            checks.append(checked_update(step))
            print("Checked optimizer step", step, checks[-1], flush=True)
        else:
            backward(base, step)
            base.optimizer.step()
    # Warm the candidate's forward/backward instance and both optimizer paths before timing.
    same_state()
    for a in (base, fused):
        for step in range(516, 521):
            backward(a, step)
            a.optimizer.step()
    torch.cuda.synchronize()

    windows = 6
    steps_per_window = 10
    wall_ms: dict[str, list[float]] = {name: [] for name in arms}
    opt_ms: dict[str, list[float]] = {name: [] for name in arms}
    for window in range(windows):
        same_state()
        first = 521 + steps_per_window * window
        order_names = ("eager", "fused") if window % 2 == 0 else ("fused", "eager")
        for name in order_names:
            a = arms[name]
            torch.cuda.synchronize()
            start = perf_counter()
            for step in range(first, first + steps_per_window):
                loss = backward(a, step)
                a.optimizer.step()
            torch.cuda.synchronize()
            wall_ms[name].append(1000 * (perf_counter() - start) / steps_per_window)
            if not math.isfinite(loss.item()):
                raise ValueError(f"Nonfinite loss in {name}")
    # CUDA events are a separate measurement so uninstrumented wall steps stay comparable.
    for window in range(4):
        same_state()
        for name in ("eager", "fused") if window % 2 == 0 else ("fused", "eager"):
            a = arms[name]
            marks = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(4)
            ]
            for begin, end in marks:
                begin.record()
                end.record()
            torch.cuda.synchronize()
            for i, (begin, end) in enumerate(marks):
                backward(a, 581 + 4 * window + i)
                begin.record()
                a.optimizer.step()
                end.record()
            torch.cuda.synchronize()
            opt_ms[name].extend(begin.elapsed_time(end) for begin, end in marks)
    checks.append(checked_update(597))
    kernel_counts = {}
    for name, a in arms.items():
        backward(a, 598)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            a.optimizer.step()
            torch.cuda.synchronize()
        names = Counter(
            e.name
            for e in trace.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        )
        kernel_counts[name] = dict(
            gpu_events=sum(names.values()), event_names=dict(names)
        )
    result = dict(
        gpu=gpu,
        torch=str(torch.__version__),
        config=config,
        seed=42,
        batch=BATCH,
        sha256=SHA,
        order_sha256=hashlib.sha256(
            order.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        cautious_decay=True,
        lr_schedule="cosine",
        lr_schedule_horizon=horizon,
        checks=checks,
        step_window=[521, 580],
        paired_window_steps=steps_per_window,
        optimizer_event_window=[581, 596],
        wall_windows_ms=wall_ms,
        median_wall_ms={k: median(v) for k, v in wall_ms.items()},
        mean_wall_ms={k: mean(v) for k, v in wall_ms.items()},
        optimizer_ms=opt_ms,
        mean_optimizer_ms={k: mean(v) for k, v in opt_ms.items()},
        optimizer_kernel_counts=kernel_counts,
    )
    (out / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({k: result[k] for k in ("median_wall_ms", "mean_optimizer_ms")}),
        flush=True,
    )
    return result
