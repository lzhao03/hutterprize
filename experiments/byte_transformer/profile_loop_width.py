"""Warm-step L40S profile matching the 10 MB looped ANVIL width trial."""

import hashlib
import json
import math
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from experiments.hnet.memorize import build_xy
from .bench_qkda_epoch import BATCH, CONFIG, CONTEXT, N, OFFSET, SHA
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train import update_lr


PHASES = ("input_lr", "forward_loss", "zero_grad", "backward", "clip", "anvil")


def run(out: Path, width: int) -> dict[str, object]:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu or width not in (256, 384):
        raise ValueError("This profile compares widths 256 and 384 on L40S")
    with Path("data/enwik9").open("rb") as source:
        source.seek(OFFSET)
        data = source.read(N)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected 10 MB slice")

    config = dict(CONFIG, width=width, heads=width // 64, mixer="attention", loop_middle=True)
    torch.manual_seed(42)
    model = ByteTransformer(**config).cuda().train()
    x, y = build_xy(data, CONTEXT, torch.device("cuda"))
    ids = np.random.default_rng(42).permutation(len(y))
    batches = torch.as_tensor(ids, device="cuda").split(BATCH)
    horizon = 5 * len(batches)
    optimizer = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
    forward = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)

    def step(index: int, marks: list[torch.cuda.Event] | None = None, trace: bool = False) -> torch.Tensor:
        def begin(phase: int) -> AbstractContextManager:
            if marks is not None:
                marks[phase].record()
            return record_function("step/" + PHASES[phase]) if trace else nullcontext()

        with begin(0):
            lr = update_lr("cosine", index + 1, horizon)
            for group in optimizer.param_groups:
                group["lr"] = lr
            idx = batches[index]
        with begin(1), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(x[idx])
            loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten(), ignore_index=-100)
        with begin(2):
            optimizer.zero_grad(set_to_none=True)
        with begin(3):
            loss.backward()
        with begin(4):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with begin(5):
            optimizer.step()
        if marks is not None:
            marks[-1].record()
        return loss.detach()

    # Sections use successive batches and updates of the same trajectory.
    steps = iter(range(len(batches)))
    # Update 515 enables ANVIL's fast/slow momentum blend in this schedule.
    for _ in range(514):
        step(next(steps))
    torch.cuda.synchronize()
    wall_ms = []
    for _ in range(3):
        start = perf_counter()
        for _ in range(10):
            step(next(steps))
        torch.cuda.synchronize()
        wall_ms.append((perf_counter() - start) * 100)

    events = [[torch.cuda.Event(enable_timing=True) for _ in range(len(PHASES) + 1)] for _ in range(30)]
    for row in events:
        for event in row:
            event.record()
    torch.cuda.synchronize()
    for row in events:
        loss = step(next(steps), marks=row)
    torch.cuda.synchronize()
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Nonfinite training loss")
    durations = [[a.elapsed_time(b) for a, b in zip(row, row[1:])] for row in events]
    phase_ms = dict(zip(PHASES, map(mean, zip(*durations)), strict=True))
    result = dict(gpu=gpu, torch=str(torch.__version__), config=config, slice_sha256=SHA,
                  order_sha256=hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest(),
                  batch=BATCH, seed=42, lr_schedule="cosine", lr_schedule_horizon=horizon,
                  optimizer="anvil2-only", cautious_decay=True, compiled_full_batches=True,
                  train_autocast="bf16", warmup_steps=514, wall_steps=[515, 544], wall_steps_per_window=10,
                  wall_windows_ms_per_step=wall_ms, wall_median_ms=median(wall_ms),
                  wall_mean_ms=mean(wall_ms), phase_steps=[545, 574], phase_mean_ms=phase_ms,
                  phase_names=PHASES, phase_step_ms=durations, trace_steps=[575, 577])
    print(json.dumps({"width": width, "wall_ms": median(wall_ms), "phase_ms": phase_ms}), flush=True)
    (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=activities) as prof:
        for _ in range(3):
            index = next(steps)
            with record_function(f"train_step_{index + 1}"):
                step(index, trace=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "trace.json.gz"))
    return result
