"""Matched, fixed-byte timing windows for the width-256 ANVIL loop on L40S."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from experiments.hnet.memorize import build_xy

from .bench_qkda_epoch import CONFIG, CONTEXT, N, OFFSET, SHA
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train import update_lr


BATCHES = (8, 16, 32, 64)
WINDOW_ROWS = 1024
PEAK_TFLOPS = 362.05
PHASES = ("forward_and_loss", "backward_and_zero_grad", "clip", "optimizer")


def run(out: Path) -> dict[str, object]:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise ValueError(f"Expected L40S, got {gpu}")
    with Path("data/enwik9").open("rb") as file:
        file.seek(OFFSET)
        raw = file.read(N)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected enwik9 slice")
    x, y = build_xy(raw, CONTEXT, torch.device("cuda"))
    ids = np.random.default_rng(42).permutation(len(y))
    order = torch.as_tensor(ids, device="cuda")
    full_rows = torch.as_tensor(ids[ids < N // CONTEXT], device="cuda")
    torch.manual_seed(42)
    config = dict(CONFIG, width=256, heads=4, mixer="attention", loop_middle=True)
    model = ByteTransformer(**config).cuda().train()
    horizon = 5 * math.ceil(len(y) / 16)
    optimizer = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
    group, = optimizer.param_groups
    forward = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)

    def step(rows: Tensor, events: list[torch.cuda.Event] | None = None) -> Tensor:
        group["lr"] = update_lr("cosine", group["step"] + 1, horizon)
        if events is not None:
            events[0].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(x[rows])
            loss = F.cross_entropy(logits.float().flatten(0, 1), y[rows].flatten(), ignore_index=-100)
        if events is not None:
            events[1].record()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if events is not None:
            events[2].record()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if events is not None:
            events[3].record()
        optimizer.step()
        if events is not None:
            events[4].record()
        return loss.detach()

    # All timing arms start from real identical weights and engaged ANVIL state.
    for rows in order[:514 * 16].split(16):
        step(rows)
    saved = [(p, p.detach().cpu(), {key: value.cpu() for key, value in optimizer.state[p].items()})
             for p in group["params"]]
    saved_step = group["step"]

    @torch.no_grad()
    def restore() -> None:
        for p, weight, state in saved:
            p.copy_(weight)
            for key, value in state.items():
                optimizer.state[p][key].copy_(value)
        group["step"] = saved_step

    for batch in BATCHES:
        restore()
        for rows in full_rows[:8 * batch].split(batch):
            step(rows)
        torch.cuda.synchronize()
        print(f"Compiled and warmed batch {batch}", flush=True)

    windows: dict[int, list[float]] = {b: [] for b in BATCHES}
    peaks: dict[int, int] = {b: 0 for b in BATCHES}
    # Balance timing position across sweeps, using identical input rows per window.
    orders = [(8, 16, 32, 64), (16, 64, 8, 32), (32, 8, 64, 16), (64, 32, 16, 8)]
    for i, batches in enumerate(orders):
        common_rows = full_rows[i * WINDOW_ROWS:(i + 1) * WINDOW_ROWS]
        for batch in batches:
            restore()
            chunks = common_rows.split(batch)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            for rows in chunks:
                loss = step(rows)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Nonfinite training loss")
            windows[batch].append(1000 * elapsed / len(chunks))
            peaks[batch] = max(peaks[batch], torch.cuda.max_memory_allocated())
        print(f"Finished timing window {i + 1}", flush=True)

    tokens_per_window = WINDOW_ROWS * CONTEXT
    flops_per_token = 6 * (6 * (12 * 256**2 + 256 * (CONTEXT + 1)) + 256 * 256)
    measurements = []
    for batch in BATCHES:
        restore()
        chunks = full_rows[:12 * batch].split(batch)
        marks = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in chunks]
        for row in marks:
            for event in row:
                event.record()
        torch.cuda.synchronize()
        for rows, row in zip(chunks, marks, strict=True):
            step(rows, row)
        torch.cuda.synchronize()
        phase_times = [[a.elapsed_time(b) for a, b in zip(row, row[1:])] for row in marks]
        phase_ms = dict(zip(PHASES, map(mean, zip(*phase_times)), strict=True))
        step_ms = median(windows[batch])
        bytes_per_s = batch * CONTEXT * 1000 / step_ms
        tflops = bytes_per_s * flops_per_token / 1e12
        measurements.append(dict(batch=batch, updates_per_window=WINDOW_ROWS // batch,
                                 ms_per_step_by_window=windows[batch], median_warm_step_ms=step_ms,
                                 bytes_per_s=bytes_per_s, model_tflops=tflops,
                                 model_mfu_pct=100 * tflops / PEAK_TFLOPS,
                                 peak_allocated_bytes=peaks[batch], phase_mean_ms=phase_ms))
    result = dict(gpu=gpu, torch=str(torch.__version__), config=config, application_order=[1, 2, 3, 2, 3, 4],
                  optimizer="anvil2-only", cautious_decay=True, lr_schedule="cosine", lr_horizon=horizon,
                  source_sha256=SHA, source_bytes=N, offset=OFFSET, seed=42, train_autocast="bf16",
                  restore_update=saved_step, batch16_updates_before_snapshot=saved_step,
                  matched_bytes_per_window=tokens_per_window, timing_order=orders,
                  phase_steps=12, model_flops_per_byte=flops_per_token, dense_bf16_peak_tflops=PEAK_TFLOPS,
                  measurements=measurements)
    (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(measurements, allow_nan=False), flush=True)
    return result
