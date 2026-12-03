"""Uninstrumented wall time, CUDA-event phase timings, and a separate one-step trace."""

import hashlib
import json
import math
import statistics
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from experiments.hnet.memorize import build_xy
from experiments.precision import train_autocast
from .model import ByteTransformer
from .optimizers import make_optimizer


PHASES = ("input", "forward_loss", "zero_grad", "backward", "clip", "anvil")


@torch.inference_mode()
def calibrate():
    def time_op(fn):
        for _ in range(5):
            fn()
        samples = []
        for _ in range(5):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(20):
                fn()
            b.record()
            b.synchronize()
            samples.append(a.elapsed_time(b) / 20)
        return statistics.median(samples)

    def tensor(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    u = tensor(64 * 1024 * 1024)
    v = torch.empty_like(u)
    copy_ms = time_op(lambda: v.copy_(u))
    copy_gbs = 2 * u.numel() * u.element_size() / (1e6 * copy_ms)
    del u, v
    result = []
    for m, k, n in [(16384, 256, 768), (16384, 256, 256), (16384, 256, 1024),
                    (16384, 1024, 256), (4096, 4096, 4096)]:
        x, w, dy = tensor(m, k), tensor(n, k), tensor(m, n)
        for name, a, b in [("forward", x, w.T), ("dx", dy, w), ("dw", dy.T, x)]:
            dest = torch.empty((a.shape[0], b.shape[1]), device="cuda", dtype=x.dtype)
            ms = time_op(lambda: torch.mm(a, b, out=dest))
            result.append(dict(m=m, k=k, n=n, op=name, ms=ms, tflops=2*m*n*k/(ms*1e9)))
    return dict(copy_gbs=copy_gbs, copy_ms=copy_ms, gemms=result)


def main(out, compiled=False):
    out.mkdir(parents=True, exist_ok=False)
    with Path("data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        data = f.read(10_000_000)
    sha = hashlib.sha256(data).hexdigest()
    if sha != "6193a971367fc3eb0c80cfc78a81b63ce80a7bf628e265a4e7d9ab4b2635fa5d":
        raise ValueError("Wrong corpus slice")
    x, y = build_xy(data, 1024, torch.device("cuda"))
    order = np.random.default_rng(42).permutation(len(data) // 1024)
    torch.manual_seed(42)
    model = ByteTransformer(position_encoding="rope").cuda().train()
    opt = make_optimizer(model, "anvil2-only", total_steps=math.ceil(len(y) / 16))
    amp = train_autocast(x.device, "bf16")
    forward = torch.compile(model, fullgraph=True, dynamic=False) if compiled else model

    def step(i, events=None, trace=False):
        def begin(j):
            if events is not None:
                events[j].record()
            return record_function("step/" + PHASES[j]) if trace else nullcontext()

        with begin(0):
            idx = torch.as_tensor(order[16*i:16*(i+1)], device=x.device)
        with begin(1), amp:
            logits = forward(x[idx])
            loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten(), ignore_index=-100)
        with begin(2):
            opt.zero_grad(set_to_none=True)
        with begin(3):
            loss.backward()
        with begin(4):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        with begin(5):
            opt.step()
        if events is not None:
            events[-1].record()
        return loss.detach()

    for i in range(12):
        step(i)
    torch.cuda.synchronize()
    windows = []
    for j in range(3):
        t = perf_counter()
        for k in range(10):
            step(12 + j*10 + k)
        torch.cuda.synchronize()
        windows.append((perf_counter() - t) * 100)

    marks = [[torch.cuda.Event(enable_timing=True) for _ in range(len(PHASES)+1)] for _ in range(30)]
    # Initialize lazy event handles before the timed window.
    for row in marks:
        for event in row:
            event.record()
    torch.cuda.synchronize()
    for k, row in enumerate(marks):
        last = step(42 + k, row)
    torch.cuda.synchronize()
    if not math.isfinite(last.item()):
        raise ValueError("nonfinite loss")
    durations = [[a.elapsed_time(b) for a,b in zip(row, row[1:])] for row in marks]
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), slice_sha256=sha,
                  model="rope", width=256, context=1024, batch=16, precision="bf16",
                  optimizer="anvil2-only", compiled=compiled, warmup_steps=12, wall_window_ms_per_step=windows,
                  wall_median_ms=statistics.median(windows), phases=PHASES, phase_step_ms=durations,
                  phase_mean_ms=dict(zip(PHASES,map(statistics.mean,zip(*durations)))))
    print(json.dumps(report["phase_mean_ms"]), flush=True)
    activities = [ProfilerActivity.CPU]
    if ProfilerActivity.CUDA in torch.profiler.supported_activities():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        step(72, trace=True)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "step.json.gz"))
    if compiled:
        report["calibration"] = calibrate()
    (out / "timings.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
