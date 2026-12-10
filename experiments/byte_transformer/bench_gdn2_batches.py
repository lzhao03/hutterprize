"""Time short runs of the existing eager RoPE attention or GDN-2 step on CUDA."""

import gc
import hashlib
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.hnet.memorize import build_xy
from experiments.precision import train_autocast

from .model import ByteTransformer
from .optimizers import make_optimizer


CONTEXT = 1024
WARMUP = 8
WINDOWS = 3
STEPS = 10


def measure(
    batch, x, y, order, mixer, precision, width, compile_model=False, audit=None,
    *, anvil_spectral_precision="bf16",
):
    torch.manual_seed(42)
    model = ByteTransformer(width=width, heads=width // 64, position_encoding="rope", mixer=mixer).cuda().train()
    opt = make_optimizer(
        model, "anvil2-only", total_steps=math.ceil(len(y) / batch),
        anvil_spectral_precision=anvil_spectral_precision,
    )
    amp = train_autocast(torch.device("cuda"), precision)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    torch.cuda.synchronize()
    cold_start = perf_counter()
    forward = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False) if compile_model else model

    def step(i):
        idx = torch.as_tensor(order[i * batch : (i + 1) * batch], device=x.device)
        with amp:
            logits = forward(x[idx])
            ce = F.cross_entropy(
                logits.float().flatten(0, 1), y[idx].flatten(), ignore_index=-100
            )
        opt.zero_grad(set_to_none=True)
        scaler.scale(ce).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        scaler.step(opt)
        scaler.update()
        return ce.detach()

    first_loss = step(0)
    torch.cuda.synchronize()
    first_step_seconds = perf_counter() - cold_start
    for i in range(1, WARMUP):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for window in range(WINDOWS):
        start = perf_counter()
        for j in range(STEPS):
            loss = step(WARMUP + window * STEPS + j)
        torch.cuda.synchronize()
        seconds.append(perf_counter() - start)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"nonfinite loss at batch {batch}")

    elapsed = statistics.median(seconds) / STEPS
    result = dict(batch=batch, status="ok", parameters=sum(p.numel() for p in model.parameters()),
                compiled=compile_model, first_step_seconds=first_step_seconds,
                first_ce=float(first_loss), last_ce=float(loss),
                window_seconds=seconds, ms_per_step=1000 * elapsed,
                bytes_per_second=batch * CONTEXT / elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if audit is not None and batch == 16:
        audit(model, forward, x[order[:batch].tolist()], y[order[:batch].tolist()], amp)
    return result


def main(variant="rope-gdn2", precision="fp32", batches=(1, 4, 8, 16), width=256, compile_modes=(False,), audit=None):
    if width <= 0 or width % 64:
        raise ValueError("width must be a positive multiple of 64 (fixed head dimension)")
    mixers = {"rope": "attention", "rope-gdn2": "gdn2"}
    if variant not in mixers:
        raise ValueError(f"variant must be one of {tuple(mixers)}")
    train_autocast(torch.device("cuda"), precision)
    with Path("data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        data = f.read(10_000_000)
    digest = hashlib.sha256(data).hexdigest()
    if digest != "6193a971367fc3eb0c80cfc78a81b63ce80a7bf628e265a4e7d9ab4b2635fa5d":
        raise ValueError("Expected the final 10 MB of enwik9")
    x, y = build_xy(data, CONTEXT, torch.device("cuda"))
    # Exclude the partial final row so each timed update scores exactly batch*T bytes.
    order = np.random.default_rng(42).permutation(len(data) // CONTEXT)
    if not batches or any(b < 1 or b * (WARMUP + WINDOWS * STEPS) > len(order) for b in batches):
        raise ValueError("Each batch must fit all warmup and timed steps in the available rows")
    rows = []
    for batch, compiled in ((b, c) for b in batches for c in compile_modes):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = measure(batch, x, y, order, mixers[variant], precision, width, compiled, audit)
        except torch.cuda.OutOfMemoryError as error:
            row = dict(batch=batch, compiled=compiled, status="oom", detail=str(error))
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = dict(variant=variant, optimizer="anvil2-only", train_precision=precision, context=CONTEXT,
                  width=width, heads=width // 64, layers=6,
                  warmup=WARMUP, windows=WINDOWS, steps_per_window=STEPS, slice_sha256=digest,
                  gpu=torch.cuda.get_device_name(), gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                  torch_version=str(torch.__version__), results=rows)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
