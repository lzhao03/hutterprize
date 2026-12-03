"""Paired compiled full-step benchmark for the two PyTorch GELU formulas."""

import gc
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from experiments.hnet.memorize import build_xy
from experiments.precision import train_autocast
from .model import ByteTransformer
from .optimizers import make_optimizer


def run():
    with Path("data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        data = f.read(10_000_000)
    sha = hashlib.sha256(data).hexdigest()
    assert sha == "6193a971367fc3eb0c80cfc78a81b63ce80a7bf628e265a4e7d9ab4b2635fa5d"
    x, y = build_xy(data, 1024, torch.device("cuda"))
    order = np.random.default_rng(42).permutation(len(data) // 1024)
    batch, warmup, windows, steps = 16, 12, 8, 10

    def arm(formula):
        torch.manual_seed(42)
        model = ByteTransformer(position_encoding="rope").cuda().train()
        for block in model.blocks:
            block.ff[1] = torch.nn.GELU(approximate=formula)
        opt = make_optimizer(model, "anvil2-only", total_steps=math.ceil(len(y) / batch))
        amp = train_autocast(x.device, "bf16")
        # Compile only model computation; CE, gradient clipping and ANVIL are eager.
        forward = torch.compile(model, fullgraph=True, dynamic=False)

        def step(i):
            idx = torch.as_tensor(order[i*batch:(i+1)*batch], device=x.device)
            with amp:
                logits = forward(x[idx])
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            return loss.detach()
        return model, step

    arms = {k: arm(k) for k in ("none", "tanh")}
    assert all(torch.equal(a, b) for a, b in zip(arms["none"][0].parameters(), arms["tanh"][0].parameters()))
    for _, step in arms.values():
        for i in range(warmup):
            step(i)
    torch.cuda.synchronize()
    rows = {k: {"ms_windows": []} for k in arms}
    for w in range(windows):
        for k in (list(arms) if w % 2 == 0 else list(reversed(arms))):
            start = perf_counter()
            for j in range(steps):
                loss = arms[k][1](warmup + w*steps + j)
            torch.cuda.synchronize()
            rows[k]["ms_windows"].append((perf_counter() - start)*1000/steps)
            assert math.isfinite(float(loss))

    for k, (model, step) in arms.items():
        row = rows[k]
        row["median_ms"] = statistics.median(row["ms_windows"])
        row["bytes_per_s"] = batch*1024*1000/row["median_ms"]
        # The end of the permutation is disjoint from all training batches in this test.
        with torch.inference_mode():
            ce = 0.0
            for ids in np.array_split(order[-64:], 16):
                idx = torch.as_tensor(ids, device=x.device)
                ce += F.cross_entropy(model(x[idx]).flatten(0, 1), y[idx].flatten(), reduction="sum").item()
            row["probe_bpb"] = ce / (64*1024*math.log(2))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for j in range(3):
                step(warmup + windows*steps + j)
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "steps.json"
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
        kernels = {}
        for e in events:
            if e.get("cat") == "kernel" and any(p in e["name"].lower() for p in ("gelu", "tanh", "erf")):
                item = kernels.setdefault(e["name"], [0, 0.0])
                item[0] += 1
                item[1] += e["dur"] / 1000
        row["activation_kernels_calls_and_ms_over_three_steps"] = kernels
        print(k, json.dumps(row), flush=True)
        del prof, events
        gc.collect()
    return dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__), slice_sha256=sha,
                variant="rope", width=256, context=1024, batch=batch, precision="bf16", optimizer="anvil2-only",
                warmup=warmup, windows=windows, steps_per_window=steps, probe_bytes=65536, results=rows)
