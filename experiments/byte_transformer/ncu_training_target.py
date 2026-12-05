"""One warm L40S training step inside a cudaProfilerStart/Stop range for NCU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.bench_qkda_epoch import BATCH, CONFIG, CONTEXT, N, OFFSET, SHA
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.byte_transformer.train import update_lr
from experiments.hnet.memorize import build_xy


def main(mark_step: bool) -> None:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu or BATCH != 16 or CONTEXT != 1024:
        raise ValueError("This probe expects an L40S and batch 16, context 1024")
    with Path("data/enwik9").open("rb") as source:
        source.seek(OFFSET)
        raw = source.read(N)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected training slice")

    torch.manual_seed(42)
    config = dict(CONFIG, width=256, heads=4, mixer="attention", loop_middle=True)
    model = ByteTransformer(**config).cuda().train()
    x, y = build_xy(raw, CONTEXT, torch.device("cuda"))
    ids = np.random.default_rng(42).permutation(len(y))
    batches = torch.as_tensor(ids, device="cuda").split(BATCH)
    horizon = len(batches) * 5
    opt = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
    forward = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)

    def step(update: int) -> torch.Tensor:
        group, = opt.param_groups
        group["lr"] = update_lr("cosine", update, horizon)
        indices = batches[update - 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = forward(x[indices])
            loss = F.cross_entropy(pred.float().flatten(0, 1), y[indices].flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach()

    for update in range(1, 491):
        step(update)
    torch.cuda.synchronize()
    windows = []
    for start in (491, 501, 511):
        begin = perf_counter()
        for update in range(start, start + 10):
            step(update)
        torch.cuda.synchronize()
        windows.append(100 * (perf_counter() - begin))
    print("NCU_BASELINE", json.dumps(dict(gpu=gpu, width=256, batch=BATCH, context=CONTEXT,
          seed=42, warmup_steps=520, wall_steps=[491, 520], ms_per_step_windows=windows,
          median_ms_per_step=median(windows), torch=str(torch.__version__))), flush=True)

    torch.cuda.synchronize()
    if mark_step:
        torch.cuda.profiler.start()
    try:
        loss = step(521)
        torch.cuda.synchronize()
    finally:
        if mark_step:
            torch.cuda.profiler.stop()
    if opt.param_groups[0]["step"] != 521 or not math.isfinite(loss.item()):
        raise RuntimeError("Target update did not complete correctly")
    print("NCU_TARGET_DONE", json.dumps(dict(first_profiled_step=521, last_profiled_step=521,
          profiled_updates=1, evaluated_loss_nats=loss.item(), optimizer_step=opt.param_groups[0]["step"],
          training_row_order_sha256=hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest())),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unprofiled", action="store_true")
    main(mark_step=not parser.parse_args().unprofiled)
