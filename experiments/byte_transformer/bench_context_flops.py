"""Matched steady-state training steps, not a convergence or archive benchmark."""

import gc
import hashlib
import math
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.predictors.conditional_trial import OFFSET, TRAIN_LEN, TRAIN_SHA, conditional_loss
from experiments.predictors.endpoint_trial import sequential_routes
from experiments.predictors.wiki_gate import transform

from .model import ByteTransformer
from .optimizers import make_optimizer


WARMUP, WINDOWS, STEPS = 10, 5, 20
CASES = ((1024, 16, 0), (2048, 8, 0), (2048, 16, 0), (2048, 32, 0),
         (2048, 8, 4), (2048, 16, 4), (2048, 32, 4))


def matmul_flops(context, batch, taps):
    # Multiply/add count as two. Forward + both backwards; triangular QK/AV.
    width, layers, heads = 256, 4, 4
    return 6 * batch * context * (layers * (12 * width**2 + width * (context+1)
                                    + 2 * width * heads * taps) + 256 * width)


def prepare():
    with Path("data/enwik9").open("rb") as f:
        f.seek(OFFSET)
        raw = f.read(TRAIN_LEN)
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("wrong corpus slice")
    stream = transform(raw[:65536])
    # Build the real 80% gate once on CPU before timing; reuse the same
    # 2048-target rows (including each predecessor) at both context lengths.
    routes = sequential_routes(stream)
    n = len(stream)//2048*2048
    def rows(x):
        return torch.from_numpy(x.astype(np.int64)).cuda().reshape(-1,2048)
    y = np.frombuffer(stream[:n],dtype=np.uint8)
    x = np.r_[np.uint8(0),y[:-1]]
    indices = np.random.default_rng(42).integers(0,n//2048,(WARMUP+STEPS*WINDOWS,32))
    return rows(x), rows(y), rows(routes[:n]), torch.tensor(indices,device="cuda")


def measure(context,batch,taps,inputs,initial):
    x,y,tags,order = inputs
    tokens = context*batch
    model = ByteTransformer(context=context, width=256, heads=4, layers=4,
                            position_encoding="rope",kv_taps=taps)
    missing,unexpected = model.load_state_dict(initial,strict=False)
    if unexpected or len(missing) != (16 if taps else 0):
        raise ValueError("unmatched common backbone")
    if taps:
        with torch.no_grad():
            for block in model.blocks:
                for mix in (block.k_mix,block.v_mix):
                    mix.gate.weight.zero_()
                    mix.static[0].fill_(2)
    model.cuda().train()
    forward = torch.compile(model,fullgraph=True,dynamic=False)
    opt = make_optimizer(model,"anvil2-only",total_steps=24440)
    for group in opt.param_groups:
        group["step"] = 600  # exercise the engaged optimizer used for most of the run

    def step(i):
        idx = order[i,:tokens//2048]
        bx,by,bt = (v[idx].reshape(-1,context) for v in (x,y,tags))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = forward(bx)
            loss = conditional_loss(logits.float(),by,bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        return loss.detach()

    torch.cuda.synchronize()
    cold = perf_counter()
    for i in range(WARMUP):
        step(i)
    torch.cuda.synchronize()
    startup = perf_counter()-cold
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for w in range(WINDOWS):
        t = perf_counter()
        for j in range(STEPS):
            loss = step(WARMUP+w*STEPS+j)
        torch.cuda.synchronize()
        timings.append((perf_counter()-t)/STEPS)
        if not math.isfinite(loss.item()):
            raise ValueError("nonfinite loss")
    s = statistics.median(timings)
    return dict(context=context,kv_taps=taps,batch=batch,tokens_per_step=tokens,
                compile_and_warmup_s=startup,window_ms_per_step=[1000*v for v in timings],
                median_ms_per_step=1000*s,tokens_per_s=tokens/s,
                analytical_matmul_flops_per_update=matmul_flops(context,batch,taps),
                effective_model_tflops=matmul_flops(context,batch,taps)/s/1e12,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def run():
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise RuntimeError(f"expected L40S, got {gpu}")
    inputs = prepare()
    torch.manual_seed(42)
    initial = ByteTransformer(layers=4,position_encoding="rope").state_dict()
    results = []
    print(f"Benchmark GPU: {gpu}; torch {torch.__version__}",flush=True)
    for context,batch,taps in CASES:
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Starting context={context} batch={batch} taps={taps}",flush=True)
        try:
            row = measure(context,batch,taps,inputs,initial)
        except torch.cuda.OutOfMemoryError:
            row = dict(context=context,batch=batch,kv_taps=taps,status="oom")
        results.append(row)
        print(row,flush=True)
    return dict(gpu=gpu,torch=str(torch.__version__),warmup_steps=WARMUP,
                timed_windows=WINDOWS,steps_per_window=STEPS,results=results,
                method="Compiled BF16 backbone, eager conditional loss + ANVIL, GPU-resident identical targets; "
                       "effective TFLOP/s = analytical model matmul FLOPs / measured synchronized time, not counters.")
