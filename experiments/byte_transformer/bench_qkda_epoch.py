"""Matched L40S experiments for the KDA hybrid and shared quadratic loop."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.hnet.memorize import build_xy
from .block_shampoo import RootSolver
from .model import ByteTransformer, fla_kda
from .optimizers import make_optimizer, optimizer_details, optimizer_group_counts
from .tensor_stats import TrainingTensorStats
from .train import update_lr
from .window_gradient_probe import WindowGradientProbe


OFFSET, N, CONTEXT, BATCH = 990_000_000, 10_000_000, 1024, 16
SHA = "6193a971367fc3eb0c80cfc78a81b63ce80a7bf628e265a4e7d9ab4b2635fa5d"
LARGE_N = 100_000_000
LARGE_SHA = "e11a1da1dfae17d4567e35dfd3de0ff482e12a27be2d8b766b9a04326831ebc5"
PRECEDING_OFFSET = OFFSET + N - LARGE_N - N
PRECEDING_SHA = "01a34332af39608174cd4b3c83e8e5dec6f7f0a887a1690d2181ad605efffe5e"
CONFIG = dict(context=CONTEXT, width=256, heads=4, layers=4, position_encoding="rope", mixer="qkda")
LOOP10_RUN = "attn-loop10-kda20-v1-loop-quadratic"
LOOP10_SHA = "62591c05aadfa2677ef31fff8ff426e0e1a3befea4c9d3628552c78e21676369"


def clock():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def full_bpb(
    model: ByteTransformer, x: torch.Tensor, y: torch.Tensor,
    byte_count: int = N, batch_rows: int = 4,
) -> float:
    model.eval()
    nats = torch.zeros((), dtype=torch.float64, device=x.device)
    for bx, by in zip(x.split(batch_rows), y.split(batch_rows), strict=True):
        nats += F.cross_entropy(model(bx).flatten(0, 1), by.flatten(),
                                ignore_index=-100, reduction="sum").double()
    return nats.item() / (byte_count * math.log(2))


def verify_fla():
    """Fail closed unless FLA matches the delta rule and its five input gradients."""
    if version("fla-core") != "0.4.2":
        raise RuntimeError("expected fla-core==0.4.2")
    gen = torch.Generator(device="cuda").manual_seed(123)
    shape = (2, 4, 131, 64)  # crosses two FLA chunk boundaries
    def rand():
        return torch.randn(shape, device="cuda", generator=gen)
    data = (F.normalize(rand(), dim=-1).bfloat16(), F.normalize(rand(), dim=-1).bfloat16(),
            rand().bfloat16(), -0.5 * (rand()-2).sigmoid(),
            rand()[..., :1].contiguous().sigmoid().bfloat16())
    actual = [x.detach().requires_grad_() for x in data]
    ref = [x.detach().float().requires_grad_() for x in data]
    y = fla_kda(*actual)
    q, k, v, g, beta = ref
    state = q.new_zeros(shape[0], shape[1], shape[3], shape[3])
    reads = []
    for i in range(shape[2]):
        key = k[:, :, i]
        state = g[:, :, i].exp().unsqueeze(-1) * state
        error = v[:, :, i] - (key.unsqueeze(-1) * state).sum(-2)
        state = state + (key * beta[:, :, i]).unsqueeze(-1) * error.unsqueeze(-2)
        reads.append((q[:, :, i].unsqueeze(-1) * state).sum(-2) / math.sqrt(shape[-1]))
    ref_y = torch.stack(reads, 2)
    probe = rand().bfloat16()
    grads = torch.autograd.grad(y, actual, probe)
    ref_grads = torch.autograd.grad(ref_y, ref, probe.float())
    checks = {}
    for key, a, b in zip(("output", "dq", "dk", "dv", "dg", "dbeta"),
                         (y, *grads), (ref_y, *ref_grads), strict=True):
        a, b = a.detach().float().flatten(), b.detach().flatten()
        error = ((a-b).norm() / b.norm().clamp_min(1e-8)).item()
        cosine = F.cosine_similarity(a, b, dim=0).item()
        checks[key] = {"relative_l2": error, "cosine": cosine}
        if not (error < .06 and cosine > .995):
            raise RuntimeError(f"FLA/reference disagreement on {key}: {checks[key]}")
    return dict(package="fla-core", version=version("fla-core"), shape=shape, checks=checks)


def restore_loop10(parent, config, model, opt, rng):
    manifest = json.loads((parent/"summary.json").read_text())
    if (manifest["checkpoint_sha256"] != LOOP10_SHA or manifest["config"] != config
            or manifest["sha256"] != SHA or manifest["arm"] != "loop-quadratic"
            or manifest["epochs"] != 10 or manifest["steps"] != 6110 or manifest["lr_schedule_horizon"] != 24440
            or hashlib.sha256((parent/"trained.pt").read_bytes()).hexdigest() != LOOP10_SHA):
        raise ValueError("wrong epoch-10 source checkpoint or configuration")
    ck = torch.load(parent/"trained.pt", map_location="cpu", weights_only=True)
    saved = torch.load(parent/"optimizer.pt", map_location="cpu", weights_only=True)
    group, = saved["optimizer_state_dict"]["param_groups"]
    if (ck["config"] != config or saved["checkpoint_sha256"] != LOOP10_SHA or
            (saved["epoch"], saved["step"], group["step"], group["total_steps"], saved["lr_schedule_horizon"])
            != (10, 6110, 6110, 24440, 24440) or group["lr"] != update_lr("exp", 6110, 24440)):
        raise ValueError("optimizer is not paired with the epoch-10 weights and schedule")
    for i, row in enumerate(manifest["epoch_curve"], 1):
        if (row["epoch"] != i or row["order_sha256"] != hashlib.sha256(
                rng.permutation(9766).astype("<i8", copy=False).tobytes()).hexdigest()):
            raise ValueError("saved epoch order does not match seed 42")
    if len(manifest["epoch_curve"]) != 10 or rng.bit_generator.state != saved["order_rng_state"]:
        raise ValueError("saved shuffle generator is not at the end of epoch 10")
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(saved["optimizer_state_dict"])
    rng.bit_generator.state = saved["order_rng_state"]
    return manifest


def run(
    out: Path,
    *,
    bf16_compiled: bool = False,
    arm: str = "qkda",
    epochs: int = 1,
    resume_from: Path | None = None,
    stats_every: int = 0,
    cautious_decay: bool = False,
    probe_windows: int = 0,
    slice_bytes: int = N,
    match_large_schedule: bool = False,
    optimizer_name: str = "anvil2-only",
    shampoo_root_solver: RootSolver | None = None,
    lr_schedule: str = "exp",
    width: int = 256,
) -> dict[str, object]:
    if width <= 0 or width % 64:
        raise ValueError("pilot width must be a positive multiple of the 64-dimensional head size")
    if width != CONFIG["width"] and (arm != "loop-quadratic" or resume_from is not None):
        raise ValueError("changing width requires a fresh quadratic-loop run")
    if optimizer_name not in ("anvil2-only", "shampoo-only"):
        raise ValueError("unknown attention pilot optimizer")
    if resume_from is not None and optimizer_name != "anvil2-only":
        raise ValueError("the saved continuation uses ANVIL II optimizer state")
    if resume_from is not None and lr_schedule != "exp":
        raise ValueError("the saved continuation uses the exponential learning-rate schedule")
    if stats_every < 0:
        raise ValueError("stats_every must be nonnegative")
    if probe_windows < 0:
        raise ValueError("probe_windows must be nonnegative")
    if probe_windows and (arm != "loop-quadratic" or resume_from is not None):
        raise ValueError("window gradient probes require a fresh quadratic loop run")
    start = perf_counter()
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"expected a BF16-capable NVIDIA L40S, got {gpu}")
    if slice_bytes not in (N, LARGE_N):
        raise ValueError("unknown pilot corpus slice")
    large = slice_bytes == LARGE_N
    if large and (arm != "loop-quadratic" or epochs not in (1, 5) or resume_from is not None):
        raise ValueError("the 100 MB pilot uses one or five fresh quadratic-loop epochs")
    if match_large_schedule and (large or epochs != 1 or arm != "loop-quadratic" or resume_from is not None):
        raise ValueError("the 10 MB control runs the first epoch of the five-epoch schedule")
    scale_trial = large or match_large_schedule
    source_offset = OFFSET + N - slice_bytes
    source_sha = LARGE_SHA if large else SHA
    with Path("data/enwik9").open("rb") as f:
        f.seek(source_offset)
        data = f.read(slice_bytes)
        if scale_trial:
            f.seek(PRECEDING_OFFSET)
            heldout = f.read(N)
            if len(heldout) != N or hashlib.sha256(heldout).hexdigest() != PRECEDING_SHA:
                raise ValueError("wrong held-out corpus slice")
    if len(data) != slice_bytes or hashlib.sha256(data).hexdigest() != source_sha:
        raise ValueError("wrong raw corpus slice")
    if arm not in ("qkda", "fla-kda", "loop-quadratic") or (arm != "qkda" and not bf16_compiled):
        raise ValueError("new attention pilots require compiled BF16 training")
    if resume_from is not None:
        if (arm, epochs, bf16_compiled, cautious_decay) != ("loop-quadratic", 40, True, False):
            raise ValueError("continuation requires the original 40-epoch loop settings")
    elif not large and epochs not in (1, {"qkda": 1, "fla-kda": 20, "loop-quadratic": 10}[arm]):
        raise ValueError("unexpected epoch budget")
    fused, loop = arm == "fla-kda", arm == "loop-quadratic"
    config = dict(CONFIG, kda_bf16=True) if bf16_compiled else CONFIG
    if fused:
        config = dict(config, kda_kernel="fla")
    elif loop:
        config = dict(CONFIG, width=width, heads=width // 64, mixer="attention", loop_middle=True)
    check = verify_fla() if fused else None
    if fused:
        print(f"Verified FLA outputs and gradients: {check}", flush=True)
    torch.manual_seed(42)
    model = ByteTransformer(**config).cuda().train()
    x, y = build_xy(data, CONTEXT, torch.device("cuda"))
    if scale_trial:
        heldout_x, heldout_y = build_xy(heldout, CONTEXT, torch.device("cuda"))
    order_rng = np.random.default_rng(42)
    steps_per_epoch = math.ceil(len(y) / BATCH)
    expected_rows = math.ceil(slice_bytes / CONTEXT)
    if (len(y), int((y != -100).sum())) != (expected_rows, slice_bytes):
        raise ValueError("unexpected epoch coverage")
    horizon = (5 if scale_trial else 40) * steps_per_epoch
    steps = epochs * steps_per_epoch
    opt = make_optimizer(model, optimizer_name, total_steps=horizon, cautious_decay=cautious_decay)
    shampoo = optimizer_name == "shampoo-only"
    if shampoo_root_solver is not None:
        if not shampoo:
            raise ValueError("a Shampoo root solver requires the Shampoo optimizer")
        opt.root_solver = shampoo_root_solver
    opt_events = []
    parent = restore_loop10(resume_from, config, model, opt, order_rng) if resume_from is not None else None
    start_epoch = 11 if parent else 1
    first_step = (start_epoch-1)*steps_per_epoch + 1
    if parent:
        print(f"Restored epoch 10 / step 6110, checkpoint {LOOP10_SHA}; next update {first_step}", flush=True)
    print(f"{gpu}, torch {torch.__version__}; {arm}, {epochs} epochs, {steps} updates", flush=True)
    # FLA is an external autograd/Triton island, not an Inductor-traceable op.
    train_forward = (torch.compile(model, backend="inductor", fullgraph=not fused, dynamic=False)
                     if bf16_compiled else model)
    tensor_stats = (
        TrainingTensorStats(out / "tensor_stats.jsonl", model.named_parameters())
        if stats_every else None
    )
    window_probe = None
    initial_probe_seconds = probe_seconds = 0.0
    probe_seed = 123
    if probe_windows:
        t = clock()
        window_probe = WindowGradientProbe(
            out / "window_gradients.jsonl", model, x, y, window_count=probe_windows,
            corpus_offset=source_offset, seed=probe_seed,
        )
        window_probe.measure(epoch=0, step=0)
        initial_probe_seconds = probe_seconds = clock()-t
        print(f"Measured {probe_windows} window gradients at initialization in {probe_seconds:.2f}s", flush=True)
    train_start = clock()
    marks, curve, peak = {0: 0.0}, [], 0
    seconds = eval_seconds = 0.0
    if parent:
        curve.extend(parent["epoch_curve"])
        marks.update({int(k): v for k,v in parent["train_elapsed_by_step"].items()})
        seconds, eval_seconds = parent["train_seconds"], parent["full_eval_seconds"]
        peak = parent["peak_train_allocated_bytes"]
        with (out/"epochs.jsonl").open("x") as f:
            for row in curve:
                print(json.dumps(row, allow_nan=False), file=f)
    segment_initial_seconds = seconds
    for epoch in range(start_epoch, epochs + 1):
        model.train()  # full_bpb uses the portable FP32 eval path, not the FLA training path
        ids = order_rng.permutation(len(y))
        batches = torch.as_tensor(ids, device="cuda").split(BATCH)
        offset = (epoch-1) * steps_per_epoch
        torch.cuda.reset_peak_memory_stats()
        epoch_start = clock()
        for local_step, idx in enumerate(batches, 1):
            step = offset + local_step
            lr = update_lr(lr_schedule, step, horizon)
            for group in opt.param_groups:
                group["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                forward = train_forward if len(idx) == BATCH else model
                logits = forward(x[idx])
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten(), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            snapshot = None
            if tensor_stats is not None and (step in (first_step, steps) or step % stats_every == 0):
                snapshot = tensor_stats.capture()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if shampoo:
                opt_start = torch.cuda.Event(enable_timing=True)
                opt_end = torch.cuda.Event(enable_timing=True)
                opt_start.record()
            opt.step()
            if shampoo:
                opt_end.record()
                opt_events.append((step, opt_start, opt_end))
            if tensor_stats is not None and snapshot is not None:
                tensor_stats.record(
                    snapshot, step=step, epoch=epoch, lr=lr, loss=loss,
                    grad_norm=grad_norm, batch_rows=len(idx),
                )
            if tensor_stats is not None and local_step == steps_per_epoch:
                tensor_stats.flush()
            if step == first_step or local_step % 100 == 0 or local_step in (514, 610, steps_per_epoch - 1, steps_per_epoch):
                marks[step] = seconds + (clock()-epoch_start)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"nonfinite CE at step {step}")
                if epoch == start_epoch and (not large or local_step == 1 or local_step % 1000 == 0 or local_step == steps_per_epoch):
                    print(f"{arm} step {step}/{steps}: train {marks[step]:.2f}s, LR {lr:.7g}", flush=True)
        peak = max(peak, torch.cuda.max_memory_allocated())
        row = dict(epoch=epoch, step=step, lr=lr, train_seconds=marks[step]-seconds,
                   cumulative_train_seconds=marks[step],
                   warm_full_step_ms=1000*(marks[offset+610]-marks[offset+514])/96,
                   order_sha256=hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest())
        seconds = marks[step]
        if large or epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            t = clock()
            bpb = full_bpb(model, x, y, slice_bytes, 32 if scale_trial else 4)
            if scale_trial:
                row["heldout_bpb"] = full_bpb(model, heldout_x, heldout_y, N, 32)
                if not math.isfinite(row["heldout_bpb"]):
                    raise FloatingPointError(f"nonfinite held-out score at epoch {epoch}")
            row["eval_seconds"] = clock()-t
            eval_seconds += row["eval_seconds"]
            if not math.isfinite(bpb):
                raise FloatingPointError(f"nonfinite full-slice score at epoch {epoch}")
            row.update(full_train_block_bpb=bpb, evaluated_bytes=slice_bytes)
        if window_probe is not None:
            t = clock()
            window_probe.measure(epoch=epoch, step=step)
            elapsed = clock()-t
            row["window_probe_seconds"] = elapsed
            probe_seconds += elapsed
        curve.append(row)
        print(f"{arm} epoch: {json.dumps(row)}", flush=True)
        with (out/"epochs.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
    warm = median(r["warm_full_step_ms"] for r in (curve[1:] or curve)) / 1000
    warm_epoch = (median(r["train_seconds"] for r in curve[start_epoch:]) if epochs > start_epoch
                  else (steps_per_epoch - 1)*warm + marks[steps_per_epoch]-marks[steps_per_epoch - 1])
    checkpoint = out / "trained.pt"
    with checkpoint.open("xb") as f:
        torch.save(dict(config=config, model={k: v.detach().cpu() for k,v in model.state_dict().items()},
                        variant="rope-loop-middle" if loop else "rope-qkda",
                        optimizer=optimizer_name, train_precision="bf16"), f)
    impl = ("compiled SDPA, shared middle quadratic blocks" if loop else
            "FLA 0.4.2 chunk_kda BF16 + Inductor around external kernels" if fused else
            "Inductor full-graph training; BF16 KDA chunk matmuls/state; FP32 gate prefix and norms"
            if bf16_compiled else "eager BF16 projections/MLP, FP32 chunkwise KDA")
    result = dict(config=config, blocks=["quadratic"]*4 if loop else ["quadratic", "kda", "quadratic", "kda"],
                  application_order=[1, 2, 3, 2, 3, 4] if loop else [1, 2, 3, 4], loops=loop, arm=arm,
                  gpu=gpu, torch=str(torch.__version__), parameters=sum(p.numel() for p in model.parameters()),
                  **optimizer_group_counts(model, optimizer_name), offset=source_offset, raw_bytes=slice_bytes, sha256=source_sha,
                  epochs=epochs, steps=steps, batch=BATCH, seed=42, lr_schedule=lr_schedule, lr_schedule_horizon=horizon,
                  steps_per_epoch=steps_per_epoch, epoch_curve=curve, effective_targets=slice_bytes*epochs,
                  first_lr=update_lr(lr_schedule, 1, horizon), last_lr=lr, optimizer=optimizer_name,
                  cautious_decay=cautious_decay,
                  resumed_from=resume_from.name if parent else None, parent_sha256=LOOP10_SHA if parent else None,
                  segment_start_epoch=start_epoch, segment_first_step=first_step, segment_updates=steps-first_step+1,
                  segment_first_lr=update_lr(lr_schedule, first_step, horizon),
                  segment_first_update_seconds=marks[first_step]-segment_initial_seconds,
                  segment_train_seconds=seconds-segment_initial_seconds,
                  compiled_full_batches=bf16_compiled, eval_precision="fp32",
                  kda_training_matmul_dtype=None if loop else "bf16" if bf16_compiled else "fp32",
                  implementation=impl, kernel_preflight=check, fullgraph=bf16_compiled and not fused,
                  setup_seconds=train_start-start-initial_probe_seconds, first_update_seconds=marks[1],
                  train_seconds=seconds, raw_targets_per_s=slice_bytes*epochs/seconds,
                  warm_full_step_ms=1000*warm, warm_epoch_estimate_s=warm_epoch,
                  estimated_40_epoch_train_seconds=seconds+(40-epochs)*warm_epoch,
                  train_elapsed_by_step=marks,
                  peak_train_allocated_bytes=peak, full_train_block_bpb=bpb, full_eval_seconds=eval_seconds,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  scope="Train-only extrapolation excludes evaluations/exports. BPB is prediction loss, not an archive.")
    if shampoo:
        group, = opt.param_groups
        period = group["precondition_frequency"]
        refresh_ms = {}
        ordinary_ms = []
        for step, before, after in opt_events:
            ms = before.elapsed_time(after)
            if (step - 1) % period == 0:
                refresh_ms[step] = ms
            else:
                ordinary_ms.append(ms)
        result["shampoo"] = {
            **optimizer_details(optimizer_name, cautious_decay=cautious_decay),
            "root_solver": opt.root_solver.__name__,
            **{k: group[k] for k in ("block_size", "precondition_frequency", "betas", "epsilon",
                                      "root_epsilon", "weight_decay", "cautious_decay")},
            "refresh_optimizer_ms_by_step": refresh_ms,
            "ordinary_optimizer_median_ms": median(ordinary_ms),
            "ordinary_optimizer_mean_ms": sum(ordinary_ms) / len(ordinary_ms),
            "ordinary_optimizer_updates": len(ordinary_ms),
        }
    if scale_trial:
        result.update(heldout_offset=PRECEDING_OFFSET, heldout_bytes=N, heldout_sha256=PRECEDING_SHA,
                      heldout_bpb=curve[-1]["heldout_bpb"])
    if tensor_stats is not None:
        result["tensor_stats"] = dict(
            file="tensor_stats.jsonl", every_updates=stats_every,
            first_step=first_step, samples=tensor_stats.samples,
            training_timings_include_logging=True,
        )
    if window_probe is not None:
        result["window_gradient_probe"] = dict(
            file="window_gradients.jsonl", seed=probe_seed, window_ids=window_probe.window_ids,
            samples=probe_windows*(epochs+1), precision="fp32",
            seconds=probe_seconds, initial_seconds=initial_probe_seconds,
        )
    if epochs > 1 or large:
        with (out/"optimizer.pt").open("xb") as f:
            torch.save(dict(optimizer_state_dict=opt.state_dict(), step=steps, epoch=epochs,
                            order_rng_state=order_rng.bit_generator.state, lr_schedule=lr_schedule, lr_schedule_horizon=horizon,
                            checkpoint_sha256=result["checkpoint_sha256"]), f)
    result["total_worker_seconds"] = perf_counter()-start
    with (out/"summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result
