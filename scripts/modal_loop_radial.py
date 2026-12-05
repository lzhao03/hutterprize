"""Sample ANVIL's radial weight updates over a matched epoch of two PPMd+match loops."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Iterable
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import modal

from scripts.modal_experiments import REMOTE, corpus, image, runs, validate_run_name

app = modal.App("hutter-loop-radial")
worker_image = image.add_local_file(Path(__file__).with_name("modal_experiments.py"), "/root/scripts/modal_experiments.py")


def _summarize(observations: Iterable[tuple[int, dict[str, float | None]]]) -> dict[str, float | None]:
    totals = dict.fromkeys(("x", "abs_x", "e", "decay_cross", "decay_norm_change"), 0.)
    ratios = []
    for weight, row in observations:
        for key in totals:
            totals[key] += weight * row[key]
        if row["r"] is not None:
            ratios.append(row["r"])
    energy = totals["e"]
    return dict(**totals, signed_ratio=totals["x"] / energy if energy else None,
                net_ratio=abs(totals["x"]) / energy if energy else None,
                unsigned_ratio=totals["abs_x"] / energy if energy else None,
                median_sampled_r=median(ratios) if ratios else None,
                estimated_norm2_change=-totals["x"] + energy + totals["decay_cross"] + totals["decay_norm_change"])


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure(run_name: str) -> None:
    import numpy as np
    import torch
    from torch.nn import functional as F

    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.anvil_radial import AnvilRadialSample
    from experiments.byte_transformer.fused_adapter_anvil import enable_fused_adapter_anvil
    from experiments.byte_transformer.loop_feature_prefetch import PrefetchedLoopBatches
    from experiments.byte_transformer.loop_ppmd_match import BASE_CONFIG, BATCH, CONTEXT, LARGE_N, N, PRECEDING_OFFSET, load_split
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr

    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    reference = dict(BASE_CONFIG, ppmd_match=True)
    configs = {"fused_prefetch4": reference, "block_attention_residuals":
               dict(reference, block_attention_residuals=True, attn_res_block_size=2)}
    steps = math.ceil(LARGE_N / (BATCH * CONTEXT))
    horizon, stride, sample_seed = 5 * steps, 32, 431
    rng = np.random.default_rng(sample_seed)
    strata = np.arange(0, steps, stride)
    samples = {int(rng.integers(lo + 1, min(lo + stride, steps) + 1)): int(min(stride, steps - lo))
               for lo in strata}
    phases = [(int(s[0]), min(int(s[-1]) + stride, steps)) for s in np.array_split(strata, 6)]
    result: dict[str, Any] = dict(configs=configs, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                                  bytes=LARGE_N, steps=steps, batch=BATCH, context=CONTEXT, train_seed=42,
                                  sample_seed=sample_seed, stride=stride, horizon=horizon, prefetch=4, arms={},
                                  aggregation="Totals weight each observation by its stratum size. Median sampled r "
                                              "is unweighted over observed matrix-step pairs with nonzero e.",
                                  norm2_change="-x + e + decay_cross + decay_norm_change",
                                  raw_gradients="before clipping", schedule="exp",
                                  optimizer="anvil2-only, cautious decay, grouped fused feature adapters")
    torch.manual_seed(42)
    shared = ByteTransformer(**reference).state_dict()
    device = torch.device("cuda")
    with TemporaryDirectory() as tmp:
        start = perf_counter()
        source = root / "mahoney_features/cmix-neif-v2-raw100m-v1/train"
        staged = Path(shutil.copytree(source, Path(tmp) / "train"))
        result["stage_seconds"] = perf_counter() - start
        x, y, features, result["data_sha256"] = load_split(
            Path(REMOTE) / "data/enwik9", staged, PRECEDING_OFFSET + N, LARGE_N, device)
        order = np.random.default_rng(42).permutation(len(y))
        result["order_sha256"] = hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest()
        for name, cfg in configs.items():
            torch.manual_seed(42)
            model = ByteTransformer(**cfg).to(device)
            model.load_state_dict({**model.state_dict(), **shared}, strict=True)
            opt = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
            enable_fused_adapter_anvil(opt, group_adapters=True)
            forward = torch.compile(model, fullgraph=True, dynamic=False)
            named = {key: p for key, p in model.named_parameters() if p.requires_grad}
            group = opt.param_groups[0]

            @torch.no_grad()
            def norms2() -> dict[str, float]:
                values = torch.stack([p.double().square().sum() for p in named.values()]).tolist()
                return dict(zip(named, values, strict=True))

            def update(idx: torch.Tensor, kw: dict[str, torch.Tensor], probe: bool) -> tuple[torch.Tensor, dict | None]:
                group["lr"] = update_lr("exp", group["step"] + 1, horizon)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = (forward if len(idx) == BATCH else model)(x[idx], **kw)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
                loss.backward()
                sample = AnvilRadialSample(named.items()) if probe else None
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if sample is not None:
                    with sample.observe(opt):
                        opt.step()
                    return loss.detach(), {"matrices": sample.finish()}
                opt.step()
                return loss.detach(), None

            cold = {key: p.detach().clone() for key, p in named.items()}
            warm_idx = np.arange(BATCH)
            warm_kw = features.batch(warm_idx, CONTEXT, device)
            for t in (0, 1, 514, 515):
                group["step"] = t
                loss, _ = update(torch.as_tensor(warm_idx, device=device), warm_kw, t == 515)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite compile warmup loss for {name}")
            with torch.no_grad():
                for key, p in named.items():
                    p.copy_(cold[key])
                    for buf in opt.state[p].values():
                        buf.zero_()
            group["step"] = 0
            arm_dir = out / name
            arm_dir.mkdir()
            arm = {"parameters": {key: list(p.shape) for key, p in named.items()}, "phases": [], "benchmark": [],
                   "samples_path": f"{name}/samples.jsonl"}
            result["arms"][name] = arm

            def persist() -> None:
                (out / "radial.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
                runs.commit()

            previous = norms2()
            all_rows = []
            with (arm_dir / "samples.jsonl").open("w") as stream:
                for phase, (lo, hi) in enumerate(phases, 1):
                    rows = []
                    torch.cuda.synchronize()
                    start = perf_counter()
                    with PrefetchedLoopBatches(features, order[lo * BATCH:hi * BATCH], BATCH, CONTEXT, device) as batches:
                        for idx, kw in batches:
                            step = group["step"] + 1
                            loss, record = update(idx, kw, step in samples)
                            if record is not None:
                                rows.append(dict(step=step, phase=phase, population_steps=samples[step],
                                                 lr=group["lr"], **record))
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - start
                    if group["step"] != hi or not torch.isfinite(loss).item():
                        raise RuntimeError(f"Incomplete or nonfinite training phase {name}:{phase}")
                    if sum(r["population_steps"] for r in rows) != hi - lo:
                        raise RuntimeError(f"Sampling coverage error at {name}:{phase}")
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    current = norms2()
                    all_rows.extend(rows)
                    summary = _summarize((row["population_steps"], matrix) for row in rows
                                         for matrix in row["matrices"].values())
                    arm["phases"].append(dict(phase=phase, first_step=lo + 1, last_step=hi, samples=len(rows),
                                              seconds=elapsed, start_norm2=previous, end_norm2=current, summary=summary))
                    previous = current
                    persist()
                    print(f"{name}: {hi}/{steps} updates, {len(rows)} sampled this phase", flush=True)

            arm["whole"] = _summarize((row["population_steps"], matrix) for row in all_rows
                                      for matrix in row["matrices"].values())
            arm["by_matrix"] = {key: _summarize((row["population_steps"], row["matrices"][key]) for row in all_rows)
                                for key in named}
            persist()
            # Replay identical blocks from a single trained state; retain captured graph storage addresses.
            snap_weights = {key: p.detach().clone() for key, p in named.items()}
            snap_states = {p: {k: b.clone() for k, b in opt.state[p].items()} for p in named.values()}
            bench_steps = 64
            bench_order = np.random.default_rng(117).permutation(len(y))
            modes = ("off", "every_32", "every_step")
            for r, mode_order in enumerate(permutations(modes)):
                ids = bench_order[r * bench_steps * BATCH:(r + 1) * bench_steps * BATCH]
                times, checks = {}, {}
                arm["benchmark"].append(dict(round=r + 1, steps_per_mode=bench_steps, order=mode_order,
                                             ms=times, checks=checks))
                for mode in mode_order:
                    with torch.no_grad():
                        for key, p in named.items():
                            p.copy_(snap_weights[key])
                            for k, buf in opt.state[p].items():
                                buf.copy_(snap_states[p][k])
                    group["step"] = steps
                    torch.cuda.synchronize()
                    start = perf_counter()
                    output_rows = []
                    losses = []
                    with PrefetchedLoopBatches(features, ids, BATCH, CONTEXT, device) as batches:
                        for i, (idx, kw) in enumerate(batches):
                            loss, record = update(idx, kw, mode == "every_step" or (mode == "every_32" and i % stride == 15))
                            losses.append(loss)
                            if record is not None:
                                output_rows.append((i + 1, record))
                    torch.cuda.synchronize()
                    times[mode] = 1000 * (perf_counter() - start) / bench_steps
                    wanted = {"off": 0, "every_32": bench_steps // stride, "every_step": bench_steps}[mode]
                    finite = torch.isfinite(torch.stack(losses)).tolist()
                    first_bad = next((i + 1 for i, ok in enumerate(finite) if not ok), None)
                    checks[mode] = dict(rows=len(output_rows), expected_rows=wanted, updates=group["step"] - steps,
                                        expected_updates=bench_steps, first_nonfinite_loss=first_bad)
                    if len(output_rows) != wanted or group["step"] != steps + bench_steps or first_bad is not None:
                        checks[mode]["first_sampled_nonfinite"] = next((
                            {"block_step": local_step, "matrix": key, "metric": metric}
                            for local_step, sample in output_rows for key, values in sample["matrices"].items()
                            for metric in ("w_norm", "grad_norm", "u_norm") if not math.isfinite(values[metric])
                        ), None)
                        persist()
                        raise RuntimeError(f"Benchmark {name}, round {r + 1}, {mode}: {checks[mode]}")
                    persist()
            arm["timing"] = {mode: {"median_ms": median(row["ms"][mode] for row in arm["benchmark"]),
                                     "paired_extra_ms": median(row["ms"][mode] - row["ms"]["off"] for row in arm["benchmark"]),
                                     "paired_extra_pct": median(100 * (row["ms"][mode] / row["ms"]["off"] - 1)
                                                                for row in arm["benchmark"])} for mode in modes}
            arm["dense_extra_ms_divided_by_stride"] = arm["timing"]["every_step"]["paired_extra_ms"] / stride
            persist()
            print(json.dumps({name: arm["timing"]}), flush=True)
