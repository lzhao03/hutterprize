"""Compare feature data paths at the trained width-256 loop's real batch and context."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

import modal

from scripts.modal_experiments import REMOTE, corpus, image, runs, validate_run_name

if TYPE_CHECKING:
    import numpy as np
    import torch
    from experiments.byte_transformer.loop_ppmd_match import Split
    from experiments.byte_transformer.model import ByteTransformer

app = modal.App("hutter-loop-feature-timing")
worker_image = image.add_local_file(Path(__file__).with_name("modal_experiments.py"), "/root/scripts/modal_experiments.py")


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure(run_name: str, rounds: int = 6, steps: int = 48) -> None:
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.byte_transformer.loop_ppmd_match import BASE_CONFIG, BATCH, CONTEXT, LARGE_N, load_split
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr

    if not (2 <= rounds <= 10 and 16 <= steps <= 64):
        raise ValueError("Expected 2..10 paired rounds and 16..64 steps per round")
    device = torch.device("cuda")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = root / "byte_transformer/loop-ppmd-match-100mb-1ep-cold-20261205T0043Z/trained.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    source = root / "mahoney_features/cmix-neif-v2-raw100m-v1/train"
    names = ["byte_only", "disk_first", "disk_reread", "disk_preindexed", "gpu_compact", "gpu_ready"]
    models, optimizers = {}, {}
    for name in names:
        model = ByteTransformer(**BASE_CONFIG, ppmd_match=name != "byte_only").to(device)
        model.load_state_dict({k: saved[k] for k in model.state_dict()}, strict=True)
        optimizers[name] = make_optimizer(model, "anvil2-only", total_steps=30520, cautious_decay=True)
        # Use the steady ANVIL branch activated after step 514 in both full runs.
        optimizers[name].param_groups[0]["step"] = 1000
        models[name] = torch.compile(model, fullgraph=True, dynamic=False)
    with TemporaryDirectory() as tmp:
        print("Staging the full training feature cache to local SSD", flush=True)
        t = perf_counter()
        directory = Path(shutil.copytree(source, Path(tmp) / "train"))
        staging_seconds = perf_counter() - t
        x, y, features, digest = load_split(Path(REMOTE) / "data/enwik9", directory, 900_000_000, LARGE_N, device)
        features.byte_lookup = features.byte_lookup.to(device)
        widths = np.arange(CONTEXT)
        rng = np.random.default_rng(45331)
        rows = rng.permutation(LARGE_N // CONTEXT)[: (8 + (rounds + 1) * steps) * BATCH].reshape(-1, BATCH)

        def gather(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            positions = ids[:, None] * CONTEXT + widths
            return features.prior[positions], features.match[positions]

        def deliver(host: tuple[np.ndarray, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
            return (torch.from_numpy(host[0]).to(device, non_blocking=True),
                    torch.from_numpy(host[1]).to(device, non_blocking=True))

        def decode(packed: tuple[torch.Tensor, torch.Tensor]) -> dict[str, torch.Tensor]:
            compact, matches = packed
            matches = matches.long()
            probs = torch.full((*compact.shape[:2], 256), 1e-9, dtype=torch.float32, device=device)
            probs.index_copy_(-1, features.byte_lookup[:-1], compact.float().clamp_min_(1e-9))
            return {"ppmd_log_probs": probs.div_(probs.sum(-1, keepdim=True)).log_(),
                    "match_byte": features.byte_lookup[matches[..., 0]], "match_length": matches[..., 1]}

        def update(name: str, idx: torch.Tensor, kwargs: dict[str, torch.Tensor],
                   events: list[torch.cuda.Event] | None = None) -> torch.Tensor:
            opt = optimizers[name]
            opt.param_groups[0]["lr"] = update_lr("exp", opt.param_groups[0]["step"] + 1, 30520)
            opt.zero_grad(set_to_none=True)
            if events is not None:
                events[0].record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = models[name](x[idx], **kwargs)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
            if events is not None:
                events[1].record()
            loss.backward()
            if events is not None:
                events[2].record()
            torch.nn.utils.clip_grad_norm_(models[name].parameters(), 1.)
            opt.step()
            if events is not None:
                events[3].record()
            return loss.detach()

        print("Compiling and warming both training graphs", flush=True)
        for name in names:
            for ids in rows[:8]:
                kwargs = {} if name == "byte_only" else features.batch(ids, CONTEXT, device)
                loss = update(name, torch.as_tensor(ids, device=device), kwargs)
            if not math.isfinite(loss.item()):
                raise FloatingPointError(name)
        timings = []
        memory = {}
        free_before_rings, total_device_bytes = torch.cuda.mem_get_info()
        for i in range(rounds):
            batch = rows[8 + i * steps:8 + (i + 1) * steps]
            idx_gpu = torch.as_tensor(batch, device=device)
            packed_ring: list[tuple[torch.Tensor, torch.Tensor]] = []
            ready_ring: list[dict[str, torch.Tensor]] = []
            times = {}
            # Run the production path before the sampled mmap pages have been read by this trial.
            other = [n for n in names if n != "disk_first"]
            order = ["disk_first", *other[i % len(other):], *other[:i % len(other)]]
            for name in order:
                if name != "disk_first" and not ready_ring:
                    packed_ring = [deliver(gather(ids)) for ids in batch]
                    ready_ring = [decode(pair) for pair in packed_ring]
                    actual = features.batch(batch[0], CONTEXT, device)
                    for key, value in actual.items():
                        torch.testing.assert_close(ready_ring[0][key], value, rtol=0, atol=0)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                for j, ids in enumerate(batch):
                    if name in ("disk_first", "disk_reread", "disk_preindexed"):
                        kwargs = features.batch(ids, CONTEXT, device)
                    elif name == "gpu_compact":
                        kwargs = decode(packed_ring[j])
                    elif name == "gpu_ready":
                        kwargs = ready_ring[j]
                    else:
                        kwargs = {}
                    idx = torch.as_tensor(ids, device=device) if name in ("disk_first", "disk_reread") else idx_gpu[j]
                    loss = update(name, idx, kwargs)
                torch.cuda.synchronize()
                times[name] = 1000 * (perf_counter() - start) / steps
                memory[name] = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(name)
            print(json.dumps({"round": i + 1, "training_ms": times}), flush=True)
            timings.append(times)

        phase_times = {}
        for name in ("byte_only", "gpu_ready"):
            stamps = []
            for j in range(12):
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                update(name, idx_gpu[j], {} if name == "byte_only" else ready_ring[j], events)
                stamps.append(events)
            torch.cuda.synchronize()
            phase_times[name] = {key: median(s[k].elapsed_time(s[k + 1]) for s in stamps)
                                 for k, key in enumerate(("forward_and_loss", "backward", "clip_and_optimizer"))}
        io_ms: dict[str, list[float]] = {k: [] for k in ("first_host_gather", "host_reread", "compact_h2d", "gpu_decode")}
        for ids in rows[-steps:]:
            t = perf_counter()
            host = gather(ids)
            io_ms["first_host_gather"].append(1000 * (perf_counter() - t))
            t = perf_counter()
            host = gather(ids)
            io_ms["host_reread"].append(1000 * (perf_counter() - t))
            torch.cuda.synchronize()
            t = perf_counter()
            packed = deliver(host)
            torch.cuda.synchronize()
            io_ms["compact_h2d"].append(1000 * (perf_counter() - t))
            t = perf_counter()
            decode(packed)
            torch.cuda.synchronize()
            io_ms["gpu_decode"].append(1000 * (perf_counter() - t))
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), batch=BATCH, context=CONTEXT,
                      total_training_bytes=LARGE_N, raw_sha256=digest, rounds=rounds, measured_steps_per_arm_per_round=steps,
                      staging_seconds=staging_seconds, paired_round_ms=timings,
                      median_step_ms={name: median(t[name] for t in timings) for name in names},
                      global_peak_bytes_with_all_probe_models=memory, device_free_bytes_before_rings=free_before_rings,
                      device_total_bytes=total_device_bytes, diagnostic_gpu_event_phase_ms=phase_times,
                      isolated_median_ms={k: median(v) for k, v in io_ms.items()},
                      isolated_mean_ms={k: sum(v) / len(v) for k, v in io_ms.items()},
                      note="First selections uniformly sample distinct windows on local SSD. OS page cache remains enabled. "
                           "Each arm sees identical batches in identical order, with independent optimizer states. "
                           "GPU-resident compact and fully prepared rings hold only the current round.")
        (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result["median_step_ms"]), flush=True)
        runs.commit()


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=8192, timeout=900, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure_optimizer(run_name: str, rounds: int = 8, steps: int = 32) -> None:
    """Time the current optimizer with identical captured gradients and feature matrices omitted in turn."""
    sys.path.insert(0, REMOTE)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.byte_transformer.loop_ppmd_match import BASE_CONFIG, BATCH, CONTEXT, SMOKE_BYTES, load_split
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer

    if not (4 <= rounds <= 16 and 16 <= steps <= 64):
        raise ValueError("Expected 4..16 rounds and 16..64 updates per timed block")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    feature_dir = root / "mahoney_features/cmix-neif-v2-raw100m-v1/smoke"
    x, y, features, digest = load_split(Path(REMOTE) / "data/enwik9", feature_dir, 900_000_000, SMOKE_BYTES, device)
    checkpoint = root / "byte_transformer/loop-ppmd-match-100mb-1ep-cold-20261205T0043Z/trained.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    original = ByteTransformer(**BASE_CONFIG, ppmd_match=True).to(device)
    original.load_state_dict(state, strict=True)
    # Apply the production matrix-only trainability mask during the real backward pass.
    make_optimizer(original, "anvil2-only", total_steps=30520, cautious_decay=True)
    ids = np.random.default_rng(42).permutation(SMOKE_BYTES // CONTEXT)[:BATCH]
    kwargs = features.batch(ids, CONTEXT, device)
    idx = torch.as_tensor(ids, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(original(x[idx], **kwargs).float().flatten(0, 1), y[idx].flatten())
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in original.named_parameters() if p.grad is not None}
    adapters = {key: f"{key}.weight" for key in ("ppmd_gate", "ppmd_proj", "match_byte_emb", "match_length_emb")}
    for name in adapters.values():
        if not torch.isfinite(grads[name]).all() or not torch.count_nonzero(grads[name]):
            raise ValueError(f"Invalid captured gradient for {name}")
    base_names = set(grads) - set(adapters.values())
    shapes = {name: list(g.shape) for name, g in grads.items()}
    same_shape = {key: sorted(n for n in base_names if shapes[n] == shapes[name]) for key, name in adapters.items()}
    available = {"shared_only": base_names, "all": set(grads)}
    available.update({f"minus_{key}": set(grads) - {name} for key, name in adapters.items()})
    arms = {}
    for label, active in available.items():
        model = ByteTransformer(**BASE_CONFIG, ppmd_match=label != "shared_only").to(device)
        model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
        opt = make_optimizer(model, "anvil2-only", total_steps=30520, cautious_decay=True)
        opt.param_groups[0]["step"] = 1000
        for name, p in model.named_parameters():
            if name in active:
                p.grad = grads[name].clone()
        arms[label] = (list(model.parameters()), opt)

    def time_block(label: str, mode: str, count: int) -> float:
        params, opt = arms[label]
        torch.cuda.synchronize()
        t = perf_counter()
        for _ in range(count):
            if mode != "anvil":
                torch.nn.utils.clip_grad_norm_(params, 1.)
            if mode != "clip":
                opt.step()
        torch.cuda.synchronize()
        return 1000 * (perf_counter() - t) / count

    for label in arms:
        time_block(label, "combined", 8)
    results = []
    labels, modes = list(arms), ("clip", "anvil", "combined")
    for i in range(rounds):
        result = {}
        order = labels[i % len(labels):] + labels[:i % len(labels)]
        for label in order:
            current_modes = modes[i % len(modes):] + modes[:i % len(modes)]
            result[label] = {mode: time_block(label, mode, steps) for mode in current_modes}
        print(json.dumps({"round": i + 1, "ms": result}), flush=True)
        results.append(result)
    medians = {label: {mode: median(r[label][mode] for r in results) for mode in modes} for label in labels}
    paired_savings = {label: {mode: median(r["all"][mode] - r[label][mode] for r in results) for mode in modes}
                      for label in labels if label != "all"}
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), batch=BATCH, context=CONTEXT,
                  capture_data_sha256=digest, capture_loss=loss.item(), capture_batch_rows=ids.tolist(),
                  optimizer="cautious ANVIL II, engaged branch", rounds=rounds, steps_per_timed_block=steps,
                  adapter_shapes={key: shapes[name] for key, name in adapters.items()},
                  same_shape_base_matrices=same_shape, median_ms=medians, round_ms=results,
                  paired_savings_vs_all_ms=paired_savings, base_matrix_count=len(base_names),
                  note="Optimizer-only timing uses fixed actual gradients from one trained-model BF16 backward. "
                       "Every active matrix is updated; original and hybrid shared matrices receive identical gradients. "
                       "Omitting a matrix measures its marginal cost in this implementation.")
    (out / "optimizer.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(medians), flush=True)
    runs.commit()


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure_full_resident(run_name: str, rounds: int = 4, steps: int = 48) -> None:
    """Train with the entire compact 100 MB feature split resident on one GPU."""
    import io

    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.byte_transformer.loop_ppmd_match import BATCH, CONTEXT, LARGE_N, load_split
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr

    if not (2 <= rounds <= 8 and 16 <= steps <= 64):
        raise ValueError("Expected 2..8 rounds and 16..64 updates per arm")
    device = torch.device("cuda")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    src = root / "mahoney_features/cmix-neif-v2-raw100m-v1/train"
    ckpt = root / "byte_transformer/loop-ppmd-match-100mb-1ep-cold-20261205T0043Z/trained.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = ByteTransformer(**saved["config"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    opt = make_optimizer(model, "anvil2-only", total_steps=30520, cautious_decay=True)
    opt.param_groups[0]["step"] = 1000
    forward = torch.compile(model, fullgraph=True, dynamic=False)
    with TemporaryDirectory() as tmp:
        print("Staging full train split to local SSD", flush=True)
        start = perf_counter()
        directory = Path(shutil.copytree(src, Path(tmp) / "train"))
        stage_s = perf_counter() - start
        x, y, features, digest = load_split(Path(REMOTE) / "data/enwik9", directory, 900_000_000, LARGE_N, device)
        nr = len(x)
        # One small upload of the entire randomized window order.
        epoch_order = np.random.default_rng(42).permutation(nr)
        order_device = torch.from_numpy(epoch_order).to(device)
        features.byte_lookup = features.byte_lookup.to(device)

        def step(idx: torch.Tensor, kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
            opt.param_groups[0]["lr"] = update_lr("exp", opt.param_groups[0]["step"] + 1, 30520)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(x[idx], **kwargs)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            return loss.detach()

        print("Warming the real compiled training step before uploading the full cache", flush=True)
        for start_row in range(0, 8 * BATCH, BATCH):
            rows = slice(start_row, start_row + BATCH)
            step(order_device[rows], features.batch(epoch_order[rows], CONTEXT, device))
        torch.cuda.synchronize()
        opt.zero_grad(set_to_none=True)
        # Reset both measured arms to identical model and optimizer tensors on each round.
        with io.BytesIO() as buffer:
            torch.save((model.state_dict(), opt.state_dict()), buffer)
            buffer.seek(0)
            saved_weights, saved_opt = torch.load(buffer, map_location="cpu", weights_only=True)
        torch.cuda.empty_cache()
        free_before, total_device = torch.cuda.mem_get_info()
        chunk = 131072

        def upload(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            storage = torch.empty((nr * CONTEXT, array.shape[1]), device=device, dtype=dtype)
            host = torch.empty((chunk, array.shape[1]), dtype=dtype, pin_memory=True)
            for pos in range(0, len(array), chunk):
                count = min(chunk, len(array) - pos)
                np.copyto(host.numpy()[:count], array[pos:pos + count])
                storage[pos:pos + count].copy_(host[:count], non_blocking=False)
            storage[len(array):].zero_()
            return storage.view(nr, CONTEXT, array.shape[1])

        print(f"Uploading {features.prior.nbytes + features.match.nbytes:,} bytes; free {free_before:,}", flush=True)
        start = perf_counter()
        prior = upload(features.prior, torch.float16)
        matches = upload(features.match, torch.uint8)
        torch.cuda.synchronize()
        preload_s = perf_counter() - start
        free_loaded, _ = torch.cuda.mem_get_info()

        def resident(idx: torch.Tensor) -> dict[str, torch.Tensor]:
            compact = prior.index_select(0, idx)
            match = matches.index_select(0, idx).long()
            valid = y[idx] != -100
            probs = torch.full((*compact.shape[:2], 256), 1e-9, dtype=torch.float32, device=device)
            probs.index_copy_(-1, features.byte_lookup[:-1], compact.float().clamp_min_(1e-9))
            logs = probs.div_(probs.sum(-1, keepdim=True)).log_()
            return {"ppmd_log_probs": logs.masked_fill_(~valid[..., None], -math.log(256)),
                    "match_byte": features.byte_lookup[match[..., 0]].masked_fill_(~valid, 256),
                    "match_length": match[..., 1].masked_fill_(~valid, 0)}

        for ids in (epoch_order[:BATCH], np.array([nr - 1, 0])):
            actual = resident(torch.as_tensor(ids, device=device))
            expected = features.batch(ids, CONTEXT, device)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        del actual, expected
        print(f"Loaded in {preload_s:.2f}s. Feature equality passed including tail. Timing actual updates", flush=True)
        records: list[dict[str, float]] = []
        memory: list[dict[str, int]] = []
        for r in range(rounds):
            times: dict[str, float] = {}
            for arm in (("stream", "resident") if r % 2 == 0 else ("resident", "stream")):
                model.load_state_dict(saved_weights)
                opt.load_state_dict(saved_opt)
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = perf_counter()
                for j in range(steps):
                    lo = (8 + r * steps + j) * BATCH
                    rows = slice(lo, lo + BATCH)
                    if arm == "resident":
                        idx = order_device[rows]
                        kwargs = resident(idx)
                    else:
                        kwargs = features.batch(epoch_order[rows], CONTEXT, device)
                        idx = torch.as_tensor(epoch_order[rows], device=device)
                    loss = step(idx, kwargs)
                torch.cuda.synchronize()
                times[arm] = 1000 * (perf_counter() - t) / steps
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(arm)
                if arm == "resident":
                    memory.append({"peak_allocated": torch.cuda.max_memory_allocated(),
                                   "peak_reserved": torch.cuda.max_memory_reserved(),
                                   "free_at_end": torch.cuda.mem_get_info()[0]})
            records.append(times)
            print(json.dumps({"round": r + 1, "ms": times}), flush=True)
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), raw_bytes=LARGE_N,
                      raw_sha256=digest, batch=BATCH, context=CONTEXT, rounds=rounds, steps_per_round=steps,
                      staging_volume_to_ssd_s=stage_s, preload_local_file_to_device_s=preload_s,
                      source_prior_bytes=features.prior.nbytes, source_match_bytes=features.match.nbytes,
                      allocated_compact_cache_bytes=prior.nbytes + matches.nbytes, device_bytes=total_device,
                      free_before_preload_bytes=free_before, free_after_preload_bytes=free_loaded,
                      measured_resident_memory_bytes=memory, exact_batch_and_tail=True,
                      measured_round_ms=records, median_update_ms={k: median(r[k] for r in records)
                                                                  for k in ("stream", "resident")})
        (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)
        runs.commit()


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure_prefetch(run_name: str, rounds: int = 8, steps: int = 96, fresh_only: bool = False,
                     wait_depth: bool = False) -> None:
    """Profile bounded prefetch with shared or disjoint shuffled windows."""
    import hashlib
    import io

    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import numpy as np
    import torch
    import torch.nn.functional as F
    from experiments.byte_transformer.loop_feature_prefetch import PrefetchedLoopBatches
    from experiments.byte_transformer.loop_ppmd_match import BATCH, CONTEXT, LARGE_N, load_split
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr

    if rounds not in (4, 8) or not 32 <= steps <= 160:
        raise ValueError("Use 4 or 8 balanced rounds and 32–160 updates per arm")
    device = torch.device("cuda")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    src = root / "mahoney_features/cmix-neif-v2-raw100m-v1/train"
    ckpt = root / "byte_transformer/loop-ppmd-match-100mb-1ep-cold-20261205T0043Z/trained.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = ByteTransformer(**saved["config"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    opt = make_optimizer(model, "anvil2-only", total_steps=30520, cautious_decay=True)
    opt.param_groups[0]["step"] = 1000
    forward = torch.compile(model, fullgraph=True, dynamic=False)
    with TemporaryDirectory() as tmp:
        print("Staging full training cache to local SSD", flush=True)
        start = perf_counter()
        directory = Path(shutil.copytree(src, Path(tmp) / "train"))
        staging_s = perf_counter() - start
        x, y, features, digest = load_split(Path(REMOTE) / "data/enwik9", directory, 900_000_000, LARGE_N, device)
        features.byte_lookup = features.byte_lookup.to(device)
        order = np.random.default_rng(42).permutation(LARGE_N // CONTEXT)
        arms = ["stream", "depth4"] if fresh_only else ["stream", "depth2", "gpu_ready", "depth4"]
        depths = {"depth4": 4} if fresh_only else {"depth2": 2, "depth4": 4}

        def step(idx: torch.Tensor, kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
            opt.param_groups[0]["lr"] = update_lr("exp", opt.param_groups[0]["step"] + 1, 30520)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(x[idx], **kwargs)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            return loss.detach()

        print("Checking shuffled features, queue wraparound and partial rows", flush=True)
        check_ids = np.concatenate((order[:6 * BATCH + 2], [len(x) - 1]))
        with torch.no_grad():
            for depth in depths.values():
                with PrefetchedLoopBatches(features, check_ids, BATCH, CONTEXT, device, depth=depth) as batches:
                    seen = 0
                    for idx, produced in batches:
                        ids = check_ids[seen:seen + BATCH]
                        torch.testing.assert_close(idx.cpu(), torch.from_numpy(ids), atol=0, rtol=0)
                        expected = features.batch(ids, CONTEXT, device)
                        for key in expected:
                            torch.testing.assert_close(produced[key], expected[key], atol=0, rtol=0)
                        if seen == 0 or len(idx) < BATCH:
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                torch.testing.assert_close(model(x[idx], **produced), model(x[idx], **expected),
                                                           atol=0, rtol=0)
                        seen += len(idx)
                    if seen != len(check_ids):
                        raise RuntimeError("Queue dropped rows")
        print("Warming compiled training and prefetch paths", flush=True)
        warm = order[:8 * BATCH].reshape(-1, BATCH)
        for ids in warm:
            step(torch.as_tensor(ids, device=device), features.batch(ids, CONTEXT, device))
        for depth in depths.values():
            with PrefetchedLoopBatches(features, warm.flatten(), BATCH, CONTEXT, device, depth=depth) as batches:
                for idx, kwargs in batches:
                    step(idx, kwargs)
        torch.cuda.synchronize()
        with io.BytesIO() as saved_state:
            torch.save((model.state_dict(), opt.state_dict()), saved_state)
            saved_state.seek(0)
            weights, opt_state = torch.load(saved_state, map_location="cpu", weights_only=True)
        if wait_depth:
            from experiments.byte_transformer.loop_feature_prefetch import PrefetchWaitTrace

            sizes = (4, 156)
            trim = max(sizes)
            nr_timed, nr_traced = 512, 768
            next_row = len(warm) * BATCH
            timings, traced = [], {}
            for r in range(5):
                # Reserve separate windows for every arm, including instrumented blocks.
                # Four uninstrumented rounds alternate AB/BA. Trace the last round separately.
                instrument = r == 4
                count = nr_traced if instrument else nr_timed
                row_times = {}
                for depth in sizes if r % 2 == 0 else reversed(sizes):
                    block = order[next_row:next_row + count * BATCH]
                    next_row += count * BATCH
                    if len(block) != count * BATCH:
                        raise RuntimeError("Ran out of fresh windows")
                    model.load_state_dict(weights)
                    opt.load_state_dict(opt_state)
                    opt.zero_grad(set_to_none=True)
                    trace = PrefetchWaitTrace() if instrument else None
                    step_ends = [torch.cuda.Event(enable_timing=True) for _ in range(count)] if instrument else []
                    boundaries = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    torch.cuda.synchronize()
                    t = perf_counter()
                    with PrefetchedLoopBatches(features, block, BATCH, CONTEXT, device,
                                               depth=depth, wait_trace=trace) as batches:
                        init_ms = 1000 * (perf_counter() - t)
                        boundaries[0].record()
                        for j, (idx, kwargs) in enumerate(batches, 1):
                            loss = step(idx, kwargs)
                            if instrument:
                                step_ends[j - 1].record()
                            if j == trim:
                                boundaries[1].record()
                            if j == count - trim:
                                boundaries[2].record()
                        boundaries[3].record()
                    torch.cuda.synchronize()
                    wall_s = perf_counter() - t
                    if j != count or not math.isfinite(loss.item()):
                        raise RuntimeError("Incomplete or nonfinite measured block")
                    row_times[str(depth)] = dict(
                        wall_ms_per_step=1000 * wall_s / count, init_ms=init_ms,
                        first_ms_per_step=boundaries[0].elapsed_time(boundaries[1]) / trim,
                        steady_ms_per_step=boundaries[1].elapsed_time(boundaries[2]) / (count - 2 * trim),
                        last_ms_per_step=boundaries[2].elapsed_time(boundaries[3]) / trim)
                    if trace is not None:
                        events = trace.measurements(step_ends)
                        if len(events) != count:
                            raise RuntimeError("Timing trace omitted updates")
                        # Keep all samples for outliers; summarize only the pipeline interior.
                        interior = events[trim:count - trim]
                        stats = {}
                        for key in interior[0]:
                            series = np.array([v[key] for v in interior])
                            stats[key] = dict(mean=float(series.mean()), median=float(np.median(series)),
                                              p95=float(np.percentile(series, 95)), max=float(series.max()),
                                              count_over_0p05ms=int((series > .05).sum()),
                                              count_over_0p5ms=int((series > .5).sum()))
                        traced[str(depth)] = dict(timing=row_times[str(depth)], interior_summary=stats,
                                                  all_batch_events=events)
                print(json.dumps({"round": r + 1, "instrumented": instrument, "timing": row_times}), flush=True)
                if not instrument:
                    timings.append(row_times)
            compact_bytes = BATCH * CONTEXT * (features.prior.shape[1] * features.prior.itemsize + 2)
            result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), raw_sha256=digest,
                          cache_staging_seconds=staging_s, batch=BATCH, context=CONTEXT, depths=sizes,
                          fixed_checkpoint_shuffle_seed=42, uninstrumented_steps_per_arm_round=nr_timed,
                          instrumented_steps_per_arm=nr_traced, interior_trim_each_end_steps=trim,
                          distinct_windows_used=next_row - len(warm) * BATCH,
                          ring_bytes_per_side={str(d): d * compact_bytes for d in sizes},
                          uninstrumented_rounds=timings, traced=traced,
                          median_uninstrumented_ms={str(d): {key: median(r[str(d)][key] for r in timings)
                                                             for key in timings[0][str(d)]} for d in sizes},
                          note="CUDA event pairs delimit startup, steady and end regions in throughput runs. "
                               "Detailed timestamps are collected in a separate run for each depth. Filesystem page "
                               "caching and read-ahead remain enabled. Threshold counts exclude the edge regions.")
            (out / "wait_depth.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
            runs.commit()
            return
        repeat_check = None
        if fresh_only:
            # Reuse warmup windows for an independent precision check so timed windows remain untouched.
            repeated = np.tile(warm, (4, 1))
            loss_reference = None
            weight_reference = None
            repeat_check = {}
            for run in ("stream", "stream_repeat", "depth4"):
                model.load_state_dict(weights)
                opt.load_state_dict(opt_state)
                opt.zero_grad(set_to_none=True)
                if run == "depth4":
                    with PrefetchedLoopBatches(features, repeated.reshape(-1), BATCH, CONTEXT, device,
                                               depth=4) as batches:
                        sequence = [step(idx, kwargs) for idx, kwargs in batches]
                else:
                    sequence = []
                    for ids in repeated:
                        kwargs = features.batch(ids, CONTEXT, device)
                        sequence.append(step(torch.as_tensor(ids, device=device), kwargs))
                loss_values = torch.stack(sequence).cpu()
                weight_values = [p.detach().cpu() for p in model.parameters()]
                if loss_reference is None:
                    loss_reference, weight_reference = loss_values, weight_values
                else:
                    repeat_check[run] = dict(steps=len(repeated),
                                             max_abs_loss_delta=(loss_values - loss_reference).abs().max().item(),
                                             max_abs_weight_delta=max((a-b).abs().max().item() for a, b in
                                                                      zip(weight_values, weight_reference, strict=True)))
            print(json.dumps({"repeated_warm_windows": repeat_check}), flush=True)
        records = []
        next_fresh_row = len(warm) * BATCH
        for r in range(rounds):
            rows_per_block = steps * BATCH
            start_row = len(warm) * BATCH + r * rows_per_block
            times, losses, final_weights = {}, {}, {}
            row_hashes = {}
            # Balance first access to each new set of mmap pages and ordering effects.
            if fresh_only:
                scheduled = list(reversed(arms)) if r % 2 else arms
            else:
                scheduled = arms if r < 4 else list(reversed(arms))
                scheduled = scheduled[r % 4:] + scheduled[:r % 4]
            for arm in scheduled:
                if fresh_only:
                    start_row = next_fresh_row
                    next_fresh_row += rows_per_block
                rows = order[start_row:start_row + rows_per_block].reshape(steps, BATCH)
                row_hashes[arm] = hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest()
                model.load_state_dict(weights)
                opt.load_state_dict(opt_state)
                opt.zero_grad(set_to_none=True)
                ready = []
                if arm == "gpu_ready":
                    indices = torch.as_tensor(rows, device=device)
                    ready = [(indices[i], features.batch(ids, CONTEXT, device)) for i, ids in enumerate(rows)]
                torch.cuda.synchronize()
                t = perf_counter()
                seq = []
                if arm in depths:
                    with PrefetchedLoopBatches(features, rows.reshape(-1), BATCH, CONTEXT, device,
                                               depth=depths[arm]) as batches:
                        for idx, kwargs in batches:
                            seq.append(step(idx, kwargs))
                elif arm == "stream":
                    for ids in rows:
                        kwargs = features.batch(ids, CONTEXT, device)
                        seq.append(step(torch.as_tensor(ids, device=device), kwargs))
                else:
                    for idx, kwargs in ready:
                        seq.append(step(idx, kwargs))
                torch.cuda.synchronize()
                times[arm] = 1000 * (perf_counter() - t) / steps
                if len(seq) != steps:
                    raise RuntimeError("Unexpected number of optimizer updates")
                losses[arm] = torch.stack(seq).cpu()
                if not losses[arm].isfinite().all():
                    raise FloatingPointError(arm)
                if not fresh_only:
                    final_weights[arm] = [p.detach().cpu() for p in model.parameters()]
                del ready
            record = dict(order=scheduled, update_ms=times, window_order_sha256=row_hashes)
            if not fresh_only:
                record["max_abs_loss_delta_vs_stream"] = {
                    a: (losses[a] - losses["stream"]).abs().max().item() for a in arms}
                record["max_abs_weight_delta_vs_stream"] = {
                    arm: max((a - b).abs().max().item() for a, b in
                             zip(final_weights[arm], final_weights["stream"], strict=True)) for arm in arms}
            records.append(record)
            print(json.dumps(records[-1]), flush=True)
        compact_bytes = BATCH * CONTEXT * (features.prior.shape[1] * features.prior.itemsize + 2)
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), raw_sha256=digest,
                      raw_bytes=LARGE_N, batch=BATCH, context=CONTEXT, rounds=rounds, steps_per_arm_per_round=steps,
                      cache_staging_seconds=staging_s, compact_bytes_per_full_batch=compact_bytes, fresh_only=fresh_only,
                      unique_measured_rows=(next_fresh_row - len(warm) * BATCH if fresh_only else rounds * steps * BATCH),
                      ring_bytes_per_side={a: d * compact_bytes for a, d in depths.items()},
                      exact_features_order_and_partial_rows=True, exact_forward_logits=True, round_data=records,
                      repeated_warm_windows=repeat_check,
                      median_step_ms={a: median(r["update_ms"][a] for r in records) for a in arms},
                      note="Timed prefetch includes constructing, filling and draining each bounded queue. "
                           "The OS page cache and filesystem readahead are enabled. " + (
                               "Every timed arm gets a distinct block of the global permutation; each window is "
                               "gathered exactly once across all rounds, excluding separate warmup and checks."
                               if fresh_only else "Each arm sees the same row set within a round, in rotating order."))
        (out / "timings.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        runs.commit()
        print(json.dumps(result["median_step_ms"]), flush=True)


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure_adapter_fusion(run_name: str, rounds: int = 6, steps: int = 64,
                           group_adapters: bool = False) -> None:
    """Paired eager/fused ANVIL with identical starting state and real shuffled feature batches."""
    from contextlib import nullcontext
    from functools import partial
    from itertools import permutations
    from typing import Any

    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import numpy as np
    import torch
    from torch.nn import functional as F
    from experiments.byte_transformer.fused_adapter_anvil import enable_fused_adapter_anvil
    from experiments.byte_transformer.loop_feature_prefetch import PrefetchedLoopBatches
    from experiments.byte_transformer.loop_ppmd_match import BATCH, CONTEXT, LARGE_N, SMOKE_BYTES, load_split, streamed_batches
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr
    from experiments.byte_transformer.validate_adapter_anvil import ADAPTERS, validate_adapter_anvil

    if rounds not in (4, 6, 8) or not 32 <= steps <= 128:
        raise ValueError("Use 4, 6 or 8 paired rounds of 32 to 128 updates")
    if group_adapters and rounds != 6:
        raise ValueError("The three-arm benchmark uses six rounds to balance all six possible orders")
    device = torch.device("cuda")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    src = root / "mahoney_features/cmix-neif-v2-raw100m-v1"
    corpus_path = Path(REMOTE) / "data/enwik9"
    ckpt = root / "byte_transformer/loop-ppmd-match-100mb-1ep-cold-20261205T0043Z/trained.pt"
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = ByteTransformer(**saved["config"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    horizon = 30520
    make_eager = partial(make_optimizer, name="anvil2-only", total_steps=horizon, cautious_decay=True)
    eager = make_eager(model)

    def candidate(module: torch.nn.Module, *, fuse_gate: bool = False, grouped: bool = False) -> torch.optim.Optimizer:
        opt = make_eager(module)
        enable_fused_adapter_anvil(opt, fuse_gate=fuse_gate, group_adapters=grouped)
        return opt

    def persist(filename: str, report: dict[str, Any]) -> None:
        (out / filename).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        runs.commit()

    def backward(forward: torch.nn.Module, x: torch.Tensor, y: torch.Tensor,
                 kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(forward(x, **kwargs).float().flatten(0, 1), y.flatten())
        loss.backward()
        return loss.detach()

    def scheduled_step(opt: torch.optim.Optimizer) -> None:
        for group in opt.param_groups:
            group["lr"] = update_lr("exp", group["step"] + 1, horizon)
        opt.step()

    x, y, features, smoke_digest = load_split(corpus_path, src / "smoke", 900_000_000, SMOKE_BYTES, device)
    ids = np.random.default_rng(42).permutation(SMOKE_BYTES // CONTEXT)[:BATCH]
    idx, kwargs = next(streamed_batches(features, ids, device))
    loss = backward(model, x[idx], y[idx], kwargs)
    checks = {}
    candidates = ({"per_matrix": candidate, "grouped": partial(candidate, grouped=True)} if group_adapters
                  else {"gate_kernel": partial(candidate, fuse_gate=True), "gate_graph": candidate})
    for label, factory in candidates.items():
        checks[label] = validate_adapter_anvil(model, make_eager, factory, group_adapters=(label == "grouped"))
        persist("validation.json", checks)
        print(json.dumps({label: {k: checks[label][k] for k in ("passed", "exact", "per_adapter_max_abs")}}), flush=True)
        if checks[label]["exact"] and not group_adapters:
            break
    eligible = [name for name, check in checks.items() if check["passed"]]
    if not eligible or (group_adapters and len(eligible) != len(candidates)):
        raise RuntimeError(f"Adapter preflight failed; see {out / 'validation.json'}")
    selected = "grouped" if group_adapters else max(eligible, key=lambda name: checks[name]["exact"])
    target_arm = selected if group_adapters else "fused"
    arms = {"eager": eager, target_arm: candidates[selected](model)}
    if group_adapters:
        arms["per_matrix"] = candidate(model)
    arm_orders = tuple(permutations(arms))
    forward = torch.compile(model, fullgraph=True, dynamic=False)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    fixed_grads = {p: p.grad.clone() for p in model.parameters() if p.grad is not None}
    adapter_params = {model.get_parameter(f"{name}.weight") for name in ADAPTERS}
    eager.param_groups[0]["step"] = 1000
    for _ in range(4):
        scheduled_step(eager)
    # Preserve tensor addresses after graph capture, including the lane that changes in-place during replay.
    start_step = eager.param_groups[0]["step"]
    weights = {p: p.detach().clone() for p in fixed_grads}
    state = {p: {k: v.clone() for k, v in eager.state[p].items()} for p in fixed_grads}
    for opt in arms.values():
        if opt is not eager:
            for p in fixed_grads:
                opt.state[p] = {k: v.clone() for k, v in state[p].items()}

    @torch.no_grad()
    def restore(opt: torch.optim.Optimizer) -> None:
        for p in fixed_grads:
            p.copy_(weights[p])
            for key, value in state[p].items():
                opt.state[p][key].copy_(value)
            p.grad = fixed_grads[p]
        opt.param_groups[0]["step"] = start_step

    def train_batch(opt: torch.optim.Optimizer, index: torch.Tensor,
                    features_kw: dict[str, torch.Tensor]) -> torch.Tensor:
        value = backward(forward, x[index], y[index], features_kw)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        scheduled_step(opt)
        return value

    print(f"Warming compiled forward/backward and optimizer paths {list(arms)}", flush=True)
    for opt in arms.values():
        restore(opt)
        for _ in range(4):
            train_batch(opt, idx, kwargs)
    torch.cuda.synchronize()
    modes = (("adapters_only",) if group_adapters else ()) + ("optimizer", "gpu_ready", "prefetch4")
    records: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), config=saved["config"],
                  checkpoint=ckpt.parent.name, batch=BATCH, context=CONTEXT, rounds=rounds,
                  steps_per_block=steps, starting_optimizer_step=start_step, selected_backend=selected,
                  group_adapters=group_adapters,
                  optimizer_schedule_horizon=horizon, reference_gradient_data_sha256=smoke_digest,
                  reference_loss=loss.item(), validation=checks, round_data=records,
                  note="Optimizer-only uses fixed global-norm-clipped real gradients. Each paired full-update "
                       "block uses identical rows and checkpoint-derived model and optimizer state. GPU-ready "
                       "excludes input preparation. Prefetch4 includes queue setup, fill and drain; the "
                       "later arms can benefit from OS page cache, so arm order is balanced.")
    with TemporaryDirectory() as tmp:
        print("Staging the full cache to local SSD", flush=True)
        t = perf_counter()
        directory = Path(shutil.copytree(src / "train", Path(tmp) / "train"))
        result["staging_seconds"] = perf_counter() - t
        x, y, features, result["train_sha256"] = load_split(corpus_path, directory, 900_000_000, LARGE_N, device)
        features.byte_lookup = features.byte_lookup.to(device)
        order = np.random.default_rng(4242).permutation(LARGE_N // CONTEXT)
        block_rows = steps * BATCH
        for mode_index, mode in enumerate(modes):
            for r in range(rounds):
                offset = ((rounds if mode == "prefetch4" else 0) + r) * block_rows
                block = order[offset:offset + block_rows]
                ready = list(streamed_batches(features, block, device)) if mode == "gpu_ready" else []
                times, losses = {}, {}
                labels = arm_orders[(r + mode_index) % len(arm_orders)]
                for label in labels:
                    opt = arms[label]
                    restore(opt)
                    if mode == "adapters_only":
                        for p in fixed_grads.keys() - adapter_params:
                            p.grad = None
                    observed = []
                    torch.cuda.synchronize()
                    t = perf_counter()
                    if mode in ("adapters_only", "optimizer"):
                        for _ in range(steps):
                            scheduled_step(opt)
                    else:
                        batches = (PrefetchedLoopBatches(features, block, BATCH, CONTEXT, device, depth=4)
                                   if mode == "prefetch4" else nullcontext(ready))
                        with batches as batches_iter:
                            for idx, kwargs in batches_iter:
                                observed.append(train_batch(opt, idx, kwargs))
                    torch.cuda.synchronize()
                    times[label] = 1000 * (perf_counter() - t) / steps
                    if observed:
                        losses[label] = torch.stack(observed)
                        if len(observed) != steps or not losses[label].isfinite().all():
                            raise RuntimeError(f"Invalid loss trajectory for {mode}/{label}")
                row = dict(order=labels, step_ms=times, saved_ms=times["eager"] - times[target_arm],
                           saved_pct=100 * (1 - times[target_arm] / times["eager"]))
                if group_adapters:
                    row["grouping_saved_ms"] = times["per_matrix"] - times["grouped"]
                    row["grouping_saved_pct"] = 100 * (1 - times["grouped"] / times["per_matrix"])
                if losses:
                    row["max_abs_loss_delta_nats"] = (losses["eager"] - losses[target_arm]).abs().max().item()
                    if group_adapters:
                        row["max_abs_loss_delta_vs_per_matrix_nats"] = (losses["per_matrix"] - losses["grouped"]).abs().max().item()
                records[mode].append(row)
                print(json.dumps({"mode": mode, "round": r + 1, **row}), flush=True)
                del ready
            persist("fusion.json", result)
    result["summary"] = {mode: dict(median_ms={a: median(row["step_ms"][a] for row in rows) for a in arms},
                                    paired_median_saved_ms=median(row["saved_ms"] for row in rows),
                                    paired_median_saved_pct=median(row["saved_pct"] for row in rows))
                         for mode, rows in records.items()}
    if group_adapters:
        for mode, rows in records.items():
            result["summary"][mode].update(paired_median_grouping_saved_ms=median(row["grouping_saved_ms"] for row in rows),
                                           paired_median_grouping_saved_pct=median(row["grouping_saved_pct"] for row in rows))
    persist("fusion.json", result)
    print(json.dumps(result["summary"]), flush=True)


def _qk_clip_activity(model: ByteTransformer, data: Split, byte_count: int, context: int, batch: int) -> dict:
    """Count pre-clip token/head norms over evenly spaced complete evaluation windows."""
    from contextlib import ExitStack

    import numpy as np
    import torch

    x, _, features, _ = data
    n_full = byte_count // context
    rows = np.linspace(0, n_full - 1, num=min(n_full, 256), dtype=np.int64)
    blocks = {block.qkv: block for block in model.blocks}
    visits = []
    visit_order = []
    totals = None

    def count(module: torch.nn.Module, args: tuple[torch.Tensor, ...], projected: torch.Tensor) -> None:
        block = blocks[module]
        head_dim = block.width // block.heads
        q, k, _ = projected.reshape(*projected.shape[:2], 3, block.heads, head_dim).unbind(-3)
        if hasattr(block, "qk_query_scale"):
            q = q * block.qk_query_scale
        cap2 = 4 * head_dim
        visits.append(torch.stack(((q.float().square().sum(-1) > cap2).sum(),
                                   (k.float().square().sum(-1) > cap2).sum())))
        visit_order.append(block)

    with torch.inference_mode(), ExitStack() as hooks:
        for module in blocks:
            hooks.callback(module.register_forward_hook(count).remove)
        for group in np.array_split(rows, math.ceil(len(rows) / batch)):
            visits.clear()
            visit_order.clear()
            model(x[group], **features.batch(group, context, x.device))
            counts = torch.stack(visits)
            totals = counts if totals is None else totals + counts
    tokens_per_visit = len(rows) * context * model.blocks[0].heads
    reports = []
    for i, (block, (q_count, k_count)) in enumerate(zip(visit_order, totals.tolist(), strict=True)):
        reports.append(dict(visit=i, block=list(model.blocks).index(block), query_over_cap=q_count,
                            key_over_cap=k_count, head_vectors=tokens_per_visit,
                            query_fraction=q_count / tokens_per_visit, key_fraction=k_count / tokens_per_visit))
    gains = {}
    for i, block in enumerate(model.blocks):
        if hasattr(block, "qk_query_scale"):
            gain = block.qk_query_scale.detach().float()
            gains[str(i)] = dict(rms=gain.square().mean().sqrt().item(), minimum=gain.min().item(),
                                 maximum=gain.max().item())
    total_heads = len(reports) * tokens_per_visit
    return dict(windows=len(rows), bytes=len(rows) * context, eval_dtype="float32",
                cap=2 * math.sqrt(model.blocks[0].width // model.blocks[0].heads), head_vectors=total_heads,
                query_fraction=sum(r["query_over_cap"] for r in reports) / total_heads,
                key_fraction=sum(r["key_over_cap"] for r in reports) / total_heads, visits=reports, gains=gains)


@app.function(image=worker_image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288,
              timeout=1800, retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def measure_fused_epoch(run_name: str, block_attention_residuals: bool = False, qk_l2_norm: bool = False) -> None:
    """Compare shared loops for one complete epoch per arm on the same worker."""
    import hashlib
    from contextlib import nullcontext
    from itertools import permutations

    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    import numpy as np
    import torch
    from torch.nn import functional as F
    from experiments.byte_transformer.fused_adapter_anvil import enable_fused_adapter_anvil
    from experiments.byte_transformer.loop_feature_prefetch import PrefetchedLoopBatches
    from experiments.byte_transformer.loop_ppmd_match import (
        BASE_CONFIG, BATCH, CONTEXT, LARGE_N, N, PRECEDING_OFFSET, load_split, score,
    )
    from experiments.byte_transformer.model import ByteTransformer
    from experiments.byte_transformer.optimizers import make_optimizer
    from experiments.byte_transformer.train import update_lr

    if block_attention_residuals and qk_l2_norm:
        raise ValueError("Choose one architecture change per paired comparison")
    root = Path(REMOTE) / "runs"
    out = root / "byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    source = root / "mahoney_features/cmix-neif-v2-raw100m-v1"
    device = torch.device("cuda")
    rounds = 6
    hybrid = dict(BASE_CONFIG, ppmd_match=True)
    if qk_l2_norm:
        configs = {"fused_prefetch4": hybrid, "inkling_clip": dict(hybrid, qk_l2_mode="inkling_clip"),
                   "unit": dict(hybrid, qk_l2_mode="unit")}
        overhead_key = "qk_l2_time_overhead_pct"
    elif block_attention_residuals:
        configs = {"fused_prefetch4": hybrid, "block_attention_residuals": dict(
            hybrid, block_attention_residuals=True, attn_res_block_size=2)}
        overhead_key = "block_attention_time_overhead_pct"
    else:
        configs = {"byte_only": BASE_CONFIG, "fused_prefetch4": hybrid}
        overhead_key = "feature_time_overhead_pct"
    baseline, *variants = configs
    models, forwards, opts = {}, {}, {}
    epoch_steps = math.ceil(LARGE_N / (BATCH * CONTEXT))
    horizon = 5 * epoch_steps
    for name, config in configs.items():
        torch.manual_seed(42)
        model = ByteTransformer(**config).to(device)
        if name != baseline:
            shared = models[baseline].state_dict()
            state = model.state_dict()
            model.load_state_dict({**state, **shared}, strict=True)
            if qk_l2_norm:
                expected = {f"blocks.{i}.qk_query_scale" for i in range(len(model.blocks))} if name == "inkling_clip" else set()
                if state.keys() - shared.keys() != expected:
                    raise ValueError(f"Unexpected Q/K parameters for {name}")
                if not all(torch.equal(v, state[k]) for k, v in shared.items()):
                    raise RuntimeError(f"Shared parameters differ at initialization for {name}")
        opt = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
        if config.get("ppmd_match"):
            enable_fused_adapter_anvil(opt, group_adapters=True)
        models[name], opts[name] = model, opt
        forwards[name] = torch.compile(model, fullgraph=True, dynamic=False)

    new_params = {}
    if block_attention_residuals:
        shared = dict(models[baseline].named_parameters())
        new_params = {name: p for name, p in models[variants[0]].named_parameters() if name not in shared}
        if not new_params or not all("attn_res" in name and p.requires_grad for name, p in new_params.items()):
            raise ValueError("Expected only trainable residual-attention queries to be added")
    initial_new_params = {name: p.detach().clone() for name, p in new_params.items()}

    with TemporaryDirectory() as tmp:
        print("Staging the compact feature cache to local SSD", flush=True)
        start = perf_counter()
        directory = Path(shutil.copytree(source / "train", Path(tmp) / "train"))
        staging = perf_counter() - start
        corpus_path = Path(REMOTE) / "data/enwik9"
        training = load_split(corpus_path, directory, PRECEDING_OFFSET + N, LARGE_N, device)
        x, y, features, digest = training
        features.byte_lookup = features.byte_lookup.to(device)

        def update(name: str, idx: torch.Tensor, kwargs: dict[str, torch.Tensor]) -> torch.Tensor:
            model, opt = models[name], opts[name]
            group = opt.param_groups[0]
            group["lr"] = update_lr("exp", group["step"] + 1, horizon)
            opt.zero_grad(set_to_none=True)
            forward = forwards[name] if len(idx) == BATCH else model
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(forward(x[idx], **kwargs).float().flatten(0, 1), y[idx].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            return loss.detach()

        print("Warming compilation and ANVIL, then restoring cold weights and state", flush=True)
        start = perf_counter()
        warm = np.arange(BATCH)
        idx = torch.as_tensor(warm, device=device)
        kwargs = features.batch(warm, CONTEXT, device)
        for name, model in models.items():
            cold = {key: value.clone() for key, value in model.state_dict().items()}
            for t in (0, 1, 514, 515):
                opts[name].param_groups[0]["step"] = t
                loss = update(name, idx, {} if name == "byte_only" else kwargs)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite warmup loss for {name}")
            model.load_state_dict(cold, strict=True)
            opts[name].zero_grad(set_to_none=True)
            for state in opts[name].state.values():
                for buf in state.values():
                    buf.zero_()
            opts[name].param_groups[0]["step"] = 0
        torch.cuda.synchronize()
        warmup = perf_counter() - start
        order = np.random.default_rng(42).permutation(len(y))
        order_gpu = torch.as_tensor(order, device=device)
        block_bounds = np.linspace(0, epoch_steps, rounds + 1, dtype=int)
        arm_orders = list(permutations(configs))
        round_times = []
        for r, (lo, hi) in enumerate(zip(block_bounds[:-1], block_bounds[1:], strict=True)):
            i, j = int(lo) * BATCH, int(hi) * BATCH
            row = {"first_step": int(lo + 1), "last_step": int(hi), "windows": len(order[i:j]), "seconds": {}}
            labels = arm_orders[r % len(arm_orders)]
            row["order"] = labels
            for name in labels:
                torch.cuda.synchronize()
                start = perf_counter()
                batches = (nullcontext((ids, {}) for ids in order_gpu[i:j].split(BATCH)) if name == "byte_only"
                           else PrefetchedLoopBatches(features, order[i:j], BATCH, CONTEXT, device, depth=4))
                with batches as stream:
                    for idx, kw in stream:
                        loss = update(name, idx, kw)
                torch.cuda.synchronize()
                row["seconds"][name] = perf_counter() - start
                if opts[name].param_groups[0]["step"] != hi or not torch.isfinite(loss).item():
                    raise RuntimeError(f"Incomplete or nonfinite {name} at step {hi}")
            round_times.append(row)
            print(json.dumps(row), flush=True)
        seconds = {a: sum(row["seconds"][a] for row in round_times) for a in configs}
        overhead = {arm: 100 * (seconds[arm] / seconds[baseline] - 1) for arm in variants}
        result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), raw_bytes=LARGE_N,
                      raw_sha256=digest, batch=BATCH, context=CONTEXT, rounded_up_windows=len(y),
                      epoch_steps=epoch_steps, optimizer_schedule_horizon=horizon, seed=42,
                      order_sha256=hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
                      stage_seconds=staging, warmup_seconds=warmup, rounds=round_times,
                      train_seconds=seconds, step_ms={a: s * 1000 / epoch_steps for a, s in seconds.items()},
                      parameters={name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
                      configs=configs, **{overhead_key: overhead if qk_l2_norm else overhead[variants[0]]},
                      note="One full epoch per arm from identical cold shared weights. Six alternating blocks carry "
                           "forward all optimizer/model state. Training time for each hybrid includes six queue fills "
                           "and drains. It excludes compilation, warmup, staging, scoring and checkpoint writes.")
        if block_attention_residuals:
            result["new_parameter_change_l2"] = {
                name: (p.detach() - initial_new_params[name]).norm().item() for name, p in new_params.items()
            }
        (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        manifests = {split: json.loads((source / split / "manifest.json").read_text()) for split in ("train", "heldout")}
        for name, config in configs.items():
            destination = out / name
            destination.mkdir()
            saved = dict(config=config, model=models[name].state_dict(), train_precision="bf16",
                         optimizer="anvil2-only", epoch=1, variant="rope-loop")
            if config.get("ppmd_match"):
                saved.update(variant="rope-loop-ppmd-match", feature_manifests=manifests)
            if config.get("block_attention_residuals"):
                saved["variant"] = "rope-loop-ppmd-match-block-attention-residuals"
            if config.get("qk_l2_mode"):
                saved["variant"] = f"rope-loop-ppmd-match-qk-{config['qk_l2_mode']}"
            torch.save(saved, destination / "trained.pt")
        runs.commit()
        print(json.dumps({"seconds": seconds, "overhead_pct": result[overhead_key]}), flush=True)
        if block_attention_residuals or qk_l2_norm:
            held_dir = Path(shutil.copytree(source / "heldout", Path(tmp) / "heldout"))
            heldout = load_split(corpus_path, held_dir, PRECEDING_OFFSET, N, device)
            result.update(heldout_bytes=N, heldout_sha256=heldout[3], eval_precision="fp32", scores={})
            for name, model in models.items():
                start = perf_counter()
                heldout_bpb = score(model, heldout, N)
                train_bpb = score(model, training, LARGE_N)
                if not all(math.isfinite(v) for v in (heldout_bpb, train_bpb)):
                    raise FloatingPointError(f"Nonfinite frozen checkpoint score for {name}")
                result["scores"][name] = dict(train_bpb=train_bpb, heldout_bpb=heldout_bpb,
                                              score_seconds=perf_counter() - start)
                print(json.dumps({"arm": name, **result["scores"][name]}), flush=True)
                (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                runs.commit()
            if qk_l2_norm:
                result["clip_activity"] = {
                    name: _qk_clip_activity(models[name], heldout, N, CONTEXT, BATCH)
                    for name in (baseline, "inkling_clip")
                }
                (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                runs.commit()
                print(json.dumps(result["clip_activity"]), flush=True)
                return
            candidate = variants[0]
            with torch.no_grad():
                learned = {key: p.detach().clone() for key, p in new_params.items()}
                try:
                    for p in new_params.values():
                        p.zero_()
                    uniform = score(models[candidate], heldout, N)
                finally:
                    for key, p in new_params.items():
                        p.copy_(learned[key])
            if not math.isfinite(uniform):
                raise FloatingPointError("Nonfinite held-out score with uniform depth reads")
            result["uniform_depth_reads"] = dict(
                heldout_bpb=uniform, delta_from_learned_bpb=uniform - result["scores"][candidate]["heldout_bpb"],
                learned_query_l2={key: v.norm().item() for key, v in learned.items()},
            )
            (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            runs.commit()
            print(json.dumps(result["uniform_depth_reads"]), flush=True)
