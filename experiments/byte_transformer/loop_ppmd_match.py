"""Train the width-256 shared loop with precomputed, target-aligned PPMd and match inputs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.hnet.memorize import build_xy
from .bench_qkda_epoch import BATCH, CONFIG, CONTEXT, LARGE_N, N, PRECEDING_OFFSET, clock
from .loop_classical_features import LoopClassicalFeatures
from .loop_feature_prefetch import PrefetchedLoopBatches
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train import update_lr

BASE_CONFIG = dict(CONFIG, mixer="attention", loop_middle=True)
SMOKE_BYTES = 131_073
Split = tuple[torch.Tensor, torch.Tensor, LoopClassicalFeatures, str]


def streamed_batches(features: LoopClassicalFeatures, order: np.ndarray,
                     device: torch.device) -> Iterator[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    for pos in range(0, len(order), BATCH):
        ids = order[pos:pos + BATCH]
        kwargs = features.batch(ids, CONTEXT, device)
        yield torch.as_tensor(ids, device=device), kwargs


def load_split(corpus: Path, feature_dir: Path, offset: int, count: int, device: torch.device) -> Split:
    with corpus.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(count)
    if len(raw) != count:
        raise ValueError(f"Corpus has fewer than {count} bytes at offset {offset}")
    features = LoopClassicalFeatures.open(feature_dir, raw, raw_offset=offset)
    x, y = build_xy(raw, CONTEXT, device)
    if (y != -100).sum().item() != count:
        raise ValueError("Window targets do not cover the complete raw slice")
    return x, y, features, hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def score(model: ByteTransformer, data: Split, count: int) -> float:
    model.eval()
    x, y, features, _ = data
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, len(x), BATCH):
        stop = min(start + BATCH, len(x))
        kwargs = features.batch(np.arange(start, stop), CONTEXT, x.device)
        logits = model(x[start:stop], **kwargs)
        total += F.cross_entropy(logits.flatten(0, 1), y[start:stop].flatten(), reduction="sum").double()
    return total.item() / (count * math.log(2))


@torch.inference_mode()
def feature_effects(model: ByteTransformer, data: Split) -> dict[str, float]:
    model.eval()
    x, _, features, _ = data
    x = x[:1]
    real = features.batch(np.array([0]), CONTEXT, x.device)
    actual = model(x, **real)
    neutral_prior = torch.full_like(real["ppmd_log_probs"], -math.log(256))
    no_prior = model(x, **dict(real, ppmd_log_probs=neutral_prior))
    no_match = model(x, **dict(real, match_byte=torch.full_like(real["match_byte"], 256),
                                match_length=torch.zeros_like(real["match_length"])))
    return {"uniform_prior_max_logit_change": (actual - no_prior).abs().max().item(),
            "no_match_max_logit_change": (actual - no_match).abs().max().item()}


def train(out: Path, corpus: Path, train_dir: Path, hold_dir: Path, epochs: int, smoke: bool,
          parent: Path | None, prefetch: int = 0, fuse_adapter_updates: bool = False,
          ffn_width: int | None = None, pilot_1mb: bool = False, layers: int = 4,
          loop_middle_pairs: bool = False) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if prefetch < 0:
        raise ValueError("prefetch must be nonnegative")
    if pilot_1mb and smoke:
        raise ValueError("Choose one slice size")
    device = torch.device("cuda")
    ntrain, nhold = (SMOKE_BYTES, SMOKE_BYTES) if smoke else (LARGE_N, N)
    if pilot_1mb:
        ntrain = nhold = 1_000_000
    train_offset = PRECEDING_OFFSET + N
    training = load_split(corpus, train_dir, train_offset, ntrain, device)
    heldout = load_split(corpus, hold_dir, PRECEDING_OFFSET, nhold, device)
    x, y, features, train_sha = training
    if pilot_1mb:
        # Touch the compact 1 MB slice before timing shuffled accesses to the mounted cache.
        for split in (features, heldout[2]):
            split.prior = split.prior.copy()
            split.match = split.match.copy()

    torch.manual_seed(42)
    config = dict(BASE_CONFIG, ppmd_match=True, layers=layers)
    if loop_middle_pairs:
        config["loop_middle_pairs"] = True
    if ffn_width is not None:
        config["ffn_width"] = ffn_width
    model = ByteTransformer(**config).to(device)
    parent_sha = None
    warm_start_max_diff = None
    warm_lr = None
    warm_lr_source = None
    if parent is not None:
        path = parent / "trained.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        parent_config = {key: value for key, value in config.items() if key != "ppmd_match"}
        if dict(checkpoint["config"]) != parent_config:
            raise ValueError("Warm start requires the matching byte-only loop architecture")
        baseline = ByteTransformer(**parent_config).to(device).eval()
        baseline.load_state_dict(checkpoint["model"], strict=True)
        model.load_state_dict({**model.state_dict(), **baseline.state_dict()}, strict=True)
        model.eval()
        probe = heldout[0][:1]
        batch = heldout[2].batch(np.array([0]), CONTEXT, device)
        with torch.inference_mode():
            warm_start_max_diff = (model(probe, **batch) - baseline(probe)).abs().max().item()
        if warm_start_max_diff != 0:
            raise ValueError(f"Warm-start logits changed before training: {warm_start_max_diff}")
        parent_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        summary_path = parent / "summary.json"
        parent_summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        if parent_summary.get("checkpoint_sha256", parent_sha) != parent_sha:
            raise ValueError("Parent summary and checkpoint hashes disagree")
        # Older portable checkpoints may omit the training summary. Use the
        # terminal LR of the loop's exponential schedule in that case.
        warm_lr = float(parent_summary.get("last_lr", 5e-5))
        warm_lr_source = "parent_summary.last_lr" if "last_lr" in parent_summary else "loop_terminal_default"
        if not math.isfinite(warm_lr) or warm_lr <= 0:
            raise ValueError("Parent terminal learning rate must be finite and positive")
        del baseline, checkpoint

    initial_heldout_bpb = score(model, heldout, nhold) if smoke and parent is not None else None
    rows = len(x)
    horizon = max(5, epochs) * math.ceil(LARGE_N / (CONTEXT * BATCH))
    optimizer = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
    if fuse_adapter_updates:
        from .fused_adapter_anvil import enable_fused_adapter_anvil

        enable_fused_adapter_anvil(optimizer, group_adapters=True)
    forward = model if smoke else torch.compile(model, fullgraph=True, dynamic=False)

    def update(idx: torch.Tensor, kwargs: dict[str, torch.Tensor], lr: float) -> torch.Tensor:
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = (forward if len(idx) == BATCH else model)(x[idx], **kwargs)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y[idx].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.detach()

    warmup_seconds = 0.0
    timed = pilot_1mb or ffn_width is not None or layers != BASE_CONFIG["layers"]
    if timed:
        print("Warming compiled training and ANVIL paths before timing", flush=True)
        start = clock()
        cold = {key: value.detach().clone() for key, value in model.state_dict().items()}
        ids = np.arange(BATCH)
        warm_kwargs = features.batch(ids, CONTEXT, device)
        warm_ids = torch.as_tensor(ids, device=device)
        for t in (0, 1, 514, 515):
            optimizer.param_groups[0]["step"] = t
            warm_loss = update(warm_ids, warm_kwargs, warm_lr or update_lr("exp", t + 1, horizon))
        if not torch.isfinite(warm_loss).item():
            raise FloatingPointError("Nonfinite warmup loss")
        model.load_state_dict(cold, strict=True)
        optimizer.zero_grad(set_to_none=True)
        for state in optimizer.state.values():
            for buf in state.values():
                buf.zero_()
        optimizer.param_groups[0]["step"] = 0
        del cold, warm_kwargs
        warmup_seconds = clock() - start
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(42)
    history = []
    step = 0
    result = dict(config=config, parameters=sum(p.numel() for p in model.parameters()),
                  gpu=torch.cuda.get_device_name(), seed=42, batch=BATCH, epochs=epochs,
                  layer_visits=model.loop_order,
                  train_bytes=ntrain, train_offset=train_offset, heldout_bytes=nhold, heldout_offset=PRECEDING_OFFSET,
                  optimizer="anvil2-only", cautious_decay=True, lr_schedule="constant" if warm_lr is not None else "exp",
                  initial_lr=warm_lr if warm_lr is not None else update_lr("exp", 1, horizon),
                  warm_start_lr_source=warm_lr_source, lr_schedule_horizon=None if warm_lr is not None else horizon,
                  anvil_schedule_horizon=horizon,
                  train_precision="bf16", eval_precision="fp32", full_batches_compiled=not smoke,
                  train_prefetch_depth=prefetch, fuse_adapter_updates=fuse_adapter_updates,
                  warmup_seconds=warmup_seconds,
                  parent=parent.name if parent else None, parent_sha256=parent_sha,
                  warm_start_max_logit_change=warm_start_max_diff, initial_heldout_bpb=initial_heldout_bpb,
                  train_sha256=train_sha, heldout_sha256=heldout[3], epoch_curve=history)
    manifest_bytes = {split: (directory / "manifest.json").read_bytes()
                      for split, directory in (("train", train_dir), ("heldout", hold_dir))}
    manifests = {split: json.loads(content) for split, content in manifest_bytes.items()}
    result["feature_manifest_sha256"] = {split: hashlib.sha256(content).hexdigest()
                                        for split, content in manifest_bytes.items()}
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(rows)
        start = clock()
        loader = (PrefetchedLoopBatches(features, order, BATCH, CONTEXT, device, depth=prefetch)
                  if prefetch else nullcontext(streamed_batches(features, order, device)))
        full_batches = rows // BATCH
        steady_start = steady_end = None
        with loader as batches:
            for batch_num, (idx, kwargs) in enumerate(batches, 1):
                step += 1
                lr = warm_lr if warm_lr is not None else update_lr("exp", step, horizon)
                loss = update(idx, kwargs, lr)
                if timed and batch_num == 8:
                    steady_start = clock()
                if timed and batch_num == full_batches:
                    steady_end = clock()
                if not smoke and (step == 1 or step % 1000 == 0):
                    batch_bpb = loss.detach().item() / math.log(2)
                    if not math.isfinite(batch_bpb):
                        raise FloatingPointError(f"Nonfinite loss at update {step}")
                    print(f"Update {step}, current batch {batch_bpb:.4f} bpb", flush=True)
        elapsed = clock() - start
        print(f"Epoch {epoch} trained in {elapsed:.1f}s, scoring the frozen checkpoint", flush=True)
        timing = {}
        if steady_start is not None and steady_end is not None and full_batches > 8:
            steady_seconds = (steady_end - steady_start) / (full_batches - 8)
            timing = dict(steady_full_step_ms=1000 * steady_seconds, steady_steps=full_batches - 8,
                          peak_training_allocated_bytes=torch.cuda.max_memory_allocated())
            if pilot_1mb:
                timing["estimated_100mb_train_seconds"] = steady_seconds * math.ceil(LARGE_N / (CONTEXT * BATCH))
            print(json.dumps(timing), flush=True)
        start = clock()
        row = dict(epoch=epoch, step=step, last_lr=lr, train_seconds=elapsed, train_bpb=score(model, training, ntrain),
                   heldout_bpb=score(model, heldout, nhold), order_sha256=hashlib.sha256(order.astype("<i8")).hexdigest(),
                   **timing)
        if not all(math.isfinite(row[key]) for key in ("train_bpb", "heldout_bpb")):
            raise FloatingPointError("Nonfinite checkpoint score")
        row["eval_seconds"] = clock() - start
        if smoke:
            effects = feature_effects(model, heldout)
            if not all(math.isfinite(v) and v > 0 for v in effects.values()):
                raise RuntimeError(f"Feature ablation did not alter the trained smoke model: {effects}")
            row.update(effects)
        history.append(row)
        print(json.dumps(row), flush=True)
        tmp = out / "trained.tmp"
        torch.save(dict(config=config, model=model.state_dict(), variant="rope-loop-ppmd-match",
                        train_precision="bf16", optimizer="anvil2-only", epoch=epoch,
                        feature_manifests=manifests), tmp)
        tmp.replace(out / "trained.pt")
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        tmp.replace(out / "summary.json")
    return result
