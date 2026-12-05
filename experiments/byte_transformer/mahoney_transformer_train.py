"""Train the published cmix-neif-2.0 neural component on causal raw-slice features."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

VOCAB, EDGE, PARAMETERS = 208, 216, 9_285_596
LOG2 = math.log(2)


@dataclass
class Features:
    tokens: np.ndarray
    match: np.ndarray
    prior: np.ndarray
    manifest: dict

    @classmethod
    def open(cls, directory: Path) -> Features:
        tokens = np.memmap(directory / "tokens.u8", dtype=np.uint8, mode="r")
        n = len(tokens)
        match_path, prior_path = directory / "match.u8", directory / "prior.f16"
        if match_path.stat().st_size != 2 * n or prior_path.stat().st_size != 2 * VOCAB * n:
            raise ValueError(f"Feature file sizes disagree in {directory}")
        return cls(
            tokens, np.memmap(match_path, mode="r", dtype=np.uint8, shape=(n, 2)),
            np.memmap(prior_path, mode="r", dtype="<f2", shape=(n, VOCAB)),
            json.loads((directory / "manifest.json").read_text()),
        )

    def batch(self, ids: np.ndarray, length: int, device: torch.device) -> tuple[dict, int]:
        # One target per raw byte, including the first byte and the partial last window.
        # PPMd and the match field at position i have seen precisely bytes before i.
        shape = (len(ids), length)
        target = np.zeros(shape, dtype=np.int64)
        match = np.zeros((*shape, 2), dtype=np.uint8)
        prior = np.empty((*shape, VOCAB), dtype=np.float16)
        mask = np.zeros(shape, dtype=bool)
        for j, row in enumerate(ids):
            start = int(row) * length
            n = min(length, len(self.tokens) - start)
            target[j, :n] = self.tokens[start:start + n]
            match[j, :n] = self.match[start:start + n]
            prior[j, :n] = self.prior[start:start + n]
            prior[j, n:] = 1 / VOCAB
            mask[j, :n] = True
        # Our fixed-window baseline uses a zero input at every window start.
        # The published predecessor tables have a distinct row for missing bytes.
        packed = np.zeros(shape, dtype=np.int64)
        packed[:, 1:] = target[:, :-1]
        for shift, offset in ((8, 2), (16, 3)):
            packed[:, :offset] |= EDGE << shift
            packed[:, offset:] |= target[:, :-offset] << shift
        packed |= match[:, :, 0].astype(np.int64) << 24
        packed |= match[:, :, 1].astype(np.int64) << 33
        arrays = dict(input_tokens=packed, output_tokens=target, loss_mask=mask, priors=prior)
        tensors = {key: torch.from_numpy(arr).to(device) for key, arr in arrays.items()}
        return dict(**tensors, cumulative_sequence_lengths=None), int(mask.sum())


def make_model(upstream: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    # These are the three source trees included in the published training release.
    overlay = upstream / "tree_overlay"
    os.environ["TFT_TREE"] = str(overlay)
    os.environ["TFT_GEOMETRY"] = "poc8m_w2048"
    os.environ["PK_LAST_X0ROW"] = "1"
    for path in (upstream / "tree_upstream", overlay, upstream / "3_train/tree"):
        sys.path.insert(0, str(path))
    import arch
    import rx3

    recipe = json.loads((upstream / "3_train/chain/01_b1_bf16.json").read_text())
    # Every sequence in this experiment is at most the official 2048-token window.
    # With no document packing the native causal SDPA mask is exactly the same.
    overrides = dict(recipe["overrides"], attention_implementation="sdpa",
                     window_size=None, max_variable_sequence_length=None)
    model, cfg = rx3.build_model(dict(recipe, overrides=overrides), "bf16", device, True)
    arch.install(model, cfg, recipe["arch"], True)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("Model parameter count differs from published BF16 configuration")
    return model, recipe


def make_optimizer(model: torch.nn.Module, recipe: dict) -> Any:
    import fastmuon
    from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers

    fastmuon.install()
    ramp, lr = recipe["rewarm"], recipe["lr"]

    def schedule(f: float) -> float:
        warm = ramp["frac"]
        if f < warm:
            return ramp["start"] + (ramp["peak"] - ramp["start"]) * (1 - math.cos(math.pi * f / warm)) / 2
        return ramp["final"] + (ramp["peak"] - ramp["final"]) * (
            1 + math.cos(math.pi * (f - warm) / (1 - warm))) / 2

    return make_optimizers(model, OptimizerConfig(
        learning_rate_multiplier_schedule=schedule,
        second_order_config=MuonConfig(lr, 0.1, 0.95, "match_rms_adamw"),
        adamw_config=AdamWConfig(lr, 0.01, (0.95, 0.99)),
    ))


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: Features, batch: int, length: int,
             device: torch.device, score_prior: bool) -> tuple[float, dict]:
    model.eval()
    nats = torch.zeros((), device=device, dtype=torch.float64)
    prior_nats = torch.zeros_like(nats)
    capped_nats = torch.zeros_like(nats)
    zero_targets = torch.zeros((), device=device, dtype=torch.long)
    seen = 0
    rows = np.arange(math.ceil(len(data.tokens) / length))
    for i in range(0, len(rows), batch):
        features, n = data.batch(rows[i:i + batch], length, device)
        nats += model(**features).double()
        seen += n
        if score_prior:
            p = features["priors"].float()
            y = features["output_tokens"]
            observed = p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            mask = features["loss_mask"]
            zero_targets += ((observed == 0) & mask).sum()
            true_nats = (p.sum(-1) / observed).log()
            prior_nats += torch.where(mask, true_nats, 0).double().sum()
            floored_nats = (p.clamp_min(1e-9).sum(-1) / observed.clamp_min(1e-9)).log()
            capped_nats += torch.where(mask, floored_nats, 0).double().sum()
    if seen != len(data.tokens):
        raise ValueError("Frozen-checkpoint evaluation omitted bytes")
    bpb = nats.item() / (seen * LOG2)
    if not math.isfinite(bpb):
        raise FloatingPointError("Nonfinite neural evaluation loss")
    if not score_prior:
        return bpb, {}
    zeros = int(zero_targets.item())
    return bpb, dict(heldout_ppmd_bpb=None if zeros else prior_nats.item() / (seen * LOG2),
                     heldout_ppmd_zero_targets=zeros,
                     heldout_ppmd_1e9_floor_bpb=capped_nats.item() / (seen * LOG2))


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args: argparse.Namespace) -> None:
    if not (1 <= args.seq_len <= 2048 and args.batch > 0 and args.epochs > 0 and args.max_steps >= 0):
        raise ValueError("Invalid sequence length, batch size, epoch or smoke step count")
    args.out.mkdir(parents=True, exist_ok=True)
    train = Features.open(args.features)
    hold = Features.open(args.heldout_features) if args.heldout_features else None
    rows = math.ceil(len(train.tokens) / args.seq_len)
    per_epoch = math.ceil(rows / args.batch)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    model, recipe = make_model(args.upstream, device)
    opt = make_optimizer(model, recipe)
    plan = dict(epochs=args.epochs, batch=args.batch, sequence_length=args.seq_len,
                seed=args.seed, train_manifest=train.manifest,
                heldout_manifest=hold.manifest if hold else None,
                optimizer="published FastMuon + AdamW", peak_lr=recipe["lr"],
                rewarm=recipe["rewarm"], from_scratch=True,
                train_bytes=len(train.tokens), heldout_bytes=len(hold.tokens) if hold else None)
    meta = dict(plan=plan, parameters=PARAMETERS, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), fla_core=version("fla-core"),
                bf16_activations=True, fp32_master_weights=True, steps_per_epoch=per_epoch)
    step = seen = 0
    epoch_nats = epoch_seconds = 0.0
    history: list[dict] = []
    checkpoint = args.out / "checkpoint.pt"
    if checkpoint.exists() and not args.max_steps:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["plan"] != plan:
            raise ValueError("Saved checkpoint uses a different training plan or source")
        model.load_state_dict(state["model"])
        opt.second_order.load_state_dict(state["muon"])
        opt.adamw.load_state_dict(state["adamw"])
        step, seen = state["step"], state["seen"]
        epoch_nats, epoch_seconds, history = state["epoch_nats"], state["epoch_seconds"], state["history"]
        del state
    print(json.dumps(dict(**meta, resume_step=step)), flush=True)
    total_steps = args.epochs * per_epoch
    torch.cuda.reset_peak_memory_stats()

    def save() -> None:
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(plan=plan, model=model.state_dict(), muon=opt.second_order.state_dict(),
                        adamw=opt.adamw.state_dict(), step=step, seen=seen, epoch_nats=epoch_nats,
                        epoch_seconds=epoch_seconds, history=history), tmp)
        tmp.replace(checkpoint)

    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(np.random.SeedSequence([args.seed, epoch])).permutation(rows)
        start_step = (epoch - 1) * per_epoch
        t = perf_counter()
        for j in range(step - start_step, per_epoch):
            ids = order[j * args.batch:(j + 1) * args.batch]
            mb, n = train.batch(ids, args.seq_len, device)
            lr = opt.update_learning_rate_schedule((step + 1) / total_steps)
            # The upstream trainer differentiates the sum of scored token losses.
            loss = model(**mb)
            loss.backward()
            opt.step()
            opt.zero_grad()
            epoch_nats += loss.detach().item()
            if not math.isfinite(epoch_nats):
                raise FloatingPointError(f"Nonfinite training loss at update {step + 1}")
            step += 1
            seen += n
            if step <= 3 or step % 100 == 0 or j + 1 == per_epoch or step == args.max_steps:
                torch.cuda.synchronize()
                elapsed = epoch_seconds + perf_counter() - t
                progress = dict(epoch=epoch, step=step, bytes=seen, lr=lr.adamw_lr,
                                online_bpb=epoch_nats / (seen * LOG2), train_seconds=elapsed,
                                bytes_per_second=seen / elapsed,
                                peak_gpu_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(progress), flush=True)
                write_json(args.out / "progress.json", progress)
            if args.max_steps and step == args.max_steps:
                write_json(args.out / "smoke.json", dict(**meta, **progress))
                return
            if step % 500 == 0:
                epoch_seconds += perf_counter() - t
                save()
                t = perf_counter()
        epoch_seconds += perf_counter() - t
        if seen != len(train.tokens):
            raise RuntimeError("Epoch did not score the complete training slice")
        # Preserve the last update while the two fixed-checkpoint passes run.
        save()
        eval_start = perf_counter()
        train_bpb, _ = evaluate(model, train, args.batch, args.seq_len, device, False)
        row = dict(epoch=epoch, step=step, evaluated_bytes=seen, online_bpb=epoch_nats / (seen * LOG2),
                   full_train_block_bpb=train_bpb, train_seconds=epoch_seconds)
        if hold is not None:
            heldout_bpb, prior_stats = evaluate(model, hold, args.batch, args.seq_len, device, True)
            row.update(heldout_bpb=heldout_bpb, heldout_evaluated_bytes=len(hold.tokens), **prior_stats)
        row["eval_seconds"] = perf_counter() - eval_start
        row["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        history.append(row)
        print(json.dumps(row), flush=True)
        seen = 0
        epoch_nats = epoch_seconds = 0.0
        save()
        write_json(args.out / "summary.json", dict(**meta, epoch_curve=history, **row))
    # Recover the human-readable metrics if a worker was interrupted just after its last save.
    write_json(args.out / "summary.json", dict(**meta, epoch_curve=history, **history[-1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--heldout-features", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
