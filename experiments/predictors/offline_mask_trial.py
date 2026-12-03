"""Paired offline-only PPM masking pilot; the inference checkpoints have no PPM inputs."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.byte_transformer.ppm_features import ensure_cpp_generator
from experiments.hnet.memorize import build_xy, epoch_batches
from experiments.predictors.wiki_gate import inverse, transform


def run(out):
    out.mkdir(exist_ok=False)
    with Path("data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        train_raw, test_raw = f.read(1_000_000), f.read(65_536)
    assert hashlib.sha256(train_raw).hexdigest() == "1fa7b18a29bad99f46f6086b00553da65e6aeadda06f83860bb6142547057030"
    train, test = transform(train_raw), transform(test_raw)
    assert len(test_raw) == 65536 and inverse(train) == train_raw and inverse(test) == test_raw
    (out / "heldout.wiki").write_bytes(test)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    config = dict(width=128, heads=4, layers=3, context=256, position_encoding="rope")
    x, y = build_xy(train, config["context"], device)
    vx, vy = build_xy(test, config["context"], device)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        src, stats = folder / "tokens", folder / "stats"
        src.write_bytes(train)
        subprocess.run([ensure_cpp_generator(folder), src, "0", str(len(train)), stats, "--gate-stats"], check=True)
        rows = np.fromfile(stats, dtype=[("guess", "u1"), ("top", "=f8"), ("actual", "=f8")])
        assert len(rows) == len(train)
        skipped = (rows["top"] >= 0.8) & (rows["guess"] == np.frombuffer(train, dtype="u1"))
    masked_y = y.clone()
    masked_y.reshape(-1)[:len(train)].masked_fill_(torch.from_numpy(skipped).to(device), -100)

    @torch.inference_mode()
    def score(model, xs, ys, original_n):
        bits = sum(F.cross_entropy(model(xx).flatten(0, 1), yy.flatten(), reduction="sum",
                                   ignore_index=-100).item() / math.log(2)
                   for xx, yy in zip(xs.split(16), ys.split(16)))
        return bits / original_n

    batch, epochs = 16, 10
    steps = math.ceil(len(y) / batch) * epochs
    report = dict(config=config, device=str(device), epochs=epochs, seed=42, batch=batch, steps=steps,
                  slices=[[990000000,991000000],[991000000,991065536]], train_raw_bytes=len(train_raw),
                  train_tokens=len(train), test_raw_bytes=len(test_raw), test_tokens=len(test),
                  heldout_raw_sha256=hashlib.sha256(test_raw).hexdigest(), skipped=int(skipped.sum()),
                  filter_threshold=.8, optimizer="anvil2-only", loss_denominator="all valid tokens per batch",
                  arms={})
    for name, labels in [("control", y), ("masked", masked_y)]:
        torch.manual_seed(42)
        model = ByteTransformer(**config).to(device)
        opt = make_optimizer(model, "anvil2-only", total_steps=steps)
        start = perf_counter()
        for ids in epoch_batches(len(y), epochs, batch, np.random.default_rng(42)):
            i = torch.as_tensor(ids, device=device)
            logits = model(x[i])
            # No conditional softmax: training and deployment share the full vocabulary.
            loss = F.cross_entropy(logits.flatten(0, 1), labels[i].flatten(), reduction="sum",
                                   ignore_index=-100) / (y[i] != -100).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        model.eval()
        checkpoint = out / f"{name}.pt"
        torch.save(dict(config=config, model=model.cpu().state_dict()), checkpoint)
        elapsed = perf_counter() - start
        model.to(device)
        report["arms"][name] = dict(seconds=elapsed, checkpoint_bytes=checkpoint.stat().st_size,
                                    train_neural_bits_per_raw_byte=score(model, x, y, len(train_raw)),
                                    heldout_neural_bits_per_raw_byte=score(model, vx, vy, len(test_raw)))
        print(name, report["arms"][name], flush=True)
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
