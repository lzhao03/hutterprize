"""Paired continuation from the ordinary pilot checkpoint; no held-out tuning."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.arithmetic_codec import GROUP_ROWS, HEADER
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.hnet.memorize import build_xy, epoch_batches
from .classical_ensemble import Ensemble
from .wiki_gate import inverse, transform


BASE = Path("runs/predictors/offline-mask-copy-pilot/control.pt")
BASE_SHA = "c266b6991e6f6a6a04b65bf486647975988cec7297683951f9d094962bfa1c12"
TRAIN_SHA = "1fa7b18a29bad99f46f6086b00553da65e6aeadda06f83860bb6142547057030"
TEST_SHA = "1de0ac7132230904c4da65ddc6f4f790b29d11a1a7710e094832be02b09932f7"
OFFSET, TRAIN_LEN, TEST_LEN = 990_000_000, 1_000_000, 65_536
CONTEXT, BATCH, EPOCHS, SEED = 256, 16, 10, 43
THRESHOLD = .80


def digest(data):
    return hashlib.sha256(data).hexdigest()


def slice_bytes(offset, size, expected):
    with Path("data/enwik9").open("rb") as f:
        f.seek(offset)
        data = f.read(size)
    assert len(data) == size and digest(data) == expected
    return data


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def training_routes(data):
    # Tags are indexed by original token offset, NOT by entropy-coder visitation order.
    tags = np.full(len(data), -2, dtype=np.int16)
    state = Ensemble()
    for base in range(0, len(data), GROUP_ROWS * CONTEXT):
        for t in range(CONTEXT):
            for row in range(base, min(base + GROUP_ROWS*CONTEXT, len(data)-t), CONTEXT):
                i = row+t
                h = data[max(row, i-8):i]
                p = state.distribution(h)
                guess = int(p.argmax())
                tags[i] = guess if p[guess] >= THRESHOLD else -1
                observed = state.observe(h, data[i])
                if not math.isclose(observed, p[data[i]], rel_tol=1e-10):
                    raise ValueError(f"ensemble scalar/vector mismatch at offset {i}")
    assert (tags >= -1).all()
    return tags


def conditional_loss(logits, targets, tags):
    # The binary hit/miss cost has no trainable parameter. Keep the denominator
    # the same as ordinary CE: mean over ALL real targets, not just misses.
    real = targets != -100
    high = (tags >= 0) & real
    hit = high & (targets == tags)
    miss = high & ~hit
    index = tags.clamp_min(0).unsqueeze(-1)
    value = logits.gather(-1, index).masked_fill(miss.unsqueeze(-1), -torch.inf)
    routed = logits.scatter(-1, index, value)
    return F.cross_entropy(routed.flatten(0, 1), targets.masked_fill(hit, -100).flatten(),
                           ignore_index=-100, reduction="sum") / real.sum().clamp_min(1)


def train(out):
    assert digest(BASE.read_bytes()) == BASE_SHA
    raw = slice_bytes(OFFSET, TRAIN_LEN, TRAIN_SHA)
    data = transform(raw)
    assert inverse(data) == raw
    out.mkdir(exist_ok=False)
    tags = training_routes(data)
    hits = int((tags == np.frombuffer(data, dtype="u1").astype("i2")).sum())
    low = int((tags < 0).sum())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x, y = build_xy(data, CONTEXT, device)
    routes = torch.full_like(y, -1)
    routes.flatten()[:len(data)] = torch.from_numpy(tags.astype("i8")).to(device)
    init = torch.load(BASE, map_location="cpu", weights_only=True)
    assert init["config"]["context"] == CONTEXT
    steps = EPOCHS * math.ceil(len(y)/BATCH)
    report = dict(initial_checkpoint=str(BASE), initial_sha256=BASE_SHA, train_raw_sha256=TRAIN_SHA,
                  train_range=[OFFSET, OFFSET+TRAIN_LEN], train_tokens=len(data),
                  threshold=THRESHOLD, hits=hits, misses=len(data)-hits-low, low=low,
                  route_sha256=digest(tags.astype("<i2").tobytes()), batch=BATCH,
                  epochs=EPOCHS, seed=SEED, device=str(device), config=init["config"],
                  optimizer="anvil2-only, fresh state for both arms", arms={})
    print(f"Training gates: {hits} hits, {len(data)-hits-low} misses, {low} low", flush=True)
    for arm in ("ordinary", "conditional"):
        torch.manual_seed(SEED)
        model = ByteTransformer(**init["config"])
        model.load_state_dict(init["model"], strict=True)
        model.to(device).train()
        optimizer = make_optimizer(model, "anvil2-only", total_steps=steps)
        batch_hash = hashlib.sha256()
        start = perf_counter()
        updates = 0
        for ids in epoch_batches(len(y), EPOCHS, BATCH, np.random.default_rng(SEED)):
            batch_hash.update(ids.astype("<i8").tobytes())
            i = torch.as_tensor(ids, device=device)
            logits, target = model(x[i]), y[i]
            if arm == "ordinary":
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
            else:
                loss = conditional_loss(logits, target, routes[i])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            updates += 1
        assert updates == steps and torch.isfinite(loss).item()
        directory = out / arm
        directory.mkdir()
        checkpoint = directory / "model.pt"
        torch.save(dict(config=init["config"], model=model.cpu().state_dict()), checkpoint)
        report["arms"][arm] = dict(updates=updates, batch_order_sha256=batch_hash.hexdigest(),
                                   checkpoint_sha256=digest(checkpoint.read_bytes()),
                                   checkpoint_bytes=checkpoint.stat().st_size, seconds=perf_counter()-start)
        print(arm, report["arms"][arm], flush=True)
    assert report["arms"]["ordinary"]["batch_order_sha256"] == report["arms"]["conditional"]["batch_order_sha256"]
    write_json(out / "training.json", report)


def verify(out):
    train_info = json.loads((out / "training.json").read_text())
    raw = slice_bytes(OFFSET+TRAIN_LEN, TEST_LEN, TEST_SHA)
    data = transform(raw)
    assert data == BASE.with_name("heldout.wiki").read_bytes()
    src = out / "heldout.wiki"
    with src.open("xb") as f:
        f.write(data)
    results = {}
    for arm in ("initial", "ordinary", "conditional"):
        checkpoint = BASE if arm == "initial" else out / arm / "model.pt"
        expected = BASE_SHA if arm == "initial" else train_info["arms"][arm]["checkpoint_sha256"]
        assert digest(checkpoint.read_bytes()) == expected
        archive, decoded = out / f"{arm}.bcg", out / f"{arm}.decoded"
        cmd = [sys.executable, "-m", "experiments.byte_transformer.conditional_codec"]
        def invoke(mode, source, dest):
            return json.loads(subprocess.check_output(cmd+[mode, "--checkpoint", str(checkpoint),
                "--input", str(source), "--output", str(dest)]))
        enc = invoke("encode", src, archive)
        dec = invoke("decode", archive, decoded)
        assert decoded.read_bytes() == data and inverse(decoded.read_bytes()) == raw
        assert enc["file_bytes"] == archive.stat().st_size == HEADER.size + enc["body_bytes"]
        for key in ("hits", "misses", "low", "gate_bits", "miss_bits", "low_bits"):
            assert dec[key] == enc[key]
        counts = [enc[k] for k in ("hits", "misses", "low")]
        assert sum(counts) == len(data)
        # Independent reference: the same cold classical traversal on this slice
        # was measured before the new codec existed.
        assert counts == [13139, 2308, 43052]
        ideal = sum(enc[k] for k in ("gate_bits", "miss_bits", "low_bits")) / 8
        assert abs(enc["body_bytes"]-ideal) < 2
        results[arm] = dict(**enc, raw_bpb=8*enc["file_bytes"]/TEST_LEN, verified=True,
                            checkpoint_bytes=checkpoint.stat().st_size, archive_sha256=digest(archive.read_bytes()))
        print(arm, results[arm], flush=True)
    assert len({r["gate_bits"] for r in results.values()}) == 1
    write_json(out/"verified.json", dict(raw_bytes=TEST_LEN, raw_sha256=TEST_SHA, transformed_bytes=len(data),
               transformed_sha256=digest(data), heldout_range=[OFFSET+TRAIN_LEN, OFFSET+TRAIN_LEN+TEST_LEN],
               rate="8 * (body bytes + 76-byte header) / original bytes; checkpoint and code excluded",
               thresholds_tested=[THRESHOLD], results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "verify"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (train if args.stage == "train" else verify)(args.out)
