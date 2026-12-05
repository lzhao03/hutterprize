"""Fixed-time comparison of endpoint sampling under a causal rolling-window codec."""

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import HEADER, TOTAL, load_rope_checkpoint
from experiments.byte_transformer.conditional_codec import (
    binary_gate_cdf, classical_gate, compact_miss_cdf, full_neural_cdf,
)
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.byte_transformer.rolling_codec import endpoint_logits
from .classical_ensemble import Ensemble
from .conditional_trial import (
    BASE, BASE_SHA, OFFSET, TRAIN_LEN, TRAIN_SHA, TEST_LEN, TEST_SHA,
    conditional_loss, digest, slice_bytes, write_json,
)
from .training_windows import dense_window_batch
from .wiki_gate import inverse, transform


WINDOW, BATCH, SEED = 1024, 8, 47
SECONDS, ROUNDS = 60, 3
ARMS = ("uniform", "hard", "blocks")
PREFIX_BYTES, PANEL_SIZE, PANEL_SEED = 8192, 4096, 481


def sequential_routes(data):
    state = Ensemble()
    tags = np.empty(len(data), dtype=np.int16)
    for i, y in enumerate(data):
        history = data[max(0, i-8):i]
        p = state.distribution(history)
        g, _, high = classical_gate(p)
        tags[i] = g if high else -1
        if not math.isclose(state.observe(history, y), p[y], rel_tol=1e-10):
            raise ValueError(f"classical prediction mismatch at {i}")
    return tags


def prepare(out):
    raw = slice_bytes(OFFSET, TRAIN_LEN, TRAIN_SHA)
    data = transform(raw)
    assert inverse(data) == raw and digest(BASE.read_bytes()) == BASE_SHA
    out.mkdir(exist_ok=False)
    (out / "train.wiki").write_bytes(data)
    t = perf_counter()
    tags = sequential_routes(data)
    prep_time = perf_counter()-t
    tags.astype("<i2").tofile(out / "routes.i16")
    hits = np.frombuffer(data, dtype="u1") == tags
    meta = dict(train_raw_bytes=len(raw), train_sha256=TRAIN_SHA, transformed_bytes=len(data),
                stream_sha256=digest(data), routes_sha256=digest(tags.astype("<i2").tobytes()),
                hits=int(hits.sum()), low=int((tags < 0).sum()), misses=int(((tags >= 0) & ~hits).sum()),
                gate_seconds=prep_time, initial_checkpoint_sha256=BASE_SHA)
    write_json(out / "prep.json", meta)
    print(meta, flush=True)


def windows(data, ends, width=WINDOW):
    # Row b has BOS+short prefix, or exactly the previous WINDOW real tokens.
    # Right padding is downstream of the selected hidden state, never context.
    start = np.maximum(-1, ends - width)
    offsets = start[:, None] + np.arange(width)
    valid = (offsets >= 0) & (offsets < ends[:, None])
    x = np.zeros((len(ends), width), dtype=np.uint8)
    x[valid] = data[offsets[valid]]
    return x, ends - start - 1


def as_long(a, device):
    return torch.as_tensor(a.astype(np.int64, copy=False)).to(device)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


class Arm:
    def __init__(self, name, data, tags, pool, init, config, device, sample_loss):
        self.name, self.data, self.tags, self.pool = name, data, tags, pool
        self.sample_loss = sample_loss
        self.fraction = len(pool)/len(data)
        self.device = device
        self.model = ByteTransformer(**config).to(device).train()
        self.rng = np.random.default_rng(SEED)
        self.nrows = math.ceil(len(data)/WINDOW)
        self.perm = np.empty(0, dtype=int)
        self.rewind(init)

    def rewind(self, init):
        self.model.load_state_dict(init, strict=True)
        self.opt = make_optimizer(self.model, "anvil2-only", total_steps=1_000_000)
        self.rng = np.random.default_rng(SEED)
        self.perm = np.empty(0, dtype=int)
        self.seen = np.zeros(len(self.data), dtype=bool)
        self.seconds = 0.
        self.steps = self.targets = self.active = self.context_slots = 0
        self.num_windows = self.hard_anchors = 0

    def step(self, sampled_ends=None):
        if self.name == "blocks":
            if not len(self.perm):
                self.perm = self.rng.permutation(self.nrows)
            rows, self.perm = self.perm[:BATCH], self.perm[BATCH:]
            ix = rows[:, None] * WINDOW + np.arange(WINDOW)
            valid = ix < len(self.data)
            chosen = ix[valid]
            y = np.full(ix.shape, -100)
            tg = np.full(ix.shape, -1)
            y[valid], tg[valid] = self.data[chosen], self.tags[chosen]
            x = np.zeros_like(y)
            x[:, 1:] = y[:, :-1].clip(min=0)
            ends = np.minimum((rows + 1) * WINDOW, len(self.data)) - 1
        else:
            if sampled_ends is not None:
                ends = sampled_ends
            elif self.name == "hard":
                ends = self.pool[self.rng.integers(len(self.pool), size=BATCH)].astype(np.int64)
            else:
                ends = self.rng.integers(len(self.data), size=BATCH)
            if self.sample_loss == "window":
                x, y, tg, chosen = dense_window_batch(self.data, self.tags, ends, WINDOW)
            else:
                chosen = ends
                x, last = windows(self.data, ends)
                y, tg = self.data[ends, None], self.tags[ends, None]
        if self.name == "blocks" or self.sample_loss == "window":
            logits = self.model(as_long(x, self.device))
        else:
            logits = endpoint_logits(self.model, as_long(x, self.device), as_long(last, self.device))
            logits = logits[:, None, :]
        loss = conditional_loss(logits, as_long(y, self.device), as_long(tg, self.device))
        if self.name == "hard" and self.sample_loss == "endpoint":
            # Only an endpoint-only hard batch conditions EVERY loss term on being hard.
            loss = loss * self.fraction
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
        self.opt.step()
        self.seen[chosen] = True
        self.targets += len(chosen)
        self.active += int((self.tags[chosen] != self.data[chosen]).sum())
        self.num_windows += len(ends)
        self.hard_anchors += int((self.tags[ends] != self.data[ends]).sum())
        self.steps += 1
        self.context_slots += x.size
        synchronize(self.device)
        return loss


def train(out, sample_loss="window", prepared_from=None):
    source = out if prepared_from is None else prepared_from
    meta = json.loads((source/"prep.json").read_text())
    data = np.memmap(source/"train.wiki", mode="r", dtype="u1")
    tags = np.memmap(source/"routes.i16", mode="r", dtype="<i2")
    assert digest(data) == meta["stream_sha256"] and digest(tags) == meta["routes_sha256"]
    assert len(data) == len(tags) and digest(BASE.read_bytes()) == BASE_SHA
    if prepared_from is not None:
        out.mkdir(exist_ok=False)
        write_json(out/"prep.json", dict(meta, reused_from=str(source)))
    pool = np.flatnonzero(tags != data).astype(np.int32)
    assert len(pool) == meta["misses"] + meta["low"]
    init = torch.load(BASE, map_location="cpu", weights_only=True)
    config = {**init["config"], "context": WINDOW}
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED)
    states = [Arm(name, data, tags, pool, init["model"], config, device, sample_loss) for name in ARMS]
    for arm in states:
        for _ in range(2):
            assert torch.isfinite(arm.step()).item()
        arm.rewind(init["model"])
        synchronize(device)
    # Rotate order every round. Each synchronized update finishes before charging
    # the clock; gate generation, disposable warmup and serialization are outside it.
    for rnd in range(ROUNDS):
        for j in range(len(states)):
            arm = states[(j+rnd) % len(states)]
            old = arm.seconds
            start = perf_counter()
            while old + perf_counter()-start < (rnd+1)*SECONDS/ROUNDS:
                loss = arm.step()
            arm.seconds = old + (perf_counter()-start)
            assert torch.isfinite(loss).item()
            print(f"{arm.name}: {arm.seconds:.2f}s, {arm.steps} updates, {arm.active} supervised", flush=True)
    report = dict(seed=SEED, budget_seconds=SECONDS, batch=BATCH, context=WINDOW, device=str(device),
                  rounds=ROUNDS, raw_training_range=[OFFSET, OFFSET+TRAIN_LEN], config=config, gate_threshold=.8,
                  base_sha256=BASE_SHA, sample_loss=sample_loss, hard_sampling="uniform hard anchors with replacement",
                  loss_normalization="all valid targets per batch; eligible fraction only for hard endpoint-only loss",
                  optimizer="fresh anvil2-only; common step schedule without terminal cooldown",
                  excluded="shared gate pass, model setup, two discarded warmup steps per arm, evaluation and checkpoint I/O",
                  arms={})
    for arm in states:
        directory = out/arm.name
        directory.mkdir()
        path = directory/"model.pt"
        torch.save(dict(config=config, model=arm.model.cpu().state_dict()), path)
        if arm.name == "hard":
            assert arm.hard_anchors == arm.num_windows
            if sample_loss == "endpoint":
                assert arm.active == arm.targets and not np.any(arm.seen & (tags == data))
            else:
                assert arm.hard_anchors < arm.active < arm.targets
        report["arms"][arm.name] = dict(updates=arm.steps, seconds=arm.seconds,
                windows=arm.num_windows, hard_anchors=arm.hard_anchors, supervised_interior=arm.active-arm.hard_anchors,
                input_slots=arm.context_slots, sampled_or_dense_targets=arm.targets, supervised=arm.active,
                distinct_supervised=int((arm.seen & (tags != data)).sum()), checkpoint_sha256=digest(path.read_bytes()),
                checkpoint_bytes=path.stat().st_size)
    write_json(out/"training.json", report)


def score_panel(out, paths, data, device):
    # Sample from *all* transformed positions; confidently resolved hits cost
    # gate bits too. Scale the sample mean to bits per original held-out byte.
    pos = np.sort(np.random.default_rng(PANEL_SEED).choice(len(data), PANEL_SIZE, replace=False))
    a = np.frombuffer(data, dtype=np.uint8)
    state = Ensemble()
    records = []
    for i, y in enumerate(data):
        h = data[max(0, i-8):i]
        if len(records) < len(pos) and pos[len(records)] == i:
            g, p, high = classical_gate(state.distribution(h))
            fixed = 0.
            if high:
                b = int(g != y)
                cdf = binary_gate_cdf(p)
                fixed = math.log2(TOTAL / (cdf[b+1] - cdf[b]))
            records.append((g, high, fixed))
        state.observe(h, y)
    assert len(records) == len(pos)
    totals = {}
    with torch.inference_mode():
        for name, path in paths.items():
            model, _ = load_rope_checkpoint(path)
            model.to(device)
            loss = np.empty(len(pos))
            for start in range(0, len(pos), BATCH):
                ix = pos[start:start+BATCH]
                x, last = windows(a, ix)
                rows = endpoint_logits(model, as_long(x, device), as_long(last, device)).cpu().numpy()
                for j, (i, row) in enumerate(zip(ix, rows), start):
                    y = int(a[i])
                    guess, high, fixed = records[j]
                    if high and guess == y:
                        loss[j] = fixed
                        continue
                    cdf = compact_miss_cdf(row, guess) if high else full_neural_cdf(row)
                    s = y-int(y>guess) if high else y
                    loss[j] = fixed + math.log2(TOTAL / int(cdf[s+1]-cdf[s]))
            totals[name] = loss.mean()*len(data)/TEST_LEN
    panel = dict(sample_size=len(pos), uniform_without_replacement=True, seed=PANEL_SEED,
                 indices_sha256=digest(pos.astype("<i8").tobytes()), total_transformed=len(data),
                 raw_bytes=TEST_LEN, inference=str(device), estimated_body_bpb=totals,
                 description="Sampled integer-CDF costs, scaled to original bytes; no header or archive")
    write_json(out/"panel.json", panel)
    print("Full-slice sampled body bpb:", totals, flush=True)


def verify(out, include_initial=True):
    info = json.loads((out/"training.json").read_text())
    raw = slice_bytes(OFFSET+TRAIN_LEN, TEST_LEN, TEST_SHA)
    source = out/"prefix.wiki"
    prefix = raw[:PREFIX_BYTES]
    data = transform(prefix)
    assert len(data) > WINDOW and inverse(data) == prefix
    with source.open("xb") as f:
        f.write(data)
    assert digest(BASE.read_bytes()) == BASE_SHA
    paths = {arm: out/arm/"model.pt" for arm in ARMS}
    if include_initial:
        init = torch.load(BASE, map_location="cpu", weights_only=True)
        (out/"initial").mkdir()
        torch.save(dict(config=info["config"], model=init["model"]), out/"initial"/"model.pt")
        paths = {"initial": out/"initial"/"model.pt", **paths}
    for arm in ARMS:
        assert digest(paths[arm].read_bytes()) == info["arms"][arm]["checkpoint_sha256"]

    def roundtrip(arm):
        path = paths[arm]
        payload, decoded = path.with_suffix(".brg"), path.with_suffix(".decoded")
        def invoke(mode, src, dst):
            return json.loads(subprocess.check_output([sys.executable, "-m",
                "experiments.byte_transformer.rolling_codec", mode, "--checkpoint", str(path),
                "--input", str(src), "--output", str(dst)]))
        enc = invoke("encode", source, payload)
        assert enc == invoke("decode", payload, decoded)
        actual = decoded.read_bytes()
        assert actual == data and inverse(actual) == prefix
        assert enc["file_bytes"] == payload.stat().st_size == HEADER.size+enc["body_bytes"]
        assert enc["hits"]+enc["misses"]+enc["low"] == enc["symbols"] == len(data)
        assert abs(enc["body_bytes"] - sum(enc[k] for k in ("gate_bits","low_bits","miss_bits"))/8) < 2
        stats = dict(**enc, raw_bpb=enc["file_bytes"]*8/len(prefix), checkpoint_bytes=path.stat().st_size,
                     identical=True, payload_sha256=digest(payload.read_bytes()))
        print("Verified", arm, stats, flush=True)
        return stats

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {arm: executor.submit(roundtrip, arm) for arm in paths}
        score_panel(out, paths, transform(raw), torch.device(info["device"]))
        results = {arm: future.result() for arm, future in futures.items()}
    for field in ("hits", "misses", "low", "gate_bits"):
        assert len({r[field] for r in results.values()}) == 1
    write_json(out/"verified.json", dict(raw_bytes=len(prefix), transformed_bytes=len(data),
               raw_range=[OFFSET+TRAIN_LEN, OFFSET+TRAIN_LEN+len(prefix)], raw_sha256=digest(prefix),
               transformed_sha256=digest(data), header_bytes=HEADER.size, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "train", "verify"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepared-from", type=Path, help="train from an existing verified stream and gate cache")
    parser.add_argument("--sample-loss", choices=["window", "endpoint"], default="window",
                        help="supervise all eligible targets in sampled windows (endpoint is the historical ablation)")
    parser.add_argument("--skip-initial", action="store_true", help="do not remeasure the unchanged pretrained baseline")
    args = parser.parse_args()
    if args.stage == "train":
        train(args.out, args.sample_loss, args.prepared_from)
    elif args.stage == "verify":
        verify(args.out, not args.skip_initial)
    else:
        prepare(args.out)
