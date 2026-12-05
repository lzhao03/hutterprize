"""Build the reusable CPU-only conditional gates for the final 10 MB experiment."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.byte_transformer.arithmetic_codec import TOTAL
from experiments.byte_transformer.conditional_codec import binary_gate_cdf, classical_gate
from .classical_ensemble import Ensemble
from .wiki_gate import inverse, transform


RAW_LEN = 10_000_000
OFFSET = 990_000_000
RAW_SHA = "6193a971367fc3eb0c80cfc78a81b63ce80a7bf628e265a4e7d9ab4b2635fa5d"
STREAM_SHA = "0708546dd1ccd3068d026f948dd047af5fc60cd604d4098059f07884820a2221"
CACHE = Path("runs/predictors/cache/conv10m-sequential-v1")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_stream():
    with Path("data/enwik9").open("rb") as f:
        f.seek(OFFSET)
        raw = f.read(RAW_LEN)
    if len(raw) != RAW_LEN or sha(raw) != RAW_SHA:
        raise ValueError("wrong raw slice")
    stream = transform(raw)
    if len(stream) != 8_649_890 or sha(stream) != STREAM_SHA or inverse(stream) != raw:
        raise ValueError("wrong transformed stream")
    return stream


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if m["stream_sha256"] != STREAM_SHA or sha((CACHE/"routes.i16").read_bytes()) != m["routes_sha256"]:
            raise ValueError("stale gate cache")
        return m
    stream = read_stream()
    tags = np.full(len(stream), -1, dtype="<i2")
    state = Ensemble()
    start = perf_counter()
    classical_bits = gate_bits = 0.
    hits = misses = 0
    for i,y in enumerate(stream):
        h = stream[max(0,i-8):i]
        q = state.distribution(h)
        guess,p,high = classical_gate(q)
        observed = state.observe(h,y)
        if not math.isclose(observed, q[y], rel_tol=1e-10):
            raise ValueError(f"causal predictor discrepancy at {i}")
        classical_bits -= math.log2(observed)
        if high:
            tags[i] = guess
            boundary = binary_gate_cdf(p)[1]
            correct = y == guess
            hits += int(correct)
            misses += int(not correct)
            gate_bits += math.log2(TOTAL / (boundary if correct else TOTAL-boundary))
        if (i+1) % 1_000_000 == 0:
            print(f"gates: {i+1:,}/{len(stream):,} in {perf_counter()-start:.1f}s",flush=True)
    m = dict(raw_sha256=RAW_SHA, stream_sha256=STREAM_SHA, raw_bytes=RAW_LEN, tokens=len(stream),
             routes_sha256=sha(tags), hits=hits, misses=misses, low=len(stream)-hits-misses,
             threshold=.8, gate_bits=gate_bits, classical_ideal_bpb=classical_bits/RAW_LEN,
             gate_seconds=perf_counter()-start)
    (CACHE/"routes.i16.tmp").write_bytes(tags.tobytes())
    (CACHE/"routes.i16.tmp").replace(CACHE/"routes.i16")
    temp = CACHE/"manifest.json.tmp"
    temp.write_text(json.dumps(m,indent=2)+"\n")
    temp.replace(manifest)
    return m


if __name__ == "__main__":
    print(json.dumps(prepare(),indent=2))
