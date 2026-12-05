"""Exhaustive local MPS coding pass. BGM1 fixes the FP32, batch-four endpoint path.

The encoder may batch addresses because it knows the input. The standalone
decoder fills the same batch shape with replicas of its one recovered prefix.
Neither its classical state nor its neural context comes from the scoring cache.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.byte_transformer.arithmetic_codec import (
    HEADER, TOTAL, ArithmeticDecoder, ArithmeticEncoder, BitReader, BitWriter,
)
from experiments.byte_transformer.conditional_codec import (
    EventCoder, binary_gate_cdf, classical_gate, compact_miss_cdf, conditional_symbol,
    full_neural_cdf, initial_stats,
)
from experiments.byte_transformer.ensemble_codec import probability_cdf
from experiments.byte_transformer.rolling_codec import endpoint_logits, load_rolling_checkpoint, rolling_inputs
from .classical_ensemble import Ensemble
from .conv10m_data import CACHE, OFFSET, RAW_LEN, RAW_SHA, STREAM_SHA, read_stream, sha
from .endpoint_trial import windows
from .sequential_classical_codec import MAGIC as CLASSICAL_MAGIC
from .wiki_gate import inverse


BATCH, CONTEXT, CHUNK = 4, 2048, 2048
MAGIC = b"BGM1"
CHECKPOINT = "1ef4e97a8bd1da1129f7ce8ce80d121fec1eea4537efd8ff4b8c688f4e42d9e2"
MODULE = "experiments.predictors.full_rolling_pass"


def publish(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def record(path, obj):
    publish(path, (json.dumps(obj, indent=2) + "\n").encode())


def load_model(path):
    model, digest = load_rolling_checkpoint(path)
    if digest.hex() != CHECKPOINT or model.context != CONTEXT or not torch.backends.mps.is_available():
        raise ValueError("expected the saved 2048-context checkpoint and local Mac GPU")
    return model.to("mps")


@torch.inference_mode()
def predict(model, x, ends):
    if x.shape != (BATCH, CONTEXT) or ends.shape != (BATCH,):
        raise ValueError("wrong BGM1 batch shape")
    z = endpoint_logits(model, torch.as_tensor(x, dtype=torch.long, device="mps"),
                        torch.as_tensor(ends, dtype=torch.long, device="mps"))
    return z.cpu().numpy()


def score(model, raw, tags, positions, dest):
    chunks = dest / "chunks"
    chunks.mkdir(exist_ok=True)
    a = np.frombuffer(raw, dtype="u1")
    n = len(positions)
    t = monotonic()
    newly_scored = 0
    # Store just the arithmetic interval of the known outcome. Hash every
    # complete chunk; do not resume from partially written or corrupted data.
    for start in range(0, n, CHUNK):
        path = chunks / f"{start:08}.bin"
        size = min(n-start, CHUNK)
        if path.exists():
            unpack_chunk(path, size)
            continue
        intervals = np.empty((size, 2), dtype="<u4")
        for off in range(0, size, BATCH):
            ix = positions[start+off:start+min(off+BATCH, size)]
            padded = np.pad(ix, (0, BATCH-len(ix)), mode="edge")
            x, end = windows(a, padded, CONTEXT)
            logits = predict(model, x, end)
            for j,k in enumerate(ix):
                g, y = int(tags[k]), raw[k]
                if g == y:
                    raise ValueError("easy hit in neural pass")
                cdf = compact_miss_cdf(logits[j], g) if g >= 0 else full_neural_cdf(logits[j])
                rank = y-int(g >= 0 and y > g)
                intervals[off+j] = cdf[rank:rank+2]
        payload = intervals.tobytes()
        publish(path, hashlib.sha256(payload).digest()+payload)
        newly_scored += size
        rate = newly_scored / (monotonic()-t)
        record(dest/"progress.json", dict(stage="exhaustive_neural_intervals", done=start+size,
               total=n, positions_per_s=rate, remaining_hours=(n-start-size)/rate/3600))
        print(f"scored {start+size}/{n} neural positions; {rate:.1f}/s", flush=True)


def unpack_chunk(path, count):
    blob = path.read_bytes()
    if len(blob) != 32+count*8 or hashlib.sha256(blob[32:]).digest() != blob[:32]:
        raise ValueError(f"invalid chunk: {path}")
    return np.frombuffer(blob[32:],dtype="<u4").reshape(count,2)


def assemble(stream, tags, positions, dest, raw_count, expected_gate_bits):
    """One contiguous arithmetic stream. There are no coder resets at chunk boundaries."""
    state = Ensemble()
    writers = [BitWriter(), BitWriter()]
    hybrid, classical = [ArithmeticEncoder(w) for w in writers]
    stats = initial_stats()
    j = 0
    for i,y in enumerate(stream):
        h = stream[max(0,i-8):i]
        q = state.distribution(h)
        g,p,high = classical_gate(q)
        if int(tags[i]) != (g if high else -1):
            raise ValueError(f"gate mismatch at {i}")
        classical.encode(probability_cdf(q),y)
        if high:
            miss = int(y != g)
            cdf = binary_gate_cdf(p)
            hybrid.encode(cdf,miss)
            stats["gate_bits"] += math.log2(TOTAL/(cdf[miss+1]-cdf[miss]))
        if high and y == g:
            stats["hits"] += 1
        else:
            if positions[j] != i:
                raise ValueError(f"neural interval misalignment at {i}")
            if j%CHUNK == 0:
                intervals = unpack_chunk(dest/"chunks"/f"{j:08}.bin", min(CHUNK,len(positions)-j))
            lo,hi = map(int,intervals[j%CHUNK])
            if not 0 <= lo < hi <= TOTAL:
                raise ValueError("invalid neural interval")
            hybrid.encode((lo,hi),0)
            stats["misses" if high else "low"] += 1
            stats["miss_bits" if high else "low_bits"] += math.log2(TOTAL/(hi-lo))
            j += 1
        state.observe(h,y)
    if j != len(positions) or not math.isclose(stats["gate_bits"],expected_gate_bits,abs_tol=1e-5):
        raise ValueError("full-pass totals disagree with gates")
    stats["symbols"] = len(stream)
    result = {}
    for name,ext,magic,digest,coder,writer in (
            ("hybrid","bgm",MAGIC,bytes.fromhex(CHECKPOINT),hybrid,writers[0]),
            ("classical","bec2",CLASSICAL_MAGIC,bytes(32),classical,writers[1])):
        coder.finish()
        body = bytes(writer.data)
        archive = HEADER.pack(magic,len(stream),digest,hashlib.sha256(body).digest()) + body
        publish(dest/f"{name}.{ext}",archive)
        result[name] = dict(file_bytes=len(archive), body_bytes=len(body), file_bpb=8*len(archive)/raw_count,
                            body_bpb=8*len(body)/raw_count, archive_sha256=sha(archive))
    stats.update({k: result["hybrid"][k] for k in ("body_bytes","file_bytes")})
    record(dest/"encoded.json", dict(raw_bytes=raw_count, header_bytes=HEADER.size, arms=result,
           intervals=stats, checkpoint_sha256=CHECKPOINT, note="Measured arithmetic files; not yet decode-verified."))


@torch.inference_mode()
def decode(checkpoint, archive, output):
    model = load_model(checkpoint)
    blob = archive.read_bytes()
    magic,n,digest,checksum = HEADER.unpack(blob[:HEADER.size])
    body = blob[HEADER.size:]
    if magic != MAGIC or digest.hex() != CHECKPOINT or sha(body) != checksum.hex():
        raise ValueError("invalid BGM1 header")
    state, stats = Ensemble(), initial_stats()
    coder = EventCoder(stats,decoder=ArithmeticDecoder(BitReader(body)))
    decoded = bytearray()
    t = monotonic()
    for i in range(n):
        h = bytes(decoded[-8:])

        def logits():
            w = rolling_inputs(decoded[-CONTEXT:],CONTEXT)
            x = np.zeros((BATCH,CONTEXT),dtype="u1")
            x[:,:len(w)] = np.frombuffer(w,dtype="u1")
            return predict(model,x,np.full(BATCH,len(w)-1,dtype="i8"))[0]

        y = conditional_symbol(coder,state.distribution(h),logits,None)
        state.observe(h,y)
        decoded.append(y)
        if (i+1)%4096 == 0:
            print(f"decode {i+1}/{n}; {(i+1)/(monotonic()-t):.1f} tokens/s",flush=True)
    publish(output,bytes(decoded))


def run(run_dir, dest, prefix_test):
    full = read_stream()
    info = json.loads((run_dir/"summary.json").read_text())
    gate = info["gate"]
    tags = np.fromfile(CACHE/"routes.i16",dtype="<i2")
    if not (sha(tags)==gate["routes_sha256"] and len(tags)==len(full) and sha(full)==STREAM_SHA
            and info["checkpoint_sha256"]==CHECKPOINT and gate["raw_sha256"]==RAW_SHA):
        raise ValueError("wrong training data or checkpoint")
    ref = run_dir/"arithmetic-train-prefix-4096"
    if prefix_test:
        stream = (ref/"input.wiki").read_bytes()
        if not full.startswith(stream):
            raise ValueError("wrong prefix")
        expected_gate = json.loads((ref/"encode.json").read_text())["gate_bits"]
    else:
        stream,expected_gate = full,gate["gate_bits"]
    raw = inverse(stream)
    tags = tags[:len(stream)]
    positions = np.flatnonzero(tags!=np.frombuffer(stream,dtype="u1"))
    if not prefix_test and (len(raw)!=RAW_LEN or sha(raw)!=RAW_SHA or len(positions)!=gate["misses"]+gate["low"]):
        raise ValueError("incomplete full pass")
    ck = (run_dir/"model.pt").resolve()
    model = load_model(ck)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = dict(raw_bytes=len(raw),raw_sha256=sha(raw),raw_offset=OFFSET,
                        transformed_bytes=len(stream),stream_sha256=sha(stream),route_sha256=sha(tags),
                        checkpoint_sha256=CHECKPOINT,positions_sha256=sha(positions.astype("<i8")),
                        neural_count=len(positions),batch=BATCH,context=CONTEXT,chunk=CHUNK,
                        torch=str(torch.__version__),numpy=np.__version__,mac=platform.platform(),
                        gpu=torch.backends.mps.get_name(),format="BGM1-v1",prefix_test=prefix_test)
        mf = dest/"inputs.json"
        if mf.exists() and json.loads(mf.read_text())!=manifest:
            raise ValueError("refusing to resume another configuration")
        record(mf,manifest)
        if (dest/"verified.json").exists():
            raise FileExistsError("already verified")
        print(f"Starting {'prefix check' if prefix_test else 'full pass'}: {manifest}",flush=True)
        score(model,stream,tags,positions,dest)
        del model
        torch.mps.empty_cache()
        if not (dest/"encoded.json").exists():
            record(dest/"progress.json",dict(stage="arithmetic_encoding",transformed_bytes=len(stream)))
            assemble(stream,tags,positions,dest,len(raw),expected_gate)
        enc = json.loads((dest/"encoded.json").read_text())
        for name,ext in (("classical","bec2"),("hybrid","bgm")):
            src = dest/f"{name}.{ext}"
            if sha(src.read_bytes())!=enc["arms"][name]["archive_sha256"]:
                raise ValueError("cached archive digest mismatch")
            target = dest/f"{name}.decoded.wiki"
            record(dest/"progress.json",dict(stage=f"decode_{name}",transformed_bytes=len(stream)))
            if not target.exists():
                cmd = (["experiments.predictors.sequential_classical_codec","decode",src,target]
                       if name=="classical" else [MODULE,"decode",ck,src,target])
                subprocess.run([sys.executable,"-u","-m",*cmd],check=True)
            if target.read_bytes()!=stream or inverse(target.read_bytes())!=raw:
                raise ValueError(f"{name} independent decode failed; do not claim a verified file")
        reference = {}
        if prefix_test:
            reference = dict(classical_identical_to_cpu=(dest/"classical.bec2").read_bytes()==(ref/"classical.bec2").read_bytes(),
                hybrid_body_identical_to_cpu=(dest/"hybrid.bgm").read_bytes()[HEADER.size:]==(ref/"hybrid.brg").read_bytes()[HEADER.size:])
            if not reference["classical_identical_to_cpu"]:
                raise ValueError("classical reference mismatch")
        record(dest/"verified.json",dict(arms=enc["arms"],restored_raw_bytes=len(raw),
               restored_raw_sha256=sha(raw),identical=True,prefix_reference=reference,
               hybrid_file_plus_checkpoint_bytes=enc["arms"]["hybrid"]["file_bytes"]+ck.stat().st_size))
        record(dest/"progress.json",dict(stage="verified",raw_bytes=len(raw)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    p = sub.add_parser("run")
    p.add_argument("run_dir",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--prefix-test",action="store_true")
    p = sub.add_parser("decode")
    for arg in ("checkpoint","archive","output"):
        p.add_argument(arg,type=Path)
    args = parser.parse_args()
    if args.mode=="decode":
        decode(args.checkpoint,args.archive,args.output)
    else:
        run(args.run_dir,args.dest,args.prefix_test)
