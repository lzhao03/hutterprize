"""Encode and independently decode the dense-window pilot's entire training slice."""

import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from experiments.byte_transformer.arithmetic_codec import HEADER
from experiments.byte_transformer.rolling_codec import MAGIC
from .conditional_trial import OFFSET, TRAIN_LEN, TRAIN_SHA, digest, slice_bytes, write_json
from .wiki_gate import inverse, transform


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/predictors/rolling-dense-windows-60s"
OUT = RUN / "arithmetic-train-1mb"
ARMS = ("uniform", "hard", "blocks")


def main():
    os.chdir(ROOT)
    training = json.loads((RUN / "training.json").read_text())
    prep = json.loads((RUN / "prep.json").read_text())
    raw = slice_bytes(OFFSET, TRAIN_LEN, TRAIN_SHA)
    stream_path = ROOT / prep["reused_from"] / "train.wiki"
    data = stream_path.read_bytes()
    if not (training["raw_training_range"] == [OFFSET, OFFSET+TRAIN_LEN]
            and training["sample_loss"] == "window"
            and len(raw) == prep["train_raw_bytes"] and digest(raw) == prep["train_sha256"]
            and len(data) == prep["transformed_bytes"] and digest(data) == prep["stream_sha256"]
            and data == transform(raw) and inverse(data) == raw):
        raise ValueError("input does not exactly match the training run")
    for arm in ARMS:
        checkpoint = RUN / arm / "model.pt"
        if digest(checkpoint.read_bytes()) != training["arms"][arm]["checkpoint_sha256"]:
            raise ValueError(f"checkpoint mismatch for {arm}")

    OUT.mkdir(exist_ok=False)
    inputs = dict(evaluation="in-sample (training bytes)", format="BRG1", raw_range=training["raw_training_range"],
                  raw_bytes=len(raw), raw_sha256=digest(raw), transformed_bytes=len(data),
                  transformed_sha256=digest(data), run=str(RUN.relative_to(ROOT)),
                  checkpoint_sha256={a: training["arms"][a]["checkpoint_sha256"] for a in ARMS})
    write_json(OUT / "inputs.json", inputs)
    print("Verified input and checkpoint identities:", json.dumps(inputs), flush=True)

    def roundtrip(arm):
        folder = OUT / arm
        folder.mkdir()
        checkpoint = RUN / arm / "model.pt"
        archive, recovered = folder / "train.brg", folder / "decoded.wiki"
        ck_bytes = checkpoint.stat().st_size
        def invoke(stage, src, dst):
            cmd = [sys.executable, "-m", "experiments.byte_transformer.rolling_codec", stage,
                   "--checkpoint", str(checkpoint), "--input", str(src), "--output", str(dst)]
            start = monotonic()
            with (folder / f"{stage}.log").open("x") as log:
                proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=log, text=True,
                                      env={**os.environ, "HUTTER_BRG_PROGRESS_EVERY": "4096"})
            return json.loads(proc.stdout), monotonic()-start
        enc, et = invoke("encode", stream_path, archive)
        blob = archive.read_bytes()
        magic, count, ck_hash, body_hash = HEADER.unpack(blob[:HEADER.size])
        if not (magic == MAGIC and count == len(data) == enc["symbols"]
                and ck_hash.hex() == inputs["checkpoint_sha256"][arm]
                and body_hash.hex() == digest(blob[HEADER.size:])
                and enc["file_bytes"] == len(blob) == HEADER.size + enc["body_bytes"]
                and all(enc[k] == prep[k] for k in ("hits", "misses", "low"))):
            raise ValueError(f"{arm}: coded file does not match expected stream")
        summary = dict(**enc, encode_seconds=et, raw_bytes=len(raw), coded_file_bpb=8*len(blob)/len(raw),
                       checkpoint_bytes=ck_bytes, one_copy_plus_file_bytes=ck_bytes+len(blob),
                       two_copies_plus_file_bytes=2*ck_bytes+len(blob), coded_sha256=digest(blob))
        write_json(folder / "encoded.json", summary)
        print(arm, "encoded:", len(blob), "B; starting independent decoder", flush=True)
        dec, dt = invoke("decode", archive, recovered)
        decoded = recovered.read_bytes()
        restored = inverse(decoded)
        if enc != dec or decoded != data or restored != raw:
            raise ValueError(f"{arm}: round trip verification failed")
        summary.update(decode_seconds=dt, identical=True, restored_raw_sha256=digest(restored))
        write_json(folder / "verified.json", summary)
        print(arm, "verified:", json.dumps(summary), flush=True)
        return summary

    with ThreadPoolExecutor(max_workers=len(ARMS)) as executor:
        results = dict(zip(ARMS, executor.map(roundtrip, ARMS), strict=True))
    if len({r["gate_bits"] for r in results.values()}) != 1:
        raise ValueError("models disagree on fixed gate cost")
    write_json(OUT / "verified.json", dict(**inputs, header_bytes=HEADER.size, results=results,
               ranking=sorted(ARMS, key=lambda a: results[a]["file_bytes"]),
               note="Actual file incl. header per original byte; weights and codec code excluded from bpb."))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
