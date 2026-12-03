"""Oracle headroom against the local classical PPM on the matched raw 10 MB."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from experiments.byte_transformer.ppm_features import ensure_cpp_generator
from experiments.predictors.compare import PPMPredictor
from experiments.predictors.wiki_gate import inverse, transform


def screen(top, actual, hit, threshold):
    high = top >= threshold
    miss = high & ~hit
    hits = high & hit
    # Charge the gate for every confident event, even the rare expensive misses.
    fixed = -np.log2(top[hits]).sum() - np.log2(1.0 - top[miss]).sum()
    residual = -np.log2(actual[miss] / (1.0 - top[miss])).sum()
    low = -np.log2(actual[~high]).sum()
    n = len(top)
    return dict(threshold=threshold, skipped_hits=int(hits.sum()), confident_misses=int(miss.sum()),
                supervised_targets=int(n-hits.sum()), fixed_bpb=fixed/n,
                miss_headroom_bpb=residual/n, low_headroom_bpb=low/n, oracle_headroom_bpb=(residual+low)/n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wiki-transform", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = Path("runs/byte_transformer/rope4-l4-bf16-b16-10mb-40epochs")
    summary = json.loads((run / "summary.json").read_text())
    ppm_bpb = json.loads((run / "mixer.json").read_text())["results"]["overall"]["models"]["ppm"]["bits_per_byte"]
    start, end = summary["slice"]
    path = Path("data/enwik9")
    with path.open("rb") as f:
        f.seek(start)
        data = f.read(end-start)
    assert hashlib.sha256(data).hexdigest() == summary["original_sha256"]
    original_bytes = len(data)
    if args.wiki_transform:
        transformed = transform(data)
        assert inverse(transformed) == data
        data = transformed
    y = np.frombuffer(data, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        stats = Path(tmp) / "stats"
        input_path, offset = path, start
        if args.wiki_transform:
            input_path, offset = Path(tmp) / "stream", 0
            input_path.write_bytes(data)
        subprocess.run([ensure_cpp_generator(tmp), input_path, str(offset), str(len(y)), stats, "--gate-stats"], check=True)
        records = np.memmap(stats, dtype=[("guess", "u1"), ("top", "=f8"), ("actual", "=f8")], mode="r")
        assert len(records) == len(y)
        top, actual = records["top"], records["actual"]
        assert ((actual > 0) & (actual <= top) & (top < 1)).all()
        # Check the argmax (including ties) against the independent online predictor.
        ref = PPMPredictor()
        for i in range(512):
            history = data[max(0, i-4):i]
            probs = np.array([ref.probability(history, j) for j in range(256)])
            assert np.isclose(probs.max(), top[i]) and probs.argmax() == records["guess"][i]
            ref.update(history, data[i])
        baseline = float(-np.log2(actual).mean())
        if not args.wiki_transform:
            assert math.isclose(baseline, ppm_bpb, abs_tol=1e-8)
        rows = [screen(top, actual, records["guess"] == y, t) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]
        for row in rows:
            assert math.isclose(row["fixed_bpb"]+row["oracle_headroom_bpb"], baseline, abs_tol=1e-8)
    result = dict(source=("wiki-gate-v1" if args.wiki_transform else "raw enwik9") + "; cold local order-4 PPM, not cmix-neif PPMd", slice=[start,end],
                  original_bytes=original_bytes, stream_sha256=hashlib.sha256(data).hexdigest(),
                  sha256=summary["original_sha256"], bytes=len(y), baseline_ppm_bpb=baseline,
                  matched_packed_ptq_file_bytes=1718999, two_copy_weight_bpb=2*1718999*8/len(y), rows=rows)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
