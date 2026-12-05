"""Finish the CPU-only PPM/copy/neural score from one completed training export."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from experiments.predictors.compare import score


def publish_json(path, value):
    # Only publish complete JSON. A mixer published before an interruption can
    # be reused to finalize the summary without rescoring or touching the model.
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def historical_comparison(mixture, sha):
    path = Path("runs/hnet/predict-10mb-ctx1024-2epochs/mixer.json")
    if not path.is_file():
        return None
    historical = json.loads(path.read_text())
    if historical.get("input", {}).get("sha256") != sha:
        return {"input_sha256_match": False}
    for name in ("ppm", "ppm_copy"):
        if not math.isclose(mixture["overall"]["models"][name]["bits"],
                            historical["results"]["overall"]["models"][name]["bits"], rel_tol=1e-11):
            raise RuntimeError(f"historical {name} bit total mismatch")
    return {"path": str(path), "input_sha256_match": True, "ppm_bits_match": True,
            "ppm_copy_bits_match": True}


def finalize(run_dir, execution="separate_cpu"):
    start = perf_counter()
    training = json.loads((run_dir / "training.json").read_text())
    n = training["bytes"]
    offset, end = training["slice"]
    original = (run_dir / "original.bin").read_bytes()
    probabilities = np.load(run_dir / "probs.npy", mmap_mode="r", allow_pickle=False)
    if len(original) != n or end-offset != n or hashlib.sha256(original).hexdigest() != training["original_sha256"]:
        raise ValueError("original bytes do not match the training manifest")
    if (probabilities.shape != (n,) or probabilities.dtype != np.float64
            or hashlib.sha256(probabilities).hexdigest() != training["probability_values_sha256"]
            or not np.all((probabilities > 0) & (probabilities <= 1))):
        raise ValueError("probability export does not match the training manifest")

    meta = dict(offset=offset, bytes=n, end=end, sha256=training["original_sha256"])
    mixer_path, summary_path = run_dir / "mixer.json", run_dir / "summary.json"
    cached_mixer = mixer_path.exists()
    if cached_mixer:
        mixer = json.loads(mixer_path.read_text())
    else:
        if summary_path.exists():
            raise ValueError("summary exists without mixer; refusing to replace an unrelated result")
        t = perf_counter()
        result = score(original, probabilities)
        elapsed = perf_counter()-t
        mixer = dict(input=meta, variant=training["variant"], kv_taps=training["config"]["kv_taps"],
                     label_mapping={"hnet": "neural expert (ByteTransformer; not an HNet)",
                                    "variant": training["variant"]},
                     block_protocol="zero BOS per row; padding excluded", results=result,
                     historical_comparison=historical_comparison(result, meta["sha256"]),
                     probability_values_sha256=training["probability_values_sha256"], mixture_elapsed_s=elapsed)
    neural_bpb = mixer["results"]["overall"]["models"]["hnet"]["bits_per_byte"]
    if (mixer["input"] != meta or mixer["variant"] != training["variant"]
            or mixer["probability_values_sha256"] != training["probability_values_sha256"]
            or not math.isclose(neural_bpb, training["estimated_bits_per_byte"], rel_tol=0, abs_tol=1e-4)):
        raise ValueError("mixer does not agree with the training export")
    if summary_path.exists():
        completed = json.loads(summary_path.read_text())
        if (not all(completed.get(k) == v for k,v in training.items())
                or completed["mixture_elapsed_s"] != mixer["mixture_elapsed_s"]):
            raise ValueError("completed summary does not match the training run")
        return completed

    if not cached_mixer:
        publish_json(mixer_path, mixer)
    elapsed = mixer["mixture_elapsed_s"]
    stage = perf_counter()-start + (elapsed if cached_mixer else 0)
    summary = dict(**training, mixer_execution=execution, mixture_elapsed_s=elapsed,
                   mixer_stage_elapsed_s=stage,
                   overall_elapsed_s=training["training_stage_elapsed_s"]+stage)
    publish_json(summary_path, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = finalize(parser.parse_args().run_dir)
    print(f"CPU mixer: {result['mixture_elapsed_s']:.3f}s; wrote final results")
