import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.predictors.compare import PPM_MAX_ENTRIES, PPM_MAX_ORDER, PPMPredictor

QUANTIZER_VERSION = "rint_-8log2_clip0_255_v1"
CACHE_VERSION = 1


def full_distribution(ppm, history):
    probs = np.full(256, 1.0 / 256)
    for order in range(min(ppm.max_order, len(history)) + 1):
        entry = ppm.tables[order].get(ppm._suffix(history, order))
        if entry is None:
            continue
        total, counts = entry
        if total <= 0:
            continue
        distinct = len(counts)
        probs *= distinct / (total + distinct)
        keys = np.fromiter(counts.keys(), dtype=np.intp, count=distinct)
        vals = np.fromiter(counts.values(), dtype=np.float64, count=distinct)
        probs[keys] += vals / (total + distinct)
    return np.clip(np.rint(-8 * np.log2(probs)), 0, 255).astype(np.uint8)


def generate_python(data):
    data = bytes(data)
    ppm = PPMPredictor()
    history = b""
    output = np.empty((len(data), 256), dtype=np.uint8)
    for position, target in enumerate(data):
        output[position] = full_distribution(ppm, history)
        ppm.update(history, target)
        history += bytes((target,))
    return output


def cache_key(data):
    payload = {
        "version": CACHE_VERSION,
        "data_sha256": hashlib.sha256(bytes(data)).hexdigest(),
        "max_order": PPM_MAX_ORDER,
        "max_entries": PPM_MAX_ENTRIES,
        "quantizer": QUANTIZER_VERSION,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def cache_path(data, cache_dir):
    return Path(cache_dir) / f"ppm-features-{cache_key(data)}.u8"


def ensure_cpp_generator(cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("ppm_features.cpp")
    binary = cache_dir / "ppm-feature-generator"
    if binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
        return binary
    subprocess.run(
        [
            "clang++",
            "-O3",
            "-std=c++17",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def run_cpp_bytes(binary, data):
    data = bytes(data)
    with tempfile.NamedTemporaryFile(delete=False) as input_file:
        input_file.write(data)
        input_path = input_file.name
    with tempfile.NamedTemporaryFile(delete=False) as output_file:
        output_path = output_file.name
    try:
        subprocess.run(
            [str(binary), input_path, "0", str(len(data)), output_path],
            check=True,
            capture_output=True,
            text=True,
        )
        raw = Path(output_path).read_bytes()
    finally:
        Path(input_path).unlink(missing_ok=True)
        Path(output_path).unlink(missing_ok=True)
    expected_size = len(data) * 256
    if len(raw) != expected_size:
        raise RuntimeError(
            f"C++ feature size mismatch: got {len(raw)}, expected {expected_size}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(data), 256)


def validate_cpp_generator(binary):
    random_data = (
        np.random.default_rng(123).integers(0, 256, size=257, dtype=np.uint8).tobytes()
    )
    repetitive_data = (b"abababababababc" * 37) + b"\x00" * 19
    max_difference = 0
    for label, data in (("random", random_data), ("repetitive", repetitive_data)):
        expected = generate_python(data)
        actual = run_cpp_bytes(binary, data)
        if actual.shape != expected.shape:
            raise RuntimeError(f"{label} validation shape mismatch")
        if not np.all(actual[0] == 64):
            raise RuntimeError(f"{label} validation initial row is not uniform q=64")
        difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16)).max()
        max_difference = max(max_difference, int(difference))
        if difference > 1:
            raise RuntimeError(
                f"{label} validation quantized difference {difference} exceeds 1"
            )
    return max_difference


def get_feature_cache(data, cache_dir):
    data = bytes(data)
    if not data:
        raise ValueError("data must be nonempty")
    cache_dir = Path(cache_dir)
    path = cache_path(data, cache_dir)
    expected_size = len(data) * 256
    if path.exists():
        if path.stat().st_size != expected_size:
            raise RuntimeError(
                f"corrupt PPM feature cache size: got {path.stat().st_size}, "
                f"expected {expected_size}"
            )
        return path, "hit", 0.0

    start = perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    binary = ensure_cpp_generator(cache_dir)
    validate_cpp_generator(binary)
    with tempfile.NamedTemporaryFile(
        dir=cache_dir, prefix="ppm-input-", delete=False
    ) as input_file:
        input_file.write(data)
        input_path = Path(input_file.name)
    with tempfile.NamedTemporaryFile(
        dir=cache_dir, prefix=path.stem + ".tmp-", delete=False
    ) as output_file:
        output_path = Path(output_file.name)
    try:
        subprocess.run(
            [str(binary), str(input_path), "0", str(len(data)), str(output_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        if output_path.stat().st_size != expected_size:
            raise RuntimeError(
                f"generated PPM feature size mismatch: got {output_path.stat().st_size}, "
                f"expected {expected_size}"
            )
        os.replace(output_path, path)
    finally:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
    return path, "generated", perf_counter() - start
