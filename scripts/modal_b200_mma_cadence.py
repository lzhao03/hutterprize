"""Measure BF16 tcgen05 instruction cadence and tile throughput on B200."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "b200_mma_cadence.cu"
UP_WEIGHTS_SOURCE = "b200_up_weight_loading.cu"
app = modal.App("hutter-b200-mma-cadence")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONPATH": "/opt/h100visit"})
    .add_local_file(Path(__file__), "/opt/h100visit/modal_b200_mma_cadence.py")
)


@app.function(image=image, serialized=True, cpu=2, memory=3072, timeout=120, retries=0, scaledown_window=2)
def build(source: bytes, weight_loading: bool = False) -> tuple[bytes, str]:
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / SOURCE).write_bytes(source)
        flags = ["nvcc", "-O3", "-std=c++17", "-arch=sm_100a", "-Xptxas=-v", SOURCE, "-o", "cadence"]
        if weight_loading:
            flags.extend(["-L/usr/local/cuda/lib64/stubs", "-lcuda", "-lcublas"])
        compile_run = subprocess.run(flags, cwd=folder, capture_output=True, text=True, timeout=90)
        if compile_run.returncode:
            raise RuntimeError(compile_run.stderr)
        return (folder / "cadence").read_bytes(), compile_run.stderr


@app.function(image=image, serialized=True, gpu="B200", cpu=1, memory=2048, timeout=50, retries=0,
              max_containers=1, scaledown_window=2)
def measure(binary: bytes, tile_sweep: bool = False) -> dict[str, Any]:
    start = perf_counter()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "cadence"
        path.write_bytes(binary)
        path.chmod(0o700)
        command = [str(path)]
        if tile_sweep:
            command.append("--tile-sweep")
        run = subprocess.run(command, capture_output=True, text=True, timeout=35)
        if run.returncode:
            raise RuntimeError((run.stdout + run.stderr)[-5000:])
        line = next(row for row in run.stdout.splitlines() if row.startswith("RESULT "))
        return {"result": json.loads(line[7:]), "gpu_function_seconds": perf_counter() - start}


@app.local_entrypoint()
def main(tile_sweep: bool = False, weight_loading: bool = False) -> None:
    if tile_sweep and weight_loading:
        raise ValueError("Choose one benchmark per run")
    source = (ROOT / "src/kernels/l40s/csrc" / (UP_WEIGHTS_SOURCE if weight_loading else SOURCE)).read_bytes()
    binary, build_log = build.remote(source, weight_loading)
    print("Built native B200 calibration binary", flush=True)
    record = measure.remote(binary, tile_sweep)
    record.update(source_sha256=hashlib.sha256(source).hexdigest(), binary_sha256=hashlib.sha256(binary).hexdigest(),
                  ptxas=build_log)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiment = "up-weights" if weight_loading else "tiles" if tile_sweep else "cadence"
    folder = ROOT / "runs/byte_transformer" / f"b200-mma-{experiment}-{stamp}"
    folder.mkdir()
    target = folder / "comparison.json"
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(target, "GPU function seconds", round(record["gpu_function_seconds"], 2), flush=True)
    if weight_loading:
        for arm in record["result"]["cases"]:
            print(f"{arm['schedule']:>12} M={arm['m']:3} {arm['p50_us']:7.2f} us"
                  f" {arm['pflops']:.3f} PFLOP/s  mismatches={arm['wrong_elements']}")
    if tile_sweep:
        result = record["result"]
        print("    M     N  accumulators  instructions   PFLOP/s p10    p50    p90")
        for case in result["cases"]:
            rate = case["grid_pflops"]
            print(f"{case['m']:5d} {case['n']:5d} {case['accumulators']:13d} {case['count']:13d}"
                  f" {rate['p10']:13.3f} {rate['p50']:6.3f} {rate['p90']:6.3f}")
        print("Outputs passed", result["outputs_pass"], flush=True)
