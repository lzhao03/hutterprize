"""Compare resident MMA shapes, exact-GELU up projections and batch-32 cuBLASLt baselines."""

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

from modal_b200_mma_cadence import ROOT, image

app = modal.App("hutter-b200-skinny")
bench_image = image.add_local_file(Path(__file__), "/opt/h100visit/modal_b200_skinny.py")
sources = ("b200_mma_cadence.cu", "b200_skinny_up.cu", "b200_skinny_bench.cu", "b200_skinny_blas.cuh",
           "b200_skinny_test.cuh", "common.cuh", "megakernel_types.h")


@app.function(image=bench_image, serialized=True, cpu=3, memory=4096, timeout=180, retries=0, scaledown_window=2)
def build(files: dict[str, bytes]) -> tuple[dict[str, bytes], dict[str, str]]:
    if set(files) != set(sources):
        raise ValueError("Unexpected source set")
    flags = ["nvcc", "-O3", "-std=c++17", "-arch=sm_100a", "-Xptxas=-v"]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, content in files.items():
            (folder / name).write_bytes(content)
        programs = {"resident": ["b200_mma_cadence.cu"],
                    "projections": ["b200_skinny_up.cu", "b200_skinny_bench.cu", "-L/usr/local/cuda/lib64/stubs",
                                    "-lcuda", "-lcublasLt", "-lcublas"]}
        binaries, logs = {}, {}
        for program, args in programs.items():
            run = subprocess.run([*flags, *args, "-o", program], cwd=folder, capture_output=True, text=True, timeout=90)
            if run.returncode:
                errors = [line for line in run.stderr.splitlines() if "error" in line.lower()]
                raise RuntimeError("\n".join(errors[:15]) + "\n" + run.stderr[-3000:])
            binaries[program] = (folder / program).read_bytes()
            logs[program] = run.stderr
        return binaries, logs


@app.function(image=bench_image, serialized=True, gpu="B200", cpu=1, memory=3072, timeout=90,
              retries=0, max_containers=1, scaledown_window=2)
def measure(binaries: dict[str, bytes]) -> dict[str, Any]:
    start = perf_counter()
    record: dict[str, Any] = {}
    smi = ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem", "--format=csv,noheader"]
    record["gpu_start"] = subprocess.check_output(smi, text=True).strip()
    with TemporaryDirectory() as tmp:
        for name, args in (("resident", ["--skinny"]), ("projections", [])):
            path = Path(tmp) / name
            path.write_bytes(binaries[name])
            path.chmod(0o700)
            run = subprocess.run([str(path), *args], capture_output=True, text=True, timeout=45)
            output = next((line[7:] for line in run.stdout.splitlines() if line.startswith("RESULT ")), None)
            record[name] = json.loads(output) if output else {}
            if run.returncode or not output:
                record[name]["error"] = {"status": run.returncode, "log": (run.stdout + run.stderr)[-3000:]}
    record["gpu_end"] = subprocess.check_output(smi, text=True).strip()
    record["gpu_function_seconds"] = perf_counter() - start
    return record


@app.local_entrypoint()
def main() -> None:
    source_dir = ROOT / "src/kernels/l40s/csrc"
    files = {name: (source_dir / name).read_bytes() for name in sources}
    binaries, compiler = build.remote(files)
    print("Compiled both sm_100a benchmarks", flush=True)
    report = measure.remote(binaries)
    report["source_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    report["binary_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in binaries.items()}
    report["compiler_log"] = compiler
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "runs/byte_transformer" / f"b200-skinny-{stamp}"
    folder.mkdir()
    output = folder / "comparison.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output, "GPU function seconds", round(report["gpu_function_seconds"], 2), flush=True)
    if any(not report[name].get("outputs_pass") or "error" in report[name] for name in binaries):
        raise SystemExit("Benchmark or numerical validation failed")
