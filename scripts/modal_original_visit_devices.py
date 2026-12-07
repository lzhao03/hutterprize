"""Time the original four-stage forward visit with one executable on L40S and H100."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import modal
from modal_h100_fused_visit import ROOT, SOURCE_DIR, cpu_image, gpu_image, run_command, sha256
from modal_h100_preserve_visit import profile

UNITS = ("h100_visit_bench.cu", "h100_visit_reference.cu")
SOURCES = (*UNITS, "h100_visit_reference.cuh", "h100_visit_kernels.cuh", "chained_mlp_stages.cuh",
           "flash_attn_stages.cuh", "gemm_stages.cuh", "stagger_stages.cuh", "common.cuh", "megakernel_types.h")
app = modal.App("hutter-original-visit-devices")


def runner_image(base: modal.Image) -> modal.Image:
    for name in ("modal_h100_preserve_visit.py", "modal_original_visit_devices.py"):
        base = base.add_local_file(Path(__file__).with_name(name), f"/opt/h100visit/{name}")
    return base


@app.function(image=runner_image(cpu_image), serialized=True, cpu=2, memory=8192, timeout=180, retries=0)
def build(sources: dict[str, bytes]) -> tuple[bytes, dict[str, Any]]:
    from l40s_sm89_build import CUTLASS_COMMIT, _fetch_cutlass_headers

    if set(sources) != set(SOURCES):
        raise ValueError("Unexpected source list")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, contents in sources.items():
            (folder / name).write_bytes(contents)
        cutlass = _fetch_cutlass_headers(folder)
        cmd = ["nvcc", "-O3", "--std=c++17", "-gencode", "arch=compute_89,code=sm_89",
               "-gencode", "arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "--extended-lambda",
               "-lineinfo", "-DHUTTER_L40S_CUTLASS", "-DHUTTER_ORIGINAL_VISIT_ONLY", f"-I{cutlass}",
               *UNITS, "-o", "visit"]
        subprocess.run(cmd, cwd=folder, check=True, timeout=150)
        binary = (folder / "visit").read_bytes()
        return binary, dict(sha256=sha256(binary), flags=cmd, cutlass_commit=CUTLASS_COMMIT,
                            sources={k: sha256(v) for k, v in sources.items()})


def measure(binary: bytes, digest: str, device: str) -> dict[str, Any]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    smi = ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem", "--format=csv,noheader"]
    gpu = subprocess.check_output(smi, text=True).strip()
    if device not in gpu:
        raise ValueError(gpu)
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "visit"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        timed = run_command([str(exe)], 35)
        if "error" in timed:
            raise RuntimeError(timed)
        benchmark = json.loads(next(line[7:] for line in timed["log"].splitlines() if line.startswith("RESULT ")))
        if not benchmark["outputs_pass"]:
            raise ValueError("Output validation failed")
        stages = profile(exe, "production", True)
        if "error" in stages:
            raise RuntimeError(stages["error"])
    return dict(gpu_at_start=gpu, gpu_at_end=subprocess.check_output(smi, text=True).strip(),
                benchmark=benchmark, stage_profile=stages, gpu_function_seconds=perf_counter()-start)


gpu_runner = runner_image(gpu_image)


@app.function(image=gpu_runner, serialized=True, gpu="L40S", cpu=2, memory=4096, timeout=90, retries=0,
              max_containers=1, scaledown_window=2)
def measure_ada(binary: bytes, digest: str) -> dict[str, Any]:
    return measure(binary, digest, "L40S")


@app.function(image=gpu_runner, serialized=True, gpu="H100", cpu=2, memory=4096, timeout=90, retries=0,
              max_containers=1, scaledown_window=2)
def measure_hopper(binary: bytes, digest: str) -> dict[str, Any]:
    return measure(binary, digest, "H100")


@app.local_entrypoint()
def main() -> None:
    sources = {name: (SOURCE_DIR / name).read_bytes() for name in SOURCES}
    binary, info = build.remote(sources)
    if sha256(binary) != info["sha256"] or info["sources"] != {k: sha256(v) for k, v in sources.items()}:
        raise ValueError("Build provenance mismatch")
    calls = {name: fn.spawn(binary, info["sha256"])
             for name, fn in (("L40S", measure_ada), ("H100", measure_hopper))}
    runs = {name: call.get() for name, call in calls.items()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = ROOT / "runs/byte_transformer" / f"original-visit-devices-{stamp}" / "comparison.json"
    path.parent.mkdir()
    path.write_text(json.dumps(dict(build=info, devices=runs), indent=2, allow_nan=False) + "\n")
    print(path, flush=True)
