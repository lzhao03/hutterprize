"""Measure training-equivalent forward handoffs around the original H100 kernels."""
from __future__ import annotations

import csv
import json
import os
import subprocess
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import modal
from modal_h100_fused_visit import NCU, ROOT, SOURCE_DIR, cpu_image, gpu_image, run_command, sha256

COMPILE = ("h100_visit_preserve_bench.cu", "h100_visit_reference.cu", "h100_visit_kernels.cu",
           "h100_visit_cache.cu", "h100_visit_preserved.cu", "h100_visit_out_mlp.cu")
SOURCES = (*COMPILE, "h100_visit_compare.cuh", "h100_visit_bench.cu", "h100_visit_reference.cuh", "h100_visit_kernels.cuh",
           "h100_visit_wgmma.cuh", "h100_visit_cache.cuh", "h100_visit_preserved.cuh", "h100_visit_out_mlp.cuh",
           "gemm_stages.cuh", "flash_attn_stages.cuh", "stagger_stages.cuh", "chained_mlp_stages.cuh",
           "common.cuh", "megakernel_types.h")
# Labels mirror the ordering in the graph launcher, also asserted by the graph-node checks.
STAGES = {
    "production": ("qkv", "attention", "output", "mlp"),
    "preserve_attn": ("qkv", "attention + output", "mlp"),
    "grouped_cache": ("qkv group 0", "attention group 0", "qkv group 1", "attention group 1", "output", "mlp"),
    "preserve_mlp": ("qkv", "attention", "output + mlp"),
}
BYTES = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum")
DURATION = "gpu__time_duration.sum"
app = modal.App("hutter-h100-preserve-visit")
module_path = "/opt/h100visit/modal_h100_preserve_visit.py"
build_image = cpu_image.add_local_file(Path(__file__), module_path)
measure_image = gpu_image.add_local_file(Path(__file__), module_path)


@app.function(image=build_image, serialized=True, cpu=2, memory=8192, timeout=300, retries=0,
              max_containers=1, scaledown_window=2)
def build(sources: dict[str, bytes]) -> dict[str, Any]:
    from l40s_sm89_build import CUTLASS_ARCHIVE_SHA256, CUTLASS_COMMIT, _fetch_cutlass_headers

    if set(sources) != set(SOURCES):
        raise ValueError("Unexpected CUDA source list")
    started = perf_counter()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, content in sources.items():
            (folder / name).write_bytes(content)
        include = _fetch_cutlass_headers(folder)
        cmd = ["nvcc", "-O3", "--std=c++17", "-arch=sm_90a", "--expt-relaxed-constexpr", "--extended-lambda",
               "-lineinfo", "-Xptxas=-v", "-DHUTTER_L40S_CUTLASS", f"-I{include}", *COMPILE,
               "-L/usr/local/cuda/lib64/stubs", "-lcuda", "-o", "visit"]
        compiled = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=250)
        if compiled.returncode:
            raise RuntimeError((compiled.stdout + compiled.stderr)[-18000:])
        binary = (folder / "visit").read_bytes()
        return dict(binary=binary, binary_sha256=sha256(binary), compiler_log=compiled.stderr[-22000:],
                    nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip(), command=cmd,
                    cutlass_commit=CUTLASS_COMMIT, cutlass_sha256=CUTLASS_ARCHIVE_SHA256,
                    sources={name: sha256(data) for name, data in sources.items()},
                    cpu_function_seconds=perf_counter()-started)


def parse(raw: str, count: int, metrics: tuple[str, ...]) -> list[dict[str, Any]]:
    lines = iter(csv.reader(StringIO(raw)))
    headers = next(r for r in lines if r[:1] == ["ID"])
    out = []
    units: dict[str, str] = {}
    for line in lines:
        if len(line) != len(headers):
            continue
        row = dict(zip(headers, line, strict=True))
        if not row["ID"]:
            units = row
        elif row["ID"].isdigit():
            out.append(dict(name=row.get("Kernel Name") or row.get("Range Name"), id=int(row["ID"]),
                            metrics={k: float(row[k].replace(",", "")) for k in metrics}))
    if len(out) != count or len({r["id"] for r in out}) != count:
        raise ValueError(f"Expected {count} profile rows, found {len(out)}")
    if any(units[k] != "byte" for k in BYTES) or (DURATION in metrics and units[DURATION] not in ("ns", "nsecond")):
        raise ValueError(f"Unexpected Nsight units: {[(k, units[k]) for k in metrics]}")
    return out


def profile(exe: Path, arm: str, nodes: bool) -> dict[str, Any]:
    opts = (["--replay-mode", "application", "--profile-from-start", "off", "--graph-profiling", "node",
             "--kernel-name-base", "demangled"] if nodes else ["--replay-mode", "app-range"])
    metrics = (*BYTES, DURATION) if nodes else BYTES
    csv_path = exe.parent / f"{arm}-{nodes}.csv"
    cmd = [NCU, *opts, "--cache-control", "none", "--clock-control", "none", "--page", "raw", "--csv",
           "--print-units", "base", "--metrics", ",".join(metrics), "--log-file", str(csv_path),
           str(exe), "--profile", arm]
    result = run_command(cmd, 25)
    raw = csv_path.read_text(errors="replace") if csv_path.exists() else ""
    result["raw_csv"] = raw
    if "error" not in result:
        try:
            rows = parse(raw, len(STAGES[arm]) if nodes else 1, metrics)
            if nodes:
                for row, label in zip(rows, STAGES[arm], strict=True):
                    row["stage"] = label
            result.update(rows=rows, totals={k: sum(r["metrics"][k] for r in rows) for k in metrics})
        except (ValueError, KeyError, StopIteration) as exc:
            result["error"] = repr(exc)
    return result


@app.function(image=measure_image, serialized=True, gpu="H100", cpu=2, memory=4096, timeout=270,
              max_containers=1, retries=0, scaledown_window=2)
def measure(binary: bytes, digest: str) -> dict[str, Any]:
    started = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest changed")
    smi = ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem", "--format=csv,noheader"]
    gpu = subprocess.check_output(smi, text=True).strip()
    if "H100" not in gpu:
        raise RuntimeError(gpu)
    result: dict[str, Any] = dict(gpu_at_start=gpu)
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "visit"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        timing = run_command([str(exe)], 45)
        result["timing_process"] = timing
        if timing.get("status") in (0, 2):
            try:
                result["benchmark"] = json.loads(next(line[7:] for line in timing["log"].splitlines()
                                                      if line.startswith("RESULT ")))
            except (StopIteration, ValueError) as exc:
                timing["error"] = f"No valid benchmark record: {exc!r}"
        if "error" in timing:
            result["error"] = timing["error"]
        elif timing.get("status") == 2:
            result["error"] = "Forward outputs or saved activations failed verification"
        if "benchmark" in result:
            for key, nodes in (("visit_traffic", False), ("stage_profile", True)):
                arms = {arm: profile(exe, arm, nodes) for arm in STAGES}
                result[key] = arms
                if any("error" in data for data in arms.values()):
                    result["error"] = f"{result.get('error', '')} Incomplete {key}".strip()
    result.update(gpu_at_end=subprocess.check_output(smi, text=True).strip(), gpu_function_seconds=perf_counter()-started)
    return result


def cached_build(sources: dict[str, bytes]) -> tuple[dict[str, Any], bool]:
    hashes = {k: sha256(v) for k, v in sources.items()}
    key = sha256(json.dumps([hashes, sha256(Path(__file__).read_bytes()),
                             sha256(Path(__file__).with_name("l40s_sm89_build.py").read_bytes())],
                            sort_keys=True).encode())
    folder = ROOT / "runs/byte_transformer/cache/sm90a"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.zip"
    if path.exists():
        with ZipFile(path) as archive:
            obj, binary = json.loads(archive.read("metadata.json")), archive.read("visit")
        if hashes == obj["sources"] and sha256(binary) == obj["binary_sha256"]:
            return dict(obj, binary=binary), True
    obj = build.remote(sources)
    binary = obj.pop("binary")
    if hashes != obj["sources"] or sha256(binary) != obj["binary_sha256"]:
        raise ValueError("Build source or executable hash mismatch")
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            archive.writestr("metadata.json", json.dumps(obj))
            archive.writestr("visit", binary)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return dict(obj, binary=binary), False


@app.local_entrypoint()
def main(cpu_only: bool = False) -> None:
    started = perf_counter()
    info, hit = cached_build({name: (SOURCE_DIR / name).read_bytes() for name in SOURCES})
    binary = info.pop("binary")
    print("Verified CPU-built executable", info["binary_sha256"], "cache hit", hit, flush=True)
    if cpu_only:
        return
    result = measure.remote(binary, info["binary_sha256"])
    result.update(cpu_build=info, used_local_cache=hit, local_wall_seconds=perf_counter()-started)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs/byte_transformer" / ("h100-preserved-visit-" + stamp) / "comparison.json"
    out.parent.mkdir()
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(out, "GPU function seconds", round(result["gpu_function_seconds"], 2), flush=True)
    if "error" in result:
        raise SystemExit(result["error"])
