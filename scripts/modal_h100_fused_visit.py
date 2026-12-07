"""Compare one full forward visit as four launches or one kernel on a single H100."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from contextlib import suppress
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import BadZipFile, ZipFile

import modal


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "src/kernels/l40s/csrc"
CUDA_SOURCES = ("h100_visit_bench.cu", "h100_visit_kernels.cu", "h100_visit_reference.cu")
SOURCES = (*CUDA_SOURCES, "h100_visit_kernels.cuh", "h100_visit_reference.cuh", "h100_visit_wgmma.cuh", "gemm_stages.cuh",
           "flash_attn_stages.cuh", "stagger_stages.cuh", "chained_mlp_stages.cuh", "common.cuh", "megakernel_types.h")
CUDA_IMAGE = "nvidia/cuda:12.8.0-devel-ubuntu22.04"
NCU = "/opt/nvidia/nsight-compute/2025.2.1/ncu"
NCU_DEB = ("https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/"
           "nsight-compute-2025.2.1_2025.2.1.3-1_amd64.deb")
METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum")
TENSOR_ACTIVE = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
app = modal.App("hutter-h100-fused-visit")
base = modal.Image.from_registry(CUDA_IMAGE, add_python="3.12").env({"PYTHONPATH": "/opt/h100visit"})
counter_base = base.run_commands(
    f"python -c \"from urllib.request import urlretrieve; urlretrieve('{NCU_DEB}', '/tmp/nsight.deb')\""
    f" && dpkg-deb -x /tmp/nsight.deb / && rm /tmp/nsight.deb && {NCU} --version"
)
module_name = "/opt/h100visit/modal_h100_fused_visit.py"
cpu_image = base.add_local_file(Path(__file__), module_name).add_local_file(
    Path(__file__).with_name("l40s_sm89_build.py"), "/opt/h100visit/l40s_sm89_build.py"
)
gpu_image = counter_base.add_local_file(Path(__file__), module_name)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def native_instructions(folder: Path, compiler_log: str) -> dict[str, Any]:
    for path in folder.glob("*.ptx"):
        ptx = path.read_text()
        if not re.search(r"^\s*\.target\s+sm_90a\b", ptx, re.MULTILINE):
            continue
        entry = re.search(r"\.entry\s+(\w*visit_hopper_native\w*)\s*\(", ptx)
        if entry:
            break
    else:
        raise ValueError("Missing visit_hopper_native PTX entry")
    symbol = entry[1]
    start = ptx.index("{", entry.end())
    # Inline assembly has its own scopes; match the entry's outer brace.
    depth = 1
    end = start + 1
    while depth and end < len(ptx):
        depth += (ptx[end] == "{") - (ptx[end] == "}")
        end += 1
    body = ptx[start:end]
    required = ("wgmma.mma_async", "wgmma.commit_group", "wgmma.wait_group",
                "cp.async.bulk.tensor", "mbarrier.arrive.expect_tx", "mbarrier.try_wait")
    ptx_counts = {op: body.count(op) for op in required}
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", symbol, "visit"],
                                   cwd=folder, text=True)
    # Keep concrete opcode counts. These are static sites, not dynamic work.
    opcodes = Counter(re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@[!\w]+\s+)?([A-Z][A-Za-z0-9_.]+)", sass))
    families = ("HGMMA", "UTMA", "SYNCS", "WARPGROUP", "DEPBAR", "HMMA")
    key_sass = {op: n for op, n in opcodes.items() if op.startswith(families)}
    if not all(ptx_counts.values()) or not any(op.startswith("HGMMA") for op in key_sass):
        raise ValueError(f"Missing native instructions in {symbol}: PTX {ptx_counts}, SASS {key_sass}")
    resource_start = compiler_log.index("Function properties for " + symbol)
    resource = compiler_log[resource_start:].splitlines()[:3]
    return dict(symbol=symbol, ptx=ptx_counts, sass=key_sass, ptxas=resource)


@app.function(image=cpu_image, serialized=True, cpu=2, memory=8192, timeout=240, retries=0,
              max_containers=1, scaledown_window=2)
def compile_visit(sources: dict[str, bytes]) -> dict[str, Any]:
    from l40s_sm89_build import CUTLASS_ARCHIVE_SHA256, CUTLASS_COMMIT, _fetch_cutlass_headers

    if set(sources) != set(SOURCES):
        raise ValueError("Unexpected source files")
    start = perf_counter()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, data in sources.items():
            (folder / name).write_bytes(data)
        include = _fetch_cutlass_headers(folder)
        cmd = ["nvcc", "-O3", "--std=c++17", "-arch=sm_90a", "--expt-relaxed-constexpr", "--extended-lambda",
               "-lineinfo", "--keep", "-Xptxas=-v", "-DHUTTER_L40S_CUTLASS", f"-I{include}", *CUDA_SOURCES,
               "-L/usr/local/cuda/lib64/stubs", "-lcuda", "-o", "visit"]
        build = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=180)
        if build.returncode:
            raise RuntimeError("nvcc failed\n" + (build.stdout + build.stderr)[-15000:])
        binary = (folder / "visit").read_bytes()
        instructions = native_instructions(folder, build.stderr)
        return dict(binary=binary, binary_sha256=sha256(binary), source_sha256={k: sha256(v) for k, v in sources.items()},
                    nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip(), flags=cmd,
                    cutlass_commit=CUTLASS_COMMIT, cutlass_archive_sha256=CUTLASS_ARCHIVE_SHA256,
                    native_instruction_evidence=instructions,
                    compiler_log=build.stderr[-18000:], cpu_function_seconds=perf_counter() - start)


def parse_counters(raw: str, expected: int, tensor_active: bool = False) -> list[dict[str, Any]]:
    headers: list[str] = []
    data: list[dict[str, Any]] = []
    units: dict[str, str] = {}
    for fields in csv.reader(StringIO(raw)):
        if fields[:1] == ["ID"]:
            headers = fields
        elif headers and len(fields) == len(headers):
            row = dict(zip(headers, fields, strict=True))
            if not row["ID"]:
                units = row
            elif row["ID"].isdigit():
                record = dict(id=int(row["ID"]), name=row.get("Kernel Name") or row.get("Range Name"),
                              **{m: int(float(row[m].replace(",", ""))) for m in METRICS})
                if tensor_active:
                    record[TENSOR_ACTIVE] = float(row[TENSOR_ACTIVE].replace(",", ""))
                data.append(record)
    if (len(data) != expected or len({row["id"] for row in data}) != expected
            or any(units.get(m) != "byte" for m in METRICS)):
        raise ValueError(f"Expected {expected} row(s) in bytes, got {len(data)}, {units}")
    return data


def run_command(cmd: list[str], timeout: int, log_limit: int = 20000) -> dict[str, Any]:
    try:
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        log = (exc.stdout or b"").decode(errors="replace")
        return dict(error=f"Timeout after {timeout}s", log=log[-12000:], command=cmd)
    result: dict[str, Any] = dict(status=run.returncode, log=run.stdout[-log_limit:], command=cmd)
    if run.returncode:
        result["error"] = f"Process exited {run.returncode}"
    return result


def profile(exe: Path, mode: str, range_replay: bool = True, tensor_active: bool = False) -> dict[str, Any]:
    csv_path = exe.parent / f"{mode}-{range_replay}.csv"
    replay = ["--replay-mode", "app-range"] if range_replay else [
        "--replay-mode", "application", "--profile-from-start", "off", "--graph-profiling", "node",
    ]
    metrics = (*METRICS, TENSOR_ACTIVE) if tensor_active else METRICS
    cmd = [NCU, *replay, "--cache-control", "none", "--clock-control", "none", "--page", "raw",
           "--csv", "--print-units", "base", "--metrics", ",".join(metrics), "--log-file", str(csv_path),
           str(exe), "--profile", mode]
    out = run_command(cmd, 25)
    raw = csv_path.read_text(errors="replace") if csv_path.exists() else ""
    out.update(raw_csv=raw, replay="app-range" if range_replay else "application")
    if "error" not in out:
        try:
            rows = parse_counters(raw, 1 if range_replay or mode in ("fused", "hopper") else 4, tensor_active)
            out.update(rows=rows, bytes={m: sum(row[m] for row in rows) for m in METRICS})
        except (KeyError, ValueError) as exc:
            out["error"] = str(exc)
    return out


@app.function(image=gpu_image, serialized=True, gpu="H100", cpu=2, memory=4096, timeout=220, retries=0,
              max_containers=1, scaledown_window=2)
def measure(binary: bytes, digest: str) -> dict[str, Any]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    smi = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.mem", "--format=csv,noheader"]
    gpu = subprocess.check_output(smi, text=True).strip()
    if "H100" not in gpu:
        raise RuntimeError(f"Unexpected GPU: {gpu}")
    result: dict[str, Any] = dict(gpu_at_start=gpu, ncu=subprocess.check_output([NCU, "--version"], text=True).strip())
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "h100_visit_bench"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        timing = run_command([str(exe)], 45)
        result["timing_process"] = timing
        if timing.get("status") in (0, 2):
            try:
                result["benchmark"] = json.loads(next(line[7:] for line in timing["log"].splitlines()
                                                      if line.startswith("RESULT ")))
            except (StopIteration, ValueError) as exc:
                timing["error"] = f"No valid benchmark result: {exc!r}"
        if "error" in timing:
            result["error"] = timing["error"]
        if "benchmark" in result:
            profiles = {}
            for mode in ("production", "control", "fused", "hopper"):
                counters = profile(exe, mode, tensor_active=mode in ("fused", "hopper"))
                if "error" in counters:
                    retry = profile(exe, mode, range_replay=False)
                    retry["first_attempt"] = counters
                    counters = retry
                profiles[mode] = counters
            result["hbm"] = profiles
            if any("error" in arm for arm in profiles.values()):
                result["error"] = (result.get("error", "") + " Incomplete HBM counters").strip()
    result.update(gpu_at_end=subprocess.check_output(smi, text=True).strip(), gpu_function_seconds=perf_counter() - start)
    return result


def cached_build(sources: dict[str, bytes]) -> tuple[dict[str, Any], bool]:
    hashes = {k: sha256(v) for k, v in sources.items()}
    key = sha256(json.dumps([hashes, sha256(Path(__file__).read_bytes()),
                             sha256(Path(__file__).with_name("l40s_sm89_build.py").read_bytes())],
                            sort_keys=True).encode())
    folder = ROOT / "runs/byte_transformer/cache/sm90a"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{key}.zip"
    with suppress(FileNotFoundError, KeyError, ValueError, BadZipFile):
        with ZipFile(archive) as zf:
            build, binary = json.loads(zf.read("metadata.json")), zf.read("visit")
        if build["source_sha256"] == hashes and build["binary_sha256"] == sha256(binary):
            return dict(build, binary=binary), True
    build = compile_visit.remote(sources)
    binary = build.pop("binary")
    if build["source_sha256"] != hashes or sha256(binary) != build["binary_sha256"]:
        raise ValueError("Unexpected build provenance")
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, "w") as zf:
            zf.writestr("metadata.json", json.dumps(build))
            zf.writestr("visit", binary)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(build, binary=binary), False


@app.local_entrypoint()
def main(cpu_only: bool = False) -> None:
    start = perf_counter()
    build, reused = cached_build({name: (SOURCE_DIR / name).read_bytes() for name in SOURCES})
    binary = build.pop("binary")
    print("Verified executable", build["binary_sha256"], "cache hit", reused, flush=True)
    if cpu_only:
        return
    result = measure.remote(binary, build["binary_sha256"])
    result.update(cpu_build=build, used_local_cache=reused, local_wall_seconds=perf_counter() - start)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs/byte_transformer" / ("h100-fused-visit-" + stamp) / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out, "GPU function seconds", round(result["gpu_function_seconds"], 2), flush=True)
    if "error" in result:
        raise SystemExit(result["error"])
