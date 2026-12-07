"""Compare independent and multicast TMA loads in clustered H100 attention backward."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import BadZipFile, ZipFile

import modal


ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "src/kernels/l40s/csrc"
SOURCES = ("h100_kv_multicast_probe.cu", "h100_kv_multicast_bench.cu")
HEADERS = ("h100_kv_multicast_probe.cuh", "common.cuh", "flash_attn_stages.cuh", "megakernel_types.h")
CUDA_IMAGE = "nvidia/cuda:12.8.0-devel-ubuntu22.04"
NVCC_FLAGS = ("-O3", "--std=c++17", "-arch=sm_90a", "--expt-relaxed-constexpr", "-lineinfo", "--keep", "-Xptxas=-v")
app = modal.App("hutter-h100-kv-multicast")
image = (modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
         .env({"PYTHONPATH": "/opt/hutter_h100"})
         .add_local_file(Path(__file__), "/opt/hutter_h100/modal_h100_kv_multicast.py"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@app.function(image=image, serialized=True, cpu=2, memory=4096, timeout=180, retries=0,
              max_containers=1, scaledown_window=2)
def compile_probe(sources: dict[str, bytes]) -> dict[str, Any]:
    start = perf_counter()
    if set(sources) != set(SOURCES + HEADERS):
        raise ValueError("Unexpected probe source files")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name, data in sources.items():
            (directory / name).write_bytes(data)
        cmd = ["nvcc", *NVCC_FLAGS, *SOURCES, "-o", "probe", "-L/usr/local/cuda/lib64/stubs", "-lcuda"]
        build = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, timeout=135)
        if build.returncode:
            raise RuntimeError(build.stderr[-12000:])
        # Retain the architecture operation emitted by nvcc for each kernel.
        copies: dict[str, dict[str, int]] = {}
        for path in directory.glob("*.ptx"):
            kernel = path.name
            for line in path.read_text().splitlines():
                if ".entry " in line:
                    kernel = line.split(".entry ", 1)[1].split("(", 1)[0].strip()
                if "cp.async.bulk.tensor." in line:
                    opcode = line.split("cp.async.bulk.tensor.", 1)[1].split()[0]
                    counts = copies.setdefault(kernel, {})
                    counts[opcode] = counts.get(opcode, 0) + 1
        if not any("multicast::cluster" in op for counts in copies.values() for op in counts):
            raise RuntimeError(f"No tensor multicast instruction in the compiled PTX: {copies}")
        binary = (directory / "probe").read_bytes()
        version = subprocess.check_output(["nvcc", "--version"], text=True).strip()
        return dict(binary=binary, binary_sha256=sha256(binary), compiler=version,
                    compile_command=cmd, ptx_tma_operations=copies, compile_log=build.stderr[-16000:],
                    cuda_sources_sha256={k: sha256(v) for k, v in sources.items()},
                    cpu_function_seconds=perf_counter() - start)


@app.function(image=image, serialized=True, gpu="H100", cpu=2, memory=4096, timeout=75, retries=0,
              max_containers=1, scaledown_window=2)
def measure(binary: bytes, digest: str) -> dict[str, Any]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    smi = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.mem,power.draw",
           "--format=csv,noheader"]
    before = subprocess.check_output(smi, text=True).strip()
    if "H100" not in before:
        raise RuntimeError(f"Unexpected GPU: {before}")
    result: dict[str, Any] = {"gpu_at_start": before}
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        try:
            run = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True, timeout=53)
            result.update(returncode=run.returncode, stdout=run.stdout[-24000:], stderr=run.stderr[-8000:])
            if run.returncode:
                result["error"] = f"Probe exited {run.returncode}: {(run.stdout + run.stderr)[-3500:]}"
            else:
                result["benchmark"] = json.loads(next(line[7:] for line in reversed(run.stdout.splitlines())
                                                      if line.startswith("RESULT ")))
        except subprocess.TimeoutExpired as exc:
            result.update(error=f"Probe exceeded {exc.timeout} seconds",
                          stdout=(exc.stdout or b"")[-24000:].decode(errors="replace"),
                          stderr=(exc.stderr or b"")[-8000:].decode(errors="replace"))
        except (StopIteration, ValueError) as exc:
            result["error"] = f"Probe emitted no valid RESULT: {exc!r}"
    result.update(gpu_at_end=subprocess.check_output(smi, text=True).strip(), gpu_function_seconds=perf_counter() - start)
    return result


def cached_binary(sources: dict[str, bytes]) -> tuple[dict[str, Any], bool]:
    hashes = {name: sha256(data) for name, data in sources.items()}
    manifest = dict(sources=hashes, runner_sha256=sha256(Path(__file__).read_bytes()), image=CUDA_IMAGE)
    key = sha256(json.dumps(manifest, sort_keys=True).encode())
    folder = ROOT / "runs/byte_transformer/cache/sm90a"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / (key + ".zip")
    with suppress(FileNotFoundError, KeyError, ValueError, BadZipFile):
        with ZipFile(archive) as zf:
            meta = json.loads(zf.read("metadata.json"))
            binary = zf.read("probe")
        if meta["manifest"] == manifest and sha256(binary) == meta["binary_sha256"]:
            return dict(meta, binary=binary), True

    print("Building the SM90a probe on CPU", flush=True)
    obj = compile_probe.remote(sources)
    binary = obj.pop("binary")
    if obj["cuda_sources_sha256"] != hashes or obj["binary_sha256"] != sha256(binary):
        raise ValueError("CPU build did not match the local sources or executable hash")
    obj["manifest"] = manifest
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        temporary = Path(file.name)
    try:
        with ZipFile(temporary, "w") as zf:
            zf.writestr("metadata.json", json.dumps(obj))
            zf.writestr("probe", binary)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(obj, binary=binary), False


@app.local_entrypoint()
def main(cpu_only: bool = False) -> None:
    start = perf_counter()
    build, reused = cached_binary({name: (CSRC / name).read_bytes() for name in SOURCES + HEADERS})
    binary = build.pop("binary")
    print("Verified SM90a binary", build["binary_sha256"][:16], "cache hit", reused, flush=True)
    if cpu_only:
        return
    result = measure.remote(binary, build["binary_sha256"])
    result.update(cpu_build=build, used_local_cache=reused, local_wall_seconds=perf_counter() - start)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = ROOT / "runs/byte_transformer" / ("h100-kv-multicast-" + stamp) / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out, "GPU function seconds", round(result["gpu_function_seconds"], 2), flush=True)
    if "error" in result:
        raise SystemExit(result["error"])
