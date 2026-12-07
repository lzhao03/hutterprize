"""Check four asynchronous stage replacements and register pressure on one H100."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import modal
from modal_h100_fused_visit import NCU, ROOT, SOURCE_DIR, cpu_image, gpu_image, run_command, sha256

UNITS = ("h100_original_async_bench.cu", "h100_visit_reference.cu", "h100_original_proj.cu",
         "h100_original_attn.cu", "h100_original_mlp.cu")
SOURCES = (*UNITS, "h100_visit_bench.cu", "h100_visit_reference.cuh", "h100_visit_compare.cuh",
           "h100_visit_kernels.cuh", "h100_visit_wgmma.cuh", "h100_original_async_visit.cuh",
           "h100_original_proj.cuh", "h100_original_attn.cuh", "h100_original_mlp.cuh",
           "common.cuh", "chained_mlp_stages.cuh", "stagger_stages.cuh", "gemm_stages.cuh",
           "flash_attn_stages.cuh", "megakernel_types.h")
VARIANTS = (("1000",), ("0100", "0200", "0300"), ("0010", "0020"), ("0001", "0002", "0003", "0004"))
CAPS = (240, 224, 192, 160)
STAGES = ("qkv", "attention", "output", "mlp")
METRICS = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum",
           "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
           "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
app = modal.App("hutter-h100-original-async")
module_path = "/opt/h100visit/modal_h100_original_async.py"


def compiler_stats(log: str) -> dict[str, Any]:
    entries = re.split(r"Compiling entry function '([^']+)'", log)
    result = {}
    for name, block in zip(entries[1::2], entries[2::2], strict=True):
        frame = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", block)
        regs = re.search(r"Used (\d+) registers", block)
        if not (regs and frame):
            continue
        demangled = subprocess.check_output(["c++filt", name], text=True).strip()
        result[demangled] = dict(registers=int(regs[1]), stack_bytes=int(frame[1]),
                                 spill_store_bytes=int(frame[2]), spill_load_bytes=int(frame[3]))
    return result


@app.function(image=cpu_image.add_local_file(Path(__file__), module_path), serialized=True, cpu=6, memory=16384,
              timeout=650, retries=0, max_containers=1, scaledown_window=2)
def build(sources: dict[str, bytes]) -> tuple[bytes, dict[str, Any]]:
    from l40s_sm89_build import CUTLASS_COMMIT, _fetch_cutlass_headers

    if set(sources) != set(SOURCES):
        raise ValueError("Unexpected source list")
    start = perf_counter()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, value in sources.items():
            (folder / name).write_bytes(value)
        include = _fetch_cutlass_headers(folder)
        flags = ["nvcc", "-O3", "--std=c++17", "-arch=sm_90a", "--expt-relaxed-constexpr", "--extended-lambda",
                 "-lineinfo", "-Xptxas=-v", "-DHUTTER_L40S_CUTLASS", f"-I{include}"]

        def compile_object(item: tuple[str, int]) -> tuple[str, dict[str, Any]]:
            source, cap = item
            label = source if not cap else f"mlp_cap_{cap}"
            extra = [f"-DHUTTER_MLP_REGISTER_CAP={cap}"] if cap else []
            cmd = [*flags, *extra, "-c", source, "-o", f"{label}.o"]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=folder, timeout=350)
            if proc.returncode:
                raise RuntimeError(f"{label}:\n{proc.stdout[-2000:]}\n{proc.stderr[-12000:]}")
            stats = compiler_stats(proc.stderr)
            if not stats:
                raise ValueError(f"No resource counts for {label}: {proc.stderr[-1500:]}")
            return label, stats

        with ThreadPoolExecutor(max_workers=4) as pool:
            resources = dict(pool.map(compile_object, [(f, 0) for f in UNITS]))
            cmd = ["nvcc", "-arch=sm_90a", *(f"{f}.o" for f in UNITS), "-L/usr/local/cuda/lib64/stubs",
                   "-lcuda", "-o", "visit"]
            subprocess.run(cmd, cwd=folder, check=True, timeout=30)
            resources.update(pool.map(compile_object, [("h100_original_mlp.cu", cap) for cap in CAPS]))
        binary = (folder / "visit").read_bytes()
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", "visit"], text=True, cwd=folder)
        functions = re.split(r"Function\s*:\s*(\S+)", sass)
        waits = {}
        for symbol, body in zip(functions[1::2], functions[2::2], strict=True):
            if not any(tag in symbol for tag in ("original_async_mlp", "original_attn_wgmma",
                                                 "original_out_wgmma", "original_qkv_wgmma")):
                continue
            name = subprocess.check_output(["c++filt", symbol], text=True).strip()
            waits[name] = dict(hgmma_sites=len(re.findall(r"\bHGMMA\.", body)),
                               wait_depths=[int(x, 16) for x in re.findall(
                                   r"WARPGROUP\.DEPBAR\.LE\s+[^,]+,\s*0x([\da-fA-F]+)", body)])
        return binary, dict(binary_sha256=sha256(binary), compiler_flags=flags, cutlass_commit=CUTLASS_COMMIT,
                            machine_code=waits,
                            nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip(),
                            sources={k: sha256(v) for k, v in sources.items()}, resources=resources,
                            cpu_function_seconds=perf_counter()-start)


def profile(exe: Path, code: str) -> dict[str, Any]:
    csv_path = exe.parent / f"{code}.csv"
    cmd = [NCU, "--replay-mode", "application", "--profile-from-start", "off", "--cache-control", "none",
           "--clock-control", "none", "--kernel-name-base", "demangled", "--page", "raw", "--csv", "--print-units",
           "base", "--metrics", ",".join(METRICS), "--log-file", str(csv_path), str(exe), "--profile", code]
    proc = run_command(cmd, 25)
    raw = csv_path.read_text(errors="replace") if csv_path.exists() else ""
    if "error" in proc:
        return dict(error=proc["error"], log=proc["log"][-1600:], raw=raw[-3000:])
    lines = iter(csv.reader(StringIO(raw)))
    header = next(row for row in lines if row[:1] == ["ID"])
    rows, units = [], {}
    for line in lines:
        if len(line) != len(header):
            continue
        row = dict(zip(header, line, strict=True))
        if not row["ID"]:
            units = {key: row[key] for key in METRICS}
        elif row["ID"].isdigit():
            rows.append(dict(kernel=row["Kernel Name"], metrics={k: float(row[k].replace(",", "")) for k in METRICS}))
    if len(rows) != 4 or units[METRICS[0]] not in ("ns", "nsecond"):
        raise ValueError(f"Unexpected profile: {len(rows)} rows, units {units}")
    return dict(stages=dict(zip(STAGES, rows, strict=True)), units=units)


def run_variant(exe: Path, code: str) -> dict[str, Any]:
    timed = run_command([str(exe), code], 12)
    if "error" in timed:
        return dict(error=timed["error"], log=timed["log"][-3000:])
    record = json.loads(next(row[7:] for row in timed["log"].splitlines() if row.startswith("RESULT ")))
    paired = [1000 * (new-old) for new, old in zip(record["candidate"]["samples_ms"],
                                                   record["reference"]["samples_ms"], strict=True)]
    record.update(paired_delta_us=paired, mean_delta_us=mean(paired), paired_wins=sum(x < 0 for x in paired))
    return record


@app.function(image=gpu_image.add_local_file(Path(__file__), module_path), serialized=True, gpu="H100", cpu=2,
              memory=4096, timeout=240, retries=0, max_containers=1, scaledown_window=2)
def measure(binary: bytes, digest: str, attention_check: bool = False) -> dict[str, Any]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    smi = ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem", "--format=csv,noheader"]
    name = subprocess.check_output(smi, text=True).strip()
    if "H100" not in name:
        raise ValueError(name)
    records, profiles = {}, {}
    def timed(code: str) -> dict[str, Any]:
        r = run_variant(exe, code)
        print(code, r.get("outputs_pass"), r.get("mean_delta_us"), r.get("error", ""), flush=True)
        return r

    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"visit"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        groups = (("0100", "0200", "0300"),) if attention_check else VARIANTS
        codes = [c for group in groups for c in group]
        for code in codes:
            records[code] = timed(code)
        best, all_four = list("0000"), list("0000")
        for group in groups:
            stage = next(i for i, digit in enumerate(group[0]) if digit != "0")
            passed = [c for c in group if records[c].get("outputs_pass")]
            fastest = min(passed, key=lambda c: records[c]["mean_delta_us"]) if passed else "0000"
            all_four[stage] = fastest[stage]
            win = fastest != "0000" and records[fastest]["mean_delta_us"] < 0 and records[fastest]["paired_wins"] > 16
            best[stage] = fastest[stage] if win else "0"
        selected = "".join(best)
        all_code = "".join(all_four)
        confirm = {"all_four": all_code, "selected": selected}
        if attention_check:
            confirm = {"previous_selection": "1121", "lookahead": "1321",
                       "selected": f"1{selected[1]}21"}
        combinations = {key: dict(code=code, **timed(code)) for key, code in confirm.items()}
        for code in dict.fromkeys(["0000", *codes, *confirm.values()]):
            if code in records and "error" in records[code]:
                continue
            try:
                profiles[code] = profile(exe, code)
            except (ValueError, KeyError, StopIteration) as exc:
                profiles[code] = dict(error=repr(exc))
    return dict(gpu_at_start=name, gpu_at_end=subprocess.check_output(smi, text=True).strip(),
                gpu_function_seconds=perf_counter()-start, shape=[16,1024,256,1024], inputs=4, paired_windows=32,
                validation_modes=["direct", "cuda_graph"],
                variants=records, combinations=combinations, profiles=profiles)


@app.local_entrypoint()
def main(cpu_only: bool = False, attention_check: bool = False) -> None:
    sources = {k: (SOURCE_DIR/k).read_bytes() for k in SOURCES}
    hashes = {k: sha256(v) for k, v in sources.items()}
    key = sha256(json.dumps([hashes, sha256(Path(__file__).read_bytes())], sort_keys=True).encode())
    path = ROOT / "runs/byte_transformer/cache/sm90a" / (key + ".zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with ZipFile(path) as archive:
            binary, info = archive.read("visit"), json.loads(archive.read("metadata.json"))
    else:
        binary, info = build.remote(sources)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp_path = Path(temp.name)
        try:
            with ZipFile(tmp_path, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("visit", binary)
                archive.writestr("metadata.json", json.dumps(info))
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
    if info["sources"] != hashes or sha256(binary) != info["binary_sha256"]:
        raise ValueError("Build provenance mismatch")
    print("Verified build", path, flush=True)
    if cpu_only:
        return
    result = measure.remote(binary, info["binary_sha256"], attention_check)
    result["build"] = info
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "h100-attention-lookahead" if attention_check else "h100-original-async"
    output = ROOT / "runs/byte_transformer" / f"{prefix}-{stamp}" / "comparison.json"
    output.parent.mkdir()
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output, "GPU seconds", round(result["gpu_function_seconds"], 2), flush=True)
    if (any(not r.get("outputs_pass") for r in (*result["variants"].values(), *result["combinations"].values()))
            or any("error" in profile for profile in result["profiles"].values())):
        raise SystemExit("One or more variants failed verification or profiling; see the saved report")
