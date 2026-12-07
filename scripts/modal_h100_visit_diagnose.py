"""Profile each stage of the existing two four-launch H100 forward visits."""
from __future__ import annotations

import csv
import json
import math
import subprocess
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import modal
from modal_h100_fused_visit import NCU, ROOT, TENSOR_ACTIVE, gpu_image, run_command, sha256


RUNS = ROOT / "runs/byte_transformer"
BASELINE = "h100-fused-visit-20261206T000346012718Z"
OPTIMIZED = "h100-attention-lookahead-20261206T005428786489Z"
EXPECTED = {
    "production": ("reference_qkv", "reference_attention", "reference_out", "reference_mlp"),
    "control": ("visit_qkv", "visit_attention", "visit_output", "visit_mlp"),
    "1121": ("original_qkv_wgmma", "original_attn_wgmma<1>", "original_out_wgmma<1>", "original_async_mlp<1>"),
}
CORE = ("gpu__time_duration.sum", TENSOR_ACTIVE, "lts__t_bytes.sum",
        "dram__bytes_read.sum", "dram__bytes_write.sum")
DETAIL = (
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "smsp__warps_active.avg.per_cycle_active", "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    *(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio"
      for reason in ("long_scoreboard", "short_scoreboard", "mio_throttle", "barrier", "wait", "lg_throttle")),
)
OPTIMIZED_DETAIL = (
    "launch__waves_per_multiprocessor", "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__ctas_active.avg.per_cycle_active", "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed", "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    *(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio"
      for reason in ("membar", "math_pipe_throttle", "not_selected", "no_instruction", "dispatch_stall",
                     "drain", "misc", "sleeping", "selected", "tex_throttle")),
)
app = modal.App("hutter-h100-visit-diagnosis")
image = gpu_image.add_local_file(Path(__file__), "/opt/h100visit/modal_h100_visit_diagnose.py")


def parse(raw: str, expected: tuple[str, ...], metrics: tuple[str, ...]) -> dict[str, Any]:
    lines = iter(csv.reader(StringIO(raw)))
    headers = next(r for r in lines if r[:1] == ["ID"])
    units: dict[str, str] = {}
    kernels = []
    for fields in lines:
        if len(fields) != len(headers):
            continue
        row = dict(zip(headers, fields, strict=True))
        if not row["ID"]:
            units = {m: row[m] for m in metrics if m in row}
        elif row["ID"].isdigit():
            values = {}
            for m in metrics:
                try:
                    value = float(row.get(m, "").replace(",", ""))
                except ValueError:
                    continue
                if math.isfinite(value):
                    values[m] = value
            if not set(CORE) <= values.keys():
                raise ValueError(f"Incomplete core counters for {row['Kernel Name']}: {values}")
            kernels.append({"name": row["Kernel Name"], "id": int(row["ID"]), "metrics": values})
    if len(kernels) != len(expected) or not all(
        name + "(" in row["name"] for name, row in zip(expected, kernels, strict=True)
    ):
        raise ValueError(f"Unexpected kernel sequence: {[k['name'] for k in kernels]}")
    if units.get(CORE[0]) not in ("ns", "nsecond") or any(units.get(m) != "byte" for m in CORE[2:]):
        raise ValueError(f"Unexpected base units: {units}")
    return {"rows": kernels, "units": units}


def profile(exe: Path, arm: str, metrics: tuple[str, ...]) -> dict[str, Any]:
    output = exe.parent / f"{arm}-{len(metrics)}.csv"
    cmd = [NCU, "--replay-mode", "application", "--profile-from-start", "off", "--graph-profiling", "node",
           "--kernel-name-base", "demangled", "--cache-control", "none", "--clock-control", "none",
           "--page", "raw", "--csv", "--print-units", "base", "--metrics", ",".join(metrics),
           "--log-file", str(output), str(exe), "--profile", arm]
    result = run_command(cmd, 35)
    raw = output.read_text(errors="replace") if output.exists() else ""
    result["raw_csv"] = raw
    if "error" not in result:
        try:
            result.update(parse(raw, EXPECTED[arm], metrics))
        except (ValueError, KeyError, StopIteration) as exc:
            result["error"] = repr(exc)
    return result


@app.function(image=image, serialized=True, gpu="H100", cpu=2, memory=4096, timeout=165, retries=0,
              max_containers=1, scaledown_window=2)
def diagnose(binary: bytes, digest: str, optimized: bool = False) -> dict[str, Any]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Executable hash differs from the baseline")
    smi = ["nvidia-smi", "--query-gpu=name,uuid,clocks.sm,clocks.mem", "--format=csv,noheader"]
    gpu = subprocess.check_output(smi, text=True).strip()
    if "H100" not in gpu:
        raise RuntimeError(gpu)
    arms = {}
    with TemporaryDirectory() as td:
        exe = Path(td) / "visit"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        for arm in (("1121",) if optimized else ("production", "control")):
            result = profile(exe, arm, CORE + DETAIL + (OPTIMIZED_DETAIL if optimized else ()))
            if "error" in result:
                fallback = profile(exe, arm, CORE + DETAIL if optimized else CORE)
                fallback["detailed_attempt"] = result
                result = fallback
            arms[arm] = result
    return dict(arms=arms, gpu_at_start=gpu, gpu_at_end=subprocess.check_output(smi, text=True).strip(),
                gpu_function_seconds=perf_counter() - start)


def load_binary(digest: str) -> bytes:
    for archive in sorted((RUNS / "cache/sm90a").glob("*.zip")):
        with ZipFile(archive) as zf:
            meta = json.loads(zf.read("metadata.json"))
            if meta["binary_sha256"] == digest:
                binary = zf.read("visit")
                if sha256(binary) == digest:
                    return binary
    raise ValueError(f"Missing cached executable for {digest}")


@app.local_entrypoint()
def main(optimized: bool = False) -> None:
    run = OPTIMIZED if optimized else BASELINE
    baseline = json.loads((RUNS / run / "comparison.json").read_text())
    control = baseline["combinations"]["selected"] if optimized else baseline["benchmark"]
    if not control["outputs_pass"] or (optimized and control["code"] != "1121"):
        raise ValueError("Baseline did not pass output checks")
    digest = baseline["build" if optimized else "cpu_build"]["binary_sha256"]
    result = diagnose.remote(load_binary(digest), digest, optimized)
    result.update(baseline=run, executable_sha256=digest, baseline_timings=control["candidate" if optimized else "timings"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "h100-optimized-stalls-" if optimized else "h100-visit-diagnosis-"
    out = RUNS / (prefix + stamp) / "comparison.json"
    out.parent.mkdir()
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out, "GPU function seconds", round(result["gpu_function_seconds"], 2), flush=True)
    errors = {arm: data["error"] for arm, data in result["arms"].items() if "error" in data}
    if errors:
        raise SystemExit(str(errors))
