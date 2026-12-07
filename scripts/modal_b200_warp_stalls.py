"""Sample instruction-level stalls in the Blackwell forward attention or MLP kernels."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from modal_b200_mlp import NCU, QKV_SOURCES, ROOT, SOURCE_DIR, app, build, gpu_image, sha256


@app.function(image=gpu_image, serialized=True, gpu="B200", cpu=2, memory=4096,
              timeout=75, retries=0, max_containers=1, scaledown_window=2)
def sample_warps(binary: bytes, digest: str, prefetch_sublayer: bool = False,
                 four_pair: bool = False, query_lanes: bool = False,
                 mlp_incumbent: bool = False) -> tuple[bytes, dict[str, Any]]:
    start = perf_counter()
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        exe = folder / "qkv"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        report = folder / "warp-stalls.ncu-rep"
        reasons = ("barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss", "lg_throttle",
                   "long_scoreboard", "math_pipe_throttle", "membar", "mio_throttle", "misc", "no_instructions",
                   "not_selected", "selected", "short_scoreboard", "sleeping", "tex_throttle", "wait",
                   "warpgroup_arrive")
        metrics = ["smsp__pcsamp_sample_count"]
        for suffix in ("", "_not_issued"):
            metrics.extend("smsp__pcsamp_warps_issue_stalled_" + name + suffix for name in reasons
                           if not suffix or name not in ("selected", "not_selected"))
        arm = "resident_prefetch" if prefetch_sublayer else "resident_two"
        if four_pair:
            arm = "clc_control"
        if query_lanes:
            arm = "query_lanes"
        if four_pair or query_lanes or mlp_incumbent:
            metrics.append("sm__cycles_elapsed.avg.per_second")
        full_sublayer = prefetch_sublayer or four_pair or query_lanes
        if full_sublayer or mlp_incumbent:
            metrics.extend(("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
                            "lts__t_bytes.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                            "lts__throughput.avg.pct_of_peak_sustained_elapsed",
                            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                            "smsp__issue_active.avg.pct_of_peak_sustained_active",
                            "smsp__warps_eligible.avg.per_cycle_active"))
        selection = ["--profile-mlp-half-ready", "baseline"] if mlp_incumbent else ["--profile-qkv-sublayer", arm]
        args = [NCU, "--profile-from-start", "off", "--launch-count", "3" if full_sublayer else "1", "--cache-control", "none",
                "--clock-control", "none", "--replay-mode", "application", "--warp-sampling-interval", "4",
                "--warp-sampling-max-passes", "1", "--metrics", ",".join(metrics), "--export", str(report),
                str(exe), *selection]
        run = subprocess.run(args, capture_output=True, text=True, timeout=50)
        log = run.stdout + run.stderr
        if run.returncode or not report.is_file():
            raise RuntimeError(log[-4000:])
        return report.read_bytes(), {"log": log, "sampling_interval_cycles": 512,
                                     "gpu_function_seconds": perf_counter() - start}


@app.function(image=gpu_image.add_local_file(Path(__file__).with_name("b200_warp_report.py"),
                                             "/opt/h100visit/b200_warp_report.py"),
              serialized=True, cpu=2, memory=4096, timeout=120, retries=0, scaledown_window=2)
def read_samples(raw: bytes) -> dict[str, Any]:
    from b200_warp_report import decode_report

    with TemporaryDirectory() as tmp:
        report = Path(tmp) / "warp-stalls.ncu-rep"
        report.write_bytes(raw)
        try:
            return decode_report(report, Path(NCU))
        except ImportError as exc:
            if "GLIBCXX_" not in str(exc):
                raise
            # The Nsight binary distribution ships its own newer C++ runtime.
            # Start a clean interpreter so the binding uses that same library.
            libs = sorted(Path(NCU).parent.rglob("libstdc++.so*"))
            if not libs:
                raise
            code = ("import json, sys; from pathlib import Path; from b200_warp_report import decode_report; "
                    "print(json.dumps(decode_report(Path(sys.argv[1]), Path(sys.argv[2]))))")
            result = subprocess.run([sys.executable, "-c", code, str(report), NCU], text=True,
                                    capture_output=True, env=dict(os.environ, LD_PRELOAD=str(libs[0])))
            if result.returncode:
                raise RuntimeError(result.stderr[-3000:])
            return json.loads(result.stdout)


@app.local_entrypoint()
def warp_stalls(report_path: str = "", prefetch_sublayer: bool = False, four_pair: bool = False,
                query_lanes: bool = False, mlp_incumbent: bool = False) -> None:
    if mlp_incumbent and (prefetch_sublayer or four_pair or query_lanes):
        raise ValueError("Select MLP or attention sampling")
    if report_path:
        report = Path(report_path)
        raw = report.read_bytes()
    else:
        reference = {}
        if mlp_incumbent:
            run = max((ROOT / "runs/byte_transformer").glob("b200-mlp-half-ready-*/comparison.json"))
            measured = json.loads(run.read_text())
            if not measured["result"]["checks"]["baseline"]["all_pass"]:
                raise ValueError(f"Reference baseline did not pass in {run}")
            manifest = tuple(measured["build"]["sources"])
            if any(Path(name).name != name or Path(name).suffix not in (".cu", ".cuh", ".h") for name in manifest):
                raise ValueError("Invalid CUDA source name in reference manifest")
            flags = dict(qkv=True, qkv_residency=True, qkv_prefetch=True, out_prefetch=True, attention_128=True,
                         query_tiling=True, query_groups=True, query_balance=True, query_lanes=True,
                         attention_redesign=True, attention_headroom=True, qkv_issuer=True, overlap_work=True,
                         softmax_confirm=True, row_owner=True, out_row_owner=True, block_diagnose=True,
                         mlp_pipe=True, mlp_loader=True, mlp_slices=True, mlp_weight_rows=True, mlp_half_ready=True)
            reference = {"reference_run": run.parent.name, "reference_binary_sha256": measured["build"]["sha256"]}
        else:
            manifest = (*QKV_SOURCES, "b200_qkv_resident.cu")
            if query_lanes:
                manifest += ("b200_query_tiling.cuh", "b200_query_groups.cuh", "b200_query_compact.cuh",
                             "b200_query_correction.cuh", "b200_query_lanes.cuh")
            flags = dict(qkv=True, qkv_residency=True, qkv_prefetch=prefetch_sublayer or four_pair or query_lanes,
                         out_prefetch=four_pair or query_lanes, attention_clc=four_pair,
                         attention_128=query_lanes, query_tiling=query_lanes, query_groups=query_lanes,
                         query_balance=query_lanes, query_lanes=query_lanes)
        sources = {name: (SOURCE_DIR / name).read_bytes() for name in manifest}
        digests = {name: sha256(data) for name, data in sources.items()}
        if mlp_incumbent and digests != measured["build"]["sources"]:
            raise ValueError("Working-tree source differs from the measured incumbent")
        binary, info = build.remote(sources, **flags)
        if info["sources"] != digests or info["sha256"] != sha256(binary):
            raise ValueError("Source digest mismatch")
        raw, profile = sample_warps.remote(binary, info["sha256"], prefetch_sublayer, four_pair, query_lanes, mlp_incumbent)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        prefix = "b200-prefetch-sublayer-stalls" if prefetch_sublayer else "b200-resident-warp-stalls"
        if four_pair:
            prefix = "b200-four-pair-sublayer-stalls"
        if query_lanes:
            prefix = "b200-query-lanes-stalls"
        if mlp_incumbent:
            prefix = "b200-mlp-incumbent-stalls"
        folder = ROOT / "runs/byte_transformer" / f"{prefix}-{stamp}"
        folder.mkdir()
        report = folder / "warp-stalls.ncu-rep"
        report.write_bytes(raw)
        (folder / "profile.json").write_text(json.dumps(dict(profile, build=info, **reference), indent=2) + "\n")
        print(report, "GPU function seconds", round(profile["gpu_function_seconds"], 2), flush=True)
    decoded = read_samples.remote(raw)
    if mlp_incumbent and ("loader_fused" not in decoded.get("kernel", "") or not decoded["not_issued"]["pcs"]):
        raise ValueError("Missing incumbent MLP instruction samples")
    report.with_name("samples.json").write_text(json.dumps(decoded, indent=2, allow_nan=False) + "\n")
