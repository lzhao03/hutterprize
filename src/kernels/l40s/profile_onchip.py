"""Measure selected CUDA graph nodes or complete warmed training steps with Nsight."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


ARM = "staged_loop_onchip_mlp128"
DENSE_ARMS = (ARM + "_full_sectors", "staged_loop_dense_full_sectors")
DENSE_STAGES = {"Embed": 1, "Ln2Forward": 6, "OutResidual": 6}
ATTENTION_ARMS = (DENSE_ARMS[1], "staged_loop_attention_full_sectors")
ATTENTION_STAGES = {
    "Ln1QkvReuse": 6, "BalancedAttention": 6, "Head": 1, "HeadDx": 1, "HeadDw": 1,
    "OutDw": 6, "BalancedAttnBwdKV": 6, "BalancedAttnBwdQ": 6, "QkvDw": 6,
}
PACKED_ARMS = (ATTENTION_ARMS[1], "staged_loop_packed_norm_rope")
PACKED_STAGES = {
    "Ln1QkvReuse": 6, "Ln2Forward": 6, "Head": 1, "BalancedAttnBwdKV": 6, "BalancedAttnBwdQ": 6,
    "HeadLnBwd": 1, "Ln2Bwd": 6, "OutBwd": 6, "Ln1Bwd": 6,
}
PACKED_CONTROL_FULL_SECTORS = ("Ln1QkvReuse", "Ln2Forward", "Head", "BalancedAttnBwdKV", "BalancedAttnBwdQ")
TRAFFIC_COUNTERS = (
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
    "lts__t_bytes.sum",
)
SECTOR_COUNTERS = (
    *TRAFFIC_COUNTERS, "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
    "lts__t_sectors_op_read_lookup_hit.sum",
)
ISSUED_SECTORS = ("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum")
ATTENTION_COUNTERS = (*SECTOR_COUNTERS, "lts__t_sectors_op_red.sum", *ISSUED_SECTORS)
KV_PREFETCH_COUNTERS = (
    *TRAFFIC_COUNTERS,
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
)
VISITS = (0, 1, 2, 1, 2, 3)
METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum", "dram__bytes_write.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_bytes.sum", "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
    "lts__t_sectors_op_read_lookup_hit.sum", "lts__t_sector_op_read_hit_rate.pct",
    "lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "lts__t_sector_hit_rate.pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__warps_active.avg.per_cycle_active", "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    *(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio" for reason in (
        "short_scoreboard", "long_scoreboard", "barrier", "wait", "math_pipe_throttle",
        "mio_throttle", "lg_throttle", "not_selected", "no_instruction",
    )),
    "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
)


def sample(folder: Path, *arms: str) -> None:
    import torch
    from hutter_panel_build import load_prebuilt

    metadata = json.loads((folder / "metadata.json").read_text())
    load_prebuilt(dict(metadata, binary=(folder / "extension.so").read_bytes()))
    from src.kernels.l40s.compare_schedules import _capture
    from src.kernels.l40s.verify_l40s import _make_model
    from src.kernels.l40s.wrapper import megakernel_loss_and_grads

    if "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected an L40S")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = _make_model(torch.device("cuda"), seed=42)
    generator = torch.Generator(device="cuda").manual_seed(2520)
    x, y = [torch.randint(256, (16, 1024), device="cuda", generator=generator) for _ in range(2)]
    for arm in arms:
        graph, (loss, _) = _capture(lambda: megakernel_loss_and_grads(model, x, y, wave_size=16, execution=arm))
        for _ in range(8):
            graph.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            graph.replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite training loss after profiled replay")
        print(f"PROFILED_LOSS {arm} {loss.item():.8f}", flush=True)


def parse_rows(raw: str, metrics: Sequence[str] = METRICS) -> tuple[list[dict[str, Any]], dict[str, str]]:
    headers: list[str] = []
    rows = []
    units = {}
    for record in csv.reader(io.StringIO(raw)):
        if ("Kernel Name" in record or "Range Name" in record) and "ID" in record:
            headers = record
            continue
        if not headers or len(record) != len(headers):
            continue
        row = dict(zip(headers, record, strict=True))
        if not row["ID"]:
            units = {k: row[k] for k in metrics if k in row}
            continue
        if not row["ID"].isdigit():
            continue
        values = {}
        for key in metrics:
            try:
                value = float(row.get(key, "").replace(",", ""))
            except ValueError:
                continue
            if math.isfinite(value):
                values[key] = value
        rows.append(dict(id=int(row["ID"]), kernel=row.get("Kernel Name", row.get("Range Name")), metrics=values))
    return sorted(rows, key=lambda r: r["id"]), units


def validate_capture(out: dict[str, Any], op: int, op_name: str = "MlpOnchip128") -> dict[str, Any]:
    rows, units = parse_rows(out["raw_csv"])
    out.update(rows=rows, units=units)
    # NCU can select on the fully demangled name and print a simplified name in CSV.
    name = rf"\bstaged_kernel\s*<\s*(?:\([^,<>]*\)\s*)?(?:{op}|(?:[\w:]+::)?{op_name})\s*,"
    if (out["status"] or len(rows) != len(VISITS) or len({r["id"] for r in rows}) != len(VISITS)
            or any(not re.search(name, r["kernel"]) for r in rows)):
        return dict(out, error=f"Six matching {op_name} launches required (rows {len(rows)}, exit {out['status']})")
    for i, (row, block) in enumerate(zip(rows, VISITS, strict=True)):
        row.update(visit=i + 1, physical_layer=block)
    required = set(SECTOR_COUNTERS)
    if op_name == "MlpOnchip128":
        required.discard("lts__t_sectors_op_read_lookup_hit.sum")  # Optional on the general profiler.
        required.update(("lts__t_sector_hit_rate.pct", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                         "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"))
    common = set.intersection(*(set(row["metrics"]) for row in rows))
    if missing := required - common:
        return dict(out, error=f"Incomplete Nsight counter rows: {sorted(missing)}")
    elapsed = "gpu__time_duration.sum"
    duration = sum(r["metrics"][elapsed] for r in rows)
    out["six_visit_sums"] = {k: sum(r["metrics"][k] for r in rows) for k in sorted(common) if k.endswith(".sum")}
    out["duration_weighted_means"] = {
        k: sum(r["metrics"][k] * r["metrics"][elapsed] for r in rows) / duration
        for k in sorted(common) if not k.endswith(".sum") and not k.startswith("launch__")
    }
    return out


def collect(ncu: str, folder: Path, arms: tuple[str, ...], metrics: list[str], pattern: str = "") -> dict[str, Any]:
    log = folder / ("nodes.csv" if pattern else "step.csv")
    mode = ["--replay-mode", "app-range"]
    if pattern:
        mode = ["--profile-from-start", "off", "--graph-profiling", "node", "--replay-mode", "application",
                "--kernel-name-base", "demangled", "--kernel-name", "regex:" + pattern]
    cmd = [ncu, *mode, "--cache-control", "none", "--clock-control", "none", "--page", "raw", "--csv",
           "--print-units", "base", "--metrics", ",".join(metrics), "--log-file", str(log),
           sys.executable, __file__, str(folder), *arms]
    print("Profiling", "selected nodes" if pattern else "complete graphs", "with", len(metrics), "counters", flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", env={**os.environ, "PYTHONPATH": "/workspace"},
                          capture_output=True, text=True, timeout=102)
    raw = log.read_text(errors="replace") if log.is_file() else ""
    return dict(raw_csv=raw, status=proc.returncode, child_log=(proc.stdout + proc.stderr)[-5000:])


def paired_traffic(ncu: str, folder: Path, ops: list[str], arms: tuple[str, str],
                   stage_counts: dict[str, int], counters: Sequence[str],
                   control_full_sectors: tuple[str, ...] = (), candidate_suffix: str = "FullSectors") -> dict[str, Any]:
    groups = {arm: {} for arm in arms}
    for stage, count in stage_counts.items():
        control_name = stage + "FullSectors" if stage in control_full_sectors else stage
        for arm, name in zip(arms, (control_name, stage + candidate_suffix), strict=True):
            groups[arm][stage] = {name: count}
    return profile_groups(ncu, folder, ops, arms, groups, counters)


def profile_groups(ncu: str, folder: Path, ops: list[str], arms: tuple[str, str],
                   groups: dict[str, dict[str, dict[str, int]]], counters: Sequence[str],
                   whole_counters: Sequence[str] | None = None) -> dict[str, Any]:
    targets = {name: (ops.index(name), arm, group) for arm, regions in groups.items()
               for group, kernels in regions.items() for name in kernels}
    expected = {name: count for regions in groups.values() for kernels in regions.values()
                for name, count in kernels.items()}
    selectors = "|".join(f"{op}|{name}" for name, (op, _, _) in targets.items())
    pattern = rf".*(staged_kernel|loop_shared_projection)<([^,]*[^0-9])?({selectors})\s*,.*"
    metrics = list(counters)
    whole_metrics = list(whole_counters) if whole_counters is not None else metrics
    stages = collect(ncu, folder, arms, metrics, pattern)
    whole = collect(ncu, folder, arms, whole_metrics)
    out = dict(arms=arms, metrics=metrics, whole_step_metrics=whole_metrics, stages=stages, whole_step=whole)
    for capture, count, requested in ((stages, sum(expected.values()), metrics), (whole, 2, whole_metrics)):
        capture["rows"], capture["units"] = parse_rows(capture["raw_csv"], requested)
        rows = capture["rows"]
        if (capture["status"] or len(rows) != count or len({r["id"] for r in rows}) != count
                or any(not set(requested) <= r["metrics"].keys() for r in rows)):
            return dict(out, error=f"Incomplete paired counter capture: expected {count} rows, got {len(rows)}")
    for arm, row in zip(arms, whole["rows"], strict=True):
        row["arm"] = arm  # Each arm issues exactly one profiler start/stop range in this order.
    counts = dict.fromkeys(expected, 0)
    totals = {arm: {stage: dict.fromkeys((k for k in metrics if k.endswith(".sum")), 0.)
                    for stage in groups[arm]} for arm in arms}
    for row in stages["rows"]:
        for name, (op, arm, stage) in targets.items():
            entry = rf"<\s*(?:\([^,<>]*\)\s*)?(?:{op}|(?:[\w:]+::)?{name})\s*,"
            if re.search(entry, row["kernel"]):
                break
        else:
            return dict(out, error=f"Unexpected stage in counter results: {row['kernel']}")
        counts[name] += 1
        row.update(arm=arm, stage=stage, op=name, visit=counts[name])
        for key in totals[arm][stage]:
            totals[arm][stage][key] += row["metrics"][key]
    if counts != expected:
        return dict(out, error=f"Incomplete stage coverage: {counts}")
    stages["sums"] = totals
    if means := [k for k in metrics if not k.endswith(".sum")]:
        elapsed = "gpu__time_duration.sum"
        averages = {arm: {} for arm in arms}
        for arm in arms:
            for stage in groups[arm]:
                rows = [r["metrics"] for r in stages["rows"] if r["arm"] == arm and r["stage"] == stage]
                averages[arm][stage] = {k: sum(m[elapsed] * m[k] for m in rows) / totals[arm][stage][elapsed]
                                        for k in means}
        stages["duration_weighted_means"] = averages
    return out


def profile_ordered(ncu: str, folder: Path, ops: list[str], arms: tuple[str, ...],
                    expected: list[tuple[str, str, str]], metrics: list[str]) -> dict[str, Any]:
    from src.kernels.l40s.compare_panel_dx import BYTE_QKV_COMBINED

    numbered = {op: ops.index(op) for _, op, _ in expected if op != BYTE_QKV_COMBINED}
    selectors = "|".join(f"{index}|{op}" for op, index in numbered.items())
    pattern = rf".*(staged_kernel|loop_shared_projection)<([^,]*[^0-9])?({selectors})\s*,.*"
    if any(op == BYTE_QKV_COMBINED for _, op, _ in expected):
        pattern += rf"|.*{BYTE_QKV_COMBINED}.*"
    stages = collect(ncu, folder, arms, metrics, pattern)
    whole = collect(ncu, folder, arms, metrics)
    out = dict(arms=arms, metrics=metrics, stages=stages, whole_step=whole)
    for capture, count in ((whole, len(arms)), (stages, len(expected))):
        rows, units = parse_rows(capture["raw_csv"], metrics)
        capture.update(rows=rows, units=units)
        if (capture["status"] or len(rows) != count or len({r["id"] for r in rows}) != count
                or any(not set(metrics) <= r["metrics"].keys() for r in rows)):
            return dict(out, error=f"Incomplete counter capture: expected {count} rows, got {len(rows)}")
    for arm, row in zip(arms, whole["rows"], strict=True):
        row["arm"] = arm
    totals = {arm: {} for arm in arms}
    for (arm, op, region), row in zip(expected, stages["rows"], strict=True):
        entry = BYTE_QKV_COMBINED if op == BYTE_QKV_COMBINED else rf"<\s*(?:\([^,<>]*\)\s*)?(?:{numbered[op]}|(?:[\w:]+::)?{op})\s*,"
        if not re.search(entry, row["kernel"]):
            return dict(out, error=f"Expected {arm} {op}, received {row['kernel']}")
        row.update(arm=arm, op=op, stage=region)
        total = totals[arm].setdefault(region, dict.fromkeys(metrics, 0.))
        for key, value in row["metrics"].items():
            total[key] += value
    stages["sums"] = totals
    return out


def profile_step_traffic(ncu: str, folder: Path, ops: list[str]) -> dict[str, Any]:
    """Identify each compute launch in one full forward/backward replay, in launch order."""
    from src.kernels.l40s.compare_panel_dx import BYTE_QKV_COMBINED, LN2_MLP_ARMS

    arm = LN2_MLP_ARMS[1]
    step = ["Init"]
    for visit in range(len(VISITS)):
        step.extend((BYTE_QKV_COMBINED if visit == 0 else "Ln1QkvReusePacked", "BalancedAttentionFullSectors",
                     "ByteOutResidual" if visit == 0 else "OutResidualFullSectors", "MlpLn2Onchip128"))
    step.extend(("HeadPacked", "HeadDwFullSectors", "HeadDxLnFused"))
    for visit in reversed(range(len(VISITS))):
        step.extend(("MlpDzGelu128", "MlpDwCutlass128", "MlpDwReduce128", "MlpDxLn2Fused", "OutBwdPacked",
                     "OutDwFullSectors", "BalancedAttnBwdKVPacked", "BalancedAttnBwdQPacked", "QkvDwFullSectors",
                     "ByteQkvDxLn1Fused" if visit == 0 else "QkvDxLn1Fused"))
    step.extend(("EmbedBwd", "MeanLoss"))
    return profile_ordered(ncu, folder, ops, (arm,), [(arm, op, op) for op in step], list(TRAFFIC_COUNTERS))


def profile_byte_qkv(ncu: str, folder: Path, ops: list[str], one_launch: bool = False) -> dict[str, Any]:
    from src.kernels.l40s.compare_panel_dx import BYTE_QKV_ARMS, BYTE_QKV_ONE_LAUNCH_ARMS, byte_qkv_regions

    arms = BYTE_QKV_ONE_LAUNCH_ARMS if one_launch else BYTE_QKV_ARMS
    expected = [(arm, op, region) for arm in arms for op, region in byte_qkv_regions(arm)]
    return profile_ordered(ncu, folder, ops, arms, expected, [*TRAFFIC_COUNTERS, *ISSUED_SECTORS])


def profile(ncu: str, payload: dict[str, Any], *, full_sectors: bool = False,
            dense_sectors: bool = False, attention_sectors: bool = False, packed_norm_rope: bool = False,
            fused_dx_norm: bool = False, byte_qkv: bool = False, byte_qkv_one_launch: bool = False,
            ln2_mlp: bool = False, step_traffic: bool = False, gelu_dw: bool = False,
            kv_prefetch: bool = False) -> dict[str, Any]:
    workspace = Path("/workspace")
    arm = ARM + "_full_sectors" if full_sectors else ARM
    op_name = "MlpOnchip128FullSectors" if full_sectors else "MlpOnchip128"
    source = (workspace / "src/kernels/l40s/csrc/megakernel.cu").read_text()
    enum = re.search(r"enum class Op\s*\{([^}]+)\}", source)
    if enum is None:
        raise ValueError(f"Cannot identify {op_name} in the CUDA operation list")
    ops = [name.strip() for name in enum[1].split(",")]
    op = ops.index(op_name)
    pattern = rf".*staged_kernel<[^,]*[^0-9]({op}|{op_name}),.*"
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        (folder / "extension.so").write_bytes(payload["binary"])
        (folder / "metadata.json").write_text(json.dumps({k: payload[k] for k in ("module", "sha256", "sources_sha256")}))
        if dense_sectors or attention_sectors or packed_norm_rope or fused_dx_norm or byte_qkv or byte_qkv_one_launch or ln2_mlp or step_traffic or gelu_dw or kv_prefetch:
            if step_traffic:
                capture = profile_step_traffic(ncu, folder, ops)
            elif kv_prefetch:
                from src.kernels.l40s.compare_panel_dx import KV_PREFETCH_ARMS, KV_PREFETCH_OPS
                groups = {arm: {"kv_backward": {name: 6}} for arm, name in KV_PREFETCH_OPS.items()}
                capture = profile_groups(ncu, folder, ops, KV_PREFETCH_ARMS, groups,
                                         KV_PREFETCH_COUNTERS, TRAFFIC_COUNTERS)
            elif gelu_dw:
                from src.kernels.l40s.compare_panel_dx import GELU_DW_ARMS, GELU_DW_OPS
                groups = {arm: {"gelu_dw": dict.fromkeys(names, 6)} for arm, names in GELU_DW_OPS.items()}
                capture = profile_groups(ncu, folder, ops, GELU_DW_ARMS, groups, (*TRAFFIC_COUNTERS, *ISSUED_SECTORS))
            elif ln2_mlp:
                from src.kernels.l40s.compare_panel_dx import LN2_MLP_ARMS, LN2_MLP_OPS
                groups = {arm: {"ln2_mlp": dict.fromkeys(names, 6)} for arm, names in LN2_MLP_OPS.items()}
                capture = profile_groups(ncu, folder, ops, LN2_MLP_ARMS, groups, (*TRAFFIC_COUNTERS, *ISSUED_SECTORS))
            elif byte_qkv or byte_qkv_one_launch:
                capture = profile_byte_qkv(ncu, folder, ops, one_launch=byte_qkv_one_launch)
            elif fused_dx_norm:
                from src.kernels.l40s.compare_panel_dx import DX_NORM_REGIONS, FUSED_NORM_ARMS
                control, fused = FUSED_NORM_ARMS
                groups = {
                    control: {k: dict.fromkeys(pair, n) for k, (n, pair, _) in DX_NORM_REGIONS.items()},
                    fused: {k: {op: n} for k, (n, _, op) in DX_NORM_REGIONS.items()},
                }
                capture = profile_groups(ncu, folder, ops, FUSED_NORM_ARMS, groups, (*TRAFFIC_COUNTERS, *ISSUED_SECTORS))
            elif packed_norm_rope:
                capture = paired_traffic(ncu, folder, ops, PACKED_ARMS, PACKED_STAGES, (*TRAFFIC_COUNTERS, *ISSUED_SECTORS),
                                         PACKED_CONTROL_FULL_SECTORS, "Packed")
            elif attention_sectors:
                capture = paired_traffic(ncu, folder, ops, ATTENTION_ARMS, ATTENTION_STAGES, ATTENTION_COUNTERS)
            else:
                capture = paired_traffic(ncu, folder, ops, DENSE_ARMS, DENSE_STAGES, SECTOR_COUNTERS)
            return dict(capture, warmup_graph_replays_per_arm=8,
                        cache_control="none", clock_control="none", model_seed=42, data_seed=2520,
                        stages_replay_mode="application", whole_step_replay_mode="app-range",
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        query = subprocess.run([ncu, "--query-metrics", "--query-metrics-mode", "base"],
                               capture_output=True, text=True, timeout=12, check=True)
        bases = set(re.findall(r"\b(?:gpu|dram|lts|sm|smsp|l1tex)__\w+", query.stdout))
        # Derived counters used successfully on this GPU need not appear in the base list.
        optional = {"lts__t_sectors_op_read_lookup_hit.sum", "lts__t_sector_op_read_hit_rate.pct",
                    "lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
                    "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
                    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"}
        requested = SECTOR_COUNTERS if full_sectors else METRICS
        metrics = [m for m in requested if m not in optional or m.split(".")[0] in bases]
        capture = collect(ncu, folder, (arm,), metrics, pattern)
    out = dict(schedule=arm, shape=[16, 1024, 256, 1024], warmup_graph_replays=8, data_seed=2520,
               model_seed=42, replay_mode="application", cache_control="none", clock_control="none",
               metrics=metrics, unlisted_metrics=sorted(set(requested) - set(metrics)),
               **capture,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return validate_capture(out, op, op_name)


if __name__ == "__main__":
    sample(Path(sys.argv[1]), *sys.argv[2:])
