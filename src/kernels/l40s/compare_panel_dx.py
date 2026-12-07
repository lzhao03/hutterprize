"""Small matched GPU experiment for panel-owned MLP input gradients."""
from __future__ import annotations

from collections import Counter
from itertools import permutations
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter
from typing import Any

from src.kernels.l40s import compare_stagger

BASE = "staged_paired_ring2_lnqkv_reuse"
SPLIT = "staged_paired_panel_split"
OWNER = "staged_paired_panel_dx"
LATE = "staged_paired_dw_late"
READY = "staged_paired_dw_ready"
ARMS = (BASE, SPLIT, OWNER)
DW_ARMS = (BASE, OWNER, LATE, READY)
QUEUED = "staged_loop_all_visits_queue64"
CUTLASS = "staged_loop_all_visits_queue64_cutlass"
CUTLASS_ARMS = (compare_stagger.ALL_VISITS, QUEUED, CUTLASS)
DX64 = "staged_loop_all_visits_dx64"
DX128 = "staged_loop_all_visits_dx128"
WIDE_ARMS = (compare_stagger.ALL_VISITS, DX64, DX128)
WIDE_QKV = "staged_loop_wide_qkv"
WIDE_FORWARD = "staged_loop_wide_forward"
WIDE_DW = "staged_loop_wide_dw"
WIDE_QKV_FORWARD = "staged_loop_wide_qkv_forward"
WIDE_ALL = "staged_loop_wide_all"
MATRIX_ARMS = (DX128, WIDE_QKV, WIDE_FORWARD, WIDE_DW, WIDE_QKV_FORWARD, WIDE_ALL)
WIDE_QKV_OUT = "staged_loop_wide_qkv_out"
WIDE_QKV_DW_DZ = "staged_loop_wide_qkv_dw_dz"
WIDE_QKV_OUT_DW_DZ = "staged_loop_wide_qkv_out_dw_dz"
PRODUCER_ARMS = (WIDE_QKV, WIDE_QKV_OUT, WIDE_QKV_DW_DZ, WIDE_QKV_OUT_DW_DZ)
ONCHIP_OPS = {f"staged_loop_onchip_mlp{rows}": f"MlpOnchip{rows}" for rows in (32, 64, 128)}
ONCHIP_ARMS = (WIDE_QKV_OUT_DW_DZ, *ONCHIP_OPS)
SECTOR_ARMS = ("staged_loop_onchip_mlp128", "staged_loop_onchip_mlp128_full_sectors")
DENSE_SECTOR_ARMS = (SECTOR_ARMS[1], "staged_loop_dense_full_sectors")
ATTENTION_SECTOR_ARMS = (DENSE_SECTOR_ARMS[1], "staged_loop_attention_full_sectors")
PACKED_NORM_ARMS = (ATTENTION_SECTOR_ARMS[1], "staged_loop_packed_norm_rope")
FUSED_NORM_ARMS = (PACKED_NORM_ARMS[1], "staged_loop_fused_dx_norm")
BYTE_QKV_ARMS = (FUSED_NORM_ARMS[1], "staged_loop_byte_qkv")
BYTE_QKV_ONE_LAUNCH_ARMS = (BYTE_QKV_ARMS[1], "staged_loop_byte_qkv_one_launch")
LN2_MLP_ARMS = (BYTE_QKV_ONE_LAUNCH_ARMS[1], "staged_loop_ln2_mlp")
LN2_MLP_OPS = {LN2_MLP_ARMS[0]: ("Ln2ForwardPacked", "MlpOnchip128FullSectors"),
               LN2_MLP_ARMS[1]: ("MlpLn2Onchip128",)}
GELU_DW_ARMS = (LN2_MLP_ARMS[1], "staged_loop_gelu_dw")
GELU_DW_OPS = {GELU_DW_ARMS[0]: ("MlpDzGelu128", "MlpDwCutlass128"),
               GELU_DW_ARMS[1]: ("MlpGeluDwFused",)}
KV_PREFETCH_ARMS = (LN2_MLP_ARMS[1], "staged_loop_kv_prefetch")
KV_PREFETCH_OPS = {KV_PREFETCH_ARMS[0]: "BalancedAttnBwdKVPacked",
                   KV_PREFETCH_ARMS[1]: "BalancedAttnBwdKVPrefetch"}
BYTE_QKV_COMBINED = "byte_qkv_build_gather"
# Each control pair feeds the same consumer as the candidate's single fused kernel.
DX_NORM_REGIONS = {
    "head": (1, ("HeadDxFullSectors", "HeadLnBwdPacked"), "HeadDxLnFused"),
    "mlp": (6, ("MlpDxCutlass128", "Ln2BwdPacked"), "MlpDxLn2Fused"),
    "qkv": (6, ("QkvDxCutlass128", "Ln1BwdPacked"), "QkvDxLn1Fused"),
}
DX_NORM_OPS = {name for _, pair, fused in DX_NORM_REGIONS.values() for name in (*pair, fused)}
BYTE_QKV_OPS = {"EmbedFullSectors", "Ln1QkvReusePacked", "OutResidualFullSectors", "QkvDxLn1Fused",
                "ByteQkvTable", "ByteQkvGather", "ByteOutResidual", "ByteQkvDxLn1Fused"}
ONCHIP_OPS[BYTE_QKV_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[BYTE_QKV_ONE_LAUNCH_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[LN2_MLP_ARMS[1]] = "MlpLn2Onchip128"
ONCHIP_OPS[GELU_DW_ARMS[1]] = "MlpLn2Onchip128"
ONCHIP_OPS[KV_PREFETCH_ARMS[1]] = "MlpLn2Onchip128"
ONCHIP_OPS[FUSED_NORM_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[PACKED_NORM_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[ATTENTION_SECTOR_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[SECTOR_ARMS[1]] = "MlpOnchip128FullSectors"
ONCHIP_OPS[DENSE_SECTOR_ARMS[1]] = "MlpOnchip128FullSectors"
WIDE_DZ_ARMS = (WIDE_QKV_DW_DZ, WIDE_QKV_OUT_DW_DZ, *ONCHIP_OPS)
SELECTIVE_OUT_ARMS = (WIDE_QKV_OUT, WIDE_QKV_OUT_DW_DZ, *ONCHIP_OPS)
WIDE_QKV_ARMS = (WIDE_QKV_FORWARD, WIDE_ALL, *PRODUCER_ARMS, *ONCHIP_OPS)
FORWARD_ARMS = (WIDE_FORWARD, WIDE_QKV_FORWARD, WIDE_ALL, *SELECTIVE_OUT_ARMS)
SPLIT_DW_ARMS = (WIDE_DW, WIDE_ALL, *WIDE_DZ_ARMS)
CUTLASS_GRAD_TOLERANCE = 5e-3
SHAPE = (16, 1024)
ROOT = Path("/workspace")
DUAL_OPS = ("MlpPanelPublish", "MlpDualDw", "MlpDualDwRepair")
REQUIRED_DW = {"MlpDwUp", "MlpDwDown", "MlpDwReduce"}


def orders(arms: tuple[str, ...]) -> list[tuple[str, ...]]:
    if len(arms) == 3:
        return list(permutations(arms))
    # Even-treatment Williams square: every pair occurs once in consecutive positions.
    n = len(arms)
    if n % 2:
        raise ValueError(f"Unsupported number of arms: {n}")
    order = [0, *(i // 2 + 1 if i % 2 == 0 else n - (i + 1) // 2 for i in range(n - 1))]
    return [tuple(arms[(offset + i) % n] for i in order) for offset in range(n)]


def summary(samples: dict[str, list[float]], control: str = BASE) -> dict[str, Any]:
    out = {}
    for arm, values in samples.items():
        diffs = [a - b for a, b in zip(values, samples[control], strict=True)]
        pct = [100 * (a / b - 1) for a, b in zip(values, samples[control], strict=True)]
        q1, _, q3 = quantiles(pct, n=4, method="inclusive")
        out[arm] = dict(median_ms=median(values), paired_delta_ms=median(diffs),
                        paired_pct_change=median(pct), paired_pct_q1=q1, paired_pct_q3=q3,
                        faster_rounds=sum(d < 0 for d in diffs), rounds=len(diffs))
    return out


def comparisons(samples: dict[str, list[float]]) -> dict[str, Any]:
    if any(arm in samples for arm in ONCHIP_OPS):
        control = next(arms[0] for arms in (KV_PREFETCH_ARMS, GELU_DW_ARMS, LN2_MLP_ARMS, BYTE_QKV_ONE_LAUNCH_ARMS, BYTE_QKV_ARMS, FUSED_NORM_ARMS, PACKED_NORM_ARMS, ATTENTION_SECTOR_ARMS, DENSE_SECTOR_ARMS, SECTOR_ARMS, ONCHIP_ARMS) if arms[1] in samples)
        rows = summary(samples, control)
        baseline = mean(samples[control])
        for arm, values in samples.items():
            rows[arm].update(mean_ms=mean(values), mean_pct_change=100 * (mean(values) / baseline - 1))
        return {"summary": rows}
    if WIDE_QKV_OUT in samples:
        return {"summary": summary(samples, WIDE_QKV), "vs_qkv_out": summary(samples, WIDE_QKV_OUT)}
    if WIDE_ALL in samples:
        return {"summary": summary(samples, DX128), "vs_qkv_forward": summary(samples, WIDE_QKV_FORWARD)}
    if DX128 in samples:
        return {"summary": summary(samples, compare_stagger.ALL_VISITS), "vs_cutlass64": summary(samples, DX64)}
    if CUTLASS in samples:
        return {"summary": summary(samples, compare_stagger.ALL_VISITS), "vs_handwritten_queue": summary(samples, QUEUED)}
    out = {"summary": summary(samples)}
    if READY in samples:
        out.update(vs_late=summary(samples, LATE), vs_separate_dw=summary(samples, OWNER))
    elif compare_stagger.ALL_VISITS in samples:
        out["vs_same_visit_shared"] = summary(samples, compare_stagger.SAME_VISIT)
    elif compare_stagger.SEPARATE in samples:
        out["vs_separate"] = summary(samples, compare_stagger.SEPARATE)
        out["vs_same_visit_shared"] = summary(samples, compare_stagger.SAME_VISIT)
    else:
        out["vs_split"] = summary(samples, SPLIT)
    return out


def trace_rows(trace: Path, cuda_file: Path, launch_configs: dict[str, list[dict]] | None = None,
               label_wide_forward: bool = False
               ) -> list[tuple[str, float, float, Any, str]]:
    enum = re.search(r"enum\s+class\s+Op\s*\{([^}]*)\}", cuda_file.read_text())
    assert enum
    names = [s.strip() for s in enum[1].split(",") if s.strip()]

    def name_of(symbol: str) -> str:
        if BYTE_QKV_COMBINED in symbol:
            return BYTE_QKV_COMBINED
        prefix = ("shared/" if "loop_shared_projection" in symbol else
                  "group/" if "loop_group_kernel" in symbol else "")
        if label_wide_forward and prefix == "shared/" and re.search(r",\s*true\s*>", symbol):
            prefix = "wide/"
        symbolic = re.search(r"Op::(\w+)", symbol)
        if symbolic:
            return prefix + symbolic[1]
        token = re.search(r"\bOp\s*\)\s*(\d+)|2OpE(\d+)E|(?:staged_kernel|loop_group_kernel|loop_shared_projection|queued_mlp_handoff)"
                          r"\s*<\s*(?:\([^<>]*?\)\s*)?(\d+)\s*[,>]", symbol)
        return prefix + names[int(next(s for s in token.groups() if s is not None))] if token else ""

    events = sorted((e for e in json.loads(trace.read_text())["traceEvents"]
                     if e.get("cat", "").lower() in ("kernel", "gpu_memcpy", "gpu_memset")
                     and e.get("ph") == "X"), key=lambda e: e["ts"])
    if launch_configs is not None:
        keys = ("grid", "block", "registers per thread", "shared memory")
        for event in events:
            symbol = event["name"]
            if "loop_shared_projection" in symbol or name_of(symbol) in (
                "QkvDx", "QkvDxCutlass128", "MlpDzGelu", "MlpDzGelu128", "MlpDwCutlass128", "MlpGeluDwFused",
                "MlpDwReduce128", "MlpBwdRing2", *ONCHIP_OPS.values(), *DX_NORM_OPS, *BYTE_QKV_OPS, BYTE_QKV_COMBINED,
                *KV_PREFETCH_OPS.values()
            ):
                args = event.get("args", {})
                resources = {key: args[key] for key in keys if key in args}
                configs = launch_configs.setdefault(symbol, [])
                if resources and resources not in configs:
                    configs.append(resources)
    # CUPTI can classify the graph's flag clear as a kernel named memset32.
    # The surrounding wall interval includes it under either activity label.
    return [(name_of(e["name"]), float(e["ts"]), float(e["dur"]), e.get("args", {}).get("stream"),
             "gpu_memset" if e["name"] == "memset32" else e["cat"].lower()) for e in events]


def fusion_regions(rows: list[tuple[str, float, float, Any, str]], sequence: list[str]) -> dict[str, Any]:
    """Sum kernel time by region; weight gradients between dX and normalization are independent."""
    bounds = [i for i, row in enumerate(rows) if row[0] == "Init"] + [len(rows)]
    if len(bounds) != len(sequence) + 1:
        raise ValueError("Incomplete fusion trace")
    per_op = {arm: {} for arm in FUSED_NORM_ARMS}
    metrics = {key: {arm: [] for arm in FUSED_NORM_ARMS} for key in (*DX_NORM_REGIONS, "all_dx_norm")}
    expected_other = None
    for arm, start, end in zip(sequence, bounds[:-1], bounds[1:], strict=True):
        ops = [(name, duration) for name, _, duration, _, cat in rows[start:end] if name and cat == "kernel"]
        counts = Counter(name for name, _ in ops)
        if not ops or ops[-1][0] != "MeanLoss":
            raise ValueError(f"Incomplete training step for {arm}")
        other = {name: count for name, count in counts.items() if name not in DX_NORM_OPS}
        if expected_other is None:
            expected_other = other
        elif other != expected_other:
            raise ValueError(f"Non-fused stage coverage changed in {arm}: {other}")
        totals = {}
        for name, us in ops:
            totals[name] = totals.get(name, 0.) + us / 1000
        for name, ms in totals.items():
            per_op[arm].setdefault(name, []).append(ms)
        region_sum = 0.
        for region, (count, pair, fused) in DX_NORM_REGIONS.items():
            active = pair if arm == FUSED_NORM_ARMS[0] else (fused,)
            inactive = (fused,) if arm == FUSED_NORM_ARMS[0] else pair
            if any(counts[op] != count for op in active) or any(counts[op] for op in inactive):
                raise ValueError(f"{arm} {region} unexpected launches: {counts}")
            elapsed = sum(totals[name] for name in active)
            metrics[region][arm].append(elapsed)
            region_sum += elapsed
        metrics["all_dx_norm"][arm].append(region_sum)
    return dict(comparison={key: dict(samples_ms=v, **comparisons(v)) for key, v in metrics.items()},
                per_op_samples_ms=per_op, trace_replays=len(sequence),
                boundary="Summed kernel durations per complete step. The control sums the dX and LayerNorm "
                         "backward kernels. The candidate directly times each fused kernel.")


def byte_qkv_regions(arm: str) -> list[tuple[str, str]]:
    """Ordered affected op names, including shared ops on visits outside the first physical visit."""
    if arm == BYTE_QKV_ARMS[0]:
        front = ("EmbedFullSectors", "Ln1QkvReusePacked", "OutResidualFullSectors")
        backward = "QkvDxLn1Fused"
    else:
        first = (BYTE_QKV_COMBINED,) if arm == BYTE_QKV_ONE_LAUNCH_ARMS[1] else ("ByteQkvTable", "ByteQkvGather")
        front = (*first, "ByteOutResidual")
        backward = "ByteQkvDxLn1Fused"
    return [*((op, "first_qkv") for op in front[:-1]), (front[-1], "first_residual"),
            *([("Ln1QkvReusePacked", "other_qkv"), ("OutResidualFullSectors", "other_residual")] * 5),
            *([("QkvDxLn1Fused", "other_ln_backward")] * 5), (backward, "first_ln_backward")]


def ordered_region_timings(rows: list[tuple[str, float, float, Any, str]], sequence: list[str],
                          regions_by_arm: dict[str, list[tuple[str, str]]]) -> dict[str, Any]:
    ops = {op for regions in regions_by_arm.values() for op, _ in regions}
    bounds = [i for i, row in enumerate(rows) if row[0] == "Init"] + [len(rows)]
    if len(bounds) != len(sequence) + 1:
        raise ValueError("Incomplete training step trace")
    samples = {}
    launch_counts = {a: [] for a in regions_by_arm}
    previous_end = 0
    for arm, start, end in zip(sequence, bounds[:-1], bounds[1:], strict=True):
        loss_index = next(i for i in range(start, end) if rows[i][0] == "MeanLoss")
        kernels = [(name.split("/")[-1], duration) for name, _, duration, _, cat in rows[start:loss_index + 1]
                   if cat == "kernel"]
        counts = Counter(row[-1] for row in rows[previous_end:loss_index + 1])
        launch_counts[arm].append(dict(kernels=len(kernels), memsets=counts["gpu_memset"], memcopies=counts["gpu_memcpy"]))
        previous_end = loss_index + 1
        selected = [(name, us) for name, us in kernels if name in ops]
        regions = regions_by_arm[arm]
        if not kernels or kernels[-1][0] != "MeanLoss" or [name for name, _ in selected] != [op for op, _ in regions]:
            raise ValueError(f"Incomplete stage trace for {arm}: {selected}")
        totals = Counter()
        for (_, us), (_, region) in zip(selected, regions, strict=True):
            totals[region] += us / 1000
        for region, ms in totals.items():
            samples.setdefault(region, {a: [] for a in regions_by_arm})[arm].append(ms)
    return dict(comparison={region: dict(samples_ms=sample, **comparisons(sample)) for region, sample in samples.items()},
                launch_counts_per_replay=launch_counts, trace_replays=len(sequence),
                boundary="Summed kernel durations of the selected stages. Kernel counts cover every "
                         "kernel activity from Init through MeanLoss. GPU memory operations include the preceding clear.")


def read_regions(trace: Path, sequence: list[str], cuda_file: Path, arms: tuple[str, ...] = ARMS) -> dict[str, Any]:
    launch_configs: dict[str, list[dict]] = {}
    producer = WIDE_QKV_OUT in arms
    if arms in (BYTE_QKV_ARMS, BYTE_QKV_ONE_LAUNCH_ARMS, LN2_MLP_ARMS, GELU_DW_ARMS, KV_PREFETCH_ARMS):
        rows = trace_rows(trace, cuda_file, launch_configs, label_wide_forward=True)
        if arms == KV_PREFETCH_ARMS:
            regions = {a: [(KV_PREFETCH_OPS[a], "kv_backward"), ("BalancedAttnBwdQPacked", "q_backward")] * 6
                       for a in arms}
        elif arms == GELU_DW_ARMS:
            regions = {a: [(op, "gelu_dw") for op in GELU_DW_OPS[a]] * 6 for a in arms}
        elif arms == LN2_MLP_ARMS:
            regions = {a: [(op, "ln2_mlp") for op in LN2_MLP_OPS[a]] * 6 for a in arms}
        else:
            regions = {a: byte_qkv_regions(a) for a in arms}
        return dict(ordered_region_timings(rows, sequence, regions), launch_configs=launch_configs)
    if arms == FUSED_NORM_ARMS:
        rows = trace_rows(trace, cuda_file, launch_configs, label_wide_forward=True)
        return dict(fusion_regions(rows, sequence), launch_configs=launch_configs)
    onchip = arms in (ONCHIP_ARMS, SECTOR_ARMS, DENSE_SECTOR_ARMS, ATTENTION_SECTOR_ARMS, PACKED_NORM_ARMS)
    matrices = WIDE_ALL in arms or producer or onchip
    rows = trace_rows(trace, cuda_file, launch_configs if matrices else None, label_wide_forward=producer or onchip)
    boundaries = [i for i, r in enumerate(rows) if r[0] == "Init"] + [len(rows)]
    assert len(boundaries) == len(sequence) + 1, (len(boundaries), len(sequence))
    keys = ("mlp_backward_span", "mlp_backward_kernel_sum", "mlp_plus_ln2_backward_span", "forward_span",
            "full_backward_span", "backward_other_kernel_sum")
    metrics = {k: {a: [] for a in arms} for k in keys}
    if onchip:
        metrics["forward_mlp_span"] = {a: [] for a in arms}
        metrics["forward_mlp_kernel_sum"] = {a: [] for a in arms}
    by_op = {a: {} for a in arms}
    records = []
    for i, arm in enumerate(sequence):
        group = rows[boundaries[i]:boundaries[i+1]]
        head = next(j for j, row in enumerate(group) if row[0] in ("Head", "HeadFullSectors", "HeadPacked"))
        pred = [j for j, row in enumerate(group) if row[0] in ("HeadLnBwd", "Ln1Bwd", "HeadLnBwdPacked", "Ln1BwdPacked")][:-1]
        succ = [j for j, row in enumerate(group) if row[0] in ("Ln2Bwd", "Ln2BwdReadyDw", "Ln2BwdPacked")]
        assert len(pred) == len(succ) == 6
        visits = []
        for left, right in zip(pred, succ, strict=True):
            ops = [r for r in group[left + 1:right] if r[4] == "kernel"]
            names_in_region = [r[0] for r in ops]
            assert all(name.startswith("Mlp") for name in names_in_region), names_in_region
            if arm in (BASE, compare_stagger.ALL_VISITS):
                assert names_in_region == ["MlpBwdRing2", "MlpDxOwner"], names_in_region
            elif arm in SPLIT_DW_ARMS:
                dz = "MlpDzGelu128" if arm in WIDE_DZ_ARMS else "MlpDzGelu"
                assert Counter(names_in_region) == Counter((dz, "MlpDxCutlass128",
                                                            "MlpDwCutlass128", "MlpDwReduce128")), names_in_region
            elif arm in (DX64, *MATRIX_ARMS, *PRODUCER_ARMS):
                expected = "MlpDxCutlass64" if arm == DX64 else "MlpDxCutlass128"
                assert names_in_region == ["MlpBwdRing2", expected], names_in_region
            elif arm in (QUEUED, CUTLASS):
                expected = "MlpQueue64Cutlass" if arm == CUTLASS else "MlpQueue64"
                assert names_in_region == [expected], names_in_region
            elif arm in (LATE, READY):
                assert Counter(names_in_region) == Counter(DUAL_OPS), names_in_region
            else:
                assert REQUIRED_DW.issubset(names_in_region), names_in_region
                if arm == SPLIT:
                    assert {"MlpDzGelu", "MlpDxOwner"}.issubset(names_in_region), names_in_region
                else:
                    assert len(names_in_region) == 4 and "MlpDxOwner" not in names_in_region, names_in_region
            start_us = group[left][1] + group[left][2]
            end_us = group[right][1]
            visit = dict(ops=names_in_region, span_us=end_us - start_us, kernel_sum_us=sum(r[2] for r in ops),
                         including_ln2_us=end_us + group[right][2] - start_us)
            # Cross-stream durations may overlap. The bracketing main-stream stages
            # include the fork and join, so their interval is the elapsed MLP time.
            assert max(r[1] + r[2] for r in ops) <= end_us + 1, (arm, ops, end_us)
            if arm in (LATE, READY):
                producer, consumer, repair = (next(r for r in ops if r[0] == op) for op in DUAL_OPS)
                assert repair[1] + 1 >= max(producer[1] + producer[2], consumer[1] + consumer[2])
                visit["kernel_overlap_us"] = max(0., min(r[1] + r[2] for r in (producer, consumer))
                                                  - max(producer[1], consumer[1]))
                visit["kernels"] = [dict(op=r[0], stream=r[3], offset_us=r[1]-start_us, duration_us=r[2]) for r in ops]
            visits.append(visit)
        region_time = sum(v["kernel_sum_us"] for v in visits)
        forward = group[head][1] + group[head][2] - group[0][1]
        backward = sum(r[2] for r in group[head + 1:] if r[0])
        last = next(r for r in reversed(group) if r[0] == "MeanLoss")
        for key, value in zip(keys, (sum(v["span_us"] for v in visits), region_time,
                                     sum(v["including_ln2_us"] for v in visits), forward,
                                     last[1] + last[2] - group[head][1] - group[head][2],
                                     backward - region_time), strict=True):
            metrics[key][arm].append(value / 1000)
        totals = {}
        for name, _, dur, _, _ in group:
            if name:
                totals[name] = totals.get(name, 0) + dur / 1000
        for op, total in totals.items():
            by_op[arm].setdefault(op, []).append(total)
        records.append(dict(arm=arm, visits=visits))
        if CUTLASS in arms or DX128 in arms:
            assert sum(name.startswith("shared/") for name, *_ in group[:head]) == 18, arm
        if matrices:
            qkv = "QkvDxCutlass128" if arm in WIDE_QKV_ARMS else "QkvDx"
            assert sum(row[0] == qkv for row in group) == 6, (arm, qkv)
        if onchip:
            expected_ops = [ONCHIP_OPS[arm]] if arm in ONCHIP_OPS else ["shared/MlpUpGelu", "shared/MlpDownResidual"]
            packed = arm == PACKED_NORM_ARMS[1]
            suffix = "FullSectors" if arm in (*ATTENTION_SECTOR_ARMS, *PACKED_NORM_ARMS) else ""
            attention_suffix = "FullSectors" if arm in PACKED_NORM_ARMS else ""
            embed, out, ln2 = ("Embed" + suffix, "wide/OutResidual" + suffix, "Ln2Forward" + suffix)
            if packed:
                ln2 = "Ln2ForwardPacked"
            expected_visit = ["Ln1QkvReusePacked" if packed else "Ln1QkvReuse" + attention_suffix,
                              "BalancedAttention" + attention_suffix,
                              out, ln2, *expected_ops]
            forward_ops = [row for row in group[:head] if row[0]]
            assert [row[0] for row in forward_ops] == ["Init", embed] + expected_visit * 6, arm
            if arms == DENSE_SECTOR_ARMS:
                for key, value in (("embedding", totals[embed]), ("attention_output_residual", totals[out]),
                                   ("layernorm2_forward", totals[ln2]),
                                   ("three_stages", totals[embed] + totals[out] + totals[ln2])):
                    metrics.setdefault(key, {}).setdefault(arm, []).append(value)
            starts = [j for j, row in enumerate(forward_ops) if row[0] == ln2]
            ends = [forward_ops[j + len(expected_ops)] for j in starts]
            span = sum(end[1] + end[2] - (forward_ops[j][1] + forward_ops[j][2])
                       for j, end in zip(starts, ends, strict=True))
            metrics["forward_mlp_span"][arm].append(span / 1000)
            metrics["forward_mlp_kernel_sum"][arm].append(sum(totals[op] for op in expected_ops))
        if producer:
            for op in compare_stagger.PROJECTIONS:
                wide = arm in SELECTIVE_OUT_ARMS and op == "OutResidual"
                expected = ("wide/" if wide else "shared/") + op
                assert sum(row[0] == expected for row in group[:head]) == 6, (arm, expected)
    if matrices and not onchip:
        for op in compare_stagger.PROJECTIONS:
            metrics["forward_" + op] = {
                arm: by_op[arm][("wide/" if arm in SELECTIVE_OUT_ARMS and op == "OutResidual" else "shared/") + op]
                for arm in arms
            }
        metrics["qkv_dx_kernel_sum"] = {
            arm: by_op[arm]["QkvDxCutlass128" if arm in WIDE_QKV_ARMS else "QkvDx"]
            for arm in arms
        }
    elif DX128 in arms:
        metrics["producer_kernel_sum"] = {arm: by_op[arm]["MlpBwdRing2"] for arm in arms}
        dx_ops = {compare_stagger.ALL_VISITS: "MlpDxOwner", DX64: "MlpDxCutlass64", DX128: "MlpDxCutlass128"}
        metrics["standalone_dx_kernel_sum"] = {arm: by_op[arm][dx_ops[arm]] for arm in arms}
    return dict(**({"launch_configs": launch_configs} if launch_configs else {}),
                comparison={k: dict(samples_ms=v, **comparisons(v))
                            for k, v in metrics.items()}, per_op_samples_ms=by_op, records=records,
                trace_replays=len(sequence),
                boundary="MLP elapsed spans from the preceding backward kernel completion to LayerNorm2 backward start, including input and both weight gradients and all intervening operations. Full backward spans from Head completion to MeanLoss completion. All spans are wall time on the GPU.")


def query_gpu() -> str:
    cmd = ["nvidia-smi", "--query-gpu=name,clocks.gr,clocks.mem,power.draw", "--format=csv,noheader"]
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=3, check=False)
        return (p.stdout or p.stderr).strip()[:400]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def trace_arguments(model: Any, x: Any, y: Any, wave: int, logits: bool) -> tuple:
    from src.kernels.l40s.wrapper import extract_model_tensors
    emb, norm, bias, matrices, affine, _ = extract_model_tensors(model)
    length = x.shape[1]
    return (x, y, model.rope_cos[:length].contiguous(), model.rope_sin[:length].contiguous(),
            emb, norm, bias, matrices, affine, wave, logits)


def trace_dataflow(model: Any, x: Any, y: Any, repeats: int = 3) -> dict[str, Any]:
    from src.kernels.l40s.compare_schedules import _capture
    from src.kernels.l40s.wrapper import load_extension

    ext = load_extension()
    args = trace_arguments(model, x, y, x.shape[0], False)
    groups = (x.numel() + 31) // 32
    result = {}
    for arm in (LATE, READY):
        traced = getattr(ext, f"forward_backward_{arm}_trace")
        graph, (_, _, _, timestamps) = _capture(lambda op=traced: op(*args))
        visits = []
        if tuple(timestamps.shape) != (1, 6, 2 * groups + 1):
            graph.replay()
            result.update(error=f"{arm}: unexpected timestamp shape {tuple(timestamps.shape)}",
                          raw_trace=timestamps.cpu().tolist())
            return result
        for replay in range(repeats):
            graph.replay()
            raw = timestamps[0].cpu().tolist()
            for app, row in enumerate(raw):
                published, consumed, deferred = row[:groups], row[groups:2 * groups], row[-1]
                useful = [t for t in consumed if t > 0]
                ordered = all(b == 0 or b >= a for a, b in zip(published, consumed, strict=True))
                if not (min(published) > 0 and ordered and (deferred or len(useful) == groups)):
                    result.update(error=f"{arm}: invalid publish/consumer timestamps on replay {replay}, visit {app}",
                                  raw_trace=raw, completed_visits=visits)
                    return result
                start, end = min(published), max(published)
                n_early = sum(t < end for t in useful)
                visit = dict(replay=replay, app=app, groups=groups, tasks_deferred=deferred,
                             observed_consumer_groups=len(useful), groups_with_work_before_last_publish=n_early,
                             first_work_lead_over_last_publish_us=(end - min(useful)) / 1000 if useful else None,
                             publish_span_us=(end - start) / 1000)
                if replay == 0:
                    visit.update(publish_offset_ns=[t - start for t in published],
                                 first_mma_offset_ns=[t - start if t else None for t in consumed])
                visits.append(visit)
        result[arm] = dict(visits=visits, groups_per_visit=groups, visit_count=len(visits),
                           max_deferred=max(v["tasks_deferred"] for v in visits),
                           median_groups_early=median(v["groups_with_work_before_last_publish"] for v in visits),
                           visits_with_useful_overlap=sum(v["groups_with_work_before_last_publish"] > 0 for v in visits))
    return result


def measure_queue_overlap(model: Any, x: Any, y: Any) -> dict[str, Any]:
    from src.kernels.l40s.wrapper import load_extension

    ext = load_extension()
    args = trace_arguments(model, x, y, x.shape[0], False)
    groups = (x.numel() + 63) // 64
    result = {}
    for arm in (QUEUED, CUTLASS):
        loss, _, _, timestamps = getattr(ext, f"forward_backward_{arm}_trace")(*args)
        if not math.isfinite(loss.item()) or tuple(timestamps.shape) != (1, 6, 15 * groups + 1):
            raise ValueError(f"{arm}: invalid queue timestamps {tuple(timestamps.shape)} or loss {loss.item()}")
        visits = []
        for app, row in enumerate(timestamps[0].cpu().tolist()):
            events = [row[g * 10:g * 10 + 10] for g in range(groups)]
            published = [e[0] for e in events]
            final_publish = max(published)
            for event in events:
                if event[0] <= 0 or any(not event[0] <= start <= end
                                        for start, end in zip(event[2::2], event[3::2], strict=True)):
                    raise ValueError(f"{arm} visit {app}: invalid tile publication/start/end timestamps {event}")
            first = [min(e[2::2]) for e in events]
            done = [max(e[3::2]) for e in events]
            visits.append(dict(app=app, groups=groups, groups_started_before_last_publish=sum(t < final_publish for t in first),
                               groups_finished_before_last_publish=sum(t < final_publish for t in done),
                               first_start_to_last_publish_us=(final_publish - min(first)) / 1000,
                               median_publish_to_first_start_us=median((t - p) / 1000 for t, p in zip(first, published, strict=True))))
        result[arm] = dict(visits=visits, groups_per_visit=groups, replays=1,
                           median_groups_early=median(v["groups_finished_before_last_publish"] for v in visits))
    return result


def measure(ready_dw: bool = False, stagger: bool = False, all_visits: bool = False,
            cutlass_dx: bool = False, wide_dx: bool = False, wide_matrices: bool = False,
            wide_producer: bool = False, onchip_mlp: bool = False, full_sectors: bool = False,
            dense_sectors: bool = False, attention_sectors: bool = False, packed_norm_rope: bool = False,
            fused_dx_norm: bool = False, byte_qkv: bool = False, byte_qkv_one_launch: bool = False,
            ln2_mlp: bool = False, gelu_dw: bool = False, kv_prefetch: bool = False) -> dict[str, Any]:
    loop_projection = stagger or all_visits
    byte_tables = byte_qkv or byte_qkv_one_launch or ln2_mlp or gelu_dw or kv_prefetch
    packed_norms = packed_norm_rope or fused_dx_norm or byte_tables
    sector_comparison = full_sectors or dense_sectors or attention_sectors or packed_norms
    matrices = wide_producer or wide_matrices or onchip_mlp or sector_comparison
    if kv_prefetch:
        arms = KV_PREFETCH_ARMS
    elif gelu_dw:
        arms = GELU_DW_ARMS
    elif ln2_mlp:
        arms = LN2_MLP_ARMS
    elif byte_qkv_one_launch:
        arms = BYTE_QKV_ONE_LAUNCH_ARMS
    elif byte_qkv:
        arms = BYTE_QKV_ARMS
    elif fused_dx_norm:
        arms = FUSED_NORM_ARMS
    elif packed_norm_rope:
        arms = PACKED_NORM_ARMS
    elif attention_sectors:
        arms = ATTENTION_SECTOR_ARMS
    elif dense_sectors:
        arms = DENSE_SECTOR_ARMS
    elif full_sectors:
        arms = SECTOR_ARMS
    elif onchip_mlp:
        arms = ONCHIP_ARMS
    elif wide_producer:
        arms = PRODUCER_ARMS
    elif wide_matrices:
        arms = MATRIX_ARMS
    elif wide_dx:
        arms = WIDE_ARMS
    elif cutlass_dx:
        arms = CUTLASS_ARMS
    elif all_visits:
        arms = (BASE, compare_stagger.SAME_VISIT, compare_stagger.ALL_VISITS)
    elif stagger:
        arms = (BASE, compare_stagger.SEPARATE, compare_stagger.SHARED, compare_stagger.SAME_VISIT)
    else:
        arms = DW_ARMS if ready_dw else ARMS
    baseline = arms[0]
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile
    from src.kernels.l40s.compare_schedules import _capture, _compare
    from src.kernels.l40s.verify_l40s import _make_model
    from src.kernels.l40s.wrapper import (
        CUDA_HEADERS, CUDA_SOURCES, extract_model_tensors, load_extension, megakernel_loss_and_grads,
    )

    assert "L40S" in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t = perf_counter()
    model = _make_model(torch.device("cuda"), seed=42)
    params = extract_model_tensors(model)[-1]
    names = {id(p): name for name, p in model.named_parameters()}
    gradients = [names[id(p)] for p in params]
    gen = torch.Generator(device="cuda").manual_seed(2520)
    x, y = [torch.randint(256, SHAPE, device="cuda", generator=gen) for _ in range(2)]

    def evaluate(arm: str, tokens: torch.Tensor, targets: torch.Tensor, wave: int) -> tuple:
        if arm == "eager":
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tokens)
                loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)
            loss.backward()
        else:
            loss, logits = megakernel_loss_and_grads(model, tokens, targets, wave_size=wave, execution=arm, return_logits=True)
        return loss.detach(), logits.detach(), tuple(p.grad.detach().clone() for p in params)

    def compare(actual: tuple, ref: tuple, same_forward: bool, grad_tolerance: float = 0.03,
                changed_forward: bool = False) -> dict:
        c = _compare(actual, ref, gradients, same_stages=False)
        if same_forward or changed_forward:
            c["bitwise_logits"] = torch.equal(actual[1], ref[1])
            c["passed"] = c["passed"] and (changed_forward or c["bitwise_logits"]) and c["loss_abs_diff"] < 1e-4
            c["passed"] = c["passed"] and all(v < grad_tolerance for v in c["grads_relative_l2"].values())
        return c

    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), shape=SHAPE, arms=arms,
                  seeds=dict(model=42, data=2520), wave_size=16, optimizer=False, parity={}, durations_s={},
                  cuda_sources_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (*CUDA_SOURCES, *CUDA_HEADERS)},
                  wrapper_sha256=hashlib.sha256((ROOT/"src/kernels/l40s/wrapper.py").read_bytes()).hexdigest(),
                  measurement_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  notes="Synthetic bytes and fresh random 4-layer width-256 weights; six visits. Distinct backward tiles: 3% relative L2 gradient tolerance vs eager and baseline. Variants must have bitwise matching baseline logits.")
    if matrices:
        design = ("Every arm keeps 128x128 MLP and QKV dX. Candidates widen the attention output alone "
                  "or pair 128x128 dZ and split-K dW, separately and together." if wide_producer else
                  "All arms keep standalone CUTLASS 128x128 MLP dX. Candidates widen QKV dX, "
                  "three fused forward projections, or split-reduction MLP weight gradients.")
        if onchip_mlp:
            design = ("The incumbent and candidates use the same wide QKV dX, attention output, and split dZ/dW "
                      "backward. Each candidate replaces the two forward MLP projections with a single kernel "
                      "and preserves the saved BF16 preactivation. Forward MLP spans start at the preceding "
                      "LayerNorm's completion and end at the residual output's completion across six visits.")
        result["notes"] = (design + " "
                           "Compared with the incumbent, all arms require loss difference <1e-4 and all "
                           "17 gradient relative L2 errors <5e-3. Forward-changing arms require logits "
                           "relative L2 <5e-3. All other arms require bitwise-equal logits.")
        if full_sectors:
            result["notes"] = ("Two 128-row fused MLP schedules with identical projections, exact BF16 GELU, "
                               "and backward. The candidate coalesces preactivation stores and FP32 residual "
                               "loads/stores. Full-shape and masked-tail comparisons with the control require "
                               "bitwise-equal logits, loss difference <1e-4 and all 17 gradient relative "
                               "L2 errors <1e-4. The eager reference retains its usual tolerance.")
        if dense_sectors:
            result["notes"] = ("The candidate coalesces embedding, standalone LayerNorm2 input loads and "
                               "attention output residual accesses. Both arms use the same full-sector MLP "
                               "and backward. Direct parity checks require bitwise-equal logits, loss "
                               "difference <1e-4 and all 17 gradient relative L2 errors <1e-4.")
        if attention_sectors:
            result["notes"] = ("The candidate coalesces FlashAttention outputs, fused LayerNorm1 inputs, "
                               "split-K FP32 weight atomics and both LM-head gradient outputs. Direct comparisons "
                               "require bitwise-equal logits, loss difference <1e-4 and relative L2 error <1e-4 "
                               "for every gradient.")
        if packed_norm_rope:
            result["notes"] = ("Paired coalescing of LayerNorm forward and backward, RoPE and QKV, and the output "
                               "projection backward. Full and masked shapes require identical logits, loss error "
                               "<1e-4 and relative L2 error <1e-4 for all 17 gradients.")
        if ln2_mlp:
            result["notes"] = ("The candidate performs LayerNorm 2 and MLP forward in one kernel on each of "
                               "six visits. Timing and GDDR counters cover all six pairs and the whole step.")
        if gelu_dw:
            result["notes"] = ("The candidate computes GELU backward and both MLP weight gradients in one kernel "
                               "on each visit, saves BF16 dZ for dX, and retains the split weight-gradient "
                               "reduction. Region counters cover the six producer and weight-gradient pairs.")
        if kv_prefetch:
            result["notes"] = ("The candidate prefetches the next query tile in the K/V-owner attention backward "
                               "loop. Timing covers all six K/V kernels, the six Q kernels and the full step.")
        if byte_qkv:
            result["notes"] = ("First-visit normalized embedding and pre-RoPE QKV are computed per byte. "
                               "Each position gathers its row and applies RoPE. Compared with the fused dX / "
                               "LayerNorm control, require identical logits, loss difference <1e-4 and each "
                               "of the 17 gradient relative L2 errors <1e-4.")
        if byte_qkv_one_launch:
            result["notes"] = ("The candidate combines first-wave byte-table construction and gather in one "
                               "cooperative launch. Compare all 17 gradients, logits, and complete graph timings "
                               "against the two-kernel byte-table schedule.")
        if fused_dx_norm or byte_tables:
            props = torch.cuda.get_device_properties(x.device)
            result["device_l2_bytes"] = getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", None))
        if fused_dx_norm:
            result["notes"] = ("The candidate fuses the head, MLP, and QKV input-gradient matmuls with "
                               "their LayerNorm backward passes. The packed control runs each separately. "
                               "Require identical logits, loss error <1e-4 and relative L2 error <1e-4 "
                               "for all gradients versus the control.")
    elif wide_dx:
        result["notes"] = ("All three schedules use the same all-six shared forward and two-slot MLP backward producer. "
                           "The separate dX stage computes BF16 inputs and output with FP32 accumulation. "
                           "Direct custom comparisons require bitwise logits, loss difference below 1e-4, "
                           "and relative L2 errors below 5e-3 for all 17 gradients.")
    elif cutlass_dx:
        result["notes"] = ("Three schedules use the same all-six shared forward. Queues use the same 64-token ready protocol. "
                           "Custom-to-custom comparisons require bitwise logits and loss difference below 1e-4. "
                           "The handwritten queue gradient relative L2 limit is 1e-4; the CUTLASS limit is 5e-3.")
    elif loop_projection:
        result["stagger_analysis_sha256"] = hashlib.sha256(Path(compare_stagger.__file__).read_bytes()).hexdigest()
        result["notes"] = ("Synthetic bytes, four width-256 blocks, visit order 0,1,2,1,2,3. Each half holds "
                           "eight entire sequences. Full-batch backward in every arm. Comparing to best requires "
                           "bitwise-equal logits, loss error <1e-4 and all 17 gradient relative L2 errors <1e-4.")
    torch.cuda.synchronize()
    result["durations_s"]["model_setup"] = perf_counter() - t
    t = perf_counter()
    short_batch, short_wave = (4, 2) if loop_projection or cutlass_dx or wide_dx or matrices else (2, 1)
    cases = [("b16_t1024_w16", x, y, 16), (f"masked_b{short_batch}_t80_w{short_wave}",
             x[:short_batch,:80].contiguous(), y[:short_batch,:80].clone(), short_wave)]
    if kv_prefetch:
        cases.append(("masked_b4_t144_w2", x[:4, :144].contiguous(), y[:4, :144].clone(), 2))
    for label, tokens, targets, wave in cases:
        if wave < 16:
            targets[0, ::5] = -100
            affines = [b.n2 for b in model.blocks]
            if attention_sectors or packed_norms:
                affines.extend(b.n1 for b in model.blocks)
            if packed_norms:
                affines.append(model.norm)
            original_affine = [(ln.weight.detach().clone(), ln.bias.detach().clone()) for ln in affines]
            with torch.no_grad():
                for idx, ln in enumerate(affines):
                    feature = torch.arange(ln.weight.numel(), device=x.device)
                    ln.weight.copy_(0.75 + 0.5 * ((feature + 9*idx) % 43) / 42)
                    ln.bias.copy_(-0.125 + 0.25 * ((feature + 7*idx) % 29) / 28)
            label += "_nonidentity_all_norms" if packed_norms else "_nonidentity_ln1_ln2" if attention_sectors else "_nonidentity_ln2"
        eager = evaluate("eager", tokens, targets, wave)
        control = evaluate(baseline, tokens, targets, wave)
        checks = {baseline + "_vs_eager": compare(control, eager, False)}
        outputs = {arm: evaluate(arm, tokens, targets, wave) for arm in arms[1:]}
        for arm, out in outputs.items():
            checks[arm + "_vs_eager"] = compare(out, eager, False)
            if sector_comparison:
                checks[arm + "_vs_baseline"] = compare(out, control, True, 1e-4)
            elif matrices:
                changed = arm in FORWARD_ARMS
                checks[arm + "_vs_baseline"] = compare(out, control, not changed, CUTLASS_GRAD_TOLERANCE,
                                                       changed_forward=changed)
            elif cutlass_dx or wide_dx:
                tolerance = CUTLASS_GRAD_TOLERANCE if arm in (CUTLASS, DX64, DX128) else 1e-4
                checks[arm + "_vs_baseline"] = compare(out, control, True, tolerance)
            else:
                checks[arm + "_vs_baseline"] = (_compare(out, control, gradients, same_stages=True)
                                                if loop_projection else compare(out, control, True))
        if packed_norms and wave < 16:
            def offset_view(tensor: torch.Tensor) -> torch.Tensor:
                view = tensor.new_empty(tensor.numel() + 1)[1:].view_as(tensor)
                view.copy_(tensor)
                assert view.is_contiguous() and view.data_ptr() % 8 == 4
                return view

            # Exercise valid, unaligned inputs to the vectorized angle, bias and affine readers.
            args = list(trace_arguments(model, tokens, targets, wave, True))
            for index in (2, 3, 5, 6):
                args[index] = offset_view(args[index])
            args[8] = [offset_view(v) if i % 8 in (0, 1, 2, 4, 5) else v for i, v in enumerate(args[8])]
            offset_output = getattr(load_extension(), "forward_backward_" + arms[1])(*args)
            checks["offset_rope_bias_and_norm_vs_baseline"] = compare(offset_output, control, True, 1e-4)
            del offset_output
        if full_sectors and wave < 16:
            up = model.blocks[1].ff[0]
            aligned_bias = up.bias
            view = aligned_bias.new_empty(aligned_bias.numel() + 1)[1:]
            view.copy_(aligned_bias)
            up.bias = torch.nn.Parameter(view, requires_grad=False)
            try:
                assert up.bias.is_contiguous() and up.bias.data_ptr() % 8 == 4
                reference = evaluate(baseline, tokens, targets, wave)
                odd_offset = evaluate(SECTOR_ARMS[1], tokens, targets, wave)
                checks["odd_offset_up_bias_vs_baseline"] = compare(odd_offset, reference, True, 1e-4)
                del reference, odd_offset
            finally:
                up.bias = aligned_bias
        if ready_dw:
            checks["ready_vs_late"] = _compare(outputs[READY], outputs[LATE], gradients, same_stages=True)
            if wave == 1:
                args = trace_arguments(model, tokens, targets, wave, True)
                loss, logits, grads, times = load_extension().forward_backward_staged_paired_dw_force_trace(*args)
                checked = _compare((loss, logits, grads), outputs[READY], gradients, same_stages=True)
                counts = times[:, :, -1].cpu().tolist()
                checked["tasks_deferred_per_wave_and_visit"] = counts
                checked["passed"] = checked["passed"] and all(n > 0 for row in counts for n in row)
                checks["forced_defer_vs_ready"] = checked
        elif wide_dx:
            checks["cutlass128_vs_cutlass64"] = compare(outputs[DX128], outputs[DX64], True, CUTLASS_GRAD_TOLERANCE)
        elif cutlass_dx:
            checks["cutlass_vs_handwritten_queue"] = compare(outputs[CUTLASS], outputs[QUEUED], True, CUTLASS_GRAD_TOLERANCE)
        elif loop_projection:
            comparison = "all_vs_same_visit_shared" if all_visits else "shared_vs_separate"
            checks[comparison] = _compare(outputs[arms[2]], outputs[arms[1]], gradients, same_stages=True)
        elif not matrices:
            checks["owner_vs_split"] = compare(outputs[OWNER], outputs[SPLIT], True)
        result["parity"][label] = checks
        del eager, control, outputs, out
        if wave < 16:
            with torch.no_grad():
                for ln, (w, b) in zip(affines, original_affine, strict=True):
                    ln.weight.copy_(w)
                    ln.bias.copy_(b)
    torch.cuda.synchronize()
    result["durations_s"]["direct_parity"] = perf_counter() - t
    print("Direct parity", {n: all(v["passed"] for v in c.values()) for n,c in result["parity"].items()}, flush=True)

    t = perf_counter()
    def timed(arm: str) -> tuple:
        loss, _ = megakernel_loss_and_grads(model, x, y, wave_size=16, execution=arm)
        return loss, tuple(p.grad for p in params)
    graphs = {a: _capture(lambda a=a: timed(a)) for a in arms}
    orig = y.clone()
    for g, _ in graphs.values():
        g.replay()
    y.fill_(-100)
    mask = {}
    for arm, (g, (loss, grads)) in graphs.items():
        g.replay()
        mask[arm] = dict(passed=bool(loss.isnan().item() and all(v.count_nonzero().item() == 0 for v in grads)))
    result["parity"]["masked_graph_after_valid"] = mask
    if ready_dw or loop_projection or cutlass_dx or wide_dx or matrices:
        y.copy_(orig.roll(shifts=1, dims=1))
        if byte_tables:
            # A captured training graph must rebuild the table after inputs and parameters change.
            changed = (x, model.emb.weight, model.blocks[0].qkv.weight)
            if ln2_mlp:
                changed += (model.blocks[1].n2.weight, model.blocks[1].n2.bias)
            if gelu_dw:
                changed += (model.blocks[1].ff[0].weight, model.blocks[1].ff[2].weight)
            if kv_prefetch:
                changed += (model.blocks[1].out.weight,)
            snapshots = tuple(tensor.detach().clone() for tensor in changed)
            with torch.no_grad():
                x.copy_(snapshots[0].roll(3, dims=1))
                model.emb.weight.copy_(snapshots[1].roll(1, dims=0))
                model.blocks[0].qkv.weight.copy_(-snapshots[2])
                if ln2_mlp:
                    model.blocks[1].n2.weight.mul_(0.75)
                    model.blocks[1].n2.bias.add_(0.125)
                if gelu_dw:
                    model.blocks[1].ff[0].weight.mul_(0.75)
                    model.blocks[1].ff[2].weight.neg_()
                if kv_prefetch:
                    model.blocks[1].out.weight.neg_()
        checks = {}
        references = {}
        for arm, (g, (loss, grads)) in graphs.items():
            g.replay()
            for ref_arm, (ref_loss, ref_grads) in references.items():
                errors = {name: ((v - r).norm() / r.norm().clamp_min(1e-12)).item()
                          for name, v, r in zip(gradients, grads, ref_grads, strict=True)}
                diff = abs(ref_loss - loss.item())
                key = arm if ref_arm == baseline else f"{arm}_vs_{ref_arm}"
                limit = CUTLASS_GRAD_TOLERANCE if (matrices and not sector_comparison) or arm in (CUTLASS, DX64, DX128) else 1e-4
                checks[key] = dict(passed=diff < 1e-4 and all(err < limit for err in errors.values()),
                                   loss_abs_diff=diff, grads_relative_l2=errors)
            if arm == baseline or ((all_visits or cutlass_dx or wide_dx) and arm == arms[1]):
                references[arm] = (loss.item(), tuple(v.clone() for v in grads))
        case = "changed_bytes_weights_targets_graph_after_masked" if byte_tables else "changed_targets_graph_after_masked"
        result["parity"][case] = checks
        if byte_tables:
            with torch.no_grad():
                for tensor, before in zip(changed, snapshots, strict=True):
                    tensor.copy_(before)
    y.copy_(orig)
    for g, _ in graphs.values():
        for _ in range(3):
            g.replay()
    torch.cuda.synchronize()
    result["durations_s"]["capture_replay_checks_and_warmup"] = perf_counter() - t

    t = perf_counter()
    samples = {a: [] for a in arms}
    rounds = orders(arms) * (6 if sector_comparison else 3 if len(arms) == 4 else 2)
    repeats = 144 // (len(rounds) * len(arms))
    if kv_prefetch:
        # Resolve small whole-step differences with more pairs at the same window length.
        rounds *= 3
    for window in rounds:
        for arm in window:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graphs[arm][0].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) / repeats)
    if any(not math.isfinite(out[0].item()) for _, out in graphs.values()):
        raise ValueError("Nonfinite timed output")
    result["durations_s"]["timing_windows"] = perf_counter() - t
    result["step"] = dict(**comparisons(samples), samples_ms=samples,
                          replays_per_window=repeats, orders=rounds, replays_total=len(rounds)*len(arms)*repeats)
    result["gpu_at_timing_end"] = query_gpu()
    print("Whole-step median ms", {a:v["median_ms"] for a,v in result["step"]["summary"].items()}, flush=True)
    t = perf_counter()
    trace_orders = orders(arms) * (2 if sector_comparison else 1)
    sequence = [a for window in trace_orders for a in window]
    trace = Path("/tmp/panel_dx_trace.json")
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for arm in sequence:
                graphs[arm][0].replay()
            torch.cuda.synchronize()
        p.export_chrome_trace(str(trace))
        cuda_file = ROOT / "src/kernels/l40s/csrc/megakernel.cu"
        if loop_projection:
            result["stage"] = compare_stagger.read_regions(trace_rows(trace, cuda_file), sequence, comparisons)
        else:
            result["stage"] = read_regions(trace, sequence, cuda_file, arms)
    except Exception as exc:
        failure = {"error": repr(exc), "orders": sequence}
        if trace.is_file():
            try:
                events = [e for e in json.loads(trace.read_text())["traceEvents"]
                          if e.get("cat", "").lower() in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"]
                names = {name: i for i, name in enumerate(dict.fromkeys(e["name"] for e in events))}
                failure["names"] = list(names)
                failure["event_columns"] = ["name_index", "category", "timestamp_us", "duration_us", "stream"]
                failure["events"] = [(names[e["name"]], e["cat"], e["ts"], e["dur"], e.get("args", {}).get("stream"))
                                     for e in events]
            except (KeyError, OSError, ValueError) as raw_error:
                failure["raw_trace_error"] = repr(raw_error)
        result["stage"] = failure
    result["durations_s"]["trace_and_parse"] = perf_counter() - t
    if "error" not in result["stage"] and not loop_projection:
        metric = "gelu_dw" if gelu_dw else "ln2_mlp" if ln2_mlp else "first_qkv" if byte_tables else "all_dx_norm" if fused_dx_norm else "mlp_backward_span"
        if kv_prefetch:
            metric = "kv_backward"
        print(metric, "median ms", {a: v["median_ms"] for a, v in
                                    result["stage"]["comparison"][metric]["summary"].items()}, flush=True)
    if ready_dw or cutlass_dx:
        t = perf_counter()
        try:
            result["useful_overlap"] = measure_queue_overlap(model, x, y) if cutlass_dx else trace_dataflow(model, x, y)
        except Exception as exc:
            result["useful_overlap"] = {"error": repr(exc)}
        result["durations_s"]["instrumented_useful_overlap"] = perf_counter() - t
    return result
