"""Read instruction-correlated B200 forward-kernel warp samples."""

from __future__ import annotations

from collections import Counter, defaultdict
from importlib import import_module
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any


_PREFIX = "smsp__pcsamp_warps_issue_stalled_"
STAGE_COUNTERS = (
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed", "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active", "smsp__warps_eligible.avg.per_cycle_active",
    "sm__cycles_elapsed.avg.per_second",
)
RESIDUAL_COUNTERS = (
    "sm__ctas_active.avg.per_cycle_active", "sm__ctas_active.max.per_cycle_active",
    "smsp__warps_active.avg.per_cycle_active", "launch__grid_size", "launch__block_size",
    "launch__registers_per_thread", "launch__shared_mem_per_block_dynamic", "launch__shared_mem_config_size",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)


def collect_warp_report(exe: Path, ncu: Path, arguments: list[str], launches: int) -> bytes:
    """Collect one warmed profiler range with instruction-correlated warp stalls."""
    reasons = ("barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss", "lg_throttle",
               "long_scoreboard", "math_pipe_throttle", "membar", "mio_throttle", "misc", "no_instructions",
               "not_selected", "selected", "short_scoreboard", "sleeping", "tex_throttle", "wait",
               "warpgroup_arrive")
    metrics = ["smsp__pcsamp_sample_count", *STAGE_COUNTERS, *RESIDUAL_COUNTERS]
    for suffix in ("", "_not_issued"):
        metrics.extend(_PREFIX + r + suffix for r in reasons if not suffix or r not in ("selected", "not_selected"))
    with TemporaryDirectory() as tmp:
        report = Path(tmp)/"residual.ncu-rep"
        args = [str(ncu), "--profile-from-start", "off", "--launch-count", str(launches), "--cache-control", "none",
                "--clock-control", "none", "--replay-mode", "application", "--graph-profiling", "node",
                "--warp-sampling-interval", "4",
                "--warp-sampling-max-passes", "1", "--metrics", ",".join(metrics), "--export", str(report),
                str(exe), *arguments]
        run = subprocess.run(args, capture_output=True, text=True, timeout=55)
        if run.returncode or not report.is_file():
            raise RuntimeError((run.stdout+run.stderr)[-5000:])
        return report.read_bytes()


def _state_group(action: Any, names: list[str], not_issued: bool) -> dict[str, Any]:
    by_pc: dict[int, Counter[str]] = defaultdict(Counter)
    reasons: dict[str, int] = {}
    without_pc: dict[str, int] = {}
    for name in names:
        reason = name.removeprefix(_PREFIX)
        if reason.endswith("_not_issued") != not_issued:
            continue
        reason = reason.removesuffix("_not_issued")
        metric = action.metric_by_name(name)
        ids = metric.correlation_ids()
        if ids is None:
            reasons[reason] = metric.as_uint64()
            if reasons[reason]:
                without_pc[reason] = reasons[reason]
            continue
        if ids.num_instances() != metric.num_instances():
            raise ValueError(f"Sample/correlation ID count mismatch for {name}")
        count = 0
        for i in range(metric.num_instances()):
            samples = metric.as_uint64(i)
            if samples:
                by_pc[ids.as_uint64(i)][reason] += samples
                count += samples
        reasons[reason] = count

    pcs = []
    for pc, histogram in sorted(by_pc.items(), key=lambda item: (-item[1].total(), item[0])):
        info = action.source_info(pc)
        pcs.append({"pc": pc, "sass": action.sass_by_pc(pc),
                    "source": info.file_name() if info else None,
                    "line": info.line() if info else None,
                    "total": histogram.total(), "reasons": dict(histogram)})
    # Blackwell SASS instructions are 16 bytes. Neighboring instructions give
    # context for consumers waiting on a scoreboard dependency.
    for row in pcs[:16]:
        before = []
        for addr in range(max(0, row["pc"] - 8 * 16), row["pc"], 16):
            if asm := action.sass_by_pc(addr):
                before.append({"pc": addr, "sass": asm})
        row["previous_sass"] = before
    return {"total": sum(reasons.values()), "reasons": reasons, "pcs": pcs,
            "samples_without_pc": without_pc}


def decode_report(path: Path, ncu: Path, residual: bool = False) -> dict[str, Any]:
    """Decode the Nsight Compute report using the Python binding shipped with ncu."""
    # Both installations with a top-level ncu launcher and symlinks directly
    # into a target-specific bin directory use the same extras/python layout.
    candidates = [ncu.absolute().parent, *ncu.resolve().parents]
    bindings = next((p / "extras/python" for p in candidates if (p / "extras/python").is_dir()), None)
    if bindings is None:
        raise FileNotFoundError(f"Could not find Nsight Compute extras/python beside {ncu}")
    sys.path.insert(0, str(bindings))
    try:
        ncu_report = import_module("ncu_report")
    finally:
        sys.path.pop(0)
    context = ncu_report.load_report(str(path))
    if context.num_ranges() != 1:
        raise ValueError(f"Expected one profile range, got {context.num_ranges()}")
    profile_range = context.range_by_idx(0)
    count = profile_range.num_actions()
    if count == 1:
        action = profile_range.action_by_idx(0)
        result = _decode_action(action, include_counters="gpu__time_duration.sum" in action.metric_names())
        if residual:
            result["residual_summary"] = _residual_summary(action, result)
        return result
    if residual:
        raise ValueError(f"Expected one residual MLP, got {count} kernels")
    if count not in (3, 4):
        raise ValueError(f"Expected one kernel, an attention sublayer, or a four-kernel visit, got {count}")
    return {"stages": [_decode_action(profile_range.action_by_idx(i), include_counters=True)
                       for i in range(count)]}


def _decode_action(action: Any, include_counters: bool) -> dict[str, Any]:
    names = action.metric_names()
    states = sorted(name for name in names if name.startswith(_PREFIX))
    all_states = _state_group(action, states, False)
    no_issue = _state_group(action, states, True)
    if not all_states["pcs"] and not no_issue["pcs"]:
        raise ValueError(f"No instruction-correlated warp samples in {action.name()}. Available states: {states}")
    sampling = {name: action.metric_by_name(name).as_uint64() for name in names
                if name.startswith("smsp__pcsamp_") and ("sample" in name or "interval" in name)
                and not name.startswith(_PREFIX)}
    result = {"kernel": action.name(), "all": all_states, "not_issued": no_issue, "sampling": sampling}
    if include_counters:
        result["counters"] = {name: value for name in (*STAGE_COUNTERS, *RESIDUAL_COUNTERS) if name in names
                              and (value := action.metric_by_name(name).value()) is not None}
    return result


def _residual_summary(action: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Find the pair of FP32 adds written by each FP32 residual vector store.

    Other 64-bit stores in this MLP write packed BF16. Their two data registers
    have different definitions. Use the verified stores to discover the inline
    helper's debug line, then include sampled FADD PCs attributed to that line.
    """
    states = result["not_issued"]
    samples = {r["pc"]: r for r in states["pcs"]}
    mapped = [r["pc"] for r in result["all"]["pcs"]+states["pcs"]
              if Path(r["source"] or "").name in ("common.cuh", "b200_mlp_pipe.cuh")]
    if not mapped or not states["total"]:
        raise ValueError("MLP profile is missing source-correlated samples")
    # Ignore non-kernel stalls (e.g. unmapped fetch PCs) when finding code bounds.
    if max(mapped)-min(mapped) > 2**22:
        raise ValueError("Unexpected disjoint MLP code address ranges")
    ops: dict[int, tuple[str, str]] = {}
    defs: dict[int, int] = {}
    add_producers: dict[int, list[int]] = {}
    store_adds: set[int] = set()
    lines: Counter[tuple[str, int]] = Counter()
    stores = 0
    for pc in range(min(mapped), max(mapped)+16, 16):
        asm = (action.sass_by_pc(pc) or "").strip()
        if not asm:
            defs.clear()
            continue
        fields = asm.split(maxsplit=1)
        if fields[0].startswith("@"):
            fields = fields[1].split(maxsplit=1)
        opcode = fields[0]
        operands = fields[1] if len(fields)>1 else ""
        ops[pc] = opcode, asm
        args = operands.split(",")
        if opcode.startswith("STG.E.64") and (reg := re.fullmatch(r"\s*R(\d+)", args[-1])):
            pair = [defs.get(int(reg[1])+i,-1) for i in range(2)]
            if all(p in add_producers for p in pair):
                stores += 1
                store_adds.update(pair)
                info = action.source_info(pc)
                if info and Path(info.file_name()).name == "common.cuh":
                    lines[("common.cuh",info.line())] += 1
        if opcode.startswith(("BRA","BRX","JMP","CALL","RET","EXIT")):
            defs.clear()
            continue
        writes = re.fullmatch(r"R(\d+)", args[0].strip())
        if not writes or opcode.startswith(("ST","RED","UTMA","BAR")):
            continue
        if opcode == "FADD":
            sources = [int(match[1]) for arg in args[1:]
                       if (match := re.fullmatch(r"\s*R(\d+)",arg))]
            add_producers[pc] = [defs.get(reg,-1) for reg in sources]
        width = 1
        if opcode.startswith(("LD","MOV.64","IMAD.WIDE")):
            width = 4 if ".128" in opcode else 2 if ".64" in opcode or ".WIDE" in opcode else 1
        for reg in range(int(writes[1]),int(writes[1])+width):
            defs[reg] = pc
    if not stores:
        raise ValueError("Could not verify residual-output FADD pair in disassembly")
    # Different inlining and tail paths may have different PCs; expose both
    # the SASS-based and line-based sets so coverage is auditable across builds.
    helper_lines = {key for key,n in lines.items() if n==max(lines.values())}
    attributed = {pc for pc,row in samples.items() if ops.get(pc,("",))[0]=="FADD"
                  and (Path(row["source"] or "").name,row["line"]) in helper_lines}
    residual_pcs = store_adds | attributed
    direct = {}
    for pc in sorted(residual_pcs):
        loads = [p for p in add_producers.get(pc,[]) if ops.get(p,("",))[0].startswith("LDG.E.64.STRONG.GPU")]
        if loads:
            load = max(loads)
            direct[pc] = {"add_pc":pc, "add":ops[pc][1], "load_pc":load, "load":ops[load][1],
                          "instruction_distance":(pc-load)//16, "no_issue":samples.get(pc,{}).get("total",0)}
    def counts(pcs: set[int]) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for pc in pcs:
            counts.update(samples.get(pc,{}).get("reasons",{}))
        return {"no_issue":counts.total(),"long_scoreboard":counts["long_scoreboard"]}
    return {"total_no_issue":states["total"], "counted_residual_fadd": counts(residual_pcs),
            "sass_store_verified_fadd":counts(store_adds), "source_mapped_fadd":counts(attributed),
            "source_helper_lines":[[name,line] for name,line in sorted(helper_lines)],
            "verified_stores":stores, "direct_residual_load_fadd":counts(set(direct)),
            "direct_load_examples": sorted(direct.values(),key=lambda row:-row["no_issue"])[:12],
            "instruction_distances":[row["instruction_distance"] for row in direct.values()]}


def decode_warp_reports(raws: dict[str, bytes], ncu: Path, residual: bool) -> dict[str, dict[str, Any]]:
    decoded = {}
    with TemporaryDirectory() as tmp:
        for arm, raw in raws.items():
            path = Path(tmp)/"arm.ncu-rep"
            path.write_bytes(raw)
            try:
                decoded[arm] = decode_report(path,ncu,residual=residual)
            except ImportError as exc:
                if "GLIBCXX_" not in str(exc):
                    raise
                libs = sorted(ncu.parent.rglob("libstdc++.so*"))
                if not libs:
                    raise
                code = ("import json,sys; from pathlib import Path; from b200_warp_report import decode_report; "
                        f"print(json.dumps(decode_report(Path(sys.argv[1]),Path(sys.argv[2]),residual={residual!r})))")
                run = subprocess.run([sys.executable,"-c",code,str(path),str(ncu)],capture_output=True,text=True,
                                     env=dict(os.environ,LD_PRELOAD=str(libs[0])),timeout=90)
                if run.returncode:
                    raise RuntimeError(run.stderr[-4000:])
                decoded[arm] = json.loads(run.stdout)
    return decoded
