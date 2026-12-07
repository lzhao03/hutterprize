"""Measure the fused SM100 MLP or causal attention (--attention) after a CPU-only build."""

from __future__ import annotations

import csv
import gzip
import json
import re
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from zipfile import ZipFile

import modal
from modal_h100_fused_visit import NCU, ROOT, SOURCE_DIR, cpu_image, gpu_image, run_command, sha256

UNITS = ("b200_mlp.cu", "b200_mlp_bench.cu", "h100_visit_reference.cu")
SOURCES = (*UNITS, "b200_mlp.cuh", "h100_visit_bench.cu", "h100_visit_compare.cuh",
           "h100_visit_reference.cuh", "h100_visit_kernels.cuh", "chained_mlp_stages.cuh",
           "gemm_stages.cuh", "stagger_stages.cuh", "flash_attn_stages.cuh", "common.cuh",
           "megakernel_types.h")
ATTENTION_UNITS = ("b200_attention.cu", "b200_attention_bench.cu", "b200_cutlass_attention.cu",
                   "h100_visit_reference.cu")
ATTENTION_SOURCES = (*ATTENTION_UNITS, "b200_attention.cuh", "b200_cutlass_lse.patch",
                     *(name for name in SOURCES if name not in (*UNITS, "b200_mlp.cuh")))
QKV_UNITS = ("b200_qkv.cu", *(name for name in ATTENTION_UNITS if name != "b200_cutlass_attention.cu"))
QKV_SOURCES = (*QKV_UNITS, "b200_qkv.cuh", *(name for name in ATTENTION_SOURCES
               if name not in (*ATTENTION_UNITS, "b200_cutlass_lse.patch")))
METRICS = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
           "smsp__warps_eligible.avg.per_cycle_active", "smsp__warps_active.avg.per_cycle_active",
           "sm__ctas_active.avg.per_cycle_active")
PANEL_METRICS = ("lts__t_bytes.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                 "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
ATTENTION_METRICS = (*METRICS, *PANEL_METRICS, "launch__registers_per_thread",
                     "launch__block_size", "launch__shared_mem_per_block_dynamic",
                     "sm__ops_path_tensor_src_bf16_dst_fp32.sum")
PROJECTION_METRICS = (
    *ATTENTION_METRICS, "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    *(f"smsp__average_warps_issue_stalled_{reason}_per_issue_active.ratio"
      for reason in ("long_scoreboard", "short_scoreboard", "wait", "mio_throttle",
                     "lg_throttle", "math_pipe_throttle", "not_selected")),
)
QKV_METRICS = (
    *PROJECTION_METRICS,
    *(f"l1tex__t_sectors_pipe_lsu_mem_global_op_{op}.sum" for op in ("ld", "st")),
    *(f"l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{op}.sum" for op in ("ld", "st")),
)
TWO_VISIT_SOURCES = ("b200_prefix_route.cuh", "b200_two_visit_schedule.cuh", "b200_two_visit_bench.cuh")
QKV_READY_SOURCES = ("b200_qkv_ready_api.cuh", "b200_qkv_ready_kernel.cuh",
                     "b200_qkv_ready_groups.cuh", "b200_qkv_ready_bench.cuh")
DONATION_SOURCES = ("b200_attention_donation_api.cuh", "b200_attention_donation.cuh",
                    "b200_qkv_donation_trace.cuh", "b200_donation_bench.cuh")
MATMUL_GAP_SOURCES = ("b200_matmul_gap_api.cuh", "b200_matmul_gap_bench.cuh",
                      "b200_matmul_gap_mlp.cuh", "b200_matmul_gap_attention.cuh")
TAIL_HELPER_SOURCES = ("b200_tail_helpers_api.cuh", "b200_tail_helpers.cuh", "b200_tail_helper_bench.cuh",
                       *MATMUL_GAP_SOURCES)
DUAL128_SOURCES = ("b200_mlp_dual128.cuh", "b200_mlp_dual_weights.cuh", "b200_mlp_dual_workers.cuh",
                   "b200_mlp_dual128_bench.cuh")
WARP16_SOURCES = ("b200_mlp_warp16.cuh", "b200_mlp_warp16_workers.cuh", "b200_mlp_warp16_bench.cuh")
WARP_SWEEP_SOURCES = ("b200_mlp_warp_sweep.cuh", "b200_mlp_sweep_workers.cuh", "b200_mlp_sweep_io.cuh",
                      "b200_mlp_warp16_bench.cuh", "b200_mlp_warp_sweep_bench.cuh")
HANDOFF16_SOURCES = ("b200_mlp_handoff16.cuh", "b200_mlp_warp16_bench.cuh")
ATTN_LAYOUT_SOURCES = ("b200_qkv_layout_tests.cuh", "b200_attention_score_layout.cuh", "b200_attn_layout_bench.cuh")
WARP_SCHEDULE_ARMS = {"mlp_warp16": ("early_refill64", "warp16_relaxed", "warp16_cap64"),
                      "attn_layouts": ("qkv_native", "qkv_split", "qkv_transposed", "qkv_v_transposed",
                                       "attention_native", "attention_layout", "attention_capacity"),
                      "mlp_handoff16": ("early_refill64", "handoff16"),
                      "mlp_warp_sweep": ("early_refill64", "threads384", "threads320_sweep", "threads288", "threads256", "threads224", "threads192")}
HANDOFF_REFILL_SOURCES = ("b200_handoff_attention.cuh", "b200_mlp_early_refill.cuh",
                          "b200_handoff_refill_bench.cuh", *MATMUL_GAP_SOURCES)
COMPACT_QUEUE_SOURCES = ("b200_compact_queue.cuh", "b200_compact_queue_api.cuh", "b200_compact_queue_bench.cuh")
LAST_HEAD_SOURCES = ("b200_last_head.cuh", "b200_last_head_api.cuh", "b200_last_head_bench.cuh")
QUEUE_GAP_SOURCES = ("b200_gap_reference.cuh", "b200_queue_gap.cuh", "b200_queue_gap_bench.cuh")
MLP_SUITE_ARMS = {
    "mlp_pipe": ("baseline", "candidate", "split_weights"),
    "mlp_loader": ("baseline", "loader", "grouped", "grouped_two"),
    "mlp_loader_compact": ("baseline", "compact", "rolling"),
    "mlp_slices": ("baseline", "slices", "interleaved"),
    "mlp_weight_rows": ("baseline", "rows128_split_down", "rows128"),
    "mlp_residual_prefetch": ("baseline", "prefetch2", "prefetch4"),
    "mlp_half_ready": ("baseline", "cap64", "rows128_split_down", "half_gated", "half_ready"),
}
HALF_READY_SOURCES = ("b200_mlp_half_trace.cuh", "b200_mlp_half_trace_launch.cuh", "b200_mlp_half_trace_bench.cuh")
app = modal.App("hutter-b200-tmem-mlp")
module_path = "/opt/h100visit/modal_b200_mlp.py"
report_image = gpu_image.add_local_file(Path(__file__).with_name("b200_warp_report.py"), "/opt/h100visit/b200_warp_report.py")


@app.function(image=cpu_image.add_local_file(Path(__file__), module_path), serialized=True,
              cpu=3, memory=8192, timeout=420, retries=0, scaledown_window=2)
def build(sources: dict[str, bytes], attention: bool = False, qkv: bool = False,
          qkv_pair: bool = False, qkv_residency: bool = False,
          qkv_prefetch: bool = False, out_prefetch: bool = False,
          attention_clc: bool = False, qk_lookahead: bool = False,
          qk_allocation: bool = False, attention_128: bool = False,
          query_tiling: bool = False, query_groups: bool = False,
          query_balance: bool = False, query_lanes: bool = False,
          attention_redesign: bool = False, attention_headroom: bool = False,
          qkv_issue_interval: bool = False, qkv_issuer: bool = False,
          overlap_work: bool = False, softmax_confirm: bool = False,
          row_owner: bool = False, out_row_owner: bool = False,
          paired_keys: bool = False, early_keys: bool = False,
          block_diagnose: bool = False, mlp_pipe: bool = False,
          mlp_loader: bool = False, mlp_issuer_trace: bool = False,
          mlp_slices: bool = False, head_handoff: bool = False,
          head_half: bool = False, global_handoff: bool = False,
          global_queue: bool = False, queue_residency: bool = False,
          queue_gap: bool = False, last_head: bool = False, last_head_control: bool = False,
          compact_queue: bool = False, two_visit_prefix: bool = False,
          mlp_weight_rows: bool = False, mlp_half_ready: bool = False,
          mlp_residual_prefetch: bool = False, mlp_batch_sweep: bool = False,
          qkv_ready_attention: bool = False, attention_donation: bool = False,
          tail_helpers: bool = False, handoff_refill: bool = False,
          mlp_dual128: bool = False, mlp_warp16: bool = False, mlp_warp_sweep: bool = False,
          mlp_handoff16: bool = False, attn_layouts: bool = False) -> tuple[bytes, dict[str, Any]]:
    from l40s_sm89_build import CUTLASS_COMMIT, _fetch_cutlass_headers

    expected = QKV_SOURCES if qkv else ATTENTION_SOURCES if attention else SOURCES
    if qkv_pair:
        expected = (*expected, "b200_qkv_pair.cu")
    if qkv_residency:
        expected = (*expected, "b200_qkv_resident.cu")
    if query_tiling:
        expected = (*expected, "b200_query_tiling.cuh")
    if query_groups:
        expected = (*expected, "b200_query_groups.cuh")
    if query_balance:
        expected = (*expected, "b200_query_compact.cuh", "b200_query_correction.cuh")
    if query_lanes:
        expected = (*expected, "b200_query_lanes.cuh")
    if early_keys:
        expected = (*expected, "b200_query_split_keys.cuh")
    if block_diagnose:
        expected = (*expected, "b200_block_diagnose.cuh", "b200_mlp.cu", "b200_mlp.cuh")
    if mlp_pipe:
        expected = (*expected, "b200_mlp_pipe.cuh", "b200_mlp_pipe_bench.cuh")
    if mlp_loader:
        expected = (*expected, "b200_mlp_group.cuh")
    if mlp_issuer_trace:
        expected = (*expected, "b200_mlp_issuer_trace.cuh", "b200_mlp_trace_bench.cuh")
    if mlp_slices:
        expected = (*expected, "b200_mlp_slices.cuh")
    if mlp_weight_rows:
        expected = (*expected, "b200_mlp_weight_rows.cuh")
    if mlp_residual_prefetch:
        expected = (*expected, "b200_mlp_residual_prefetch.cuh")
    if mlp_batch_sweep:
        expected = (*expected, "b200_mlp_batch_bench.cuh")
    if qkv_ready_attention:
        expected = (*expected, *QKV_READY_SOURCES)
    if attention_donation:
        expected = (*expected, *DONATION_SOURCES)
    if tail_helpers:
        expected = (*expected, *TAIL_HELPER_SOURCES)
    if handoff_refill:
        expected = (*expected, *HANDOFF_REFILL_SOURCES)
    if mlp_dual128:
        expected = (*expected, *DUAL128_SOURCES)
    if mlp_warp16:
        expected = (*expected, *WARP16_SOURCES)
    if mlp_warp_sweep:
        expected = (*expected, *WARP_SWEEP_SOURCES)
    if mlp_handoff16:
        expected = (*expected, *HANDOFF16_SOURCES)
    if attn_layouts:
        expected = (*expected, *ATTN_LAYOUT_SOURCES)
    if mlp_half_ready:
        expected = (*expected, *HALF_READY_SOURCES)
    if head_handoff:
        expected = (*expected, "b200_head_projection.cuh", "b200_head_handoff_bench.cuh")
    if head_half:
        expected = (*expected, "b200_head_half_projection.cuh")
    if global_handoff:
        expected = (*expected, "b200_global_handoff.cuh", "b200_global_all_workers.cuh")
    if global_queue:
        expected = (*expected, "b200_global_queue.cuh")
    if queue_residency:
        expected = (*expected, "b200_residency_probe.cuh", "b200_residency_report.cuh")
    if last_head:
        expected = (*expected, *LAST_HEAD_SOURCES)
    if two_visit_prefix:
        expected = (*expected, *TWO_VISIT_SOURCES)
    if compact_queue:
        expected = (*expected, *COMPACT_QUEUE_SOURCES)
    if queue_gap:
        expected = (*expected, *QUEUE_GAP_SOURCES)
    if attention_headroom:
        expected = (*expected, "b200_projection_ceiling.cuh")
    if qkv_issue_interval:
        expected = (*expected, "b200_qkv_issue_bench.cuh")
    if qkv_issuer:
        expected = (*expected, "b200_qkv_issuer_bench.cuh")
    if row_owner:
        expected = (*expected, "b200_qkv_row_owner.cu", "b200_qkv_row_owner.cuh", "b200_row_owner_bench.cuh")
    if out_row_owner:
        expected = (*expected, "b200_out_row_owner.cu", "b200_out_row_owner.cuh", "b200_out_row_core.cuh")
    if overlap_work:
        expected = (*expected, "b200_overlap_work_bench.cuh")
        if not softmax_confirm:
            expected = (*expected, "b200_qkv_overlap.patch")
    if set(sources) != set(expected):
        raise ValueError("Source manifest mismatch")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, data in sources.items():
            (folder / name).write_bytes(data)
        experimental_sources = {}
        if overlap_work and not softmax_confirm:
            # Even disabled template options changed register allocation in the winning QKV kernel.
            # Apply the experimental worker and row schedules only for the factorial benchmark.
            subprocess.run(["patch", "-p1", "-i", "b200_qkv_overlap.patch"], cwd=folder, check=True)
            experimental_sources = {name: sha256((folder / name).read_bytes())
                                    for name in ("b200_qkv_resident.cu", "b200_qkv.cuh", "gemm_stages.cuh")}
        include = _fetch_cutlass_headers(folder)
        units = QKV_UNITS if qkv else ATTENTION_UNITS if attention else UNITS
        extra = ["-DHUTTER_B200_QKV_REWRITE"] if qkv else []
        if qkv_pair:
            extra.append("-DHUTTER_B200_QKV_PAIR")
        if qkv_residency:
            extra.append("-DHUTTER_B200_QKV_RESIDENCY")
        if qkv_prefetch:
            extra.append("-DHUTTER_B200_QKV_PREFETCH")
        if out_prefetch:
            extra.append("-DHUTTER_B200_RESIDUAL_PREFETCH")
        if attention_clc:
            extra.append("-DHUTTER_B200_ATTN_CLC")
        if qk_lookahead:
            extra.append("-DHUTTER_B200_QK_LOOKAHEAD")
        if attention_128:
            extra.append("-DHUTTER_B200_ATTN_128")
        if query_tiling:
            extra.append("-DHUTTER_B200_QUERY_TILING")
        if query_groups:
            extra.append("-DHUTTER_B200_QUERY_GROUPS")
        if query_balance:
            extra.append("-DHUTTER_B200_QUERY_COMPACT")
        if query_lanes:
            extra.append("-DHUTTER_B200_QUERY_LANES")
        if attention_redesign:
            extra.append("-DHUTTER_B200_ATTENTION_REDESIGN")
        if attention_headroom:
            extra.append("-DHUTTER_B200_ATTENTION_HEADROOM")
        if qkv_issue_interval:
            extra.append("-DHUTTER_B200_QKV_ISSUE_INTERVAL")
        if qkv_issuer:
            extra.append("-DHUTTER_B200_QKV_ISSUER")
        if overlap_work:
            extra.append("-DHUTTER_B200_OVERLAP_WORK")
        if softmax_confirm:
            extra.append("-DHUTTER_B200_SOFTMAX_CONFIRM")
        if row_owner:
            extra.append("-DHUTTER_B200_ROW_OWNER")
            units = (*units, "b200_qkv_row_owner.cu")
        if out_row_owner:
            extra.append("-DHUTTER_B200_OUT_ROW_OWNER")
            units = (*units, "b200_out_row_owner.cu")
        if paired_keys:
            extra.append("-DHUTTER_B200_PAIRED_KEYS")
        if early_keys:
            extra.append("-DHUTTER_B200_EARLY_KEYS")
        if block_diagnose:
            extra.append("-DHUTTER_B200_BLOCK_DIAGNOSE")
            units = (*units, "b200_mlp.cu")
        if mlp_pipe:
            extra.append("-DHUTTER_B200_MLP_PIPE")
        if mlp_loader:
            extra.append("-DHUTTER_B200_MLP_LOADER")
        if mlp_issuer_trace:
            extra.append("-DHUTTER_B200_MLP_TRACE")
        if mlp_slices:
            extra.append("-DHUTTER_B200_MLP_SLICES")
        if mlp_weight_rows:
            extra.append("-DHUTTER_B200_MLP_WEIGHT_ROWS")
        if mlp_residual_prefetch:
            extra.append("-DHUTTER_B200_MLP_RESIDUAL_PREFETCH")
        if mlp_batch_sweep:
            extra.append("-DHUTTER_B200_MLP_BATCH_SWEEP")
        if qkv_ready_attention:
            extra.append("-DHUTTER_B200_QKV_READY_ATTENTION")
        if attention_donation:
            extra.append("-DHUTTER_B200_ATTENTION_DONATION")
        if tail_helpers:
            extra.append("-DB200_TAIL_HELPER_BENCH")
        if mlp_dual128:
            extra.append("-DHUTTER_B200_MLP_DUAL128")
        if mlp_warp16:
            extra.append("-DHUTTER_B200_MLP_WARP16")
        if mlp_warp_sweep:
            extra.append("-DHUTTER_B200_MLP_WARP_SWEEP")
        if mlp_handoff16:
            extra.append("-DHUTTER_B200_MLP_HANDOFF16")
        if attn_layouts:
            extra.append("-DHUTTER_B200_ATTN_LAYOUTS")
        if handoff_refill:
            extra.append("-DHUTTER_B200_HANDOFF_REFILL")
        if tail_helpers or handoff_refill:
            extra.append("-DHUTTER_B200_MATMUL_GAPS")
        if mlp_half_ready:
            extra.append("-DHUTTER_B200_MLP_HALF_READY")
        if head_handoff:
            extra.append("-DHUTTER_B200_HEAD_HANDOFF")
        if head_half:
            extra.append("-DHUTTER_B200_HEAD_HALF")
        if global_handoff:
            extra.append("-DHUTTER_B200_GLOBAL_HANDOFF")
        if global_queue:
            extra.append("-DHUTTER_B200_GLOBAL_QUEUE")
        if queue_residency:
            extra.append("-DHUTTER_B200_QUEUE_RESIDENCY")
        if last_head:
            extra.append("-DHUTTER_B200_LAST_HEAD")
        if last_head_control:
            extra.append("-DHUTTER_B200_LAST_HEAD_CONTROL")
        if two_visit_prefix:
            extra.append("-DHUTTER_B200_PREFIX_VISITS")
        if compact_queue:
            extra.append("-DHUTTER_B200_COMPACT_QUEUE")
        if queue_gap:
            extra.append("-DHUTTER_B200_QUEUE_GAP")
        if attention and not qkv:
            example = include.parent / "examples/77_blackwell_fmha"
            prefixes = (str(example.relative_to(folder)) + "/",
                        str((include.parent / "tools/util/include").relative_to(folder)) + "/")
            with tarfile.open(folder / "cutlass.tar.gz", "r:gz") as archive:
                members = (m for m in archive if m.isfile() and m.name.startswith(prefixes))
                archive.extractall(folder, members=members, filter="data")
            subprocess.run(["patch", "-p1", "-i", str(folder / "b200_cutlass_lse.patch")],
                           cwd=example, check=True)
            extra = ["-DHUTTER_B200_PUBLIC_ATTENTION", f"-I{example}",
                     f"-I{include.parent / 'tools/util/include'}"]
        flags = ["nvcc", "-O3", "--std=c++17", "-arch=sm_100a", "--expt-relaxed-constexpr",
                 "--extended-lambda", "-lineinfo", "-Xptxas=-v", "--keep", "-DHUTTER_L40S_CUTLASS",
                 f"-I{include}", *extra, *units, "-L/usr/local/cuda/lib64/stubs", "-lcuda", "-lcublas",
                 "-o", "mlp"]
        compile_timeout = 260 if head_handoff else 210 if mlp_slices else 180
        if queue_residency or last_head or two_visit_prefix or qkv_ready_attention or attention_donation or tail_helpers or handoff_refill:
            compile_timeout = 350
        result = subprocess.run(flags, cwd=folder, capture_output=True, text=True, timeout=compile_timeout)
        if result.returncode:
            log = result.stdout + result.stderr
            errors = [line for line in log.splitlines() if re.search(r"\berror\b|\bfatal\b", line, re.IGNORECASE)]
            raise RuntimeError("\n".join(errors[:25]) + "\n" + log[-12000:])
        binary = (folder / "mlp").read_bytes()
        ptx = "\n".join(p.read_text() for p in folder.glob("*.ptx"))
        if "tcgen05.mma" not in ptx:
            subprocess.run([*flags[:flags.index(units[0])], "-ptx", units[0], "-o", "native.ptx"],
                           cwd=folder, check=True, timeout=45)
            ptx = (folder / "native.ptx").read_text()
        native = {op: len(re.findall(r"\b" + re.escape("tcgen05." + op) + r"\.", ptx))
                  for op in ("alloc", "mma", "ld", "st", "commit", "dealloc")}
        native["mma_with_tmem_a"] = len(re.findall(r"tcgen05\.mma\.cta_group::1\.kind::f16\s+"
                                                  r"\[[^\]]+\]\s*,\s*\[", ptx))
        if not all(native.values()):
            raise ValueError(f"Missing native SM100 instructions in PTX: {native}")
        if attention_clc:
            for op in ("clusterlaunchcontrol.try_cancel", "clusterlaunchcontrol.query_cancel"):
                native[op] = ptx.count(op)
                if not native[op]:
                    raise ValueError(f"Missing {op} in the CLC build")
        if qkv:
            projection = "\n".join(path.read_text() for path in folder.glob("b200_qkv*.ptx"))
            if not projection:
                subprocess.run([*flags[:flags.index(units[0])], "-ptx", "b200_qkv.cu", "-o", "projection.ptx"],
                               cwd=folder, check=True, timeout=45)
                projection = (folder / "projection.ptx").read_text()
            for op in ("cp.async.bulk.tensor", "tcgen05.mma", "tcgen05.ld", "tcgen05.commit"):
                if op not in projection:
                    raise ValueError(f"Missing {op} in the QKV rewrite")
            if qkv_pair:
                native["qkv_2sm_mma"] = projection.count("tcgen05.mma.cta_group::2.kind::f16")
                if not native["qkv_2sm_mma"] or "tcgen05.commit.cta_group::2" not in projection:
                    raise ValueError("Missing two-CTA QKV matrix instructions or commit")
        codegen: dict[str, list[str]] = {}
        serial_sass: dict[str, list[str]] = {}
        codegen_key = "ln_sass"
        if qk_lookahead:
            codegen_key = "attention_sass"
            symbols = re.findall(r"Compiling entry function '([^']+)'", result.stderr)
            cubin = next(folder.glob("b200_attention.*.cubin"), folder / "mlp")
            for symbol in set(symbols):
                serial = ("128" if "b200_causal_attentionILb1ELb0EE" in symbol else
                          "256" if "b200_causal_attention_padded" in symbol else "")
                if not ((qk_allocation and serial) or ("b200_causal_attentionI" in symbol and "ELb1E" in symbol)):
                    continue
                sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", symbol, str(cubin)],
                                               cwd=folder, text=True)
                if qk_allocation and serial:
                    serial_sass[serial] = re.findall(r"^\s*/\*[0-9a-f]+\*/\s+([^\n;]+;)", sass, re.MULTILINE)
                codegen[symbol] = [line.split("/* 0x")[0].strip() for line in sass.splitlines()
                                   if any(op in line for op in ("UTCHMMA", "UTCBAR", "MUFU.EX2", "BAR.SYNC"))]
        elif out_prefetch and not attention_128:
            codegen_key = "out_sass"
            symbols = re.findall(r"Compiling entry function '([^']+)'", result.stderr)
            cubin = next(folder.glob("h100_visit_reference*.cubin"), folder / "mlp")
            for symbol in sorted(set(s for s in symbols if "reference_out" in s or
                                     ("prefetch" in s and "out" in s))):
                sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", symbol, str(cubin)],
                                               cwd=folder, text=True)
                ops = [line.split("/* 0x")[0].strip() for line in sass.splitlines()
                       if re.match(r"\s*/\*[0-9a-f]+\*/", line)]
                first_load = next((i for i, op in enumerate(ops) if "LDG.E.64.STRONG" in op), None)
                if first_load is not None:
                    codegen[symbol] = ops[first_load:first_load + 450]
        elif qkv_prefetch and not attention_128:
            symbols = re.findall(r"Compiling entry function '([^']+)'", result.stderr)
            for symbol in set(s for s in symbols if "b200_qkv_resident_projection" in s):
                sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", symbol, "mlp"],
                                               cwd=folder, text=True)
                # Keep the LayerNorm loop and omit the large projection epilogue.
                ops = [line.split("/* 0x")[0].strip() for line in sass.splitlines()
                       if re.match(r"\s*/\*[0-9a-f]+\*/", line)]
                arm = "prefetch" if "ILb1E" in symbol else "control"
                codegen[arm] = ops[:next((i for i, op in enumerate(ops) if "UTCMMA" in op), 1200)]
        allocation_check: dict[str, Any] = {}
        if qk_allocation:
            original, padded = (serial_sass[size] for size in ("128", "256"))
            if not original or not padded:
                raise ValueError("Empty serial attention disassembly")
            differences = [(i, a, b) for i, (a, b) in enumerate(zip(original, padded)) if a != b]
            allocation_check = {"serial_sass": {"instructions": [len(original), len(padded)],
                                "changed": len(differences) + abs(len(original) - len(padded)),
                                "first_differences": differences[:8]}}
        redesign_codegen: dict[str, Any] = {}
        if attention_redesign:
            symbols = re.findall(r"Compiling entry function '([^']+)'", result.stderr)
            for symbol in sorted(set(symbols)):
                if not any(name in symbol for name in ("b200_four_lanes", "b200_qkv_resident_projection", "b200_qkv_shared_ln")):
                    continue
                source_unit = "b200_attention" if "b200_four_lanes" in symbol else "b200_qkv"
                cubin = next(folder.glob(f"{source_unit}.*.cubin"), folder / "mlp")
                sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", symbol, str(cubin)],
                                               cwd=folder, text=True)
                ops = re.findall(r"/\*[0-9a-fA-F]+\*/\s+(?:@[!\w]+\s+)?([A-Z][A-Za-z0-9_.]+)", sass)
                if not ops:
                    raise ValueError(f"Empty disassembly for {symbol}")
                redesign_codegen[symbol] = {"instructions": len(ops), **{op: ops.count(op) for op in
                                            ("MUFU.RCP", "MUFU.EX2", "FSEL", "FFMA", "FFMA.RM", "FFMA.SAT")}}
                if attention_headroom:
                    for family in ("F2F", "F2FP", "PRMT", "LDTM", "STTM"):
                        redesign_codegen[symbol][family] = sum(op.split(".")[0] == family for op in ops)
                if ((paired_keys or early_keys) and any(name in symbol for name in
                        ("b200_four_lanes_overlap", "b200_four_lanes_paired_keys", "b200_four_lanes_split_keys"))):
                    properties = re.search(r"Function properties for " + re.escape(symbol) + r"\n([^\n]+)\n([^\n]+)",
                                           result.stderr)
                    if properties:
                        redesign_codegen[symbol]["resources"] = [line.strip() for line in properties.groups()]
                if overlap_work and ("b200_four_lanes_overlap" in symbol or "b200_four_lanes_packedILb1" in symbol):
                    instructions = [line.split("/* 0x")[0].strip() for line in sass.splitlines()
                                    if re.match(r"\s*/\*[0-9a-fA-F]+\*/", line)]
                    redesign_codegen[symbol]["schedule_instructions"] = instructions
                if qkv_issue_interval and "b200_qkv_resident_projection" in symbol:
                    properties = re.search(r"Function properties for " + re.escape(symbol) + r"\n([^\n]+)\n([^\n]+)",
                                           result.stderr)
                    if properties:
                        redesign_codegen[symbol]["resources"] = [line.strip() for line in properties.groups()]
                    instructions = [line.split("/* 0x")[0].strip() for line in sass.splitlines()
                                    if re.match(r"\s*/\*[0-9a-fA-F]+\*/", line)]
                    clock_sites = [i for i, line in enumerate(instructions)
                                   if "SR_CLOCK" in line or "SR_GLOBALTIMER" in line]
                    if clock_sites:
                        redesign_codegen[symbol]["timer_sites"] = [instructions[max(0, i-2):i+3] for i in clock_sites]
        queue_codegen = {}
        if global_queue:
            properties = re.findall(r"Function properties for (\S+)\n\s*([^\n]+)\nptxas info\s*: ([^\n]+)",
                                    result.stderr)
            queue_codegen = {symbol: [frame, resources] for symbol, frame, resources in properties
                             if any(name in symbol for name in ("b200_queue_", "b200_global_all_workers", "b200_last_head", "b200_compact_queue"))}
        residual_codegen = {}
        if mlp_residual_prefetch:
            for symbol, frame, resources in re.findall(
                    r"Function properties for (\S+)\n\s*([^\n]+)\nptxas info\s*: ([^\n]+)", result.stderr):
                if (mlp_warp16 or mlp_warp_sweep or mlp_handoff16) and any(
                        name in symbol for name in ("warp16_mlp", "sweep_mlp", "early_refill_mlp", "handoff16_mlp")):
                    residual_codegen[symbol] = {"frame_and_spills": frame.strip(), "resources": resources.strip()}
                for mode, arm in (("1", "baseline"), ("n2", "prefetch2"), ("n4", "prefetch4")):
                    if f"loader_fusedILi2ELi0ELi{mode}EE" in symbol:
                        residual_codegen[arm] = {"symbol": symbol, "frame_and_spills": frame.strip(),
                                                 "resources": resources.strip()}
        return binary, dict(sha256=sha256(binary), sources={k: sha256(v) for k, v in sources.items()},
                            **({"experimental_sources": experimental_sources} if experimental_sources else {}),
                            nvcc=subprocess.check_output(["nvcc", "--version"], text=True).strip(),
                            flags=flags, cutlass_commit=CUTLASS_COMMIT, native_ptx=native,
                            ptxas=result.stderr[-22000:],
                            **({"queue_codegen": queue_codegen} if global_queue else {}),
                            **({"residual_codegen": residual_codegen} if mlp_residual_prefetch else {}),
                            **({codegen_key: codegen} if qkv_prefetch else {}), **allocation_check,
                            **({"redesign_sass": redesign_codegen} if attention_redesign else {}))


def queue_sector_metrics() -> tuple[str, ...]:
    candidates = (
        *(f"lts__t_sectors_op_{op}" for op in ("read", "write", "atom", "red")),
        *(f"lts__t_sectors_op_read_lookup_{lookup}" for lookup in ("hit", "miss")),
        *(f"l1tex__t_sectors_pipe_lsu_mem_global_op_{op}" for op in ("ld", "st", "atom", "red")),
    )
    query = subprocess.run([NCU, "--query-metrics", "--query-metrics-mode", "base"],
                           capture_output=True, text=True, timeout=15, check=False)
    supported = set(re.findall(r"\b(?:lts|l1tex)__\w+", query.stdout))
    return tuple(f"{name}.sum" for name in candidates if name in supported)


def profile(exe: Path, variant: str | None, metrics: tuple[str, ...] = METRICS,
            cache_control: str = "none", sublayer: bool = False, qkv: bool = False,
            first_only: bool = False, full_block: bool = False, mlp_mode: str = "") -> dict[str, Any]:
    if mlp_mode:
        flag = "--profile-" + mlp_mode.replace("_", "-")
    elif full_block:
        flag = "--profile-block-diagnose"
    elif sublayer and qkv:
        flag = "--profile-qkv-sublayer"
    elif sublayer:
        flag = "--profile-cached-sublayer" if variant is None else "--profile-sublayer"
    else:
        flag = "--profile-qkv" if qkv else "--profile"
    path = exe.parent / f"{variant}-{cache_control}{flag}.csv"
    result = run_command([NCU, "--profile-from-start", "off", "--replay-mode", "application" if sublayer or qkv or full_block or mlp_mode else "kernel",
                          "--cache-control", cache_control, "--clock-control", "none", "--csv",
                          "--page", "raw", "--print-units", "base", "--metrics", ",".join(metrics),
                          "--log-file", str(path), *(["--launch-count", "1"] if first_only else []),
                          str(exe), flag, *([variant] if variant is not None else [])], 45 if full_block or mlp_mode else 23)
    if "error" in result or not path.exists():
        return dict(error=result, detail=path.read_text()[-1200:] if path.exists() else "")
    with path.open() as src:
        rows = csv.reader(src)
        fields = next((row for row in rows if row[:1] == ["ID"]), [])
        data = [dict(zip(fields, row, strict=True)) for row in rows if len(row) == len(fields)]
    kernels = [r for r in data if r.get("ID", "").isdigit()]
    if mlp_mode in ("queue_residency", "queue_gap") and variant != "baseline":
        # The ordinary launch has an external scratch reset. Inspect the queue
        # kernel for residency; CUDA-event timings include the complete graph.
        kernels = [row for row in kernels if "b200_queue_" in row.get("Kernel Name", "")]
    if mlp_mode == "last_head" and variant in ("compact_direct", "compact_publish_only"):
        kernels = [row for row in kernels if "b200_last_head" in row.get("Kernel Name", "")]
    if mlp_mode == "compact_queue" and variant != "baseline":
        symbol = "b200_last_head_direct" if variant == "compact_direct" else "b200_compact_queue"
        kernels = [row for row in kernels if symbol in row.get("Kernel Name", "")]
    head_pair = mlp_mode in ("head_handoff", "head_half", "global_handoff", "global_queue", "queue_residency",
                             "queue_gap", "last_head", "compact_queue")
    expected_kernels = 4 if full_block or mlp_mode == "mlp_dual128" else 3 if sublayer and not first_only else 1
    if mlp_mode in WARP_SCHEDULE_ARMS:
        expected_kernels = len(WARP_SCHEDULE_ARMS[mlp_mode])
    if head_pair and variant in ("baseline", "cluster_control", "queued_stages"):
        expected_kernels = 2
    if len(kernels) != expected_kernels:
        return dict(error="Unexpected profiled kernel count", detail=path.read_text()[-1200:])
    if head_pair or full_block or mlp_mode in ("mlp_dual128", *WARP_SCHEDULE_ARMS) or (sublayer and not first_only):
        return {"stages": [{k: row.get(k) for k in ("Kernel Name", *metrics)} for row in kernels]}
    return {k: kernels[0].get(k) for k in ("Kernel Name", *metrics)}


@app.function(image=report_image.add_local_file(Path(__file__), module_path), serialized=True,
              gpu="B200", cpu=2, memory=4096, timeout=150, retries=0,
              max_containers=1, scaledown_window=2)
def measure(binary: bytes, digest: str, mode: str = "original") -> dict[str, Any]:
    start = perf_counter()
    if mode not in ("original", "iterate", "wide", "attention", "projection_stalls", "qkv_rewrite",
                    "qkv_counters", "qkv_layout", "qkv_phases", "qkv_rope", "qkv_epilogue", "qkv_pair",
                    "qkv_pair_counters", "qkv_residency", "qkv_prefetch", "out_prefetch", "attention_clc",
                    "sublayer_traffic", "qk_lookahead", "qk_pingpong", "qk_allocation", "attention_128",
                    "query_tiling_control", "query_tiling_softmax", "query_tiling_split", "query_groups",
                    "query_balance_control", "query_balance_fixed", "query_balance_ready",
                    "query_lanes_control", "query_lanes_fixed", "query_lanes_ready", "query_lanes_compact",
                    "query_lanes_correction", "attention_redesign", "attention_headroom", "qkv_issue_interval",
                    "qkv_issuer", "overlap_work", "overlap_softmax_confirm", "row_owner", "out_row_owner", "paired_keys",
                    "early_keys", "block_diagnose", "mlp_issuer_trace", "head_handoff", "head_half", "global_handoff", "global_queue",
                    "queue_residency", "queue_gap", "last_head", "last_head_control", "compact_queue", "two_visit_prefix",
                    "mlp_batch_sweep", "mlp_batch32_rows", "qkv_ready_attention", "attention_donation", "tail_helpers", "tail_finishers", "handoff_refill", "handoff_winner", "mlp_dual128", *WARP_SCHEDULE_ARMS, *MLP_SUITE_ARMS):
        raise ValueError(f"Unknown benchmark mode {mode}")
    if sha256(binary) != digest:
        raise ValueError("Binary digest mismatch")
    smi = ["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"]
    gpu = subprocess.check_output(smi, text=True).strip()
    if "B200" not in gpu:
        raise ValueError(gpu)
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "mlp"
        exe.write_bytes(binary)
        exe.chmod(0o700)
        args = [] if mode in ("original", "attention") else [f"--{mode.replace('_', '-')}"]
        if mode == "handoff_winner":
            args = ["--time-handoff-winner"]
        if mode == "projection_stalls":
            args = ["--sublayer", "tmem"]
        if mode == "qkv_counters":
            args = ["--qkv-rewrite"]
        if mode == "qkv_pair_counters":
            args = ["--qkv-pair"]
        if mode == "sublayer_traffic":
            args = ["--attention-clc"]
        redesign = mode in ("attention_redesign", "attention_headroom")
        trace_path = exe.parent / "issue-intervals.bin"
        if mode == "qkv_issue_interval":
            args.append(str(trace_path))
        detailed_mode = redesign or mode in (
            "qkv_issue_interval", "qkv_issuer", "overlap_work", "overlap_softmax_confirm", "row_owner",
            "out_row_owner", "paired_keys", "early_keys", "block_diagnose", "mlp_issuer_trace", "head_handoff",
            "head_half", "global_handoff", "global_queue", "queue_residency", "queue_gap", "last_head",
            "last_head_control", "compact_queue", *MLP_SUITE_ARMS,
        )
        timeout, log_limit = 35, 250000 if detailed_mode else 20000
        if mode in ("two_visit_prefix", "mlp_half_ready", "mlp_batch_sweep", "mlp_batch32_rows", "qkv_ready_attention",
                    "attention_donation", "tail_helpers", "tail_finishers", "handoff_refill", "handoff_winner", "mlp_dual128", *WARP_SCHEDULE_ARMS):
            timeout, log_limit = 65, 1_000_000
        run = run_command([str(exe), *args], timeout, log_limit=log_limit)
        line = next((s[7:] for s in run["log"].splitlines() if s.startswith("RESULT ")), None)
        try:
            record = json.loads(line) if line else {}
        except json.JSONDecodeError as exc:
            if mode not in ("queue_residency", "queue_gap", "last_head", "last_head_control", "compact_queue",
                            "two_visit_prefix", "mlp_weight_rows", "mlp_half_ready", "mlp_residual_prefetch",
                            "qkv_ready_attention", "attention_donation", "tail_helpers", "tail_finishers", "handoff_refill", "handoff_winner", "mlp_dual128", *WARP_SCHEDULE_ARMS):
                raise
            record = {}
            run["error"] = f"Benchmark output could not be parsed: {exc}"
        matmul_gaps = {}
        if mode == "tail_helpers":
            probe = run_command([str(exe), "--matmul-gaps"], 50, log_limit=1_000_000)
            payload = next((s[7:] for s in probe["log"].splitlines() if s.startswith("RESULT ")), None)
            if payload:
                matmul_gaps = json.loads(payload)
            if probe.get("error") or not matmul_gaps.get("outputs_pass"):
                run["error"] = probe.get("error") or "Matmul gap probe failed validation"
                run["log"] += "\n" + probe["log"][-1800:]
        pv_slices = {}
        if mode == "mlp_slices":
            mlp_arm = "baseline"
            if record.get("outputs_pass"):
                first, repeat = record["timing"], record["confirmation_timing"]
                winners = [arm for arm in MLP_SUITE_ARMS[mode]
                           if first[arm]["median_ms"] < first["baseline"]["median_ms"]
                           and repeat[arm]["median_ms"] < repeat["baseline"]["median_ms"]]
                if winners:
                    mlp_arm = min(winners, key=lambda arm: repeat[arm]["median_ms"])
            pv_run = run_command([str(exe), "--attention-pv-slices", mlp_arm], 35, log_limit=250000)
            pv_line = next((s[7:] for s in pv_run["log"].splitlines() if s.startswith("RESULT ")), None)
            pv_slices = json.loads(pv_line) if pv_line and not pv_run.get("error") else pv_run
        trace_data = {}
        if mode == "qkv_issue_interval" and trace_path.is_file():
            raw = trace_path.read_bytes()
            trace_data = {"trace_gzip": gzip.compress(raw, compresslevel=1, mtime=0), "trace_sha256": sha256(raw)}
        counters, cold, layer = {}, {}, {}
        phases = {}
        qkv_lookahead = {}
        if mode == "handoff_winner" and record.get("outputs_pass"):
            from b200_warp_report import collect_warp_report

            trace_data["pc_reports"] = {"winner": collect_warp_report(exe, Path(NCU), ["--profile-handoff-winner"], 4)}
        elif mode in WARP_SCHEDULE_ARMS and record.get("outputs_pass"):
            arms = WARP_SCHEDULE_ARMS[mode]
            metrics = (*ATTENTION_METRICS, "sm__ctas_active.max.per_cycle_active",
                       "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")
            report = profile(exe, None, metrics, mlp_mode=mode)
            counters = dict(zip(arms, report["stages"], strict=True)) if "stages" in report else report
        elif mode == "mlp_dual128" and record.get("outputs_pass"):
            arms = ("early_refill64", "rows128", "dual128_fixed", "dual128_ready")
            report = profile(exe, None, ATTENTION_METRICS, mlp_mode=mode)
            counters = dict(zip(arms, report["stages"], strict=True)) if "stages" in report else report
        elif mode in ("last_head_control", "two_visit_prefix", "mlp_batch_sweep", "mlp_batch32_rows", "qkv_ready_attention",
                    "attention_donation", "tail_helpers", "tail_finishers", "handoff_refill", "mlp_dual128", *WARP_SCHEDULE_ARMS):
            pass  # The executable measures these graphs, including the optional device-side trace.
        elif mode in ("last_head", "compact_queue") and record.get("outputs_pass"):
            metrics = (*PROJECTION_METRICS, "launch__grid_size", "launch__registers_per_thread_allocated",
                       "launch__shared_mem_per_block_allocated", "launch__shared_mem_config_size",
                       "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem",
                       "sm__ctas_active.max.per_cycle_active", *queue_sector_metrics())
            arms = ("baseline", "wide_direct", "compact_direct", "compact_publish_only") if mode == "last_head" else (
                "baseline", "batch_gate", "ready_queue", "retire_empty", "indexed_ready")
            counters = {arm: profile(exe, arm, metrics, mlp_mode=mode) for arm in arms}
        elif mode == "queue_gap" and record.get("outputs_pass"):
            metrics = (*PROJECTION_METRICS, "smsp__inst_executed.sum", *queue_sector_metrics())
            counters = {arm: profile(exe, arm, metrics, mlp_mode=mode)
                        for arm in ("baseline", "ordinary_296", "queued_stages")}
        elif mode in ("head_half", "global_handoff", "global_queue", "queue_residency"):
            metrics = PROJECTION_METRICS
            if mode in ("global_queue", "queue_residency"):
                metrics += ("launch__grid_size", "launch__registers_per_thread_allocated", "launch__shared_mem_config_size",
                            "launch__shared_mem_per_block_allocated", "launch__occupancy_limit_registers",
                            "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_barriers",
                            "launch__occupancy_limit_warps", "launch__occupancy_limit_blocks",
                            "launch__barrier_count", "smsp__inst_executed.sum")
            if mode == "queue_residency":
                metrics += ("sm__ctas_active.max.per_cycle_active",)
            counters = {arm: profile(exe, arm, metrics, mlp_mode=mode)
                        for arm, checks in record.get("checks", {}).items() if checks.get("all_pass")}
        elif mode == "head_handoff":
            pair = "baseline"
            if record.get("outputs_pass"):
                first, repeat = record["timing"], record["confirmation_timing"]
                winners = [arm for arm in ("fused", "lookahead")
                           if first[arm]["median_ms"] < first["baseline"]["median_ms"]
                           and repeat[arm]["median_ms"] < repeat["baseline"]["median_ms"]]
                if winners:
                    pair = min(winners, key=lambda arm: repeat[arm]["median_ms"])
            trial = run_command([str(exe), "--qkv-head-lookahead", pair], 35, log_limit=250000)
            line = next((s[7:] for s in trial["log"].splitlines() if s.startswith("RESULT ")), None)
            qkv_lookahead = json.loads(line) if line and not trial.get("error") else trial
            metrics = (*METRICS, *PANEL_METRICS, "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
                       "smsp__issue_active.avg.pct_of_peak_sustained_active", "smsp__inst_executed.sum",
                       "launch__registers_per_thread", "launch__shared_mem_per_block_dynamic")
            counters = {arm: profile(exe, arm, metrics, mlp_mode=mode) for arm in ("baseline", "fused", "lookahead")
                        if record.get("checks", {}).get(arm, {}).get("all_pass")}
            if qkv_lookahead.get("outputs_pass"):
                fastest = min(("early", "loader"), key=lambda arm: qkv_lookahead["qkv_timing"][arm]["median_ms"])
                qkv_lookahead["counters"] = {arm: profile(exe, arm, metrics, mlp_mode="qkv_head_lookahead")
                                             for arm in ("baseline", fastest)}
        elif mode == "mlp_residual_prefetch":
            from b200_warp_report import collect_warp_report

            reports = {}
            for arm in MLP_SUITE_ARMS[mode]:
                if record.get("checks", {}).get(arm, {}).get("all_pass"):
                    try:
                        reports[arm] = collect_warp_report(exe, Path(NCU), ["--profile-mlp-residual-prefetch", arm], 1)
                    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                        counters[arm] = {"error": str(exc)}
            trace_data["pc_reports"] = reports
        elif mode in MLP_SUITE_ARMS:
            metrics = (*METRICS, *PANEL_METRICS, "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
                       "smsp__issue_active.avg.pct_of_peak_sustained_active")
            if mode != "mlp_pipe":
                metrics += ("smsp__inst_executed.sum", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
                            "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio")
            if mode in ("mlp_weight_rows", "mlp_half_ready"):
                metrics += ("launch__grid_size", "launch__waves_per_multiprocessor", "launch__registers_per_thread",
                            "launch__shared_mem_per_block_dynamic")
            if mode == "mlp_half_ready":
                metrics += ("sm__ctas_active.max.per_cycle_active", "launch__shared_mem_config_size")
            counters = {arm: profile(exe, arm, metrics, mlp_mode=mode) for arm in MLP_SUITE_ARMS[mode]
                        if record.get("checks", {}).get(arm, {}).get("all_pass")}
            if mode == "mlp_slices" and pv_slices.get("outputs_pass"):
                pv_slices["counters"] = {arm: profile(exe, arm, metrics, mlp_mode="pv_slices")
                                         for arm in ("baseline", "streamed")}
        elif mode == "block_diagnose":
            if record.get("baseline_pass"):
                counters["block"] = profile(exe, None, QKV_METRICS, full_block=True)
        elif redesign and record.get("outputs_pass"):
            metrics = (*METRICS, *PANEL_METRICS, "smsp__issue_active.avg.pct_of_peak_sustained_active",
                       "launch__registers_per_thread_allocated")
            if mode == "attention_headroom":
                attention_times = record["attention_timing"]
                fastest_attention = min(("lanes_packed", "lanes_packed_wide"),
                                        key=lambda arm: attention_times[arm]["median_ms"])
                arms = ("lanes_combined", fastest_attention, "lanes_shared_ln")
            else:
                timing = record["timing"]
                fastest = min((arm for arm in timing if arm != "query_lanes"), key=lambda arm: timing[arm]["median_ms"])
                arms = ("query_lanes", fastest)
            counters = {arm: profile(exe, arm, metrics, sublayer=True, qkv=True) for arm in arms}
        elif mode in ("row_owner", "out_row_owner") and record.get("outputs_pass"):
            metrics = (*METRICS[:3], "lts__t_bytes.sum", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                       "sm__ctas_active.avg.per_cycle_active", "smsp__issue_active.avg.pct_of_peak_sustained_active")
            arms = ("dedicated_issuer", "row_owner") if mode == "row_owner" else ("row_owner", "out_row_owner")
            counters = {arm: profile(exe, arm, metrics, sublayer=True, qkv=True) for arm in arms}
        elif mode == "sublayer_traffic" and record.get("outputs_pass"):
            metrics = (*METRICS[:3], "lts__t_bytes.sum", "sm__ops_path_tensor_src_bf16_dst_fp32.sum")
            counters = {"clc_control": profile(exe, "clc_control", metrics, sublayer=True, qkv=True)}
        elif (mode in ("out_prefetch", "attention_clc", "qk_lookahead", "qk_pingpong", "qk_allocation", "attention_128")
              or mode.startswith(("query_tiling_", "query_balance_", "query_lanes_"))
              or mode == "query_groups") and record.get("outputs_pass"):
            metrics = ("gpu__time_duration.sum", "launch__grid_size", "launch__waves_per_multiprocessor",
                       "launch__registers_per_thread_allocated", "sm__cycles_active.sum", "sm__cycles_elapsed.sum",
                       "smsp__warps_eligible.avg.per_cycle_active", "smsp__issue_active.avg.pct_of_peak_sustained_active",
                       "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
            arms = ("clc_control", "clc_steal")
            if mode == "out_prefetch":
                fastest = min(("out_prefetch2", "out_prefetch4"), key=lambda arm: record["timing"][arm]["median_ms"])
                arms = ("out_baseline", fastest)
            elif mode != "attention_clc":
                arms = tuple(record["timing"])
                metrics += ("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
                            "launch__shared_mem_per_block_allocated", "launch__occupancy_limit_shared_mem",
                            "launch__occupancy_limit_registers", "sm__ctas_active.avg.per_cycle_active",
                            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
            counters = {arm: profile(exe, arm, metrics, sublayer=True, qkv=True) for arm in arms}
        elif mode in ("qkv_residency", "qkv_prefetch") and record.get("outputs_pass"):
            metrics = (*METRICS[3:], "smsp__issue_active.avg.pct_of_peak_sustained_active",
                       "launch__grid_size", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_registers",
                       "launch__registers_per_thread_allocated", "launch__shared_mem_config_size",
                       "launch__shared_mem_per_block_allocated")
            arms = ("resident_one", "resident_two")
            if mode == "qkv_prefetch":
                arms = ("resident_two", "resident_prefetch")
                metrics += ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",)
            counters = {arm: profile(exe, arm, metrics, sublayer=True, qkv=True, first_only=True)
                        for arm in arms}
        elif mode == "qkv_pair_counters" and record.get("outputs_pass"):
            metrics = (*QKV_METRICS, "launch__registers_per_thread_allocated", "launch__shared_mem_config_size",
                       "launch__shared_mem_per_block_allocated", "launch__shared_mem_per_block_driver",
                       "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem")
            counters = {arm: profile(exe, arm, metrics, sublayer=True, qkv=True)
                        for arm in ("cached_rope", "pair_256")}
        elif mode == "qkv_epilogue" and record.get("outputs_pass"):
            metrics = (*METRICS[:3], "lts__t_bytes.sum", "sm__ops_path_tensor_src_bf16_dst_fp32.sum")
            counters = profile(exe, None, metrics, sublayer=True)
        elif mode == "projection_stalls" and record.get("outputs_pass"):
            counters = profile(exe, "tmem", PROJECTION_METRICS, sublayer=True)
        elif mode == "qkv_rope" and record.get("outputs_pass"):
            for arm, phase_flag in (("coalesced", "--qkv-phases"), ("cached_rope", "--qkv-rope-phases")):
                trial = run_command([str(exe), phase_flag], 20)
                report = next((s[7:] for s in trial["log"].splitlines() if s.startswith("RESULT ")), None)
                phases[arm] = json.loads(report) if report and not trial.get("error") else trial
                if not phases[arm].get("outputs_pass"):
                    break
            if all(phases.get(arm, {}).get("outputs_pass") for arm in ("coalesced", "cached_rope")):
                counters = {arm: profile(exe, arm, QKV_METRICS, qkv=True) for arm in phases}
        elif mode in ("qkv_counters", "qkv_layout") and record.get("outputs_pass"):
            pair = ("overlap", "coalesced") if mode == "qkv_layout" else ("reference", "overlap")
            counters = {arm: profile(exe, arm, QKV_METRICS, qkv=True) for arm in pair}
        elif record.get("outputs_pass") and mode not in ("qkv_rewrite", "qkv_phases", "qkv_pair", "qkv_issue_interval",
                                                        "qkv_issuer", "overlap_work", "overlap_softmax_confirm",
                                                        "row_owner", "out_row_owner", "paired_keys", "early_keys", "mlp_issuer_trace"):
            arms = ("serial", "overlap") if mode == "original" else tuple(record["timing"])
            metrics = METRICS if mode == "original" else (*METRICS, *PANEL_METRICS)
            if mode == "attention":
                metrics = ATTENTION_METRICS
            counters = {arm: profile(exe, arm, metrics) for arm in arms}
            if mode == "attention":
                fastest_custom = min(("shared", "tmem"), key=lambda a: record["timing"][a]["median_ms"])
                cold = {arm: profile(exe, arm, (*METRICS[:3], "lts__t_bytes.sum"), "all")
                        for arm in (fastest_custom, "cutlass")}
                winner = min(arms, key=lambda a: record["timing"][a]["median_ms"])
                whole = run_command([str(exe), "--sublayer", winner], 18)
                report = next((s[7:] for s in whole["log"].splitlines() if s.startswith("RESULT ")), None)
                layer = json.loads(report) if report else whole
                if layer.get("outputs_pass"):
                    layer["counters"] = profile(exe, winner, (*METRICS[:3], "lts__t_bytes.sum"), sublayer=True)
    return dict(gpu=gpu, gpu_at_end=subprocess.check_output(smi, text=True).strip(),
                **({"benchmark_log": run["log"]} if mode in ("queue_residency", "queue_gap", "last_head", "last_head_control",
                                                            "compact_queue", "two_visit_prefix", "mlp_weight_rows",
                                                            "mlp_half_ready", "mlp_residual_prefetch",
                                                            "qkv_ready_attention", "attention_donation", "tail_helpers", "tail_finishers", "handoff_refill", "handoff_winner", "mlp_dual128", *WARP_SCHEDULE_ARMS) and not record else {}),
                result=record, status=run.get("status"), error=run.get("error"),
                diagnostic=run["log"][-2000:] if "error" in run or not record else "",
                **({"matmul_gaps": matmul_gaps} if mode == "tail_helpers" else {}),
                counters=counters, **({"cold_counters": cold, "attention_sublayer": layer}
                                      if mode == "attention" else {}),
                **({"phase_comparison": phases} if mode == "qkv_rope" else {}),
                gpu_function_seconds=perf_counter() - start, **trace_data,
                **({"pv_slices": pv_slices} if mode == "mlp_slices" else {}),
                **({"qkv_lookahead": qkv_lookahead} if mode == "head_handoff" else {}))


@app.function(image=report_image.add_local_file(Path(__file__), module_path), serialized=True,
              cpu=2, memory=4096, timeout=120, retries=0, scaledown_window=2)
def read_warp_profiles(reports: dict[str, bytes], residual: bool) -> dict[str, dict[str, Any]]:
    from b200_warp_report import decode_warp_reports

    return decode_warp_reports(reports, Path(NCU), residual=residual)


def batch_throughput(record: dict[str, Any]) -> dict[str, Any]:
    comparison = {}
    for field in ("timing", "mlp_timing", "confirmation_timing"):
        arms = record[field]
        throughput = {batch: batch * record["sequence"] * 1000 / arms[f"batch{batch}"]["median_ms"]
                      for batch in (16, 32)}
        paired_ratios = [2 * small / large for small, large in
                         zip(arms["batch16"]["samples_ms"], arms["batch32"]["samples_ms"], strict=True)]
        comparison[field] = {"tokens_per_second": throughput,
                             "batch32_over_batch16": throughput[32] / throughput[16],
                             "paired_median_throughput_ratio": median(paired_ratios),
                             "batch32_faster_windows": sum(ratio > 1 for ratio in paired_ratios),
                             "windows": len(paired_ratios)}
    return comparison


@app.local_entrypoint()
def main(iterate: bool = False, wide: bool = False, attention: bool = False,
         projection_stalls: bool = False, qkv_rewrite: bool = False, qkv_counters: bool = False,
         qkv_layout: bool = False, qkv_phases: bool = False, qkv_rope: bool = False,
         qkv_epilogue: bool = False, qkv_pair: bool = False, resource_counters: bool = False,
         qkv_residency: bool = False, qkv_prefetch: bool = False, out_prefetch: bool = False,
         attention_clc: bool = False, sublayer_traffic: bool = False, qk_lookahead: bool = False,
         qk_pingpong: bool = False, qk_allocation: bool = False, attention_128: bool = False,
         query_tiling: str = "", query_groups: bool = False, query_balance: str = "",
         query_lanes: str = "", attention_redesign: bool = False, attention_headroom: bool = False,
         qkv_issue_interval: bool = False, qkv_issuer: bool = False, overlap_work: bool = False,
         overlap_softmax_confirm: str = "", row_owner: bool = False, out_row_owner: bool = False,
         paired_keys: bool = False, early_keys: bool = False, block_diagnose: bool = False,
         mlp_pipe: bool = False, mlp_loader: bool = False, mlp_loader_compact: bool = False,
         mlp_issuer_trace: bool = False, mlp_slices: bool = False, head_handoff: bool = False,
         head_half: bool = False, global_handoff: bool = False, global_queue: bool = False,
         queue_residency: bool = False, queue_gap: bool = False, last_head: bool = False,
         last_head_control: bool = False, compact_queue: bool = False, two_visit_prefix: bool = False,
         mlp_weight_rows: bool = False, mlp_half_ready: bool = False, mlp_residual_prefetch: bool = False,
         mlp_batch_sweep: bool = False, mlp_batch32_rows: bool = False, qkv_ready_attention: bool = False,
         attention_donation: bool = False, tail_helpers: bool = False, tail_finishers: bool = False,
         handoff_refill: bool = False, handoff_winner: bool = False, mlp_dual128: bool = False, mlp_warp16: bool = False,
         mlp_warp_sweep: bool = False, mlp_handoff16: bool = False, attn_layouts: bool = False) -> None:
    if query_tiling and query_tiling not in ("control", "softmax", "split"):
        raise ValueError("--query-tiling takes control, softmax or split")
    if query_balance and query_balance not in ("control", "fixed", "ready"):
        raise ValueError("--query-balance takes control, fixed or ready")
    if query_lanes and query_lanes not in ("control", "fixed", "ready", "compact", "correction"):
        raise ValueError("--query-lanes takes control, fixed, ready, compact or correction")
    selected = [name for name, enabled in (("iterate", iterate), ("wide", wide),
                                            ("attention", attention), ("projection_stalls", projection_stalls),
                                            ("qkv_rewrite", qkv_rewrite), ("qkv_counters", qkv_counters),
                                            ("qkv_layout", qkv_layout), ("qkv_phases", qkv_phases),
                                            ("qkv_rope", qkv_rope), ("qkv_epilogue", qkv_epilogue),
                                            ("qkv_pair", qkv_pair), ("qkv_residency", qkv_residency),
                                            ("qkv_prefetch", qkv_prefetch), ("out_prefetch", out_prefetch),
                                            ("attention_clc", attention_clc),
                                            ("sublayer_traffic", sublayer_traffic), ("qk_lookahead", qk_lookahead),
                                            ("qk_pingpong", qk_pingpong), ("qk_allocation", qk_allocation),
                                            ("attention_128", attention_128),
                                            (f"query_tiling_{query_tiling}", query_tiling),
                                            ("query_groups", query_groups),
                                            (f"query_balance_{query_balance}", query_balance),
                                            (f"query_lanes_{query_lanes}", query_lanes),
                                            ("attention_redesign", attention_redesign),
                                            ("attention_headroom", attention_headroom),
                                            ("qkv_issue_interval", qkv_issue_interval),
                                            ("qkv_issuer", qkv_issuer), ("overlap_work", overlap_work),
                                            ("overlap_softmax_confirm", overlap_softmax_confirm),
                                            ("row_owner", row_owner), ("out_row_owner", out_row_owner),
                                            ("paired_keys", paired_keys), ("early_keys", early_keys),
                                            ("block_diagnose", block_diagnose), ("mlp_pipe", mlp_pipe),
                                            ("mlp_loader", mlp_loader), ("mlp_loader_compact", mlp_loader_compact),
                                            ("mlp_issuer_trace", mlp_issuer_trace), ("mlp_slices", mlp_slices),
                                            ("mlp_residual_prefetch", mlp_residual_prefetch),
                                            ("mlp_batch_sweep", mlp_batch_sweep), ("mlp_batch32_rows", mlp_batch32_rows),
                                            ("qkv_ready_attention", qkv_ready_attention),
                                            ("attention_donation", attention_donation), ("tail_helpers", tail_helpers),
                                            ("tail_finishers", tail_finishers), ("handoff_refill", handoff_refill),
                                            ("handoff_winner", handoff_winner), ("mlp_dual128", mlp_dual128),
                                            ("mlp_warp16", mlp_warp16), ("mlp_warp_sweep", mlp_warp_sweep),
                                            ("mlp_handoff16", mlp_handoff16),
                                            ("attn_layouts", attn_layouts),
                                            ("mlp_weight_rows", mlp_weight_rows), ("mlp_half_ready", mlp_half_ready),
                                            ("head_handoff", head_handoff), ("head_half", head_half),
                                            ("global_handoff", global_handoff), ("global_queue", global_queue),
                                            ("queue_residency", queue_residency), ("queue_gap", queue_gap),
                                            ("last_head", last_head), ("last_head_control", last_head_control),
                                            ("compact_queue", compact_queue), ("two_visit_prefix", two_visit_prefix)) if enabled]
    if len(selected) > 1:
        raise ValueError("Select a single benchmark")
    mode = next(iter(selected), "original")
    if resource_counters:
        if not qkv_pair:
            raise ValueError("--resource-counters requires --qkv-pair")
        mode = "qkv_pair_counters"
    attention_build = attention or projection_stalls
    clc_build = attention_clc or sublayer_traffic
    lookahead_build = qk_lookahead or qk_pingpong or qk_allocation
    residency_build = queue_residency or queue_gap
    last_head_build = last_head or last_head_control or compact_queue
    queue_build = global_queue or residency_build or last_head_build
    global_build = global_handoff or queue_build
    handoff_refill = handoff_refill or handoff_winner or mlp_dual128 or mlp_warp16 or mlp_warp_sweep or mlp_handoff16 or attn_layouts
    handoff_build = head_handoff or head_half or global_build
    tail_build = tail_helpers or tail_finishers
    batch_build = mlp_batch_sweep or mlp_batch32_rows or qkv_ready_attention or attention_donation or tail_build or handoff_refill
    weight_rows_build = mlp_weight_rows or mlp_half_ready or mlp_batch32_rows or mlp_dual128
    residual_build = mlp_residual_prefetch or batch_build
    slices_build = mlp_slices or handoff_build or two_visit_prefix or weight_rows_build or residual_build
    loader_build = mlp_loader or mlp_loader_compact or mlp_issuer_trace or slices_build
    pipe_build = mlp_pipe or loader_build
    diagnose_build = block_diagnose or pipe_build
    out_row_build = out_row_owner or paired_keys or early_keys or diagnose_build
    row_build = row_owner or out_row_build
    single_softmax_build = bool(overlap_softmax_confirm) or row_build
    overlap_build = overlap_work or single_softmax_build
    issuer_build = qkv_issuer or overlap_build
    headroom_build = attention_headroom or qkv_issue_interval or issuer_build
    redesign_build = attention_redesign or headroom_build
    lanes_build = bool(query_lanes or redesign_build)
    balance_build = bool(query_balance or lanes_build)
    groups_build = query_groups or balance_build
    tiling_build = bool(query_tiling) or groups_build
    attention_128_build = attention_128 or tiling_build
    out_prefetch_build = out_prefetch or clc_build or lookahead_build or attention_128_build
    qkv_build = mode.startswith("qkv_") or out_prefetch_build
    manifest = QKV_SOURCES if qkv_build else ATTENTION_SOURCES if attention_build else SOURCES
    if qkv_pair:
        manifest = (*manifest, "b200_qkv_pair.cu")
    resident_build = qkv_residency or qkv_prefetch or out_prefetch_build
    if resident_build:
        manifest = (*manifest, "b200_qkv_resident.cu")
    if tiling_build:
        manifest = (*manifest, "b200_query_tiling.cuh")
    if groups_build:
        manifest = (*manifest, "b200_query_groups.cuh")
    if balance_build:
        manifest = (*manifest, "b200_query_compact.cuh", "b200_query_correction.cuh")
    if lanes_build:
        manifest = (*manifest, "b200_query_lanes.cuh")
    if early_keys:
        manifest = (*manifest, "b200_query_split_keys.cuh")
    if diagnose_build:
        manifest = (*manifest, "b200_block_diagnose.cuh", "b200_mlp.cu", "b200_mlp.cuh")
    if pipe_build:
        manifest = (*manifest, "b200_mlp_pipe.cuh", "b200_mlp_pipe_bench.cuh")
    if loader_build:
        manifest = (*manifest, "b200_mlp_group.cuh")
    if mlp_issuer_trace:
        manifest = (*manifest, "b200_mlp_issuer_trace.cuh", "b200_mlp_trace_bench.cuh")
    if slices_build:
        manifest = (*manifest, "b200_mlp_slices.cuh")
    if weight_rows_build:
        manifest = (*manifest, "b200_mlp_weight_rows.cuh")
    if residual_build:
        manifest = (*manifest, "b200_mlp_residual_prefetch.cuh")
    if batch_build:
        manifest = (*manifest, "b200_mlp_batch_bench.cuh")
    if qkv_ready_attention:
        manifest = (*manifest, *QKV_READY_SOURCES)
    if attention_donation:
        manifest = (*manifest, *DONATION_SOURCES)
    if tail_build:
        manifest = (*manifest, *TAIL_HELPER_SOURCES)
    if handoff_refill:
        manifest = (*manifest, *HANDOFF_REFILL_SOURCES)
    if mlp_dual128:
        manifest = (*manifest, *DUAL128_SOURCES)
    if mlp_warp16:
        manifest = (*manifest, *WARP16_SOURCES)
    if mlp_warp_sweep:
        manifest = (*manifest, *WARP_SWEEP_SOURCES)
    if mlp_handoff16:
        manifest = (*manifest, *HANDOFF16_SOURCES)
    if attn_layouts:
        manifest = (*manifest, *ATTN_LAYOUT_SOURCES)
    if mlp_half_ready:
        manifest = (*manifest, *HALF_READY_SOURCES)
    if handoff_build:
        manifest = (*manifest, "b200_head_projection.cuh", "b200_head_handoff_bench.cuh")
    if head_half:
        manifest = (*manifest, "b200_head_half_projection.cuh")
    if global_build:
        manifest = (*manifest, "b200_global_handoff.cuh", "b200_global_all_workers.cuh")
    if queue_build:
        manifest = (*manifest, "b200_global_queue.cuh")
    if last_head_build:
        manifest = (*manifest, *LAST_HEAD_SOURCES)
    if two_visit_prefix:
        manifest = (*manifest, *TWO_VISIT_SOURCES)
    if compact_queue:
        manifest = (*manifest, *COMPACT_QUEUE_SOURCES)
    if queue_gap:
        manifest = (*manifest, *QUEUE_GAP_SOURCES)
    if residency_build:
        manifest = (*manifest, "b200_residency_probe.cuh", "b200_residency_report.cuh")
    if headroom_build:
        manifest = (*manifest, "b200_projection_ceiling.cuh")
    if qkv_issue_interval:
        manifest = (*manifest, "b200_qkv_issue_bench.cuh")
    if issuer_build:
        manifest = (*manifest, "b200_qkv_issuer_bench.cuh")
    if row_build:
        manifest = (*manifest, "b200_qkv_row_owner.cu", "b200_qkv_row_owner.cuh", "b200_row_owner_bench.cuh")
    if out_row_build:
        manifest = (*manifest, "b200_out_row_owner.cu", "b200_out_row_owner.cuh", "b200_out_row_core.cuh")
    if overlap_build:
        manifest = (*manifest, "b200_overlap_work_bench.cuh")
        if not single_softmax_build:
            manifest = (*manifest, "b200_qkv_overlap.patch")
    sources = {name: (SOURCE_DIR / name).read_bytes() for name in manifest}
    reference = {}
    if overlap_softmax_confirm:
        folder = Path(overlap_softmax_confirm)
        baseline = json.loads((folder / "comparison.json").read_text())["build"]
        with ZipFile(folder / "qkv-sources.zip") as archive:
            for name in ("b200_qkv_resident.cu", "b200_qkv.cuh", "gemm_stages.cuh"):
                sources[name] = archive.read(name)
        for name, digest in baseline["sources"].items():
            if name not in ("b200_attention_bench.cu", "b200_attention.cuh", "b200_query_lanes.cuh"):
                if sha256(sources[name]) != digest:
                    raise ValueError(f"Historical QKV source mismatch: {name}")
        reference = {"run": folder.name, "binary_sha256": baseline["sha256"]}
    binary, info = build.remote(sources, attention_build, qkv_build, qkv_pair,
                                resident_build, qkv_prefetch or out_prefetch_build, out_prefetch_build, clc_build,
                                lookahead_build, qk_allocation, attention_128_build, tiling_build, groups_build,
                                balance_build, lanes_build, redesign_build, headroom_build, qkv_issue_interval,
                                issuer_build, overlap_build, single_softmax_build, row_build, out_row_build,
                                paired_keys, early_keys, diagnose_build, pipe_build, loader_build,
                                mlp_issuer_trace, slices_build, handoff_build, head_half, global_build, queue_build,
                                residency_build, queue_gap, last_head_build, last_head_control, compact_queue, two_visit_prefix,
                                weight_rows_build, mlp_half_ready, residual_build, batch_build, qkv_ready_attention,
                                attention_donation, tail_build, handoff_refill, mlp_dual128, mlp_warp16, mlp_warp_sweep,
                                mlp_handoff16, attn_layouts)
    if info["sha256"] != sha256(binary) or info["sources"] != {k: sha256(v) for k, v in sources.items()}:
        raise ValueError("Build provenance mismatch")
    print("Verified native instructions", info["native_ptx"], flush=True)
    result = measure.remote(binary, info["sha256"], mode)
    result["build"] = info
    if reference:
        result["qkv_reference"] = reference
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    experiment = {"original": "b200-tmem-mlp", "iterate": "b200-mlp-panel-overlap",
                  "wide": "b200-mlp-panel-width", "attention": "b200-attention",
                  "projection_stalls": "b200-projection-stalls", "qkv_rewrite": "b200-qkv-rewrite",
                  "qkv_counters": "b200-qkv-counters", "qkv_layout": "b200-qkv-layout",
                  "qkv_phases": "b200-qkv-phases", "qkv_rope": "b200-qkv-rope",
                  "qkv_epilogue": "b200-qkv-epilogue", "qkv_pair": "b200-qkv-pair",
                  "qkv_pair_counters": "b200-qkv-pair-counters", "qkv_residency": "b200-qkv-residency",
                  "qkv_prefetch": "b200-qkv-prefetch", "out_prefetch": "b200-out-prefetch",
                  "attention_clc": "b200-attention-clc", "sublayer_traffic": "b200-sublayer-traffic",
                  "qk_lookahead": "b200-qk-lookahead", "qk_pingpong": "b200-qk-pingpong",
                  "qk_allocation": "b200-qk-allocation", "attention_128": "b200-attention-128",
                  "query_groups": "b200-query-groups", "attention_redesign": "b200-attention-redesign",
                  "attention_headroom": "b200-attention-headroom",
                  "qkv_issue_interval": "b200-qkv-issue-interval",
                  "qkv_issuer": "b200-qkv-issuer",
                  "overlap_work": "b200-overlap-work",
                  "overlap_softmax_confirm": "b200-overlap-softmax-confirm",
                  "row_owner": "b200-qkv-row-owner",
                  "out_row_owner": "b200-out-row-owner",
                  "paired_keys": "b200-paired-keys",
                  "early_keys": "b200-early-keys",
                  "block_diagnose": "b200-block-diagnose",
                  "mlp_pipe": "b200-mlp-pipe",
                  "mlp_loader": "b200-mlp-loader",
                  "mlp_loader_compact": "b200-mlp-loader-compact",
                  "mlp_issuer_trace": "b200-mlp-issuer-trace",
                  "mlp_slices": "b200-mlp-slices",
                  "mlp_weight_rows": "b200-mlp-weight-rows",
                  "mlp_half_ready": "b200-mlp-half-ready",
                  "mlp_residual_prefetch": "b200-mlp-residual-prefetch",
                  "mlp_batch_sweep": "b200-mlp-batch-sweep",
                  "mlp_batch32_rows": "b200-mlp-batch32-rows",
                  "qkv_ready_attention": "b200-qkv-ready-attention",
                  "attention_donation": "b200-attention-donation", "tail_helpers": "b200-tail-helpers",
                  "tail_finishers": "b200-tail-finishers", "handoff_refill": "b200-handoff-refill",
                  "handoff_winner": "b200-handoff-winner-profile", "mlp_dual128": "b200-mlp-dual128",
                  "mlp_warp16": "b200-mlp-warp16", "mlp_warp_sweep": "b200-mlp-warp-sweep",
                  "mlp_handoff16": "b200-mlp-handoff16",
                  "attn_layouts": "b200-attn-layouts",
                  "head_handoff": "b200-head-handoff",
                  "head_half": "b200-head-half",
                  "global_handoff": "b200-global-handoff",
                  "global_queue": "b200-global-queue",
                  "queue_residency": "b200-queue-residency", "queue_gap": "b200-queue-gap",
                  "last_head": "b200-last-head", "last_head_control": "b200-last-head-control",
                  "compact_queue": "b200-compact-queue", "two_visit_prefix": "b200-two-visit-prefix",
                  **{f"query_tiling_{base}": f"b200-query-tiling-{base}" for base in ("control", "softmax", "split")},
                  **{f"query_balance_{base}": f"b200-query-balance-{base}" for base in ("control", "fixed", "ready")},
                  **{f"query_lanes_{base}": f"b200-query-lanes-{base}"
                     for base in ("control", "fixed", "ready", "compact", "correction")}}[mode]
    path = ROOT / "runs/byte_transformer" / f"{experiment}-{stamp}" / "comparison.json"
    path.parent.mkdir()
    reports = result.pop("pc_reports", {})
    for arm, raw in reports.items():
        path.with_name(f"{arm}.ncu-rep").write_bytes(raw)
    compressed = result.pop("trace_gzip", None)
    if compressed is not None:
        path.with_name("issue-intervals.bin.gz").write_bytes(compressed)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, "GPU function seconds", round(result["gpu_function_seconds"], 2), flush=True)
    if result["error"] or not result["result"].get("outputs_pass"):
        raise SystemExit(f"Verification failed: {result['diagnostic']}")
    if mlp_batch_sweep:
        result["throughput"] = batch_throughput(result["result"])
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result["throughput"], indent=2), flush=True)
    if handoff_winner:
        samples = read_warp_profiles.remote(reports, residual=False)["winner"]
        expected = ("row_owner_projection", "b200_bucket_attention", "out_row_owner", "early_refill_mlp")
        for stage, kernel in zip(samples["stages"], expected, strict=True):
            if kernel not in stage["kernel"] or not stage["not_issued"]["pcs"]:
                raise ValueError(f"Invalid profile stage {stage['kernel']}, expected {kernel}")
        path.with_name("warp-samples.json").write_text(json.dumps(samples, indent=2, allow_nan=False) + "\n")
        result["counters"] = {kernel: stage["counters"] for kernel, stage in zip(expected, samples["stages"], strict=True)}
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if mlp_residual_prefetch and reports:
        decoded = read_warp_profiles.remote(reports, residual=True)
        for arm, sample in decoded.items():
            path.with_name(f"{arm}-samples.json").write_text(json.dumps(sample, indent=2, allow_nan=False) + "\n")
            result["counters"][arm] = sample["counters"]
        result["residual_samples"] = {arm: sample["residual_summary"] for arm, sample in decoded.items()}
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if qkv_issue_interval:
        from b200_panel_intervals import summarize_panel_intervals

        if compressed is None:
            raise ValueError(f"Missing raw interval trace for {path}")
        raw = gzip.decompress(compressed)
        if sha256(raw) != result["trace_sha256"]:
            raise ValueError("Interval trace digest mismatch")
        result["result"]["intervals"] = summarize_panel_intervals(raw, result["result"]["trace"])
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if mode in MLP_SUITE_ARMS:
        if any(not result["counters"].get(arm, {}).get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
               for arm in MLP_SUITE_ARMS[mode]):
            raise SystemExit(f"MLP counter profile failed: {result['counters']}")
    if head_half:
        if any("stages" not in result["counters"].get(arm, {}) for arm in
               ("baseline", "cluster_control", "old_fused", "half", "local_first")):
            raise SystemExit(f"Attention projection profile failed; see {path}")
    if global_handoff:
        if any("stages" not in result["counters"].get(arm, {}) for arm in
               ("baseline", "batch", "tile", "batch_all", "tile_all")):
            raise SystemExit(f"Global-buffer projection profile failed; see {path}")
    if compact_queue and any(not result["counters"].get(arm, {}).get("stages")
                             for arm in ("baseline", "batch_gate", "ready_queue", "retire_empty", "indexed_ready")):
        raise SystemExit(f"Compact queue profile failed; see {path}")
    if last_head and any(not result["counters"].get(arm, {}).get("stages")
                         for arm in ("baseline", "wide_direct", "compact_direct", "compact_publish_only")):
        raise SystemExit(f"Last-head profile failed; see {path}")
    if queue_gap:
        for arm in ("baseline", "ordinary_296", "queued_stages"):
            if not result["counters"].get(arm, {}).get("stages"):
                raise SystemExit(f"Queue phase counter profile failed for {arm}; see {path}")
    if global_queue or queue_residency:
        for arm in result["result"]["checks"]:
            stages = result["counters"].get(arm, {}).get("stages", [])
            if not stages or any(stage.get("sm__ctas_active.avg.per_cycle_active") in (None, "", "n/a")
                                 for stage in stages):
                raise SystemExit(f"Block residency profile failed for {arm}; see {path}")
    if head_handoff:
        if not result["qkv_lookahead"].get("outputs_pass"):
            raise SystemExit(f"QKV lookahead verification failed; see {path}")
        if any("stages" not in result["counters"].get(arm, {}) for arm in ("baseline", "fused", "lookahead")):
            raise SystemExit(f"Attention handoff profile failed; see {path}")
        if any("error" in arm for arm in result["qkv_lookahead"]["counters"].values()):
            raise SystemExit(f"QKV lookahead profile failed; see {path}")
    if mlp_slices:
        pv = result["pv_slices"]
        if not pv.get("outputs_pass"):
            raise SystemExit(f"Attention PV slice comparison failed; see {path}")
        if any(not pv["counters"][arm].get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
               for arm in ("baseline", "streamed")):
            raise SystemExit(f"Attention PV slice profile failed; see {path}")
    if out_prefetch_build and not pipe_build and any("stages" not in report for report in result["counters"].values()):
        raise SystemExit(f"Sublayer profile failed: {result['counters']}")
    residency_arms = ("resident_two", "resident_prefetch") if qkv_prefetch else ("resident_one", "resident_two")
    if (qkv_residency or qkv_prefetch) and any(not result["counters"].get(arm, {}).get("sm__ctas_active.avg.per_cycle_active")
                                               for arm in residency_arms):
        raise SystemExit(f"Residency profile failed: {result['counters']}")
    if (projection_stalls or qkv_epilogue) and "stages" not in result["counters"]:
        raise SystemExit(f"Counter profile failed: {result['counters']}")
    if resource_counters and any("stages" not in result["counters"].get(arm, {})
                                 for arm in ("cached_rope", "pair_256")):
        raise SystemExit(f"Pair counter profile failed: {result['counters']}")
    if qkv_rope and set(result["counters"]) != {"coalesced", "cached_rope"}:
        raise SystemExit(f"RoPE phase validation failed; see {path}")
    if (qkv_counters or qkv_layout or qkv_rope) and any(row.get("error") for row in result["counters"].values()):
        raise SystemExit(f"QKV counter profile failed: {result['counters']}")
