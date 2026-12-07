"""Compare three full MLP backward schedules on synthetic data in one bounded L40S call.

Run from the repository root with `modal run scripts/modal_l40s_panel_dx.py`.
Pass `--ready-dw` to compare concurrent dual weight gradients with the delayed and best controls.
Pass `--stagger` to compare staggered loop visits with separate and shared weight-tile loads.
Pass `--all-visits` to compare same-visit tile sharing at two and at all six visits.
Pass `--cutlass-dx` to compare a CUTLASS ready-queue consumer to the handwritten queue and all-visit incumbent.
Pass `--wide-dx` to benchmark standalone 128×128 and 64×64 CUTLASS dX tiles against the all-visit incumbent.
Pass `--wide-matrices` to benchmark widened QKV dX, fused forward projections and split-K MLP weight gradients.
Pass `--wide-producer` to compare the selective attention-output projection and optimized split dZ + dW producer.
Pass `--onchip-mlp` to compare the 8.70 ms control with fused MLP up, GELU and down at three token tile sizes.
Pass `--onchip-counters` to profile the original fused 128-token MLP inside the warmed training step.
Pass `--full-sectors` to compare the 128-token fused MLP against full-sector accesses and profile the candidate.
Pass `--dense-full-sectors` to time and profile embedding, LayerNorm2 and attention output in both schedules.
Pass `--attention-full-sectors` to compare coalesced attention, LayerNorm1, head and weight-gradient accesses.
Pass `--packed-norm-rope` to time and profile the remaining LayerNorm, rotary and output-backward accesses.
Pass `--fused-dx-norm` to compare all thirteen fused dX and LayerNorm pairs with the packed control.
Pass `--byte-qkv` to compare first-visit byte-table QKV with fused dX and LayerNorm.
Pass `--byte-qkv-one-launch` to compare cooperative and separate byte-table construction and gather.
Pass `--ln2-mlp` to compare separate and fused LayerNorm 2 and forward MLP kernels on all six visits.
Pass `--gelu-dw` to compare separate and fused GELU backward and MLP weight gradients on all six visits.
Pass `--kv-prefetch` to compare attention K/V backward tile prefetch on all six visits.
Pass `--step-traffic` to profile GDDR reads and writes for all 90 kernels in the fused schedule.
Pass `--cpu-only` to warm the verified SM89 build cache without requesting a GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import suppress
import traceback
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import BadZipFile, ZipFile
from typing import Any

import modal

from scripts.modal_l40s_megakernel import ROOT, cuda_devel_base
from scripts.modal_l40s_attention_io import profile_image
from scripts.modal_loop_dram import ncu_bin

app = modal.App("hutter-l40s-panel-dx")
python_sources = [
    "experiments/__init__.py", "experiments/hnet/__init__.py", "experiments/hnet/model.py",
    "experiments/byte_transformer/__init__.py", "experiments/byte_transformer/model.py",
    "experiments/byte_transformer/optimizers.py", "experiments/byte_transformer/anvil2.py",
    "experiments/byte_transformer/gdn2.py", "src/__init__.py", "src/kernels/__init__.py",
    "src/kernels/l40s/__init__.py", "src/kernels/l40s/wrapper.py", "src/kernels/l40s/verify_l40s.py",
    "src/kernels/l40s/compare_schedules.py", "src/kernels/l40s/compare_stagger.py",
]
cuda_names = (
    "binding.cpp", "megakernel.cu", "megakernel_types.h", "common.cuh", "flash_attn_stages.cuh",
    "gemm_stages.cuh", "mlp_stages.cuh", "mlp_grad_stages.cuh", "mlp_owner_stages.cuh", "mlp_ready_dw_stages.cuh",
    "stagger_stages.cuh", "cutlass_queue_dx.cuh", "cutlass_wide_dw.cuh", "cutlass_wide_dz.cuh", "chained_mlp_stages.cuh",
    "fused_dx_norm.cuh", "byte_qkv.cuh", "fused_gelu_dw.cuh",
)
cuda_folder = ROOT / "src/kernels/l40s/csrc"


def with_panel_sources(base: modal.Image) -> modal.Image:
    for source in python_sources:
        base = base.add_local_file(ROOT / source, "/workspace/" + source)
    for name in cuda_names:
        base = base.add_local_file(cuda_folder / name, "/workspace/src/kernels/l40s/csrc/" + name)
    for local_name, remote_name in (
        ("scripts/l40s_sm89_build.py", "hutter_panel_build.py"),
        ("src/kernels/l40s/compare_panel_dx.py", "hutter_panel_measure.py"),
    ):
        base = base.add_local_file(ROOT / local_name, "/workspace/" + remote_name)
    return base


image = with_panel_sources(cuda_devel_base)
counter_image = with_panel_sources(profile_image)
for name in ("profile_onchip.py", "compare_panel_dx.py"):
    source = "src/kernels/l40s/" + name
    counter_image = counter_image.add_local_file(ROOT / source, "/workspace/" + source)


@app.function(image=image, serialized=True, cpu=4, memory=16384, timeout=300, retries=0,
              max_containers=1, scaledown_window=2)
def build_cpu(cutlass: bool = False) -> dict[str, Any]:
    t = perf_counter()
    sys.path.insert(0, "/workspace")
    from hutter_panel_build import cpu_build

    try:
        print("CPU-only SM89 build started", flush=True)
        out = cpu_build(cutlass=cutlass)
        print("CPU-only SM89 build complete", round(perf_counter() - t, 3), "s", flush=True)
    except Exception:
        out = {"error": traceback.format_exc()[-12000:]}
    out["cpu_function_seconds"] = perf_counter() - t
    return out


@app.function(image=image, serialized=True, gpu="L40S", cpu=4, memory=24576, timeout=120,
              retries=0, max_containers=1, scaledown_window=2)
def run_gpu(payload: dict[str, Any], ready_dw: bool = False, stagger: bool = False,
            all_visits: bool = False, cutlass_dx: bool = False, wide_dx: bool = False,
            wide_matrices: bool = False, wide_producer: bool = False, onchip_mlp: bool = False) -> dict[str, Any]:
    t = perf_counter()
    sys.path.insert(0, "/workspace")
    started = datetime.now(timezone.utc).isoformat()
    try:
        from hutter_panel_build import load_prebuilt
        from hutter_panel_measure import measure
        ext = load_prebuilt(payload)
        print("Verified prebuilt extension on GPU", flush=True)
        loaded = perf_counter() - t
        out = measure(ready_dw=ready_dw, stagger=stagger, all_visits=all_visits, cutlass_dx=cutlass_dx,
                      wide_dx=wide_dx, wide_matrices=wide_matrices, wide_producer=wide_producer, onchip_mlp=onchip_mlp)
        try:
            keys = ("max_blocks_per_sm", "registers_per_thread", "shared_bytes_per_block", "grid_blocks")
            if wide_dx:
                dx_keys = (*keys, "threads_per_block", "local_bytes_per_thread")
                rows = out["wave_size"] * out["shape"][1]
                out["standalone_dx_resources"] = {name: dict(zip(dx_keys, values, strict=True))
                                                  for name, values in ext.standalone_dx_resources(rows).items()}
            elif cutlass_dx:
                queue_keys = (*keys, "producer_blocks", "consumer_blocks")
                out["queue_resources"] = {name: dict(zip(queue_keys, values, strict=True))
                                          for name, values in ext.queue64_launch_resources().items()}
            elif stagger or all_visits or wide_matrices or wide_producer or onchip_mlp:
                loop_keys = (*keys[:3], "local_bytes_per_thread")
                out["loop_projection_resources"] = {name: dict(zip(loop_keys, values, strict=True))
                                                    for name, values in ext.loop_projection_resources().items()}
            else:
                out["panel_resources"] = dict(zip(keys, ext.panel_dx_launch_resources(), strict=True))
            if ready_dw:
                out["dual_dw_resources"] = {name: dict(zip(keys, values, strict=True))
                                            for name, values in ext.ready_dw_launch_resources().items()}
        except Exception as exc:
            out["resource_error"] = repr(exc)
        out["prebuilt_load_and_import_seconds"] = loaded
    except Exception:
        out = {"error": traceback.format_exc()[-12000:]}
    out["gpu_function_seconds"] = perf_counter() - t
    out["gpu_function_started_utc"] = started
    out["gpu_function_finished_utc"] = datetime.now(timezone.utc).isoformat()
    return out


@app.function(image=counter_image, serialized=True, gpu="L40S", cpu=4, memory=24576,
              timeout=120, retries=0, max_containers=1, scaledown_window=2)
def run_counters_gpu(payload: dict[str, Any], step_traffic: bool = False) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    t = perf_counter()
    sys.path.insert(0, "/workspace")
    try:
        from src.kernels.l40s.profile_onchip import profile

        result = profile(ncu_bin, payload, step_traffic=step_traffic)
    except Exception:
        result = {"error": traceback.format_exc()[-12000:]}
    result["gpu_function_seconds"] = perf_counter() - t
    result["gpu_function_started_utc"] = started
    result["gpu_function_finished_utc"] = datetime.now(timezone.utc).isoformat()
    return result


@app.function(image=counter_image, serialized=True, gpu="L40S", cpu=4, memory=24576,
              timeout=150, retries=0, max_containers=1, scaledown_window=2)
def run_full_sectors(payload: dict[str, Any], dense_sectors: bool = False,
                     attention_sectors: bool = False, packed_norm_rope: bool = False, fused_dx_norm: bool = False,
                     byte_qkv: bool = False, byte_qkv_one_launch: bool = False, ln2_mlp: bool = False,
                     gelu_dw: bool = False, kv_prefetch: bool = False) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    t = perf_counter()
    sys.path.insert(0, "/workspace")
    result = {}
    try:
        from hutter_panel_build import load_prebuilt
        from hutter_panel_measure import measure
        from src.kernels.l40s.profile_onchip import profile
        import torch

        ext = load_prebuilt(payload)
        modes = dict(full_sectors=not (dense_sectors or attention_sectors or packed_norm_rope or fused_dx_norm or byte_qkv or byte_qkv_one_launch or ln2_mlp or gelu_dw or kv_prefetch),
                     dense_sectors=dense_sectors, attention_sectors=attention_sectors, packed_norm_rope=packed_norm_rope,
                     fused_dx_norm=fused_dx_norm, byte_qkv=byte_qkv, byte_qkv_one_launch=byte_qkv_one_launch,
                     ln2_mlp=ln2_mlp, gelu_dw=gelu_dw, kv_prefetch=kv_prefetch)
        result = measure(**modes)
        keys = ("max_blocks_per_sm", "registers_per_thread", "shared_bytes_per_block", "local_bytes_per_thread")
        result["loop_projection_resources"] = {k: dict(zip(keys, v, strict=True))
                                               for k, v in ext.loop_projection_resources().items()}
        # Release the timing graphs' cached allocations before the NCU application replay.
        torch.cuda.empty_cache()
        if all(check["passed"] for case in result["parity"].values() for check in case.values()):
            result["counters"] = profile(ncu_bin, payload, **modes)
        else:
            result["counters"] = {"error": "Counter profile skipped after failed numerical checks"}
    except Exception:
        result["error"] = traceback.format_exc()[-12000:]
    result["gpu_function_seconds"] = perf_counter() - t
    result["gpu_function_started_utc"] = started
    result["gpu_function_finished_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def cached_build(cutlass: bool = False) -> tuple[dict[str, Any], bool]:
    def digest(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    # Bind the binary to the CUDA sources, compiler flags, builder and image recipe.
    sources = {name: digest(cuda_folder / name) for name in cuda_names}
    manifest = {f"src/kernels/l40s/csrc/{name}": sha for name, sha in sources.items()}
    if cutlass:
        manifest["feature:cutlass"] = "1"
    for path in ("scripts/l40s_sm89_build.py", "src/kernels/l40s/wrapper.py", "scripts/modal_l40s_megakernel.py"):
        manifest[path] = digest(ROOT / path)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    cache_home = os.environ.get("XDG_CACHE_HOME")
    folder = (Path(cache_home) / "hutter-prize" / "sm89" if cache_home
              else ROOT / "runs" / "byte_transformer" / "cache" / "sm89")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive = folder / (key + ".zip")
    with suppress(FileNotFoundError, BadZipFile, KeyError, ValueError):
        with ZipFile(archive) as zf:
            metadata = json.loads(zf.read("metadata.json"))
            binary = zf.read("extension.so")
        if (metadata["build_manifest"] == manifest and metadata["sources_sha256"] == sources
                and metadata["sha256"] == hashlib.sha256(binary).hexdigest()):
            print("Reusing verified CPU-built extension", key[:12], flush=True)
            return dict(metadata, binary=binary), True
    obj = build_cpu.remote(cutlass)
    if "error" in obj:
        return obj, False
    if obj["sources_sha256"] != sources or hashlib.sha256(obj["binary"]).hexdigest() != obj["sha256"]:
        raise ValueError("The returned binary or source set did not match its build manifest")
    obj["build_manifest"] = manifest
    metadata = {k: v for k, v in obj.items() if k != "binary"}
    # Publish a single complete entry even when two callers build concurrently.
    with NamedTemporaryFile(dir=folder, delete=False) as staging:
        partial = Path(staging.name)
    try:
        with ZipFile(partial, "w") as zf:
            zf.writestr("extension.so", obj["binary"])
            zf.writestr("metadata.json", json.dumps(metadata))
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)
    return obj, False


@app.local_entrypoint()
def main(cpu_only: bool = False, ready_dw: bool = False, stagger: bool = False, all_visits: bool = False,
         cutlass_dx: bool = False, wide_dx: bool = False, wide_matrices: bool = False, wide_producer: bool = False,
         onchip_mlp: bool = False, onchip_counters: bool = False, full_sectors: bool = False,
         dense_full_sectors: bool = False, attention_full_sectors: bool = False, packed_norm_rope: bool = False,
         fused_dx_norm: bool = False, byte_qkv: bool = False, byte_qkv_one_launch: bool = False,
         ln2_mlp: bool = False, step_traffic: bool = False, gelu_dw: bool = False, kv_prefetch: bool = False) -> None:
    if sum((ready_dw, stagger, all_visits, cutlass_dx, wide_dx,
            wide_matrices, wide_producer, onchip_mlp, onchip_counters, full_sectors, dense_full_sectors,
            attention_full_sectors, packed_norm_rope, fused_dx_norm, byte_qkv, byte_qkv_one_launch,
            ln2_mlp, step_traffic, gelu_dw, kv_prefetch)) > 1:
        raise ValueError("Choose a single experiment")
    t = perf_counter()
    sector_comparison = full_sectors or dense_full_sectors or attention_full_sectors or packed_norm_rope or fused_dx_norm or byte_qkv or byte_qkv_one_launch or ln2_mlp or gelu_dw or kv_prefetch
    payload, hit = cached_build(cutlass=cutlass_dx or wide_dx or wide_matrices or wide_producer
                               or onchip_mlp or onchip_counters or sector_comparison or step_traffic)
    built = perf_counter()
    metadata = {k:v for k,v in payload.items() if k != "binary"}
    if cpu_only and "error" not in payload:
        print("CPU-only build seconds", round(built - t, 2), flush=True)
        return
    if "error" in payload:
        result = {"error": payload["error"]}
    elif sector_comparison:
        result = run_full_sectors.remote(payload, dense_sectors=dense_full_sectors,
                                         attention_sectors=attention_full_sectors, packed_norm_rope=packed_norm_rope,
                                         fused_dx_norm=fused_dx_norm, byte_qkv=byte_qkv,
                                         byte_qkv_one_launch=byte_qkv_one_launch, ln2_mlp=ln2_mlp, gelu_dw=gelu_dw,
                                         kv_prefetch=kv_prefetch)
        result["binary_bytes"] = len(payload["binary"])
    elif onchip_counters or step_traffic:
        result = run_counters_gpu.remote(payload, step_traffic=step_traffic)
        result["binary_bytes"] = len(payload["binary"])
        if step_traffic:
            result["shape"] = [16, 1024, 256, 1024]
    else:
        result = run_gpu.remote(payload, ready_dw=ready_dw, stagger=stagger, all_visits=all_visits,
                                cutlass_dx=cutlass_dx, wide_dx=wide_dx, wide_matrices=wide_matrices,
                                wide_producer=wide_producer, onchip_mlp=onchip_mlp)
        result["binary_bytes"] = len(payload["binary"])
    end = perf_counter()
    result["cpu_build"] = dict(metadata, used_local_cache=hit)
    result["local_wall_seconds"] = dict(total_entrypoint=end-t, cpu_call_or_cache=built-t,
                                        gpu_call_including_startup_and_transfer=end-built)
    result["bounds"] = dict(cpu_compile_timeout_s=300, gpu_timeout_s=150 if sector_comparison else 120,
                            automatic_retries=0, gpus=1,
                            cpu_build_cores=4, cpu_build_memory_mib=16384, gpu_cores=4, gpu_memory_mib=24576)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment = "l40s-stagger" if stagger else ("l40s-dual-dw" if ready_dw else "l40s-panel-dx")
    if all_visits:
        experiment = "l40s-all-visits"
    if cutlass_dx:
        experiment = "l40s-cutlass-dx"
    if wide_dx:
        experiment = "l40s-wide-dx"
    if wide_matrices:
        experiment = "l40s-wide-matrices"
    if wide_producer:
        experiment = "l40s-wide-producer"
    if onchip_mlp:
        experiment = "l40s-onchip-mlp"
    if onchip_counters:
        experiment = "l40s-onchip-counters"
    if full_sectors:
        experiment = "l40s-onchip-full-sectors"
    if dense_full_sectors:
        experiment = "l40s-dense-full-sectors"
    if attention_full_sectors:
        experiment = "l40s-attention-full-sectors"
    if packed_norm_rope:
        experiment = "l40s-packed-norm-rope"
    if fused_dx_norm:
        experiment = "l40s-fused-dx-norm"
    if byte_qkv:
        experiment = "l40s-byte-qkv"
    if byte_qkv_one_launch:
        experiment = "l40s-byte-qkv-one-launch"
    if ln2_mlp:
        experiment = "l40s-ln2-mlp"
    if gelu_dw:
        experiment = "l40s-gelu-dw"
    if kv_prefetch:
        experiment = "l40s-kv-prefetch"
    if step_traffic:
        experiment = "l40s-step-traffic"
    folder = ROOT / "runs/byte_transformer" / f"{experiment}-{stamp}"
    folder.mkdir(exist_ok=False)
    out = folder / "comparison.json"
    safe = json.loads(json.dumps(result), parse_constant=str)
    out.write_text(json.dumps(safe, indent=2, allow_nan=False) + "\n")
    print(out, result["local_wall_seconds"], flush=True)
    if "error" in result:
        raise SystemExit(result["error"])
    if onchip_counters or step_traffic:
        return
    failed = [(case, arm) for case, checks in result["parity"].items() for arm, cmp in checks.items() if not cmp["passed"]]
    if failed:
        raise SystemExit(f"Numerical checks failed: {failed}")
    if "error" in result["stage"]:
        raise SystemExit(result["stage"]["error"])
    if sector_comparison and "error" in result["counters"]:
        raise SystemExit(result["counters"]["error"])
    if (ready_dw or cutlass_dx) and "error" in result["useful_overlap"]:
        raise SystemExit(result["useful_overlap"]["error"])
