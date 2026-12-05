"""Isolate causal attention backward and inverse RoPE/packing, without a model compile."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .compare_mlp_dx import _timings
from .compare_schedules import _capture
from .verify_l40s import _tensor_error
from .wrapper import CUDA_HEADERS, CUDA_SOURCES, load_extension


def _arms(query_owner):
    return ("direct", "query_owner") if query_owner else ("separate", "direct")


def _case(b, t, query_owner):
    gen = torch.Generator(device="cuda").manual_seed(113 + t)
    q, k, v = [torch.randn(b, 4, t, 64, generator=gen, device="cuda").bfloat16().requires_grad_()
               for _ in range(3)]
    do = torch.randn(b, t, 256, generator=gen, device="cuda").bfloat16()
    dh = do.view(b, t, 4, 64).transpose(1, 2)
    out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0., True)
    delta = (out.detach().float() * dh.float()).sum(-1).contiguous()
    angles = torch.outer(torch.arange(t, device="cuda"), 10000 ** (-torch.arange(32, device="cuda") / 32))
    cos, sin = angles.cos(), angles.sin()
    ext = load_extension()
    args = q.detach(), k.detach(), v.detach(), do, lse[:, :, :t].contiguous(), delta, cos, sin

    def inverse(g):
        # Preserve the BF16 product and sum boundaries of the model's RoPE backward.
        c, s = cos.bfloat16(), sin.bfloat16()
        a, b = g[..., ::2], g[..., 1::2]
        return torch.stack((a*c + b*s, b*c - a*s), dim=-1).flatten(-2)

    def reference():
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), dh, retain_graph=True)
        return torch.cat([a.transpose(1, 2).reshape(b, t, 256) for a in (inverse(dq), inverse(dk), dv)], -1)

    if query_owner:
        # Match training: pack resets dQ for the next application. Don't charge
        # the control an extra memset for every replay of the isolated region.
        scratch = torch.zeros_like(q, dtype=torch.float32)
        return {"direct": lambda: ext.attn_backward_pack(*args, True, False, scratch),
                "query_owner": lambda: ext.attn_backward_pack(*args, True, True)}, reference, scratch
    return {"separate": lambda: ext.attn_backward_pack(*args, False),
            "direct": lambda: ext.attn_backward_pack(*args, True)}, reference, None


def _check(calls, reference, scratch):
    baseline, candidate = calls.values()
    control, direct = baseline(), candidate()
    repeat, ref = baseline(), reference()
    slices = [slice(i * 256, (i + 1) * 256) for i in range(3)]

    def errors(left, right):
        return {name: _tensor_error(left[..., sl], right[..., sl])["relative_l2"]
                for name, sl in zip(("q", "k", "v"), slices, strict=True)}

    change, noise, vs_flash = errors(direct, control), errors(repeat, control), errors(direct, ref)
    kv_equal = torch.equal(control[..., 256:], direct[..., 256:])
    passed = kv_equal and change["q"] < .001 and all(e < .03 for e in vs_flash.values())
    if scratch is not None:
        stable = torch.equal(direct, candidate())
        clean = torch.count_nonzero(scratch).item() == 0
        return {"packed_kv_bitwise_equal": kv_equal, "owner_repeat_bitwise_equal": stable,
                "atomic_scratch_restored": clean, "owner_vs_atomic": change, "atomic_repeat": noise,
                "owner_vs_torch_flash": vs_flash, "passed": passed and stable and clean}
    return {"packed_kv_bitwise_equal": kv_equal, "direct_vs_separate": change, "separate_repeat": noise,
            "direct_vs_torch_flash": vs_flash, "passed": passed}


def _profile_ranges(query_owner):
    calls, _, _ = _case(16, 1024, query_owner)
    for name, call in calls.items():
        graph, output = _capture(call)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        print("PROFILE_ARM", name, flush=True)
        torch.cuda.profiler.start()
        try:
            graph.replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        del output, graph


def _dram_bytes(ncu, query_owner):
    metrics = ("dram__bytes_read.sum", "dram__bytes_write.sum")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "traffic.csv"
        cmd = [ncu, "--replay-mode", "app-range", "--cache-control", "none", "--clock-control", "none",
               "--csv", "--page", "raw", "--print-units", "base", "--metrics", ",".join(metrics),
               "--log-file", str(path), sys.executable, "-m", "src.kernels.l40s.compare_attn_io", "--profile-ranges"]
        if query_owner:
            cmd.append("--query-owner")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=55)
        # Nsight may replay the application. Scope order is fixed in each execution.
        if res.returncode or not path.exists():
            raise RuntimeError(f"NCU failed ({res.returncode}): {res.stderr[-500:]} {res.stdout[-300:]}")
        text = path.read_text()
        rows = csv.reader(text.splitlines())
        header = next((r for r in rows if r and r[0] == "ID" and all(m in r for m in metrics)), None)
        if not header:
            raise ValueError(f"No DRAM counters: {text[-500:]}")
        cols = [header.index(m) for m in metrics]
        units = next(rows)
        if any(units[i].lower() != "byte" for i in cols):
            raise ValueError(f"Unexpected NCU counter units: {[units[i] for i in cols]}")
        samples = [[int(row[i].replace(",", "")) for i in cols] for row in rows if row and row[0].isdigit()]
        if len(samples) != 2 or any(min(sample) < 0 for sample in samples):
            raise ValueError(f"Expected two valid DRAM count ranges; got {samples}")
        return {arm: dict(zip(("read", "write"), sample, strict=True))
                for arm, sample in zip(_arms(query_owner), samples, strict=True)}


def compare(ncu=None, *, query_owner=False):
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected an L40S")
    checks = {"partial_tile_2x80": _check(*_case(2, 80, query_owner))}
    if query_owner:
        checks["single_tile_1x16"] = _check(*_case(1, 16, True))
    calls, ref, scratch = _case(16, 1024, query_owner)
    checks["16x1024"] = _check(calls, ref, scratch)
    result = {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "shape": [16, 4, 1024, 64],
        "scope": "Single block application, graph replay: causal attention backward, "
                 "inverse RoPE, packed dQKV. Synthetic Q/K/V; same precomputed softmax statistics. No optimizer.",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (*CUDA_SOURCES, *CUDA_HEADERS, Path(__file__))},
        "checks": checks, "timing": _timings(calls, repeats=12),
        "dram_bytes_per_replay": None,
    }
    if query_owner:
        result["scratch_bytes_per_arm"] = {"direct": scratch.numel() * scratch.element_size(), "query_owner": 0}
        result["scope"] += " Both arms pack K/V directly; atomic arm reuses already-zero scratch."
    else:
        result["eliminated_temporary_global_access_bytes"] = 2 * 2 * 16 * 1024 * 256 * 2
    if ncu:
        try:
            result["dram_bytes_per_replay"] = _dram_bytes(ncu, query_owner)
        except (ValueError, RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
            result["counter_error"] = str(exc)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncu", help="Optional Nsight Compute executable to measure warm DRAM read/write bytes")
    parser.add_argument("--query-owner", action="store_true", help="Compare atomic and query-owned dQ with direct K/V")
    parser.add_argument("--profile-ranges", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.profile_ranges:
        _profile_ranges(args.query_owner)
    else:
        result = compare(args.ncu, query_owner=args.query_owner)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
        raise SystemExit(0 if all(c["passed"] for c in result["checks"].values())
                         and "counter_error" not in result else 1)
