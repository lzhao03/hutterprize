"""Test output ownership for MLP dX on L40S, both in isolation and in the full step."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import matrix_parameters_and_freeze

from .compare_schedules import SHAPE, _capture, _compare
from .verify_l40s import _tensor_error
from .wrapper import CUDA_HEADERS, CUDA_SOURCES, extract_model_tensors, load_extension, megakernel_loss_and_grads


def _mm32(a, b):
    # Same BF16 inputs and FP32 output as the owner GEMM; not a BF16-result mm plus cast.
    return torch.ops.aten.mm.dtype(a, b, torch.float32)


def _timings(calls, repeats):
    graphs = {name: _capture(fn) for name, fn in calls.items()}
    names = tuple(graphs)
    for graph, _ in graphs.values():
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    windows = {name: [] for name in names}
    for i in range(2 * len(names)):
        shift = i % len(names)
        for name in names[shift:] + names[:shift]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graphs[name][0].replay()
            end.record()
            end.synchronize()
            windows[name].append(start.elapsed_time(end) / repeats)
    return {"window_ms_per_call": windows, "median_ms": {k: median(v) for k, v in windows.items()},
            "calls_per_window": repeats}


@torch.no_grad()
def _tail_check(ext):
    # Different column permutations per panel make tile/stride swaps observable.
    rows = 80
    rng = torch.Generator(device="cuda").manual_seed(1853)
    h, dy = [torch.randn((rows, 256), device="cuda", generator=rng).bfloat16() for _ in range(2)]
    k = torch.arange(1024, device="cuda")
    up = torch.zeros(1024, 256, device="cuda", dtype=torch.bfloat16)
    down = torch.zeros_like(up.T, memory_format=torch.contiguous_format)
    up[k, (k * 13 + k // 256) % 256] = 1
    down[(k * 17 + k // 256) % 256, k] = 1
    bias = (k.remainder(9) - 4).float() / 8
    z = (h.float() @ up.float().T + bias).bfloat16().float()
    da = dy.float() @ down.float()
    dz_ref = torch.ops.aten.gelu_backward(da, z, approximate="none").bfloat16()
    dx_ref = dz_ref.float() @ up.float()
    expected = (dz_ref, dx_ref, dz_ref.float().T @ h.float(), dy.float().T @ F.gelu(z).bfloat16().float())
    dz, dw_up, dw_dn = ext.mlp_backward_parts(h, dy, up, bias, down, True)
    actual = (dz, ext.mlp_owner_dx(dz, up), dw_up, dw_dn)
    errors = {k: _tensor_error(a, b)["relative_l2"] for k, a, b in
              zip(("dz", "dx", "dw_up", "dw_down"), actual, expected, strict=True)}
    return {"rows": rows, "relative_l2": errors, "passed": all(e < 1e-4 for e in errors.values())}


def compare(checkpoint: Path, *, full=False):
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("This experiment requires an NVIDIA L40S")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ext = load_extension()
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = ByteTransformer(**ck["config"]).cuda().train()
    model.load_state_dict(ck["model"], strict=True)
    matrix_parameters_and_freeze(model)
    params = extract_model_tensors(model)[-1]
    names = {id(p): n for n, p in model.named_parameters()}
    names = [names[id(p)] for p in params]
    rng = torch.Generator(device="cuda").manual_seed(2520)
    x, y = [torch.randint(256, SHAPE, device="cuda", generator=rng) for _ in range(2)]
    up, _, down = model.blocks[0].ff
    saved = {}

    def capture_h(module, args):
        saved["h"] = args[0].detach().reshape(-1, 256).bfloat16().contiguous()

    def capture_dy(module, args, output):
        def save(grad):
            saved["dy"] = grad.detach().reshape(-1, 256).bfloat16().contiguous()
        output.register_hook(save)

    def ref_step(forward):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        loss.backward()
        return loss.detach(), logits.detach()

    # Block 0 is visited exactly once. Use its real normalized input and incoming
    # gradient, not independent Gaussian matrices with an unrelated loss scale.
    with up.register_forward_pre_hook(capture_h), down.register_forward_hook(capture_dy):
        loss, logits = ref_step(model)
    reference = loss, logits, tuple(p.grad.detach() for p in params)
    weights = up.weight.detach().bfloat16(), up.bias.detach(), down.weight.detach().bfloat16()
    args = saved["h"], saved["dy"], *weights

    def parts(materialize):
        return ext.mlp_backward_parts(*args, materialize)

    def split(use_library):
        dz, du, dd = parts(True)
        dx = _mm32(dz, weights[0]) if use_library else ext.mlp_owner_dx(dz, weights[0])
        return dx, du, dd

    tail = _tail_check(ext)
    atomic = parts(False)
    dz, du, dd = parts(True)
    dx = ext.mlp_owner_dx(dz, weights[0])
    dx_library = _mm32(dz, weights[0])
    dx_ref = _tensor_error(dx, dx_library)["relative_l2"]
    errors = {n: _tensor_error(a, b)["relative_l2"] for n, a, b in
              zip(("dx", "dw_up", "dw_down"), (dx, du, dd), atomic, strict=True)}
    micro_check = {"owner_vs_library_dx_relative_l2": dx_ref, "owner_vs_atomic_relative_l2": errors,
                   "passed": dx_ref < 1e-4 and all(e < 1e-4 for e in errors.values())}
    micro = _timings({"atomic": lambda: parts(False), "owner": lambda: split(False),
                      "library": lambda: split(True)}, repeats=15)
    dx_only = _timings({"owner": lambda: ext.mlp_owner_dx(dz, weights[0]),
                        "library": lambda: _mm32(dz, weights[0])}, repeats=30)

    report = {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "shape": SHAPE, "wave": 16,
        "seed": 2520, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (*CUDA_SOURCES, *CUDA_HEADERS, Path(__file__))},
        "scope": "Graph replays, synthetic bytes, no optimizer. Micro includes recomputation, dW and dX; "
                 "both split arms include writing and reading BF16 dZ, plus output initialization.",
        "tail_check": tail, "micro_parity": micro_check, "mlp_backward": micro, "dx_only": dx_only,
        "workspace_bytes": {
            "atomic": ext.workspace_bytes(16, 1024), "owner": ext.workspace_bytes_owner(16, 1024)},
    }
    if not full:
        return report

    def staged(execution, debug=False):
        out, log = megakernel_loss_and_grads(model, x, y, wave_size=16, execution=execution, return_logits=debug)
        return (out, log, tuple(p.grad.detach() for p in params)) if debug else out

    base = staged("staged", True)
    owner = staged("staged_owner", True)
    report["full_parity"] = {
        "atomic_vs_eager": _compare(base, reference, names, same_stages=False),
        "owner_vs_eager": _compare(owner, reference, names, same_stages=False),
        "owner_vs_atomic": _compare(owner, base, names, same_stages=True),
        "atomic_repeat_vs_atomic": _compare(staged("staged", True), base, names, same_stages=True),
    }
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    report["full_step"] = _timings({"compiled_pytorch": lambda: ref_step(compiled)[0],
                                  "staged_atomic": lambda: staged("staged"),
                                  "staged_owner": lambda: staged("staged_owner")}, repeats=5)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Optional new JSON file")
    parser.add_argument("--full", action="store_true", help="Also compile and time the full training step")
    args = parser.parse_args()
    result = compare(args.checkpoint, full=args.full)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as file:
            file.write(text + "\n")
    print(text, flush=True)
    raise SystemExit(0 if result["tail_check"]["passed"] and result["micro_parity"]["passed"]
                     and all(p["passed"] for p in result.get("full_parity", {}).values()) else 1)


if __name__ == "__main__":
    main()
