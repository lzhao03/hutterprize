"""Compare one fixed training schedule as a cooperative kernel or a CUDA graph of stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import matrix_parameters_and_freeze

from .verify_l40s import _tensor_error
from .wrapper import CUDA_HEADERS, CUDA_SOURCES, extract_model_tensors, load_extension, megakernel_loss_and_grads


SHAPE = (16, 1024)
ARMS = ("compiled_pytorch", "persistent", "staged")


def _compare(outputs, reference, grad_names, *, same_stages):
    loss, logits, grads = outputs
    ref_loss, ref_logits, ref_grads = reference
    loss_error = abs(loss.item() - ref_loss.item())
    logits_error = _tensor_error(logits, ref_logits)["relative_l2"]
    grad_errors = {
        name: _tensor_error(g, ref)["relative_l2"]
        for name, g, ref in zip(grad_names, grads, ref_grads, strict=True)
    }
    # Identical tiles: forward has no inter-CTA floating-point reductions until CE.
    # CE and matrix gradients include atomic additions, whose ordering can vary.
    passed = (
        len(grad_errors) == 17
        and loss_error < (1e-4 if same_stages else 5e-4)
        and (torch.equal(logits, ref_logits) if same_stages else logits_error < 5e-3)
        and all(err < (1e-4 if same_stages else 0.03) for err in grad_errors.values())
    )
    return dict(passed=passed, loss_abs_diff=loss_error, logits_relative_l2=logits_error,
                grads_relative_l2=grad_errors)


def _capture(fn):
    """Warm up off the default stream; return a replay and its live output buffers."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    return graph, outputs


def compare(checkpoint: Path, wave: int) -> dict:
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("This comparison requires an NVIDIA L40S")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ByteTransformer(**ck["config"]).cuda().train()
    model.load_state_dict(ck["model"], strict=True)
    matrix_parameters_and_freeze(model)
    params = extract_model_tensors(model)[-1]
    names = {id(p): name for name, p in model.named_parameters()}
    grad_names = [names[id(p)] for p in params]
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    rng = torch.Generator(device="cuda").manual_seed(1000 + SHAPE[0] * 31 + SHAPE[1])
    x, y = [torch.randint(256, SHAPE, device="cuda", generator=rng) for _ in range(2)]

    def step(arm, debug):
        if arm in ("eager", "compiled_pytorch"):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = (compiled if arm == "compiled_pytorch" else model)(x)
                loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
            loss.backward()
        else:
            loss, logits = megakernel_loss_and_grads(
                model, x, y, wave_size=wave, return_logits=debug, execution=arm
            )
        if debug:
            return loss.detach(), logits.detach(), tuple(p.grad.detach() for p in params)
        return loss.detach()

    # Capture debug graphs on other targets, then replay them on the reference batch.
    # This also checks that counts and gradients reset on replay, rather than accumulate.
    targets = y.clone()
    y.fill_(-100)
    debug = {arm: _capture(lambda a=arm: step(a, True)) for arm in ARMS[1:]}
    for arm, (graph, (loss, _, grads)) in debug.items():
        graph.replay()
        if not loss.isnan().item() or any(g.count_nonzero().item() for g in grads):
            raise RuntimeError(f"{arm}: all-padding graph replay must yield NaN loss and zero gradients")
    y.copy_(targets)
    reference = step("eager", True)
    for graph, _ in debug.values():
        graph.replay()
    parity = {
        arm + "_vs_eager": _compare(outputs, reference, grad_names, same_stages=False)
        for arm, (_, outputs) in debug.items()
    }
    parity["staged_vs_persistent"] = _compare(
        debug["staged"][1], debug["persistent"][1], grad_names, same_stages=True
    )
    del debug, reference, graph

    # No debug-logit export in timed arms. All three replay one graph from the host.
    timed = {arm: _capture(lambda a=arm: step(a, False)) for arm in ARMS}
    for graph, _ in timed.values():
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    samples = {arm: [] for arm in ARMS}
    repeats = 5
    for window in range(6):
        shift = window % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                timed[arm][0].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) / repeats)
    if not all(math.isfinite(loss.item()) for _, loss in timed.values()):
        raise FloatingPointError("Nonfinite loss during timing")
    return {
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "checkpoint": checkpoint.name, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "cuda_sources_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (*CUDA_SOURCES, *CUDA_HEADERS)
        },
        "shape": SHAPE, "wave_size": wave, "seed": 1000 + SHAPE[0] * 31 + SHAPE[1],
        "workspace_bytes_per_cuda_arm": load_extension().workspace_bytes(wave, SHAPE[1]),
        "scope": "Graph replay, synthetic bytes, forward + mean CE + matrix gradients; no optimizer",
        "parity": parity, "replays_per_window": repeats, "window_ms_per_step": samples,
        "median_ms": {arm: median(ms) for arm, ms in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--wave-size", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--out", type=Path, help="Optional new JSON file")
    args = parser.parse_args()
    report = compare(args.checkpoint, args.wave_size)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(text + "\n")
    print(text, flush=True)
    raise SystemExit(0 if all(check["passed"] for check in report["parity"].values()) else 1)


if __name__ == "__main__":
    main()
