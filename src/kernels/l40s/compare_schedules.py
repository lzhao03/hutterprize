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
COMBINED_ARMS = (*ARMS, "staged_owner", "staged_combined", "persistent_combined")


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


def compare(checkpoint: Path, wave: int, *, combined: bool = False, split: bool = False, retiled: bool = False) -> dict:
    if sum((combined, split, retiled)) > 1:
        raise ValueError("Choose one comparison per run")
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name():
        raise RuntimeError("This comparison requires an NVIDIA L40S")
    arms = COMBINED_ARMS if combined else ARMS
    paired_modes: tuple[str, ...] = ()
    if retiled:
        paired_modes = ("split", "paired", "retiled")
    elif split:
        paired_modes = ("combined", "split")
    if paired_modes:
        arms = ("compiled_pytorch",) + tuple(
            f"{launch}_{mode}" for mode in paired_modes for launch in ("staged", "persistent")
        )
    if combined or paired_modes:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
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

    def step(arm, debug, tokens=x, targets=y, wave_size=wave):
        if arm in ("eager", "compiled_pytorch"):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = (compiled if arm == "compiled_pytorch" else model)(tokens)
                loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)
            loss.backward()
        else:
            loss, logits = megakernel_loss_and_grads(
                model, tokens, targets, wave_size=wave_size, return_logits=debug, execution=arm
            )
        if debug:
            return loss.detach(), logits.detach(), tuple(p.grad.detach() for p in params)
        return loss.detach()

    # Capture debug graphs on other targets, then replay them on the reference batch.
    # This also checks that counts and gradients reset on replay, rather than accumulate.
    targets = y.clone()
    y.fill_(-100)
    debug = {arm: _capture(lambda a=arm: step(a, True)) for arm in arms[1:]}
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
    if paired_modes:
        for mode in paired_modes:
            staged, persistent = f"staged_{mode}", f"persistent_{mode}"
            parity[f"{persistent}_vs_{staged}"] = _compare(
                debug[persistent][1], debug[staged][1], grad_names, same_stages=True
            )
        control = f"staged_{paired_modes[0]}"
        for mode in paired_modes[1:]:
            candidate = f"staged_{mode}"
            parity[f"{candidate}_vs_{control}"] = _compare(
                debug[candidate][1], debug[control][1], grad_names, same_stages=False
            )
        # Replay after a batch with real gradients to catch stale scratch or reduction state.
        y.fill_(-100)
        padding_replay = {}
        for arm, (graph, (loss, _, grads)) in debug.items():
            graph.replay()
            padding_replay[arm] = loss.isnan().item() and all(g.count_nonzero().item() == 0 for g in grads)
        y.copy_(targets)
        parity["all_padding_replay_after_valid_batch"] = {"passed": all(padding_replay.values()), "by_arm": padding_replay}
    else:
        parity["staged_vs_persistent"] = _compare(
            debug["staged"][1], debug["persistent"][1], grad_names, same_stages=True
        )
    if combined:
        # Hold MLP dX fixed to isolate dQ; then hold both tile choices fixed to isolate scheduling.
        for arm, control in (("staged_combined", "staged_owner"), ("persistent_combined", "staged_combined")):
            parity[f"{arm}_vs_{control}"] = _compare(debug[arm][1], debug[control][1], grad_names, same_stages=True)
        # The strict cross-arm threshold can be smaller than run-to-run noise from other atomic reductions.
        first = tuple(g.clone() for g in debug["staged_owner"][1][2])
        debug["staged_owner"][0].replay()
        loss, logits, grads = debug["staged_owner"][1]
        control_repeat_grad_l2 = {name: _tensor_error(g, prev)["relative_l2"] for name, g, prev in
                                  zip(grad_names, grads, first, strict=True)}
        del loss, logits, grads, first
    del debug, reference, graph
    if combined or paired_modes:
        # Exercise workspace reuse across waves, a partial attention tile, and nonuniform valid-target counts.
        small_x = x[:2, :80].contiguous()
        small_y = y[:2, :80].clone()
        small_y[0, ::2] = -100
        small_reference = step("eager", True, small_x, small_y, 1)
        small_arms = arms[1:] if paired_modes else ("staged_owner", "staged_combined", "persistent_combined")
        multiwave = {a: _compare(step(a, True, small_x, small_y, 1), small_reference, grad_names, same_stages=False)
                     for a in small_arms}
        del small_reference

    # No debug-logit export in timed arms. Each replays one graph from the host.
    timed = {arm: _capture(lambda a=arm: step(a, False)) for arm in arms}
    for graph, _ in timed.values():
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    samples = {arm: [] for arm in arms}
    repeats = 5
    for window in range(2 * len(arms)):
        shift = window % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                timed[arm][0].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) / repeats)
    if not all(math.isfinite(loss.item()) for _, loss in timed.values()):
        raise FloatingPointError("Nonfinite loss during timing")
    result = {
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
    if combined or paired_modes:
        ext = load_extension()
        result.update(
            method_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            arms=arms,
            two_wave_2x80_vs_eager=multiwave,
            bf16_reduced_precision_reduction=False, tf32=False,
        )
        workspace = {"combined": ext.workspace_bytes_combined, "owner": ext.workspace_bytes_owner}
        for mode in paired_modes:
            workspace[mode] = getattr(ext, f"workspace_bytes_{mode}")
        result["workspace_bytes_by_mode"] = {
            arm: workspace.get(arm.split("_")[-1], ext.workspace_bytes)(wave, SHAPE[1]) for arm in arms[1:]
        }
        del result["workspace_bytes_per_cuda_arm"]
    if combined:
        result["mlp_only_repeat_grad_relative_l2"] = control_repeat_grad_l2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--wave-size", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--out", type=Path, help="Optional new JSON file")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--combined", action="store_true", help="Also benchmark MLP-only and both combined schedules")
    modes.add_argument("--split", action="store_true", help="Compare staged and persistent split schedules to combined")
    modes.add_argument("--retiled", action="store_true", help="Compare staged and persistent retiled schedules to split")
    args = parser.parse_args()
    report = compare(args.checkpoint, args.wave_size, combined=args.combined, split=args.split, retiled=args.retiled)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(text + "\n")
    print(text, flush=True)
    checks = [*report["parity"].values(), *report.get("two_wave_2x80_vs_eager", {}).values()]
    raise SystemExit(0 if all(check["passed"] for check in checks) else 1)


if __name__ == "__main__":
    main()
