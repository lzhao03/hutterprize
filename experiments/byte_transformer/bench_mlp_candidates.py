"""Time one batch-16 MLP with and without CPU dispatch on a Modal L40S."""

import argparse
import copy
import json
import math
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch

from .model import ByteTransformer
from .ncu_traffic_audit import tensor_error


VARIANTS = ("original", "tile4", "tile8", "epilogue", "chain")
Outputs = tuple[torch.Tensor, ...]
Step = Callable[[], Outputs]


def _make_mlp(reference: ByteTransformer, name: str) -> torch.nn.Sequential:
    model = copy.deepcopy(reference)
    if name in ("tile4", "tile8"):
        from .tiled_mlp_pilot import enable_tiled_mlp

        enable_tiled_mlp(model, {"tile4": 4096, "tile8": 8192}[name])
    elif name == "epilogue":
        from .epilogue_mlp_pilot import enable_epilogue_mlp

        enable_epilogue_mlp(model)
    elif name == "chain":
        from .chain_mlp_pilot import enable_chain_mlp

        enable_chain_mlp(model)
    elif name != "original":
        raise ValueError(name)
    return model.blocks[0].ff


def _events(count: int) -> list[torch.cuda.Event]:
    return [torch.cuda.Event(enable_timing=True) for _ in range(count)]


def _make_step(
    mlp: torch.nn.Sequential, x: torch.Tensor, dy: torch.Tensor,
) -> Callable[[list[torch.cuda.Event] | None], Outputs]:
    forward = torch.compile(mlp, backend="inductor", fullgraph=True, dynamic=False)
    trainable = (x, mlp[0].weight, mlp[2].weight)

    def step(events: list[torch.cuda.Event] | None = None) -> Outputs:
        if events:
            events[0].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward(x)
        if events:
            events[1].record()
        grads = torch.autograd.grad(out, trainable, dy)
        if events:
            events[2].record()
        return (out.detach(), *grads)

    return step


def _check(outputs: Outputs, reference: Outputs) -> dict[str, dict[str, float | None]]:
    names = ("output", "dX", "dW_up", "dW_down")
    return {key: tensor_error(a, b) for key, a, b in zip(names, outputs, reference, strict=True)}


def _windows(functions: dict[str, Callable[[], object]]) -> dict[str, list[float]]:
    windows: dict[str, list[float]] = {arm: [] for arm in functions}
    for round_no in range(6):
        order = list(functions) if round_no % 2 == 0 else list(reversed(functions))
        for name in order:
            start, end = _events(2)
            start.record()
            for _ in range(16):
                functions[name]()
            end.record()
            end.synchronize()
            windows[name].append(start.elapsed_time(end) / 16)
    return windows


def _capture(step: Step) -> tuple[torch.cuda.CUDAGraph, Outputs]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fixed_outputs = step()
    graph.replay()
    torch.cuda.synchronize()
    return graph, fixed_outputs


def run(out: Path, graphs: bool) -> None:
    gpu = torch.cuda.get_device_name()
    if "L40S" not in gpu:
        raise RuntimeError(f"Expected an L40S, received {gpu}")
    torch.manual_seed(42)
    reference = ByteTransformer(context=1024, width=256, heads=4, layers=4, position_encoding="rope",
                                mixer="attention", loop_middle=True)
    for p in reference.parameters():
        p.requires_grad_(p.ndim == 2)
    shape = (16, 1024, 256)
    x = torch.randn(shape, device="cuda", requires_grad=True)
    dy = torch.randn(shape, device="cuda").bfloat16()
    models = {name: _make_mlp(reference, name).cuda() for name in VARIANTS}
    expected_state = reference.blocks[0].ff.state_dict()
    steps = {name: _make_step(mlp, x, dy) for name, mlp in models.items()}
    reference_out = steps["original"]()
    errors = {}
    for name, step in steps.items():
        errors[name] = _check(step(), reference_out)
        for _ in range(6):
            step()
    torch.cuda.synchronize()
    windows = _windows(steps)
    phase_ms = {}
    for name, step in steps.items():
        boundaries = [_events(3) for _ in range(24)]
        for events in boundaries:
            step(events)
        boundaries[-1][-1].synchronize()
        phase_ms[name] = {
            phase: median(row[i].elapsed_time(row[i + 1]) for row in boundaries)
            for i, phase in enumerate(("forward", "backward"))
        }
    result = {
        "gpu": gpu, "torch": str(torch.__version__), "seed": 42, "input_shape": shape,
        "scope": "One isolated MLP forward, input-gradient and both weight-gradients. Same fixed inputs, weights and upstream gradients for all arms. BF16 autocast, FP32 master weights, frozen biases, fullgraph Inductor. No optimizer, attention or data transfers timed.",
        "ordinary_windows_ms": windows, "ordinary_median_ms": {k: median(v) for k, v in windows.items()},
        "ordinary_phase_median_ms": phase_ms, "numerical_errors_vs_original": errors,
        "graph_windows_ms": {}, "graph_median_ms": {}, "graph_errors_vs_original": {}, "graph_failures": {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    save()
    if graphs:
        captured = {}
        for name, step in steps.items():
            try:
                graph, outputs = _capture(step)
                result["graph_errors_vs_original"][name] = _check(outputs, reference_out)
                captured[name] = (graph, outputs)
            except RuntimeError as error:
                result["graph_failures"][name] = str(error)
            save()
        graph_windows = _windows({name: graph.replay for name, (graph, _) in captured.items()})
        result["graph_windows_ms"] = graph_windows
        result["graph_median_ms"] = {k: median(v) for k, v in graph_windows.items()}
    for mlp in models.values():
        assert all(torch.equal(value.cpu(), expected_state[key]) for key, value in mlp.state_dict().items())
    result["weights_and_biases_unchanged"] = True
    assert all(math.isfinite(errors[name][key]["max_abs"]) for name in errors for key in errors[name])
    save()
    print("MLP_TIMINGS", json.dumps({"ordinary_ms": result["ordinary_median_ms"],
          "graph_ms": result["graph_median_ms"], "graph_failures": result["graph_failures"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    parser.add_argument("--no-graphs", action="store_true")
    args = parser.parse_args()
    run(args.out, not args.no_graphs)
