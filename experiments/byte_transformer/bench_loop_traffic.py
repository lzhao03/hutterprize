"""L40S streaming-activation and forward-projection timings at loop width 256."""

import json
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from torch import Tensor


SLOTS = 8
WINDOWS = 7
REPETITIONS = 32


def window_times(operations: dict[str, Callable[[int], object]]) -> dict[str, list[float]]:
    # Visit all buffers and warm every implementation (including Inductor) before timing.
    for fn in operations.values():
        for index in range(SLOTS * 2):
            fn(index % SLOTS)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {name: [] for name in operations}
    names = list(operations)
    for window in range(WINDOWS):
        rotation = window % len(names)
        for name in names[rotation:] + names[:rotation]:
            fn = operations[name]
            start.record()
            for index in range(REPETITIONS):
                fn(index % SLOTS)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / REPETITIONS)
    return samples


def gelu_into(x: Tensor, out: Tensor) -> Tensor:
    return out.copy_(F.gelu(x, approximate="none"))


def activation_times() -> dict[str, object]:
    shape = (16 * 1024, 1024)
    sources = [torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(SLOTS)]
    destinations = [torch.empty_like(x) for x in sources]
    compiled = torch.compile(gelu_into, fullgraph=True, dynamic=False)
    compiled(sources[0], destinations[0])
    torch.testing.assert_close(destinations[0], F.gelu(sources[0]), rtol=0.01, atol=0.0001)
    samples = window_times({
        "d2d_copy": lambda i: destinations[i].copy_(sources[i]),
        "elementwise_negate": lambda i: torch.neg(sources[i], out=destinations[i]),
        "exact_gelu_compiled": lambda i: compiled(sources[i], destinations[i]),
    })
    logical_bytes = 2 * sources[0].numel() * sources[0].element_size()
    return dict(
        shape=shape, logical_bytes_per_call=logical_bytes, rotating_buffer_bytes=logical_bytes * SLOTS,
        median_ms={name: median(ms) for name, ms in samples.items()},
        logical_gb_per_second={name: logical_bytes / (median(ms) * 1e6) for name, ms in samples.items()},
        windows_ms=samples,
    )


def projection_times(batch: int, in_features: int, out_features: int) -> dict[str, object]:
    m = batch * 1024
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    sources = [torch.randn(m, in_features, **kwargs) for _ in range(SLOTS)]
    destinations = [torch.empty(m, out_features, **kwargs) for _ in range(SLOTS)]
    weight_t = torch.randn(out_features, in_features, **kwargs).T
    bias = torch.randn(out_features, **kwargs)
    samples = window_times({
        "linear": lambda i: torch.addmm(bias, sources[i], weight_t, out=destinations[i]),
    })["linear"]
    ms = median(samples)
    return dict(batch=batch, m=m, k=in_features, n=out_features, median_ms=ms, windows_ms=samples,
                us_per_byte_position=ms * 1000 / m,
                effective_tflops=2 * m * in_features * out_features / (ms * 1e9))


@torch.inference_mode()
def run(out: Path) -> dict[str, object]:
    props = torch.cuda.get_device_properties(0)
    if "L40S" not in props.name:
        raise ValueError(f"Expected an L40S; got {props.name}")
    torch.manual_seed(42)
    activation = activation_times()
    projections = [projection_times(batch, k, n) for batch in (16, 32, 64)
                   for k, n in ((256, 1024), (1024, 256))]
    result = dict(gpu=props.name, torch=str(torch.__version__), l2_bytes=getattr(props, "L2_cache_size", None),
                  device_memory_bytes=props.total_memory, dtype="bfloat16", width=256, context=1024,
                  rotating_pairs=SLOTS, windows=WINDOWS, calls_per_window=REPETITIONS,
                  methodology="Preallocated GPU-resident tensors. Inputs and outputs rotate while each projection reuses its weight. CUDA-event window medians exclude initialization and compilation. Logical bandwidth counts one tensor read and one tensor write per activation or copy; no DRAM hardware counters.",
                  activation=activation, forward_gemms=projections)
    (out / "timings.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
