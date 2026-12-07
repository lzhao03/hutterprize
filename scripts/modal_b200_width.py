"""Compare width scaling of a BF16 training visit on one B200."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("hutter-b200-width")
image = modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.02-py3").entrypoint([])


@app.function(
    image=image,
    gpu="B200",
    cpu=2,
    memory=8192,
    timeout=180,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    serialized=True,
)
def measure(profile: bool = False) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    batch, length, head = 32, 1024, 64
    widths = [256, 512] if profile else [256, 384, 512]
    torch.manual_seed(42)
    device = torch.device("cuda")
    angles = torch.outer(
        torch.arange(length, device=device),
        10000 ** (-torch.arange(0, head, 2, device=device) / head),
    )
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()

    def rope(v: torch.Tensor) -> torch.Tensor:
        a, b = v[..., ::2], v[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def capture(d: int) -> tuple[Any, ...]:
        x = torch.randn(batch, length, d, device=device, requires_grad=True)
        dy = torch.randn_like(x)
        shapes = [(3 * d, d), (d, d), (4 * d, d), (d, 4 * d)]
        weights = [
            (torch.randn(n, k, device=device) / k**0.5).requires_grad_()
            for n, k in shapes
        ]
        biases = [torch.zeros(n, device=device) for n, _ in shapes]
        gamma = torch.ones(d, device=device)
        beta = torch.zeros_like(gamma)

        def forward() -> torch.Tensor:
            with (
                torch.autocast("cuda", torch.bfloat16, cache_enabled=False),
                sdpa_kernel(SDPBackend.CUDNN_ATTENTION),
            ):
                qkv = F.linear(
                    F.layer_norm(x, (d,), gamma, beta), weights[0], biases[0]
                )
                q, k, v = (
                    qkv.view(batch, length, 3, d // head, head)
                    .permute(2, 0, 3, 1, 4)
                    .unbind()
                )
                a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
                mid = (
                    x
                    + F.linear(
                        a.transpose(1, 2).reshape(batch, length, d),
                        weights[1],
                        biases[1],
                    ).float()
                )
                z = F.linear(
                    F.layer_norm(mid, (d,), gamma, beta), weights[2], biases[2]
                )
                return (
                    mid
                    + F.linear(
                        F.gelu(z, approximate="none"), weights[3], biases[3]
                    ).float()
                )

        for _ in range(3):
            ref = forward()
            ref_grads = torch.autograd.grad(ref, (x, *weights), dy)
        stream.synchronize()
        fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(fwd, stream=stream):
            out = forward()
        with torch.cuda.graph(bwd, stream=stream):
            grads = torch.autograd.grad(out, (x, *weights), dy)
        fwd.replay()
        bwd.replay()
        for observed, expected in zip((out, *grads), (ref, *ref_grads), strict=True):
            if not observed.isfinite().all().item():
                raise ValueError("Nonfinite captured output or gradient")
            error = (
                observed.detach() - expected.detach()
            ).norm() / expected.detach().norm()
            if error.item() > 0.01:
                raise ValueError(
                    f"Captured output or gradient mismatch at width {d}: {error.item()}"
                )
        return fwd, bwd, out, grads, x, weights, dy, biases, gamma, beta

    results: dict[str, Any] = {}
    with torch.cuda.stream(stream):
        arms = {d: capture(d) for d in widths}
        for d in widths:
            results[str(d)] = {"forward_us": [], "forward_backward_us": []}
        for r in range(27):
            for j in range(len(widths)):
                d = widths[(r + j) % len(widths)]
                fwd, bwd = arms[d][:2]
                start, mid, end = [
                    torch.cuda.Event(enable_timing=True) for _ in range(3)
                ]
                start.record()
                for _ in range(4):
                    fwd.replay()
                mid.record()
                for _ in range(4):
                    fwd.replay()
                    bwd.replay()
                end.record()
                end.synchronize()
                if r >= 3:
                    results[str(d)]["forward_us"].append(250 * start.elapsed_time(mid))
                    results[str(d)]["forward_backward_us"].append(
                        250 * mid.elapsed_time(end)
                    )
        if profile:
            import tempfile
            from collections import defaultdict
            from torch.profiler import ProfilerActivity, profile as torch_profile

            # Measure individual CUDA kernels in the same warmed graphs as the timing run.
            for d in widths:
                fwd, bwd = arms[d][:2]
                for label, graph in (("forward", fwd), ("backward", bwd)):
                    stream.synchronize()
                    with torch_profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                    ) as trace:
                        for _ in range(6):
                            graph.replay()
                        stream.synchronize()
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "trace.json"
                        trace.export_chrome_trace(str(path))
                        events = json.loads(path.read_text())["traceEvents"]
                    by_kernel = defaultdict(float)
                    calls = defaultdict(int)
                    for event in events:
                        if (
                            event.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")
                            and "dur" in event
                        ):
                            by_kernel[event["name"]] += event["dur"] / 6
                            calls[event["name"]] += 1
                    results[str(d)][label + "_kernels"] = [
                        {
                            "kernel": name,
                            "us_per_replay": us,
                            "calls_per_replay": calls[name] / 6,
                        }
                        for name, us in sorted(
                            by_kernel.items(), key=lambda pair: -pair[1]
                        )
                    ]
    for arm in results.values():
        arm["forward_median_us"] = statistics.median(arm["forward_us"])
        arm["forward_backward_median_us"] = statistics.median(
            arm["forward_backward_us"]
        )
    return {
        "batch": batch,
        "length": length,
        "head_dim": head,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "arms": results,
    }


@app.local_entrypoint()
def main(profile: bool = False) -> None:
    result = measure.remote(profile)
    name = "width-kernels" if profile else "width"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = (
        Path(__file__).resolve().parents[1]
        / "runs/byte_transformer"
        / f"b200-{name}-{stamp}"
        / "comparison.json"
    )
    path.parent.mkdir()
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        path,
        {
            d: (v["forward_median_us"], v["forward_backward_median_us"])
            for d, v in result["arms"].items()
        },
    )
