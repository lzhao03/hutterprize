"""Time BF16 training forwards on one B200 using NVIDIA's packaged libraries."""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import modal

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "nvcr.io/nvidia/pytorch:25.02-py3"
app = modal.App("hutter-b200-library-mlp")
image = modal.Image.from_registry(IMAGE).entrypoint([])


@app.function(
    image=image,
    gpu="B200",
    cpu=2,
    memory=8192,
    timeout=180,
    retries=0,
    scaledown_window=2,
    serialized=True,
    max_containers=1,
)
def measure(visit: bool = False) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from importlib.metadata import PackageNotFoundError, version

    start = perf_counter()
    torch.manual_seed(219)
    bf = torch.bfloat16
    cuda = "cuda"
    x = torch.randn(32768, 256, device=cuda, requires_grad=True)
    xb = x.detach().to(bf).requires_grad_()
    w1 = (torch.randn(1024, 256, device=cuda) / 16).to(bf).requires_grad_()
    w2 = (torch.randn(256, 1024, device=cuda) / 32).to(bf).requires_grad_()
    b1 = (torch.randn(1024, device=cuda) / 16).to(bf).requires_grad_()
    b2 = (torch.randn(256, device=cuda) / 32).to(bf).requires_grad_()
    gamma = torch.ones(256, device=cuda, requires_grad=True)
    beta = torch.zeros_like(gamma, requires_grad=True)

    def norm() -> torch.Tensor:
        return F.layer_norm(x, (256,), gamma, beta, eps=1e-5).to(bf)

    def plain(v: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(F.linear(v, w1, b1), approximate="none"), w2, b2)

    def full_ref() -> torch.Tensor:
        return plain(norm()).float() + x

    def discrepancy(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
        delta = a.detach().float() - b.detach().float()
        return {
            "rel_l2": (delta.norm() / b.detach().float().norm()).item(),
            "max_abs": delta.abs().max().item(),
        }

    with torch.no_grad():
        references = {"bare": plain(xb), "full": full_ref(), "norm_mlp": plain(norm())}
    specs: dict[str, tuple[Callable[[], torch.Tensor], str, torch.Tensor]] = {
        "torch_exact_bare": (lambda: plain(xb), "bare", xb),
        "torch_exact_full": (full_ref, "full", x),
    }
    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "image": IMAGE,
        "rows": 32768,
        "errors": {},
        "arms": {},
    }
    for name in ("apex", "transformer-engine"):
        try:
            report[name + "_version"] = version(name)
        except PackageNotFoundError:
            pass
    try:
        from apex.fused_dense import FusedDenseGeluDense

        apex = FusedDenseGeluDense(256, 1024, 256).to(device=cuda, dtype=bf).train()
        with torch.no_grad():
            for p, value in zip(
                (apex.weight1, apex.bias1, apex.weight2, apex.bias2),
                (w1, b1, w2, b2),
                strict=True,
            ):
                p.copy_(value)
        specs["apex_bare"] = (lambda: apex(xb), "bare", xb)
        specs["apex_full"] = (lambda: apex(norm()).float() + x, "full", x)
    except Exception as exc:
        report["errors"]["apex_setup"] = repr(exc)
    try:
        import transformer_engine.pytorch as te

        module = te.LayerNormMLP(
            256, 1024, eps=1e-5, activation="gelu", params_dtype=bf, device=cuda
        ).train()
        with torch.no_grad():
            for name, value in (
                ("fc1_weight", w1),
                ("fc1_bias", b1),
                ("fc2_weight", w2),
                ("fc2_bias", b2),
                ("layer_norm_weight", gamma),
                ("layer_norm_bias", beta),
            ):
                getattr(module, name).copy_(value)
        specs["te_norm_mlp"] = (lambda: module(xb), "norm_mlp", xb)
        specs["te_full"] = (lambda: module(x.to(bf)).float() + x, "full", x)
    except Exception as exc:
        report["errors"]["te_setup"] = repr(exc)

    if visit:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        batch, length, heads, dim = 32, 1024, 4, 64

        def weight(n: int) -> torch.Tensor:
            return (torch.randn(n, 256, device=cuda) / 16).to(bf).requires_grad_()

        wqkv, wo = weight(768), weight(256)
        bqkv = torch.zeros(768, device=cuda, dtype=bf, requires_grad=True)
        bo = torch.zeros_like(b2, requires_grad=True)
        angles = torch.outer(
            torch.arange(length, device=cuda),
            10000 ** (-torch.arange(0, dim, 2, device=cuda) / dim),
        )
        cos, sin = angles.cos().to(bf), angles.sin().to(bf)
        mask = torch.ones(length, length, device=cuda, dtype=torch.bool).triu(1)

        def rotate(v: torch.Tensor) -> torch.Tensor:
            even, odd = v[..., ::2], v[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2)

        def qkv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            q, k, v = (
                F.linear(norm(), wqkv, bqkv)
                .view(batch, length, 3, heads, dim)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            return rotate(q), rotate(k), v

        def attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            backend: SDPBackend | None,
        ) -> torch.Tensor:
            if backend is not None:
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True)
            flat = (batch * heads, length, dim)
            scores = torch.baddbmm(
                q.new_empty(()),
                q.reshape(flat),
                k.reshape(flat).transpose(1, 2),
                beta=0,
                alpha=dim**-0.5,
            )
            probs = scores.masked_fill(mask, float("-inf")).softmax(-1)
            return torch.bmm(probs, v.reshape(flat)).view(batch, heads, length, dim)

        def forward_visit(backend: SDPBackend | None) -> torch.Tensor:
            a = attention(*qkv(), backend).transpose(1, 2).reshape(-1, heads * dim)
            mid = x + F.linear(a, wo, bo).float()
            h = F.layer_norm(mid, (256,), gamma, beta).to(bf)
            return mid + plain(h).float()

        with torch.no_grad():
            q0, k0, v0 = (v.detach().requires_grad_() for v in qkv())
            references["attention"] = attention(q0, k0, v0, None)
            references["visit"] = forward_visit(None)
            references["qkv_gemm"] = F.linear(xb, wqkv)
            references["out_gemm"] = F.linear(xb, wo)
        specs = {
            "qkv_gemm": (lambda: F.linear(xb, wqkv), "qkv_gemm", xb),
            "out_gemm": (lambda: F.linear(xb, wo), "out_gemm", xb),
            "dense_attention": (lambda: attention(q0, k0, v0, None), "attention", q0),
            "flash_attention": (
                lambda: attention(q0, k0, v0, SDPBackend.FLASH_ATTENTION),
                "attention",
                q0,
            ),
            "cudnn_attention": (
                lambda: attention(q0, k0, v0, SDPBackend.CUDNN_ATTENTION),
                "attention",
                q0,
            ),
            "cudnn_visit": (
                lambda: forward_visit(SDPBackend.CUDNN_ATTENTION),
                "visit",
                x,
            ),
            "dense_visit": (lambda: forward_visit(None), "visit", x),
            "flash_visit": (
                lambda: forward_visit(SDPBackend.FLASH_ATTENTION),
                "visit",
                x,
            ),
        }

    graphs: dict[str, tuple[Any, torch.Tensor]] = {}
    # A dedicated non-default stream is also used for eager warmup before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, (fn, scope, grad_input) in specs.items():
            try:
                y = fn()
                error = discrepancy(y, references[scope])
                (dx,) = torch.autograd.grad(y, grad_input, torch.ones_like(y))
                if not dx.isfinite().all().item() or error["rel_l2"] > 0.03:
                    raise ValueError(f"numerical check failed: {error}")
                del dx, y
                for _ in range(4):
                    fn()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = fn()
                graph.replay()
                replay_error = discrepancy(out, references[scope])
                if not replay_error["rel_l2"] <= 0.03:
                    raise ValueError(f"replay check failed: {replay_error}")
                graphs[name] = (graph, out)
                report["arms"][name] = {
                    "scope": scope,
                    "relative_to_exact_reference": replay_error,
                    "samples_us": [],
                }
            except Exception as exc:
                report["errors"][name] = repr(exc)
        names = list(graphs)
        for r in range(36):
            for j in range(len(names)):
                name = names[(r + j) % len(names)]
                g = graphs[name][0]
                first, last = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                first.record()
                for _ in range(4):
                    g.replay()
                last.record()
                last.synchronize()
                if r >= 4:
                    report["arms"][name]["samples_us"].append(
                        250 * first.elapsed_time(last)
                    )
    torch.cuda.synchronize()
    for arm in report["arms"].values():
        arm["median_us"] = statistics.median(arm["samples_us"])
    report["gpu_function_seconds"] = perf_counter() - start
    return report


@app.local_entrypoint()
def main(visit: bool = False) -> None:
    result = measure.remote(visit)
    kind = "visit" if visit else "mlp"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = (
        ROOT
        / "runs/byte_transformer"
        / f"b200-library-{kind}-{stamp}"
        / "comparison.json"
    )
    dest.parent.mkdir()
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        dest,
        {k: a["median_us"] for k, a in result["arms"].items()},
        result["errors"],
        flush=True,
    )
