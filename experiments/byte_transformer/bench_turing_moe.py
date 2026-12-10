"""Compare dense and top-1 MoE training on the same laptop RoPE loop."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .fused_anvil_pilot import enable_fused_anvil
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train_turing_loop import Corpus, model_flops_per_byte, save_json
from .turing_attention import enable_turing_attention_backward
from .turing_moe import (
    EXPERTS, Top1ExpertMLP, _CuBLASExperts, _CutlassExpertLinear, _CutlassExpertMLP,
    _ExpertLinear, _PermuteRows, _pack_routes,
)
from .turing_weight_grad import enable_turing_split_weight_grad


BATCH_SIZE = 16
WARMUP_STEPS = 8
WINDOWS = 4
STEPS_PER_WINDOW = 12


def check_linear(linear=_ExpertLinear) -> dict:
    errors = {}
    for widths in ((256, 1024), (1024, 256)):
        channels, features = widths
        sizes = (17, 0, 93, 63)
        offsets = torch.tensor((0, 17, 17, 110, 173), dtype=torch.int32, device="cuda")
        x = torch.randn((sum(sizes), channels), dtype=torch.float16, device="cuda").requires_grad_()
        w = torch.randn((EXPERTS, features, channels), dtype=torch.float16, device="cuda")
        w.mul_(0.05).requires_grad_()
        result = linear.apply(x, w, offsets)
        reference = torch.cat([F.linear(part, weight)
                               for part, weight in zip(x.split(sizes), w, strict=True)])
        dy = torch.randn_like(result)
        actual = (result, *torch.autograd.grad(result, (x, w), dy))
        expected = (reference, *torch.autograd.grad(reference, (x, w), dy))
        shape_errors = {}
        for label, got, want in zip(("forward", "input_grad", "weight_grad"), actual, expected, strict=True):
            relative_l2 = ((got.float() - want.float()).norm() / want.float().norm()).item()
            assert relative_l2 < 0.001
            shape_errors[label] = relative_l2
        errors[f"{channels}_to_{features}"] = shape_errors
    return errors


def check_expert_mlp(backend: str) -> dict:
    opts = {"device": "cuda", "dtype": torch.float16}
    sizes = (17, 0, 2053, 41)
    offsets = torch.tensor((0, 17, 17, 2070, 2111), dtype=torch.int32, device="cuda")
    x = torch.randn((sum(sizes), 256), **opts).requires_grad_()
    up = (torch.randn((4, 1024, 256), **opts) * 0.03).requires_grad_()
    down = (torch.randn((4, 256, 1024), **opts) * 0.03).requires_grad_()
    b1 = torch.randn(1024, **opts) * 0.03
    b2 = torch.randn(256, **opts) * 0.03
    reference = torch.cat([F.linear(F.gelu(F.linear(part, w1, b1)), w2, b2)
                           for part, w1, w2 in zip(x.split(sizes), up, down, strict=True)])
    args = (x, up, b1, down, b2, offsets)
    if backend == "cutlass_gelu":
        actual = _CutlassExpertMLP.apply(*args)
    else:
        actual = _CuBLASExperts.apply(*args, backend == "cublas_splitk")
    dy = torch.randn_like(reference)
    parameters = (x, up, down)
    received = (actual, *torch.autograd.grad(actual, parameters, dy))
    expected = (reference, *torch.autograd.grad(reference, parameters, dy))
    errors = {}
    for name, got, want in zip(("output", "dx", "d_up", "d_down"), received, expected, strict=True):
        relative_l2 = ((got.float() - want.float()).norm() / want.float().norm()).item()
        assert relative_l2 < 0.001
        errors[name] = relative_l2
    return errors


def check_routes() -> None:
    for size in (319, 65536):
        rows = torch.arange(size, device="cuda")
        expert = (rows * 31 // 7) % 3  # An empty expert and ragged tile boundaries.
        order, inverse, offsets = _pack_routes(expert)
        assert torch.equal(order, expert.argsort(stable=True))
        assert torch.equal(order[inverse], rows)
        assert torch.equal(offsets[1:] - offsets[:-1], torch.bincount(expert, minlength=EXPERTS))
        x = torch.randn((size, 16), device="cuda", dtype=torch.float16, requires_grad=True)
        grad = torch.randn_like(x)
        for permutation, reverse in ((order, inverse), (inverse, order)):
            actual = _PermuteRows.apply(x, permutation, reverse)
            expected = x.index_select(0, permutation)
            assert torch.equal(actual, expected)
            assert torch.equal(torch.autograd.grad(actual, x, grad)[0],
                               torch.autograd.grad(expected, x, grad)[0])


def use_adamw_for(optimizer, parameters, group) -> None:
    """Use one AMP skip decision for both optimizers in the timing pilot."""
    all_parameters = group["params"]
    adam_parameters = {id(p) for p in parameters}
    anvil_parameters = [p for p in all_parameters if id(p) not in adam_parameters]
    adam = torch.optim.AdamW(parameters, lr=group["lr"], weight_decay=group["weight_decay"], fused=True)
    anvil_step = optimizer.step

    def step():
        if anvil_parameters:
            group["params"] = anvil_parameters
            try:
                anvil_step()
            finally:
                group["params"] = all_parameters
        else:
            group["step"] += 1
        adam.param_groups[0]["lr"] = group["lr"]
        adam.step()

    optimizer.step = step


class BenchmarkArm:
    def __init__(self, name: str, saved: dict, backend: str, *,
                 fused_anvil: bool, compile_loss: bool, compile_spectral: bool,
                 optimizer_name: str = "anvil", total_steps: int = 5496,
                 loss_reduction: str = "mean", turing_depth_reads: bool = False):
        model_config = dict(saved["config"])
        expert_activation = model_config.pop("expert_activation", "gelu")
        if expert_activation == "inkling_capped_swiglu":
            if name != "moe" or backend not in ("cutlass", "cutlass_gelu"):
                raise ValueError("Inkling capped SwiGLU requires the CUTLASS MoE backend")
            backend = "cutlass_capped_swiglu"
        elif expert_activation != "gelu":
            raise ValueError(f"Unsupported expert activation {expert_activation!r}")
        self.model = ByteTransformer(**model_config).cuda().train()
        if "model" in saved:
            self.model.load_state_dict(saved["model"], strict=True)
        self.flops_per_byte = model_flops_per_byte(self.model)
        enable_turing_split_weight_grad(self.model)
        enable_turing_attention_backward(self.model)
        compile_options = {}
        if turing_depth_reads:
            from .turing_depth_read import FuseDepthGradientAdditions, enable_turing_depth_reads

            enable_turing_depth_reads(self.model)
            compile_options["post_grad_custom_post_pass"] = FuseDepthGradientAdditions()
        if name == "moe":
            expert_flops = 0
            for index, block in enumerate(self.model.blocks):
                dense_weights = block.ff[0].weight.numel() + block.ff[2].weight.numel()
                block.ff = Top1ExpertMLP(block.ff, backend=backend)
                expert_weights = block.ff.up[0].numel() + block.ff.down[0].numel()
                visits = self.model.loop_order.count(index)
                expert_flops += 6 * visits * (expert_weights - dense_weights + self.model.width * EXPERTS)
            if model_config.get("bookend_loop") and self.model.layers == 5:
                # Copy the router and SwiGLU expert weights into independent parameter storage.
                self.model.blocks[-1].ff.load_state_dict(self.model.blocks[0].ff.state_dict())
            self.flops_per_byte += expert_flops
        if compile_loss:
            def loss(x, y):
                return F.cross_entropy(self.model(x).float().flatten(0, 1), y.flatten(), reduction=loss_reduction)

            self.loss = torch.compile(loss, fullgraph=True, dynamic=False, options=compile_options)
        else:
            forward = torch.compile(self.model, fullgraph=True, dynamic=False, options=compile_options)

            def loss(x, y):
                return F.cross_entropy(forward(x).float().flatten(0, 1), y.flatten(), reduction=loss_reduction)

            self.loss = loss
        self.optimizer = make_optimizer(self.model, "anvil2-only", total_steps=total_steps,
                                        cautious_decay=True, anvil_spectral_precision="fp16")
        if fused_anvil:
            enable_fused_anvil(self.optimizer, compile_spectral=compile_spectral)
        self.group, = self.optimizer.param_groups
        self.group["lr"] = 1e-3
        if optimizer_name == "adamw":
            use_adamw_for(self.optimizer, self.group["params"], self.group)
        elif optimizer_name == "expert-adamw" and name == "moe":
            experts = [p for block in self.model.blocks for bank in (block.ff.up, block.ff.down) for p in bank]
            use_adamw_for(self.optimizer, experts, self.group)
        self.scaler = torch.amp.GradScaler("cuda")
        self.retries = 0

    def step(self, x: torch.Tensor, y: torch.Tensor, events=None) -> float:
        previous_step = self.group["step"]
        for _ in range(8):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = self.loss(x, y)
            if events is not None:
                events[1].record()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if events is not None:
                events[2].record()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if events is not None:
                events[3].record()
            if self.group["step"] == previous_step + 1:
                nats = loss.detach().item()
                if not math.isfinite(nats):
                    raise FloatingPointError("Nonfinite benchmark loss")
                return nats
            self.retries += 1
        raise FloatingPointError("Loss scaling could not finish the benchmark step")

    @torch.no_grad()
    def routing_counts(self, x: torch.Tensor) -> list[list[int]]:
        counts = []

        def count(module, inputs):
            flat = inputs[0].reshape(-1, self.model.width).half()
            experts, _ = module.route(flat)
            counts.append(torch.bincount(experts, minlength=EXPERTS))

        hooks = [block.ff.register_forward_pre_hook(count) for block in self.model.blocks]
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                self.model(x)
        finally:
            for hook in hooks:
                hook.remove()
        return torch.stack(counts).cpu().tolist()


def run(data: Path, checkpoint: Path, out: Path, backend: str, *,
        fused_anvil: bool, compile_loss: bool, compile_spectral: bool, batch_size: int,
        windows: int, optimizer_name: str) -> None:
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(42)
    cutlass = backend.startswith("cutlass")
    errors = check_linear(_CutlassExpertLinear if cutlass else _ExpertLinear)
    if cutlass:
        check_routes()
    print("Grouped GEMM correctness", errors, flush=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if not (config.get("bookend_loop") and config.get("bookend_window") == 256 and config["context"] == 1024):
        raise ValueError("Use the seven-visit, 1,024-byte checkpoint with a 256-token window at X")
    arms = {
        name: BenchmarkArm(name, saved, backend, fused_anvil=fused_anvil, compile_loss=compile_loss,
                           compile_spectral=compile_spectral, optimizer_name=optimizer_name)
        for name in ("dense", "moe")
    }
    del saved
    corpus = Corpus(data)
    steps = WARMUP_STEPS + windows * STEPS_PER_WINDOW
    if corpus.full_rows < steps * batch_size:
        raise ValueError(f"The benchmark needs {steps * batch_size} complete input windows")
    order = np.random.default_rng(42).permutation(corpus.full_rows)[:steps * batch_size]
    rows = order.reshape(steps, batch_size)
    for name, arm in arms.items():
        for row in rows[:WARMUP_STEPS]:
            x, y, _ = corpus.batch(row, batch_size)
            warmup_loss = arm.step(x, y)
        print(f"{name} warmed, last loss {warmup_loss:.6f}", flush=True)

    timings = {name: [] for name in arms}
    tokens = batch_size * arms["dense"].model.context
    for window in range(windows):
        start = WARMUP_STEPS + window * STEPS_PER_WINDOW
        names = list(arms) if window % 2 == 0 else list(reversed(arms))
        for name in names:
            arm = arms[name]
            events = [[torch.cuda.Event(enable_timing=True) for _ in range(4)]
                      for _ in range(STEPS_PER_WINDOW)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            wall_start = perf_counter()
            retries_before = arm.retries
            for row, boundaries in zip(rows[start:start + STEPS_PER_WINDOW], events, strict=True):
                boundaries[0].record()
                x, y, _ = corpus.batch(row, batch_size)
                loss = arm.step(x, y, boundaries)
            torch.cuda.synchronize()
            step_ms = (perf_counter() - wall_start) * 1000 / STEPS_PER_WINDOW
            sample = {
                "step_ms": step_ms,
                "active_model_tflops": tokens * arm.flops_per_byte / (step_ms * 1e9),
                "phase_ms": {
                    phase: median(edge[i].elapsed_time(edge[i + 1]) for edge in events)
                    for i, phase in enumerate(("batch_and_forward", "backward", "optimizer"))
                },
                "last_loss_nats": loss,
                "loss_scaling_retries": arm.retries - retries_before,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
            }
            timings[name].append(sample)
            print(name, sample, flush=True)

    x, _, _ = corpus.batch(rows[-1], batch_size)
    routing = arms["moe"].routing_counts(x)
    assert len(routing) == len(arms["moe"].model.loop_order)
    assert all(sum(counts) == tokens for counts in routing)
    for name, arm in arms.items():
        assert arm.group["step"] == steps
        assert all(p.isfinite().all().item() for p in arm.model.parameters())
        if name == "moe":
            assert all(block.ff.router.weight.grad is not None and
                       block.ff.router.weight.grad.isfinite().all().item() and
                       block.ff.router.weight.grad.count_nonzero().item()
                       for block in arm.model.blocks)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "data": str(data),
        "starting_checkpoint": str(checkpoint),
        "batch_size": batch_size,
        "context": arms["dense"].model.context,
        "visits": [1, "X", 2, 3, 2, 3, 1],
        "experts": EXPERTS,
        "top_k": 1,
        "expert_backend": backend,
        "fused_anvil": fused_anvil,
        "compile_loss": compile_loss,
        "compile_spectral": compile_spectral,
        "optimizer_mode": optimizer_name,
        "timed_windows": windows,
        "steps_per_window": STEPS_PER_WINDOW,
        "method": ("Alternating windows on identical byte batches with compiled forward and "
                   "backward, FP16 operands, FP32 matmul accumulation, loss scaling, gradient "
                   "clipping, and the stated optimizer mode. The FLOP estimate counts one expert MLP per token "
                   "plus the router. Every token is dispatched. The experts start as copies of "
                   "the dense MLPs and each selected output is scaled by four times its router probability."),
        "numerical_checks": {
            "cutlass_linear" if cutlass else "triton_linear": errors,
            **({"expert_mlp": check_expert_mlp(backend)}
               if backend.startswith("cublas") or backend == "cutlass_gelu" else {}),
        },
        "routing_counts_by_visit": routing,
        "arms": {
            name: {
                "parameters": sum(p.numel() for p in arm.model.parameters()),
                "active_flops_per_byte": arm.flops_per_byte,
                "updates": arm.group["step"],
                "loss_scaling_retries": arm.retries,
                "median_step_ms": median(row["step_ms"] for row in timings[name]),
                "median_active_model_tflops": median(row["active_model_tflops"] for row in timings[name]),
                "windows": timings[name],
            } for name, arm in arms.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_json(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(16, 32, 64, 72), default=BATCH_SIZE)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    parser.add_argument("--backend", choices=("triton", "cublas", "cublas_splitk", "cutlass", "cutlass_gelu"),
                        default="cublas")
    parser.add_argument("--fused-anvil", action="store_true")
    parser.add_argument("--compile-loss", action="store_true")
    parser.add_argument("--compile-spectral", action="store_true")
    parser.add_argument("--optimizer", choices=("anvil", "expert-adamw", "adamw"), default="anvil")
    args = parser.parse_args()
    if args.compile_spectral and not args.fused_anvil:
        parser.error("--compile-spectral requires --fused-anvil")
    if args.windows < 1:
        parser.error("--windows must be positive")
    run(args.data, args.checkpoint, args.out, args.backend, fused_anvil=args.fused_anvil,
        compile_loss=args.compile_loss, compile_spectral=args.compile_spectral, batch_size=args.batch_size,
        windows=args.windows, optimizer_name=args.optimizer)
