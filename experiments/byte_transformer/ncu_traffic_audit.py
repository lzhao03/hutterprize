"""Measure four DRAM traffic ranges of real update 521 on the width-256 loop."""

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.hnet.memorize import build_xy

from .bench_qkda_epoch import BATCH, CONFIG, CONTEXT, N, OFFSET, SHA
from .model import ByteTransformer
from .optimizers import make_optimizer
from .train import update_lr

MLP_VARIANTS = ("whole_tile4", "whole_tile8", "whole_epilogue", "whole_chain", "whole_chain_both")


def snapshot(model: ByteTransformer, opt: torch.optim.Optimizer) -> dict[str, Any]:
    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    optimizer = opt.state_dict()
    optimizer["state"] = {
        i: {name: t.detach().cpu() for name, t in state.items()}
        for i, state in optimizer["state"].items()
    }
    return {"model": weights, "optimizer": optimizer}


def restore(model: ByteTransformer, opt: torch.optim.Optimizer, saved: dict[str, Any]) -> None:
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])


def digest(entries: Iterable[tuple[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for name, tensor in entries:
        h.update(name.encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def state_digest(saved: dict[str, Any]) -> str:
    entries = list(saved["model"].items())
    for index, state in sorted(saved["optimizer"]["state"].items()):
        entries.extend((f"{index}/{name}", t) for name, t in sorted(state.items()))
    # The parameter group includes the schedule step, learning rate, and parameter order.
    group_data = json.dumps(saved["optimizer"]["param_groups"], sort_keys=True)
    return hashlib.sha256((digest(entries) + group_data).encode()).hexdigest()


def enable_fused_mlp(model: ByteTransformer) -> None:
    from .fused_mlp_pilot import _fused

    class FusedMLP(torch.nn.Sequential):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            up, _, down = self
            y = _fused(x.flatten(0, 1), up.weight, up.bias, down.weight, down.bias)
            return y.reshape_as(x)

    for block in model.blocks:
        # Register the same layers under the same numeric keys. The four physical
        # blocks supply all six applications, and the optimizer retains its parameters.
        block.ff = FusedMLP(*block.ff)


def enable_bf16_residuals(model: ByteTransformer) -> None:
    class BF16Embedding(torch.nn.Module):
        def __init__(self, layer: torch.nn.Embedding) -> None:
            super().__init__()
            self.weight = layer.weight

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(ids, self.weight).bfloat16()

    class BF16LayerNorm(torch.nn.Module):
        def __init__(self, layer: torch.nn.LayerNorm) -> None:
            super().__init__()
            self.weight, self.bias = layer.weight, layer.bias
            self.normalized_shape, self.eps = layer.normalized_shape, layer.eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Native mixed LayerNorm uses FP32 statistics and produces BF16
            # output. CUDA autocast would otherwise upcast the entire activation.
            with torch.autocast(x.device.type, enabled=False):
                return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

    model.emb = BF16Embedding(model.emb)
    model.norm = BF16LayerNorm(model.norm)
    for block in model.blocks:
        block.n1, block.n2 = BF16LayerNorm(block.n1), BF16LayerNorm(block.n2)


def tensor_error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | None]:
    actual = actual.detach().to(device="cpu", dtype=torch.float32)
    reference = reference.detach().to(device="cpu", dtype=torch.float32)
    diff = actual - reference
    denom = reference.norm().item()
    distance = diff.norm().item()
    relative = distance / denom if denom else (None if distance else 0.)
    return {"relative_l2": relative, "max_abs": diff.abs().max().item(),
            "identical_fraction": actual.eq(reference).float().mean().item()}


@contextmanager
def measured_range(index: int, name: str) -> Iterator[None]:
    print("AUDIT_SCOPE", json.dumps({"index": index, "name": name}), flush=True)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        yield
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def main(mode: str, state_path: Path, timing: bool = False, paired_timing: bool = False,
         paired_graph: bool = False, graph_counter: bool = False) -> None:
    microbatch_size = {"whole_micro1": 1, "whole_micro4": 4}.get(mode, 0)
    if timing and not mode.startswith("whole"):
        raise ValueError("Unprofiled timing requires a whole-step mode")
    if paired_timing and (timing or mode not in MLP_VARIANTS):
        raise ValueError("Paired timing compares a batch-16 MLP variant with the original")
    if paired_graph and not paired_timing:
        raise ValueError("--paired-graph requires --paired-timing")
    if graph_counter and (timing or paired_timing or mode not in ("whole", "whole_tile4", "whole_epilogue")):
        raise ValueError("Graph counters require a standalone whole, whole_tile4, or whole_epilogue measurement")
    if "L40S" not in torch.cuda.get_device_name() or (BATCH, CONTEXT) != (16, 1024):
        raise ValueError("Expected an L40S and batch 16, context 1024")
    with Path("data/enwik9").open("rb") as source:
        source.seek(OFFSET)
        raw = source.read(N)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected training slice")

    torch.manual_seed(42)
    config = dict(CONFIG, width=256, heads=4, mixer="attention", loop_middle=True)
    model = ByteTransformer(**config).cuda().train()
    x, y = build_xy(raw, CONTEXT, torch.device("cuda"))
    ids = np.random.default_rng(42).permutation(len(y))
    batches = torch.as_tensor(ids, device="cuda").split(BATCH)
    horizon = len(batches) * 5
    opt = make_optimizer(model, "anvil2-only", total_steps=horizon, cautious_decay=True)
    def compile_model(net: ByteTransformer) -> torch.nn.Module:
        options = {"triton.cudagraphs": False} if paired_graph or graph_counter else None
        return torch.compile(net, backend="inductor", fullgraph=True, dynamic=False, options=options)

    forward = compile_model(model)

    def batch_data(update: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = batches[update - 1]
        opt.param_groups[0]["lr"] = update_lr("cosine", update, horizon)
        return x[indices], y[indices]

    def forward_batch(update: int) -> tuple[torch.Tensor, torch.Tensor]:
        xb, yb = batch_data(update)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(xb)
            loss = F.cross_entropy(logits.float().flatten(0, 1), yb.flatten(), ignore_index=-100)
        return logits, loss

    def forward_loss(update: int) -> torch.Tensor:
        return forward_batch(update)[1]

    def backward(loss: torch.Tensor) -> None:
        opt.zero_grad(set_to_none=True)
        loss.backward()

    def micro_backward(update: int, size: int, collect_logits: bool = False) -> tuple[torch.Tensor | None, torch.Tensor]:
        from .ncu_microbatch_audit import micro_forward_backward

        xb, yb = batch_data(update)
        return micro_forward_backward(forward, xb, yb, size, zero_grad=lambda: opt.zero_grad(set_to_none=True),
                                      collect_logits=collect_logits)

    def train_step(update: int, size: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        if size:
            _, loss = micro_backward(update, size)
        else:
            loss = forward_loss(update)
            backward(loss)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss.detach(), norm

    def replay_step(
        update: int, replay_backward: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xb, yb = batch_data(update)
        _, loss = replay_backward(xb, yb)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        return loss, norm

    if mode == "prep":
        for update in range(1, 516):
            train_step(update)
        start = snapshot(model, opt)
        for update in range(516, 521):
            train_step(update)
        before = snapshot(model, opt)
        loss = forward_loss(521)
        backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        grads = {name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.grad is not None}
        opt.step()
        expected = state_digest(snapshot(model, opt))
        torch.save({"start": start, "before": before, "grads": grads,
                    "expected": expected, "loss_nats": loss.item()}, state_path)
        print("AUDIT_PREP", json.dumps({"completed_updates": 521, "pre_update": 520,
              "canonical_grad_sha256": digest(grads.items()), "expected_final_sha256": expected,
              "loss_nats": loss.item()}), flush=True)
        return

    data = torch.load(state_path, map_location="cpu", weights_only=True)
    restore(model, opt, data["start"])
    warm_losses = [train_step(update)[0] for update in range(516, 521)]
    if mode in ("fused", "whole_fused"):
        from .fused_anvil_pilot import enable_fused_anvil

        enable_fused_anvil(opt)
        # Match every Triton specialization and schedule scalar used by update 521.
        opt.param_groups[0]["lr"] = update_lr("cosine", 521, horizon)
        opt.step()
    torch.cuda.synchronize()
    restore(model, opt, data["before"])
    if opt.param_groups[0]["step"] != 520:
        raise ValueError("Expected the optimizer state immediately before update 521")

    checks = {}
    if mode in ("whole_mlp", "whole_bf16", *MLP_VARIANTS) or microbatch_size:
        # Keep grad mode on for both forwards to use the actual training graph.
        # No update occurs between collecting the reference and candidate logits.
        reference_logits = forward_batch(521)[0].detach().cpu()
        if microbatch_size:
            candidate_logits, candidate_loss = micro_backward(521, microbatch_size, collect_logits=True)
            assert candidate_logits is not None
        else:
            if mode == "whole_bf16":
                enable_bf16_residuals(model)
            elif mode in ("whole_tile4", "whole_tile8"):
                from .tiled_mlp_pilot import enable_tiled_mlp

                enable_tiled_mlp(model, {"whole_tile4": 4096, "whole_tile8": 8192}[mode])
            elif mode == "whole_epilogue":
                from .epilogue_mlp_pilot import enable_epilogue_mlp

                enable_epilogue_mlp(model)
            elif mode == "whole_chain":
                from .chain_mlp_pilot import enable_chain_mlp

                enable_chain_mlp(model)
            elif mode == "whole_chain_both":
                from .chain_backward_mlp_pilot import enable_chain_backward_mlp

                enable_chain_backward_mlp(model)
            else:
                enable_fused_mlp(model)
            candidate_logits, candidate_loss = forward_batch(521)
            backward(candidate_loss)  # compile the candidate backward outside the counter range
        checks["logits_vs_original"] = tensor_error(candidate_logits, reference_logits)
        del reference_logits, candidate_logits, candidate_loss
        restore(model, opt, data["before"])

    if paired_timing:
        def original_arm() -> tuple[ByteTransformer, torch.optim.Optimizer, torch.nn.Module]:
            original = ByteTransformer(**config).cuda().train()
            optimizer = make_optimizer(original, "anvil2-only", total_steps=horizon, cautious_decay=True)
            return original, optimizer, compile_model(original)

        arms = {"candidate": (model, opt, forward), "baseline": original_arm()}
        graphs = {}
        validation = {}
        orders = [("baseline", "candidate"), ("candidate", "baseline")] * 3
        if paired_graph:
            from .training_graph_pilot import checked_training_graph

            for arm in ("baseline", "candidate"):
                model, opt, forward = arms[arm]
                graphs[arm], validation[arm] = checked_training_graph(model, opt, forward, batch_data, data["before"])
                print("AUDIT_GRAPH_VALIDATION", json.dumps({"arm": arm, "checks": validation[arm]}), flush=True)
                if not all(check["passed"] for check in validation[arm]):
                    raise RuntimeError(f"Graph and ordinary {arm} forward/backward did not agree")
            arms["ordinary"] = original_arm()
            orders = list(permutations(("baseline", "candidate", "ordinary")))

        def graph_step(update: int) -> tuple[torch.Tensor, torch.Tensor]:
            return replay_step(update, graphs[arm])

        times: dict[str, list[float]] = {name: [] for name in arms}
        losses: dict[str, list[float]] = {name: [] for name in arms}
        for order in orders:
            for arm in order:
                # train_step uses these bindings for every model and optimizer operation.
                model, opt, forward = arms[arm]
                run_step = graph_step if arm in graphs else train_step
                restore(model, opt, data["before"])
                for update in range(521, 526):
                    run_step(update)
                torch.cuda.synchronize()
                begin = perf_counter()
                for update in range(526, 538):
                    loss, _ = run_step(update)
                torch.cuda.synchronize()
                times[arm].append(1000 * (perf_counter() - begin) / 12)
                losses[arm].append(loss.item())
                if opt.param_groups[0]["step"] != 537 or not math.isfinite(losses[arm][-1]):
                    raise RuntimeError(f"Invalid paired timing window for {arm}")
        ratios = [c / b for c, b in zip(times["candidate"], times["baseline"], strict=True)]
        print("AUDIT_PAIRED_TIMING", json.dumps({
            "mode": mode, "first_step": 526, "last_step": 537, "steps_per_window": 12,
            "starting_checkpoint_step": 520, "warmup_steps_per_window": 5, "effective_batch": BATCH,
            "pair_order": ["baseline_first", "candidate_first"] * 3 if not paired_graph else orders,
            "baseline_ms_windows": times["baseline"], "candidate_ms_windows": times["candidate"],
            "paired_time_ratios": ratios, "median_paired_time_ratio": median(ratios),
            "median_baseline_ms": median(times["baseline"]), "median_candidate_ms": median(times["candidate"]),
            "last_loss_nats_by_arm": losses,
            **({"graph_scope": "Forward, cross-entropy and backward. Input gather/staging, clipping and ANVIL remain outside the graph.",
                "graph_validation": validation, "ordinary_ms_windows": times["ordinary"],
                "median_ordinary_ms": median(times["ordinary"]),
                "baseline_graph_vs_ordinary_ratios": [g / e for g, e in zip(times["baseline"], times["ordinary"], strict=True)],
                "candidate_graph_vs_ordinary_ratios": [g / e for g, e in zip(times["candidate"], times["ordinary"], strict=True)]}
               if paired_graph else {}),
        }), flush=True)
        return

    if timing:
        for update in range(521, 526):
            train_step(update, microbatch_size)
        torch.cuda.synchronize()
        windows = []
        for first in (526, 534, 542):
            begin = perf_counter()
            for update in range(first, first + 8):
                loss, _ = train_step(update, microbatch_size)
            torch.cuda.synchronize()
            windows.append(1000 * (perf_counter() - begin) / 8)
        if opt.param_groups[0]["step"] != 549 or not math.isfinite(loss.item()):
            raise RuntimeError("Timed training window did not finish correctly")
        print("AUDIT_TIMING", json.dumps({"mode": mode, "first_step": 526, "last_step": 549,
              "steps_per_window": 8, "ms_per_step_windows": windows, "median_ms_per_step": median(windows),
              "effective_batch": BATCH, "microbatch_size": microbatch_size or BATCH,
              "last_loss_nats": loss.item()}), flush=True)
        return

    replay = mode in ("phases", "fused")
    if graph_counter:
        from .training_graph_pilot import checked_training_graph

        replay_backward, validation = checked_training_graph(model, opt, forward, batch_data, data["before"])
        print("AUDIT_GRAPH_VALIDATION", json.dumps({"arm": mode, "checks": validation}), flush=True)
        if not all(check["passed"] for check in validation):
            raise RuntimeError(f"Graph and ordinary {mode} forward/backward did not agree")
        for update in range(521, 526):
            replay_step(update, replay_backward)
        restore(model, opt, data["before"])
        checks["graph_validation"] = validation
        checks["graph_counter"] = True
        with measured_range(1, "whole"):
            loss, norm = replay_step(521, replay_backward)
    elif replay:
        with measured_range(1, "forward_loss"):
            loss = forward_loss(521)
        with measured_range(2, "backward_zero_grad"):
            backward(loss)
        with measured_range(3, "clip"):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)

        # Attention backward may use atomics. Replay the same clipped gradients
        # on both arms to compare the two optimizer implementations bit for bit.
        for name, p in model.named_parameters():
            if p.grad is not None:
                p.grad.copy_(data["grads"][name])
        with measured_range(4, "optimizer"):
            opt.step()
    else:
        with measured_range(1, "whole"):
            loss, norm = train_step(521, microbatch_size)

    actual = state_digest(snapshot(model, opt))
    if opt.param_groups[0]["step"] != 521 or not math.isfinite(loss.item()):
        raise RuntimeError("Target update did not complete correctly")
    if mode in ("whole", "whole_mlp", "whole_bf16", *MLP_VARIANTS) or microbatch_size:
        parameters = dict(model.named_parameters())
        checks["clipped_grads_vs_canonical"] = {
            name: tensor_error(parameters[name].grad, reference) for name, reference in data["grads"].items()
        }
    print("AUDIT_RESULT", json.dumps({"mode": mode, "step": 521, "loss_nats": loss.item(),
          "canonical_loss_nats": data["loss_nats"], "warm_loss_nats": [v.item() for v in warm_losses],
          "unclipped_grad_norm": norm.item(), "used_canonical_grads": replay,
          "canonical_grad_sha256": digest(data["grads"].items()),
          "final_sha256": actual, "expected_final_sha256": data["expected"],
          "exact_match": actual == data["expected"], **checks}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prep", "phases", "fused", "whole", "whole_fused", "whole_mlp",
                                           "whole_bf16", "whole_micro1", "whole_micro4", *MLP_VARIANTS),
                        required=True)
    parser.add_argument("--state", type=Path, required=True)
    timings = parser.add_mutually_exclusive_group()
    timings.add_argument("--timing", action="store_true", help="Measure unprofiled wall time over 24 complete updates")
    timings.add_argument("--paired-timing", action="store_true", help="Time six interleaved candidate and original pairs")
    timings.add_argument("--graph-counter", action="store_true", help="Profile one full batch-16 update with captured forward/backward")
    parser.add_argument("--paired-graph", action="store_true", help="Capture forward/backward in both arms and time an ordinary baseline too")
    args = parser.parse_args()
    main(args.mode, args.state, args.timing, args.paired_timing, args.paired_graph, args.graph_counter)
