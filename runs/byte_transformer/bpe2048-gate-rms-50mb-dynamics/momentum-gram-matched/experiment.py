"""Train or continue the four-expert Turing bookend model for one tokenized enwik9 pass."""

import argparse
import json
import math
from itertools import cycle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.kernels.turing.inkling_bookend_moe import bench
from measure import Monitor
from experiments.byte_transformer.bench_turing_moe import BenchmarkArm
from experiments.byte_transformer.train_turing_loop import CONTEXT, MODEL_CONFIG, save_json


MICROBATCH = 16
ACCUMULATION = 2
EFFECTIVE_BATCH = MICROBATCH * ACCUMULATION
IGNORE = -100


class TokenRows:
    def __init__(self, source: Path, split: dict, vocab_size: int, bos: int):
        tokens = np.memmap(source / split["filename"], dtype="<u2", mode="r")
        if tokens.size != split["tokens"] or int(tokens.max()) >= vocab_size:
            raise ValueError(f"Invalid token data in {source / split['filename']}")
        self.bos = bos
        self.tokens = tokens.size
        self.count = math.ceil(self.tokens / CONTEXT)
        self.valid = np.full(self.count + 1, CONTEXT, dtype=np.int32)
        self.valid[-2] = self.tokens - (self.count - 1) * CONTEXT
        self.valid[-1] = 0
        padded = np.full((self.count + 1, CONTEXT), IGNORE, dtype=np.int16)
        padded.reshape(-1)[:self.tokens] = tokens
        self.data = torch.from_numpy(padded).cuda()

    def order(self, batch: int, *, random=None) -> np.ndarray:
        rows = np.arange(self.count) if random is None else random.permutation(self.count)
        return np.pad(rows, (0, (-self.count) % batch), constant_values=self.count).reshape(-1, batch)

    def batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        targets = self.data.index_select(0, indices).long()
        inputs = torch.full_like(targets, self.bos)
        inputs[:, 1:] = targets[:, :-1].masked_fill(targets[:, :-1] == IGNORE, self.bos)
        return inputs, targets


def _score_overlapped(arm: BenchmarkArm, corpus: TokenRows, indices: torch.Tensor) -> float:
    main = torch.cuda.current_stream()
    captures = []
    for first in indices[:ACCUMULATION]:
        stream = torch.cuda.Stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            static_rows = first.clone()
            total = torch.zeros((), device="cuda", dtype=torch.float64)
            with torch.autocast("cuda", dtype=torch.float16):
                for _ in range(2):
                    arm.loss(*corpus.batch(static_rows))
        main.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda", dtype=torch.float16):
            total.add_(arm.loss(*corpus.batch(static_rows)))
        captures.append((graph, stream, static_rows, total))

    for _, stream, _, total in captures:
        total.zero_()
        stream.wait_stream(main)
    for row, (graph, stream, static_rows, _) in zip(indices, cycle(captures)):
        with torch.cuda.stream(stream):
            static_rows.copy_(row)
            graph.replay()
    for _, stream, _, _ in captures:
        main.wait_stream(stream)
    return torch.stack([total for _, _, _, total in captures]).sum().item()


@torch.inference_mode()
def score(arm: BenchmarkArm, corpus: TokenRows, raw_bytes: int, *, fast: bool = False) -> dict:
    set_fast_scoring = getattr(arm.model, "set_fast_scoring", None)
    if fast and set_fast_scoring is None:
        raise ValueError("Fast scoring requires the consolidated SM75 depth-read kernels")
    start = perf_counter()
    was_training = arm.model.training
    arm.model.eval()
    try:
        if fast:
            set_fast_scoring(True)
        indices = torch.from_numpy(corpus.order(MICROBATCH)).cuda()
        if fast:
            nats = _score_overlapped(arm, corpus, indices)
        else:
            total = torch.zeros((), device="cuda", dtype=torch.float64)
            with torch.autocast("cuda", dtype=torch.float16):
                for row in indices:
                    total += arm.loss(*corpus.batch(row))
            nats = total.item()
    finally:
        if fast:
            set_fast_scoring(False)
        arm.model.train(was_training)
    if not math.isfinite(nats):
        raise FloatingPointError("Nonfinite evaluation loss")
    bits = nats / math.log(2)
    return {"bpb": bits / raw_bytes, "bits_per_token": bits / corpus.tokens,
            "tokens": corpus.tokens, "raw_bytes": raw_bytes, "seconds": perf_counter() - start,
            "fp16_residual_scoring": fast}


def capture_backward(arm: BenchmarkArm, corpus: TokenRows, first: torch.Tensor, *, overwrite_gradients: bool = False):
    static_rows = first.clone()
    inv_tokens = torch.full((), 1.0 / (EFFECTIVE_BATCH * CONTEXT), device="cuda")
    parameters = [p for p in arm.model.parameters() if p.requires_grad]

    def backward():
        with torch.autocast("cuda", dtype=torch.float16):
            nats = arm.loss(*corpus.batch(static_rows))
        scaled = arm.scaler.scale(nats * inv_tokens)
        if overwrite_gradients:
            # The graph writes a complete FP32 gradient for each independent microbatch.
            for parameter, gradient in zip(parameters, torch.autograd.grad(scaled, parameters), strict=True):
                parameter.grad = gradient.contiguous()
        else:
            scaled.backward()
        return nats.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            arm.optimizer.zero_grad(set_to_none=False)
            reference = backward()
    torch.cuda.current_stream().wait_stream(stream)
    expected = [p.grad.detach().cpu() for p in parameters]
    expected_loss = reference.item()
    arm.optimizer.zero_grad(set_to_none=False)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss = backward()

    arm.optimizer.zero_grad(set_to_none=False)
    graph.replay()
    errors = []
    for parameter, reference_grad in zip(parameters, expected, strict=True):
        got = parameter.grad.detach().cpu()
        error = (got - reference_grad).norm() / reference_grad.norm().clamp_min(1e-12)
        errors.append(error.item())
    if not math.isclose(loss.item(), expected_loss, rel_tol=1e-6) or not max(errors) < 0.002:
        raise RuntimeError(f"Captured backward differed from eager, maximum gradient error {max(errors)}")
    arm.optimizer.zero_grad(set_to_none=False)
    return graph, static_rows, inv_tokens, loss, max(errors)


class OverlappedBackward:
    """Replay two independent microbatches before adding their FP32 gradients."""

    def __init__(self, arm: BenchmarkArm, corpus: TokenRows, first_rows: torch.Tensor, first_capture,
                 *, overwrite_gradients: bool = False):
        self.overwrite_gradients = overwrite_gradients
        parameters = [p for p in arm.model.parameters() if p.requires_grad]
        self.first_grads = [p.grad for p in parameters]
        arm.optimizer.zero_grad(set_to_none=True)
        second_capture = capture_backward(arm, corpus, first_rows[1], overwrite_gradients=overwrite_gradients)
        self.second_grads = [p.grad for p in parameters]
        self.captures = (first_capture, second_capture)
        self.streams = (torch.cuda.Stream(), torch.cuda.Stream())
        self.graph_error = max(capture[-1] for capture in self.captures)
        self.gradient_error = self._check(arm, first_rows)

    def replay(self, microbatches: torch.Tensor, step_loss: torch.Tensor) -> None:
        _, _, first_scale, _, _ = self.captures[0]
        _, _, second_scale, _, _ = self.captures[1]
        second_scale.copy_(first_scale)
        if not self.overwrite_gradients:
            torch._foreach_zero_(self.first_grads)
        main = torch.cuda.current_stream()
        for stream, microbatch, (graph, static_rows, _, _, _) in zip(
            self.streams, microbatches, self.captures, strict=True
        ):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                static_rows.copy_(microbatch)
                graph.replay()
        for stream in self.streams:
            main.wait_stream(stream)
        torch._foreach_add_(self.second_grads, self.first_grads)
        for _, _, _, loss, _ in self.captures:
            step_loss.add_(loss)

    def _check(self, arm: BenchmarkArm, microbatches: torch.Tensor) -> float:
        step_loss = torch.zeros((), device="cuda")
        arm.optimizer.zero_grad(set_to_none=False)
        self.replay(microbatches, step_loss)
        overlapped_loss = step_loss.item()
        overlapped_grads = [g.detach().cpu() for g in self.second_grads]

        arm.optimizer.zero_grad(set_to_none=False)
        step_loss.zero_()
        serial_captures = self.captures if self.overwrite_gradients else (self.captures[1],) * 2
        for microbatch, (graph, static_rows, _, loss, _) in zip(microbatches, serial_captures, strict=True):
            static_rows.copy_(microbatch)
            graph.replay()
            step_loss.add_(loss)
        if self.overwrite_gradients:
            torch._foreach_add_(self.second_grads, self.first_grads)
        if not math.isclose(overlapped_loss, step_loss.item(), rel_tol=1e-6):
            raise RuntimeError("Overlapped microbatches changed the training loss")
        errors = [((g.detach().cpu() - expected).norm() / expected.norm().clamp_min(1e-12)).item()
                  for g, expected in zip(self.second_grads, overlapped_grads, strict=True)]
        error = max(errors)
        if any(not math.isfinite(e) or e > 0.002 for e in errors):
            raise RuntimeError(f"Overlapped microbatches changed the gradients by {error}")
        arm.optimizer.zero_grad(set_to_none=False)
        return error


def train(data: Path, output: Path, seed: int | None, *, resume_from: Path | None = None,
          score_train: bool = False, fast_score: bool = False, boundary_attention_residuals: bool = False,
          inkling_attention_residuals: bool = False, overlap_microbatches: bool = False,
          inkling_relative_position: bool = False, inkling_qk_clip: bool | None = None,
          inkling_value_rms: bool = False, inkling_capped_swiglu: bool = False,
          inkling_attention_sink: bool = False, inkling_loop_message_gates: bool = False,
          inkling_attention_output_gate: bool = False,
          bookend_passes: int | None = None, untie_bookend: bool = False, checkpoint_interval: int = 0) -> None:
    if checkpoint_interval < 0:
        raise ValueError("Checkpoint interval must be nonnegative")
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((data / "dataset.json").read_text())
    vocab_size, bos = metadata["vocab_size"], metadata["bos_id"]
    train_meta = metadata["splits"]["train"]
    heldout_meta = metadata["splits"].get("heldout")
    saved = torch.load(resume_from, map_location="cpu", weights_only=True) if resume_from else None
    previous = saved["result"] if saved is not None else {}
    continuing = saved is not None and previous.get("status") == "training" and "train_nats" in previous
    seed = previous.get("seed", 42) if seed is None else seed
    if continuing and seed != previous["seed"]:
        raise ValueError("A partial epoch must resume with the same shuffle seed")
    epoch = previous.get("epoch", 0) + (0 if continuing else 1)
    shuffle_seed = seed + epoch - 1
    lr = previous.get("lr", 1e-3)
    warmup_steps = previous["warmup_steps"] if continuing else (50 if saved is None else 0)
    warmup_lr = previous["warmup_start_lr"] if continuing else (1e-4 if saved is None else lr)
    training = TokenRows(data, train_meta, vocab_size, bos)
    heldout = TokenRows(data, heldout_meta, vocab_size, bos) if heldout_meta is not None else None
    order = training.order(EFFECTIVE_BATCH, random=np.random.default_rng(shuffle_seed))
    counts = training.valid[order].sum(axis=1)
    if int(counts.sum()) != training.tokens:
        raise RuntimeError("Epoch batches must cover every token exactly once")
    updates = len(order)
    start_step = previous["updates"] if continuing else 0
    initial_updates = (previous["initial_updates"] if continuing else
                       previous.get("global_updates", previous.get("updates", 0)))
    total_updates = initial_updates + updates
    indices = torch.from_numpy(order.reshape(updates, ACCUMULATION, MICROBATCH)).cuda()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    config = (saved["config"] if saved is not None else
              dict(MODEL_CONFIG, bookend_loop=True, bookend_window=256, vocab_size=vocab_size))
    if bookend_passes is not None:
        if saved is not None and config.get("bookend_passes", 2) != bookend_passes:
            raise ValueError("The resume checkpoint must use the requested bookend pass count")
        config["bookend_passes"] = bookend_passes
    if untie_bookend:
        if saved is not None and config["layers"] != 5:
            raise ValueError("The resume checkpoint must have an independent final block")
        config["layers"] = 5
    attention_config = {}
    if inkling_relative_position:
        attention_config["position_encoding"] = "inkling_relative"
    if inkling_qk_clip is not None:
        attention_config["qk_l2_mode"] = "inkling_clip" if inkling_qk_clip else "none"
    if inkling_value_rms:
        attention_config["value_rms_norm"] = True
    if inkling_attention_sink:
        attention_config["inkling_attention_sink"] = True
    if inkling_attention_output_gate:
        attention_config["inkling_attention_output_gate"] = True
    if inkling_loop_message_gates:
        attention_config["inkling_loop_message_gates"] = True
    if saved is not None:
        saved_attention = {"qk_l2_mode": "none", **config}
        if any(saved_attention.get(key) != value for key, value in attention_config.items()):
            raise ValueError("The resume checkpoint must use the requested attention configuration")
    config.update(attention_config)
    if inkling_capped_swiglu:
        if saved is not None and config.get("expert_activation") != "inkling_capped_swiglu":
            raise ValueError("The resume checkpoint must use Inkling capped SwiGLU experts")
        config["expert_activation"] = "inkling_capped_swiglu"
    if boundary_attention_residuals or inkling_attention_residuals:
        residual_config = dict(block_attention_residuals=True, attn_res_boundary_only=boundary_attention_residuals)
        if inkling_attention_residuals:
            residual_config["attn_res_window_query"] = True
        if saved is not None and any(config.get(key, False) != value for key, value in residual_config.items()):
            raise ValueError("The resume checkpoint must use the requested attention residual configuration")
        config.update(residual_config)
    if saved is None and inkling_attention_residuals and config["position_encoding"] == "rope":
        config.setdefault("qk_l2_mode", "inkling_clip")
    inkling_depth_reads = config.get("block_attention_residuals", False) and not config.get(
        "attn_res_boundary_only", False)
    arm = BenchmarkArm("moe", {"config": config}, "cutlass_gelu", fused_anvil=True, compile_loss=True,
                       compile_spectral=True, total_steps=initial_updates + 12036, loss_reduction="sum",
                       turing_depth_reads=inkling_depth_reads)
    from matched import install
    install(arm.optimizer, output, arm.model)
    if fast_score and not hasattr(arm.model, "set_fast_scoring"):
        raise ValueError("Fast scoring requires the consolidated SM75 depth-read kernels")
    if saved is not None:
        if (config["vocab_size"] != vocab_size or previous["effective_batch"] != EFFECTIVE_BATCH
                or previous["tokenizer_source_sha256"] != metadata["tokenizer_source_sha256"]):
            raise ValueError("The resume checkpoint must match the vocabulary, batch and training slice")
        if continuing:
            if (previous["planned_updates"] != updates or not 0 < start_step < updates
                    or int(counts[:start_step].sum()) != previous["tokens_seen"]
                    or previous.get("train_raw_sha256") != train_meta["raw_sha256"]
                    or previous.get("tokenizer_source_sha256") != metadata.get("tokenizer_source_sha256")):
                raise ValueError("Partial checkpoint disagrees with the epoch's training data or batch order")
        elif previous["updates"] != previous["planned_updates"] or previous["tokens_seen"] != previous["train_tokens"]:
            raise ValueError("Resume from a complete epoch checkpoint")
        arm.model.load_state_dict(saved["model"], strict=True)
        arm.optimizer.load_state_dict(saved["optimizer"])
        arm.scaler.load_state_dict(saved["scaler"])
        arm.group, = arm.optimizer.param_groups
        if arm.group["step"] != initial_updates + start_step:
            raise ValueError("Checkpoint optimizer step disagrees with the recorded updates")
        arm.group["total_steps"] = initial_updates + 12036
        if continuing:
            arm.retries = previous["loss_scaling_retries"]
        del saved
    summary = {
        "gpu": torch.cuda.get_device_name(), "config": config, "experts": 4, "top_k": 1,
        "dataset": str(data / "dataset.json"), "seed": seed, "shuffle_seed": shuffle_seed, "epoch": epoch,
        "resume_from": str(resume_from) if resume_from else None,
        "resumed_at_update": start_step,
        "initial_updates": initial_updates, "planned_global_updates": total_updates,
        "parameters": sum(p.numel() for p in arm.model.parameters()),
        "microbatch": MICROBATCH, "accumulation": ACCUMULATION, "effective_batch": EFFECTIVE_BATCH,
        "overlap_microbatches": overlap_microbatches,
        "train_tokens": training.tokens, "train_raw_bytes": train_meta["raw_bytes"],
        "train_raw_sha256": train_meta["raw_sha256"],
        "tokenizer_source_sha256": metadata.get("tokenizer_source_sha256"),
        "flops_per_token": arm.flops_per_byte, "optimizer": "anvil2-momentum-gram-matched", "gram_beta": 0.95, "gram_ridge": 1e-10,
        "lr": lr, "warmup_start_lr": warmup_lr, "warmup_steps": warmup_steps,
        "precision": "fp16 operands with fp32 GEMM accumulation",
        "status": "initial_scoring" if heldout is not None else "capturing",
    }
    if inkling_depth_reads:
        summary["depth_read_kernel"] = "fused_sm75"
    save_json(output / "progress.json", summary)
    if heldout is not None:
        summary["initial_heldout"] = score(arm, heldout, heldout_meta["raw_bytes"], fast=fast_score)
        print("Initial heldout", summary["initial_heldout"], flush=True)
    summary["status"] = "capturing"
    save_json(output / "progress.json", summary)
    capture = capture_backward(arm, training, indices[0, 0], overwrite_gradients=overlap_microbatches)
    graph, static_rows, inv_tokens, graph_loss, error = capture
    overlapped = None
    if overlap_microbatches:
        overlapped = OverlappedBackward(arm, training, indices[0], capture, overwrite_gradients=True)
        error = overlapped.graph_error
        summary["overlap_gradient_max_relative_l2"] = overlapped.gradient_error
        summary["captured_gradients"] = "overwrite"
    del capture
    summary["graph_gradient_max_relative_l2"] = error
    print(f"Epoch {epoch}: {updates:,} updates over {training.tokens:,} tokens "
          f"(starting at global update {initial_updates + start_step:,})", flush=True)

    step_nats = torch.zeros((), device="cuda")
    # ANVIL compiles one spectral update per group of equally shaped matrices.
    spectral_shapes = len({p.shape for p in arm.group["params"] if p.requires_grad})
    spectral_compile_limit = max(torch._dynamo.config.recompile_limit, spectral_shapes)
    total_nats = previous["train_nats"] if continuing else 0.0
    seen = previous["tokens_seen"] if continuing else 0
    earlier_seconds = previous["train_seconds"] if continuing else 0.0
    partial = output / "partial.pt"

    def save_checkpoint(path: Path, result: dict) -> None:
        temporary = path.with_suffix(".tmp")
        torch.save({"config": config, "model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict(),
                    "scaler": arm.scaler.state_dict(), "result": result}, temporary)
        temporary.replace(path)

    monitor = Monitor(arm, output, order, metadata, updates)
    from weight_counts import save_weight_counts
    save_weight_counts(arm.model.state_dict(), output / "initial-weight-counts.json")
    monitor.probe(0)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step, (microbatches, token_count) in enumerate(
        zip(indices[start_step:], counts[start_step:], strict=True), start=start_step + 1,
    ):
        if step < warmup_steps:
            arm.group["lr"] = warmup_lr + (step - 1) / (warmup_steps - 1) * (lr - warmup_lr)
        else:
            arm.group["lr"] = lr
        inv_tokens.fill_(1.0 / int(token_count))
        for _ in range(8):
            if overlapped is None:
                arm.optimizer.zero_grad(set_to_none=False)
            step_nats.zero_()
            if overlapped is not None:
                overlapped.replay(microbatches, step_nats)
            else:
                for rows in microbatches:
                    static_rows.copy_(rows)
                    graph.replay()
                    step_nats.add_(graph_loss)
            arm.scaler.unscale_(arm.optimizer)
            monitor.before(step, torch.nn.utils.clip_grad_norm_(arm.model.parameters(), 1.0))
            with torch._dynamo.config.patch(recompile_limit=spectral_compile_limit):
                arm.scaler.step(arm.optimizer)
            arm.scaler.update()
            if arm.group["step"] == initial_updates + step:
                break
            arm.retries += 1
        else:
            raise FloatingPointError(f"Loss scaling gave up at step {step}")
        nats = step_nats.item()
        if not math.isfinite(nats):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        monitor.after(step, nats)
        total_nats += nats
        seen += int(token_count)
        save_partial = checkpoint_interval and step % checkpoint_interval == 0 and step < updates
        if step == start_step + 1 or step % 100 == 0 or step == updates or save_partial:
            elapsed = earlier_seconds + perf_counter() - start
            summary.update(status="training", updates=step, planned_updates=updates,
                           global_updates=initial_updates + step, tokens_seen=seen,
                           train_seconds=elapsed, train_tokens_per_second=seen / elapsed,
                           train_bits_per_token=total_nats / (seen * math.log(2)), loss_scaling_retries=arm.retries)
            if save_partial:
                save_checkpoint(partial, dict(summary, train_nats=total_nats))
            save_json(output / "progress.json", summary)
            print(f"{step:4}/{updates}  {seen / elapsed:,.0f} tok/s  "
                  f"{summary['train_bits_per_token']:.4f} running bits/token", flush=True)

    assert seen == training.tokens
    assert all(p.isfinite().all().item() for p in arm.model.parameters())
    assert all(value.isfinite().all().item() for state in arm.optimizer.state.values()
               for value in state.values() if torch.is_tensor(value))
    summary.update(status="scoring" if heldout is not None or score_train else "complete",
                   train_bpb=total_nats / (train_meta["raw_bytes"] * math.log(2)),
                   train_raw_bytes_per_second=train_meta["raw_bytes"] / summary["train_seconds"],
                   train_model_tflops=seen * arm.flops_per_byte / (summary["train_seconds"] * 1e12),
                   peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2)
    save_checkpoint(output / "latest.pt", summary)
    save_json(output / "progress.json", summary)
    del graph, overlapped
    torch.cuda.empty_cache()
    if heldout is not None:
        summary["heldout"] = score(arm, heldout, heldout_meta["raw_bytes"], fast=fast_score)
    if score_train:
        summary["status"] = "scoring_training_slice"
        save_json(output / "progress.json", summary)
        if heldout is not None:
            print("Final heldout", summary["heldout"], flush=True)
        summary["fixed_checkpoint_train"] = score(arm, training, train_meta["raw_bytes"], fast=fast_score)
    summary["status"] = "complete"
    save_json(output / "progress.json", summary)
    if checkpoint_interval:
        partial.unlink(missing_ok=True)
    print("Final", {"train_bpb": summary["train_bpb"], "heldout": summary.get("heldout"),
                    "model_tflops": summary["train_model_tflops"]}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-from", type=Path, help="Continue from an epoch or partial checkpoint")
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="Save a recovery checkpoint every N updates, disabled at zero")
    parser.add_argument("--score-train", action="store_true", help="Score the entire training slice after the epoch")
    parser.add_argument("--fast-score", action="store_true",
                        help="Score with FP16 residuals, fused SM75 inference, and overlapping CUDA graphs")
    parser.add_argument("--overlap-microbatches", action="store_true", help="Replay both microbatches on separate CUDA streams")
    parser.add_argument("--bookend-passes", type=int, help="Middle-pair passes through the bookend loop (default: 2)")
    parser.add_argument("--untie-bookend", action="store_true",
                        help="Use a fifth stored block for the final visit, initialized from the first block")
    parser.add_argument("--inkling-attention-sink", action="store_true",
                        help="Include an input-dependent sink logit in each attention head's softmax")
    parser.add_argument("--inkling-attention-output-gate", action="store_true",
                        help="Gate each attention output channel before the output projection")
    parser.add_argument("--inkling-loop-message-gates", action="store_true",
                        help="Restart each repeated bookend pass and mix in gated messages from the preceding pass")
    parser.add_argument("--inkling-relative-position", action="store_true",
                        help="Learn Inkling-style relative attention scores in place of RoPE")
    parser.add_argument("--inkling-qk-clip", action=argparse.BooleanOptionalAction,
                        help="Learn a query gain and clip Q/K heads at RMS 2 (default for fresh Inkling-style RoPE runs)")
    parser.add_argument("--inkling-value-rms", action="store_true",
                        help="Apply unweighted RMS normalization to each value head")
    parser.add_argument("--inkling-capped-swiglu", action="store_true",
                        help="Replace GELU experts with parameter-matched, softcapped SwiGLU experts")
    residuals = parser.add_mutually_exclusive_group()
    residuals.add_argument("--boundary-attention-residuals", action="store_true",
                           help="Add depth attention reads at two-visit boundaries")
    residuals.add_argument("--inkling-attention-residuals", action="store_true",
                           help="Use Inkling-style depth attention reads before every sublayer")
    args = parser.parse_args()
    train(args.data, args.out, args.seed, resume_from=args.resume_from, score_train=args.score_train,
          fast_score=args.fast_score,
          boundary_attention_residuals=args.boundary_attention_residuals,
          inkling_attention_residuals=args.inkling_attention_residuals,
          overlap_microbatches=args.overlap_microbatches,
          inkling_relative_position=args.inkling_relative_position,
          inkling_qk_clip=args.inkling_qk_clip, inkling_value_rms=args.inkling_value_rms,
          inkling_capped_swiglu=args.inkling_capped_swiglu, inkling_attention_sink=args.inkling_attention_sink,
          inkling_attention_output_gate=args.inkling_attention_output_gate,
          inkling_loop_message_gates=args.inkling_loop_message_gates,
          bookend_passes=args.bookend_passes, untie_bookend=args.untie_bookend,
          checkpoint_interval=args.checkpoint_interval)


if __name__ == "__main__":
    main()
