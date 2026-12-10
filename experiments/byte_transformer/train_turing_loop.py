"""Train the byte-only RoPE loop with resumable local CUDA checkpoints."""

import argparse
import hashlib
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch
import torch.nn.functional as F

from .model import ByteTransformer
from .optimizers import make_optimizer
from .tensor_stats import TrainingTensorStats
from .train import update_lr
from .turing_attention import enable_turing_attention_backward
from .turing_weight_grad import enable_turing_split_weight_grad


CONTEXT = 1024
BATCH_SIZE = 64
SEED = 42
CHECKPOINT_EVERY = 256
DEFAULT_WARMUP_STEPS = 50
DEFAULT_WARMUP_START_LR = 1e-4
COMPILED_SCORE_MIN_BYTES = 10_000_000
MODEL_CONFIG = dict(context=CONTEXT, width=256, heads=4, layers=4,
                    position_encoding="rope", loop_middle=True, fp16_residual=True)


class Corpus:
    def __init__(self, path: Path):
        self.nbytes = path.stat().st_size
        if not self.nbytes:
            raise ValueError("The corpus is empty")
        self.full_rows, self.tail = divmod(self.nbytes, CONTEXT)
        self.rows = self.full_rows + bool(self.tail)
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.full = self.data[:self.full_rows * CONTEXT].reshape(self.full_rows, CONTEXT)

    def batch(self, rows: np.ndarray, batch_size: int):
        values = np.zeros((batch_size, CONTEXT), dtype=np.uint8)
        full = rows < self.full_rows
        values[np.flatnonzero(full)] = self.full[rows[full]]
        tail = np.flatnonzero(~full)
        if tail.size:
            values[tail[0], :self.tail] = self.data[-self.tail:]
        y = torch.from_numpy(values).to(device="cuda", dtype=torch.long)
        if tail.size:
            y[tail[0], self.tail:] = -100
        y[len(rows):] = -100
        x = torch.zeros_like(y)
        x[:, 1:] = y[:, :-1].clamp_min(0)
        return x, y, int(full.sum()) * CONTEXT + int(tail.size) * self.tail


def save_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _score_batch(model: ByteTransformer, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(x).float().flatten(0, 1), y.flatten(), reduction="sum")


_compiled_score_batch = torch.compile(_score_batch, fullgraph=True, dynamic=False)


@torch.inference_mode()
def probe_bpb(model: ByteTransformer, corpus: Corpus, *, full: bool = False, precision: str = "fp32") -> float:
    if precision not in ("fp32", "fp16"):
        raise ValueError("Scoring precision must be fp32 or fp16")
    if full:
        rows = np.arange(corpus.rows)
    else:
        random = np.random.default_rng(SEED + 100_000)
        rows = np.sort(random.choice(corpus.rows, size=min(corpus.rows, 1024), replace=False))
    compiled = full and corpus.nbytes >= COMPILED_SCORE_MIN_BYTES
    fp16 = precision == "fp16"
    batch_size = 16 if compiled or fp16 else 8
    score_batch = _compiled_score_batch if compiled else _score_batch
    total_loss = 0.0
    total_bytes = 0
    was_training = model.training
    matmul = torch.backends.cuda.matmul
    accumulation = matmul.allow_fp16_accumulation
    reduction = matmul.allow_fp16_reduced_precision_reduction
    split_k = getattr(matmul, "allow_fp16_reduced_precision_reduction_split_k", None)
    model.eval()
    try:
        if fp16:
            matmul.allow_fp16_accumulation = False
            matmul.allow_fp16_reduced_precision_reduction = False
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                # The compiled graph handles the last batch using ignored targets.
                x, y, nbytes = corpus.batch(batch, batch_size if compiled else len(batch))
                total_loss += score_batch(model, x, y).item()
                total_bytes += nbytes
    finally:
        if fp16:
            matmul.allow_fp16_accumulation = accumulation
            matmul.allow_fp16_reduced_precision_reduction = reduction if split_k is None else (reduction, split_k)
        model.train(was_training)
    if not math.isfinite(total_loss):
        raise FloatingPointError(f"Nonfinite {precision} scoring loss")
    return total_loss / (total_bytes * math.log(2))


def model_flops_per_byte(model: ByteTransformer) -> float:
    width, visits = model.width, len(model.loop_order)
    ffn_width = model.blocks[0].ff[0].out_features
    flops = 6 * visits * (4 * width**2 + 2 * width * ffn_width)
    context = model.context
    attention_pairs = 0
    for index in model.loop_order:
        block = model.blocks[index]
        window = min(block.attention_window or context, context)
        attention_pairs += window * (2 * context - window + 1) // 2
        if hasattr(block, "relative_position_bias"):
            relative = block.relative_position_bias
            flops += 6 * model.heads * relative.rank * (width + min(relative.extent, context))
        if hasattr(block, "attention_sink"):
            flops += 6 * block.attention_sink.weight.numel()
        if hasattr(block, "attention_output_gate"):
            flops += 6 * block.attention_output_gate.weight.numel()
    flops += 12 * width * attention_pairs / context + 6 * model.emb.num_embeddings * width
    if model.block_attention_residuals:
        sources = completed = 0
        for visit, index in enumerate(model.loop_order):
            block = model.blocks[index]
            if visit in model.loop_message_starts:
                completed = 1  # Restore the depth sources at the loop entrance.
            if visit - visit % model.attn_res_block_size in model.loop_message_starts:
                flops += 6 * sum(gate.down.weight.numel() + gate.out.weight.numel() for gate in block.loop_message_gates)
            boundary = visit % model.attn_res_block_size == 0
            if model.attn_res_boundary_only:
                if visit and boundary:
                    sources += completed + 1
            elif visit:
                sources += (completed + 1) * block.attn_res_qkv.query.size(1)
            if boundary:
                completed += 1
            if not model.attn_res_boundary_only:
                sources += completed + 1
        sources += completed + 1
        # Each source contributes a query dot and a weighted value, plus their backward.
        flops += 12 * width * sources
    return flops


def train(
    data: Path, output: Path, epochs: int, resume: bool, *, compile_loss: bool = False,
    batch_size: int = BATCH_SIZE, six_block_pairs: bool = False,
    boundary_attention_residuals: bool = False, heldout_data: Path | None = None,
    stats_every: int = 0,
    bookend_loop: bool = False, bookend_window: int = 0,
    fixed_lr: float | None = None, exp_lr: tuple[float, float] | None = None,
    warmup_steps: int | None = None, warmup_start_lr: float | None = None,
    score_precision: str = "fp32",
) -> None:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if stats_every < 0:
        raise ValueError("Stats sampling interval must be nonnegative")
    if score_precision not in ("fp32", "fp16"):
        raise ValueError("Scoring precision must be fp32 or fp16")
    if fixed_lr is not None and (not math.isfinite(fixed_lr) or fixed_lr <= 0):
        raise ValueError("Fixed learning rate must be finite and positive")
    exp_lr_kwargs = {}
    if exp_lr is not None:
        start_lr, end_lr = exp_lr
        if fixed_lr is not None or not math.isfinite(start_lr) or not 0 < end_lr <= start_lr:
            raise ValueError("Exponential decay requires finite rates with 0 < end <= start and no fixed rate")
        exp_lr_kwargs = dict(start_lr=start_lr, end_lr=end_lr)
    model_config = dict(MODEL_CONFIG)
    if six_block_pairs:
        model_config.update(layers=6, loop_middle_pairs=True)
    if bookend_loop:
        model_config["bookend_loop"] = True
    if bookend_window:
        model_config["bookend_window"] = bookend_window
    if boundary_attention_residuals:
        model_config.update(block_attention_residuals=True, attn_res_boundary_only=True)
    checkpoint = output / "latest.pt"
    manifest = output / "run.json"
    with data.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    corpus = Corpus(data)
    heldout = Corpus(heldout_data) if heldout_data is not None else None
    steps_per_epoch = math.ceil(corpus.rows / batch_size)
    total_steps = epochs * steps_per_epoch
    if exp_lr is not None and start_lr != end_lr and total_steps < 2:
        raise ValueError("Exponential decay between distinct rates requires at least two updates")
    saved_options = json.loads(manifest.read_text()) if resume else {}
    if warmup_steps is None:
        if resume:
            warmup_steps = saved_options.get("warmup_steps", 0)
        elif fixed_lr is not None and total_steps >= 2:
            warmup_steps = min(DEFAULT_WARMUP_STEPS, total_steps)
        else:
            warmup_steps = 0
    if warmup_start_lr is None:
        default_start_lr = DEFAULT_WARMUP_START_LR
        if fixed_lr is not None:
            default_start_lr = min(default_start_lr, fixed_lr)
        warmup_start_lr = saved_options.get("warmup_start_lr", default_start_lr)
    if warmup_steps:
        if warmup_steps < 2 or fixed_lr is None:
            raise ValueError("Warmup requires a fixed learning rate and at least two steps")
        if not 0 < warmup_start_lr <= fixed_lr:
            raise ValueError("Warmup start rate must be positive and at most the fixed learning rate")
        if warmup_steps > total_steps:
            raise ValueError("Warmup exceeds the number of training steps")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    options = dict(data=str(data.resolve()), data_sha256=sha256, train_bytes=corpus.nbytes,
                   epochs=epochs, steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                   model=model_config, batch_size=batch_size, seed=SEED,
                   optimizer="anvil2-only", cautious_decay=True, spectral_precision="fp16",
                   lr_schedule="exp", gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    if fixed_lr is not None:
        options.update(lr_schedule="fixed", fixed_lr=fixed_lr)
    if exp_lr is not None:
        options.update(exp_lr_start=start_lr, exp_lr_end=end_lr)
    if warmup_steps:
        options.update(warmup_steps=warmup_steps, warmup_start_lr=warmup_start_lr)
    if compile_loss:
        options["compile_loss"] = True
    if stats_every:
        options["stats_every"] = stats_every
    if score_precision != "fp32":
        options["score_precision"] = score_precision
    if heldout is not None:
        with heldout_data.open("rb") as stream:
            heldout_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        options.update(heldout_data=str(heldout_data.resolve()), heldout_data_sha256=heldout_sha256,
                       heldout_bytes=heldout.nbytes)
    if resume:
        if saved_options != options:
            raise ValueError("Run settings or corpus differ from the checkpoint")
    else:
        save_json(manifest, options)

    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(SEED)
    model = ByteTransformer(**model_config).cuda().train()
    flops_per_byte = model_flops_per_byte(model)
    enable_turing_split_weight_grad(model)
    enable_turing_attention_backward(model)
    forward = model if compile_loss else torch.compile(model, fullgraph=True, dynamic=False)

    def objective(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = forward(inputs)
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())

    training_loss = torch.compile(objective, fullgraph=True, dynamic=False) if compile_loss else objective
    optimizer = make_optimizer(model, "anvil2-only", total_steps=total_steps,
                               cautious_decay=True, anvil_spectral_precision="fp16")
    scaler = torch.amp.GradScaler("cuda")
    group, = optimizer.param_groups
    state = dict(epoch=0, batch=0, step=0, epoch_nats=0.0, epoch_bytes=0,
                 epoch_seconds=0.0, overflow_retries=0, history=[])
    if resume:
        saved = torch.load(checkpoint, map_location="cuda", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        state = saved["state"]
        group, = optimizer.param_groups
        if group["step"] != state["step"]:
            raise ValueError("Checkpoint optimizer and run counters disagree")
        del saved
    tensor_stats = (
        TrainingTensorStats(output / "tensor_stats.jsonl", model.named_parameters(),
                            resume_step=state["step"] if resume else None)
        if stats_every else None
    )
    if resume and tensor_stats is not None and tensor_stats.samples != state["tensor_stats_samples"]:
        raise ValueError("Tensor stats log disagrees with the checkpoint")

    def save_checkpoint():
        if tensor_stats is not None:
            tensor_stats.sync()
            state["tensor_stats_samples"] = tensor_stats.samples
        temporary = output / "latest.tmp"
        with temporary.open("wb") as stream:
            torch.save(dict(config=model_config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), state=state), stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(checkpoint)

    def report(status, rate=None):
        progress = dict(status=status, timestamp=time(), completed_epochs=len(state["history"]),
                        step=state["step"], total_steps=total_steps, step_in_epoch=state["batch"],
                        steps_per_epoch=steps_per_epoch, bytes_in_epoch=state["epoch_bytes"],
                        overflow_retries=state["overflow_retries"], history=state["history"])
        if rate is not None:
            progress.update(bytes_per_second=rate, model_tflops=rate * flops_per_byte / 1e12)
        if state["epoch_bytes"]:
            progress["epoch_to_date_bpb"] = state["epoch_nats"] / (state["epoch_bytes"] * math.log(2))
        save_json(output / "progress.json", progress)
        print(json.dumps(progress, allow_nan=False), flush=True)

    print(json.dumps(options), flush=True)
    if not resume:
        save_checkpoint()
    report("complete" if state["epoch"] == epochs else "running")
    while state["epoch"] < epochs:
        order = np.random.default_rng(SEED + state["epoch"]).permutation(corpus.rows)
        window_start = perf_counter()
        window_bytes = 0
        for i in range(state["batch"], steps_per_epoch):
            rows = order[i * batch_size:(i + 1) * batch_size]
            x, y, nbytes = corpus.batch(rows, batch_size)
            step = state["step"] + 1
            if fixed_lr is None:
                group["lr"] = update_lr("exp", step, total_steps, **exp_lr_kwargs)
            elif step < warmup_steps:
                fraction = (step - 1) / (warmup_steps - 1)
                group["lr"] = warmup_start_lr + fraction * (fixed_lr - warmup_start_lr)
            else:
                group["lr"] = fixed_lr
            collect_stats = tensor_stats is not None and (
                step == 1 or i + 1 == steps_per_epoch or step % stats_every == 0
            )
            for retry in range(8):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = training_loss(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                snapshot = tensor_stats.capture() if collect_stats else None
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                observer = tensor_stats.observe_anvil(optimizer) if collect_stats else nullcontext()
                with observer as anvil_update:
                    scaler.step(optimizer)
                scaler.update()
                nats = loss.detach().item()
                if not math.isfinite(nats):
                    raise FloatingPointError(f"Nonfinite loss on update {step}")
                if group["step"] == step:
                    if snapshot is not None:
                        tensor_stats.record(snapshot, step=step, epoch=state["epoch"] + 1,
                                            batch_rows=len(rows), lr=group["lr"], loss=loss, grad_norm=grad_norm,
                                            anvil_update=anvil_update, overflow_retries=retry,
                                            next_loss_scale=scaler.get_scale())
                    break
                state["overflow_retries"] += 1
            else:
                raise FloatingPointError(f"Loss scaling could not complete update {step}")
            state["batch"] = i + 1
            state["step"] = step
            state["epoch_nats"] += nats * nbytes
            state["epoch_bytes"] += nbytes
            window_bytes += nbytes
            if step in (1, 16) or step % CHECKPOINT_EVERY == 0 or i + 1 == steps_per_epoch:
                torch.cuda.synchronize()
                elapsed = perf_counter() - window_start
                state["epoch_seconds"] += elapsed
                save_checkpoint()
                report("running", window_bytes / elapsed)
                window_start, window_bytes = perf_counter(), 0

        if state["epoch_bytes"] != corpus.nbytes:
            raise RuntimeError("Epoch target count does not match the corpus size")
        epoch = dict(epoch=state["epoch"] + 1, step=state["step"],
                     target_bytes=state["epoch_bytes"], train_seconds=state["epoch_seconds"],
                     model_tflops=state["epoch_bytes"] * flops_per_byte / (state["epoch_seconds"] * 1e12),
                     online_train_bpb=state["epoch_nats"] / (corpus.nbytes * math.log(2)))
        epoch[f"{score_precision}_in_sample_probe_bpb"] = probe_bpb(model, corpus, precision=score_precision)
        if heldout is not None:
            epoch[f"{score_precision}_heldout_bpb"] = probe_bpb(model, heldout, full=True, precision=score_precision)
        state["history"].append(epoch)
        state.update(epoch=state["epoch"] + 1, batch=0, epoch_nats=0.0, epoch_bytes=0, epoch_seconds=0.0)
        save_checkpoint()
        report("complete" if state["epoch"] == epochs else "running")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/enwik9"))
    parser.add_argument("--heldout-data", type=Path, help="Score this entire byte slice after each epoch")
    parser.add_argument("--score-precision", choices=("fp32", "fp16"), default="fp32",
                        help="Forward precision for epoch-end scoring")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    lr_mode = parser.add_mutually_exclusive_group()
    lr_mode.add_argument("--fixed-lr", type=float,
                         help="Use this learning rate after warmup in place of exponential decay")
    lr_mode.add_argument("--exp-lr", type=float, nargs=2, metavar=("START", "END"),
                         help="Set the first and last learning rates for exponential decay")
    parser.add_argument("--warmup-steps", type=int,
                        help=f"Updates to reach --fixed-lr (default {DEFAULT_WARMUP_STEPS}, 0 disables warmup)")
    parser.add_argument("--warmup-start-lr", type=float,
                        help=f"First learning rate during warmup (default up to {DEFAULT_WARMUP_START_LR:g})")
    parser.add_argument("--stats-every", type=int, default=0,
                        help="Log FP32 tensor and ANVIL decay stats every N successful updates")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--six-block-pairs", action="store_true",
                          help="Use six stored blocks and repeat each middle pair")
    schedule.add_argument("--bookend-loop", action="store_true",
                          help="Use four stored blocks in the order 1, X, 2, 3, 2, 3, 1")
    parser.add_argument("--bookend-window", type=int, default=0,
                        help="Use this many causal tokens at X in the bookend loop")
    parser.add_argument("--boundary-attention-residuals", action="store_true",
                        help="Apply learned depth attention at residual-block boundaries and at the output")
    parser.add_argument("--compile-loss", action="store_true",
                        help="Compile cross-entropy in the same graph as the model")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.stats_every < 0:
        parser.error("--stats-every must be nonnegative")
    if args.bookend_window < 0 or (args.bookend_window and not args.bookend_loop):
        parser.error("--bookend-window requires --bookend-loop and a nonnegative window")
    train(args.data, args.output_dir, args.epochs, args.resume, compile_loss=args.compile_loss,
          batch_size=args.batch_size, six_block_pairs=args.six_block_pairs,
          boundary_attention_residuals=args.boundary_attention_residuals, heldout_data=args.heldout_data,
          stats_every=args.stats_every, bookend_loop=args.bookend_loop, bookend_window=args.bookend_window,
          fixed_lr=args.fixed_lr, exp_lr=tuple(args.exp_lr) if args.exp_lr is not None else None,
          warmup_steps=args.warmup_steps, warmup_start_lr=args.warmup_start_lr,
          score_precision=args.score_precision)
