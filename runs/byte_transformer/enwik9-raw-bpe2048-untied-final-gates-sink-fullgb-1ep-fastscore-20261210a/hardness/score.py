"""Measure per-token-type and per-context loss on the full BPE2048 training corpus."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from src.kernels.turing.inkling_bookend_moe import bench
from experiments.byte_transformer.train_turing_bpe_moe import CONTEXT, MICROBATCH, TokenRows, save_json


OUTPUT = Path(__file__).resolve().parent
EPOCH = OUTPUT.parent / "epoch-01"
GROUP_BATCHES = 64
SUBWINDOW = 128


@torch.inference_mode()
def main() -> None:
    checkpoint = EPOCH / "latest.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = state["result"]
    prior = json.loads((EPOCH / "progress.json").read_text())["fixed_checkpoint_train"]
    dataset = Path(result["dataset"])
    metadata = json.loads(dataset.read_text())
    split = metadata["splits"]["train"]
    vocab = metadata["vocab_size"]
    assert result["tokenizer_source_sha256"] == metadata["tokenizer_source_sha256"]
    assert result["train_raw_sha256"] == split["raw_sha256"]
    assert result["config"]["vocab_size"] == vocab == 2048
    assert result["tokens_seen"] == prior["tokens"] == split["tokens"]
    assert prior["fp16_residual_scoring"] and prior["raw_bytes"] == split["raw_bytes"]
    with checkpoint.open("rb") as source:
        checkpoint_hash = hashlib.file_digest(source, "sha256").hexdigest()
    tokenizer_hash = hashlib.sha256((dataset.parent / "tokenizer.json").read_bytes()).hexdigest()
    assert tokenizer_hash == metadata["tokenizer_source_sha256"]

    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    arm = bench.BenchmarkArm(
        "moe", {"config": state["config"]}, "cutlass_gelu", fused_anvil=True, compile_loss=True,
        compile_spectral=False, total_steps=result["global_updates"], loss_reduction="sum",
        turing_depth_reads=True,
    )
    arm.model.load_state_dict(state["model"], strict=True)
    arm.model.eval()
    arm.model.set_fast_scoring(True)
    del state

    corpus = TokenRows(dataset.parent, split, vocab, metadata["bos_id"])
    order = corpus.order(MICROBATCH)
    assert int(corpus.valid[order].sum()) == corpus.tokens
    rows = torch.from_numpy(order).cuda()
    targets = np.memmap(dataset.parent / split["filename"], dtype="<u2", mode="r")
    lengths = np.asarray(metadata["token_byte_lengths"], dtype=np.int32)
    window_nats = np.zeros(corpus.count, dtype=np.float64)
    window_bytes = np.zeros(corpus.count, dtype=np.int32)
    hotspot = np.zeros(corpus.count, dtype=np.uint8)
    hotspot_bpb = np.zeros(corpus.count, dtype=np.float32)
    id_counts = np.zeros(vocab, dtype=np.int64)
    id_nats = np.zeros(vocab, dtype=np.float64)
    buffer = torch.empty((GROUP_BATCHES, MICROBATCH * CONTEXT), device="cuda")
    report = dict(status="capturing", checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
                  raw_sha256=split["raw_sha256"], tokenizer_sha256=tokenizer_hash,
                  tokens=corpus.tokens, raw_bytes=split["raw_bytes"], batches=len(rows),
                  context=CONTEXT, subwindow=SUBWINDOW, reference_bpb=prior["bpb"])
    save_json(OUTPUT / "score.json", report)

    def token_nats(x, y):
        logits = arm.model(x).float().flatten(0, 1)
        return F.cross_entropy(logits, y.flatten(), reduction="none")

    forward = torch.compile(token_nats, fullgraph=True, dynamic=False)
    main_stream = torch.cuda.current_stream()
    captures = []
    with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        for first in rows[:2]:
            stream = torch.cuda.Stream()
            stream.wait_stream(main_stream)
            with torch.cuda.stream(stream):
                static = first.clone()
                for _ in range(3):
                    forward(*corpus.batch(static))
            main_stream.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                values = forward(*corpus.batch(static))
            captures.append((stream, static, graph, values))

        for sample_index, row in enumerate((rows[0], rows[len(rows) // 2], rows[-1])):
            reference = arm.loss(*corpus.batch(row)).item()
            stream, static, graph, values = captures[sample_index % len(captures)]
            stream.wait_stream(main_stream)
            with torch.cuda.stream(stream):
                static.copy_(row)
                graph.replay()
            main_stream.wait_stream(stream)
            actual = values.sum(dtype=torch.float64).item()
            if not math.isclose(actual, reference, rel_tol=3e-6, abs_tol=0.02):
                raise ValueError(f"Per-token loss disagrees with original scorer: {actual} vs {reference}")
        print("Per-token graphs match the fast scorer on three probes", flush=True)

        start = perf_counter()
        for first in range(0, len(rows), GROUP_BATCHES):
            stop = min(first + GROUP_BATCHES, len(rows))
            for stream, *_ in captures:
                stream.wait_stream(main_stream)
            for index, row in enumerate(rows[first:stop]):
                stream, static, graph, values = captures[index % len(captures)]
                with torch.cuda.stream(stream):
                    static.copy_(row)
                    graph.replay()
                    buffer[index].copy_(values)
            for stream, *_ in captures:
                main_stream.wait_stream(stream)

            first_window = first * MICROBATCH
            last_window = min(stop * MICROBATCH, corpus.count)
            token_start = first_window * CONTEXT
            token_end = min(last_window * CONTEXT, corpus.tokens)
            ids = targets[token_start:token_end]
            losses = buffer[:stop - first].flatten().cpu().numpy()[:ids.size]
            if not np.isfinite(losses).all() or (losses < -1e-5).any():
                raise FloatingPointError("Invalid per-token loss")
            byte_lengths = lengths[ids]
            id_counts += np.bincount(ids, minlength=vocab)
            id_nats += np.bincount(ids, weights=losses, minlength=vocab)

            padding = (last_window - first_window) * CONTEXT - ids.size
            if padding:
                losses = np.pad(losses, (0, padding))
                byte_lengths = np.pad(byte_lengths, (0, padding))
            shape = (-1, CONTEXT // SUBWINDOW, SUBWINDOW)
            sub_nats = losses.reshape(shape).sum(axis=2, dtype=np.float64)
            sub_bytes = byte_lengths.reshape(shape).sum(axis=2, dtype=np.int32)
            window_nats[first_window:last_window] = sub_nats.sum(axis=1)
            window_bytes[first_window:last_window] = sub_bytes.sum(axis=1)
            rates = sub_nats / (np.maximum(sub_bytes, 1) * math.log(2))
            hotspot[first_window:last_window] = rates.argmax(axis=1)
            hotspot_bpb[first_window:last_window] = rates.max(axis=1)

            if first == 0 or stop % 512 == 0 or stop == len(rows):
                elapsed = perf_counter() - start
                report.update(status="scoring", batches_done=stop, tokens_done=token_end, seconds=elapsed)
                save_json(OUTPUT / "score.json", report)
                print(f"{stop:,}/{len(rows):,} batches, {token_end / elapsed:,.0f} tokens/s", flush=True)

    assert int(id_counts.sum()) == corpus.tokens
    assert int(window_bytes.sum()) == int(id_counts @ lengths) == split["raw_bytes"]
    np.testing.assert_allclose(id_nats.sum(), window_nats.sum(), rtol=1e-12)
    bpb = float(window_nats.sum() / (math.log(2) * split["raw_bytes"]))
    if not math.isclose(bpb, prior["bpb"], rel_tol=3e-6, abs_tol=2e-6):
        raise ValueError(f"Full per-token scores do not match the verified BPB: {bpb} vs {prior['bpb']}")
    partial = OUTPUT / "losses.partial.npz"
    np.savez(partial, id_counts=id_counts, id_nats=id_nats, window_nats=window_nats,
             window_bytes=window_bytes, hotspot=hotspot, hotspot_bpb=hotspot_bpb)
    partial.replace(OUTPUT / "losses.npz")
    report.update(status="complete", bpb=bpb)
    save_json(OUTPUT / "score.json", report)
    print(f"Full-corpus loss matches the checkpoint score at {bpb:.9f} BPB", flush=True)


if __name__ == "__main__":
    main()
