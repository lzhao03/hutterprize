"""Train and fast-score each full enwik9 epoch in separate restartable processes."""

import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[2]
SOURCE = PROJECT / "forks/inkling-output-gate"
DATA = PROJECT / "runs/byte_transformer/enwik9-raw-bpe2048-full-corpus-20261210a/data"
from lr_schedule import EPOCHS, UPDATES, TOTAL, START, PEAK, FLOOR, WARMUP
TOKEN_COUNT = 394377352
SOURCE_COMMIT = "58c36c6"
TRAIN = (
    "import src.kernels.turing.inkling_bookend_moe.bench;"
    "from cosine_train import main; main()"
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def record(status, epoch, **fields):
    data = dict(status=status, epoch=epoch, epochs=EPOCHS,
                time=datetime.now().astimezone().isoformat(), **fields)
    write_json(RUN / "status.json", data)
    print(json.dumps(data), flush=True)


def execute(args, log):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now().astimezone().isoformat()} Starting {args[-1]}\n")
        stream.flush()
        start = stream.tell()
        result = subprocess.run([sys.executable, "-u", *args], cwd=SOURCE,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(start)
        return result.returncode, stream.read()[-8000:]


def score_epoch(checkpoint):
    import torch
    from src.kernels.turing.inkling_bookend_moe import bench
    from experiments.byte_transformer.train_turing_bpe_moe import TokenRows, score

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = state["result"]
    assert result["updates"] == UPDATES and result["tokens_seen"] == TOKEN_COUNT
    assert result["global_updates"] == result["epoch"] * UPDATES
    metadata = read_json(DATA / "dataset.json")
    split = metadata["splits"]["train"]
    assert result["train_raw_sha256"] == split["raw_sha256"]
    assert result["tokenizer_source_sha256"] == metadata["tokenizer_source_sha256"]
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    arm = bench.BenchmarkArm(
        "moe", {"config": state["config"]}, "cutlass_gelu", fused_anvil=True, compile_loss=True,
        compile_spectral=False, total_steps=result["global_updates"], loss_reduction="sum",
        turing_depth_reads=True,
    )
    arm.model.load_state_dict(state["model"], strict=True)
    del state
    corpus = TokenRows(DATA, split, metadata["vocab_size"], metadata["bos_id"])
    scored = score(arm, corpus, split["raw_bytes"], fast=True)
    assert scored["tokens"] == TOKEN_COUNT
    result["fixed_checkpoint_train"] = scored
    write_json(checkpoint.parent / "progress.json", result)
    print(json.dumps(scored), flush=True)


def train_epoch(directory, last, epoch, overlap):
    args = [
        "-c", TRAIN, "--data", str(DATA), "--out", str(directory), "--seed", "42",
        "--checkpoint-interval", "500", "--inkling-attention-residuals", "--inkling-capped-swiglu",
        "--bookend-passes", "2", "--inkling-loop-message-gates", "--inkling-attention-sink",
        "--untie-bookend", "--inkling-attention-output-gate", "--inkling-value-rms",
    ]
    partial = directory / "partial.pt"
    for attempt in range(3):
        resume = partial if partial.exists() else last
        command = [*args]
        if overlap:
            command.append("--overlap-microbatches")
        if resume is not None:
            command.extend(("--resume-from", str(resume)))
        record("training", epoch, directory=str(directory), attempt=attempt + 1,
               overlap_microbatches=overlap, resume_from=str(resume) if resume else None)
        code, tail = execute(command, directory / "train.log")
        if code == 0:
            return overlap
        if "OutOfMemoryError" not in tail or attempt == 2:
            raise RuntimeError(f"Training exited with {code}; see {directory / 'train.log'}")
        if attempt == 1:
            overlap = False
    raise AssertionError("Training retry loop did not return")


def main():
    with (RUN / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (RUN / "runner.pid").write_text(f"{os.getpid()}\n")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
        assert revision.startswith(SOURCE_COMMIT), revision
        write_json(RUN / "config.json", dict(
            epochs=EPOCHS, tokens_per_epoch=TOKEN_COUNT, updates_per_epoch=UPDATES,
            source=str(SOURCE), commit=revision, data=str(DATA), seed=42,
            score_full_slice_each_epoch=True, lr_schedule="linear warmup then global cosine", warmup_steps=WARMUP, warmup_start=START, peak_lr=PEAK, final_lr=FLOOR, total_updates=TOTAL,
        ))
        summaries = []
        last = None
        overlap = True
        for epoch in range(1, EPOCHS + 1):
            directory = RUN / f"epoch-{epoch:02d}"
            directory.mkdir(exist_ok=True)
            checkpoint = directory / "latest.pt"
            try:
                if not checkpoint.exists():
                    overlap = train_epoch(directory, last, epoch, overlap)
                path = directory / "progress.json"
                result = read_json(path) if path.exists() else {}
                if "fixed_checkpoint_train" not in result:
                    for attempt in range(2):
                        record("fast_scoring", epoch, directory=str(directory), attempt=attempt + 1)
                        code, _ = execute([str(__file__), "score", str(checkpoint)], directory / "score.log")
                        if code == 0:
                            break
                    else:
                        raise RuntimeError(f"Scoring exited with {code}; see {directory / 'score.log'}")
                    result = read_json(path)
                assert result["epoch"] == epoch and result["global_updates"] == epoch * UPDATES
                assert result["fixed_checkpoint_train"]["fp16_residual_scoring"]
                assert result["fixed_checkpoint_train"]["tokens"] == TOKEN_COUNT
                overlap = result["overlap_microbatches"]
                summaries.append({key: result[key] for key in (
                    "epoch", "global_updates", "train_bpb", "current_lr", "train_seconds", "train_model_tflops",
                    "loss_scaling_retries", "fixed_checkpoint_train", "overlap_microbatches")})
                write_json(RUN / "epochs.json", summaries)
                last = checkpoint
                record("epoch_complete", epoch, checkpoint=str(last),
                       train_bpb=result["train_bpb"], score_bpb=result["fixed_checkpoint_train"]["bpb"])
            except BaseException as exc:
                record("stopped", epoch, error=str(exc))
                raise
        record("complete", EPOCHS, checkpoint=str(last))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "score":
        score_epoch(Path(sys.argv[2]))
    else:
        main()
