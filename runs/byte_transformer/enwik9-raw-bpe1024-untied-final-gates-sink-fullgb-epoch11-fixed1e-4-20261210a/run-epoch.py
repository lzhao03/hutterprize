"""Resume the 10-epoch run at fixed 1e-4, then fast-score epoch 11."""

import fcntl
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[2]
SOURCE = PROJECT / "forks/pre-output-gate"
RESULT = RUN / "result"
CONFIG = json.loads((RUN / "config.json").read_text())
PARENT = Path(CONFIG["parent_checkpoint"])
SCORER = PARENT.parents[1] / "run-epochs.py"
ENTRY = (
    "import src.kernels.turing.inkling_bookend_moe.bench;"
    "from experiments.byte_transformer.train_turing_bpe_moe import main; main()"
)


def record(status, **details):
    value = dict(status=status, epoch=11, lr=0.0001,
                 time=datetime.now().astimezone().isoformat(), **details)
    path = RUN / "status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(json.dumps(value), flush=True)


def execute(args, log):
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now().astimezone().isoformat()}\n")
        stream.flush()
        start = stream.tell()
        p = subprocess.run([sys.executable, "-u", *args], cwd=SOURCE,
                           stdout=stream, stderr=subprocess.STDOUT, check=False)
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(start)
        return p.returncode, stream.read()[-8000:]


def main():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    assert revision.startswith(CONFIG["source_commit"]), revision
    checkpoint = RESULT / "latest.pt"
    if not checkpoint.exists():
        for attempt in range(1, 4):
            partial = RESULT / "partial.pt"
            resume = partial if partial.exists() else RUN / "epoch-10-at-1e-4.pt"
            overlap = attempt < 3
            record("training", resume_from=str(resume), attempt=attempt, overlap_microbatches=overlap)
            args = [
                "-c", ENTRY, "--data", str(Path(CONFIG["original_dataset"]).parent), "--out", str(RESULT),
                "--resume-from", str(resume), "--checkpoint-interval", "500",
            ]
            if overlap:
                args.append("--overlap-microbatches")
            code, tail = execute(args, RESULT / "train.log")
            if code == 0:
                break
            if "OutOfMemoryError" not in tail or attempt == 3:
                raise RuntimeError(f"Training exited with {code}; see {RESULT / 'train.log'}")
    path = RESULT / "progress.json"
    if not path.exists() or "fixed_checkpoint_train" not in json.loads(path.read_text()):
        for attempt in (1, 2):
            record("fast_scoring", attempt=attempt, checkpoint=str(checkpoint))
            code, _ = execute([str(SCORER), "score", str(checkpoint)], RESULT / "score.log")
            if code == 0:
                break
        else:
            raise RuntimeError(f"Scoring exited with {code}; see {RESULT / 'score.log'}")
    p = json.loads(path.read_text())
    score = p["fixed_checkpoint_train"]
    assert p["epoch"] == 11 and p["global_updates"] == 152119
    assert p["lr"] == 0.0001 and p["warmup_steps"] == 0
    assert score["raw_bytes"] == 1_000_000_000 and score["fp16_residual_scoring"]
    record("complete", checkpoint=str(checkpoint), train_bpb=p["train_bpb"], score_bpb=score["bpb"],
           parent_score_bpb=CONFIG["parent_fixed_bpb"], bpb_change=score["bpb"]-CONFIG["parent_fixed_bpb"])


if __name__ == "__main__":
    with (RUN / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as exc:
            record("stopped", error=str(exc))
            raise
