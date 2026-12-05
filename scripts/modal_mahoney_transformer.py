"""Run the cmix-neif-2.0 neural predictor on the prepared enwik9 features."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from scripts.modal_experiments import REMOTE, runs, train_base, validate_run_name, with_training_sources


app = modal.App("hutter-mahoney-transformer")
revision = "35d1957a5074db802fc134126afc77b76d931761"
source = Path("/opt/cmix-neif")
features = Path(REMOTE) / "runs/mahoney_features/cmix-neif-v2-raw100m-v1"
image = with_training_sources(
    train_base.apt_install("git")
    .run_commands(
        f"git init -q {source} && git -C {source} fetch -q --depth=1 "
        f"https://github.com/marwoelk/cmix-neif-2.0.git {revision} "
        f"&& git -C {source} checkout -q --detach FETCH_HEAD"
    )
    .pip_install(
        "fla-core==0.5.1",
        "flash-linear-attention==0.5.1",
        "einops==0.8.1",
        "transformers==5.14.0",
        "pytorch-optimizer==3.10.1",
        "jaxtyping==0.3.11",
        "tqdm==4.68.4",
    )
).add_local_file(Path(__file__).with_name("modal_experiments.py"), "/root/scripts/modal_experiments.py")


@app.function(image=image, timeout=300)
def check_image() -> str:
    from importlib.metadata import version

    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise RuntimeError("Upstream source revision mismatch")
    return json.dumps({p: version(p) for p in ("torch", "fla-core", "pytorch-optimizer")})


@app.function(
    image=image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288, retries=0,
    timeout=12 * 3600, max_containers=1, scaledown_window=2, volumes={f"{REMOTE}/runs": runs},
)
def train(run_name: str, epochs: int, batch: int, smoke: bool, resume: bool) -> None:
    if epochs < 1 or batch < 1:
        raise ValueError("epochs and batch must be positive")
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    runs.reload()
    splits = ("smoke",) if smoke else ("train", "heldout")
    for split in splits:
        if not (features / split / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing prepared {split} manifest under {features}")
    if resume and not out.is_dir():
        raise FileNotFoundError(out)
    out.mkdir(parents=True, exist_ok=resume)
    cache = features.parent / "cmix-neif-v2-l40s-torch291"
    env = dict(os.environ, PYTHONUNBUFFERED="1", TRITON_CACHE_DIR=str(cache / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TORCHINDUCTOR_COMPILE_THREADS="1",
               PYTORCH_ALLOC_CONF="expandable_segments:True")
    with TemporaryDirectory() as directory:
        local = Path(directory)
        stage_started = time.monotonic()
        for split in splits:
            print(f"Staging {split} features to local disk", flush=True)
            shutil.copytree(features / split, local / split)
        stage_seconds = time.monotonic() - stage_started
        print(f"Staged {splits} in {stage_seconds:.1f}s", flush=True)
        cmd = [sys.executable, "-u", "-m", "experiments.byte_transformer.mahoney_transformer_train",
               "--upstream", str(source / "training/tf"), "--out", str(out),
               "--features", str(local / splits[0]), "--heldout-features", str(local / splits[-1]),
               "--epochs", str(1 if smoke else epochs), "--batch", str(batch), "--seq-len", "2048"]
        with (out / "launcher.jsonl").open("a") as log:
            print(json.dumps(dict(upstream_commit=revision, splits=splits, stage_seconds=stage_seconds,
                                  epochs=1 if smoke else epochs, batch=batch, smoke=smoke, resume=resume)), file=log)
        last_commit = time.monotonic()
        try:
            with (out / "trainer.log").open("a", buffering=1) as log, subprocess.Popen(
                cmd, cwd=REMOTE, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    if time.monotonic() - last_commit >= 60:
                        runs.commit()
                        last_commit = time.monotonic()
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, cmd)
        finally:
            runs.commit()


@app.local_entrypoint()
def main(run_name: str, epochs: int = 2, batch: int = 16, smoke: bool = False,
         resume: bool = False, wait_for_features: bool = False) -> None:
    remote = wait_and_train if wait_for_features else train
    remote.remote(validate_run_name(run_name), epochs, batch, smoke, resume)


@app.function(image=image, cpu=0.125, memory=256, retries=0, timeout=15 * 3600,
              volumes={f"{REMOTE}/runs": runs})
def wait_and_train(run_name: str, epochs: int, batch: int, smoke: bool, resume: bool) -> None:
    splits = ("smoke",) if smoke else ("train", "heldout")
    deadline = time.monotonic() + 2 * 3600
    while time.monotonic() < deadline:
        runs.reload()
        if all((features / split / "manifest.json").exists() for split in splits):
            print("Feature manifests ready, allocating L40S", flush=True)
            train.remote(run_name, epochs, batch, smoke, resume)
            return
        time.sleep(30)
    raise TimeoutError(f"Feature manifests missing after two hours under {features}")
