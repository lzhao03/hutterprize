"""Modal scaffold for isolated byte-Transformer/H-Net training runs.

This file only defines remote images/functions. Importing or byte-compiling it does
not launch remote work, create volumes, upload data, or require credentials.
"""

from pathlib import Path
import json
import os
import re
import subprocess
import sys
import uuid

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/workspace"
APP_NAME = "hutter-experiments"
DATA_BYTES = 1_000_000_000
BYTE_VARIANTS = ("plain", "ppm", "inkling-kv", "rope", "rope-gdn2")
MODELS = (*BYTE_VARIANTS, "hnet")
BYTE_OPTIMIZERS = ("adamw", "muon-only", "anvil2-only")
HNET_OPTIMIZERS = ("adamw", "anvil2-only")
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")

app = modal.App(APP_NAME)
corpus = modal.Volume.from_name("hutter-enwik9", create_if_missing=True)
runs = modal.Volume.from_name("hutter-runs", create_if_missing=True)

base = modal.Image.debian_slim(python_version="3.12")
prep_image = base.apt_install("curl", "unzip").add_local_file(
    ROOT / "download.sh", f"{REMOTE}/download.sh"
)
image = (
    base.apt_install("clang")
    .pip_install(
        "torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128"
    )
    .pip_install("numpy>=1.26,<3", "matplotlib>=3.8,<4")
    .add_local_file(ROOT / "train.py", f"{REMOTE}/train.py")
    .add_local_file(ROOT / "corpus.py", f"{REMOTE}/corpus.py")
    .add_local_dir(
        ROOT / "experiments",
        f"{REMOTE}/experiments",
        ignore=["**/__pycache__/**", "**/*.pyc"],
    )
)


def validate_run_name(name):
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(
            "run_name must match [A-Za-z0-9][A-Za-z0-9_-]{0,79} "
            "and must not contain separators or dots"
        )
    return name


def build_command(
    model="rope",
    optimizer="anvil2-only",
    run_name="",
    nbytes=4096,
    offset=990_000_000,
    epochs=1,
    context=1024,
    batch_size=1,
    target_bytes=4,
    precision="bf16",
    layers=6,
    compile_model=False,
):
    """Validate inputs and return (argv, relative output directory)."""
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if model not in MODELS:
        raise ValueError(f"model must be one of: {', '.join(MODELS)}")
    is_hnet = model == "hnet"
    if layers < 1 or (is_hnet and (layers != 6 or compile_model)):
        raise ValueError("layers must be positive; depth/compile overrides are Transformer-only")
    valid_optimizers = HNET_OPTIMIZERS if is_hnet else BYTE_OPTIMIZERS
    if optimizer not in valid_optimizers:
        raise ValueError(
            f"optimizer for {model} must be one of: {', '.join(valid_optimizers)}"
        )
    if not is_hnet and target_bytes != 4:
        raise ValueError("target_bytes is only supported for model='hnet'")
    if nbytes <= 0:
        raise ValueError("nbytes must be positive")
    if offset < 0 or offset + nbytes > DATA_BYTES:
        raise ValueError("offset/nbytes must stay inside the 1,000,000,000-byte corpus")
    if epochs <= 0 or context <= 0 or batch_size <= 0:
        raise ValueError("epochs, context, and batch_size must be positive")
    if is_hnet and not 1 < target_bytes <= context:
        raise ValueError("H-Net target_bytes must satisfy 1 < target_bytes <= context")

    name = validate_run_name(run_name or f"{model}-{uuid.uuid4().hex[:12]}")
    family = "hnet" if is_hnet else "byte_transformer"
    output = f"runs/{family}/{name}"

    if is_hnet:
        argv = [
            sys.executable,
            "-u",
            "-m",
            "experiments.hnet.memorize",
            "--optimizer",
            optimizer,
            "--offset",
            str(offset),
            "--bytes",
            str(nbytes),
            "--context",
            str(context),
            "--batch-size",
            str(batch_size),
            "--smoothing",
            "scan",
            "--epochs",
            str(epochs),
            "--target-bytes",
            str(target_bytes),
            "--eval-every",
            "200",
            "--probe-blocks",
            "64",
            "--precision",
            precision,
            "--save-probs",
            "--output-dir",
            output,
            "--no-trackio",
        ]
    else:
        argv = [
            sys.executable,
            "-u",
            "-m",
            "experiments.byte_transformer.train",
            "--variant",
            model,
            "--optimizer",
            optimizer,
            "--offset",
            str(offset),
            "--bytes",
            str(nbytes),
            "--context",
            str(context),
            "--batch-size",
            str(batch_size),
            "--epochs",
            str(epochs),
            "--eval-every",
            "200",
            "--probe-blocks",
            "64",
            "--precision",
            precision,
            "--output-dir",
            output,
            "--no-trackio",
        ]
    if not is_hnet:
        argv.extend(["--layers", str(layers)])
        if compile_model:
            argv.append("--compile-model")
    return argv, output


@app.function(
    image=prep_image,
    volumes={f"{REMOTE}/data": corpus},
    timeout=3600,
    max_containers=1,
)
def prepare_data():
    """Download/verify enwik9 into the persistent corpus volume."""
    subprocess.run(["bash", f"{REMOTE}/download.sh"], check=True, cwd=REMOTE)
    corpus.commit()
    return "verified /workspace/data/enwik9"


@app.function(
    image=image,
    gpu="L4",
    cpu=1,
    memory=2048,
    timeout=6 * 3600,
    volumes={
        f"{REMOTE}/data": corpus.with_mount_options(read_only=True),
        f"{REMOTE}/runs": runs,
    },
)
def train(
    model: str = "rope",
    optimizer: str = "anvil2-only",
    run_name: str = "",
    nbytes: int = 4096,
    offset: int = 990_000_000,
    epochs: int = 1,
    context: int = 1024,
    batch_size: int = 1,
    target_bytes: int = 4,
    precision: str = "bf16",
    layers: int = 6,
    compile_model: bool = False,
):
    """Run one isolated training job and persist its output directory."""
    argv, output = build_command(
        model=model,
        optimizer=optimizer,
        run_name=run_name,
        nbytes=nbytes,
        offset=offset,
        epochs=epochs,
        context=context,
        batch_size=batch_size,
        target_bytes=target_bytes,
        precision=precision,
        layers=layers,
        compile_model=compile_model,
    )
    data_path = Path(REMOTE) / "data" / "enwik9"
    if not data_path.is_file() or data_path.stat().st_size != DATA_BYTES:
        raise RuntimeError(
            "missing or invalid /workspace/data/enwik9; run prepare_data first"
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable in the Modal container")

    output_path = Path(REMOTE) / output
    if output_path.exists():
        raise FileExistsError(f"remote output directory already exists: {output}")
    print(f"remote run output: /workspace/{output}", flush=True)
    try:
        env = os.environ.copy()
        if compile_model:
            env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        subprocess.run(argv, cwd=REMOTE, env=env, check=True)
    finally:
        runs.commit()

    summary_path = output_path / "summary.json"
    result = {"output": output, "summary": None}
    if summary_path.is_file():
        result["summary"] = json.loads(summary_path.read_text())
    return result


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=900, retries=0,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True)})
def batch_sweep(variant: str = "rope-gdn2", precision: str = "bf16", batches: str = "1,4,8,16", width: int = 256) -> str:
    """One short L4 allocation; no checkpoints, diagnostics, or full epochs."""
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    from experiments.byte_transformer.bench_gdn2_batches import main

    return json.dumps(main(variant, precision, tuple(int(b) for b in batches.split(",")), width), indent=2)


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=600, retries=0,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def profile_rope(compiled: bool = False) -> str:
    """Profile the baseline batch-16 BF16 step; store a trace and separate timings."""
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    if compiled:
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.profile_l4 import main

    out = Path("runs/byte_transformer") / f"rope-l4-profile-{uuid.uuid4().hex[:12]}"
    print(f"profile directory: {out}", flush=True)
    report = main(out, compiled=compiled)
    runs.commit()
    return json.dumps({"output": str(out), "wall_median_ms": report["wall_median_ms"]})


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=900, retries=0,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True)})
def compile_rope() -> str:
    """Paired eager vs cold-cache Inductor; optimizer stays eager in both arms."""
    from tempfile import TemporaryDirectory

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    with TemporaryDirectory() as cache:
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=cache, TRITON_CACHE_DIR=f"{cache}/triton",
                          TORCHINDUCTOR_COMPILE_THREADS="1")
        from experiments.byte_transformer.bench_gdn2_batches import main

        return json.dumps(main("rope", "bf16", (16,), 256, (False, True)), indent=2)


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=900, retries=0,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True)})
def compare_gelu() -> str:
    """Compiled exact vs tanh GELU on alternating timed windows."""
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_gelu import run

    return json.dumps(run(), indent=2)


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=900, retries=0,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def compiled_buffers() -> str:
    from functools import partial
    from tempfile import TemporaryDirectory

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    out = Path("runs/byte_transformer") / f"compiled-buffers-{uuid.uuid4().hex[:12]}"
    out.mkdir(exist_ok=False)
    print(f"artifact directory: {out}", flush=True)
    with TemporaryDirectory() as cache:
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=cache, TORCHINDUCTOR_COMPILE_THREADS="1")
        from experiments.byte_transformer.bench_gdn2_batches import main
        from experiments.byte_transformer.compiled_buffers import inspect

        result = main("rope", "bf16", (16, 32, 64), 256, (True,), partial(inspect, out, cache))
    (out / "sweep.json").write_text(json.dumps(result, indent=2))
    runs.commit()
    return str(out)
