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
import zlib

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
DEFAULT_TRAIN_GPU = "L40S"

app = modal.App(APP_NAME)
corpus = modal.Volume.from_name("hutter-enwik9", create_if_missing=True)
runs = modal.Volume.from_name("hutter-runs", create_if_missing=True)

base = modal.Image.debian_slim(python_version="3.12")
prep_image = base.apt_install("curl", "unzip").add_local_file(
    ROOT / "download.sh", f"{REMOTE}/download.sh"
)
train_base = (
    base.apt_install("clang")
    .pip_install(
        "torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128"
    )
    .pip_install("numpy>=1.26,<3", "matplotlib>=3.8,<4")
)


def with_training_sources(img):
    return (
        img.add_local_file(ROOT / "train.py", f"{REMOTE}/train.py")
        .add_local_file(ROOT / "corpus.py", f"{REMOTE}/corpus.py")
        .add_local_dir(
            ROOT / "experiments",
            f"{REMOTE}/experiments",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
    )


image = with_training_sources(train_base)
pair_image = with_training_sources(
    train_base.pip_install('fla-core==0.4.2', 'einops==0.8.1')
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
    lr_schedule="flat",
    cautious_decay=False,
):
    """Validate inputs and return (argv, relative output directory)."""
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be fp32 or bf16")
    if model not in MODELS:
        raise ValueError(f"model must be one of: {', '.join(MODELS)}")
    is_hnet = model == "hnet"
    if lr_schedule not in ('flat', 'exp') or (is_hnet and lr_schedule != 'flat'):
        raise ValueError('lr_schedule must be flat or exp; H-Net only supports flat')
    if cautious_decay and (is_hnet or optimizer != 'anvil2-only'):
        raise ValueError('--cautious-decay requires a byte Transformer with anvil2-only')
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
        argv.extend(["--layers", str(layers), "--defer-mixer"])
        if lr_schedule != 'flat':
            argv.extend(['--lr-schedule', lr_schedule])
        if cautious_decay:
            argv.append('--cautious-decay')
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
    gpu=DEFAULT_TRAIN_GPU,
    cpu=1,
    memory=2048,
    timeout=6 * 3600,
    retries=0,
    scaledown_window=2,
    volumes={
        f"{REMOTE}/data": corpus.with_mount_options(read_only=True),
        f"{REMOTE}/runs": runs,
    },
)
def train_gpu(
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
    lr_schedule: str = "flat",
    cautious_decay: bool = False,
):
    """Run one isolated GPU training job and persist its output directory."""
    runs.reload()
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
        lr_schedule=lr_schedule,
        cautious_decay=cautious_decay,
    )
    data_path = Path(REMOTE) / "data" / "enwik9"
    if not data_path.is_file() or data_path.stat().st_size != DATA_BYTES:
        raise RuntimeError(
            "missing or invalid /workspace/data/enwik9; run prepare_data first"
        )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable in the Modal container")
    print(f"GPU: {torch.cuda.get_device_name()}; torch: {torch.__version__}", flush=True)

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


@app.function(image=image, cpu=1, memory=2048, retries=0, timeout=6*3600, scaledown_window=2,
              volumes={f'{REMOTE}/runs': runs})
def mix(run_name: str):
    name = validate_run_name(run_name)
    output = f'runs/byte_transformer/{name}'
    runs.reload()
    subprocess.run([sys.executable, '-m', 'experiments.byte_transformer.finalize_mixer', output], cwd=REMOTE, check=True)
    runs.commit()
    return {'output': output, 'summary': json.loads((Path(REMOTE)/output/'summary.json').read_text())}


def _pipeline(gpu, gpu_timeout, **kwargs):
    if gpu not in ('L40S', 'L4'):
        raise ValueError('gpu must be L40S or L4')
    # Validate args before allocation; the name is fixed even for autogenerated labels.
    _, output = build_command(**kwargs)
    name = Path(output).name
    kwargs['run_name'] = name
    worker = train_gpu if gpu == DEFAULT_TRAIN_GPU and gpu_timeout is None else train_gpu.with_options(
        gpu=gpu, **({'timeout': gpu_timeout} if gpu_timeout is not None else {})
    )
    trained = worker.remote(**kwargs)
    if trained['output'] != output:
        raise RuntimeError('training output mismatch')
    return trained if kwargs['model'] == 'hnet' else mix.remote(name)


@app.function(image=base, cpu=0.125, memory=128, retries=0, timeout=13*3600, scaledown_window=2)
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
    gpu: str = DEFAULT_TRAIN_GPU,
    lr_schedule: str = "flat",
    cautious_decay: bool = False,
):
    """Coordinate one GPU training job and, for byte Transformers, CPU mixing."""
    kwargs = dict(model=model, optimizer=optimizer, run_name=run_name,
                  nbytes=nbytes, offset=offset, epochs=epochs, context=context,
                  batch_size=batch_size, target_bytes=target_bytes, precision=precision,
                  layers=layers, compile_model=compile_model)
    if lr_schedule != 'flat':
        kwargs['lr_schedule'] = lr_schedule
    if cautious_decay:
        kwargs['cautious_decay'] = True
    return _pipeline(gpu, None, **kwargs)


@app.function(image=base, cpu=0.125, memory=128, retries=0, timeout=7*3600,
              max_containers=1, scaledown_window=2)
def replay_rope4_l40s(run_name: str, lr_schedule: str = "flat", cautious_decay: bool = False):
    """Replay the 40-epoch L4 memorization protocol; one L40S, no retries."""
    return _pipeline('L40S', 1200, model='rope', optimizer='anvil2-only', run_name=run_name,
                     nbytes=10_000_000, offset=990_000_000, epochs=40, context=1024,
                     batch_size=16, layers=4, precision='bf16', compile_model=True,
                     lr_schedule=lr_schedule, cautious_decay=cautious_decay)


@app.function(image=image, gpu='L40S', cpu=1, memory=4096, retries=0, timeout=600,
              max_containers=1, scaledown_window=2,
              volumes={f'{REMOTE}/data': corpus.with_mount_options(read_only=True), f'{REMOTE}/runs': runs})
def qkda_one_epoch(run_name: str, bf16_compiled: bool = False):
    name = validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
    from experiments.byte_transformer.bench_qkda_epoch import run
    runs.reload()
    out = Path('runs/byte_transformer') / name
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=bf16_compiled)
    finally:
        runs.commit()
    print(json.dumps(result), flush=True)
    return result


@app.function(image=pair_image, gpu='L40S', cpu=1, memory=4096, retries=0, timeout=600, max_containers=2, scaledown_window=2, volumes={f'{REMOTE}/data': corpus.with_mount_options(read_only=True), f'{REMOTE}/runs':runs})
def attention_pilot_worker(
    run_name: str, arm: str, epochs: int = 1, stats_every: int = 0, cautious_decay: bool = False,
    probe_windows: int = 0,
) -> dict[str, object]:
    name = validate_run_name(run_name)
    if arm not in ('fla-kda','loop-quadratic'):
        raise ValueError('unknown attention pilot')
    if epochs not in (1, {'fla-kda': 20, 'loop-quadratic': 10}[arm]):
        raise ValueError('invalid epoch budget for arm')
    if stats_every < 0:
        raise ValueError('stats_every must be nonnegative')
    if probe_windows < 0 or (probe_windows and arm != 'loop-quadratic'):
        raise ValueError('probe_windows must be nonnegative and probes require the quadratic loop')
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
    from experiments.byte_transformer.bench_qkda_epoch import run
    runs.reload()
    out=Path('runs/byte_transformer')/name
    out.mkdir(parents=True,exist_ok=False)
    try:
        result = run(
            out, bf16_compiled=True, arm=arm, epochs=epochs, stats_every=stats_every,
            cautious_decay=cautious_decay, probe_windows=probe_windows,
        )
        print(json.dumps(result),flush=True)
        return result
    finally:
        runs.commit()

def _parallel_attention(run_prefix, extended=False):
    arms=('fla-kda','loop-quadratic')
    names=[validate_run_name(f'{run_prefix}-{arm}') for arm in arms]
    budgets={'fla-kda':20, 'loop-quadratic':10}
    calls=[attention_pilot_worker.spawn(name, arm, budgets[arm]) for name, arm in zip(names, arms)] if extended else [attention_pilot_worker.spawn(name, arm) for name, arm in zip(names, arms)]
    errors=[]
    for name,call in zip(names,calls):
        try:
            result=call.get(); print(f'{name}: {json.dumps(result)}',flush=True)
        except Exception as exc:
            errors.append(f'{name}: {exc}')
    if errors: raise RuntimeError('; '.join(errors))

@app.local_entrypoint()
def parallel_attention_pilot(run_prefix: str):
    return _parallel_attention(run_prefix)

@app.local_entrypoint()
def parallel_attention_extended(run_prefix: str):
    return _parallel_attention(run_prefix, extended=True)


@app.function(image=image, gpu="L40S", cpu=1, memory=4096, retries=0, timeout=600,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def resume_loop40(run_name: str):
    name = validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import LOOP10_RUN, run
    runs.reload()
    root = Path("runs/byte_transformer")
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=True, arm="loop-quadratic", epochs=40, resume_from=root / LOOP10_RUN)
        print(f"Loop epoch 40 complete: {result['full_train_block_bpb']:.8f} bpb", flush=True)
        return result
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def shampoo_roots_l40s(run_name: str) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_shampoo_roots import run_benchmark

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        return run_benchmark(out)
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=4096, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_10mb_shampoo(run_name: str, root_solver: str = "batched-fp64") -> dict[str, object]:
    if root_solver not in ("batched-fp64", "torch"):
        raise ValueError("root_solver must be batched-fp64 or torch")
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import run
    from experiments.byte_transformer.shampoo_batched_eigh import batched_fp64_inverse_fourth_root

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, arm="loop-quadratic", bf16_compiled=True, epochs=1,
                     cautious_decay=True, match_large_schedule=True, optimizer_name="shampoo-only",
                     shampoo_root_solver=batched_fp64_inverse_fourth_root if root_solver == "batched-fp64" else None)
        metrics = dict(run_name=run_name, epoch=result["epoch_curve"][-1])
        print(json.dumps(metrics), flush=True)
        return metrics
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=4096, timeout=600, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_10mb_epoch_one_control(run_name: str) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import run

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, arm="loop-quadratic", bf16_compiled=True, epochs=1,
                     cautious_decay=True, match_large_schedule=True)
        metrics = dict(run_name=run_name, epoch=result["epoch_curve"][-1])
        print(json.dumps(metrics), flush=True)
        return metrics
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_100mb_shampoo_epoch_one(run_name: str) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import LARGE_N, run
    from experiments.byte_transformer.shampoo_batched_eigh import batched_fp64_inverse_fourth_root

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=True, arm="loop-quadratic", epochs=1,
                     cautious_decay=True, slice_bytes=LARGE_N, optimizer_name="shampoo-only",
                     shampoo_root_solver=batched_fp64_inverse_fourth_root)
        metrics = dict(run_name=run_name, epoch=result["epoch_curve"][-1])
        print(json.dumps(metrics), flush=True)
        return metrics
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_100mb_anvil_cosine_epoch_one(run_name: str) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import LARGE_N, run

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=True, arm="loop-quadratic", epochs=1, cautious_decay=True,
                     slice_bytes=LARGE_N, optimizer_name="anvil2-only", lr_schedule="cosine")
        metrics = dict(run_name=run_name, epoch=result["epoch_curve"][-1])
        print(json.dumps(metrics), flush=True)
        return metrics
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_10mb_anvil_width_epoch_one(run_name: str, width: int) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import run

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=True, arm="loop-quadratic", epochs=1, cautious_decay=True,
                     optimizer_name="anvil2-only", lr_schedule="cosine", match_large_schedule=True, width=width)
        metrics = dict(run_name=run_name, width=width, epoch=result["epoch_curve"][-1])
        print(json.dumps(metrics), flush=True)
        return metrics
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=600, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def profile_loop_width(run_name: str, width: int) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.profile_loop_width import run

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        return run(out, width)
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=600, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_fusion_256(run_name: str, variant: str = "anvil") -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    if variant == "anvil":
        from experiments.byte_transformer.bench_loop_fusion import run
    elif variant == "mlp":
        from experiments.byte_transformer.fused_mlp_pilot import run
    else:
        raise ValueError("fusion pilot must be anvil or mlp")

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        return run(out)
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_batch_256(run_name: str) -> None:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_loop_batch256 import run as time_training
    from experiments.byte_transformer.bench_loop_traffic import run as time_kernels

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    for name, benchmark in (("kernels", time_kernels), ("training", time_training)):
        destination = out / name
        destination.mkdir()
        try:
            benchmark(destination)
            print(f"Finished width-256 {name} measurements", flush=True)
        finally:
            runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=8192, timeout=1800, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_100mb_five_epochs(run_name: str) -> dict[str, object]:
    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_qkda_epoch import LARGE_N, run
    from experiments.byte_transformer.score_packed_slice import score_packed_slice

    runs.reload()
    out.mkdir(parents=True, exist_ok=False)
    try:
        result = run(out, bf16_compiled=True, arm="loop-quadratic", epochs=5,
                     cautious_decay=True, slice_bytes=LARGE_N)
        runs.commit()
        print(f"Epoch five complete, scoring packed checkpoint: {result['full_train_block_bpb']:.6f} bpb", flush=True)
        return score_packed_slice(out, Path(REMOTE) / "data/enwik9")
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=4, memory=24576, ephemeral_disk=524288, timeout=12 * 3600,
              retries=0, max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def loop_ppmd_match(run_name: str, epochs: int = 1, smoke: bool = False,
                    parent_run: str = "", prefetch: int = 0,
                    fuse_adapter_updates: bool = False, ffn_width: int = 0,
                    pilot_1mb: bool = False, layers: int = 4,
                    loop_middle_pairs: bool = False) -> dict[str, object]:
    import shutil
    from tempfile import TemporaryDirectory

    if prefetch < 0:
        raise ValueError("prefetch must be nonnegative")
    if layers < 3:
        raise ValueError("A shared middle loop needs at least three stored layers")
    if ffn_width < 0 or (pilot_1mb and smoke):
        raise ValueError("Invalid MLP width or incompatible slice options")
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.loop_ppmd_match import train

    runs.reload()
    root = Path(REMOTE) / "runs"
    features = root / "mahoney_features/cmix-neif-v2-raw100m-v1"
    output = root / "byte_transformer" / validate_run_name(run_name)
    parent = output.parent / validate_run_name(parent_run) if parent_run else None
    output.mkdir(parents=True, exist_ok=False)
    try:
        with TemporaryDirectory() as directory:
            if smoke:
                train_dir, hold_dir = features / "smoke", features / "heldout"
            elif pilot_1mb:
                train_dir, hold_dir = features / "train", features / "heldout"
            else:
                # Random training batches perform better on the local SSD.
                train_dir = Path(shutil.copytree(features / "train", Path(directory) / "train"))
                hold_dir = Path(shutil.copytree(features / "heldout", Path(directory) / "heldout"))
            return train(output, Path(REMOTE) / "data/enwik9", train_dir, hold_dir, epochs, smoke, parent,
                         prefetch=prefetch, fuse_adapter_updates=fuse_adapter_updates,
                         ffn_width=ffn_width or None, pilot_1mb=pilot_1mb, layers=layers,
                         loop_middle_pairs=loop_middle_pairs)
    finally:
        runs.commit()


@app.function(image=image, gpu="L40S", cpu=1, memory=4096, timeout=600, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True), f"{REMOTE}/runs": runs})
def batch_encode_l40s(checkpoint_run: str, run_name: str) -> dict[str, object]:
    root = Path(REMOTE) / "runs/byte_transformer"
    checkpoint = root / validate_run_name(checkpoint_run)
    output = root / validate_run_name(run_name)
    sys.path.insert(0, REMOTE)
    from experiments.byte_transformer.batched_encode import run_benchmark

    runs.reload()
    result = run_benchmark(checkpoint, output, Path(REMOTE) / "data/enwik9")
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", cpu=1, memory=2048, timeout=300, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f"{REMOTE}/data": corpus.with_mount_options(read_only=True)})
def context_flops_l40s():
    """Brief four-layer context/conv benchmark; one L40S, no output volume writes."""
    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    from experiments.byte_transformer.bench_context_flops import run

    print(json.dumps(run()), flush=True)


@app.function(image=image, gpu='L40S', cpu=1, memory=2048, timeout=600, retries=0,
              max_containers=1, scaledown_window=2,
              volumes={f'{REMOTE}/data': corpus.with_mount_options(read_only=True), f'{REMOTE}/runs':runs})
def conv10m_gpu(run_name: str, manifest: dict, compressed_routes: bytes):
    name=validate_run_name(run_name)
    os.chdir(REMOTE)
    sys.path.insert(0,REMOTE)
    os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
    from experiments.predictors.conv10m_trial import run
    runs.reload()
    try:
        result=run(Path('runs/predictors')/name,manifest,zlib.decompress(compressed_routes))
    finally:
        runs.commit()
    print(json.dumps(result),flush=True)
    return result

@app.local_entrypoint()
def conv10m(run_name: str = ''):
    name=validate_run_name(run_name or f'conv10m-l40s-{uuid.uuid4().hex[:12]}')
    cache=ROOT/'runs/predictors/cache/conv10m-sequential-v1'
    manifest=json.loads((cache/'manifest.json').read_text())
    routes=(cache/'routes.i16').read_bytes()
    print(f'run: runs/predictors/{name}',flush=True)
    conv10m_gpu.remote(name,manifest,zlib.compress(routes,level=1))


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
