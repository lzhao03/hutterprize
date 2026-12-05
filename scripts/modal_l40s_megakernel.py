"""Modal L40S verification & benchmark runner for src/kernels/l40s megakernel.

Importing this module does not launch any remote jobs.
Run explicitly when ready to compile & benchmark on a paid Modal L40S:

  .venv-modal/bin/modal run scripts/modal_l40s_megakernel.py::verify_and_bench \
      --run-name l40s-megakernel-v1
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from scripts.modal_experiments import REMOTE, runs, validate_run_name

ROOT = Path(__file__).resolve().parents[1]

app = modal.App("hutter-l40s-megakernel")

cuda_devel_base = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("ninja-build")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy>=1.26,<3")
)

def with_kernel_sources(image):
    for name in ("experiments", "src"):
        image = image.add_local_dir(ROOT / name, f"{REMOTE}/{name}", ignore=["**/__pycache__/**", "**/*.pyc"])
    return image


@app.function(
    image=with_kernel_sources(cuda_devel_base),
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=900,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={f"{REMOTE}/runs": runs},
)
def verify_and_bench_remote(run_name: str, verbose_build: bool = True) -> dict:
    import sys

    sys.path.insert(0, REMOTE)
    from src.kernels.l40s.verify_l40s import run_all

    out = Path(REMOTE) / "runs/byte_transformer" / validate_run_name(run_name)
    out.mkdir(parents=True, exist_ok=False)
    report = run_all(out_dir=out, verbose_build=verbose_build)
    runs.commit()
    return report


@app.local_entrypoint()
def verify_and_bench(run_name: str = "l40s-megakernel-v1", verbose_build: bool = True) -> None:
    report = verify_and_bench_remote.remote(run_name=run_name, verbose_build=verbose_build)
    print(json.dumps(report["benchmark"], indent=2))
