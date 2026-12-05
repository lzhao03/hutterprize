"""Minimal read-only capability probe; no dataset, model, or persistent volume."""

import json
import subprocess
from pathlib import Path

import modal

app = modal.App("hutter-l4-ncu-probe")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("nsight-compute-2025.2.1")
    .add_local_file(Path(__file__).with_name("ncu_copy.cu"), "/tmp/ncu_copy.cu", copy=True)
    .run_commands("nvcc -O3 -arch=sm_89 /tmp/ncu_copy.cu -o /usr/local/bin/ncu_copy",
                  "/opt/nvidia/nsight-compute/2025.2.1/ncu --version")
)


def _probe() -> str:
    ncu = "/opt/nvidia/nsight-compute/2025.2.1/ncu"
    result = {}
    for name, cmd in [
        ("gpu", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        ("version", [ncu, "--version"]),
        ("control", ["ncu_copy"]),
        ("profile", [ncu, "--csv", "--page", "raw", "--print-units", "base", "--clock-control", "none",
                     "--kernel-name", "traffic_probe", "--launch-count", "1",
                     "--metrics", "dram__bytes_read.sum,dram__bytes_write.sum", "ncu_copy"]),
    ]:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        result[name] = dict(argv=cmd, rc=run.returncode, stdout=run.stdout, stderr=run.stderr)
        print(name, run.returncode, run.stdout, run.stderr, flush=True)
        if name == "control" and run.returncode:
            break
    return json.dumps(result, indent=2)


@app.function(image=image, gpu="L4", cpu=1, memory=2048, timeout=180, retries=0)
def probe() -> str:
    return _probe()


@app.function(image=image, gpu="L40S", cpu=1, memory=2048, timeout=180, retries=0,
              max_containers=1, scaledown_window=2)
def probe_l40s() -> str:
    return _probe()
