"""Bounded attention microbenchmark with GDDR counters; no volumes or training."""

import json
import os
import sys

import modal

from scripts.modal_experiments import REMOTE
from scripts.modal_l40s_megakernel import cuda_devel_base, with_kernel_sources
from scripts.modal_loop_dram import ncu_bin, package_url

app = modal.App("hutter-l40s-attention-io")
profile_image = cuda_devel_base.run_commands(
    f"python -c \"from urllib.request import urlretrieve; urlretrieve('{package_url}', '/tmp/nsight.deb')\""
    f" && dpkg-deb -x /tmp/nsight.deb / && rm /tmp/nsight.deb && {ncu_bin} --version"
)


@app.function(image=with_kernel_sources(profile_image), serialized=True, gpu="L40S", cpu=4, memory=16384,
              retries=0, timeout=120, max_containers=1, scaledown_window=2)
def measure(query_owner: bool = False):
    os.environ["PYTHONPATH"] = REMOTE
    os.environ["MAX_JOBS"] = "2"
    sys.path.insert(0, REMOTE)
    from src.kernels.l40s.compare_attn_io import compare

    return compare(ncu_bin, query_owner=query_owner)


@app.local_entrypoint()
def main(query_owner: bool = False):
    report = measure.remote(query_owner=query_owner)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if not all(c["passed"] for c in report["checks"].values()) or "counter_error" in report:
        raise SystemExit(1)
