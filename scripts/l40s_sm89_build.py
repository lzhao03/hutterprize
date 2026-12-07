"""Build the exact SM89 extension on a CPU and load the verified binary on an L40S."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from urllib.request import urlopen


CUTLASS_COMMIT = "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"  # NVIDIA CUTLASS v3.9.2
CUTLASS_ARCHIVE_SHA256 = "36429479df2ab1cd1c7981c2d34e786106326ccfefc8846f902f76151a65e112"


def _fetch_cutlass_headers(directory: Path) -> Path:
    url = f"https://codeload.github.com/NVIDIA/cutlass/tar.gz/{CUTLASS_COMMIT}"
    archive = directory / "cutlass.tar.gz"
    with urlopen(url, timeout=45) as response, archive.open("wb") as target:
        shutil.copyfileobj(response, target)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != CUTLASS_ARCHIVE_SHA256:
            raise ValueError("CUTLASS archive failed its SHA256 check")
    include = f"cutlass-{CUTLASS_COMMIT}/include/"
    with tarfile.open(archive, "r:gz") as package:
        headers = (item for item in package if item.isfile() and item.name.startswith(include))
        package.extractall(directory, members=headers, filter="data")
    return directory / include


def cpu_build(*, cutlass: bool = False) -> dict[str, Any]:
    start = perf_counter()
    sys.path.insert(0, "/workspace")
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    from src.kernels.l40s import wrapper

    with TemporaryDirectory(prefix="build-sm89-") as directory:
        include = _fetch_cutlass_headers(Path(directory)) if cutlass else None
        module = wrapper._build_sm89_extension(build_directory=directory, cutlass_include=include)
        binary = Path(module.__file__).read_bytes()
    sources = (*wrapper.CUDA_SOURCES, *wrapper.CUDA_HEADERS)
    return {
        "module": module.__name__,
        "binary": binary,
        "sha256": hashlib.sha256(binary).hexdigest(),
        "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "build_seconds": perf_counter() - start,
        "cutlass": {"commit": CUTLASS_COMMIT, "archive_sha256": CUTLASS_ARCHIVE_SHA256} if cutlass else None,
    }


def load_prebuilt(payload: dict[str, Any]) -> Any:
    sys.path.insert(0, "/workspace")
    from src.kernels.l40s import wrapper

    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (*wrapper.CUDA_SOURCES, *wrapper.CUDA_HEADERS)}
    if source_hashes != payload["sources_sha256"]:
        raise ValueError("CPU and GPU workers received different kernel sources")
    binary = payload["binary"]
    if hashlib.sha256(binary).hexdigest() != payload["sha256"]:
        raise ValueError("CPU-built kernel binary failed its digest check")
    name = payload["module"]
    with TemporaryDirectory(prefix="load-sm89-") as directory:
        library = Path(directory, name + ".so")
        library.write_bytes(binary)
        spec = importlib.util.spec_from_file_location(name, library)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    wrapper.load_extension = lambda *args, **kwargs: module
    return module
