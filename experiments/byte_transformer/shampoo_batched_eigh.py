"""CUDA 12 cuSOLVER batched symmetric eigensolver for the Shampoo root benchmark."""

import ctypes as ct
from contextlib import ExitStack
from functools import cache
from importlib.metadata import distribution

import torch


@cache
def _cusolver() -> ct.CDLL:
    soname = "libcusolver.so.11"
    try:
        lib = ct.CDLL(soname)
    except OSError:
        # A fresh PyTorch process can have the wheel installed but its linalg
        # backend still unloaded, leaving cuSOLVER outside the loader search path.
        path = distribution("nvidia-cusolver-cu12").locate_file(f"nvidia/cusolver/lib/{soname}")
        lib = ct.CDLL(str(path))
    ptr, integer, index, size = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_size_t
    common = [ptr, ptr, integer, integer, index, integer, ptr, index, integer, ptr, integer]
    lib.cusolverDnCreate.argtypes = [ct.POINTER(ptr)]
    lib.cusolverDnDestroy.argtypes = [ptr]
    lib.cusolverDnSetStream.argtypes = [ptr, ptr]
    lib.cusolverDnCreateParams.argtypes = [ct.POINTER(ptr)]
    lib.cusolverDnDestroyParams.argtypes = [ptr]
    lib.cusolverDnXsyevBatched_bufferSize.argtypes = [*common, ct.POINTER(size), ct.POINTER(size), index]
    lib.cusolverDnXsyevBatched.argtypes = [*common, ptr, size, ptr, size, ptr, index]
    return lib


def _check(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"cuSOLVER {operation} failed with status {status}")


@torch.no_grad()
def batched_inverse_fourth_root(factors: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    """Use one XsyevBatched call for the stack, checking convergence before using eigenvectors."""
    if not factors.is_cuda or factors.dtype not in (torch.float32, torch.float64):
        raise ValueError("batched cuSOLVER roots require real FP32 or FP64 CUDA factors")
    if factors.ndim != 3 or factors.shape[1] != factors.shape[2] or not factors.numel():
        raise ValueError("expected nonempty equally-sized square matrices")
    if factors.numel() > 2**31 - 1:
        raise ValueError("batch exceeds the cuSOLVER packed indexing limit")
    count, n, _ = factors.shape
    lib = _cusolver()
    with torch.cuda.device(factors.device), ExitStack() as cleanup:
        handle, params = ct.c_void_p(), ct.c_void_p()
        _check(lib.cusolverDnCreate(ct.byref(handle)), "create")
        cleanup.callback(lib.cusolverDnDestroy, handle)
        _check(lib.cusolverDnSetStream(handle, torch.cuda.current_stream().cuda_stream), "set stream")
        _check(lib.cusolverDnCreateParams(ct.byref(params)), "create parameters")
        cleanup.callback(lib.cusolverDnDestroyParams, params)
        # cuSOLVER reads and writes column-major matrices. Symmetric inputs have
        # identical storage either way; transpose the overwritten buffer for Q.
        storage = ((factors + factors.mT) * 0.5).contiguous()
        if not torch.isfinite(storage).all():
            raise FloatingPointError("nonfinite Shampoo second-moment matrix")
        values = factors.new_empty((count, n))
        info = torch.empty(count, dtype=torch.int32, device=factors.device)
        eigenvectors, lower = 1, 0
        cuda_dtype = 0 if factors.dtype == torch.float32 else 1  # CUDA_R_32F / CUDA_R_64F
        args = (handle, params, eigenvectors, lower, n, cuda_dtype, storage.data_ptr(), n,
                cuda_dtype, values.data_ptr(), cuda_dtype)
        device_bytes, host_bytes = ct.c_size_t(), ct.c_size_t()
        _check(lib.cusolverDnXsyevBatched_bufferSize(
            *args, ct.byref(device_bytes), ct.byref(host_bytes), count,
        ), "batched eigh workspace query")
        device_work = torch.empty(device_bytes.value, dtype=torch.uint8, device=factors.device)
        host_work = torch.empty(host_bytes.value, dtype=torch.uint8, device="cpu")
        _check(lib.cusolverDnXsyevBatched(
            *args, device_work.data_ptr(), device_bytes, host_work.data_ptr(), host_bytes,
            info.data_ptr(), count,
        ), "batched eigh")
        if info.any().item():
            raise RuntimeError(f"cuSOLVER batched eigh failed on factors with info={info[info != 0].tolist()}")
    basis = storage.mT
    values.clamp_min_(0)
    ridge = (root_epsilon * values[:, -1:]).clamp_min_(epsilon**2)
    scales = (values + ridge).pow_(-0.25)
    roots = (basis * scales.unsqueeze(1)) @ basis.mT
    if not torch.isfinite(roots).all():
        raise FloatingPointError("nonfinite Shampoo inverse fourth root")
    return roots


def batched_fp64_inverse_fourth_root(factors: torch.Tensor, epsilon: float, root_epsilon: float) -> torch.Tensor:
    """Solve the same symmetrized factors in FP64, then cache roots in the factor dtype."""
    symmetric = (factors + factors.mT) * 0.5
    return batched_inverse_fourth_root(symmetric.double(), epsilon, root_epsilon).to(factors.dtype)
