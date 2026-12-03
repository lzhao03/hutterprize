"""Mechanical row-scaled INT4 packing for FP32 model state dictionaries."""

from pathlib import Path

import torch

FORMAT = "rope-int4-row-v1"
MIN_CODE = 0
MAX_CODE = 14
CODE_OFFSET = 7


def _finite_positive_scale(name, scale, rows):
    if not torch.is_tensor(scale):
        raise ValueError(f"scale for {name} is not a tensor")
    if scale.dtype != torch.float32:
        raise ValueError(f"scale for {name} is not FP32")
    if tuple(scale.shape) != (rows, 1):
        raise ValueError(f"scale for {name} must have shape [{rows}, 1]")
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError(f"scale for {name} must be finite and positive")
    return scale.detach().cpu().clone()


def _pack_codes(q):
    codes = (q + CODE_OFFSET).to(torch.uint8).reshape(-1)
    if codes.numel() % 2:
        codes = torch.cat((codes, torch.zeros(1, dtype=torch.uint8)))
    return (codes[0::2] | (codes[1::2] << 4)).contiguous()


def save_packed(path, config, model, scales):
    """Write an INT4-packed FP32-master model state without overwriting."""
    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary")
    state = model.state_dict()
    matrix_names = {
        name for name, tensor in state.items() if tensor.ndim == 2
    }
    if set(scales) != matrix_names:
        missing = sorted(matrix_names - set(scales))
        extra = sorted(set(scales) - matrix_names)
        raise ValueError(
            f"scales keys do not match 2D parameters; missing={missing} extra={extra}"
        )

    matrices = {}
    vectors = {}
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise ValueError(f"state entry is not a tensor: {name}")
        if tensor.dtype != torch.float32:
            raise ValueError(f"state entry is not FP32: {name}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"state entry is not finite: {name}")
        if tensor.ndim == 2:
            weight = tensor.detach().cpu()
            scale = _finite_positive_scale(name, scales[name], weight.shape[0])
            q = (weight / scale).round().clamp(-7, 7).to(torch.int16)
            matrices[name] = {
                "shape": list(weight.shape),
                "scale": scale,
                "packed": _pack_codes(q),
            }
        elif tensor.ndim == 1:
            vectors[name] = tensor.detach().cpu().clone()
        else:
            raise ValueError(f"only 1D/2D state tensors are supported: {name}")

    path = Path(path)
    with path.open("xb") as output:
        torch.save(
            {
                "format": FORMAT,
                "config": config,
                "matrices": matrices,
                "vectors": vectors,
            },
            output,
        )


def _validate_matrix_entry(name, entry):
    if not isinstance(entry, dict):
        raise ValueError(f"matrix entry is not a dictionary: {name}")
    shape = entry.get("shape")
    scale = entry.get("scale")
    packed = entry.get("packed")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(dim) is not int or dim <= 0 for dim in shape)
    ):
        raise ValueError(f"matrix shape is invalid: {name}")
    rows, columns = shape
    scale = _finite_positive_scale(name, scale, rows)
    if not torch.is_tensor(packed):
        raise ValueError(f"packed matrix is not a tensor: {name}")
    if packed.dtype != torch.uint8 or packed.ndim != 1:
        raise ValueError(f"packed matrix must be flat uint8: {name}")
    count = rows * columns
    expected_bytes = (count + 1) // 2
    if packed.numel() != expected_bytes:
        raise ValueError(f"packed byte count mismatch for {name}")
    return rows, columns, count, scale, packed.detach().cpu()


def _unpack_matrix(name, entry):
    rows, columns, count, scale, packed = _validate_matrix_entry(name, entry)
    low = packed & 0xF
    high = packed >> 4
    if bool((low > MAX_CODE).any()) or bool((high > MAX_CODE).any()):
        raise ValueError(f"unsupported INT4 nibble in {name}")
    if count % 2 and int(high[-1]) != 0:
        raise ValueError(f"odd-count padding nibble is not zero in {name}")

    codes = torch.empty(count, dtype=torch.int16)
    codes[0::2] = low.to(torch.int16)
    codes[1::2] = high[: count // 2].to(torch.int16)
    q = codes - CODE_OFFSET
    weight = q.to(torch.float32).reshape(rows, columns) * scale.reshape(rows, 1)
    return weight.contiguous()


def unpack_state(checkpoint):
    """Validate and reconstruct an FP32 state dict from a packed checkpoint."""
    if not isinstance(checkpoint, dict):
        raise ValueError("packed checkpoint is not a dictionary")
    if checkpoint.get("format") != FORMAT:
        raise ValueError("unsupported packed checkpoint format")
    if not isinstance(checkpoint.get("config"), dict):
        raise ValueError("packed checkpoint config is missing or invalid")
    matrices = checkpoint.get("matrices")
    vectors = checkpoint.get("vectors")
    if not isinstance(matrices, dict) or not isinstance(vectors, dict):
        raise ValueError("packed checkpoint lacks matrix/vector dictionaries")

    if set(matrices) & set(vectors):
        raise ValueError("matrix/vector names overlap")

    state = {}
    for name, entry in matrices.items():
        if not isinstance(name, str):
            raise ValueError("matrix names must be strings")
        state[name] = _unpack_matrix(name, entry)
    for name, tensor in vectors.items():
        if not isinstance(name, str):
            raise ValueError("vector names must be strings")
        if not torch.is_tensor(tensor):
            raise ValueError(f"vector entry is not a tensor: {name}")
        if tensor.dtype != torch.float32 or tensor.ndim != 1:
            raise ValueError(f"vector entry must be flat FP32: {name}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"vector entry is not finite: {name}")
        state[name] = tensor.detach().cpu().clone()
    return state
