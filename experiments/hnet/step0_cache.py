import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import torch

from .codec import decode, encode
from .model import HNet

DIGEST_BYTES = 32


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _cpu_tensor(tensor):
    return tensor.detach().cpu().contiguous()


def step0_key(data, config, state):
    state_entries = []
    for name, tensor in sorted(state.items()):
        cpu_tensor = _cpu_tensor(tensor)
        state_entries.append(
            {
                "name": name,
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "sha256": hashlib.sha256(cpu_tensor.numpy().tobytes()).hexdigest(),
            }
        )
    codec_path = Path(__file__).with_name("codec.py")
    model_path = Path(__file__).with_name("model.py")
    canonical = {
        "version": 1,
        "data_sha256": _sha256_bytes(data),
        "config": config,
        "state": state_entries,
        "codec_sha256": _sha256_bytes(codec_path.read_bytes()),
        "model_sha256": _sha256_bytes(model_path.read_bytes()),
        "torch_version": str(torch.__version__),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_cache(path):
    blob = path.read_bytes()
    if len(blob) < DIGEST_BYTES:
        raise ValueError(
            f"corrupt step0 cache file {path}: shorter than payload digest"
        )
    digest, payload = blob[:DIGEST_BYTES], blob[DIGEST_BYTES:]
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError(f"corrupt step0 cache file {path}: payload digest mismatch")
    return payload


def _write_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    )
    temporary_name = temporary.name
    try:
        with temporary:
            temporary.write(hashlib.sha256(payload).digest())
            temporary.write(payload)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _cpu_state(state):
    return {name: _cpu_tensor(tensor) for name, tensor in state.items()}


def _validate_seed_state(seed_run, config, state):
    checkpoint = torch.load(
        seed_run / "step0.pt", map_location="cpu", weights_only=True
    )
    if checkpoint.get("config") != config:
        raise ValueError("seed step0 config does not match current initial state")
    seed_state = checkpoint.get("model")
    if not isinstance(seed_state, dict):
        raise ValueError("seed step0 checkpoint does not contain a model state dict")
    if sorted(seed_state) != sorted(state):
        raise ValueError("seed step0 state keys do not match current initial state")
    cpu_state = _cpu_state(state)
    for name in sorted(state):
        seeded = seed_state[name].detach().cpu().contiguous()
        actual = cpu_state[name]
        if seeded.dtype != actual.dtype or list(seeded.shape) != list(actual.shape):
            raise ValueError(f"seed step0 tensor metadata mismatch at {name}")
        if not torch.equal(seeded, actual):
            raise ValueError(f"seed step0 tensor values mismatch at {name}")


def _model_from_state(config, state):
    model = HNet(**config)
    model.load_state_dict(_cpu_state(state))
    model.cpu().eval()
    return model


def get_step0(data, config, state, cache_dir, seed_run=None):
    data = bytes(data)
    cache_dir = Path(cache_dir)
    key = step0_key(data, config, state)
    cache_path = cache_dir / f"{key}.bin"
    if cache_path.exists():
        return _read_cache(cache_path), "hit", key

    model = None
    if seed_run is not None:
        seed_run = Path(seed_run)
        seeded_data = (seed_run / "original.bin").read_bytes()
        if seeded_data != data:
            raise ValueError("seed original.bin bytes do not match current data")
        _validate_seed_state(seed_run, config, state)
        prior_payload = (seed_run / "payload-step0.bin").read_bytes()
        model = _model_from_state(config, state)
        if decode(model, prior_payload) != data:
            raise ValueError("seed payload-step0.bin does not decode to original.bin")
        payload = prior_payload
        status = "imported"
    else:
        model = _model_from_state(config, state)
        payload = encode(model, data)
        status = "encoded"

    _write_cache(cache_path, payload)
    return payload, status, key
