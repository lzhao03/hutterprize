"""Estimate arithmetic payload size using the exported INT4 checkpoint."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from experiments.hnet.memorize import build_xy

from .arithmetic_codec import GROUP_ROWS, TOTAL, load_rope_checkpoint, read_source
from .batched_encode import target_bounds
from .int4 import FORMAT, save_packed
from .model import ByteTransformer


@torch.inference_mode()
def _quantized_information_bits(model: ByteTransformer, data: bytes) -> float:
    device = next(model.parameters()).device
    bits = torch.zeros((), device=device, dtype=torch.float64)
    batch_bytes = GROUP_ROWS * model.context
    # Bound the host and device input buffers while retaining the original row boundaries.
    chunk_bytes = batch_bytes * 32
    for offset in range(0, len(data), chunk_bytes):
        chunk = data[offset : offset + chunk_bytes]
        x, y = build_xy(chunk, model.context, device)
        for row in range(0, len(x), GROUP_ROWS):
            targets = y[row : row + GROUP_ROWS].clamp_min(0)
            bounds = target_bounds(model(x[row : row + GROUP_ROWS]), targets)
            remaining = len(chunk) - row * model.context
            widths = (bounds[..., 1] - bounds[..., 0]).flatten()[:remaining]
            bits += (math.log2(TOTAL) - widths.double().log2()).sum()
    result = bits.item()
    if not math.isfinite(result) or not 0 <= result <= len(data) * math.log2(TOTAL):
        raise ValueError("invalid accumulated arithmetic information")
    return result


def score_packed_slice(checkpoint_dir: Path, corpus: Path) -> dict[str, object]:
    manifest = json.loads((checkpoint_dir / "summary.json").read_text())
    data = read_source(corpus, manifest["offset"], manifest["raw_bytes"])
    model, digest = load_rope_checkpoint(checkpoint_dir / "trained.pt")
    if hashlib.sha256(data).hexdigest() != manifest["sha256"] or digest.hex() != manifest["checkpoint_sha256"]:
        raise ValueError("source or checkpoint differs from training manifest")
    scales = {
        name: (weight.detach().abs().amax(1, keepdim=True) / 7).clamp_min(1e-12)
        for name, weight in model.named_parameters() if weight.ndim == 2
    }
    with TemporaryDirectory(dir=checkpoint_dir) as temporary:
        packed = Path(temporary) / "int4.pt"
        save_packed(packed, manifest["config"], model, scales)
        deployed, packed_digest = load_rope_checkpoint(packed)
        deployed.cuda().eval()
        torch.cuda.synchronize()
        start = perf_counter()
        bits = _quantized_information_bits(deployed, data)
        elapsed = perf_counter() - start
        weight_bytes = packed.stat().st_size
        total_estimate = bits / 8 + weight_bytes
        report = dict(
            format=FORMAT, checkpoint_sha256=digest.hex(), packed_sha256=packed_digest.hex(),
            packed_filename=packed.name, packed_weight_bytes=weight_bytes, training_epochs=manifest["epochs"],
            offset=manifest["offset"], input_bytes=len(data), input_sha256=manifest["sha256"],
            device=torch.cuda.get_device_name(), forward_dtype="float32", cdf_total=TOTAL, batch_rows=GROUP_ROWS,
            quantized_information_bits=bits, quantized_payload_bpb=bits / len(data),
            estimated_body_bytes=bits / 8, estimated_body_plus_weights_bytes=total_estimate,
            estimated_compression_ratio=len(data) / total_estimate, score_seconds=elapsed,
            scope="Integer interval information plus packed weights. Arithmetic finalization, framing, and decoder are excluded.",
        )
        summary = Path(temporary) / "int4_size.json"
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        packed.replace(checkpoint_dir / packed.name)
        summary.replace(checkpoint_dir / summary.name)
    return report
