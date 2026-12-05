"""Time known-byte, full-context encoding and write the raw arithmetic body."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.hnet.memorize import build_xy

from .arithmetic_codec import (
    GROUP_ROWS,
    TOTAL,
    ArithmeticEncoder,
    BitWriter,
    load_rope_checkpoint,
    read_source,
)


def target_bounds(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Gather just the two fixed_cdf endpoints needed for each known symbol."""
    cumulative = logits.double().softmax(dim=-1).cumsum(dim=-1)
    positions = torch.stack((targets, targets + 1), dim=-1)
    mass = cumulative.gather(-1, (positions - 1).clamp_min(0))
    endpoints = (mass * (TOTAL - 256)).floor().int() + positions.int()
    return endpoints.masked_fill_(positions == 0, 0).masked_fill_(positions == 256, TOTAL)


@torch.inference_mode()
def encode_known_bytes(
    model: torch.nn.Module, data: bytes, batch_rows: int = GROUP_ROWS,
) -> tuple[bytes, dict[str, float]]:
    if not data or batch_rows < 1:
        raise ValueError("encoding needs a nonempty input and a positive batch size")
    device = next(model.parameters()).device

    def clock() -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    start = clock()
    x, y = build_xy(data, model.context, device)
    targets = y.clamp_min_(0)
    prepare_seconds = clock() - start
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)
    # Keep only enough host intervals to finish whole column-interleaved groups.
    slab_rows = ((batch_rows + GROUP_ROWS - 1) // GROUP_ROWS) * GROUP_ROWS
    forward = bounds = transfer = arithmetic = checks = information_bits = 0.0
    encoded_symbols = 0
    for slab in range(0, len(x), slab_rows):
        host_batches = []
        end = min(slab + slab_rows, len(x))
        for row in range(slab, end, batch_rows):
            stop = min(row + batch_rows, end)
            t = clock()
            logits = model(x[row:stop])
            scored = clock()
            pairs = target_bounds(logits, targets[row:stop])
            quantized = clock()
            host_batches.append(pairs.cpu().numpy())
            transferred = clock()
            forward += scored - t
            bounds += quantized - scored
            transfer += transferred - quantized

        host = host_batches[0] if len(host_batches) == 1 else np.concatenate(host_batches)
        for offset in range(0, len(host), GROUP_ROWS):
            group = host[offset:offset + GROUP_ROWS]
            valid = min(len(data) - (slab + offset) * model.context, group.shape[0] * model.context)
            ordered = group.transpose(1, 0, 2)
            if valid < group.shape[0] * model.context:
                mask = np.arange(group.shape[0] * model.context).reshape(group.shape[:2]) < valid
                ordered = ordered[mask.T]
            ordered = ordered.reshape(-1, 2)
            t = perf_counter()
            widths = ordered[:, 1] - ordered[:, 0]
            if (widths <= 0).any() or ordered.min() < 0 or ordered.max() > TOTAL:
                raise FloatingPointError("invalid quantized target interval")
            information_bits += (16 - np.log2(widths.astype(np.float64))).sum().item()
            checks += perf_counter() - t
            t = perf_counter()
            for lower, upper in zip(ordered[:, 0].tolist(), ordered[:, 1].tolist(), strict=True):
                encoder.encode_interval(lower, upper)
            arithmetic += perf_counter() - t
            encoded_symbols += len(ordered)
    t = perf_counter()
    encoder.finish()
    body = bytes(writer.data)
    arithmetic += perf_counter() - t
    elapsed = clock() - start
    if encoded_symbols != len(data):
        raise RuntimeError(f"encoded {encoded_symbols} of {len(data)} bytes")
    return body, dict(
        encode_seconds=elapsed, prepare_seconds=prepare_seconds, forward_seconds=forward,
        bounds_seconds=bounds, transfer_seconds=transfer, arithmetic_seconds=arithmetic,
        interval_checks_seconds=checks, quantized_information_bits=information_bits,
        symbols_encoded=encoded_symbols,
    )


def run_benchmark(checkpoint_dir: Path, output: Path, corpus: Path) -> dict[str, object]:
    manifest = json.loads((checkpoint_dir / "summary.json").read_text())
    data = read_source(corpus, manifest["offset"], manifest["raw_bytes"])
    model, digest = load_rope_checkpoint(checkpoint_dir / "trained.pt")
    input_sha = hashlib.sha256(data).hexdigest()
    if digest.hex() != manifest["checkpoint_sha256"] or input_sha != manifest["sha256"]:
        raise ValueError("checkpoint or source differs from training manifest")
    model.cuda().eval()
    encode_known_bytes(model, data[:GROUP_ROWS * model.context])
    attempts = []
    output.mkdir(parents=True, exist_ok=False)
    body_sha = None
    for _ in range(2):
        body, metrics = encode_known_bytes(model, data)
        current_sha = hashlib.sha256(body).hexdigest()
        if body_sha is None:
            body_sha = current_sha
            (output / "payload.body").write_bytes(body)
        elif current_sha != body_sha:
            raise RuntimeError("repeated encode produced a different body")
        print(json.dumps(metrics), flush=True)
        attempts.append(metrics)
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        checkpoint_run=checkpoint_dir.name, checkpoint_sha256=digest.hex(),
        config=manifest["config"], input_offset=manifest["offset"], input_bytes=len(data),
        input_sha256=input_sha, context=model.context, batch_rows=GROUP_ROWS,
        forward_dtype="float32", matmul_precision=torch.get_float32_matmul_precision(),
        cdf_dtype="float64", cdf_total=TOTAL, body_bytes=len(body),
        body_bpb=8 * len(body) / len(data), body_sha256=body_sha, attempts=attempts,
        independent_decode_verified=False,
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
