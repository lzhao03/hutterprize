"""Classical-ensemble and classical+neural arithmetic codecs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.predictors.classical_ensemble import Ensemble

from .arithmetic_codec import (
    GROUP_ROWS,
    HEADER,
    TOTAL,
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    BitWriter,
    allocate_caches,
    configure_deterministic_cpu,
    incremental_logits,
    load_rope_checkpoint,
    next_previous,
    padded_rows,
    row_lengths,
)

CLASSIC_MAGIC = b"BEC1"
MIXED_MAGIC = b"BEM1"
FIXED_CONTEXT = 256
ZERO_CHECKPOINT_DIGEST = bytes(32)


def validate_distribution(p):
    if not isinstance(p, np.ndarray):
        raise ValueError("ensemble distribution is not a numpy array")
    if p.shape != (256,):
        raise ValueError("ensemble distribution must have shape (256,)")
    if p.dtype != np.float64:
        raise ValueError("ensemble distribution must be float64")
    if not bool(np.isfinite(p).all()):
        raise ValueError("ensemble distribution is not finite")
    if bool((p < 0).any()):
        raise ValueError("ensemble distribution has a negative probability")
    total = float(p.sum())
    if not 1.0 - 1e-9 <= total <= 1.0 + 1e-9:
        raise ValueError("ensemble distribution is not normalized")
    return p


def probability_cdf(p):
    p = validate_distribution(p)
    cdf = np.empty(257, dtype=np.int64)
    cdf[0] = 0
    cdf[1:] = np.arange(1, 257) + np.floor(np.cumsum(p) * (TOTAL - 256)).astype(
        np.int64
    )
    cdf[-1] = TOTAL
    if not bool(np.all(cdf[1:] > cdf[:-1])):
        raise FloatingPointError("ensemble CDF has a nonpositive width")
    return cdf


def check_mixed_context(model):
    if model.context != FIXED_CONTEXT:
        raise ValueError("mixed ensemble codec requires context 256")


def update_ensemble(state, histories, row, symbol):
    state.observe(histories[row], symbol)
    histories[row] = (histories[row] + bytes([symbol]))[-8:]


def encode_data(model, data):
    if not data:
        raise ValueError("cannot encode an empty input")
    mixed = model is not None
    if mixed:
        check_mixed_context(model)
    context = FIXED_CONTEXT
    rows = padded_rows(data, context)
    valid_lengths = row_lengths(len(data), context)
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)
    state = Ensemble()

    with torch.inference_mode():
        for group_start in range(0, len(rows), GROUP_ROWS):
            group_rows = rows[group_start : group_start + GROUP_ROWS]
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(group_rows)
            histories = [b""] * batch
            targets = torch.tensor(group_rows, dtype=torch.long)
            caches = allocate_caches(model, batch) if mixed else None
            previous = torch.zeros(batch, dtype=torch.long) if mixed else None
            steps = max(valid)
            for t in range(steps):
                neural = None
                if mixed:
                    logits = incremental_logits(model, caches, previous, t)
                    neural = torch.softmax(logits.double(), dim=-1).numpy()
                for row in range(batch):
                    if t < valid[row]:
                        symbol = int(targets[row, t])
                        classical = state.distribution(histories[row])
                        p = 0.5 * classical + 0.5 * neural[row] if mixed else classical
                        encoder.encode(probability_cdf(p), symbol)
                        update_ensemble(state, histories, row, symbol)
                if mixed:
                    previous = next_previous(targets, valid, t)

    encoder.finish()
    return bytes(writer.data)


def decode_data(model, byte_count, payload):
    if byte_count <= 0:
        raise ValueError("decoded length must be positive")
    mixed = model is not None
    if mixed:
        check_mixed_context(model)
    context = FIXED_CONTEXT
    valid_lengths = row_lengths(byte_count, context)
    reader = BitReader(payload)
    decoder = ArithmeticDecoder(reader)
    state = Ensemble()
    output = bytearray()

    with torch.inference_mode():
        for group_start in range(0, len(valid_lengths), GROUP_ROWS):
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(valid)
            histories = [b""] * batch
            targets = torch.zeros(batch, context, dtype=torch.long)
            caches = allocate_caches(model, batch) if mixed else None
            previous = torch.zeros(batch, dtype=torch.long) if mixed else None
            steps = max(valid)
            for t in range(steps):
                neural = None
                if mixed:
                    logits = incremental_logits(model, caches, previous, t)
                    neural = torch.softmax(logits.double(), dim=-1).numpy()
                for row in range(batch):
                    if t < valid[row]:
                        classical = state.distribution(histories[row])
                        p = 0.5 * classical + 0.5 * neural[row] if mixed else classical
                        symbol = decoder.decode(probability_cdf(p))
                        targets[row, t] = symbol
                        update_ensemble(state, histories, row, symbol)
                if mixed:
                    previous = next_previous(targets, valid, t)
            for row, valid_count in enumerate(valid):
                output.extend(int(value) for value in targets[row, :valid_count].tolist())
    return bytes(output)


def encode_file(checkpoint_path, input_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    mixed = checkpoint_path is not None
    if mixed:
        configure_deterministic_cpu()
        model, checkpoint_digest = load_rope_checkpoint(checkpoint_path)
        check_mixed_context(model)
        magic = MIXED_MAGIC
    else:
        model = None
        checkpoint_digest = ZERO_CHECKPOINT_DIGEST
        magic = CLASSIC_MAGIC
    data = Path(input_path).read_bytes()
    body = encode_data(model, data)
    header = HEADER.pack(
        magic, len(data), checkpoint_digest, hashlib.sha256(body).digest()
    )
    with output_path.open("xb") as output:
        output.write(header + body)
    return {
        "symbols": len(data),
        "body_bytes": len(body),
        "file_bytes": HEADER.size + len(body),
    }


def decode_file(checkpoint_path, payload_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    payload = Path(payload_path).read_bytes()
    if len(payload) < HEADER.size:
        raise ValueError("payload is shorter than the codec header")
    magic, byte_count, expected_checkpoint, expected_body = HEADER.unpack(
        payload[: HEADER.size]
    )
    if magic == MIXED_MAGIC:
        if checkpoint_path is None:
            raise ValueError("mixed ensemble payload requires --checkpoint")
        configure_deterministic_cpu()
        model, checkpoint_digest = load_rope_checkpoint(checkpoint_path)
        check_mixed_context(model)
    elif magic == CLASSIC_MAGIC:
        if checkpoint_path is not None:
            raise ValueError("classical ensemble payload must not use --checkpoint")
        model = None
        checkpoint_digest = ZERO_CHECKPOINT_DIGEST
    else:
        raise ValueError("payload magic/version is not BEC1 or BEM1")
    if expected_checkpoint != checkpoint_digest:
        raise ValueError("checkpoint does not match payload header")
    body = payload[HEADER.size :]
    if hashlib.sha256(body).digest() != expected_body:
        raise ValueError("arithmetic payload body SHA256 mismatch")
    decoded = decode_data(model, byte_count, body)
    if len(decoded) != byte_count:
        raise RuntimeError("decoded byte count mismatch")
    with output_path.open("xb") as output:
        output.write(decoded)
    return len(decoded)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arithmetic-encode/decode bytes with classical and neural ensembles."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("encode", "decode"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--checkpoint", type=Path)
        subparser.add_argument("--input", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "encode":
        stats = encode_file(args.checkpoint, args.input, args.output)
        print(json.dumps(stats, separators=(",", ":")))
    else:
        decoded = decode_file(args.checkpoint, args.input, args.output)
        print(json.dumps({"decoded_bytes": decoded}, separators=(",", ":")))


if __name__ == "__main__":
    main()
