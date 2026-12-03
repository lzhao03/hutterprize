"""Experimental copy-memory plus neural arithmetic codec for RoPE checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.predictors.compare import CopyTable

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
    fixed_cdf,
    incremental_logits,
    load_rope_checkpoint,
    next_previous,
    padded_rows,
    row_lengths,
)

MAGIC = b"BCP1"
COPY_WIDTH = 8


def copy_mix_cdf(neural_cdf, candidate):
    if candidate is None:
        return neural_cdf
    if not 0 <= int(candidate) < 256:
        raise ValueError("copy candidate outside byte range")
    candidate = int(candidate)
    mixed = [0] * 257
    mixed[256] = TOTAL
    for boundary in range(1, 256):
        neural = int(neural_cdf[boundary]) + TOTAL * int(boundary > candidate)
        mixed[boundary] = boundary + ((TOTAL - 256) * neural) // (2 * TOTAL)
    if any(mixed[index] <= mixed[index - 1] for index in range(1, 257)):
        raise FloatingPointError("copy-mixed CDF has a nonpositive width")
    return mixed


def update_copy_state(copy_table, history, symbol):
    copy_table.update(history, symbol)
    history.append(symbol)
    if len(history) > COPY_WIDTH:
        del history[0]


def encode_data(model, data):
    if not data:
        raise ValueError("cannot encode an empty input")
    context = model.context
    rows = padded_rows(data, context)
    valid_lengths = row_lengths(len(data), context)
    mixed_writer = BitWriter()
    neural_writer = BitWriter()
    mixed_encoder = ArithmeticEncoder(mixed_writer)
    neural_encoder = ArithmeticEncoder(neural_writer)
    copy_table = CopyTable(width=COPY_WIDTH)
    candidates = 0
    copy_hits = 0

    with torch.inference_mode():
        for group_start in range(0, len(rows), GROUP_ROWS):
            group_rows = rows[group_start : group_start + GROUP_ROWS]
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(group_rows)
            histories = [bytearray() for _ in range(batch)]
            targets = torch.tensor(group_rows, dtype=torch.long)
            caches = allocate_caches(model, batch)
            previous = torch.zeros(batch, dtype=torch.long)
            steps = max(valid)
            for t in range(steps):
                logits = incremental_logits(model, caches, previous, t)
                cdfs = fixed_cdf(logits)
                for row in range(batch):
                    if t < valid[row]:
                        symbol = int(targets[row, t])
                        candidate = copy_table.get(histories[row])
                        if candidate is not None:
                            candidates += 1
                            copy_hits += int(candidate == symbol)
                        neural_cdf = cdfs[row]
                        neural_encoder.encode(neural_cdf, symbol)
                        mixed_encoder.encode(copy_mix_cdf(neural_cdf, candidate), symbol)
                        update_copy_state(copy_table, histories[row], symbol)
                previous = next_previous(targets, valid, t)

    mixed_encoder.finish()
    neural_encoder.finish()
    mixed_body = bytes(mixed_writer.data)
    stats = {
        "neural_body_bytes": len(neural_writer.data),
        "mixed_body_bytes": len(mixed_body),
        "candidates": candidates,
        "copy_hits": copy_hits,
        "symbols": len(data),
        "file_bytes": HEADER.size + len(mixed_body),
    }
    return mixed_body, stats


def decode_data(model, byte_count, payload):
    if byte_count <= 0:
        raise ValueError("decoded length must be positive")
    context = model.context
    valid_lengths = row_lengths(byte_count, context)
    reader = BitReader(payload)
    decoder = ArithmeticDecoder(reader)
    copy_table = CopyTable(width=COPY_WIDTH)
    output = bytearray()

    with torch.inference_mode():
        for group_start in range(0, len(valid_lengths), GROUP_ROWS):
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(valid)
            histories = [bytearray() for _ in range(batch)]
            targets = torch.zeros(batch, context, dtype=torch.long)
            caches = allocate_caches(model, batch)
            previous = torch.zeros(batch, dtype=torch.long)
            steps = max(valid)
            for t in range(steps):
                logits = incremental_logits(model, caches, previous, t)
                cdfs = fixed_cdf(logits)
                for row in range(batch):
                    if t < valid[row]:
                        candidate = copy_table.get(histories[row])
                        symbol = decoder.decode(copy_mix_cdf(cdfs[row], candidate))
                        targets[row, t] = symbol
                        update_copy_state(copy_table, histories[row], symbol)
                previous = next_previous(targets, valid, t)
            for row, valid_count in enumerate(valid):
                output.extend(int(value) for value in targets[row, :valid_count].tolist())
    return bytes(output)


def encode_file(checkpoint_path, input_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    configure_deterministic_cpu()
    model, checkpoint_digest = load_rope_checkpoint(checkpoint_path)
    data = Path(input_path).read_bytes()
    body, stats = encode_data(model, data)
    header = HEADER.pack(
        MAGIC, len(data), checkpoint_digest, hashlib.sha256(body).digest()
    )
    with output_path.open("xb") as output:
        output.write(header + body)
    return stats


def decode_file(checkpoint_path, payload_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    configure_deterministic_cpu()
    model, checkpoint_digest = load_rope_checkpoint(checkpoint_path)
    payload = Path(payload_path).read_bytes()
    if len(payload) < HEADER.size:
        raise ValueError("payload is shorter than the codec header")
    magic, byte_count, expected_checkpoint, expected_body = HEADER.unpack(
        payload[: HEADER.size]
    )
    if magic != MAGIC:
        raise ValueError("payload magic/version is not BCP1")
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
        description="Arithmetic-encode/decode bytes with copy memory and a RoPE model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("encode", "decode"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--checkpoint", type=Path, required=True)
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
