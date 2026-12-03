"""Conditional classical-gated neural arithmetic codec."""

import argparse
import hashlib
import json
import math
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
from .ensemble_codec import check_mixed_context, probability_cdf

MAGIC = b"BCG1"
THRESHOLD = 0.8
STAT_KEYS = (
    "hits",
    "misses",
    "low",
    "gate_bits",
    "miss_bits",
    "low_bits",
    "symbols",
    "body_bytes",
    "file_bytes",
)


def classical_gate(dist):
    guess = int(np.argmax(dist))
    p = float(dist[guess])
    return guess, p, p >= THRESHOLD


def binary_gate_cdf(p):
    boundary = max(1, min(TOTAL - 1, int(np.floor(TOTAL * p + 0.5))))
    return [0, boundary, TOTAL]


def compact_miss_cdf(logits_row, guess):
    if callable(logits_row):
        logits_row = logits_row()
    logits_row = np.asarray(logits_row, dtype=np.float64)
    if logits_row.shape != (256,) or not bool(np.isfinite(logits_row).all()):
        raise ValueError("neural logits must be a finite float64 vector of 256")
    scores = np.delete(logits_row, guess)
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    cdf = np.r_[
        0,
        np.arange(1, 256)
        + np.floor(np.cumsum(probs) * (TOTAL - 255)).astype(np.int64),
    ]
    cdf[-1] = TOTAL
    if cdf.shape != (256,) or not bool(np.all(cdf[1:] > cdf[:-1])):
        raise FloatingPointError("compact miss CDF has a nonpositive width")
    return cdf


def full_neural_cdf(logits_row):
    if callable(logits_row):
        logits_row = logits_row()
    logits_row = np.asarray(logits_row, dtype=np.float64)
    if logits_row.shape != (256,) or not bool(np.isfinite(logits_row).all()):
        raise ValueError("neural logits must be a finite float64 vector of 256")
    probs = np.exp(logits_row - logits_row.max())
    probs /= probs.sum()
    return probability_cdf(probs.astype(np.float64, copy=False))


def initial_stats():
    return {
        "hits": 0,
        "misses": 0,
        "low": 0,
        "gate_bits": 0.0,
        "miss_bits": 0.0,
        "low_bits": 0.0,
        "symbols": 0,
        "body_bytes": 0,
        "file_bytes": 0,
    }


class EventCoder:
    def __init__(self, stats, encoder=None, decoder=None):
        if (encoder is None) == (decoder is None):
            raise ValueError("exactly one arithmetic encoder/decoder is required")
        self.stats = stats
        self.encoder = encoder
        self.decoder = decoder

    @property
    def encoding(self):
        return self.encoder is not None

    def event(self, cdf, symbol, bucket):
        value = symbol if self.encoding else None
        if self.encoding:
            self.encoder.encode(cdf, value)
        else:
            value = self.decoder.decode(cdf)
        width = int(cdf[value + 1]) - int(cdf[value])
        if width <= 0:
            raise FloatingPointError("event CDF has a nonpositive width")
        self.stats[bucket + "_bits"] += math.log2(TOTAL / width)
        return value


def conditional_symbol(coder, dist, logits_row, symbol):
    coder.stats["symbols"] += 1
    guess, p, high = classical_gate(dist)
    if high:
        gate_value = int(symbol != guess) if coder.encoding else None
        gate_event = coder.event(binary_gate_cdf(p), gate_value, "gate")
        if gate_event == 0:
            coder.stats["hits"] += 1
            return guess
        coder.stats["misses"] += 1
        if coder.encoding and symbol == guess:
            raise ValueError("high-confidence hit was coded as a miss")
        rank = symbol - int(symbol > guess) if coder.encoding else None
        rank = coder.event(compact_miss_cdf(logits_row, guess), rank, "miss")
        return rank + int(rank >= guess)
    coder.stats["low"] += 1
    return coder.event(full_neural_cdf(logits_row), symbol, "low")


def update_ensemble(state, histories, row, symbol):
    state.observe(histories[row], symbol)
    histories[row] = (histories[row] + bytes([symbol]))[-8:]


def run_stream(model, data=None, byte_count=None, payload=None):
    encoding = data is not None
    if encoding == (payload is not None):
        raise ValueError("exactly one of data or payload is required")
    check_mixed_context(model)
    context = 256
    stats = initial_stats()

    if encoding:
        if not data:
            raise ValueError("cannot encode an empty input")
        rows = padded_rows(data, context)
        valid_lengths = row_lengths(len(data), context)
        writer = BitWriter()
        arithmetic_encoder = ArithmeticEncoder(writer)
        arithmetic_decoder = None
    else:
        if byte_count is None or byte_count <= 0:
            raise ValueError("decoded length must be positive")
        rows = [bytes(context) for _ in row_lengths(byte_count, context)]
        valid_lengths = row_lengths(byte_count, context)
        writer = None
        arithmetic_encoder = None
        arithmetic_decoder = ArithmeticDecoder(BitReader(payload))

    coder = EventCoder(stats, encoder=arithmetic_encoder, decoder=arithmetic_decoder)
    state = Ensemble()
    output = bytearray()
    with torch.inference_mode():
        for group_start in range(0, len(rows), GROUP_ROWS):
            group_rows = rows[group_start : group_start + GROUP_ROWS]
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(group_rows)
            histories = [b""] * batch
            if encoding:
                targets = torch.tensor(group_rows, dtype=torch.long)
            else:
                targets = torch.zeros(batch, context, dtype=torch.long)
            caches = allocate_caches(model, batch)
            previous = torch.zeros(batch, dtype=torch.long)
            steps = max(valid)
            for t in range(steps):
                logits = incremental_logits(model, caches, previous, t)
                logits_rows = np.asarray(
                    logits.detach().cpu().numpy(), dtype=np.float64
                )
                for row in range(batch):
                    if t < valid[row]:
                        dist = state.distribution(histories[row])
                        known = int(targets[row, t]) if encoding else None
                        symbol = conditional_symbol(
                            coder, dist, logits_rows[row], known
                        )
                        if not encoding:
                            targets[row, t] = symbol
                        update_ensemble(state, histories, row, symbol)
                previous = next_previous(targets, valid, t)
            if not encoding:
                for row, valid_count in enumerate(valid):
                    output.extend(
                        int(value) for value in targets[row, :valid_count].tolist()
                    )

    if encoding:
        arithmetic_encoder.finish()
        return bytes(writer.data), stats
    return bytes(output), stats


def load_conditional_checkpoint(checkpoint_path):
    if checkpoint_path is None:
        raise ValueError("--checkpoint is required")
    configure_deterministic_cpu()
    model, digest = load_rope_checkpoint(checkpoint_path)
    check_mixed_context(model)
    return model, digest


def encode_file(checkpoint_path, input_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    model, checkpoint_digest = load_conditional_checkpoint(checkpoint_path)
    data = Path(input_path).read_bytes()
    body, stats = run_stream(model, data=data)
    header = HEADER.pack(
        MAGIC, len(data), checkpoint_digest, hashlib.sha256(body).digest()
    )
    with output_path.open("xb") as output:
        output.write(header + body)
    stats["body_bytes"] = len(body)
    stats["file_bytes"] = HEADER.size + len(body)
    return stats


def decode_file(checkpoint_path, payload_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    model, checkpoint_digest = load_conditional_checkpoint(checkpoint_path)
    payload = Path(payload_path).read_bytes()
    if len(payload) < HEADER.size:
        raise ValueError("payload is shorter than the codec header")
    magic, byte_count, expected_checkpoint, expected_body = HEADER.unpack(
        payload[: HEADER.size]
    )
    if magic != MAGIC:
        raise ValueError("payload magic/version is not BCG1")
    if expected_checkpoint != checkpoint_digest:
        raise ValueError("checkpoint does not match payload header")
    body = payload[HEADER.size :]
    if hashlib.sha256(body).digest() != expected_body:
        raise ValueError("arithmetic payload body SHA256 mismatch")
    decoded, stats = run_stream(
        model, byte_count=byte_count, payload=body
    )
    if len(decoded) != byte_count:
        raise RuntimeError("decoded byte count mismatch")
    with output_path.open("xb") as output:
        output.write(decoded)
    stats["body_bytes"] = len(body)
    stats["file_bytes"] = len(payload)
    return stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arithmetic-encode/decode bytes with conditional classical gating."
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
    else:
        stats = decode_file(args.checkpoint, args.input, args.output)
    print(json.dumps(stats, separators=(",", ":")))


if __name__ == "__main__":
    main()
