"""Rolling-endpoint conditional arithmetic codec for context-1024 RoPE models."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from experiments.predictors.classical_ensemble import Ensemble

from .arithmetic_codec import (
    HEADER,
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    BitWriter,
    configure_deterministic_cpu,
    load_rope_checkpoint,
)
from .conditional_codec import EventCoder, conditional_symbol, initial_stats

WINDOW = 1024
MAGIC = b"BRG1"


def endpoint_logits(model, x, positions=None):
    h = model.emb(x)
    c, s = model.rope_cos, model.rope_sin
    for block in model.blocks:
        h = block(h, c, s)
    last = (
        h[:, -1]
        if positions is None
        else h[torch.arange(x.size(0), device=x.device), positions]
    )
    return F.linear(model.norm(last), model.emb.weight)


def rolling_inputs(prefix, context=WINDOW):
    return (b"\0" + bytes(prefix)) if len(prefix) < context else bytes(prefix[-context:])


def check_rolling_model(model):
    if model.context not in (WINDOW, 2048):
        raise ValueError("rolling codec requires context 1024 or 2048")
    if model.mixer != "attention" or model.position_encoding != "rope":
        raise ValueError("rolling codec requires a plain RoPE attention model")
    if model.ppm_input or model.kv_taps not in (0, 4):
        raise ValueError("rolling codec supports RoPE attention with zero or four K/V taps")


def load_rolling_checkpoint(checkpoint_path):
    if checkpoint_path is None:
        raise ValueError("--checkpoint is required")
    configure_deterministic_cpu()
    model, digest = load_rope_checkpoint(checkpoint_path, allow_kv_taps=True)
    check_rolling_model(model)
    return model, digest


def numpy_endpoint_logits(model, prefix):
    window = rolling_inputs(prefix, model.context)
    x = torch.tensor(list(window), dtype=torch.long).unsqueeze(0)
    logits = endpoint_logits(model, x)[0]
    return np.asarray(logits.detach().cpu().numpy(), dtype=np.float64)


def run_rolling_stream(model, data=None, byte_count=None, payload=None):
    encoding = data is not None
    if encoding == (payload is not None):
        raise ValueError("exactly one of data or payload is required")
    check_rolling_model(model)
    stats = initial_stats()
    if encoding:
        if not data:
            raise ValueError("cannot encode an empty input")
        count = len(data)
        writer = BitWriter()
        arithmetic_encoder = ArithmeticEncoder(writer)
        arithmetic_decoder = None
    else:
        if byte_count is None or byte_count <= 0:
            raise ValueError("decoded length must be positive")
        count = byte_count
        writer = None
        arithmetic_encoder = None
        arithmetic_decoder = ArithmeticDecoder(BitReader(payload))

    coder = EventCoder(stats, encoder=arithmetic_encoder, decoder=arithmetic_decoder)
    state = Ensemble()
    progress_every = int(os.environ.get("HUTTER_BRG_PROGRESS_EVERY", "0"))
    started = monotonic()
    prefix = bytearray()
    output = bytearray()

    with torch.inference_mode():
        for position in range(count):
            history = bytes(prefix[-8:])
            dist = state.distribution(history)

            def lazy_logits():
                return numpy_endpoint_logits(model, prefix)

            known = data[position] if encoding else None
            symbol = conditional_symbol(coder, dist, lazy_logits, known)
            state.observe(history, symbol)
            prefix.append(symbol)
            if len(prefix) > model.context:
                del prefix[0]
            if encoding:
                if symbol != known:
                    raise RuntimeError("rolling encoder recovered a different byte")
            else:
                output.append(symbol)
            done = position + 1
            if progress_every > 0 and (done % progress_every == 0 or done == count):
                print(
                    f"{'encode' if encoding else 'decode'} {done}/{count} transformed tokens "
                    f"({100 * done / count:.1f}%), "
                    f"{done / max(monotonic() - started, 1e-9):.1f} tokens/s",
                    file=sys.stderr,
                    flush=True,
                )

    if encoding:
        arithmetic_encoder.finish()
        return bytes(writer.data), stats
    return bytes(output), stats


def encode_file(checkpoint_path, input_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    model, checkpoint_digest = load_rolling_checkpoint(checkpoint_path)
    data = Path(input_path).read_bytes()
    body, stats = run_rolling_stream(model, data=data)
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
    model, checkpoint_digest = load_rolling_checkpoint(checkpoint_path)
    payload = Path(payload_path).read_bytes()
    if len(payload) < HEADER.size:
        raise ValueError("payload is shorter than the codec header")
    magic, byte_count, expected_checkpoint, expected_body = HEADER.unpack(
        payload[: HEADER.size]
    )
    if magic != MAGIC:
        raise ValueError("payload magic/version is not BRG1")
    if expected_checkpoint != checkpoint_digest:
        raise ValueError("checkpoint does not match payload header")
    body = payload[HEADER.size :]
    if hashlib.sha256(body).digest() != expected_body:
        raise ValueError("arithmetic payload body SHA256 mismatch")
    decoded, stats = run_rolling_stream(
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
        description="Arithmetic-encode/decode bytes with rolling endpoint logits."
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
