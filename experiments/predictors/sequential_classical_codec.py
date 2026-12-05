"""Five-expert classical control in the rolling hybrid's original stream order."""

import argparse
import hashlib
from pathlib import Path

from experiments.byte_transformer.arithmetic_codec import (
    HEADER, ArithmeticDecoder, ArithmeticEncoder, BitReader, BitWriter,
)
from experiments.byte_transformer.ensemble_codec import probability_cdf
from .classical_ensemble import Ensemble


# BEC1 visits grouped rows; this format visits contiguous transformed bytes.
MAGIC = b"BEC2"


def encode(data):
    if not data:
        raise ValueError("empty input")
    writer = BitWriter()
    coder = ArithmeticEncoder(writer)
    state = Ensemble()
    for i, symbol in enumerate(data):
        history = data[max(0, i - 8):i]
        coder.encode(probability_cdf(state.distribution(history)), symbol)
        state.observe(history, symbol)
    coder.finish()
    body = bytes(writer.data)
    return HEADER.pack(MAGIC, len(data), bytes(32), hashlib.sha256(body).digest()) + body


def decode(archive):
    magic, n, checkpoint, digest = HEADER.unpack(archive[:HEADER.size])
    body = archive[HEADER.size:]
    if magic != MAGIC or n == 0 or checkpoint != bytes(32) or hashlib.sha256(body).digest() != digest:
        raise ValueError("invalid sequential classical archive")
    coder = ArithmeticDecoder(BitReader(body))
    state = Ensemble()
    output = bytearray()
    for _ in range(n):
        history = bytes(output[-8:])
        symbol = coder.decode(probability_cdf(state.distribution(history)))
        state.observe(history, symbol)
        output.append(symbol)
    return bytes(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("encode", "decode"))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    result = (encode if args.mode == "encode" else decode)(args.source.read_bytes())
    with args.dest.open("xb") as f:
        f.write(result)
