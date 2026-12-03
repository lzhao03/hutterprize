import argparse
import bisect
import struct
import sys
from pathlib import Path

import torch

if __package__:
    from .model import HNet
else:
    from model import HNet

L = 1 << 23
PRECISION = 16
TOT = 1 << PRECISION
CONTEXT = 64
HEADER = struct.Struct("<4sI")
MAGIC = b"HNR1"


def frequencies_from_logits(last_logits):
    probs = torch.softmax(last_logits.double(), -1)
    freq = (probs * 65280).floor().long() + 1
    freq.scatter_add_(
        1,
        probs.argmax(1, keepdim=True),
        65536 - freq.sum(1, keepdim=True),
    )
    cdf = torch.cat(
        [torch.zeros(freq.shape[0], 1, dtype=torch.long), freq.cumsum(1)], dim=1
    )
    return freq, cdf


def rans_encode(intervals):
    state = L
    renorm = bytearray()
    for start, freq in reversed(intervals):
        while state >= ((L >> PRECISION) << 8) * freq:
            renorm.append(state & 255)
            state >>= 8
        state = ((state // freq) << PRECISION) + (state % freq) + start
    return struct.pack("<I", state) + bytes(reversed(renorm))


def rans_decode(body, intervals):
    if len(body) < 4:
        raise ValueError("truncated rANS body")
    state = struct.unpack("<I", body[:4])[0]
    stream = body[4:]
    position = 0
    for start, freq in intervals:
        slot = state & (TOT - 1)
        state = freq * (state >> PRECISION) + slot - start
        while state < L:
            if position >= len(stream):
                raise ValueError("truncated rANS renormalization stream")
            state = (state << 8) | stream[position]
            position += 1
    if position != len(stream):
        raise ValueError("trailing bytes in rANS stream")
    if state != L:
        raise ValueError("final rANS state mismatch")


def _row_count(nbytes):
    return (nbytes + CONTEXT - 1) // CONTEXT


def _active_rows(nbytes, column):
    return [row for row in range(_row_count(nbytes)) if row * CONTEXT + column < nbytes]


def _prefix_batch(prefixes, active, column):
    return prefixes[active, : column + 1].clone()


def encode(model, data):
    data = bytes(data)
    if model.context != CONTEXT:
        raise ValueError(f"codec requires context {CONTEXT}")
    model = model.cpu().eval()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            row_count = _row_count(len(data))
            prefixes = torch.zeros(row_count, CONTEXT, dtype=torch.long)
            intervals = []
            for column in range(CONTEXT):
                active = _active_rows(len(data), column)
                if not active:
                    continue
                x = _prefix_batch(prefixes, active, column)
                logits, _, _ = model(x)
                freq, cdf = frequencies_from_logits(logits[:, -1])
                freq_rows = freq.tolist()
                cdf_rows = cdf.tolist()
                for batch_row, row in enumerate(active):
                    index = row * CONTEXT + column
                    symbol = data[index]
                    start = cdf_rows[batch_row][symbol]
                    frequency = freq_rows[batch_row][symbol]
                    intervals.append((start, frequency))
                    if column + 1 < CONTEXT:
                        prefixes[row, column + 1] = symbol
            body = rans_encode(intervals)
    finally:
        torch.set_num_threads(old_threads)
    return HEADER.pack(MAGIC, len(data)) + body


def decode(model, payload):
    if len(payload) < HEADER.size + 4:
        raise ValueError("truncated payload")
    magic, nbytes = HEADER.unpack(payload[: HEADER.size])
    if magic != MAGIC:
        raise ValueError("bad payload header")
    if model.context != CONTEXT:
        raise ValueError(f"codec requires context {CONTEXT}")
    model = model.cpu().eval()
    body = payload[HEADER.size :]
    if len(body) < 4:
        raise ValueError("truncated rANS body")
    state = struct.unpack("<I", body[:4])[0]
    stream = body[4:]
    stream_position = 0
    output = bytearray(nbytes)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            row_count = _row_count(nbytes)
            prefixes = torch.zeros(row_count, CONTEXT, dtype=torch.long)
            for column in range(CONTEXT):
                active = _active_rows(nbytes, column)
                if not active:
                    continue
                x = _prefix_batch(prefixes, active, column)
                logits, _, _ = model(x)
                freq, cdf = frequencies_from_logits(logits[:, -1])
                freq_rows = freq.tolist()
                cdf_rows = cdf.tolist()
                for batch_row, row in enumerate(active):
                    cdf_row = cdf_rows[batch_row]
                    slot = state & (TOT - 1)
                    symbol = bisect.bisect_right(cdf_row, slot) - 1
                    if not 0 <= symbol < 256:
                        raise ValueError("decoded symbol outside byte alphabet")
                    start = cdf_row[symbol]
                    frequency = freq_rows[batch_row][symbol]
                    state = frequency * (state >> PRECISION) + slot - start
                    while state < L:
                        if stream_position >= len(stream):
                            raise ValueError("truncated rANS renormalization stream")
                        state = (state << 8) | stream[stream_position]
                        stream_position += 1
                    index = row * CONTEXT + column
                    output[index] = symbol
                    if column + 1 < CONTEXT:
                        prefixes[row, column + 1] = symbol
    finally:
        torch.set_num_threads(old_threads)

    if stream_position != len(stream):
        raise ValueError("trailing bytes in rANS stream")
    if state != L:
        raise ValueError("final rANS state mismatch")
    return bytes(output)


def load_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = HNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Decode an HNR1 rANS byte payload.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    decode_parser = subparsers.add_parser("decode")
    decode_parser.add_argument("weights", type=Path)
    decode_parser.add_argument("payload", type=Path)
    decode_parser.add_argument("recovered", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "decode":
        try:
            model = load_weights(args.weights)
            recovered = decode(model, args.payload.read_bytes())
        except (ValueError, KeyError, RuntimeError, EOFError) as exc:
            raise SystemExit(f"error: {exc}") from exc
        args.recovered.write_bytes(recovered)


if __name__ == "__main__":
    main()
