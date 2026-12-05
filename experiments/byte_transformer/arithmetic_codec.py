"""Byte-exact arithmetic codec for plain RoPE ByteTransformer checkpoints."""

import argparse
import bisect
import hashlib
import io
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .int4 import unpack_state
from .model import ByteTransformer, apply_rope

MAGIC = b"BRA1"
# magic/version, decoded byte count, checkpoint SHA256, arithmetic-body SHA256
HEADER = struct.Struct(">4sQ32s32s")
TOTAL = 1 << 16
TOP = (1 << 32) - 1
QUARTER = 1 << 30
HALF = 1 << 31
THREE_QUARTERS = 3 << 30
GROUP_ROWS = 32


def configure_deterministic_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class BitWriter:
    def __init__(self):
        self.data = bytearray()
        self.current = 0
        self.used = 0

    def write(self, bit):
        self.current = (self.current << 1) | int(bit)
        self.used += 1
        if self.used == 8:
            self.data.append(self.current)
            self.current = 0
            self.used = 0

    def finish(self):
        if self.used:
            self.data.append(self.current << (8 - self.used))
            self.current = 0
            self.used = 0


class BitReader:
    def __init__(self, data):
        self.data = data
        self.position = 0

    def read(self):
        if self.position < len(self.data) * 8:
            byte = self.data[self.position // 8]
            bit = (byte >> (7 - self.position % 8)) & 1
        else:
            bit = 0
        self.position += 1
        return bit


class ArithmeticEncoder:
    def __init__(self, writer):
        self.writer = writer
        self.low = 0
        self.high = TOP
        self.pending = 0

    def _bit_plus_follow(self, bit):
        self.writer.write(bit)
        while self.pending:
            self.writer.write(1 - bit)
            self.pending -= 1

    def encode(self, cdf, symbol):
        if not 0 <= symbol < 256:
            raise ValueError("symbol outside byte range")
        self.encode_interval(int(cdf[symbol]), int(cdf[symbol + 1]))

    def encode_interval(self, lower: int, upper: int) -> None:
        width = self.high - self.low + 1
        base = self.low
        self.high = base + width * upper // TOTAL - 1
        self.low = base + width * lower // TOTAL
        while True:
            if self.high < HALF:
                self._bit_plus_follow(0)
            elif self.low >= HALF:
                self._bit_plus_follow(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low *= 2
            self.high = self.high * 2 + 1

    def finish(self):
        self.pending += 1
        if self.low < QUARTER:
            self._bit_plus_follow(0)
        else:
            self._bit_plus_follow(1)
        self.writer.finish()


class ArithmeticDecoder:
    def __init__(self, reader):
        self.reader = reader
        self.low = 0
        self.high = TOP
        self.value = 0
        for _ in range(32):
            self.value = (self.value << 1) | self.reader.read()

    def decode(self, cdf):
        width = self.high - self.low + 1
        count = ((self.value - self.low + 1) * TOTAL - 1) // width
        symbol = bisect.bisect_right(cdf, count) - 1
        if (
            symbol < 0
            or symbol >= 256
            or not int(cdf[symbol]) <= count < int(cdf[symbol + 1])
        ):
            raise ValueError("arithmetic payload interval is invalid")
        base = self.low
        self.high = base + width * int(cdf[symbol + 1]) // TOTAL - 1
        self.low = base + width * int(cdf[symbol]) // TOTAL
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.value -= HALF
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.value -= QUARTER
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low *= 2
            self.high = self.high * 2 + 1
            self.value = self.value * 2 + self.reader.read()
        return symbol


def fixed_cdf(logits):
    probabilities = torch.softmax(logits.double(), dim=-1)
    cumulative = torch.cumsum(probabilities, dim=-1)
    scaled = torch.floor(cumulative * (TOTAL - 256)).long()
    cdf = torch.empty((logits.size(0), 257), dtype=torch.int64)
    cdf[:, 0] = 0
    cdf[:, 1:] = torch.arange(1, 257, dtype=torch.int64) + scaled
    cdf[:, 256] = TOTAL
    if not bool(torch.all(cdf[:, 1:] > cdf[:, :-1])):
        raise FloatingPointError("fixed CDF has a nonpositive width")
    if not bool(torch.all(cdf[:, 256] == TOTAL)):
        raise FloatingPointError("fixed CDF does not end at 65536")
    return cdf.numpy()


def load_rope_checkpoint(path, *, allow_kv_taps=False):
    blob = Path(path).read_bytes()
    digest = hashlib.sha256(blob).digest()
    checkpoint = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint is not a dictionary")
    config = checkpoint.get("config")
    state = (
        unpack_state(checkpoint)
        if checkpoint.get("format") == "rope-int4-row-v1"
        else checkpoint.get("model")
    )
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("checkpoint lacks config/model entries")
    if config.get("mixer", "attention") != "attention":
        raise ValueError("only attention-mixer checkpoints are supported")
    if config.get("position_encoding") != "rope":
        raise ValueError("only RoPE checkpoints are supported")
    if config.get("ppmd_match"):
        raise ValueError("decoding this checkpoint requires synchronized PPMd and match state")
    if config.get("ppm_input"):
        raise ValueError("PPM-input checkpoints are unsupported")
    if config.get("kv_taps") and not allow_kv_taps:
        raise ValueError("K/V-tap checkpoints are unsupported")
    for name, tensor in state.items():
        if torch.is_tensor(tensor) and tensor.dtype != torch.float32:
            raise ValueError(f"checkpoint tensor is not FP32: {name}")
    model = ByteTransformer(**config)
    model.load_state_dict(state, strict=True)
    model.float().cpu().eval()
    return model, digest


def allocate_caches(model, batch_size):
    if not 1 <= batch_size <= GROUP_ROWS:
        raise ValueError("codec groups must contain 1..32 rows")
    depth = model.width // model.heads
    shape = (batch_size, model.heads, model.context, depth)
    return [
        (
            torch.empty(shape, dtype=model.emb.weight.dtype),
            torch.empty(shape, dtype=model.emb.weight.dtype),
        )
        for _ in model.blocks
    ]


def incremental_logits(model, caches, previous, t):
    batch = previous.size(0)
    h = model.emb(previous).unsqueeze(1)
    for block, (keys, values) in zip(model.blocks, caches):
        q, k, v = (
            block.qkv(block.n1(h))
            .reshape(batch, 1, 3, model.heads, model.width // model.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_rope(q, model.rope_cos[t : t + 1], model.rope_sin[t : t + 1])
        k = apply_rope(k, model.rope_cos[t : t + 1], model.rope_sin[t : t + 1])
        keys[:, :, t : t + 1].copy_(k)
        values[:, :, t : t + 1].copy_(v)
        a = F.scaled_dot_product_attention(
            q,
            keys[:, :, : t + 1],
            values[:, :, : t + 1],
            is_causal=False,
        )
        h = h + block.out(a.transpose(1, 2).reshape(batch, 1, -1))
        h = h + block.ff(block.n2(h))
    return F.linear(model.norm(h[:, 0]), model.emb.weight)


def row_lengths(byte_count, context):
    count = (byte_count + context - 1) // context
    return [min(context, byte_count - row * context) for row in range(count)]


def padded_rows(data, context):
    rows = []
    for start in range(0, len(data), context):
        row = data[start : start + context]
        rows.append(row + bytes(context - len(row)))
    return rows


def next_previous(targets, valid_lengths, t):
    batch = targets.size(0)
    output = torch.zeros(batch, dtype=torch.long)
    for row, valid in enumerate(valid_lengths):
        if t + 1 < valid:
            output[row] = targets[row, t]
    return output


def encode_data(model, data):
    if not data:
        raise ValueError("cannot encode an empty input")
    context = model.context
    rows = padded_rows(data, context)
    valid_lengths = row_lengths(len(data), context)
    writer = BitWriter()
    encoder = ArithmeticEncoder(writer)
    with torch.inference_mode():
        for group_start in range(0, len(rows), GROUP_ROWS):
            group_rows = rows[group_start : group_start + GROUP_ROWS]
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(group_rows)
            targets = torch.tensor(group_rows, dtype=torch.long)
            caches = allocate_caches(model, batch)
            previous = torch.zeros(batch, dtype=torch.long)
            steps = max(valid)
            for t in range(steps):
                logits = incremental_logits(model, caches, previous, t)
                cdfs = fixed_cdf(logits)
                for row in range(batch):
                    if t < valid[row]:
                        encoder.encode(cdfs[row], int(targets[row, t]))
                previous = next_previous(targets, valid, t)
    encoder.finish()
    return bytes(writer.data)


def decode_data(model, byte_count, payload):
    if byte_count <= 0:
        raise ValueError("decoded length must be positive")
    context = model.context
    valid_lengths = row_lengths(byte_count, context)
    reader = BitReader(payload)
    decoder = ArithmeticDecoder(reader)
    output = bytearray()
    with torch.inference_mode():
        for group_start in range(0, len(valid_lengths), GROUP_ROWS):
            valid = valid_lengths[group_start : group_start + GROUP_ROWS]
            batch = len(valid)
            targets = torch.zeros(batch, context, dtype=torch.long)
            caches = allocate_caches(model, batch)
            previous = torch.zeros(batch, dtype=torch.long)
            steps = max(valid)
            for t in range(steps):
                logits = incremental_logits(model, caches, previous, t)
                cdfs = fixed_cdf(logits)
                for row in range(batch):
                    if t < valid[row]:
                        targets[row, t] = decoder.decode(cdfs[row])
                previous = next_previous(targets, valid, t)
            for row, valid_count in enumerate(valid):
                output.extend(int(value) for value in targets[row, :valid_count].tolist())
    return bytes(output)


def read_source(path, offset, length):
    if offset < 0:
        raise ValueError("offset must be nonnegative")
    if length <= 0:
        raise ValueError("length must be positive")
    with Path(path).open("rb") as source:
        source.seek(offset)
        data = source.read(length)
    if len(data) != length:
        raise ValueError(
            f"truncated input: requested {length} bytes at offset {offset}, got {len(data)}"
        )
    return data


def encode_file(checkpoint_path, input_path, output_path, offset, length):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")
    configure_deterministic_cpu()
    model, checkpoint_digest = load_rope_checkpoint(checkpoint_path)
    data = read_source(input_path, offset, length)
    body = encode_data(model, data)
    header = HEADER.pack(
        MAGIC, len(data), checkpoint_digest, hashlib.sha256(body).digest()
    )
    with output_path.open("xb") as output:
        output.write(header + body)
    return len(data), len(body), len(header) + len(body)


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
        raise ValueError("payload magic/version is not BRA1")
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
        description="Arithmetic-encode/decode bytes with a plain RoPE ByteTransformer."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    encode = subparsers.add_parser("encode")
    encode.add_argument("--checkpoint", type=Path, required=True)
    encode.add_argument("--input", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--offset", type=int, default=990_000_000)
    encode.add_argument("--length", type=int, default=1_000_000)
    decode = subparsers.add_parser("decode")
    decode.add_argument("--checkpoint", type=Path, required=True)
    decode.add_argument("--input", type=Path, required=True)
    decode.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "encode":
        decoded, body, total = encode_file(
            args.checkpoint, args.input, args.output, args.offset, args.length
        )
        print(
            f"encoded {decoded} bytes into {total} bytes "
            f"({body} arithmetic payload bytes)"
        )
    else:
        decoded = decode_file(args.checkpoint, args.input, args.output)
        print(f"decoded {decoded} bytes")


if __name__ == "__main__":
    main()
