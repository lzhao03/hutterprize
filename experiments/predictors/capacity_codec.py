"""Reference rolling codec for residual and specialist pilot checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.arithmetic_codec import (
    HEADER, ArithmeticDecoder, ArithmeticEncoder, BitReader, BitWriter, configure_deterministic_cpu,
)
from experiments.byte_transformer.conditional_codec import EventCoder, conditional_symbol, initial_stats
from experiments.byte_transformer.ensemble_codec import probability_cdf
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.rolling_codec import WINDOW, check_rolling_model, rolling_inputs
from .capacity_heads import ResidualHead, SpecialistHead, normalized_hidden
from .classical_ensemble import Ensemble
from .conditional_trial import digest


MAGICS = {"capacity-residual-v1": b"BCR1", "capacity-specialist-v1": b"BCS1"}


@torch.inference_mode()
def process(mode, checkpoint, source, output):
    if output.exists():
        raise FileExistsError(output)
    configure_deterministic_cpu()
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    magic = MAGICS[saved["format"]]
    model = ByteTransformer(**saved["config"]).eval()
    model.load_state_dict(saved["backbone"])
    check_rolling_model(model)
    residual = magic == b"BCR1"
    head = (ResidualHead if residual else SpecialistHead)(model.width).eval()
    head.load_state_dict(saved["head"])
    ck = bytes.fromhex(digest(checkpoint.read_bytes()))
    data = source.read_bytes()
    encoding = mode == "encode"
    if encoding:
        writer = BitWriter()
        event = EventCoder(initial_stats(), encoder=ArithmeticEncoder(writer))
        count = len(data)
    else:
        tag, count, expected, body = HEADER.unpack(data[:HEADER.size])
        data = data[HEADER.size:]
        if tag != magic or ck != expected or body.hex() != digest(data):
            raise ValueError("payload format, checkpoint or body checksum mismatch")
        event = EventCoder(initial_stats(), decoder=ArithmeticDecoder(BitReader(data)))
    if not count:
        raise ValueError("empty streams not supported")
    ens, prefix, restored = Ensemble(), bytearray(), bytearray()
    for i in range(count):
        hist = bytes(prefix[-8:])
        p = ens.distribution(hist)
        known = data[i] if encoding else None

        def hidden():
            x = torch.tensor(list(rolling_inputs(prefix)), dtype=torch.long)[None]
            return normalized_hidden(model,x)[:,-1], x[:,-1]

        if residual:
            h, _ = hidden()
            # Use float64 for probability normalization and quantize once at the coder.
            tilt = head.delta(h)[0].double().numpy()
            q = p * np.exp(tilt - tilt.max())
            y = event.event(probability_cdf(q / q.sum()), known, "low")
        else:
            def neural():
                h, previous = hidden()
                return head(h, previous, F.linear(h,model.emb.weight))[0].double().numpy()
            y = conditional_symbol(event, p, neural, known)
        ens.observe(hist, y)
        prefix.append(y)
        if len(prefix) > WINDOW:
            del prefix[0]
        if not encoding:
            restored.append(y)
    if encoding:
        event.encoder.finish()
        body = bytes(writer.data)
        result = HEADER.pack(magic,count,ck,bytes.fromhex(digest(body))) + body
    else:
        result = restored
    with output.open("xb") as f:
        f.write(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["encode", "decode"])
    for name in ("checkpoint", "source", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    process(args.mode,args.checkpoint,args.source,args.output)
