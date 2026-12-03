import argparse

import torch

from .model import HNet


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = HNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def chunk_bytes(model, data):
    if not data:
        raise ValueError("text must encode to at least one byte")
    if len(data) > model.context:
        raise ValueError(
            f"text encodes to {len(data)} bytes, exceeding context {model.context}"
        )
    x = torch.tensor(list(data), dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        _, _, boundaries = model(x)
    starts = torch.nonzero(boundaries[0], as_tuple=True)[0].tolist()
    ends = starts[1:] + [len(data)]
    return [data[start:end] for start, end in zip(starts, ends)]


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect H-Net byte chunks.")
    parser.add_argument("--checkpoint", default="runs/hnet/tiny.pt")
    parser.add_argument("--text", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    data = args.text.encode("utf-8")
    model = load_model(args.checkpoint)
    try:
        chunks = chunk_bytes(model, data)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    for chunk in chunks:
        print(repr(chunk))


if __name__ == "__main__":
    main()
