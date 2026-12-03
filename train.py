import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus import ByteSlice, add_slice_args

T, D, H, L = 64, 64, 4, 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(D)
        self.n2 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, t, 3, H, D // H)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape(b, t, D)
        )
        x = x + self.out(a)
        return x + self.ff(self.n2(x))


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, D)
        self.pos = nn.Embedding(T, D)
        self.blocks = nn.Sequential(*(Block() for _ in range(L)))
        self.norm = nn.LayerNorm(D)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device))
        return F.linear(self.norm(self.blocks(h)), self.emb.weight)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a tiny byte-level LM on enwik9."
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--device", choices=("auto", "mps", "cuda", "cpu"), default="auto"
    )
    parser.add_argument("--output", default="runs/tiny.pt")
    add_slice_args(parser)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(name)


def main():
    args = parse_args()
    device = resolve_device(args.device)

    torch.manual_seed(42)
    try:
        data = ByteSlice(args, T)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from e
    train_rng = np.random.default_rng(42)

    def loss(x, y):
        return F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))

    model = TinyLM().to(device)
    nn.init.normal_(model.emb.weight, mean=0.0, std=0.02)
    nn.init.normal_(model.pos.weight, mean=0.0, std=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    model.train()
    for step in range(1, args.steps + 1):
        x, y = data.batch(
            validation=False,
            rng=train_rng,
            batch_size=args.batch_size,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        step_loss = loss(x, y)
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"train loss step {step}/{args.steps}: {step_loss.item():.6f}")

    model.eval()
    rng = np.random.default_rng(123)
    losses = []
    with torch.no_grad():
        for _ in range(8):
            x, y = data.batch(
                validation=True,
                rng=rng,
                batch_size=args.batch_size,
                device=device,
            )
            losses.append(loss(x, y).item())
    print(f"sampled val bits/byte: {sum(losses) / len(losses) / math.log(2):.6f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"parameters: {param_count}")
    print(f"device: {device}")
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
