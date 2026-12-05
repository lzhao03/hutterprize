"""Prepared uniform-window fine-tuners; smoke runs use only a tiny training prefix."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from .capacity_heads import ResidualHead, SpecialistHead, normalized_hidden
from .classical_ensemble import Ensemble
from .conditional_trial import BASE, BASE_SHA, conditional_loss, digest, write_json
from .endpoint_trial import BATCH, WINDOW, as_long
from .fast_train_panel import read_inputs
from .training_windows import dense_window_batch


def build_priors(data, path):
    # Local training artifact only. The classical distribution is a function
    # of the already-decoded stream, not something a codec would have to ship.
    if path.exists():
        raise FileExistsError(path)
    raw = data.tobytes()
    priors = np.lib.format.open_memmap(path, mode="w+", dtype="<f4", shape=(len(raw),256))
    state = Ensemble()
    for i, y in enumerate(raw):
        h = raw[max(0,i-8):i]
        p = state.distribution(h)
        priors[i] = p
        if not np.all(priors[i] > 0) or not np.isclose(p.sum(), 1):
            raise ValueError(f"invalid classical distribution at {i}")
        if not np.isclose(state.observe(h,y), p[y]):
            raise ValueError(f"classical target mismatch at {i}")
    priors.flush()
    return priors


def run(kind, out, steps, smoke):
    if steps <= 0:
        raise ValueError("steps must be positive")
    meta, data, tags = read_inputs()
    assert digest(BASE.read_bytes()) == BASE_SHA
    init = torch.load(BASE, map_location="cpu", weights_only=True)
    cfg = dict(init["config"], context=WINDOW)
    device = torch.device("cpu" if smoke or not torch.backends.mps.is_available() else "mps")
    if smoke:
        torch.set_num_threads(1)
        data, tags, steps = data[:192], tags[:192], 2
    out.mkdir(exist_ok=False)
    prior = build_priors(data, out/"priors.npy") if kind == "residual" else None
    torch.manual_seed(47)
    backbone = ByteTransformer(**cfg)
    backbone.load_state_dict(init["model"])
    head = ResidualHead(cfg["width"]) if kind == "residual" else SpecialistHead(cfg["width"])
    net = torch.nn.ModuleDict(dict(backbone=backbone, head=head)).to(device)
    opt = make_optimizer(net, "anvil2-only", total_steps=steps)
    rng = np.random.default_rng(47)
    width, batch = (48,2) if smoke else (WINDOW,BATCH)
    last_loss = None
    for _ in range(steps):
        ends = rng.integers(len(data), size=batch)
        x,y,tg,ix = dense_window_batch(data,tags,ends,width)
        prev, target = as_long(x,device), as_long(y,device)
        h = normalized_hidden(backbone,prev)
        if kind == "residual":
            p = np.full((*y.shape,256), 1/256, dtype="f4")
            p[y != -100] = prior[ix]
            logits = head(h, torch.from_numpy(p).to(device))
            loss = F.cross_entropy(logits.flatten(0,1), target.flatten(), ignore_index=-100)
        else:
            logits = head(h, prev, F.linear(h,backbone.emb.weight))
            loss = conditional_loss(logits, target, as_long(tg,device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        last_loss = loss.detach()
    assert torch.isfinite(last_loss).item()
    path = out/"model.pt"
    torch.save(dict(format=f"capacity-{kind}-v1",config=cfg,backbone=backbone.cpu().state_dict(),
                    head=head.cpu().state_dict()), path)
    write_json(out/"summary.json", dict(variant=kind, smoke_only=smoke, steps=steps, batch=batch, width_in_tokens=width,
               transformed_tokens=len(data), source_sha256=meta["train_sha256"], initial_sha256=BASE_SHA,
               head_parameters=sum(v.numel() for v in head.parameters()), checkpoint_bytes=path.stat().st_size,
               checkpoint_sha256=digest(path.read_bytes()), last_batch_nats=float(last_loss)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["residual","specialist"])
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run(args.kind, args.out, args.steps, args.smoke)
