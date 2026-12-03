"""Match the archived 1 MB control, changing only the training loss."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from experiments.hnet.memorize import build_xy, epoch_batches
from .classical_ensemble import training_probabilities
from .wiki_gate import transform


def run(out):
    prev = Path("runs/predictors/offline-mask-copy-pilot")
    previous = json.loads((prev / "training.json").read_text())
    with Path("data/enwik9").open("rb") as f:
        f.seek(990_000_000)
        raw, test = f.read(1_000_000), f.read(65536)
    assert hashlib.sha256(raw).hexdigest() == "1fa7b18a29bad99f46f6086b00553da65e6aeadda06f83860bb6142547057030"
    train = transform(raw)
    assert transform(test) == (prev / "heldout.wiki").read_bytes() and len(train) == previous["train_tokens"]
    out.mkdir(exist_ok=False)
    c = training_probabilities(train)
    assert ((c > 0) & (c <= 1)).all()
    config = previous["config"]
    device = torch.device(previous["device"])
    x, y = build_xy(train, config["context"], device)
    classic = torch.ones_like(y, dtype=torch.float32)
    classic.flatten()[:len(c)] = torch.from_numpy(c).to(device)
    torch.manual_seed(previous["seed"])
    model = ByteTransformer(**config).to(device)
    opt = make_optimizer(model, "anvil2-only", total_steps=previous["steps"])
    start = perf_counter()
    for ids in epoch_batches(len(y), previous["epochs"], previous["batch"], np.random.default_rng(previous["seed"])):
        idx = torch.as_tensor(ids, device=device)
        logits = model(x[idx])
        target = y[idx]
        neural_log = F.log_softmax(logits, -1).gather(-1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        combined = torch.logaddexp(classic[idx].log(), neural_log) - math.log(2)
        loss = -combined[target != -100].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
    torch.save(dict(config=config, model=model.cpu().state_dict()), out / "mixture.pt")
    report = dict(control=str(prev/"control.pt"), masked=str(prev/"masked.pt"), protocol=previous["slices"],
                  epochs=previous["epochs"], steps=previous["steps"], neural_weight=.5, train_seconds=perf_counter()-start,
                  classical_experts=["order4 PPM", "copy4", "copy8", "lag2 transition", "recent8 histogram"],
                  share=.01, train_classical_bpb_raw=float(-np.log2(c.astype("d")).sum()/len(raw)))
    (out/"training.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
