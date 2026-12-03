"""Five-pass weight-only INT4 pilot on the 40-epoch RoPE memorization slice."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

from experiments.hnet.memorize import build_xy, epoch_batches
from .arithmetic_codec import load_rope_checkpoint
from .int4 import save_packed


def fake_weights(model, scales):
    overrides = {}
    for name, w in model.named_parameters():
        if name in scales:
            scale = scales[name]
            real = w / scale
            clipped = real.clamp(-7, 7)
            # Forward is exactly the rounded grid; backward follows the clipped input.
            overrides[name] = ((clipped - clipped.detach()) + clipped.detach().round()) * scale
    return overrides


@torch.inference_mode()
def score(model, x, y, overrides=None):
    loss = correct = count = 0
    for xx, yy in zip(x.split(4), y.split(4)):
        logits = model(xx) if overrides is None else functional_call(model, overrides, (xx,))
        loss += F.cross_entropy(logits.flatten(0, 1), yy.flatten(), ignore_index=-100, reduction="sum").item()
        correct += (logits.argmax(-1) == yy).sum().item()
        count += (yy != -100).sum().item()
    return {"bpb": loss / (math.log(2) * count), "top1": correct / count, "scored_bytes": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("data/enwik9"))
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    summary = json.loads((args.parent / "summary.json").read_text())
    start, end = summary["slice"]
    with args.corpus.open("rb") as f:
        f.seek(start)
        data = f.read(end - start)
    if len(data) != 1_000_000 or hashlib.sha256(data).hexdigest() != summary["original_sha256"]:
        raise ValueError("unexpected training slice")
    model, digest = load_rope_checkpoint(args.parent / "trained.pt")
    args.out.mkdir(exist_ok=False)
    device = torch.device(args.device)
    x, y = build_xy(data, model.context, device)
    scales = {k: (w.detach().abs().amax(1, keepdim=True) / 7).clamp_min(1e-12)
              for k, w in model.named_parameters() if w.ndim == 2}
    model.to(device)
    config = summary["config"]

    def export_and_score(name):
        path = args.out / f"{name}.pt"
        save_packed(path, config, model, scales)
        deployed, _ = load_rope_checkpoint(path)
        return dict(**score(deployed.to(device), x, y), file_bytes=path.stat().st_size)

    epochs, batch, lr = 5, 16, 3e-5
    fp32 = score(model, x, y)
    ptq = export_and_score("ptq")
    print("FP32", fp32, "PTQ", ptq, flush=True)
    dev_scales = {k: v.to(device) for k, v in scales.items()}
    params = [w for k, w in model.named_parameters() if w.requires_grad_(k in scales).requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    rng = np.random.default_rng(42)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        now = perf_counter()
        for rows in epoch_batches(len(y), 1, batch, rng):
            idx = torch.as_tensor(rows, device=device)
            opt.zero_grad(set_to_none=True)
            logits = functional_call(model, fake_weights(model, dev_scales), (x[idx],))
            F.cross_entropy(logits.flatten(0, 1), y[idx].flatten(), ignore_index=-100).backward()
            torch.nn.utils.clip_grad_norm_(params, 1)
            opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
        train_seconds = perf_counter() - now
        model.eval()
        with torch.no_grad():
            result = score(model, x, y, fake_weights(model, dev_scales))
        if not math.isfinite(result["bpb"]):
            raise RuntimeError("nonfinite QAT score")
        curve.append(dict(epoch=epoch, train_seconds=train_seconds, **result))
        print(curve[-1], flush=True)
    qat = export_and_score("qat")
    report = dict(parent_sha256=digest.hex(), slice=[start, end], data_sha256=summary["original_sha256"],
                  device=str(device), seed=42, batch=batch, epochs=epochs, lr=lr, optimizer="adamw",
                  weight_decay=0, format="rope-int4-row-v1", scales="fixed FP32 per original matrix row",
                  fp32=fp32, ptq=ptq, qat=qat, curve=curve)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Reloaded QAT", qat, flush=True)


if __name__ == "__main__":
    main()
