"""Collect observed saved-storage aliases and the compiled model wrappers."""

import gzip
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def inspect(out, cache, model, forward, tokens, targets, amp):
    inputs = {t.untyped_storage().data_ptr(): n for n, t in
              [*model.named_parameters(), *model.named_buffers(), ("tokens", tokens), ("targets", targets)]}
    storage_ids = {}
    saves = []
    stage = "model"

    def pack(t):
        storage = t.untyped_storage()
        ptr = storage.data_ptr()
        saves.append(dict(stage=stage, storage_id=storage_ids.setdefault(ptr, len(storage_ids)),
                          existing=inputs.get(ptr), shape=list(t.shape), stride=list(t.stride()),
                          dtype=str(t.dtype), storage_bytes=storage.nbytes(), offset=t.storage_offset()))
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), amp:
        logits = forward(tokens)
        stage = "cross_entropy"
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
    loss.backward()
    (out / "saved.json").write_text(json.dumps(saves, indent=2))
    sources = {}
    for p in Path(cache).rglob("*.py"):
        text = p.read_text()
        if "def call(" in text and ("extern_kernels" in text or "empty_strided_cuda" in text):
            sources[str(p.relative_to(cache))] = text
    with gzip.open(out / "wrappers.json.gz", "wt") as f:
        json.dump(sources, f)
