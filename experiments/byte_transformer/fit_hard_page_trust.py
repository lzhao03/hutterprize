"""Fit a shared gate that mixes the frozen MoE with a page-conditioned predictor."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .bench_turing_moe import BenchmarkArm
from .fit_hard_page_features import (
    FEATURE_WIDTH, condition, fit_embeddings, gather_readout, page_groups, rank_pages,
)
from .train_turing_bpe_moe import TokenRows
from .train_turing_loop import save_json


GATE_PASSES = 6
GATE_BATCH = 8192


class GateData(NamedTuple):
    context: torch.Tensor
    page: torch.Tensor
    baseline: torch.Tensor
    advantage: torch.Tensor
    byte_count: torch.Tensor


class PageTrust(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Linear(FEATURE_WIDTH + 1, FEATURE_WIDTH)
        self.title = nn.Linear(FEATURE_WIDTH, FEATURE_WIDTH)
        self.context_score = nn.Linear(FEATURE_WIDTH + 1, 1, bias=False)
        nn.init.zeros_(self.context_score.weight)
        self.bias = nn.Parameter(torch.tensor(-3.0))

    def forward(self, context, page_embedding):
        query = self.context(context.float()).tanh()
        key = self.title(page_embedding.float() * 8).tanh()
        agreement = (query * key).sum(dim=-1) / math.sqrt(FEATURE_WIDTH)
        return self.bias + self.context_score(context.float()).squeeze(-1) + agreement


def relative_mixture_logp(candidate_advantage: torch.Tensor, trust_logits: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(F.logsigmoid(-trust_logits),
                           F.logsigmoid(trust_logits) + candidate_advantage)


def mix_distributions(base_logp, candidate_logp, trust_logits, page_ids):
    adjusted = base_logp + relative_mixture_logp(candidate_logp - base_logp, trust_logits[..., None])
    return torch.where(page_ids[..., None] == 0, base_logp, adjusted)


def collect_group(forward, corpus, ids, token_lengths, ref_nats, pages, page_offset, bias_basis, context_basis):
    sizes = np.array([page.tokens for page in pages], dtype=np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    positions = np.concatenate([np.arange(page.first, page.stop) for page in pages])
    assert np.all(np.diff(positions) > 0)
    owner = np.repeat(np.arange(len(pages)), sizes)
    within = np.arange(len(positions)) - np.repeat(offsets[:-1], sizes)
    first_half = sizes // 2
    first_three_quarters = 3 * sizes // 4
    labels = torch.from_numpy(owner).cuda()
    targets = torch.from_numpy(ids[positions].astype(np.int64)).cuda()
    logits, states = gather_readout(forward, corpus, positions, bias_basis.size(1), context_basis.size(1))
    embeddings, fit_counts = fit_embeddings(logits, targets, labels, offsets, first_half, bias_basis)

    # Gate targets come from a later part of each page than the embedding targets.
    regions = []
    for mask in ((within >= first_half[owner]) & (within < first_three_quarters[owner]),
                 within >= first_three_quarters[owner]):
        selected = np.flatnonzero(mask)
        parts = []
        with torch.no_grad():
            for segment in (selected[i:i + GATE_BATCH] for i in range(0, len(selected), GATE_BATCH)):
                index = torch.from_numpy(segment).cuda()
                output = logits[index].float()
                page = labels[index]
                y = targets[index]
                adjusted = condition(output, embeddings.float(), bias_basis, page)
                logp = F.log_softmax(output, dim=-1)
                entropy = -(logp.exp() * logp).sum(dim=-1)
                context = F.linear(states[index].float(), context_basis)
                context = F.layer_norm(context, (FEATURE_WIDTH,))
                context = torch.cat((context, entropy[:, None] / 5.0), dim=1).half()
                baseline = -logp.gather(1, y[:, None]).flatten()
                candidate = F.cross_entropy(adjusted, y, reduction="none")
                byte_count = torch.from_numpy(token_lengths[positions[segment]]).cuda()
                parts.append(GateData(context, page + page_offset + 1, baseline, baseline - candidate, byte_count))
        region = GateData(*(torch.cat(items) for items in zip(*parts, strict=True)))
        reference = torch.from_numpy(np.asarray(ref_nats[positions[selected]])).cuda()
        if (region.baseline - reference).abs().mean().item() > 0.002:
            raise RuntimeError("Frozen readout did not reproduce the baseline token losses")
        regions.append(region)
    return embeddings, int(fit_counts.sum()), *regions


def fit_trust(gate: PageTrust, embeddings: torch.Tensor, fitting: GateData, validation: GateData) -> torch.Tensor:
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-3, fused=True)
    for step in range(GATE_PASSES):
        order = torch.randperm(len(fitting.page), device="cuda")
        mean = torch.zeros((), device="cuda")
        for batch in order.split(GATE_BATCH):
            score = gate(fitting.context[batch], embeddings[fitting.page[batch]])
            delta = relative_mixture_logp(fitting.advantage[batch], score)
            loss = -delta.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            mean += delta.detach().sum()
        print(f"Gate pass {step + 1}/{GATE_PASSES}, fit gain {mean.item() / len(order):+.6f} nats/token",
              flush=True)
    with torch.no_grad():
        return torch.cat([gate(context, embeddings[page])
                          for context, page in zip(validation.context.split(GATE_BATCH),
                                                   validation.page.split(GATE_BATCH), strict=True)])


def constant_trust(fitting: GateData) -> float:
    weights = torch.linspace(0.0, 1.0, 21, device="cuda")
    advantage = fitting.advantage
    gains = torch.stack([torch.logaddexp(torch.log1p(-w), w.log() + advantage).sum() for w in weights])
    return weights[gains.argmax()].item()


def run(checkpoint: Path, data: Path, losses: Path, output: Path) -> None:
    start = perf_counter()
    metadata = json.loads((data / "dataset.json").read_text())
    split = metadata["splits"]["train"]
    vocab = metadata["vocab_size"]
    ids = np.memmap(data / split["filename"], mode="r", dtype="<u2")
    nats = np.load(losses, mmap_mode="r")
    lengths = np.asarray(metadata["token_byte_lengths"], dtype=np.int16)[ids]
    edges = np.r_[0, np.cumsum(lengths, dtype=np.int32)]
    assert ids.size == nats.size == split["tokens"] and edges[-1] == split["raw_bytes"]
    assert split["offset"] == 0
    with Path(metadata["source"]).open("rb") as stream:
        pages, total_pages = rank_pages(stream.read(split["raw_bytes"]), edges, nats)

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arm = BenchmarkArm("moe", {"config": state["config"]}, "cutlass_gelu",
                       fused_anvil=False, compile_loss=False, compile_spectral=False)
    model = arm.model
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False)
    weight = state["model"]["emb.weight"].float()
    left, _, right = torch.linalg.svd(weight - weight.mean(dim=0), full_matrices=False)
    bias_basis = (left[:, :FEATURE_WIDTH].T * math.sqrt(vocab)).half().contiguous()
    context_basis = right[:FEATURE_WIDTH].half().contiguous()
    bias_gpu, context_gpu = bias_basis.cuda().float(), context_basis.cuda().float()
    del arm, state

    def readout(inputs):
        hidden = model(inputs, return_hidden=True)
        return F.linear(hidden, model.emb.weight), hidden

    forward = torch.compile(readout, fullgraph=True, dynamic=False)
    corpus = TokenRows(data, split, vocab, metadata["bos_id"])
    groups = list(page_groups(pages))
    embeddings = [torch.zeros((1, FEATURE_WIDTH), device="cuda", dtype=torch.float16)]
    fitting, test = [], []
    seen = fit_tokens = 0
    for i, group in enumerate(groups, start=1):
        coefficients, count, middle, tail = collect_group(
            forward, corpus, ids, lengths, nats, group, seen, bias_gpu, context_gpu)
        embeddings.append(coefficients)
        fitting.append(middle)
        test.append(tail)
        seen += len(group)
        fit_tokens += count
        if i == 1 or i % 20 == 0 or i == len(groups):
            print(f"Prepared {seen:,}/{len(pages):,} pages ({perf_counter() - start:.1f} s)", flush=True)
    assert seen == len(pages)
    embeddings = torch.cat(embeddings)
    fitting = GateData(*(torch.cat(items) for items in zip(*fitting, strict=True)))
    test = GateData(*(torch.cat(items) for items in zip(*test, strict=True)))
    gate = PageTrust().cuda()
    trust_logits = fit_trust(gate, embeddings, fitting, test)
    trust = trust_logits.sigmoid()
    delta = relative_mixture_logp(test.advantage, trust_logits)
    constant = constant_trust(fitting)
    weight = torch.tensor(constant, device="cuda")
    constant_delta = torch.logaddexp(torch.log1p(-weight), weight.log() + test.advantage)
    base_nats = test.baseline.double()
    raw_bytes = int(test.byte_count.sum())
    denominator = raw_bytes * math.log(2)

    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "page_trust.pt"
    torch.save({"checkpoint": str(checkpoint), "titles": [None, *(p.title for p in pages)],
                "neutral_id": 0, "embeddings": embeddings.cpu(), "bias_basis": bias_basis,
                "context_basis": context_basis, "gate": {k: v.cpu() for k, v in gate.state_dict().items()}}, artifact)
    owner = test.page.cpu().numpy()
    grouped = [np.bincount(owner, weights=values.detach().cpu().numpy(), minlength=len(pages) + 1)
               for values in (test.byte_count, base_nats / math.log(2), delta / math.log(2), trust,
                              torch.ones_like(trust))]
    page_bytes, original_bits, saved_bits, total_gate, targets = grouped
    records = [
        {"rank": p.rank, "page": p.title, "raw_start": p.raw_start, "later_raw_bytes": int(page_bytes[i]),
         "baseline_bpb": original_bits[i] / page_bytes[i],
         "gated_bpb": (original_bits[i] - saved_bits[i]) / page_bytes[i],
         "mean_gate": total_gate[i] / targets[i]}
        for i, p in enumerate(pages, start=1)
    ]
    with (output / "hard_pages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: row["rank"]))
    summary = {
        "checkpoint": str(checkpoint), "complete_pages": total_pages, "hard_pages": len(pages),
        "embedding_fit_tokens": fit_tokens, "gate_fit_tokens": len(fitting.page),
        "evaluation_raw_bytes": raw_bytes, "evaluation_tokens": len(test.page),
        "baseline_bpb": base_nats.sum().item() / denominator,
        "ungated_bpb": (base_nats - test.advantage).sum().item() / denominator,
        "constant_gate": constant, "constant_gate_bpb": (base_nats - constant_delta).sum().item() / denominator,
        "learned_gate_bpb": (base_nats - delta).sum().item() / denominator,
        "mean_gate": trust.mean().item(), "fraction_gate_below_005": (trust < 0.05).float().mean().item(),
        "gate_p10_p50_p90": torch.quantile(trust, trust.new_tensor([0.1, 0.5, 0.9])).tolist(),
        "artifact_bytes": artifact.stat().st_size, "seconds": perf_counter() - start,
    }
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--losses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.data, args.losses, args.out)


if __name__ == "__main__":
    main()
