"""Fit page-specific readout embeddings on the highest-loss enwik9 pages."""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .bench_turing_moe import BenchmarkArm
from .train_turing_bpe_moe import CONTEXT, MICROBATCH, TokenRows
from .train_turing_loop import save_json


PAGE_HEADER = rb"(?m)^[ \t]*<page>\s*<title>([^<]*)</title>"
COMPLETE_PAGE = re.compile(PAGE_HEADER + rb"(?s:.*?)^[ \t]*</page>")
PAGE_TITLE = re.compile(PAGE_HEADER)
FEATURE_WIDTH = 32
FIT_TOKENS_PER_PAGE = 2048
OPTIMIZER_STEPS = 16
RIDGE = 0.02
GROUP_TOKENS = 65536


@dataclass(frozen=True)
class Page:
    title: str
    raw_start: int
    title_end: int
    raw_end: int
    first: int
    stop: int
    bpb: float
    rank: int

    @property
    def tokens(self) -> int:
        return self.stop - self.first

    @property
    def fit_stop(self) -> int:
        return self.first + (3 * self.tokens) // 4


def rank_pages(raw: bytes, byte_edges: np.ndarray, nats: np.ndarray) -> tuple[list[Page], int]:
    matches = list(COMPLETE_PAGE.finditer(raw))
    offsets = np.array([(m.start(), m.end(1) + len(b"</title>"), m.end())
                        for m in matches], dtype=byte_edges.dtype)
    left = np.searchsorted(byte_edges, offsets[:, 0])
    right = np.searchsorted(byte_edges, offsets[:, 2], side="right") - 1
    active = np.searchsorted(byte_edges, offsets[:, 1:])
    prefix = np.r_[0.0, np.cumsum(nats, dtype=np.float64)]
    rates = (prefix[right] - prefix[left]) / ((byte_edges[right] - byte_edges[left]) * math.log(2))
    count = math.ceil(0.10 * len(matches))
    ranked = np.argsort(-rates, kind="stable")[:count]
    pages = []
    for rank, i in enumerate(ranked, start=1):
        title = matches[i].group(1).decode("utf-8")
        start, title_end, end = map(int, offsets[i])
        first, stop = map(int, active[i])
        pages.append(Page(title, start, title_end, end, first, stop, float(rates[i]), rank))
    if len({page.title for page in pages}) != count or any(page.tokens < 4 for page in pages):
        raise ValueError("Selected pages must have unique titles and an observable body")
    return sorted(pages, key=lambda page: page.first), len(matches)


def page_groups(pages: list[Page]):
    group = []
    size = 0
    for page in pages:
        if group and size + page.tokens > GROUP_TOKENS:
            yield group
            group, size = [], 0
        group.append(page)
        size += page.tokens
    if group:
        yield group


@torch.no_grad()
def gather_readout(forward, corpus: TokenRows, positions: np.ndarray, vocab: int, hidden_width: int):
    rows = np.unique(positions // CONTEXT)
    padded = np.pad(rows, (0, (-len(rows)) % MICROBATCH), constant_values=corpus.count)
    batches = padded.reshape(-1, MICROBATCH)
    indices = torch.from_numpy(batches).cuda()
    logits = torch.empty((len(positions), vocab), device="cuda", dtype=torch.float16)
    hidden = (torch.empty((len(positions), hidden_width), device="cuda", dtype=torch.float16)
              if hidden_width else None)
    cuts = np.searchsorted(positions, batches[:, 0] * CONTEXT)
    cuts = np.r_[cuts, len(positions)]
    with torch.autocast("cuda", dtype=torch.float16):
        for batch, indices_gpu, begin, end in zip(batches, indices, cuts[:-1], cuts[1:], strict=True):
            inputs, _ = corpus.batch(indices_gpu)
            relative = positions[begin:end]
            local = np.searchsorted(batch, relative // CONTEXT) * CONTEXT + relative % CONTEXT
            base, states = forward(inputs)
            selected = torch.from_numpy(local).cuda()
            logits[begin:end].copy_(base.flatten(0, 1).index_select(0, selected))
            if hidden is not None:
                hidden[begin:end].copy_(states.flatten(0, 1).index_select(0, selected))
    return logits, hidden


def condition(logits: torch.Tensor, embeddings: torch.Tensor, basis: torch.Tensor,
              page_ids: torch.Tensor, states: torch.Tensor | None = None,
              output_weight: torch.Tensor | None = None) -> torch.Tensor:
    adjustment = (embeddings @ basis)[page_ids]
    if states is not None:
        with torch.autocast("cuda", dtype=torch.float16):
            adjustment = F.linear(states.float() * adjustment, output_weight)
    return logits.float() + adjustment.float()


def add_page_rates(record: dict) -> None:
    """Expose paired bits-per-byte rates alongside the additive bit totals."""
    for subset, denominator in (("", "conditioned_bytes"), ("later_", "later_bytes")):
        for name in ("baseline", "adapted"):
            record[f"{subset}{name}_bpb"] = float(record[f"{subset}{name}_bits"]) / int(record[denominator])


def fit_embeddings(logits, targets, labels, offsets, prefix_counts, basis, hidden=None, output_weight=None):
    page_count = len(prefix_counts)
    fit_counts = np.minimum(prefix_counts, FIT_TOKENS_PER_PAGE)
    selected = np.concatenate([np.rint(np.linspace(o, o + n - 1, k)).astype(np.int64)
                               for o, n, k in zip(offsets[:-1], prefix_counts, fit_counts, strict=True)])
    selected = torch.from_numpy(selected).cuda()
    fit_y, fit_p = targets[selected], labels[selected]
    fit_logits = logits[selected].float()
    fit_hidden = hidden[selected] if hidden is not None else None
    weights = 1.0 / torch.from_numpy(fit_counts).cuda().float()[fit_p] / page_count
    embedding = torch.nn.Parameter(torch.zeros((page_count, FEATURE_WIDTH), device="cuda"))
    optimizer = torch.optim.Adam([embedding], lr=0.02, fused=True)
    for _ in range(OPTIMIZER_STEPS):
        optimizer.zero_grad(set_to_none=True)
        fitted = condition(fit_logits, embedding, basis, fit_p, fit_hidden, output_weight)
        nll = F.cross_entropy(fitted, fit_y, reduction="none")
        penalty = 0.5 * RIDGE * embedding.square().sum(dim=1).mean()
        ((nll * weights).sum() + penalty).backward()
        optimizer.step()
    return embedding.detach().half(), fit_counts


def fit_group(forward, corpus, pages, ids, byte_edges, ref_nats, basis, output_weight):
    sizes = np.array([page.tokens for page in pages], dtype=np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    positions = np.concatenate([np.arange(page.first, page.stop) for page in pages])
    assert np.all(np.diff(positions) > 0)
    labels = torch.from_numpy(np.repeat(np.arange(len(pages)), sizes)).cuda()
    targets = torch.from_numpy(ids[positions].astype(np.int64)).cuda()
    vocab = basis.size(1) if output_weight is None else output_weight.size(0)
    hidden_width = 0 if output_weight is None else output_weight.size(1)
    logits, hidden = gather_readout(forward, corpus, positions, vocab, hidden_width)
    prefix_counts = np.array([page.fit_stop - page.first for page in pages])
    stored, fit_counts = fit_embeddings(logits, targets, labels, offsets, prefix_counts, basis, hidden, output_weight)
    with torch.no_grad():
        base = F.cross_entropy(logits.float(), targets, reduction="none").cpu().numpy()
        after = np.empty(base.shape, dtype=np.float32)
        for start in range(0, len(positions), 8192):
            block = slice(start, start + 8192)
            states = hidden[block] if hidden is not None else None
            adjusted = condition(logits[block], stored.float(), basis, labels[block], states, output_weight)
            after[block] = F.cross_entropy(adjusted, targets[block], reduction="none").cpu().numpy()
    reference = np.asarray(ref_nats[positions])
    mean_error = float(np.mean(np.abs(base - reference)))
    if mean_error > 0.002 or not np.isfinite(after).all():
        raise FloatingPointError(f"Baseline logits did not reproduce cached losses: {mean_error}")
    records = []
    for i, page in enumerate(pages):
        start, stop = offsets[i:i + 2]
        held = start + prefix_counts[i]
        raw_total = int(byte_edges[page.stop] - byte_edges[page.first])
        raw_check = int(byte_edges[page.stop] - byte_edges[page.fit_stop])
        record = {
            "rank": page.rank, "page": page.title, "raw_start": page.raw_start,
            "title_end": page.title_end, "raw_end_exclusive": page.raw_end,
            "ranking_bpb": page.bpb, "conditioned_bytes": raw_total,
            "later_bytes": raw_check, "fit_tokens": int(fit_counts[i]),
            "baseline_bits": float(base[start:stop].sum(dtype=np.float64) / math.log(2)),
            "adapted_bits": float(after[start:stop].sum(dtype=np.float64) / math.log(2)),
            "later_baseline_bits": float(base[held:stop].sum(dtype=np.float64) / math.log(2)),
            "later_adapted_bits": float(after[held:stop].sum(dtype=np.float64) / math.log(2)),
        }
        add_page_rates(record)
        records.append(record)
    return stored.cpu(), records


def run(checkpoint: Path, data: Path, losses: Path, output: Path, mode: str) -> None:
    start = perf_counter()
    metadata = json.loads((data / "dataset.json").read_text())
    split = metadata["splits"]["train"]
    assert split["offset"] == 0
    previous = json.loads(checkpoint.with_name("progress.json").read_text())
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    vocab = metadata["vocab_size"]
    ids = np.memmap(data / split["filename"], mode="r", dtype="<u2")
    ref_nats = np.load(losses, mmap_mode="r")
    assert ids.size == ref_nats.size == split["tokens"]
    lengths = np.asarray(metadata["token_byte_lengths"], dtype=np.int16)[ids]
    byte_edges = np.r_[0, np.cumsum(lengths, dtype=np.int32)]
    assert byte_edges[-1] == split["raw_bytes"]
    holdout = metadata["splits"]["heldout"]
    with Path(metadata["source"]).open("rb") as stream:
        raw = stream.read(split["raw_bytes"])
        stream.seek(holdout["offset"])
        heldout_raw = stream.read(holdout["raw_bytes"])
    pages, count = rank_pages(raw, byte_edges, ref_nats)
    print(f"Selected {len(pages):,} / {count:,} pages and {sum(p.tokens for p in pages):,} targets", flush=True)
    matched_holdout = sorted({p.title for p in pages} &
                             {m.group(1).decode("utf-8") for m in PAGE_TITLE.finditer(heldout_raw)})
    del raw, heldout_raw

    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    arm = BenchmarkArm("moe", {"config": state["config"]}, "cutlass_gelu",
                       fused_anvil=False, compile_loss=False, compile_spectral=False)
    arm.model.load_state_dict(state["model"], strict=True)
    arm.model.eval().requires_grad_(False)
    model = arm.model
    if mode == "gate":
        def readout(inputs):
            hidden = model(inputs, return_hidden=True)
            return F.linear(hidden, model.emb.weight), hidden
    else:
        def readout(inputs):
            return model(inputs), None
    forward = torch.compile(readout, fullgraph=True, dynamic=False)
    weight = state["model"]["emb.weight"].float()
    centered = weight - weight.mean(dim=0)
    left, _, right = torch.linalg.svd(centered, full_matrices=False)
    if mode == "gate":
        basis = (right[:FEATURE_WIDTH] * math.sqrt(weight.size(1))).half()
        output_weight = model.emb.weight.detach()
    else:
        basis = (left[:, :FEATURE_WIDTH].T * math.sqrt(vocab)).half().contiguous()
        output_weight = None
    basis_gpu = basis.cuda().float()
    corpus = TokenRows(data, split, vocab, metadata["bos_id"])
    del state, arm

    output.mkdir(parents=True, exist_ok=True)
    groups = list(page_groups(pages))
    embeddings, records = [], []
    for i, group in enumerate(groups, start=1):
        fitted, scores = fit_group(forward, corpus, group, ids, byte_edges, ref_nats, basis_gpu, output_weight)
        embeddings.append(fitted)
        records.extend(scores)
        if i == 1 or i % 10 == 0 or i == len(groups):
            print(f"Fit {len(records):,}/{len(pages):,} pages ({i}/{len(groups)} groups, "
                  f"{perf_counter()-start:.1f} s)", flush=True)
    artifact = output / "page_readout.pt"
    torch.save({"checkpoint": str(checkpoint), "mode": mode, "neutral_id": 0,
                "titles": [None, *(p.title for p in pages)], "basis": basis,
                "embeddings": torch.cat([torch.zeros((1, FEATURE_WIDTH), dtype=torch.float16), *embeddings])}, artifact)
    records.sort(key=lambda row: row["rank"])
    with (output / "hard_pages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sums = {key: sum(row[key] for row in records) for key in (
        "conditioned_bytes", "later_bytes", "baseline_bits", "adapted_bits",
        "later_baseline_bits", "later_adapted_bits", "fit_tokens")}
    delta = (sums["adapted_bits"] - sums["baseline_bits"]) / split["raw_bytes"]
    summary = {
        "checkpoint": str(checkpoint), "raw_bytes": split["raw_bytes"], "complete_pages": count,
        "hard_pages": len(pages), "ranking_cutoff_bpb": min(p.bpb for p in pages),
        "mode": mode, "feature_width": FEATURE_WIDTH, "fit_token_cap_per_page": FIT_TOKENS_PER_PAGE,
        "fit_tokens": sums["fit_tokens"], "optimizer_steps": OPTIMIZER_STEPS, "ridge": RIDGE,
        "conditioned_raw_bytes": sums["conditioned_bytes"], "later_raw_bytes": sums["later_bytes"],
        "hard_pages_baseline_bpb": sums["baseline_bits"] / sums["conditioned_bytes"],
        "hard_pages_adapted_bpb": sums["adapted_bits"] / sums["conditioned_bytes"],
        "later_baseline_bpb": sums["later_baseline_bits"] / sums["later_bytes"],
        "later_adapted_bpb": sums["later_adapted_bits"] / sums["later_bytes"],
        "full_baseline_bpb": previous["fixed_checkpoint_train"]["bpb"],
        "full_adapted_bpb": previous["fixed_checkpoint_train"]["bpb"] + delta,
        "artifact_bytes": artifact.stat().st_size, "matched_heldout_titles": matched_holdout,
        "seconds": perf_counter() - start,
    }
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--losses", type=Path, required=True, help="Baseline token NLLs in natural order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("bias", "gate"), default="gate")
    args = parser.parse_args()
    run(args.checkpoint, args.data, args.losses, args.out, args.mode)


if __name__ == "__main__":
    main()
