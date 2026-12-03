import argparse
import hashlib
import json
import math
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from train import resolve_device

from experiments.hnet.model import HNet

ALPHABET = 256
PPM_MAX_ORDER = 4
PPM_MAX_ENTRIES = 65536
COPY_BYTES = 8
COPY_MAX_ENTRIES = 131072
COPY_WEIGHT = 0.8
INITIAL_HNET_WEIGHT = 0.5
POSTERIOR_UNIFORM_SHARE = 0.01
HNET_BATCH_ROWS = 32
MODEL_NAMES = ("hnet", "ppm", "ppm_copy", "mix")
BUCKET_NAMES = ("copy_correct", "copy_wrong", "no_candidate")


class PPMPredictor:
    def __init__(self, max_order=PPM_MAX_ORDER, max_entries=PPM_MAX_ENTRIES):
        self.max_order = max_order
        self.max_entries = max_entries
        self.tables = [OrderedDict() for _ in range(max_order + 1)]
        self.tables[0][b""] = [0, Counter()]

    @staticmethod
    def _suffix(history, order):
        return b"" if order == 0 else bytes(history[-order:])

    def probability(self, history, symbol):
        probability = 1 / ALPHABET
        for order in range(min(self.max_order, len(history)) + 1):
            entry = self.tables[order].get(self._suffix(history, order))
            if entry is None:
                continue
            total, counts = entry
            distinct = len(counts)
            if total + distinct == 0:
                continue
            probability = (counts.get(symbol, 0) + distinct * probability) / (
                total + distinct
            )
        return probability

    def update(self, history, symbol):
        for order in range(min(self.max_order, len(history)) + 1):
            suffix = self._suffix(history, order)
            table = self.tables[order]
            entry = table.get(suffix)
            if entry is None:
                if len(table) >= self.max_entries:
                    table.popitem(last=False)
                entry = [0, Counter()]
                table[suffix] = entry
            entry[0] += 1
            entry[1][symbol] += 1


class CopyTable:
    def __init__(self, width=COPY_BYTES, max_entries=COPY_MAX_ENTRIES):
        self.width = width
        self.max_entries = max_entries
        self.table = OrderedDict()

    def get(self, history):
        if len(history) < self.width:
            return None
        return self.table.get(bytes(history[-self.width :]))

    def update(self, history, symbol):
        if len(history) < self.width:
            return
        key = bytes(history[-self.width :])
        if key not in self.table and len(self.table) >= self.max_entries:
            self.table.popitem(last=False)
        self.table[key] = symbol


def _empty_model_totals():
    return {name: 0.0 for name in MODEL_NAMES}


def _finish_model_totals(totals, count):
    return {
        name: {
            "bits": totals[name],
            "bits_per_byte": totals[name] / count if count else None,
        }
        for name in MODEL_NAMES
    }


def _finish_savings(totals):
    return {
        "copy_bits_saved_vs_ppm": totals["ppm"] - totals["ppm_copy"],
        "mix_bits_saved_vs_hnet": totals["hnet"] - totals["mix"],
    }


def score(data, hnet_probabilities):
    data = bytes(data)
    h = np.asarray(hnet_probabilities, dtype=np.float64)
    if len(data) == 0:
        raise ValueError("data must be nonempty")
    if h.shape != (len(data),):
        raise ValueError(
            f"expected HNet probability vector shape ({len(data)},), got {h.shape}"
        )
    if not np.all(np.isfinite(h)) or not np.all(h > 0):
        raise ValueError("HNet probabilities must be finite and positive")

    ppm = PPMPredictor()
    copy_table = CopyTable()
    weights = [INITIAL_HNET_WEIGHT, INITIAL_HNET_WEIGHT]
    history = b""

    overall = _empty_model_totals()
    buckets = {
        name: {"count": 0, "totals": _empty_model_totals()} for name in BUCKET_NAMES
    }
    copy_correct = 0
    copy_wrong = 0

    for position, target in enumerate(data):
        h_probability = float(h[position])
        ppm_probability = ppm.probability(history, target)
        candidate = copy_table.get(history)
        if candidate is None:
            copy_probability = ppm_probability
        else:
            copy_probability = (
                1 - COPY_WEIGHT
            ) * ppm_probability + COPY_WEIGHT * float(candidate == target)
        gate = int(candidate is not None)
        weight = weights[gate]
        mix_probability = (1 - weight) * copy_probability + weight * h_probability
        probabilities = {
            "hnet": h_probability,
            "ppm": ppm_probability,
            "ppm_copy": copy_probability,
            "mix": mix_probability,
        }
        if any(
            not math.isfinite(probability) or probability <= 0
            for probability in probabilities.values()
        ):
            raise ValueError(
                f"non-finite or nonpositive probability at byte {position}"
            )

        if candidate is None:
            bucket_name = "no_candidate"
        elif candidate == target:
            bucket_name = "copy_correct"
            copy_correct += 1
        else:
            bucket_name = "copy_wrong"
            copy_wrong += 1

        bits = {
            name: -math.log2(probability) for name, probability in probabilities.items()
        }
        for name, value in bits.items():
            overall[name] += value
            buckets[bucket_name]["totals"][name] += value
        buckets[bucket_name]["count"] += 1

        weights[gate] = (1 - POSTERIOR_UNIFORM_SHARE) * (
            weight * h_probability / mix_probability
        ) + POSTERIOR_UNIFORM_SHARE / 2
        ppm.update(history, target)
        copy_table.update(history, target)
        history = (history + bytes((target,)))[-COPY_BYTES:]

    byte_count = len(data)
    attempts = copy_correct + copy_wrong
    result = {
        "bytes": byte_count,
        "overall": {
            "models": _finish_model_totals(overall, byte_count),
            **_finish_savings(overall),
        },
        "buckets": {},
        "copy": {
            "attempts": attempts,
            "correct": copy_correct,
            "wrong": copy_wrong,
            "coverage": attempts / byte_count,
            "unconditional_copy_hit_rate": copy_correct / byte_count,
            "accuracy_on_attempts": copy_correct / attempts if attempts else None,
        },
    }
    for name in BUCKET_NAMES:
        count = buckets[name]["count"]
        totals = buckets[name]["totals"]
        result["buckets"][name] = {
            "count": count,
            "models": _finish_model_totals(totals, count),
            **_finish_savings(totals),
        }
    return result


def hnet_probabilities(model, data, device, batch_rows=HNET_BATCH_ROWS):
    data = bytes(data)
    if not data:
        raise ValueError("data must be nonempty")
    context = model.context
    row_count = (len(data) + context - 1) // context
    padded = row_count * context
    xflat = np.zeros(padded, dtype=np.uint8)
    xflat[1 : len(data)] = np.frombuffer(data, dtype=np.uint8)[:-1]
    yflat = np.zeros(padded, dtype=np.uint8)
    yflat[: len(data)] = np.frombuffer(data, dtype=np.uint8)
    xrows = xflat.reshape(row_count, context)
    yrows = yflat.reshape(row_count, context)
    probabilities = np.empty(padded, dtype=np.float64)

    with torch.inference_mode():
        for start in range(0, row_count, batch_rows):
            stop = min(start + batch_rows, row_count)
            x = torch.from_numpy(xrows[start:stop]).long().to(device)
            y = torch.from_numpy(yrows[start:stop]).long().to(device)
            logits, _, _ = model(x)
            chosen = (
                F.log_softmax(logits, dim=-1)
                .gather(-1, y[..., None])
                .squeeze(-1)
                .cpu()
                .double()
                .exp()
                .numpy()
            )
            probabilities[start * context : stop * context] = chosen.reshape(-1)

    probabilities = probabilities[: len(data)].copy()
    if not np.all(np.isfinite(probabilities)) or not np.all(probabilities > 0):
        raise ValueError("HNet produced non-finite or nonpositive probabilities")
    probabilities[0] = 1 / ALPHABET
    return probabilities


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare prediction-only PPM, copy, and frozen HNet ablations."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/hnet/standalone-5m.pt")
    )
    parser.add_argument("--offset", type=int, default=990_000_000)
    parser.add_argument("--bytes", type=int, default=1_000_000, dest="nbytes")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    if args.nbytes <= 0:
        parser.error("--bytes must be positive")
    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args.output = Path("runs/predictors") / f"compare-{stamp}.json"
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    return args


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _print_table(results):
    print("model      bits/byte      total bits")
    for name in MODEL_NAMES:
        model = results["overall"]["models"][name]
        print(f"{name:10s} {model['bits_per_byte']:.6f} {model['bits']:15.3f}")
    copy_stats = results["copy"]
    accuracy = copy_stats["accuracy_on_attempts"]
    accuracy_text = "null" if accuracy is None else f"{accuracy:.6f}"
    print(
        f"copy coverage={copy_stats['coverage']:.6f} "
        f"hit/N={copy_stats['unconditional_copy_hit_rate']:.6f} "
        f"accuracy/attempts={accuracy_text}"
    )
    print("bucket        count      ppm->copy saved      hnet->mix saved")
    for name in BUCKET_NAMES:
        bucket = results["buckets"][name]
        print(
            f"{name:13s} {bucket['count']:8d} "
            f"{bucket['copy_bits_saved_vs_ppm']:18.3f} "
            f"{bucket['mix_bits_saved_vs_hnet']:18.3f}"
        )


def run(args):
    overall_start = perf_counter()
    corpus_path = Path("data/enwik9")
    corpus_size = corpus_path.stat().st_size
    end = args.offset + args.nbytes
    if end > corpus_size:
        raise ValueError(
            f"requested slice [{args.offset}, {end}) exceeds corpus size {corpus_size}"
        )
    with corpus_path.open("rb") as corpus:
        corpus.seek(args.offset)
        data = corpus.read(args.nbytes)
    if len(data) != args.nbytes:
        raise ValueError(f"short read: requested {args.nbytes}, got {len(data)}")

    checkpoint_bytes_hash = _sha256_file(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = HNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = resolve_device(args.device)
    model.to(device).eval()

    hnet_start = perf_counter()
    probabilities = hnet_probabilities(model, data, device)
    hnet_elapsed = perf_counter() - hnet_start
    scoring_start = perf_counter()
    results = score(data, probabilities)
    scoring_elapsed = perf_counter() - scoring_start
    overall_elapsed = perf_counter() - overall_start

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    output = {
        "workflow": "predictor_comparison",
        "label": "estimated prediction-only evaluation; not an archive or compressed size",
        "input": {
            "offset": args.offset,
            "bytes": len(data),
            "end": end,
            "sha256": _sha256_bytes(data),
        },
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": checkpoint_bytes_hash,
            "config": checkpoint["config"],
            "parameters": parameter_count,
        },
        "device": str(device),
        "hyperparameters": {
            "hnet_context": model.context,
            "hnet_batch_rows": HNET_BATCH_ROWS,
            "first_byte_probability": 1 / ALPHABET,
            "ppm_max_order": PPM_MAX_ORDER,
            "ppm_max_entries_per_order": PPM_MAX_ENTRIES,
            "copy_bytes": COPY_BYTES,
            "copy_max_entries": COPY_MAX_ENTRIES,
            "copy_weight": COPY_WEIGHT,
            "initial_hnet_weight": INITIAL_HNET_WEIGHT,
            "posterior_uniform_share": POSTERIOR_UNIFORM_SHARE,
        },
        "timing": {
            "hnet_elapsed_s": hnet_elapsed,
            "scoring_elapsed_s": scoring_elapsed,
            "overall_elapsed_s": overall_elapsed,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        file.write(json.dumps(output, indent=2) + "\n")
    _print_table(results)
    print(
        f"timing hnet={hnet_elapsed:.3f}s scoring={scoring_elapsed:.3f}s "
        f"overall={overall_elapsed:.3f}s"
    )
    print(f"saved: {args.output}")
    return output


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
