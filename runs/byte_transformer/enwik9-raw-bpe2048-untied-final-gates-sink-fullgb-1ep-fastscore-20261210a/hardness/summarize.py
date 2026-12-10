"""Rank BPE2048 token types and windows from the verified checkpoint loss scan."""

from bisect import bisect_right
import csv
import hashlib
import html
import json
import math
import mmap
from pathlib import Path
import re

import numpy as np


OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[3]
PAGE = re.compile(rb"(?m)^[ \t]*<page>\s*<title>([^<]*)</title>")


def main() -> None:
    score = json.loads((OUTPUT / "score.json").read_text())
    assert score["status"] == "complete"
    progress = json.loads((OUTPUT.parent / "epoch-01/progress.json").read_text())
    dataset = Path(progress["dataset"])
    metadata = json.loads(dataset.read_text())
    split = metadata["splits"]["train"]
    tokenizer = (dataset.parent / "tokenizer.json").read_bytes()
    assert hashlib.sha256(tokenizer).hexdigest() == score["tokenizer_sha256"]
    vocabulary = json.loads(tokenizer)["model"]["vocab"]
    lengths = np.asarray(metadata["token_byte_lengths"], dtype=np.int32)
    targets = np.memmap(dataset.parent / split["filename"], mode="r", dtype="<u2")
    assert targets.size == score["tokens"] == split["tokens"]

    with np.load(OUTPUT / "losses.npz") as data:
        counts = data["id_counts"]
        token_bits = data["id_nats"] / math.log(2)
        window_bits = data["window_nats"] / math.log(2)
        window_bytes = data["window_bytes"]
        hotspots = data["hotspot"]
        hotspot_bpb = data["hotspot_bpb"]

    total_bits = float(window_bits.sum())
    assert counts.sum() == targets.size
    assert window_bytes.sum() == counts @ lengths == score["raw_bytes"]
    np.testing.assert_allclose([total_bits, token_bits.sum()], score["bpb"] * score["raw_bytes"], rtol=1e-12)
    basic = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    decode = {chr(byte): byte for byte in basic}
    decode.update({chr(256 + i): byte for i, byte in enumerate(sorted(set(range(256)) - set(basic)))})
    tokens = []
    for piece, index in sorted(vocabulary.items(), key=lambda item: item[1]):
        count = int(counts[index])
        raw_piece = bytes(decode[char] for char in piece) if lengths[index] else b""
        assert len(raw_piece) == lengths[index]
        tokens.append(dict(
            token_id=index, text=json.dumps(raw_piece.decode("utf-8", errors="backslashreplace"), ensure_ascii=False)
            if raw_piece else piece, raw_hex=raw_piece.hex(), occurrences=count,
            bytes_per_token=len(raw_piece), bits_per_token=float(token_bits[index] / count) if count else None,
            bits_per_byte=float(token_bits[index] / (count * len(raw_piece))) if count else None,
            total_bits=float(token_bits[index]), loss_share_pct=float(100 * token_bits[index] / total_bits),
        ))
    by_mean = sorted((t for t in tokens if t["occurrences"]), key=lambda t: -t["bits_per_token"])
    by_total = sorted(tokens, key=lambda t: -t["total_bits"])
    with (OUTPUT / "tokens.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tokens[0]))
        writer.writeheader()
        writer.writerows(by_mean + [t for t in tokens if not t["occurrences"]])

    context = score["context"]
    subwindow = score["subwindow"]
    full_windows = targets.size // context
    token_starts = np.arange(len(window_bits), dtype=np.int64) * context
    token_counts = np.minimum(targets.size - token_starts, context)
    raw_edges = np.r_[0, np.cumsum(window_bytes, dtype=np.int64)]
    bpb = window_bits / window_bytes
    bpt = window_bits / token_counts
    by_bpb = np.argsort(-bpb[:full_windows], kind="stable")
    by_bpt = np.argsort(-bpt[:full_windows], kind="stable")

    with (PROJECT / metadata["source"]).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == score["raw_sha256"]
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            page_starts = [0]
            titles = ["(enwik9 header)"]
            for match in PAGE.finditer(raw):
                page_starts.append(match.start())
                titles.append(html.unescape(match[1].decode("utf-8")))
            page_ids = np.searchsorted(page_starts, raw_edges[:-1], side="right") - 1

            def window(index, preview=False):
                record = dict(window=int(index), first_token=int(token_starts[index]),
                              tokens=int(token_counts[index]), raw_start=int(raw_edges[index]),
                              raw_end=int(raw_edges[index + 1]), raw_bytes=int(window_bytes[index]),
                              bpb=float(bpb[index]), bits_per_token=float(bpt[index]),
                              title=titles[page_ids[index]])
                if preview:
                    first = int(token_starts[index])
                    hot_first = first + subwindow * int(hotspots[index])
                    offset = record["raw_start"] + int(lengths[targets[first:hot_first]].sum())
                    hot_end = offset + int(lengths[targets[hot_first:hot_first + subwindow]].sum())
                    record.update(hotspot_raw_start=offset, hotspot_raw_end=hot_end,
                                  hotspot_bpb=float(hotspot_bpb[index]),
                                  hotspot_title=titles[bisect_right(page_starts, offset) - 1],
                                  hotspot_excerpt=raw[offset:hot_end].decode("utf-8", errors="replace"))
                return record

            with (OUTPUT / "windows.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(window(0)))
                writer.writeheader()
                writer.writerows(window(index) for index in by_bpb)
                writer.writerows(window(index) for index in range(full_windows, len(window_bits)))

            top_pages = []
            seen_titles = set()
            for index in by_bpb:
                title = titles[page_ids[index]]
                if title in seen_titles:
                    continue
                top_pages.append(window(index, preview=True))
                seen_titles.add(title)
                if len(top_pages) == 20:
                    break
            top_bpb = [window(i, preview=True) for i in by_bpb[:20]]
            top_bpt = [window(i, preview=True) for i in by_bpt[:10]]

    top_tenth = by_bpb[:math.ceil(full_windows / 10)]
    high_bits = float(window_bits[top_tenth].sum())
    high_bytes = int(window_bytes[top_tenth].sum())
    result = dict(
        checkpoint=score["checkpoint"], checkpoint_sha256=score["checkpoint_sha256"],
        tokens=int(targets.size), raw_bytes=int(raw_edges[-1]), context=context,
        windows=len(window_bits), full_windows=full_windows, bpb=score["bpb"],
        bits_per_token=total_bits / targets.size,
        window_bpb_percentiles={str(p): float(np.percentile(bpb[:full_windows], p))
                                for p in (10, 50, 90, 95, 99, 99.9)},
        top_decile_by_bpb=dict(windows=int(top_tenth.size), bpb=high_bits / high_bytes,
                               share_of_all_loss=high_bits / total_bits,
                               share_of_raw_bytes=high_bytes / score["raw_bytes"]),
        hardest_token_types=by_mean[:20],
        hardest_token_types_min_10000=[t for t in by_mean if t["occurrences"] >= 10_000][:20],
        hardest_token_types_min_100000=[t for t in by_mean if t["occurrences"] >= 100_000][:20],
        highest_total_loss_token_types=by_total[:20],
        hardest_windows_by_bpb=top_bpb, hardest_windows_by_bits_per_token=top_bpt,
        hardest_windows_distinct_pages=top_pages,
    )
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Ranked {len(tokens):,} token types and {len(window_bits):,} windows at {score['bpb']:.9f} BPB")


if __name__ == "__main__":
    main()
