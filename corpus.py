from pathlib import Path

import numpy as np
import torch

MB = 1_000_000


def add_slice_args(parser):
    parser.add_argument(
        "--slice-mb",
        type=int,
        default=None,
        help="Use this many decimal MB (default: to end of corpus)",
    )
    parser.add_argument(
        "--offset-mb", type=int, default=0, help="Start of the slice in decimal MB"
    )


def slice_bounds(size, offset_mb, slice_mb, context):
    lo = offset_mb * MB
    hi = size if slice_mb is None else lo + slice_mb * MB
    if not 0 <= lo < hi <= size:
        raise ValueError(f"invalid byte slice [{lo}, {hi}) for corpus size {size}")
    split = lo + (hi - lo) * 99 // 100
    if min(split - lo, hi - split) < context + 1:
        raise ValueError("train and validation must each hold context + 1 bytes")
    return lo, split, hi


class ByteSlice:
    def __init__(self, args, context):
        path = Path("data/enwik9")
        size = path.stat().st_size
        if size != 1_000_000_000:
            raise ValueError("expected the verified 1 GB enwik9; run bash download.sh")
        lo, split, hi = slice_bounds(size, args.offset_mb, args.slice_mb, context)
        self.raw = np.memmap(
            path, mode="r", dtype=np.uint8, offset=lo, shape=(hi - lo,)
        )
        self.split = split - lo
        self.context = context
        print(f"train bytes [{lo}, {split}); validation bytes [{split}, {hi})")

    def batch(self, *, validation, rng, batch_size, device):
        lo, hi = (self.split, len(self.raw)) if validation else (0, self.split)
        starts = rng.integers(lo, hi - self.context, size=batch_size)
        w = torch.from_numpy(
            self.raw[starts[:, None] + np.arange(self.context + 1)].astype(np.int64)
        ).to(device)
        return w[:, :-1], w[:, 1:]
