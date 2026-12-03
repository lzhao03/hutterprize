import torch

from .codec import HEADER, MAGIC, encode, frequencies_from_logits, rans_encode

CONTEXT = 64
MAX_BYTES = 2**32 - 1


def _validate(model, data, mode, threads):
    if mode not in ("prefix", "onepass"):
        raise ValueError(f"unknown encode mode: {mode}")
    if not isinstance(threads, int) or threads <= 0:
        raise ValueError("threads must be a positive integer")
    if model.context != CONTEXT:
        raise ValueError(f"codec requires context {CONTEXT}")
    if len(data) > MAX_BYTES:
        raise ValueError(f"payload too large for HNR1 header: {len(data)} bytes")


def _encode_prefix(model, data, x, y):
    intervals = []
    for column in range(CONTEXT):
        m = 1 + (len(data) - 1 - column) // CONTEXT if column < len(data) else 0
        if m == 0:
            continue
        logits = model(x[:m, : column + 1].contiguous())[0][:, -1]
        freq, cdf = frequencies_from_logits(logits)
        symbols = y[:m, column, None]
        starts = cdf.gather(1, symbols).squeeze(1).tolist()
        freqs = freq.gather(1, symbols).squeeze(1).tolist()
        intervals.extend(zip(starts, freqs))
    return intervals


def _encode_onepass(model, data, x, y):
    rows = y.shape[0]
    starts = torch.empty(rows, CONTEXT, dtype=torch.long)
    freqs = torch.empty(rows, CONTEXT, dtype=torch.long)
    for lo in range(0, rows, CONTEXT):
        hi = min(lo + CONTEXT, rows)
        logits = model(x[lo:hi])[0]
        freq, cdf = frequencies_from_logits(logits.reshape(-1, 256))
        symbols = y[lo:hi].reshape(-1, 1)
        starts[lo:hi] = cdf.gather(1, symbols).reshape(-1, CONTEXT)
        freqs[lo:hi] = freq.gather(1, symbols).reshape(-1, CONTEXT)

    intervals = []
    for column in range(CONTEXT):
        m = 1 + (len(data) - 1 - column) // CONTEXT if column < len(data) else 0
        for row in range(m):
            intervals.append((int(starts[row, column]), int(freqs[row, column])))
    return intervals


def encode_candidate(model, data, mode, threads):
    data = bytes(data)
    _validate(model, data, mode, threads)
    if mode == "prefix" and threads == 1:
        return encode(model, data)

    model = model.cpu().eval()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            if not data:
                return HEADER.pack(MAGIC, 0) + rans_encode([])
            row_count = (len(data) + CONTEXT - 1) // CONTEXT
            padded = list(data) + [0] * ((-len(data)) % CONTEXT)
            y = torch.tensor(padded, dtype=torch.long).reshape(row_count, CONTEXT)
            x = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
            if mode == "prefix":
                intervals = _encode_prefix(model, data, x, y)
            else:
                intervals = _encode_onepass(model, data, x, y)
            return HEADER.pack(MAGIC, len(data)) + rans_encode(intervals)
    finally:
        torch.set_num_threads(old_threads)
