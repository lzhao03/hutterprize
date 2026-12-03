"""Dense endpoint-window packing for conditional byte training."""

import numpy as np


def dense_window_batch(data, tags, ends, width):
    """Pack possibly overlapping dense windows ending at selected target anchors.

    Each real target has its immediately preceding byte as input (BOS only at
    stream start), and the anchor is the final valid target. Padding does not
    read beyond its anchor. Overlaps count as target presentations, not as
    distinct positions.
    """
    ends = np.asarray(ends, dtype=np.int64)
    if width < 1 or ends.ndim != 1 or len(data) != len(tags) or np.any((ends < 0) | (ends >= len(data))):
        raise ValueError('invalid training window')
    if isinstance(data, (bytes, bytearray, memoryview)):
        data = np.frombuffer(data, dtype=np.uint8)
    else:
        data = np.asarray(data)
    tags = np.asarray(tags)
    first = np.maximum(0, ends - width + 1)
    ix = first[:, None] + np.arange(width)
    valid = ix <= ends[:, None]
    chosen = ix[valid]
    y = np.full(ix.shape, -100, dtype=np.int64)
    tg = np.full(ix.shape, -1, dtype=np.int64)
    x = np.zeros(ix.shape, dtype=np.uint8)
    y[valid], tg[valid] = data[chosen], tags[chosen]
    previous = valid & (ix > 0)
    x[previous] = data[ix[previous] - 1]
    return x, y, tg, chosen
