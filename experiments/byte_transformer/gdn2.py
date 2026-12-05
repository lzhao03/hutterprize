import torch
import torch.nn.functional as F


def _pad_time_to_chunks(x, chunk_size):
    """Pad [B,H,T,D] with zero timesteps and reshape into chunks."""
    time = x.size(2)
    chunk_count = (time + chunk_size - 1) // chunk_size
    padding = chunk_count * chunk_size - time
    if padding:
        x = F.pad(x, (0, 0, 0, padding))
    return x.reshape(*x.shape[:2], chunk_count, chunk_size, x.size(-1))


def _bf16_unit_lower_solve(lower, rhs):
    """Solve (I-L)X=rhs by block substitution; avoid large powers of L in BF16."""
    n = lower.size(-1)
    if n & (n - 1):
        raise ValueError("BF16 chunk size must be a power of two")
    inv = torch.ones_like(lower[..., 0, :]).unsqueeze(-1).unsqueeze(-1)
    w = 1
    while w < n:
        size = 2 * w
        blocks = lower.unflatten(-2, (n // size, size)).unflatten(-1, (n // size, size))
        diag = blocks.diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
        a, d = inv[..., ::2, :, :], inv[..., 1::2, :, :]
        # Inverse of [[A, 0], [-C, D]] has lower left D^-1 C A^-1.
        c = (d @ diag[..., w:, :w]) @ a
        inv = torch.cat((torch.cat((a, torch.zeros_like(a)), -1),
                         torch.cat((c, d), -1)), -2)
        w = size
    return inv.squeeze(-3) @ rhs


def gdn2_chunkwise(q, k, v, beta, write, log_decay, chunk_size=32):
    """Vectorized chunked evaluation of the local gated delta recurrence.

    Inputs are [batch, heads, time, channels]. Every row, head, and layer starts
    from a zero state; there is no state carry across independent rows or blocks.
    """
    batch, heads, time, channels = q.shape
    chunk_count = (time + chunk_size - 1) // chunk_size
    q, k, v, beta, write, log_decay = (
        _pad_time_to_chunks(x, chunk_size)
        for x in (q, k, v, beta, write, log_decay)
    )

    # Compute log-prefix sums/exponentials in gate precision, then cast
    # once so the gate doesn't promote the entire chunk/state scan to FP32.
    decay_prefix = log_decay.cumsum(-2).exp().to(q.dtype)
    erase_keys = beta * k * decay_prefix
    normalized_keys = k / decay_prefix
    scaled_queries = q * decay_prefix
    final_keys = normalized_keys * decay_prefix[..., -1:, :]

    lower_system = -(erase_keys @ normalized_keys.mT).tril(-1)
    in_chunk_query = (scaled_queries @ normalized_keys.mT).tril()
    unknowns = torch.cat((write * v, erase_keys), -1)

    if q.dtype == torch.bfloat16:
        unknowns = _bf16_unit_lower_solve(lower_system, unknowns)
    else:
        # In higher precision the finite nilpotent expansion is sufficient.
        nilpotent = lower_system
        stride = 1
        while stride < chunk_size:
            unknowns = unknowns + nilpotent @ unknowns
            stride *= 2
            if stride < chunk_size:
                nilpotent = nilpotent @ nilpotent

    corrections, erasures = unknowns.split(channels, dim=-1)
    state_decay = torch.diag_embed(decay_prefix[..., -1, :])
    chunk_state_matrix = state_decay - final_keys.mT @ erasures
    chunk_state_bias = final_keys.mT @ corrections

    # Exclusive scan of the affine chunk transition S -> M @ S + N.
    # Each doubling step composes only old prefix matrices/vectors.
    prefix_bias = chunk_state_bias.clone()
    prefix_matrix = chunk_state_matrix.clone()
    offset = 1
    while offset < chunk_count:
        next_bias = prefix_bias.clone()
        next_matrix = prefix_matrix.clone()
        next_bias[:, :, offset:] = (
            prefix_bias[:, :, offset:]
            + prefix_matrix[:, :, offset:] @ prefix_bias[:, :, :-offset]
        )
        next_matrix[:, :, offset:] = (
            prefix_matrix[:, :, offset:] @ prefix_matrix[:, :, :-offset]
        )
        prefix_bias, prefix_matrix = next_bias, next_matrix
        offset *= 2

    initial_states = torch.zeros_like(prefix_bias)
    initial_states[:, :, 1:] = prefix_bias[:, :, :-1]
    intra_chunk = corrections - erasures @ initial_states
    output = (scaled_queries @ initial_states + in_chunk_query @ intra_chunk) / (
        channels**0.5
    )
    return output.reshape(batch, heads, chunk_count * chunk_size, channels)[:, :, :time]
