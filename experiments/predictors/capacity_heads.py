"""Optional residual output heads for capacity experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def context_routes(previous):
    ids = torch.zeros_like(previous, dtype=torch.long)
    markup = (
        ((previous >= 1) & (previous <= 31) & (previous != 9) & (previous != 10) & (previous != 13))
        | (previous == 60)
        | (previous == 62)
        | (previous == 91)
        | (previous == 93)
        | (previous == 123)
        | (previous == 125)
    )
    ids = ids.masked_fill(markup, 1)
    return ids.masked_fill((previous >= 48) & (previous <= 57), 2)


class ResidualHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Linear(width, 256, bias=False)
        nn.init.zeros_(self.delta.weight)

    def forward(self, hidden, priors):
        assert hidden.shape[:-1] == priors.shape[:-1]
        assert priors.size(-1) == 256
        assert hidden.size(-1) == self.delta.in_features
        return priors.log() + self.delta(hidden)


class SpecialistHead(nn.Module):
    def __init__(self, width, rank=8):
        super().__init__()
        self.down = nn.ModuleList(
            nn.Linear(width, rank, bias=False) for _ in range(3)
        )
        self.up = nn.ModuleList(
            nn.Linear(rank, 256, bias=False) for _ in range(3)
        )
        for projection in self.up:
            nn.init.zeros_(projection.weight)

    def forward(self, hidden, previous, base_logits):
        assert hidden.shape[:-1] == previous.shape == base_logits.shape[:-1]
        assert base_logits.size(-1) == 256
        assert hidden.size(-1) == self.down[0].in_features
        flat_hidden = hidden.reshape(-1, hidden.size(-1))
        flat_base = base_logits.reshape(-1, 256)
        routes = context_routes(previous).reshape(-1)
        delta = torch.zeros_like(flat_base)
        for route, (down, up) in enumerate(zip(self.down, self.up)):
            indices = (routes == route).nonzero(as_tuple=True)[0]
            if not len(indices):
                continue
            selected = flat_hidden.index_select(0, indices)
            update = up(F.gelu(down(selected)))
            delta = delta.index_add(0, indices, update)
        return (flat_base + delta).reshape_as(base_logits)


def normalized_hidden(model, x):
    h = model.emb(x)
    for block in model.blocks:
        h = block(h, model.rope_cos, model.rope_sin)
    return model.norm(h)
