import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, width: int, heads: int, ffn_width: int | None = None) -> None:
        super().__init__()
        if width <= 0 or heads <= 0:
            raise ValueError("width and heads must be positive")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        hidden = 4 * width if ffn_width is None else ffn_width
        if hidden <= 0:
            raise ValueError("ffn_width must be positive")
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, t, 3, self.heads, self.width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape(b, t, self.width)
        )
        x = x + self.out(a)
        return x + self.ff(self.n2(x))


def smooth_loop(z, prob):
    states = [z[:, 0]]
    for j in range(1, z.size(1)):
        states.append(torch.lerp(states[-1], z[:, j], prob[:, j, None]))
    return torch.stack(states, 1)


def smooth_scan(z, prob):
    a = 1 - prob[:, :, None]
    v = torch.cat((z[:, :1], z[:, 1:] * prob[:, 1:, None]), dim=1)
    d = 1
    while d < z.size(1):
        v = torch.cat((v[:, :d], v[:, d:] + a[:, d:] * v[:, :-d]), 1)
        a = torch.cat((a[:, :d], a[:, d:] * a[:, :-d]), 1)
        d *= 2
    return v


class HNet(nn.Module):
    def __init__(self, context=64, width=48, heads=4, inner_layers=1):
        super().__init__()
        for name, value in (
            ("context", context),
            ("width", width),
            ("heads", heads),
            ("inner_layers", inner_layers),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")

        self.context = context
        self.width = width
        self.heads = heads
        self.inner_layers = inner_layers

        self.emb = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos.weight, mean=0.0, std=0.02)

        self.encoder = Block(width, heads)
        self.inner = nn.Sequential(*(Block(width, heads) for _ in range(inner_layers)))
        self.decoder = Block(width, heads)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def smooth(self, z, prob):
        return smooth_loop(z, prob)

    def forward(self, x):
        e = self.encoder(
            self.emb(x) + self.pos(torch.arange(x.size(1), device=x.device))
        )
        if e.is_cuda and torch.is_autocast_enabled("cuda"):
            with torch.autocast(device_type="cuda", enabled=False):
                boundary_e = e.float()
                q_boundary = self.q(boundary_e[:, 1:])
                k_boundary = self.k(boundary_e[:, :-1])
                p0 = (
                    (1 - F.cosine_similarity(q_boundary, k_boundary, dim=-1))
                    .mul(0.5)
                    .clamp(0, 1)
                )
        else:
            p0 = (
                (1 - F.cosine_similarity(self.q(e[:, 1:]), self.k(e[:, :-1]), dim=-1))
                .mul(0.5)
                .clamp(0, 1)
            )
        p = F.pad(p0, (1, 0), value=1.0)
        b = p >= 0.5
        idx = b.long().cumsum(1) - 1
        n = int(b.sum(1).max().item())
        t = x.size(1)
        # compact each row's boundaries in order; only right-padding is visible to padded queries
        loc = (
            torch.arange(t, device=x.device)
            .expand_as(b)
            .masked_fill(~b, t)
            .sort(dim=1)
            .values[:, :n]
            .clamp_max(t - 1)
        )
        z = e.gather(1, loc.unsqueeze(-1).expand(-1, -1, e.size(-1)))
        z = self.inner(z)  # nn.Sequential
        prob = p.gather(1, loc)
        up = self.smooth(z, prob).gather(1, idx.unsqueeze(-1).expand_as(e))
        conf = torch.where(b, p, 1 - p)
        gate = 1 + (conf - conf.detach())
        h = self.decoder(e + up * gate.unsqueeze(-1))
        return F.linear(self.norm(h), self.emb.weight), p, b
