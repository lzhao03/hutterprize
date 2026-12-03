import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.hnet.model import Block

from .gdn2 import gdn2_chunkwise


class DynamicKVTaps(nn.Module):
    def __init__(self, width, heads, taps):
        super().__init__()
        if taps <= 0:
            raise ValueError("taps must be positive")
        self.width = width
        self.heads = heads
        self.taps = taps
        self.static = nn.Parameter(torch.zeros(taps, width))
        self.gate = nn.Linear(width, heads * taps, bias=False)

    def forward(self, h, z):
        # h and z are [batch, time, width] and [batch, time, heads, depth].
        batch, time, heads, depth = z.shape
        w = self.gate(h).reshape(batch, time, heads, self.taps)
        static = self.static.reshape(self.taps, heads, depth)
        out = z
        for lag in range(self.taps):
            if lag >= time:
                continue
            contribution = torch.zeros_like(z)
            source = z[:, : time - lag] if lag else z
            coefficient = static[lag].view(1, 1, heads, depth) + w[
                :, lag:, :, lag, None
            ]
            contribution[:, lag:] = source * coefficient
            out = out + contribution
        return out / math.sqrt(2 * self.taps + 1)


class LocalKVBlock(Block):
    def forward(self, x):
        b, t, _ = x.shape
        h = self.n1(x)
        q, k, v = (
            self.qkv(h)
            .reshape(b, t, 3, self.heads, self.width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        if hasattr(self, "k_mix"):
            k = self.k_mix(h, k.transpose(1, 2)).transpose(1, 2)
            v = self.v_mix(h, v.transpose(1, 2)).transpose(1, 2)
        a = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape(b, t, self.width)
        )
        x = x + self.out(a)
        return x + self.ff(self.n2(x))


def apply_rope(x, cos, sin):
    even = x[..., 0::2]
    odd = x[..., 1::2]
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class RotaryBlock(Block):
    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, t, 3, self.heads, self.width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_rope(q, cos[:t], sin[:t])
        k = apply_rope(k, cos[:t], sin[:t])
        a = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape(b, t, self.width)
        )
        x = x + self.out(a)
        return x + self.ff(self.n2(x))


class GDN2Block(RotaryBlock):
    def forward(self, x, cos, sin):
        batch, time, _ = x.shape
        branch = self.n1(x)
        q, k, v = (
            self.qkv(branch)
            .reshape(batch, time, 3, self.heads, self.width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = apply_rope(
            F.normalize(q, dim=-1, eps=1e-6), cos[:time], sin[:time]
        )
        k = apply_rope(
            F.normalize(k, dim=-1, eps=1e-6), cos[:time], sin[:time]
        )

        gate_width = self.width // self.heads
        gates = (
            self.gdn_gates(branch)
            .reshape(batch, time, 4, self.heads, gate_width)
            .permute(2, 0, 3, 1, 4)
        )
        decay, erase, write, output_gate = gates.unbind(0)
        log_decay = F.logsigmoid(4.0 + decay.float()).clamp_min(-0.5)
        erase = erase.sigmoid()
        write = write.sigmoid()
        output_gate = output_gate.sigmoid()

        if torch.is_autocast_enabled(x.device.type):
            with torch.autocast(device_type=x.device.type, enabled=False):
                mixed = gdn2_chunkwise(
                    q.float(),
                    k.float(),
                    v.float(),
                    erase.float(),
                    write.float(),
                    log_decay.float(),
                )
        else:
            mixed = gdn2_chunkwise(q, k, v, erase, write, log_decay)
        mixed = F.rms_norm(mixed, (mixed.size(-1),), eps=1e-5) * output_gate
        mixed = mixed.transpose(1, 2).reshape(batch, time, self.width)
        x = x + self.out(mixed)
        return x + self.ff(self.n2(x))


class ByteTransformer(nn.Module):
    def __init__(
        self, context=1024, width=256, heads=4, layers=6, ppm_input=False, kv_taps=0, position_encoding="learned", mixer="attention"
    ):
        super().__init__()
        self.context = context
        self.width = width
        self.heads = heads
        self.layers = layers
        self.ppm_input = ppm_input
        self.kv_taps = kv_taps
        self.position_encoding = position_encoding
        self.mixer = mixer
        if mixer not in ("attention", "gdn2"):
            raise ValueError("unknown mixer")
        if mixer == "gdn2" and (
            ppm_input or kv_taps or position_encoding != "rope"
        ):
            raise ValueError("gdn2 requires rope without ppm/kv taps")
        if position_encoding not in ("learned", "rope"):
            raise ValueError("position_encoding must be learned or rope")
        if position_encoding == "rope" and kv_taps:
            raise ValueError("rope with kv_taps is unsupported")
        if position_encoding == "rope" and (width // heads) % 2:
            raise ValueError("rope requires even head dimension")
        self.emb = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        block_type = GDN2Block if mixer=="gdn2" else LocalKVBlock if kv_taps else RotaryBlock if position_encoding == "rope" else Block
        self.blocks = nn.Sequential(*(block_type(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.ppm_proj = nn.Linear(256, width, bias=False) if ppm_input else None
        if kv_taps:
            for block in self.blocks:
                block.k_mix = DynamicKVTaps(width, heads, kv_taps)
                block.v_mix = DynamicKVTaps(width, heads, kv_taps)
        if mixer == "gdn2":
            for block in self.blocks:
                block.gdn_gates = nn.Linear(width, 4 * width, bias=False)
        if position_encoding == "rope":
            head_dim = width // heads
            phase = torch.outer(
                torch.arange(context, dtype=torch.float32),
                10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim),
            )
            self.register_buffer("rope_cos", phase.cos(), persistent=False)
            self.register_buffer("rope_sin", phase.sin(), persistent=False)
            # Preserve RNG compatibility, then discard the table.
            self.pos = None

    def forward(self, x, ppm_q=None):
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.size(1), device=x.device))
        if self.ppm_input:
            if ppm_q is None:
                raise ValueError("ppm_q is required when ppm_input=True")
            f = ppm_q.float() / 8.0
            f = (f.mean(-1, keepdim=True) - f) / 8.0
            h = h + 0.05 * self.ppm_proj(f)
        if self.position_encoding == "rope":
            for block in self.blocks:
                h = block(h, self.rope_cos, self.rope_sin)
        else:
            h = self.blocks(h)
        return F.linear(self.norm(h), self.emb.weight)
