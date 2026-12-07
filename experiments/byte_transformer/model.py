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


class BlockAttentionResidual(nn.Module):
    """Inkling2 depth attention with RMS-normalized keys and values."""

    def __init__(self, width: int, queries: int = 1) -> None:
        super().__init__()
        # A column per query keeps even a single query trainable with matrix-only ANVIL.
        self.query = nn.Parameter(torch.zeros(width, queries))

    def forward(self, completed: tuple[torch.Tensor, ...], partial: torch.Tensor) -> tuple[torch.Tensor, ...]:
        with torch.autocast(device_type=partial.device.type, enabled=False):
            # Completed block values are already normalized; the partial block still changes.
            current = F.rms_norm(partial.float(), (partial.size(-1),), eps=1e-6)
            values = torch.stack((*completed, current), dim=-2)
            scores = (values @ self.query.float()) * partial.size(-1) ** -0.5
            mixed = scores.transpose(-1, -2).softmax(-1) @ values
        return mixed.unbind(-2)


class RotaryBlock(Block):
    qk_l2_mode = "none"

    def attention(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  inputs: tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        b, t, _ = x.shape
        if inputs is None:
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
        else:
            q, k, v = (
                F.linear(self.n1(source), weight, bias).reshape(b, t, self.heads, -1).transpose(1, 2)
                for source, weight, bias in zip(inputs, self.qkv.weight.chunk(3), self.qkv.bias.chunk(3), strict=True)
            )
        scale = None
        if self.qk_l2_mode == "inkling_clip":
            # Match Inkling 2's per-head RMS ceiling of two and its learned query gain.
            threshold = 2 * math.sqrt(q.size(-1))
            q_float = q.float() * self.qk_query_scale[:, None, :].float()
            k_float = k.float()
            q = (q_float * (threshold / (q_float.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)).to(q.dtype)
            k = (k_float * (threshold / (k_float.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)).to(k.dtype)
        elif self.qk_l2_mode == "unit":
            q = F.normalize(q.float(), dim=-1, eps=1e-6).to(q.dtype)
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(k.dtype)
            # A random cosine has variance 1/head_dim; this gives logits unit variance.
            scale = math.sqrt(q.size(-1))
        q = apply_rope(q, cos[:t], sin[:t])
        k = apply_rope(k, cos[:t], sin[:t])
        a = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
            .transpose(1, 2)
            .reshape(b, t, self.width)
        )
        return self.out(a)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(x, cos, sin)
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


@torch.compiler.disable
def fla_kda(q, k, v, log_decay, beta):
    """Call FLA on [B,T,H,D]; the surrounding block uses [B,H,T,D]."""
    from fla.ops.kda import chunk_kda

    if not q.is_cuda or q.dtype != torch.bfloat16:
        raise ValueError("FLA training requires BF16 CUDA inputs")
    q, k, v, g = (a.transpose(1, 2).contiguous() for a in (q, k, v, log_decay))
    strength = beta.squeeze(-1).transpose(1, 2).contiguous()
    out, _ = chunk_kda(q, k, v, g, strength, scale=q.size(-1) ** -0.5,
                       use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False,
                       safe_gate=True, initial_state=None, output_final_state=False)
    return out.transpose(1, 2)


class KDABlock(Block):
    """KDA with per-key forget gates and one shared delta strength per head."""

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        logits = self.kda_gates(h)
        forget, strength, output = logits.split([self.width, self.heads, self.width], dim=-1)
        log_decay = -0.5 * (forget.float().reshape(b, t, self.heads, -1).transpose(1, 2) - 2).sigmoid()
        beta = strength.float().transpose(1, 2).unsqueeze(-1).sigmoid()
        # KDA uses beta * k outer (v - k @ decayed_state), not the two
        # independently learned vector gates of the GDN-2 experiment.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtype = torch.bfloat16 if self.kda_bf16 and v.dtype == torch.bfloat16 else torch.float32
            q = F.normalize(F.silu(q.float()), dim=-1).to(dtype)
            k = F.normalize(F.silu(k.float()), dim=-1).to(dtype)
            if self.kda_kernel == "fla" and self.training:
                mixed = fla_kda(q, k, v.to(dtype), log_decay, beta.to(dtype))
            else:
                beta = beta.to(dtype).expand_as(k)
                mixed = gdn2_chunkwise(q, k, v.to(dtype), beta, beta, log_decay)
            mixed = F.rms_norm(mixed.float(), (mixed.size(-1),), eps=1e-5)
        mixed = mixed.transpose(1, 2).reshape(b, t, self.width).to(h.dtype) * output.sigmoid()
        x = x + self.out(mixed)
        return x + self.ff(self.n2(x))


class ByteTransformer(nn.Module):
    def __init__(
        self, context=1024, width=256, heads=4, layers=6, ppm_input=False, kv_taps=0, position_encoding="learned", mixer="attention",
        kda_bf16=False, kda_kernel="portable", loop_middle=False, ppmd_match: bool = False,
        block_attention_residuals: bool = False, attn_res_block_size: int = 2, qk_l2_mode: str = "none",
        ffn_width: int | None = None, loop_middle_pairs: bool = False,
    ):
        super().__init__()
        self.context = context
        self.width = width
        self.heads = heads
        self.layers = layers
        self.ppm_input = ppm_input
        self.ppmd_match = ppmd_match
        if ppm_input and ppmd_match:
            raise ValueError("Select one PPM feature encoding")
        self.kv_taps = kv_taps
        self.position_encoding = position_encoding
        self.mixer = mixer
        self.loop_middle = loop_middle
        self.block_attention_residuals = block_attention_residuals
        self.attn_res_block_size = attn_res_block_size
        if qk_l2_mode not in ("none", "inkling_clip", "unit"):
            raise ValueError("Unknown Q/K L2 mode")
        if qk_l2_mode != "none" and (mixer != "attention" or position_encoding != "rope"):
            raise ValueError("Q/K L2 modes require full attention with RoPE")
        if block_attention_residuals and (not loop_middle or attn_res_block_size < 1):
            raise ValueError("Block attention residuals require the shared RoPE loop and a positive block size")
        if mixer not in ("attention", "gdn2", "qkda"):
            raise ValueError("unknown mixer")
        if kda_bf16 and mixer != "qkda":
            raise ValueError("kda_bf16 requires the qkda mixer")
        if kda_kernel not in ("fla", "portable") or (kda_kernel == "fla" and not kda_bf16):
            raise ValueError("FLA requires the BF16 KDA mixer")
        if loop_middle_pairs and not loop_middle:
            raise ValueError("loop_middle_pairs requires a shared middle loop")
        if loop_middle:
            if layers < 3 or mixer != "attention" or position_encoding != "rope" or kv_taps or ppm_input:
                raise ValueError("loop_middle requires at least three plain quadratic RoPE layers")
            group_size = 2 if loop_middle_pairs else layers - 2
            visits = [0]
            for start in range(1, layers - 1, group_size):
                group = tuple(range(start, min(start + group_size, layers - 1)))
                visits.extend(group * 2)
            self.loop_order = (*visits, layers - 1)
        if mixer == "qkda" and (layers != 4 or ppm_input or kv_taps or position_encoding != "rope"):
            raise ValueError("qkda requires four layers, RoPE, and no PPM or K/V taps")
        if mixer == "gdn2" and (
            ppm_input or kv_taps or position_encoding != "rope"
        ):
            raise ValueError("gdn2 requires rope without ppm/kv taps")
        if position_encoding not in ("learned", "rope"):
            raise ValueError("position_encoding must be learned or rope")
        if position_encoding == "rope" and (width // heads) % 2:
            raise ValueError("rope requires even head dimension")
        self.emb = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        block_type = GDN2Block if mixer=="gdn2" else RotaryBlock if position_encoding == "rope" else LocalKVBlock if kv_taps else Block
        types = (RotaryBlock, KDABlock, RotaryBlock, KDABlock) if mixer == "qkda" else (block_type,) * layers
        self.blocks = nn.Sequential(*(cls(width, heads, ffn_width=ffn_width) for cls in types))
        self.norm = nn.LayerNorm(width)
        self.ppm_proj = nn.Linear(256, width, bias=False) if ppm_input else None
        if kv_taps:
            for block in self.blocks:
                block.k_mix = DynamicKVTaps(width, heads, kv_taps)
                block.v_mix = DynamicKVTaps(width, heads, kv_taps)
        if mixer == "gdn2":
            for block in self.blocks:
                block.gdn_gates = nn.Linear(width, 4 * width, bias=False)
        if mixer == "qkda":
            # Initialize gate matrices after shared parameters for a matched seed.
            for block in self.blocks:
                if isinstance(block, KDABlock):
                    block.kda_bf16 = kda_bf16
                    block.kda_kernel = kda_kernel
                    block.kda_gates = nn.Linear(width, 2 * width + heads, bias=False)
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

        if ppmd_match:
            self.ppmd_proj = nn.Linear(256, width, bias=False)
            self.ppmd_gate = nn.Linear(width, 1, bias=False)
            self.match_byte_emb = nn.Embedding(257, width)  # 256 marks a missing match.
            self.match_length_emb = nn.Embedding(16, width)
            # All four matrices start neutral and receive gradients directly.
            for module in (self.ppmd_proj, self.ppmd_gate, self.match_byte_emb, self.match_length_emb):
                nn.init.zeros_(module.weight)

        if qk_l2_mode != "none":
            for block in self.blocks:
                block.qk_l2_mode = qk_l2_mode
                if qk_l2_mode == "inkling_clip":
                    block.qk_query_scale = nn.Parameter(torch.ones(heads, width // heads))

        if block_attention_residuals:
            for i, block in enumerate(self.blocks):
                if i:
                    block.attn_res_qkv = BlockAttentionResidual(width, 3)
                block.attn_res_mlp = BlockAttentionResidual(width)
            self.final_attn_res = BlockAttentionResidual(width)

    def _loop_attn_res(self, h: torch.Tensor) -> torch.Tensor:
        completed: tuple[torch.Tensor, ...] = ()
        for visit, index in enumerate(self.loop_order):
            block = self.blocks[index]
            inputs = block.attn_res_qkv(completed, h) if visit else None
            update = block.attention(h, self.rope_cos, self.rope_sin, inputs)
            if visit % self.attn_res_block_size == 0:
                # At visit zero the feature-enriched embedding is the first completed source.
                completed = (*completed, F.rms_norm(h.float(), (self.width,), eps=1e-6))
                partial = update.float()
            else:
                partial = h + update
            mlp_input, = block.attn_res_mlp(completed, partial)
            h = partial + block.ff(block.n2(mlp_input))
        result, = self.final_attn_res(completed, h)
        return result

    def forward(
        self, x: torch.Tensor, ppm_q: torch.Tensor | None = None, *,
        ppmd_log_probs: torch.Tensor | None = None, match_byte: torch.Tensor | None = None,
        match_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Each side-feature row describes the target at the same output position."""
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.size(1), device=x.device))
        if self.ppm_input:
            if ppm_q is None:
                raise ValueError("ppm_q is required when ppm_input=True")
            f = ppm_q.float() / 8.0
            f = (f.mean(-1, keepdim=True) - f) / 8.0
            h = h + 0.05 * self.ppm_proj(f)
        if self.ppmd_match:
            if ppmd_log_probs is None or match_byte is None or match_length is None:
                raise ValueError("ppmd_match requires ppmd_log_probs, match_byte, and match_length")
            if (ppmd_log_probs.shape != (*x.shape, 256)
                    or match_byte.shape != x.shape or match_length.shape != x.shape):
                raise ValueError("PPMd and match features must align with the raw byte targets")
            # Work in raw byte order; shifting every log probability by a common
            # value leaves the prior distribution unchanged.
            centered = ppmd_log_probs - ppmd_log_probs.mean(dim=-1, keepdim=True)
            h = h + self.ppmd_proj(centered.to(h.dtype))
            h = h + self.match_byte_emb(match_byte) + self.match_length_emb(match_length)
        elif ppmd_log_probs is not None or match_byte is not None or match_length is not None:
            raise ValueError("Set ppmd_match=True to use PPMd and match features")
        if self.block_attention_residuals:
            h = self._loop_attn_res(h)
        elif self.loop_middle:
            for index in self.loop_order:
                h = self.blocks[index](h, self.rope_cos, self.rope_sin)
        elif self.position_encoding == "rope":
            for block in self.blocks:
                h = block(h, self.rope_cos, self.rope_sin)
        else:
            h = self.blocks(h)
        h = self.norm(h)
        logits = F.linear(h, self.emb.weight)
        if self.ppmd_match:
            logits = (logits + self.ppmd_gate(h) * centered).to(logits.dtype)
        return logits
