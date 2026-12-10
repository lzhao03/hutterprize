import math
from copy import deepcopy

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


class _FP16ResidualLayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.float16 and torch.is_autocast_enabled("cuda"):
            # CUDA LayerNorm accumulates half inputs in FP32. Bypass autocast's
            # FP32 output so the next projection can read the half activation.
            with torch.autocast("cuda", enabled=False):
                weight = self.weight.half() if self.weight is not None else None
                bias = self.bias.half() if self.bias is not None else None
                return F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)
        return super().forward(x)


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
            if partial.is_cuda and partial.dtype == torch.float16:
                # Keep the width-sized states separate so Inductor can fuse the
                # weighted sum without materializing a stack of FP32 activations.
                values = (*completed, current.to(partial.dtype))
                query = self.query.float()
                scores = torch.stack(
                    [(value.float().unsqueeze(-1) * query).sum(dim=-2) for value in values], dim=-1
                ) * partial.size(-1) ** -0.5
                probabilities = scores.softmax(dim=-1)
                mixed = sum(value.float().unsqueeze(-2) * probabilities[..., i, None]
                            for i, value in enumerate(values))
                return mixed.to(partial.dtype).unbind(dim=-2)
            values = torch.stack((*completed, current), dim=-2)
            scores = (values @ self.query.float()) * partial.size(-1) ** -0.5
            mixed = scores.transpose(-1, -2).softmax(-1) @ values
        return mixed.unbind(-2)


class InklingRelativePositionBias(nn.Module):
    """Each normalized query input mixes 16 learned profiles of backward distance."""

    rank = 16

    def __init__(self, width: int, heads: int, window: int) -> None:
        super().__init__()
        self.heads = heads
        self.extent = window or 1024
        self.log_scaling = not window
        self.project = nn.Linear(width, heads * self.rank, bias=False)
        self.gain = nn.Parameter(torch.ones(heads, self.rank))
        self.basis = nn.Parameter(torch.empty(self.rank, self.extent))
        nn.init.normal_(self.project.weight, std=0.02)
        nn.init.normal_(self.basis, std=0.02)

    def forward(self, query_input: torch.Tensor) -> torch.Tensor:
        length = query_input.size(1)
        position = torch.arange(length, device=query_input.device)
        coefficients = self.project(query_input).unflatten(-1, (self.heads, self.rank))
        scaled = coefficients.float() * self.gain.float()
        magnitude = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
        coefficients = (scaled * (8.0 / (magnitude + 1e-6)).clamp(max=1)).to(coefficients.dtype)
        if self.log_scaling and length > 8192:
            factor = 1.0 + 0.1 * ((position + 1).float() / 8192).clamp(min=1).log()
            coefficients = (coefficients.float() * factor[:, None, None]).to(coefficients.dtype)
        by_distance = (coefficients @ self.basis[:, :length]).transpose(1, 2)
        if self.extent < length:
            by_distance = F.pad(by_distance, (0, length - self.extent))
        distance = position[:, None] - position[None, :]
        # Each row is a permutation of its distances, including the masked future positions.
        index = distance.remainder(length).expand(*by_distance.shape[:2], -1, -1)
        return by_distance.gather(-1, index).masked_fill(distance < 0, 0)


class RotaryBlock(Block):
    qk_l2_mode = "none"
    value_rms_norm = False
    attention_window = 0

    def _causal_attention(self, q, k, v, scale):
        if 0 < self.attention_window < q.size(-2):
            position = torch.arange(q.size(-2), device=q.device)
            distance = position[:, None] - position[None, :]
            mask = (distance >= 0) & (distance < self.attention_window)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)

    def _relative_attention(self, q, k, v, bias, scale):
        position = torch.arange(q.size(-2), device=q.device)
        distance = position[:, None] - position[None, :]
        masked = distance < 0
        if self.attention_window:
            masked = masked | (distance >= self.attention_window)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.masked_fill(masked, -torch.inf), scale=scale)

    def _attention_with_sink(self, q, k, v, sink, scale, bias=None):
        position = torch.arange(q.size(-2), device=q.device)
        distance = position[:, None] - position[None, :]
        masked = distance < 0
        if self.attention_window:
            masked = masked | (distance >= self.attention_window)
        if scale is None:
            scale = q.size(-1) ** -0.5
        with torch.autocast(q.device.type, enabled=False):
            logits = (q.float() @ k.float().transpose(-1, -2)) * scale
            if bias is not None:
                logits = logits + bias.float()
            logits = logits.masked_fill(masked, -torch.inf)
            # The final logit participates in softmax and has zero value.
            weights = torch.cat((logits, sink.float().unsqueeze(-1)), dim=-1).softmax(-1)
            return (weights[..., :-1] @ v.float()).to(v.dtype)

    def _prepare_qk(self, q, k, cos, sin):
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
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return q, k, scale

    def _project_attention_output(self, attention: torch.Tensor, query_input: torch.Tensor) -> torch.Tensor:
        output = attention.transpose(1, 2).reshape_as(query_input)
        if hasattr(self, "attention_output_gate"):
            gate = self.attention_output_gate(query_input).float().sigmoid()
            output = (output.float() * gate).to(output.dtype)
        return self.out(output)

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
            h, key_input, value_input = (self.n1(source) for source in inputs)
            q, k, v = (
                F.linear(source, weight, bias).reshape(b, t, self.heads, -1).transpose(1, 2)
                for source, weight, bias in zip((h, key_input, value_input), self.qkv.weight.chunk(3),
                                                self.qkv.bias.chunk(3), strict=True)
            )
        relative = hasattr(self, "relative_position_bias")
        q, k, scale = self._prepare_qk(q, k, None if relative else cos[:t], None if relative else sin[:t])
        if self.value_rms_norm:
            v = F.rms_norm(v.float(), (v.size(-1),), eps=1e-6).to(v.dtype)
        bias = self.relative_position_bias(h) if relative else None
        if hasattr(self, "attention_sink"):
            sink = self.attention_sink(h).transpose(1, 2)
            a = self._attention_with_sink(q, k, v, sink, scale, bias)
        elif relative:
            a = self._relative_attention(q, k, v, bias, scale)
        else:
            a = self._causal_attention(q, k, v, scale)
        return self._project_attention_output(a, h)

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


class InklingLoopMessageGate(nn.Module):
    """Mix one branch input with its previous-pass message."""

    def __init__(self, width: int, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(2 * width, rank, bias=False)
        # Two independent rank-to-width projections in one GEMM.
        self.out = nn.Linear(rank, 2 * width, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, current: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        current, message = current.float(), message.float()
        shape = (current.size(-1),)
        gate_input = torch.cat((F.rms_norm(current, shape, eps=1e-6),
                                F.rms_norm(message, shape, eps=1e-6)), dim=-1)
        hidden = self.down(gate_input.to(self.down.weight.dtype))
        with torch.autocast(current.device.type, enabled=False):
            forget, receive = F.linear(hidden.float(), self.out.weight.float()).tanh().chunk(2, dim=-1)
            return (1 - forget) * current + receive * message


class ByteTransformer(nn.Module):
    def __init__(
        self, context=1024, width=256, heads=4, layers=6, ppm_input=False, kv_taps=0, position_encoding="learned", mixer="attention",
        kda_bf16=False, kda_kernel="portable", loop_middle=False, ppmd_match: bool = False,
        block_attention_residuals: bool = False, attn_res_block_size: int = 2, qk_l2_mode: str = "none",
        ffn_width: int | None = None, loop_middle_pairs: bool = False,
        fp16_residual: bool = False, attn_res_boundary_only: bool = False,
        bookend_loop: bool = False, bookend_window: int = 0, vocab_size: int = 256,
        attn_res_window_query: bool = False, value_rms_norm: bool = False,
        inkling_attention_sink: bool = False, inkling_loop_message_gates: bool = False, bookend_passes: int = 2,
        inkling_attention_output_gate: bool = False,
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
        if vocab_size < 1 or (vocab_size != 256 and (ppm_input or ppmd_match)):
            raise ValueError("A positive vocabulary is required, and PPM features require byte targets")
        self.kv_taps = kv_taps
        self.position_encoding = position_encoding
        relative_position = position_encoding == "inkling_relative"
        rotary_block = position_encoding == "rope" or relative_position
        self.mixer = mixer
        self.loop_middle = loop_middle
        self.fp16_residual = fp16_residual
        if fp16_residual and (not loop_middle or ppmd_match):
            raise ValueError("FP16 residual storage requires the byte-only RoPE loop")
        if attn_res_boundary_only and not block_attention_residuals:
            raise ValueError("Boundary-only reads require block attention residuals")
        if attn_res_window_query and (not block_attention_residuals or attn_res_boundary_only):
            raise ValueError("A shared windowed query requires per-sublayer depth reads")
        self.block_attention_residuals = block_attention_residuals
        self.attn_res_boundary_only = attn_res_boundary_only
        self.attn_res_block_size = attn_res_block_size
        self.inkling_loop_message_gates = inkling_loop_message_gates
        if inkling_loop_message_gates and (
            not bookend_loop or bookend_passes < 2 or not block_attention_residuals
            or attn_res_boundary_only or attn_res_block_size != 2
        ):
            raise ValueError("Inkling loop messages require repeated bookend passes with per-sublayer two-visit residual blocks")
        if qk_l2_mode not in ("none", "inkling_clip", "unit"):
            raise ValueError("Unknown Q/K L2 mode")
        if qk_l2_mode != "none" and (mixer != "attention" or not rotary_block):
            raise ValueError("Q/K L2 modes require RoPE or Inkling relative attention")
        if value_rms_norm and (mixer != "attention" or not rotary_block):
            raise ValueError("Value RMS normalization requires RoPE or Inkling relative attention")
        if inkling_attention_sink and (mixer != "attention" or not rotary_block):
            raise ValueError("Inkling attention sinks require RoPE or Inkling relative attention")
        if inkling_attention_output_gate and (mixer != "attention" or not rotary_block):
            raise ValueError("Inkling attention output gates require RoPE or Inkling relative attention")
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
        if bookend_loop and (not loop_middle or layers not in (4, 5) or loop_middle_pairs):
            raise ValueError("The bookend loop requires four or five stored blocks and its own visit order")
        untied_bookend = bookend_loop and layers == 5
        if bookend_passes < 1 or (bookend_passes != 2 and not bookend_loop):
            raise ValueError("A custom pass count requires a bookend loop and at least one pass")
        if bookend_window < 0 or (bookend_window and not bookend_loop):
            raise ValueError("A nonzero bookend window requires the bookend loop")
        if loop_middle:
            if layers < 3 or mixer != "attention" or not rotary_block or kv_taps or ppm_input:
                raise ValueError("loop_middle requires at least three quadratic attention layers with relative positions")
            if bookend_loop:
                final_index = 4 if untied_bookend else 0
                self.loop_order = (0, 3, *((1, 2) * bookend_passes), final_index)
            else:
                group_size = 2 if loop_middle_pairs else layers - 2
                visits = [0]
                for start in range(1, layers - 1, group_size):
                    group = tuple(range(start, min(start + group_size, layers - 1)))
                    visits.extend(group * 2)
                self.loop_order = (*visits, layers - 1)
        self.loop_message_starts = range(4, len(self.loop_order) - 1, 2) if inkling_loop_message_gates else ()
        if mixer == "qkda" and (layers != 4 or ppm_input or kv_taps or position_encoding != "rope"):
            raise ValueError("qkda requires four layers, RoPE, and no PPM or K/V taps")
        if mixer == "gdn2" and (
            ppm_input or kv_taps or position_encoding != "rope"
        ):
            raise ValueError("gdn2 requires rope without ppm/kv taps")
        if position_encoding not in ("learned", "rope", "inkling_relative"):
            raise ValueError("position_encoding must be learned, rope, or inkling_relative")
        if position_encoding == "rope" and (width // heads) % 2:
            raise ValueError("rope requires even head dimension")
        self.emb = nn.Embedding(vocab_size, width)
        self.pos = nn.Embedding(context, width)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        block_type = GDN2Block if mixer=="gdn2" else RotaryBlock if rotary_block else LocalKVBlock if kv_taps else Block
        core_layers = 4 if untied_bookend else layers
        types = (RotaryBlock, KDABlock, RotaryBlock, KDABlock) if mixer == "qkda" else (block_type,) * core_layers
        self.blocks = nn.Sequential(*(cls(width, heads, ffn_width=ffn_width) for cls in types))
        if untied_bookend:
            self.blocks.append(deepcopy(self.blocks[0]))
        if bookend_window:
            self.blocks[self.loop_order[1]].attention_window = bookend_window
        if fp16_residual:
            for block in self.blocks:
                block.n1 = _FP16ResidualLayerNorm(width)
                block.n2 = _FP16ResidualLayerNorm(width)
        self.norm = _FP16ResidualLayerNorm(width) if fp16_residual else nn.LayerNorm(width)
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
        elif relative_position:
            self.rope_cos = self.rope_sin = self.pos = None
            # Keep initialization of the shared model and of the subsequent MoE routers matched.
            with torch.random.fork_rng(devices=[]):
                for block in self.blocks:
                    block.relative_position_bias = InklingRelativePositionBias(width, heads, block.attention_window)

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
        if value_rms_norm:
            for block in self.blocks:
                block.value_rms_norm = True

        if block_attention_residuals:
            if attn_res_boundary_only:
                for index in dict.fromkeys(self.loop_order[attn_res_block_size::attn_res_block_size]):
                    self.blocks[index].attn_res_boundary = BlockAttentionResidual(width)
            else:
                for i, block in enumerate(self.blocks):
                    if i in self.loop_order[1:]:
                        queries = 1 if attn_res_window_query and block.attention_window else 3
                        block.attn_res_qkv = BlockAttentionResidual(width, queries)
                    block.attn_res_mlp = BlockAttentionResidual(width)
            self.final_attn_res = BlockAttentionResidual(width)

        if inkling_attention_sink or inkling_attention_output_gate:
            # Keep all shared weights and subsequent expert initialization matched by seed.
            with torch.random.fork_rng(devices=[]):
                for block in self.blocks:
                    if inkling_attention_sink:
                        block.attention_sink = nn.Linear(width, heads, bias=False)
                        nn.init.zeros_(block.attention_sink.weight)
                    if inkling_attention_output_gate:
                        block.attention_output_gate = nn.Linear(width, width, bias=False)
                        nn.init.zeros_(block.attention_output_gate.weight)

        if inkling_loop_message_gates:
            with torch.random.fork_rng(devices=[]):
                for index in self.loop_order[2:4]:
                    self.blocks[index].loop_message_gates = nn.ModuleList(
                        InklingLoopMessageGate(width) for _ in range(4)
                    )

    def _loop_boundary_attn_res(self, h: torch.Tensor) -> torch.Tensor:
        completed: tuple[torch.Tensor, ...] = ()
        for visit, index in enumerate(self.loop_order):
            block = self.blocks[index]
            if visit % self.attn_res_block_size:
                h = block(h, self.rope_cos, self.rope_sin)
                continue

            # Close the previous residual block and start a fresh partial
            # residual. The embedding is the first completed source.
            incoming = h
            if visit:
                h, = block.attn_res_boundary(completed, incoming)
            completed = (*completed, F.rms_norm(incoming.float(), (self.width,), eps=1e-6).to(incoming.dtype))
            partial = block.attention(h, self.rope_cos, self.rope_sin)
            h = partial + block.ff(block.n2(partial))
        result, = self.final_attn_res(completed, h)
        return result

    def _loop_attn_res(self, h: torch.Tensor) -> torch.Tensor:
        completed: tuple[torch.Tensor, ...] = ()
        message = None
        for visit, index in enumerate(self.loop_order):
            if self.inkling_loop_message_gates:
                if visit == 2:
                    loop_entry = completed, h
                elif visit in self.loop_message_starts:
                    # The two-visit pass has no interior boundary. Attention over
                    # its sole message source returns the normalized final state.
                    message = F.rms_norm(h.float(), (self.width,), eps=1e-6)
                    completed, h = loop_entry
                elif visit == len(self.loop_order) - 1:
                    message = None
            block = self.blocks[index]
            inputs = block.attn_res_qkv(completed, h) if visit else None
            if message is not None:
                *attention_gates, mlp_gate = block.loop_message_gates
                inputs = tuple(gate(current, message) for gate, current in
                               zip(attention_gates, inputs, strict=True))
            if inputs is not None and len(inputs) == 1:
                h_for_attention, = inputs
                inputs = None
            else:
                h_for_attention = h
            update = block.attention(h_for_attention, self.rope_cos, self.rope_sin, inputs)
            if visit % self.attn_res_block_size == 0:
                # At visit zero the feature-enriched embedding is the first completed source.
                storage_dtype = h.dtype if self.fp16_residual else torch.float32
                completed = (*completed, F.rms_norm(h.float(), (self.width,), eps=1e-6).to(storage_dtype))
                partial = update.to(storage_dtype)
            else:
                partial = h + update
            mlp_input, = block.attn_res_mlp(completed, partial)
            if message is not None:
                mlp_input = mlp_gate(mlp_input, message)
            h = partial + block.ff(block.n2(mlp_input))
        result, = self.final_attn_res(completed, h)
        return result

    def forward(
        self, x: torch.Tensor, ppm_q: torch.Tensor | None = None, *,
        ppmd_log_probs: torch.Tensor | None = None, match_byte: torch.Tensor | None = None,
        match_length: torch.Tensor | None = None, return_hidden: bool = False,
    ) -> torch.Tensor:
        """Each side-feature row describes the target at the same output position."""
        h = self.emb(x)
        if (
            self.fp16_residual and self.training and h.is_cuda
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        ):
            h = h.half()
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
        if self.attn_res_boundary_only:
            h = self._loop_boundary_attn_res(h)
        elif self.block_attention_residuals:
            h = self._loop_attn_res(h)
        elif self.loop_middle:
            for index in self.loop_order:
                h = self.blocks[index](h, self.rope_cos, self.rope_sin)
        elif self.position_encoding in ("rope", "inkling_relative"):
            for block in self.blocks:
                h = block(h, self.rope_cos, self.rope_sin)
        else:
            h = self.blocks(h)
        h = self.norm(h)
        if return_hidden:
            return h
        logits = F.linear(h, self.emb.weight)
        if self.ppmd_match:
            logits = (logits + self.ppmd_gate(h) * centered).to(logits.dtype)
        return logits
