"""PyTorch wrapper, JIT loader, and reference verifier for the L40S megakernel."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiments.byte_transformer.model import ByteTransformer

APP_BLOCK_ORDER: tuple[int, ...] = (0, 1, 2, 1, 2, 3)
CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CUDA_SOURCES = (
    CSRC_DIR / "binding.cpp",
    CSRC_DIR / "megakernel.cu",
)
CUDA_HEADERS = (
    CSRC_DIR / "megakernel_types.h",
    CSRC_DIR / "common.cuh",
    CSRC_DIR / "cutlass_queue_dx.cuh",
    CSRC_DIR / "cutlass_wide_dw.cuh",
    CSRC_DIR / "cutlass_wide_dz.cuh",
    CSRC_DIR / "fused_gelu_dw.cuh",
    CSRC_DIR / "fused_dx_norm.cuh",
    CSRC_DIR / "byte_qkv.cuh",
    CSRC_DIR / "gemm_stages.cuh",
    CSRC_DIR / "mlp_stages.cuh",
    CSRC_DIR / "chained_mlp_stages.cuh",
    CSRC_DIR / "mlp_grad_stages.cuh",
    CSRC_DIR / "mlp_owner_stages.cuh",
    CSRC_DIR / "mlp_ready_dw_stages.cuh",
    CSRC_DIR / "stagger_stages.cuh",
    CSRC_DIR / "flash_attn_stages.cuh",
)


def validate_model(model: ByteTransformer) -> None:
    """Ensure `model` matches the exact 3.23M looped RoPE architecture."""
    if not isinstance(model, ByteTransformer):
        raise TypeError(f"Expected ByteTransformer, got {type(model).__name__}")
    if (
        model.width != 256
        or model.heads != 4
        or model.layers != 4
        or model.context > 1024
        or model.position_encoding != "rope"
        or model.mixer != "attention"
        or not model.loop_middle
        or model.ppm_input
        or model.kv_taps != 0
    ):
        raise ValueError(
            "L40S megakernel requires ByteTransformer(context<=1024, width=256, heads=4, "
            "layers=4, position_encoding='rope', mixer='attention', loop_middle=True, "
            "ppm_input=False, kv_taps=0)"
        )
    if len(model.blocks) != 4:
        raise ValueError(f"Expected 4 physical blocks, found {len(model.blocks)}")
    if model.emb.weight.shape != (256, 256) or model.emb.weight.dtype != torch.float32:
        raise ValueError("Expected FP32 emb.weight of shape (256, 256)")
    if not model.emb.weight.requires_grad:
        raise ValueError("L40S megakernel requires all 17 2D weight matrices to be trainable")
    if model.norm.eps != 1e-5 or model.norm.weight.dtype != torch.float32:
        raise ValueError("Expected FP32 final LayerNorm with eps=1e-5")
    for idx, block in enumerate(model.blocks):
        up, gelu, down = block.ff
        if (
            block.n1.eps != 1e-5
            or block.n2.eps != 1e-5
            or block.qkv.weight.shape != (768, 256)
            or block.out.weight.shape != (256, 256)
            or up.weight.shape != (1024, 256)
            or down.weight.shape != (256, 1024)
            or gelu.approximate != "none"
        ):
            raise ValueError(f"Block {idx} does not match width-256 exact-GELU RotaryBlock")
        if any(not t.requires_grad for t in (block.qkv.weight, block.out.weight, up.weight, down.weight)):
            raise ValueError("L40S megakernel requires all 17 2D weight matrices to be trainable")
        if any(
            t.requires_grad
            for t in (
                block.n1.weight, block.n1.bias, block.qkv.bias, block.out.bias,
                block.n2.weight, block.n2.bias, up.bias, down.bias,
            )
        ):
            raise ValueError(
                "L40S megakernel computes gradients for the 17 2D matrices only (matrix-only ANVIL II); "
                "freeze 1D LayerNorm and bias parameters first."
            )
    if model.norm.weight.requires_grad or model.norm.bias.requires_grad:
        raise ValueError("Freeze final norm.weight and norm.bias for matrix-only megakernel training.")


def choose_wave_size(batch_size: int, wave_size: int | None = None) -> int:
    """Choose a wave size W dividing batch_size B (default <= 4)."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if wave_size is not None:
        if wave_size <= 0 or wave_size > batch_size or batch_size % wave_size != 0:
            raise ValueError(f"wave_size={wave_size} must be a positive divisor of batch_size={batch_size}")
        return int(wave_size)
    for candidate in (4, 2, 1):
        if batch_size % candidate == 0:
            return candidate
    raise AssertionError("unreachable: 1 divides every positive batch size")


def extract_model_tensors(
    model: ByteTransformer,
) -> tuple[Tensor, Tensor, Tensor, list[Tensor], list[Tensor], list[nn.Parameter]]:
    """Extract parameters in the exact layout expected by `binding.cpp`.

    Returns:
      emb_w, norm_w, norm_b, block_weights_2d (16), block_params_1d (32), trainable_2d (17)
    """
    validate_model(model)
    block_weights_2d: list[Tensor] = []
    block_params_1d: list[Tensor] = []
    trainable_2d: list[nn.Parameter] = [model.emb.weight]

    for block in model.blocks:
        up, _, down = block.ff
        w_list = [block.qkv.weight, block.out.weight, up.weight, down.weight]
        p1d_list = [
            block.n1.weight,
            block.n1.bias,
            block.qkv.bias,
            block.out.bias,
            block.n2.weight,
            block.n2.bias,
            up.bias,
            down.bias,
        ]
        block_weights_2d.extend(w_list)
        block_params_1d.extend(p1d_list)
        trainable_2d.extend(w_list)

    return (
        model.emb.weight,
        model.norm.weight,
        model.norm.bias,
        block_weights_2d,
        block_params_1d,
        trainable_2d,
    )


@lru_cache(maxsize=1)
def load_extension(verbose: bool = False, build_directory: str | None = None) -> Any:
    """JIT-compile and load the SM89 L40S persistent megakernel PyTorch extension."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compile and run the L40S megakernel")
    return _build_sm89_extension(verbose, build_directory)


def _build_sm89_extension(
    verbose: bool = False, build_directory: str | None = None, *, cutlass_include: Path | None = None
) -> Any:
    """Build for the L40S using nvcc, including on a host without a GPU."""
    missing = [str(p) for p in (*CUDA_SOURCES, *CUDA_HEADERS) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing megakernel source files: {missing}")

    from torch.utils.cpp_extension import load

    extra_cuda_cflags = [
        "-O3",
        "--std=c++17",
        "-arch=sm_89",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-Xptxas=-v",
    ]
    extra_cflags = ["-O3", "-std=c++20"]
    include_paths = [str(CSRC_DIR)]
    if cutlass_include is None and (configured := os.environ.get("HUTTER_CUTLASS_INCLUDE")):
        cutlass_include = Path(configured)
    if cutlass_include is not None:
        if not (cutlass_include / "cutlass" / "cutlass.h").is_file():
            raise FileNotFoundError(f"Missing CUTLASS headers in {cutlass_include}")
        include_paths.append(str(cutlass_include.resolve()))
        extra_cuda_cflags.append("-DHUTTER_L40S_CUTLASS=1")
        extra_cflags.append("-DHUTTER_L40S_CUTLASS=1")
    return load(
        name="hutter_l40s_megakernel",
        sources=[str(p) for p in CUDA_SOURCES],
        extra_include_paths=include_paths,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=build_directory,
        verbose=verbose,
    )


class LoopedRoPEL40SFunction(torch.autograd.Function):
    """Autograd bridge executing forward + CE loss + backward in one persistent L40S megakernel."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        y: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        norm_w: Tensor,
        norm_b: Tensor,
        block_params_1d: tuple[Tensor, ...],
        wave_size: int,
        return_logits: bool,
        *trainable_weights: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if len(trainable_weights) != 17:
            raise ValueError(f"Expected 17 trainable weight matrices, got {len(trainable_weights)}")
        ext = load_extension()
        emb_w = trainable_weights[0]
        block_weights_2d = list(trainable_weights[1:])
        seq_len = x.size(1)
        loss, logits_opt, grads = ext.forward_backward(
            x.contiguous(),
            y.contiguous(),
            rope_cos[:seq_len].contiguous(),
            rope_sin[:seq_len].contiguous(),
            emb_w.contiguous(),
            norm_w.contiguous(),
            norm_b.contiguous(),
            [w.contiguous() for w in block_weights_2d],
            [p.contiguous() for p in block_params_1d],
            int(wave_size),
            bool(return_logits),
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*grads)
        logits = logits_opt if logits_opt is not None else x.new_empty((0,), dtype=torch.bfloat16)
        ctx.mark_non_differentiable(logits)
        return loss, logits

    @staticmethod
    def backward(ctx: Any, grad_loss: Tensor | None, grad_logits: Tensor | None) -> tuple[Tensor | None, ...]:
        grads = list(ctx.saved_tensors)
        if grad_loss is None:
            return (None,) * (9 + len(grads))
        if grad_logits is not None and grad_logits.numel() > 0:
            raise NotImplementedError("Megakernel autograd differentiates the fused CE loss, not raw logits")
        scaled = torch._foreach_mul(grads, grad_loss)
        return (None,) * 9 + tuple(scaled)


def megakernel_loss_and_grads(
    model: ByteTransformer,
    x: Tensor,
    y: Tensor,
    *,
    wave_size: int | None = None,
    return_logits: bool = False,
    accumulate_grads: bool = False,
    execution: str = "persistent",
) -> tuple[Tensor, Tensor | None]:
    """Run forward + CE loss + backward with the selected megakernel execution mode and populate `p.grad`.

    Avoids autograd graph overhead and grad_loss rescaling kernels during the hot training loop.
    """
    emb_w, norm_w, norm_b, block_weights_2d, block_params_1d, trainable_2d = extract_model_tensors(model)
    w_size = choose_wave_size(x.size(0), wave_size)
    seq_len = x.size(1)
    execution_methods = {
        "persistent": "forward_backward",
        "staged": "forward_backward_staged",
        "staged_owner": "forward_backward_staged_owner",
        "staged_combined": "forward_backward_staged_combined",
        "persistent_combined": "forward_backward_persistent_combined",
        "staged_split": "forward_backward_staged_split",
        "persistent_split": "forward_backward_persistent_split",
        "staged_paired": "forward_backward_staged_paired",
        "staged_paired_ring2": "forward_backward_staged_paired_ring2",
        "staged_paired_ring2_lnqkv": "forward_backward_staged_paired_ring2_lnqkv",
        "staged_paired_ring2_lnqkv_reuse": "forward_backward_staged_paired_ring2_lnqkv_reuse",
        "staged_loop_stagger_separate": "forward_backward_staged_loop_stagger_separate",
        "staged_loop_stagger_shared": "forward_backward_staged_loop_stagger_shared",
        "staged_loop_same_visit_shared": "forward_backward_staged_loop_same_visit_shared",
        "staged_loop_all_visits_shared": "forward_backward_staged_loop_all_visits_shared",
        "staged_loop_all_visits_dx64": "forward_backward_staged_loop_all_visits_dx64",
        "staged_loop_all_visits_dx128": "forward_backward_staged_loop_all_visits_dx128",
        "staged_loop_wide_qkv": "forward_backward_staged_loop_wide_qkv",
        "staged_loop_wide_forward": "forward_backward_staged_loop_wide_forward",
        "staged_loop_wide_dw": "forward_backward_staged_loop_wide_dw",
        "staged_loop_wide_qkv_forward": "forward_backward_staged_loop_wide_qkv_forward",
        "staged_loop_wide_all": "forward_backward_staged_loop_wide_all",
        "staged_loop_wide_qkv_out": "forward_backward_staged_loop_wide_qkv_out",
        "staged_loop_wide_qkv_dw_dz": "forward_backward_staged_loop_wide_qkv_dw_dz",
        "staged_loop_wide_qkv_out_dw_dz": "forward_backward_staged_loop_wide_qkv_out_dw_dz",
        "staged_loop_onchip_mlp32": "forward_backward_staged_loop_onchip_mlp32",
        "staged_loop_onchip_mlp64": "forward_backward_staged_loop_onchip_mlp64",
        "staged_loop_onchip_mlp128": "forward_backward_staged_loop_onchip_mlp128",
        "staged_loop_onchip_mlp128_full_sectors": "forward_backward_staged_loop_onchip_mlp128_full_sectors",
        "staged_loop_dense_full_sectors": "forward_backward_staged_loop_dense_full_sectors",
        "staged_loop_attention_full_sectors": "forward_backward_staged_loop_attention_full_sectors",
        "staged_loop_packed_norm_rope": "forward_backward_staged_loop_packed_norm_rope",
        "staged_loop_fused_dx_norm": "forward_backward_staged_loop_fused_dx_norm",
        "staged_loop_byte_qkv": "forward_backward_staged_loop_byte_qkv",
        "staged_loop_byte_qkv_one_launch": "forward_backward_staged_loop_byte_qkv_one_launch",
        "staged_loop_ln2_mlp": "forward_backward_staged_loop_ln2_mlp",
        "staged_loop_gelu_dw": "forward_backward_staged_loop_gelu_dw",
        "staged_loop_kv_prefetch": "forward_backward_staged_loop_kv_prefetch",
        "staged_loop_all_visits_queue64": "forward_backward_staged_loop_all_visits_queue64",
        "staged_loop_all_visits_queue64_cutlass": "forward_backward_staged_loop_all_visits_queue64_cutlass",
        "staged_paired_panel_dx": "forward_backward_staged_paired_panel_dx",
        "staged_paired_dw_ready": "forward_backward_staged_paired_dw_ready",
        "staged_paired_dw_late": "forward_backward_staged_paired_dw_late",
        "staged_paired_panel_split": "forward_backward_staged_paired_panel_split",
        "staged_paired_ready64": "forward_backward_staged_paired_ready64",
        "staged_paired_late64": "forward_backward_staged_paired_late64",
        "staged_paired_queue64": "forward_backward_staged_paired_queue64",
        "staged_paired_queue64_late": "forward_backward_staged_paired_queue64_late",
        "staged_paired_ring3": "forward_backward_staged_paired_ring3",
        "staged_paired_ring4": "forward_backward_staged_paired_ring4",
        "staged_paired_warp2": "forward_backward_staged_paired_warp2",
        "staged_paired_warp3": "forward_backward_staged_paired_warp3",
        "staged_paired_park2": "forward_backward_staged_paired_park2",
        "staged_paired_warp2_occ2": "forward_backward_staged_paired_warp2_occ2",
        "staged_paired_warp2_three": "forward_backward_staged_paired_warp2_three",
        "staged_paired_park2_three": "forward_backward_staged_paired_park2_three",
        "persistent_paired": "forward_backward_persistent_paired",
        "staged_retiled": "forward_backward_staged_retiled",
        "persistent_retiled": "forward_backward_persistent_retiled",
    }
    method_name = execution_methods.get(execution)
    if method_name is None:
        valid = "', '".join(execution_methods)
        raise ValueError(f"execution must be one of '{valid}', got {execution!r}")
    ext = load_extension()
    forward_backward = getattr(ext, method_name)
    loss, logits_opt, grads = forward_backward(
        x.contiguous(),
        y.contiguous(),
        model.rope_cos[:seq_len].contiguous(),
        model.rope_sin[:seq_len].contiguous(),
        emb_w.contiguous(),
        norm_w.contiguous(),
        norm_b.contiguous(),
        [w.contiguous() for w in block_weights_2d],
        [p.contiguous() for p in block_params_1d],
        w_size,
        bool(return_logits),
    )
    for param, grad in zip(trainable_2d, grads, strict=True):
        if accumulate_grads and param.grad is not None:
            param.grad.add_(grad)
        else:
            param.grad = grad
    return loss, logits_opt


class LoopedRoPEL40SModule(nn.Module):
    """Drop-in training wrapper around `ByteTransformer` backed by the L40S persistent megakernel."""

    def __init__(self, model: ByteTransformer, wave_size: int | None = None) -> None:
        super().__init__()
        validate_model(model)
        self.model = model
        self.wave_size = wave_size

    def forward_loss(
        self, x: Tensor, y: Tensor, *, return_logits: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """Autograd-compatible fused forward + CE loss + backward."""
        emb_w, norm_w, norm_b, block_weights_2d, block_params_1d, trainable_2d = extract_model_tensors(
            self.model
        )
        w_size = choose_wave_size(x.size(0), self.wave_size)
        loss, logits = LoopedRoPEL40SFunction.apply(
            x,
            y,
            self.model.rope_cos,
            self.model.rope_sin,
            norm_w,
            norm_b,
            tuple(block_params_1d),
            w_size,
            return_logits,
            *trainable_2d,
        )
        return loss, (logits if return_logits else None)

    def loss_and_grads(
        self,
        x: Tensor,
        y: Tensor,
        *,
        return_logits: bool = False,
        accumulate_grads: bool = False,
        execution: str = "persistent",
    ) -> tuple[Tensor, Tensor | None]:
        """Direct megakernel training step (populates `p.grad` directly)."""
        return megakernel_loss_and_grads(
            self.model,
            x,
            y,
            wave_size=self.wave_size,
            return_logits=return_logits,
            accumulate_grads=accumulate_grads,
            execution=execution,
        )


def enable_l40s_megakernel(model: ByteTransformer, wave_size: int | None = None) -> LoopedRoPEL40SModule:
    """Wrap a validated 3.23M looped RoPE `ByteTransformer` with the L40S persistent megakernel."""
    return LoopedRoPEL40SModule(model, wave_size=wave_size)


# -----------------------------------------------------------------------------
# Pure-PyTorch mathematical mirror of the wave-decomposed megakernel
# (runs on CPU, MPS, or CUDA for local algorithmic verification).
# -----------------------------------------------------------------------------

def _round_bf16(t: Tensor, enabled: bool) -> Tensor:
    return t.to(torch.bfloat16).float() if enabled else t


def _layernorm_fwd_ref(x: Tensor, w: Tensor, b: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor, Tensor]:
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).square().mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y = ((x - mean) * rstd) * w + b
    return y, mean, rstd


def _layernorm_bwd_ref(
    dy: Tensor, x: Tensor, mean: Tensor, rstd: Tensor, w: Tensor, bf16_rounding: bool = False
) -> Tensor:
    dy = _round_bf16(dy, bf16_rounding)
    xhat = (x - mean) * rstd
    g = dy * w
    mean_g = g.mean(dim=-1, keepdim=True)
    mean_gx = (g * xhat).mean(dim=-1, keepdim=True)
    return rstd * (g - mean_g - xhat * mean_gx)


def _apply_rope_ref(
    x: Tensor, cos: Tensor, sin: Tensor, inverse: bool = False, bf16_rounding: bool = False
) -> Tensor:
    x = _round_bf16(x, bf16_rounding)
    even = x[..., 0::2]
    odd = x[..., 1::2]
    if inverse:
        re = _round_bf16(even * cos, bf16_rounding) + _round_bf16(odd * sin, bf16_rounding)
        ro = _round_bf16(odd * cos, bf16_rounding) - _round_bf16(even * sin, bf16_rounding)
    else:
        re = _round_bf16(even * cos, bf16_rounding) - _round_bf16(odd * sin, bf16_rounding)
        ro = _round_bf16(even * sin, bf16_rounding) + _round_bf16(odd * cos, bf16_rounding)
    return _round_bf16(torch.stack((re, ro), dim=-1).flatten(-2), bf16_rounding)


def _linear_ref(x: Tensor, weight: Tensor, bias: Tensor, bf16_rounding: bool) -> Tensor:
    bias_in = _round_bf16(bias.float(), bf16_rounding)
    return _round_bf16(F.linear(x, weight, bias_in), bf16_rounding)


@torch.no_grad()
def reference_wave_forward_backward(
    model: ByteTransformer,
    x: Tensor,
    y: Tensor,
    *,
    wave_size: int | None = None,
    bf16_rounding: bool = True,
) -> tuple[Tensor, Tensor, list[Tensor]]:
    """Pure-PyTorch mathematical mirror of the wave-scheduled megakernel equations.

    Mirrors the explicit BF16 rounding boundaries, recomputation, FlashAttention
    backward equations, fused GELU derivative, tied embedding accumulation and
    shared middle block `[0, 1, 2, 1, 2, 3]` gradient accumulation. This unstaged
    reference is not bit-identical to the flash kernel because online tile order,
    atomic FP32 dW accumulation and GEMM reduction order differ.
    """
    emb_w, norm_w, norm_b, block_weights_2d, block_params_1d, trainable_2d = extract_model_tensors(model)
    B, T = x.shape
    W = choose_wave_size(B, wave_size)
    num_waves = B // W

    cos = _round_bf16(model.rope_cos[:T].float(), bf16_rounding)
    sin = _round_bf16(model.rope_sin[:T].float(), bf16_rounding)

    # Preamble: BF16 weights + zero FP32 dW + exact valid target count across full batch.
    emb_bf = _round_bf16(emb_w.float(), bf16_rounding)
    w_bf = [_round_bf16(w.float(), bf16_rounding) for w in block_weights_2d]
    grads = [torch.zeros_like(p, dtype=torch.float32) for p in trainable_2d]

    valid_mask_all = y != -100
    valid_count = int(valid_mask_all.sum().item())
    inv_valid = (1.0 / valid_count) if valid_count > 0 else 0.0

    loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)
    logits_all = torch.empty((B, T, 256), device=x.device, dtype=torch.float32)
    causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)

    for wave in range(num_waves):
        s0, s1 = wave * W, (wave + 1) * W
        xw = x[s0:s1]  # [W, T]
        yw = y[s0:s1]  # [W, T]

        # [F0] Embedding lookup (FP32)
        h = emb_w[xw].float()  # [W, T, 256]

        x_in_saved: list[Tensor] = []
        x_mid_saved: list[Tensor] = []
        attn_o_saved: list[Tensor] = []
        lse_saved: list[Tensor] = []
        ln1_stats: list[tuple[Tensor, Tensor]] = []
        ln2_stats: list[tuple[Tensor, Tensor]] = []

        # [F1..F4] Six looped block applications
        for app in range(6):
            phys = APP_BLOCK_ORDER[app]
            w_qkv, w_out, w_up, w_dn = w_bf[phys * 4 : phys * 4 + 4]
            n1_w, n1_b, qkv_b, out_b, n2_w, n2_b, up_b, dn_b = block_params_1d[phys * 8 : phys * 8 + 8]

            x_in_saved.append(h)
            h_n1, m1, r1 = _layernorm_fwd_ref(h, n1_w, n1_b)
            ln1_stats.append((m1, r1))
            h_n1_bf = _round_bf16(h_n1, bf16_rounding)

            qkv = _linear_ref(h_n1_bf, w_qkv, qkv_b, bf16_rounding)
            q, k, v = qkv.reshape(W, T, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind(0)
            q = _round_bf16(_apply_rope_ref(q, cos, sin, inverse=False, bf16_rounding=bf16_rounding), bf16_rounding)
            k = _round_bf16(_apply_rope_ref(k, cos, sin, inverse=False, bf16_rounding=bf16_rounding), bf16_rounding)

            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(64.0))
            scores = scores.masked_fill(causal_mask, float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)  # [W, 4, T]
            probs = _round_bf16(torch.exp(scores - lse.unsqueeze(-1)), bf16_rounding)
            attn_o = _round_bf16(torch.matmul(probs, v).transpose(1, 2).reshape(W, T, 256), bf16_rounding)
            attn_o_saved.append(attn_o)
            lse_saved.append(lse)

            out_proj = _linear_ref(attn_o, w_out, out_b, bf16_rounding)
            x_mid = h + out_proj
            x_mid_saved.append(x_mid)

            h_n2, m2, r2 = _layernorm_fwd_ref(x_mid, n2_w, n2_b)
            ln2_stats.append((m2, r2))
            h_n2_bf = _round_bf16(h_n2, bf16_rounding)

            pre = _linear_ref(h_n2_bf, w_up, up_b, bf16_rounding)
            act = _round_bf16(F.gelu(pre, approximate="none"), bf16_rounding)
            mlp_out = _linear_ref(act, w_dn, dn_b, bf16_rounding)
            h = x_mid + mlp_out

        # [F_head] Final LN + Tied LM Head + Exact CE + dLogits
        h_final = h
        h_nf, mf, rf = _layernorm_fwd_ref(h_final, norm_w, norm_b)
        h_nf_bf = _round_bf16(h_nf, bf16_rounding)
        logits = _round_bf16(F.linear(h_nf_bf, emb_bf), bf16_rounding)
        logits_all[s0:s1] = logits

        lse_lm = torch.logsumexp(logits, dim=-1, keepdim=True)
        probs_lm = torch.exp(logits - lse_lm)
        valid_w = yw != -100
        safe_y = yw.clamp(min=0)
        nll = lse_lm.squeeze(-1) - logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        loss_sum = loss_sum + (nll * valid_w.float()).sum()

        one_hot = F.one_hot(safe_y, num_classes=256).float()
        dlogits = (probs_lm - one_hot) * valid_w.unsqueeze(-1).float() * inv_valid
        dlogits_bf = _round_bf16(dlogits, bf16_rounding)

        # [B_head]
        d_h_nf = torch.matmul(dlogits_bf, emb_bf)
        grads[0].add_(dlogits_bf.reshape(-1, 256).T @ h_nf_bf.reshape(-1, 256))
        dh = _layernorm_bwd_ref(d_h_nf, h_final, mf, rf, norm_w, bf16_rounding)

        # [B4..B1] Reverse through 6 apps
        for app in range(5, -1, -1):
            phys = APP_BLOCK_ORDER[app]
            w_qkv, w_out, w_up, w_dn = w_bf[phys * 4 : phys * 4 + 4]
            n1_w, n1_b, qkv_b, _, n2_w, n2_b, up_b, _ = block_params_1d[phys * 8 : phys * 8 + 8]
            g_base = 1 + phys * 4

            # Recompute LN2 + pre + act for MLP backward
            x_mid = x_mid_saved[app]
            m2, r2 = ln2_stats[app]
            h_n2_bf = _round_bf16(_layernorm_fwd_ref(x_mid, n2_w, n2_b)[0], bf16_rounding)
            pre = _linear_ref(h_n2_bf, w_up, up_b, bf16_rounding)
            cdf = 0.5 * (1.0 + torch.erf(pre * (1.0 / math.sqrt(2.0))))
            pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * pre * pre)
            act = _round_bf16(pre * cdf, bf16_rounding)

            dy_bf = _round_bf16(dh, bf16_rounding)
            d_act = _round_bf16(torch.matmul(dy_bf, w_dn), bf16_rounding)
            d_pre = _round_bf16(d_act * (cdf + pre * pdf), bf16_rounding)
            grads[g_base + 3].add_(dy_bf.reshape(-1, 256).T @ act.reshape(-1, 1024))
            grads[g_base + 2].add_(d_pre.reshape(-1, 1024).T @ h_n2_bf.reshape(-1, 256))
            d_h_n2 = torch.matmul(d_pre, w_up)
            dh = dh + _layernorm_bwd_ref(d_h_n2, x_mid, m2, r2, n2_w, bf16_rounding)

            # OutProj backward + D
            dy_out_bf = _round_bf16(dh, bf16_rounding)
            attn_o = attn_o_saved[app]
            dO = _round_bf16(torch.matmul(dy_out_bf, w_out), bf16_rounding)
            grads[g_base + 1].add_(dy_out_bf.reshape(-1, 256).T @ attn_o.reshape(-1, 256))

            # Recompute LN1 + QKV + RoPE
            x_in = x_in_saved[app]
            m1, r1 = ln1_stats[app]
            h_n1_bf = _round_bf16(_layernorm_fwd_ref(x_in, n1_w, n1_b)[0], bf16_rounding)
            qkv = _linear_ref(h_n1_bf, w_qkv, qkv_b, bf16_rounding)
            q, k, v = qkv.reshape(W, T, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind(0)
            q = _round_bf16(_apply_rope_ref(q, cos, sin, inverse=False, bf16_rounding=bf16_rounding), bf16_rounding)
            k = _round_bf16(_apply_rope_ref(k, cos, sin, inverse=False, bf16_rounding=bf16_rounding), bf16_rounding)

            # FlashAttention-2 backward equations
            O_h = attn_o.reshape(W, T, 4, 64).transpose(1, 2)
            dO_h = dO.reshape(W, T, 4, 64).transpose(1, 2)
            D_vec = (dO_h * O_h).sum(dim=-1)  # [W, 4, T]
            scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(64.0))
            P = torch.where(causal_mask, torch.zeros_like(scores), torch.exp(scores - lse_saved[app].unsqueeze(-1)))
            P_bf = _round_bf16(P, bf16_rounding)
            dV = _round_bf16(torch.matmul(P_bf.transpose(-2, -1), dO_h), bf16_rounding)
            dP = torch.matmul(dO_h, v.transpose(-2, -1))
            dS = _round_bf16(P * (dP - D_vec.unsqueeze(-1)), bf16_rounding)
            dK = _round_bf16(torch.matmul(dS.transpose(-2, -1), q) * (1.0 / math.sqrt(64.0)), bf16_rounding)
            dQ = torch.matmul(dS, k) * (1.0 / math.sqrt(64.0))

            # Inverse RoPE + QKV backward
            dQ_unrot = _round_bf16(_apply_rope_ref(dQ, cos, sin, inverse=True, bf16_rounding=bf16_rounding), bf16_rounding)
            dK_unrot = _round_bf16(_apply_rope_ref(dK, cos, sin, inverse=True, bf16_rounding=bf16_rounding), bf16_rounding)
            dQKV = torch.stack((dQ_unrot, dK_unrot, dV), dim=0).permute(1, 3, 0, 2, 4).reshape(W, T, 768)
            d_h_n1 = torch.matmul(dQKV, w_qkv)
            grads[g_base + 0].add_(dQKV.reshape(-1, 768).T @ h_n1_bf.reshape(-1, 256))
            dh = dh + _layernorm_bwd_ref(d_h_n1, x_in, m1, r1, n1_w, bf16_rounding)

        # [B0] Embedding backward
        grads[0].index_add_(0, xw.reshape(-1), dh.reshape(-1, 256))

    mean_loss = loss_sum * inv_valid if valid_count else loss_sum.new_full((), float('nan'))
    return mean_loss, logits_all, grads
