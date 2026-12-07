"""Local CPU/MPS tests for the L40S megakernel wrapper, math reference, and SM89 tile indexing."""

from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from src.kernels.l40s import (
    APP_BLOCK_ORDER,
    choose_wave_size,
    enable_l40s_megakernel,
    extract_model_tensors,
    megakernel_loss_and_grads,
    reference_wave_forward_backward,
    validate_model,
)
from src.kernels.l40s.wrapper import CSRC_DIR, CUDA_HEADERS, CUDA_SOURCES


def _make_looped_model(seed: int = 42, freeze_1d: bool = True) -> ByteTransformer:
    torch.manual_seed(seed)
    model = ByteTransformer(
        context=1024,
        width=256,
        heads=4,
        layers=4,
        position_encoding="rope",
        mixer="attention",
        loop_middle=True,
    )
    if freeze_1d:
        make_optimizer(model, "anvil2-only", total_steps=100, cautious_decay=True)
    return model


def _swizzle_32(row: int, col: int) -> int:
    return (row << 5) | ((((col >> 3) & 3) ^ ((row >> 1) & 3)) << 3) | (col & 7)


def _swizzle_64(row: int, col: int) -> int:
    return (row << 6) | ((((col >> 3) & 7) ^ (row & 7)) << 3) | (col & 7)


def _swizzle_256(row: int, col: int) -> int:
    return (row << 8) | (col & 0xC0) | ((((col >> 3) & 7) ^ (row & 7)) << 3) | (col & 7)


def _sim_ldmatrix_x4(smem: list[float], addrs: list[int], trans: bool) -> list[tuple[tuple[float, float], ...]]:
    """Simulate PTX ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16 across 32 lanes."""
    # Each submatrix s in 0..3 loads 8 rows x 8 elements from addrs[s*8 + 0..7].
    mats = []
    for s in range(4):
        mat = [[smem[addrs[s * 8 + r] + c] for c in range(8)] for r in range(8)]
        if trans:
            mat = [[mat[c][r] for c in range(8)] for r in range(8)]
        mats.append(mat)
    out = []
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        regs = tuple((mats[s][g][2 * t], mats[s][g][2 * t + 1]) for s in range(4))
        out.append(regs)
    return out


def _sim_ldmatrix_x2(smem: list[float], addrs: list[int], trans: bool) -> list[tuple[tuple[float, float], ...]]:
    """Simulate PTX ldmatrix.sync.aligned.m8n8.x2[.trans].shared.b16 across 32 lanes."""
    mats = []
    for s in range(2):
        mat = [[smem[addrs[s * 8 + r] + c] for c in range(8)] for r in range(8)]
        if trans:
            mat = [[mat[c][r] for c in range(8)] for r in range(8)]
        mats.append(mat)
    out = []
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        regs = tuple((mats[s][g][2 * t], mats[s][g][2 * t + 1]) for s in range(2))
        out.append(regs)
    return out


def _sim_mma_m16n8k16(a_lanes, b_lanes) -> torch.Tensor:
    """Simulate PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32."""
    # Reconstruct 16x16 A and 16x8 B from the PTX fragment spec to check exact layout match!
    A = torch.zeros(16, 16)
    B = torch.zeros(16, 8)
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        a0, a1, a2, a3 = a_lanes[lane]
        A[g, 2 * t], A[g, 2 * t + 1] = a0
        A[g + 8, 2 * t], A[g + 8, 2 * t + 1] = a1
        A[g, 8 + 2 * t], A[g, 8 + 2 * t + 1] = a2
        A[g + 8, 8 + 2 * t], A[g + 8, 8 + 2 * t + 1] = a3
        b0, b1 = b_lanes[lane]
        B[2 * t, g], B[2 * t + 1, g] = b0
        B[8 + 2 * t, g], B[8 + 2 * t + 1, g] = b1
    return A @ B


class TestL40SMegakernel(unittest.TestCase):
    def test_cuda_sources_and_headers_exist_and_host_device_split(self) -> None:
        for path in (*CUDA_SOURCES, *CUDA_HEADERS):
            self.assertTrue(path.is_file(), f"Missing {path}")

        binding_text = (CSRC_DIR / "binding.cpp").read_text()
        types_text = (CSRC_DIR / "megakernel_types.h").read_text()
        self.assertIn('#include "megakernel_types.h"', binding_text)
        self.assertNotIn('#include "common.cuh"', binding_text)
        self.assertNotIn("__device__", types_text)
        self.assertNotIn("asm volatile", types_text)
        self.assertIn("forward_backward", binding_text)
        self.assertIn("workspace_bytes", binding_text)

    def test_smem_budget_within_48kib_for_two_ctas_per_sm(self) -> None:
        mk_text = (CSRC_DIR / "megakernel.cu").read_text()
        match = re.search(r"MEGAKERNEL_SMEM_BYTES\s*=\s*(\d+)", mk_text)
        self.assertIsNotNone(match)
        assert match is not None
        smem_bytes = int(match.group(1))
        self.assertGreaterEqual(smem_bytes, 43024)
        self.assertLessEqual(smem_bytes, 49152)
        self.assertIn("cudaSharedmemCarveoutMaxShared", mk_text)
        self.assertIn("cudaLaunchCooperativeKernel", mk_text)

    def test_swizzles_are_bijections_and_zero_bank_conflict(self) -> None:
        # 1. Verify bijection on every row and adjacent even/odd pair preservation.
        for name, fn, cols in (
            ("swizzle_32", _swizzle_32, 32),
            ("swizzle_64", _swizzle_64, 64),
            ("swizzle_256", _swizzle_256, 256),
        ):
            for r in range(16):
                seen = [fn(r, c) for c in range(cols)]
                self.assertEqual(sorted(seen), list(range(r * cols, (r + 1) * cols)), name)
                for c in range(0, cols, 2):
                    self.assertEqual(fn(r, c + 1), fn(r, c) + 1, f"{name} pair broken at ({r},{c})")

            # 2. Verify 0-way bank conflicts for 8-row ldmatrix (16-byte chunk = 4 banks per row -> 32 distinct banks).
            for c_chunk in range(0, cols, 8):
                banks = set()
                for r in range(8):
                    byte_off = fn(r, c_chunk) * 2
                    base_bank = (byte_off // 4) % 32
                    for b in range(4):
                        banks.add((base_bank + b) % 32)
                self.assertEqual(len(banks), 32, f"{name} bank conflict at col {c_chunk}")

    def test_ldmatrix_and_mma_fragment_mappings_exact(self) -> None:
        """Simulate exact PTX lane formulas from gemm_stages/mlp_stages/flash_attn_stages."""
        torch.manual_seed(0)

        # Case 1: A [16, 16] @ B_rowmajor [8, 16]^T (non-transposed ldmatrix_x4 & ldmatrix_x2, swizzle_32)
        A = torch.randn(16, 32)
        B = torch.randn(8, 32)
        sA = [0.0] * (16 * 32)
        sB = [0.0] * (8 * 32)
        for r in range(16):
            for c in range(32):
                sA[_swizzle_32(r, c)] = float(A[r, c])
        for r in range(8):
            for c in range(32):
                sB[_swizzle_32(r, c)] = float(B[r, c])

        a_addrs = [_swizzle_32(l & 15, (l >> 4) << 3) for l in range(32)]
        b_addrs = [_swizzle_32(l & 7, ((l >> 3) & 1) << 3) for l in range(32)]
        out = _sim_mma_m16n8k16(_sim_ldmatrix_x4(sA, a_addrs, False), _sim_ldmatrix_x2(sB, b_addrs, False))
        torch.testing.assert_close(out, A[:, :16] @ B[:, :16].T, rtol=1e-5, atol=1e-5)

        # Case 2: A^T [16, 16] @ B [16, 8] (both transposed ldmatrix_x4_trans & ldmatrix_x2_trans, swizzle_64)
        A_k = torch.randn(16, 64)  # [K=16, M=64]
        B_k = torch.randn(16, 64)  # [K=16, N=64]
        sAk = [0.0] * (16 * 64)
        sBk = [0.0] * (16 * 64)
        for r in range(16):
            for c in range(64):
                sAk[_swizzle_64(r, c)] = float(A_k[r, c])
                sBk[_swizzle_64(r, c)] = float(B_k[r, c])

        # Exact formulas from stage_gemm_at_b_accum & stage_flash_attn_bwd:
        a_t_addrs = [_swizzle_64((l & 7) + ((l >> 4) << 3), 16 + (((l >> 3) & 1) << 3)) for l in range(32)]
        b_t_addrs = [_swizzle_64(l & 15, 24) for l in range(32)]
        out_t = _sim_mma_m16n8k16(_sim_ldmatrix_x4(sAk, a_t_addrs, True), _sim_ldmatrix_x2(sBk, b_t_addrs, True))
        torch.testing.assert_close(out_t, A_k[:, 16:32].T @ B_k[:, 24:32], rtol=1e-5, atol=1e-5)

    def test_validate_and_extract_model_tensors(self) -> None:
        model = _make_looped_model(seed=1, freeze_1d=True)
        validate_model(model)
        emb_w, norm_w, norm_b, w2d, p1d, trainable = extract_model_tensors(model)

        self.assertEqual(emb_w.shape, (256, 256))
        self.assertEqual(norm_w.shape, (256,))
        self.assertEqual(norm_b.shape, (256,))
        self.assertEqual(len(w2d), 16)
        self.assertEqual(len(p1d), 32)
        self.assertEqual(len(trainable), 17)
        self.assertEqual(sum(p.numel() for p in trainable), 3_211_264)
        self.assertEqual(sum(p.numel() for p in p1d) + norm_w.numel() + norm_b.numel(), 13_824)

        unfrozen = _make_looped_model(seed=1, freeze_1d=False)
        with self.assertRaisesRegex(ValueError, "17 2D matrices"):
            validate_model(unfrozen)

        non_looped = ByteTransformer(context=1024, width=256, heads=4, layers=4, position_encoding="rope")
        make_optimizer(non_looped, "anvil2-only", total_steps=100)
        with self.assertRaisesRegex(ValueError, "loop_middle=True"):
            validate_model(non_looped)

        wrapped = enable_l40s_megakernel(model, wave_size=4)
        self.assertIs(wrapped.model, model)
        self.assertEqual(wrapped.wave_size, 4)

    def test_choose_wave_size(self) -> None:
        self.assertEqual(choose_wave_size(16), 4)
        self.assertEqual(choose_wave_size(8), 4)
        self.assertEqual(choose_wave_size(6), 2)
        self.assertEqual(choose_wave_size(1), 1)
        self.assertEqual(choose_wave_size(16, 2), 2)
        with self.assertRaises(ValueError):
            choose_wave_size(16, 3)

    def test_reference_wave_fp32_exact_match_with_byte_transformer(self) -> None:
        """Verify the megakernel's wave-decomposed & recomputed math matches ByteTransformer exactly in FP32."""
        for wave_size in (1, 2, 4):
            for with_ignore in (False, True):
                with self.subTest(wave_size=wave_size, with_ignore=with_ignore):
                    model = _make_looped_model(seed=123, freeze_1d=True)
                    gen = torch.Generator().manual_seed(456 + wave_size)
                    x = torch.randint(0, 256, (4, 32), generator=gen, dtype=torch.int64)
                    y = torch.randint(0, 256, (4, 32), generator=gen, dtype=torch.int64)
                    if with_ignore:
                        y[0, :5] = -100
                        y[2, -7:] = -100

                    model.zero_grad(set_to_none=True)
                    ref_logits = model(x)
                    ref_loss = F.cross_entropy(ref_logits.flatten(0, 1), y.flatten(), ignore_index=-100)
                    ref_loss.backward()
                    _, _, _, _, _, trainable = extract_model_tensors(model)
                    ref_grads = [p.grad.detach().clone() for p in trainable]

                    mk_loss, mk_logits, mk_grads = reference_wave_forward_backward(
                        model, x, y, wave_size=wave_size, bf16_rounding=False
                    )

                    self.assertLess(abs(mk_loss.item() - ref_loss.item()), 1e-5)
                    torch.testing.assert_close(mk_logits, ref_logits, rtol=1e-4, atol=1e-4)
                    self.assertEqual(len(mk_grads), 17)
                    for idx, (g_mk, g_ref) in enumerate(zip(mk_grads, ref_grads, strict=True)):
                        rel = (g_mk - g_ref).norm().item() / max(g_ref.norm().item(), 1e-8)
                        self.assertLess(rel, 1e-4, f"Param {idx} gradient mismatch: rel_l2={rel}")

    def test_reference_wave_bf16_rounding_within_repo_tolerances(self) -> None:
        model = _make_looped_model(seed=77, freeze_1d=True)
        gen = torch.Generator().manual_seed(88)
        x = torch.randint(0, 256, (4, 64), generator=gen, dtype=torch.int64)
        y = torch.randint(0, 256, (4, 64), generator=gen, dtype=torch.int64)
        y[1, -9:] = -100

        model.zero_grad(set_to_none=True)
        ref_logits = model(x)
        ref_loss = F.cross_entropy(ref_logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        ref_loss.backward()
        _, _, _, _, _, trainable = extract_model_tensors(model)
        ref_grads = [p.grad.detach().clone() for p in trainable]

        mk_loss, mk_logits, mk_grads = reference_wave_forward_backward(
            model, x, y, wave_size=2, bf16_rounding=True
        )

        self.assertLess(abs(mk_loss.item() - ref_loss.item()), 5e-3)
        logits_rel = (mk_logits - ref_logits).norm().item() / ref_logits.norm().item()
        self.assertLess(logits_rel, 1e-2)
        for idx, (g_mk, g_ref) in enumerate(zip(mk_grads, ref_grads, strict=True)):
            rel = (g_mk - g_ref).norm().item() / max(g_ref.norm().item(), 1e-8)
            self.assertLess(rel, 0.03, f"Param {idx} BF16 grad mismatch: rel_l2={rel}")

    def test_reference_all_ignored_returns_nan_and_zero_grads(self) -> None:
        model = _make_looped_model(seed=91, freeze_1d=True)
        x = torch.randint(0, 256, (1, 16), dtype=torch.int64)
        y = torch.full((1, 16), -100, dtype=torch.int64)

        loss, _, grads = reference_wave_forward_backward(model, x, y, wave_size=1, bf16_rounding=True)

        self.assertTrue(torch.isnan(loss).item())
        self.assertEqual(len(grads), 17)
        for grad in grads:
            self.assertTrue(torch.all(grad == 0).item())

    def test_autograd_wrapper_scales_fused_grads_and_logits_are_debug_only(self) -> None:
        model = _make_looped_model(seed=92, freeze_1d=True)
        model.zero_grad(set_to_none=True)
        _, _, _, _, _, trainable = extract_model_tensors(model)
        x = torch.randint(0, 256, (1, 16), dtype=torch.int64)
        y = torch.randint(0, 256, (1, 16), dtype=torch.int64)
        fake_ext = Mock()
        fake_ext.forward_backward.return_value = (
            torch.tensor(2.0),
            torch.zeros((1, 16, 256), dtype=torch.bfloat16),
            [torch.ones_like(param) for param in trainable],
        )
        wrapped = enable_l40s_megakernel(model, wave_size=1)

        with patch("src.kernels.l40s.wrapper.load_extension", return_value=fake_ext):
            loss, logits = wrapped.forward_loss(x, y, return_logits=True)
            (loss * 3).backward()

        self.assertIsNotNone(logits)
        assert logits is not None
        self.assertFalse(logits.requires_grad)
        for param in trainable:
            self.assertIsNotNone(param.grad)
            assert param.grad is not None
            torch.testing.assert_close(param.grad, torch.full_like(param.grad, 3.0))
        fake_ext.forward_backward.assert_called_once()
        self.assertIs(fake_ext.forward_backward.call_args.args[-1], True)

    def test_direct_execution_dispatch_and_invalid_execution(self) -> None:
        model = _make_looped_model(seed=93, freeze_1d=True)
        _, _, _, _, _, trainable = extract_model_tensors(model)
        x = torch.randint(0, 256, (1, 16), dtype=torch.int64)
        y = torch.randint(0, 256, (1, 16), dtype=torch.int64)
        cases = [
            ("staged", "forward_backward_staged", 1.25),
            ("staged_owner", "forward_backward_staged_owner", 1.5),
            ("staged_combined", "forward_backward_staged_combined", 1.75),
            ("persistent_combined", "forward_backward_persistent_combined", 2.0),
            ("staged_split", "forward_backward_staged_split", 2.25),
            ("persistent_split", "forward_backward_persistent_split", 2.5),
            ("staged_paired", "forward_backward_staged_paired", 2.5625),
            ("staged_paired_ring2", "forward_backward_staged_paired_ring2", 2.5625),
            ("staged_paired_ring2_lnqkv", "forward_backward_staged_paired_ring2_lnqkv", 2.5625),
            ("staged_paired_ring2_lnqkv_reuse", "forward_backward_staged_paired_ring2_lnqkv_reuse", 2.5625),
            ("staged_loop_stagger_separate", "forward_backward_staged_loop_stagger_separate", 2.5625),
            ("staged_loop_stagger_shared", "forward_backward_staged_loop_stagger_shared", 2.5625),
            ("staged_loop_same_visit_shared", "forward_backward_staged_loop_same_visit_shared", 2.5625),
            ("staged_loop_all_visits_shared", "forward_backward_staged_loop_all_visits_shared", 2.5625),
            ("staged_loop_all_visits_dx64", "forward_backward_staged_loop_all_visits_dx64", 2.5625),
            ("staged_loop_all_visits_dx128", "forward_backward_staged_loop_all_visits_dx128", 2.5625),
            ("staged_loop_wide_qkv", "forward_backward_staged_loop_wide_qkv", 2.5625),
            ("staged_loop_wide_forward", "forward_backward_staged_loop_wide_forward", 2.5625),
            ("staged_loop_wide_dw", "forward_backward_staged_loop_wide_dw", 2.5625),
            ("staged_loop_wide_qkv_forward", "forward_backward_staged_loop_wide_qkv_forward", 2.5625),
            ("staged_loop_wide_all", "forward_backward_staged_loop_wide_all", 2.5625),
            ("staged_loop_wide_qkv_out", "forward_backward_staged_loop_wide_qkv_out", 2.5625),
            ("staged_loop_wide_qkv_dw_dz", "forward_backward_staged_loop_wide_qkv_dw_dz", 2.5625),
            ("staged_loop_wide_qkv_out_dw_dz", "forward_backward_staged_loop_wide_qkv_out_dw_dz", 2.5625),
            ("staged_loop_onchip_mlp32", "forward_backward_staged_loop_onchip_mlp32", 2.5625),
            ("staged_loop_onchip_mlp64", "forward_backward_staged_loop_onchip_mlp64", 2.5625),
            ("staged_loop_onchip_mlp128", "forward_backward_staged_loop_onchip_mlp128", 2.5625),
            ("staged_loop_onchip_mlp128_full_sectors", "forward_backward_staged_loop_onchip_mlp128_full_sectors", 2.5625),
            ("staged_loop_dense_full_sectors", "forward_backward_staged_loop_dense_full_sectors", 2.5625),
            ("staged_loop_attention_full_sectors", "forward_backward_staged_loop_attention_full_sectors", 2.5625),
            ("staged_loop_packed_norm_rope", "forward_backward_staged_loop_packed_norm_rope", 2.5625),
            ("staged_loop_fused_dx_norm", "forward_backward_staged_loop_fused_dx_norm", 2.5625),
            ("staged_loop_byte_qkv", "forward_backward_staged_loop_byte_qkv", 2.5625),
            ("staged_loop_byte_qkv_one_launch", "forward_backward_staged_loop_byte_qkv_one_launch", 2.5625),
            ("staged_loop_ln2_mlp", "forward_backward_staged_loop_ln2_mlp", 2.5625),
            ("staged_loop_gelu_dw", "forward_backward_staged_loop_gelu_dw", 2.5625),
            ("staged_loop_kv_prefetch", "forward_backward_staged_loop_kv_prefetch", 2.5625),
            ("staged_loop_all_visits_queue64", "forward_backward_staged_loop_all_visits_queue64", 2.5625),
            ("staged_loop_all_visits_queue64_cutlass", "forward_backward_staged_loop_all_visits_queue64_cutlass", 2.5625),
            ("staged_paired_panel_dx", "forward_backward_staged_paired_panel_dx", 2.5625),
            ("staged_paired_dw_ready", "forward_backward_staged_paired_dw_ready", 2.5625),
            ("staged_paired_dw_late", "forward_backward_staged_paired_dw_late", 2.5625),
            ("staged_paired_panel_split", "forward_backward_staged_paired_panel_split", 2.5625),
            ("staged_paired_ready64", "forward_backward_staged_paired_ready64", 2.5625),
            ("staged_paired_late64", "forward_backward_staged_paired_late64", 2.5625),
            ("staged_paired_queue64", "forward_backward_staged_paired_queue64", 2.5625),
            ("staged_paired_queue64_late", "forward_backward_staged_paired_queue64_late", 2.5625),
            ("staged_paired_ring3", "forward_backward_staged_paired_ring3", 2.5625),
            ("staged_paired_ring4", "forward_backward_staged_paired_ring4", 2.5625),
            ("staged_paired_park2", "forward_backward_staged_paired_park2", 2.5625),
            ("staged_paired_warp2", "forward_backward_staged_paired_warp2", 2.5625),
            ("staged_paired_warp2_occ2", "forward_backward_staged_paired_warp2_occ2", 2.5625),
            ("staged_paired_warp3", "forward_backward_staged_paired_warp3", 2.5625),
            ("staged_paired_park2_three", "forward_backward_staged_paired_park2_three", 2.5625),
            ("staged_paired_warp2_three", "forward_backward_staged_paired_warp2_three", 2.5625),
            ("persistent_paired", "forward_backward_persistent_paired", 2.625),
            ("staged_retiled", "forward_backward_staged_retiled", 2.75),
            ("persistent_retiled", "forward_backward_persistent_retiled", 3.0),
        ]

        for execution, method_name, loss_value in cases:
            with self.subTest(execution=execution):
                model.zero_grad(set_to_none=True)
                fake_ext = Mock(spec=[method_name])
                getattr(fake_ext, method_name).return_value = (
                    torch.tensor(loss_value),
                    None,
                    [torch.full_like(param, loss_value) for param in trainable],
                )

                with patch("src.kernels.l40s.wrapper.load_extension", return_value=fake_ext) as loader:
                    loss, logits = megakernel_loss_and_grads(model, x, y, wave_size=1, execution=execution)

                loader.assert_called_once()
                self.assertEqual(loss.item(), loss_value)
                self.assertIsNone(logits)
                selected = getattr(fake_ext, method_name)
                selected.assert_called_once()
                self.assertIs(selected.call_args.args[-1], False)
                for param in trainable:
                    self.assertIsNotNone(param.grad)
                    assert param.grad is not None
                    torch.testing.assert_close(param.grad, torch.full_like(param, loss_value))

        with patch("src.kernels.l40s.wrapper.load_extension", side_effect=AssertionError("loaded")) as loader:
            with self.assertRaisesRegex(ValueError, "execution"):
                megakernel_loss_and_grads(model, x, y, wave_size=1, execution="invalid")
        loader.assert_not_called()

    def test_app_block_order_matches_byte_transformer(self) -> None:
        self.assertEqual(APP_BLOCK_ORDER, (0, 1, 2, 1, 2, 3))

    def test_modal_script_syntax_is_valid(self) -> None:
        script = Path(__file__).resolve().parents[3] / "scripts" / "modal_l40s_megakernel.py"
        self.assertTrue(script.is_file())
        res = subprocess.run([sys.executable, "-m", "py_compile", str(script)], check=False)
        self.assertEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
