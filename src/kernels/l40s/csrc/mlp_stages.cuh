#pragma once

#include "common.cuh"

namespace hutter_l40s {

// -----------------------------------------------------------------------------
// Fused LN2 + Chained MLP Forward (Up 256->1024 + exact GELU + Down 1024->256)
// + Residual Add: x_out = x_mid + BF16(down(gelu(up(ln2(x_mid)))))
//
// Zero [Mw, 1024] activation tensors are written to L2 or DRAM.
// Tile: BM=16, BE=32 -> 256 tiles at W=4, T=1024. SMEM = 25 KiB.
// -----------------------------------------------------------------------------

__device__ void stage_ln2_mlp_res_fwd(
    const float* x_mid,
    const float* ln2_w, const float* ln2_b,
    const __nv_bfloat16* W_up, const float* b_up,
    const __nv_bfloat16* W_dn, const float* b_dn,
    float* x_out, float* ln2_mean, float* ln2_rstd,
    int Mw, uint8_t* smem
) {
    const int num_tiles = (Mw + 15) >> 4;

    __nv_bfloat16* s_h = reinterpret_cast<__nv_bfloat16*>(smem + 16);   // [16, 256] = 8 KiB
    __nv_bfloat16* s_W = s_h + 16 * 256;                                // [32, 256] or [256, 32] = 16 KiB
    __nv_bfloat16* s_act = s_W + 32 * 256;                              // [16, 32] = 1 KiB

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int n_base = warp_id * 64;

    float g[8], b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        g[j] = __ldg(&ln2_w[lane * 8 + j]);
        b[j] = __ldg(&ln2_b[lane * 8 + j]);
    }

    for (int m_tile = blockIdx.x; m_tile < num_tiles; m_tile += gridDim.x) {
        __syncthreads();

        int m_base = m_tile * 16;

        // 1. Fused LN2 on 16 rows directly into SMEM s_h (no L2 round-trip for h_norm2).
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lr = it * 4 + warp_id;
            int gr = m_base + lr;
            if (gr < Mw) {
                const float* x_row = x_mid + gr * WIDTH + lane * 8;
                float v[8];
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = ldcg_f32(&x_row[j]);
                    s += v[j];
                }
                float mean = warp_sum(s) * (1.0f / static_cast<float>(WIDTH));
                float sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float d = v[j] - mean;
                    sq += d * d;
                }
                float rstd = rsqrtf(warp_sum(sq) * (1.0f / static_cast<float>(WIDTH)) + LN_EPS);
                if (lane == 0) {
                    stcg_f32(&ln2_mean[gr], mean);
                    stcg_f32(&ln2_rstd[gr], rstd);
                }
                uint4 packed;
                packed.x = pack_bf16x2((v[0] - mean) * rstd * g[0] + b[0], (v[1] - mean) * rstd * g[1] + b[1]);
                packed.y = pack_bf16x2((v[2] - mean) * rstd * g[2] + b[2], (v[3] - mean) * rstd * g[3] + b[3]);
                packed.z = pack_bf16x2((v[4] - mean) * rstd * g[4] + b[4], (v[5] - mean) * rstd * g[5] + b[5]);
                packed.w = pack_bf16x2((v[6] - mean) * rstd * g[6] + b[6], (v[7] - mean) * rstd * g[7] + b[7]);
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = packed;
            } else {
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float out_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                out_acc[nt][r] = 0.0f;

        // 2. Stream E=1024 in 32 panels of BE=32, holding pre & act entirely in registers/SMEM.
        constexpr int NUM_PANELS = MLP_DIM / 32;  // 32
        for (int panel = 0; panel < NUM_PANELS; ++panel) {
            int e0 = panel * 32;

            // Load W_up[e0..e0+31, 0..255] -> s_W (1024 chunks of 16B = 8 per thread).
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_e = chunk >> 5;         // 0..31
                int col_d = (chunk & 31) << 3;  // 0..248
                cp_async_cg_16(&s_W[swizzle_256(row_e, col_d)], &W_up[(e0 + row_e) * WIDTH + col_d]);
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            // pre[16, 32] = s_h[16, 256] @ s_W[32, 256]^T (warp_id owns 8 hidden cols).
            float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                int sr_a = lane & 15;
                int sc_a = ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_h[swizzle_256(sr_a, sc_a)]);

                int sr_b = warp_id * 8 + (lane & 7);
                int sc_b = ks * 16 + (((lane >> 3) & 1) << 3);
                ldmatrix_x2(b0, b1, &s_W[swizzle_256(sr_b, sc_b)]);

                mma_m16n8k16_bf16(pre0, pre1, pre2, pre3, a0, a1, a2, a3, b0, b1);
            }

            // Bias + BF16 rounding (matching PyTorch Linear) + exact erf GELU -> s_act[16, 32].
            int ec0 = warp_id * 8 + 2 * t_in_g;
            float bu0 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0]));
            float bu1 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0 + 1]));
            float z0 = round_bf16_to_f32(pre0 + bu0);
            float z1 = round_bf16_to_f32(pre1 + bu1);
            float z2 = round_bf16_to_f32(pre2 + bu0);
            float z3 = round_bf16_to_f32(pre3 + bu1);
            float a_0 = gelu_exact(z0);
            float a_1 = gelu_exact(z1);
            float a_2 = gelu_exact(z2);
            float a_3 = gelu_exact(z3);
            *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id, ec0)]) = pack_bf16x2(a_0, a_1);
            *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id + 8, ec0)]) = pack_bf16x2(a_2, a_3);
            __syncthreads();

            // Load W_dn[0..255, e0..e0+31] -> s_W (1024 chunks of 16B = 8 per thread).
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_d = chunk >> 2;         // 0..255
                int col_e = (chunk & 3) << 3;   // 0, 8, 16, 24
                cp_async_cg_16(&s_W[swizzle_32(row_d, col_e)], &W_dn[row_d * MLP_DIM + e0 + col_e]);
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            // out_acc[16, 256] += s_act[16, 32] @ s_W[256, 32]^T.
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0, a1, a2, a3;
                int sr_a = lane & 15;
                int sc_a = ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_act[swizzle_32(sr_a, sc_a)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int sr_b = n_base + nt * 8 + (lane & 7);
                    int sc_b = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_W[swizzle_32(sr_b, sc_b)]);
                    mma_m16n8k16_bf16(
                        out_acc[nt][0], out_acc[nt][1], out_acc[nt][2], out_acc[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
            __syncthreads();
        }

        // 3. Epilogue: add b_dn, round Linear output to BF16, add FP32 residual x_mid -> x_out.
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_base + nt * 8 + 2 * t_in_g;
            int c1 = c0 + 1;
            float bd0 = round_bf16_to_f32(__ldg(&b_dn[c0]));
            float bd1 = round_bf16_to_f32(__ldg(&b_dn[c1]));
            int r0 = m_base + g_id;
            int r1 = r0 + 8;
            if (r0 < Mw) {
                float y0 = round_bf16_to_f32(out_acc[nt][0] + bd0);
                float y1 = round_bf16_to_f32(out_acc[nt][1] + bd1);
                stcg_f32(&x_out[r0 * WIDTH + c0], ldcg_f32(&x_mid[r0 * WIDTH + c0]) + y0);
                stcg_f32(&x_out[r0 * WIDTH + c1], ldcg_f32(&x_mid[r0 * WIDTH + c1]) + y1);
            }
            if (r1 < Mw) {
                float y0 = round_bf16_to_f32(out_acc[nt][2] + bd0);
                float y1 = round_bf16_to_f32(out_acc[nt][3] + bd1);
                stcg_f32(&x_out[r1 * WIDTH + c0], ldcg_f32(&x_mid[r1 * WIDTH + c0]) + y0);
                stcg_f32(&x_out[r1 * WIDTH + c1], ldcg_f32(&x_mid[r1 * WIDTH + c1]) + y1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Recomputed MLP Backward:
//   Given h_norm [Mw, 256] (BF16) and dY_bf16 [Mw, 256] (BF16), recomputes
//   pre, act, d_act, d_pre per (e_tile, row_chunk) inside SMEM/registers with
//   ONE erff call per element, accumulates dW_dn & dW_up in registers across
//   the entire m_split, and atomicAdds d_h_norm (already zeroed).
//
// Zero [Mw, 1024] activation or gradient tensors ever touch L2 or DRAM.
// Tile: BE=32, BM=16, m_splits <= 8 -> 256 CTAs at W=4, T=1024. SMEM = 42 KiB.
// -----------------------------------------------------------------------------

template <bool MaterializeDz = false>
__device__ void stage_mlp_bwd_fused(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* dY_bf16,
    const __nv_bfloat16* W_up, const float* b_up,
    const __nv_bfloat16* W_dn,
    float* d_h_norm, float* dW_up, float* dW_dn,
    int Mw, uint8_t* smem, __nv_bfloat16* dz = nullptr
) {
    constexpr int NUM_E_TILES = MLP_DIM / 32;  // 32
    const int num_m_chunks = (Mw + 15) >> 4;
    const int m_splits = max(1, min(8, num_m_chunks));
    const int total_tiles = NUM_E_TILES * m_splits;

    __nv_bfloat16* s_W_up = reinterpret_cast<__nv_bfloat16*>(smem + 16);  // [32, 256] = 16 KiB
    __nv_bfloat16* s_W_dn = s_W_up + 32 * 256;                            // [256, 32] = 16 KiB
    __nv_bfloat16* s_tok = s_W_dn + 256 * 32;                             // [16, 256] = 8 KiB
    __nv_bfloat16* s_act = s_tok + 16 * 256;                              // [16, 32]  = 1 KiB
    __nv_bfloat16* s_dpre = s_act + 16 * 32;                              // [16, 32]  = 1 KiB

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_d_base = warp_id * 64;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int e_tile = tile_id / m_splits;
        int ms = tile_id - e_tile * m_splits;
        int e0 = e_tile * 32;

        int mc_start = (ms * num_m_chunks) / m_splits;
        int mc_end = ((ms + 1) * num_m_chunks) / m_splits;
        if (mc_start >= mc_end) continue;

        // Load BOTH W_up[e0..+31, 0..255] and W_dn[0..255, e0..+31] ONCE for this split.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int chunk = tid + i * BLOCK_THREADS;
            int row_u = chunk >> 5;
            int col_u = (chunk & 31) << 3;
            cp_async_cg_16(&s_W_up[swizzle_256(row_u, col_u)], &W_up[(e0 + row_u) * WIDTH + col_u]);

            int row_d = chunk >> 2;
            int col_d = (chunk & 3) << 3;
            cp_async_cg_16(&s_W_dn[swizzle_32(row_d, col_d)], &W_dn[row_d * MLP_DIM + e0 + col_d]);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        // Persistent register accumulators for dW_dn[64, 32] (64 regs) and dW_up[32, 64] (64 regs).
        float dW_dn_acc[4][4][4];
        float dW_up_acc[2][8][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    dW_dn_acc[mt][nt][r] = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    dW_up_acc[mt][nt][r] = 0.0f;

        int ec0 = warp_id * 8 + 2 * t_in_g;
        float bu0 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0]));
        float bu1 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0 + 1]));

        auto load_tok_16 = [&](const __nv_bfloat16* src, int row0) {
            // 16 * 256 / 8 = 512 chunks of 16B = 4 per thread.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int r = chunk >> 5;           // 0..15
                int c = (chunk & 31) << 3;    // 0..248
                int gr = row0 + r;
                bool valid = gr < Mw;
                const __nv_bfloat16* ptr = valid ? &src[gr * WIDTH + c] : src;
                cp_async_cg_16_z(&s_tok[swizzle_256(r, c)], ptr, valid);
            }
            cp_async_commit();
        };

        for (int mc = mc_start; mc < mc_end; ++mc) {
            int row0 = mc * 16;

            // Step 1: Load h_norm[row0..+15, 0..255] -> s_tok & compute pre[16, 32].
            load_tok_16(h_norm, row0);
            cp_async_wait_all();
            __syncthreads();

            float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_tok[swizzle_256(lane & 15, ks * 16 + ((lane >> 4) << 3))]);
                ldmatrix_x2(b0, b1, &s_W_up[swizzle_256(warp_id * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))]);
                mma_m16n8k16_bf16(pre0, pre1, pre2, pre3, a0, a1, a2, a3, b0, b1);
            }

            // Compute BF16-rounded pre & exact GELU CDF + act once; keep (z, cdf) in registers.
            bool v_r0 = (row0 + g_id) < Mw;
            bool v_r1 = (row0 + g_id + 8) < Mw;
            float z0 = v_r0 ? round_bf16_to_f32(pre0 + bu0) : 0.0f;
            float z1 = v_r0 ? round_bf16_to_f32(pre1 + bu1) : 0.0f;
            float z2 = v_r1 ? round_bf16_to_f32(pre2 + bu0) : 0.0f;
            float z3 = v_r1 ? round_bf16_to_f32(pre3 + bu1) : 0.0f;
            float cdf0, cdf1, cdf2, cdf3;
            float act0, act1, act2, act3;
            gelu_exact_cdf_and_act(z0, cdf0, act0);
            gelu_exact_cdf_and_act(z1, cdf1, act1);
            gelu_exact_cdf_and_act(z2, cdf2, act2);
            gelu_exact_cdf_and_act(z3, cdf3, act3);
            if (!v_r0) { act0 = 0.0f; act1 = 0.0f; }
            if (!v_r1) { act2 = 0.0f; act3 = 0.0f; }
            *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id, ec0)]) = pack_bf16x2(act0, act1);
            *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id + 8, ec0)]) = pack_bf16x2(act2, act3);

            // Step 2: Load dY_bf16[row0..+15, 0..255] -> s_tok.
            __syncthreads();
            load_tok_16(dY_bf16, row0);
            cp_async_wait_all();
            __syncthreads();

            // Step 3: d_act[16, 32] = s_tok(dY)[16, 256] @ s_W_dn[256, 32].
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_tok[swizzle_256(lane & 15, ks * 16 + ((lane >> 4) << 3))]);
                ldmatrix_x2_trans(b0, b1, &s_W_dn[swizzle_32(ks * 16 + (lane & 15), warp_id * 8)]);
                mma_m16n8k16_bf16(da0, da1, da2, da3, a0, a1, a2, a3, b0, b1);
            }

            // Round d_act to BF16 (matching PyTorch down_dx boundary), apply exact GELU' -> s_dpre.
            float dp0 = v_r0 ? gelu_exact_grad_from_cdf(z0, cdf0, round_bf16_to_f32(da0)) : 0.0f;
            float dp1 = v_r0 ? gelu_exact_grad_from_cdf(z1, cdf1, round_bf16_to_f32(da1)) : 0.0f;
            float dp2 = v_r1 ? gelu_exact_grad_from_cdf(z2, cdf2, round_bf16_to_f32(da2)) : 0.0f;
            float dp3 = v_r1 ? gelu_exact_grad_from_cdf(z3, cdf3, round_bf16_to_f32(da3)) : 0.0f;
            const uint32_t dp_pair0 = pack_bf16x2(dp0, dp1);
            const uint32_t dp_pair1 = pack_bf16x2(dp2, dp3);
            *reinterpret_cast<uint32_t*>(&s_dpre[swizzle_32(g_id, ec0)]) = dp_pair0;
            *reinterpret_cast<uint32_t*>(&s_dpre[swizzle_32(g_id + 8, ec0)]) = dp_pair1;
            if constexpr (MaterializeDz) {
                if (v_r0) {
                    stcg_u32(&dz[(row0 + g_id) * MLP_DIM + e0 + ec0], dp_pair0);
                }
                if (v_r1) {
                    stcg_u32(&dz[(row0 + g_id + 8) * MLP_DIM + e0 + ec0], dp_pair1);
                }
            }
            __syncthreads();

            // Step 4: dW_dn_acc[64, 32] += s_tok(dY)^T[64, 16] @ s_act[16, 32].
            {
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    ldmatrix_x2_trans(b_frag[nt][0], b_frag[nt][1], &s_act[swizzle_32(lane & 15, nt * 8)]);
                }
                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    uint32_t a0, a1, a2, a3;
                    int sk = (lane & 7) + ((lane >> 4) << 3);
                    int sm = warp_d_base + mt * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(a0, a1, a2, a3, &s_tok[swizzle_256(sk, sm)]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_m16n8k16_bf16(
                            dW_dn_acc[mt][nt][0], dW_dn_acc[mt][nt][1],
                            dW_dn_acc[mt][nt][2], dW_dn_acc[mt][nt][3],
                            a0, a1, a2, a3, b_frag[nt][0], b_frag[nt][1]
                        );
                    }
                }
            }

            // Step 5: Start async reload of h_norm into s_tok while computing d_h_partial = s_dpre @ s_W_up!
            __syncthreads();
            load_tok_16(h_norm, row0);

            if constexpr (!MaterializeDz) {
                float dh_acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        dh_acc[nt][r] = 0.0f;

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_dpre[swizzle_32(lane & 15, ks * 16 + ((lane >> 4) << 3))]);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, &s_W_up[swizzle_256(ks * 16 + (lane & 15), warp_d_base + nt * 8)]);
                        mma_m16n8k16_bf16(
                            dh_acc[nt][0], dh_acc[nt][1], dh_acc[nt][2], dh_acc[nt][3],
                            a0, a1, a2, a3, b0, b1
                        );
                    }
                }

                // Accumulate partial d_h_norm (only 32 e-tiles sum into each row in L2).
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c0 = warp_d_base + nt * 8 + 2 * t_in_g;
                    if (v_r0) {
                        int gr0 = row0 + g_id;
                        atomicAdd(&d_h_norm[gr0 * WIDTH + c0], dh_acc[nt][0]);
                        atomicAdd(&d_h_norm[gr0 * WIDTH + c0 + 1], dh_acc[nt][1]);
                    }
                    if (v_r1) {
                        int gr1 = row0 + g_id + 8;
                        atomicAdd(&d_h_norm[gr1 * WIDTH + c0], dh_acc[nt][2]);
                        atomicAdd(&d_h_norm[gr1 * WIDTH + c0 + 1], dh_acc[nt][3]);
                    }
                }

            }

            // Step 6: Wait for overlapped h_norm load, then dW_up_acc[32, 64] += s_dpre^T[32, 16] @ s_tok(h)[16, 64].
            cp_async_wait_all();
            __syncthreads();

            {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sk = (lane & 7) + ((lane >> 4) << 3);
                    int sm = mt * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_dpre[swizzle_32(sk, sm)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &s_tok[swizzle_256(lane & 15, warp_d_base + nt * 8)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            dW_up_acc[mt][nt][0], dW_up_acc[mt][nt][1],
                            dW_up_acc[mt][nt][2], dW_up_acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Flush split-accumulated dW_dn[256, 32] and dW_up[32, 256] once per CTA (<= 8 splits).
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int r0 = warp_d_base + mt * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = e0 + nt * 8 + 2 * t_in_g;
                atomicAdd(&dW_dn[r0 * MLP_DIM + c0], dW_dn_acc[mt][nt][0]);
                atomicAdd(&dW_dn[r0 * MLP_DIM + c0 + 1], dW_dn_acc[mt][nt][1]);
                atomicAdd(&dW_dn[r1 * MLP_DIM + c0], dW_dn_acc[mt][nt][2]);
                atomicAdd(&dW_dn[r1 * MLP_DIM + c0 + 1], dW_dn_acc[mt][nt][3]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = e0 + mt * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = warp_d_base + nt * 8 + 2 * t_in_g;
                atomicAdd(&dW_up[r0 * WIDTH + c0], dW_up_acc[mt][nt][0]);
                atomicAdd(&dW_up[r0 * WIDTH + c0 + 1], dW_up_acc[mt][nt][1]);
                atomicAdd(&dW_up[r1 * WIDTH + c0], dW_up_acc[mt][nt][2]);
                atomicAdd(&dW_up[r1 * WIDTH + c0 + 1], dW_up_acc[mt][nt][3]);
            }
        }
    }
}

}  // namespace hutter_l40s
