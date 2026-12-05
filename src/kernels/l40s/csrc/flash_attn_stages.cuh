#pragma once

#include "common.cuh"

namespace hutter_l40s {

// -----------------------------------------------------------------------------
// SM89 FlashAttention-2 Forward (causal, Dh=64, Br=64, Bc=64, 4 warps)
//
// Inputs:  Q, K, V [W, H, T, 64] BF16
// Outputs: attn_O [W*T, 256] BF16 (interleaved [W, T, H, 64]), LSE [W, H, T] FP32
// Reverse Q-block scheduling launches heavy causal triangles first.
// Double-buffered K/V tiles in SMEM = 40 KiB <= 48 KiB.
// -----------------------------------------------------------------------------

__device__ void stage_flash_attn_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* attn_O, float* attn_LSE,
    int W, int T, uint8_t* smem
) {
    const int num_q_blocks = (T + 63) >> 6;
    const int bh_total = W * HEADS;
    const int total_tiles = bh_total * num_q_blocks;

    __nv_bfloat16* s_Q = reinterpret_cast<__nv_bfloat16*>(smem + 16);  // [64, 64] = 8 KiB
    __nv_bfloat16* s_K0 = s_Q + 64 * 64;                               // [64, 64] = 8 KiB
    __nv_bfloat16* s_K1 = s_K0 + 64 * 64;                              // [64, 64] = 8 KiB
    __nv_bfloat16* s_V0 = s_K1 + 64 * 64;                              // [64, 64] = 8 KiB
    __nv_bfloat16* s_V1 = s_V0 + 64 * 64;                              // [64, 64] = 8 KiB
    __nv_bfloat16* s_K[2] = {s_K0, s_K1};
    __nv_bfloat16* s_V[2] = {s_V0, s_V1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        // Schedule largest q_block (heaviest causal triangle) first.
        int q_block_rev = tile_id / bh_total;
        int bh = tile_id - q_block_rev * bh_total;
        int q_block = (num_q_blocks - 1) - q_block_rev;
        int bw = bh / HEADS;
        int head = bh - bw * HEADS;

        int q_base = q_block * 64;
        const __nv_bfloat16* Q_bh = Q + bh * T * HEAD_DIM;
        const __nv_bfloat16* K_bh = K + bh * T * HEAD_DIM;
        const __nv_bfloat16* V_bh = V + bh * T * HEAD_DIM;

        // Load Q[q_base..+63, 0..63] -> s_Q (512 chunks of 16B = 4 per thread), then into registers.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int chunk = tid + i * BLOCK_THREADS;
            int r = chunk >> 3;          // 0..63
            int c = (chunk & 7) << 3;    // 0..56
            int gq = q_base + r;
            bool valid = gq < T;
            const __nv_bfloat16* ptr = valid ? &Q_bh[gq * HEAD_DIM + c] : Q_bh;
            cp_async_cg_16_z(&s_Q[swizzle_64(r, c)], ptr, valid);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        uint32_t q_frag[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int sr = warp_id * 16 + (lane & 15);
            int sc = ks * 16 + ((lane >> 4) << 3);
            ldmatrix_x4(
                q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                &s_Q[swizzle_64(sr, sc)]
            );
        }

        float o_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                o_acc[nt][r] = 0.0f;

        float m_i0 = -INFINITY, m_i1 = -INFINITY;
        float l_i0 = 0.0f, l_i1 = 0.0f;

        auto load_kv = [&](int stage, int kv_block) {
            int k_base = kv_block * 64;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int r = chunk >> 3;
                int c = (chunk & 7) << 3;
                int gk = k_base + r;
                bool valid = gk < T;
                const __nv_bfloat16* pk = valid ? &K_bh[gk * HEAD_DIM + c] : K_bh;
                const __nv_bfloat16* pv = valid ? &V_bh[gk * HEAD_DIM + c] : V_bh;
                cp_async_cg_16_z(&s_K[stage][swizzle_64(r, c)], pk, valid);
                cp_async_cg_16_z(&s_V[stage][swizzle_64(r, c)], pv, valid);
            }
            cp_async_commit();
        };

        const int kv_end = q_block + 1;  // Causal: only kv_block <= q_block contribute.
        const int gr0 = q_base + warp_id * 16 + g_id;
        const int gr1 = gr0 + 8;

        load_kv(0, 0);

        for (int kv_block = 0; kv_block < kv_end; ++kv_block) {
            int cur = kv_block & 1;
            int nxt = cur ^ 1;
            if (kv_block + 1 < kv_end) {
                load_kv(nxt, kv_block + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            // 1. S[16, 64] = Q_warp[16, 64] @ K_tile[64, 64]^T
            float s_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    s_acc[nt][r] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int sr = nt * 8 + (lane & 7);
                    int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_K[cur][swizzle_64(sr, sc)]);
                    mma_m16n8k16_bf16(
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1
                    );
                }
            }

            // 2. Scale & causal/bounds mask + online softmax in registers.
            int k_base = kv_block * 64;
            bool need_mask = (kv_block == q_block) || (k_base + 64 > T);
            float m_t0 = -INFINITY;
            float m_t1 = -INFINITY;

            if (need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int k0 = k_base + nt * 8 + 2 * t_in_g;
                    int k1 = k0 + 1;
                    s_acc[nt][0] = (k0 <= gr0 && k0 < T) ? (s_acc[nt][0] * SM_SCALE) : -INFINITY;
                    s_acc[nt][1] = (k1 <= gr0 && k1 < T) ? (s_acc[nt][1] * SM_SCALE) : -INFINITY;
                    s_acc[nt][2] = (k0 <= gr1 && k0 < T) ? (s_acc[nt][2] * SM_SCALE) : -INFINITY;
                    s_acc[nt][3] = (k1 <= gr1 && k1 < T) ? (s_acc[nt][3] * SM_SCALE) : -INFINITY;
                    m_t0 = fmaxf(m_t0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m_t1 = fmaxf(m_t1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_acc[nt][0] *= SM_SCALE;
                    s_acc[nt][1] *= SM_SCALE;
                    s_acc[nt][2] *= SM_SCALE;
                    s_acc[nt][3] *= SM_SCALE;
                    m_t0 = fmaxf(m_t0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    m_t1 = fmaxf(m_t1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            }

            m_t0 = subwarp4_max(m_t0);
            m_t1 = subwarp4_max(m_t1);

            float m_new0 = fmaxf(m_i0, m_t0);
            float m_new1 = fmaxf(m_i1, m_t1);
            float alpha0 = (m_i0 == -INFINITY) ? 0.0f : expf(m_i0 - m_new0);
            float alpha1 = (m_i1 == -INFINITY) ? 0.0f : expf(m_i1 - m_new1);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
            l_i0 *= alpha0;
            l_i1 *= alpha1;

            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            uint32_t p_frag[4][4];

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int n_lo = 2 * ks;
                int n_hi = 2 * ks + 1;
                float p00 = (m_new0 == -INFINITY) ? 0.0f : expf(s_acc[n_lo][0] - m_new0);
                float p01 = (m_new0 == -INFINITY) ? 0.0f : expf(s_acc[n_lo][1] - m_new0);
                float p02 = (m_new1 == -INFINITY) ? 0.0f : expf(s_acc[n_lo][2] - m_new1);
                float p03 = (m_new1 == -INFINITY) ? 0.0f : expf(s_acc[n_lo][3] - m_new1);

                float p10 = (m_new0 == -INFINITY) ? 0.0f : expf(s_acc[n_hi][0] - m_new0);
                float p11 = (m_new0 == -INFINITY) ? 0.0f : expf(s_acc[n_hi][1] - m_new0);
                float p12 = (m_new1 == -INFINITY) ? 0.0f : expf(s_acc[n_hi][2] - m_new1);
                float p13 = (m_new1 == -INFINITY) ? 0.0f : expf(s_acc[n_hi][3] - m_new1);

                p_sum0 += (p00 + p01) + (p10 + p11);
                p_sum1 += (p02 + p03) + (p12 + p13);

                p_frag[ks][0] = pack_bf16x2(p00, p01);
                p_frag[ks][1] = pack_bf16x2(p02, p03);
                p_frag[ks][2] = pack_bf16x2(p10, p11);
                p_frag[ks][3] = pack_bf16x2(p12, p13);
            }

            l_i0 += subwarp4_sum(p_sum0);
            l_i1 += subwarp4_sum(p_sum1);
            m_i0 = m_new0;
            m_i1 = m_new1;

            // 3. O_acc[16, 64] += P[16, 64] @ V_tile[64, 64]
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &s_V[cur][swizzle_64(ks * 16 + (lane & 15), nt * 8)]);
                    mma_m16n8k16_bf16(
                        o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        b0, b1
                    );
                }
            }
            __syncthreads();
        }

        // 4. Normalize O and store directly in [W, T, H, 64] layout + LSE [W, H, T].
        float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
        float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int d0 = nt * 8 + 2 * t_in_g;
            if (gr0 < T) {
                stcg_u32(
                    &attn_O[(bw * T + gr0) * WIDTH + head * HEAD_DIM + d0],
                    pack_bf16x2(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0)
                );
            }
            if (gr1 < T) {
                stcg_u32(
                    &attn_O[(bw * T + gr1) * WIDTH + head * HEAD_DIM + d0],
                    pack_bf16x2(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1)
                );
            }
        }
        if (t_in_g == 0) {
            if (gr0 < T) {
                stcg_f32(&attn_LSE[bh * T + gr0], m_i0 + logf(l_i0));
            }
            if (gr1 < T) {
                stcg_f32(&attn_LSE[bh * T + gr1], m_i1 + logf(l_i1));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// SM89 FlashAttention-2 Backward (causal, Dh=64, Br=64, Bc=64, 4 warps)
//
// Each tile owns a KV-block [k_base..+63] and sweeps q_block >= kv_block.
// Computes S^T & dP^T in warp registers (exact mma A-fragment for dV & dK),
// stores dS^T to SMEM and uses ldmatrix.trans for dQ = dS @ K (atomicAdd to
// FP32 dQ_fp32). SMEM = 40.5 KiB <= 48 KiB.
// -----------------------------------------------------------------------------

template <bool DirectKV, bool AtomicQ = true>
__device__ void stage_flash_attn_bwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* dO, const float* attn_LSE, const float* attn_D,
    float* dQ_fp32, __nv_bfloat16* dK, __nv_bfloat16* dV,
    int W, int T, uint8_t* smem,
    __nv_bfloat16* dqkv, const float* rope_cos, const float* rope_sin
) {
    const int num_blocks = (T + 63) >> 6;
    const int bh_total = W * HEADS;
    const int total_tiles = bh_total * num_blocks;

    __nv_bfloat16* s_K = reinterpret_cast<__nv_bfloat16*>(smem + 16);   // [64, 64] = 8 KiB
    __nv_bfloat16* s_V = s_K + 64 * 64;                                 // [64, 64] = 8 KiB
    __nv_bfloat16* s_Q = s_V + 64 * 64;                                 // [64, 64] = 8 KiB
    __nv_bfloat16* s_dO = s_Q + 64 * 64;                                // [64, 64] = 8 KiB
    __nv_bfloat16* s_dST = s_dO + 64 * 64;                              // [64, 64] = 8 KiB
    float* s_LSE = reinterpret_cast<float*>(s_dST + 64 * 64);           // [64]     = 256 B
    float* s_D = s_LSE + 64;                                            // [64]     = 256 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        // Forward kv_block order: kv_block=0 sweeps all Q blocks (heaviest first).
        int kv_block = tile_id / bh_total;
        int bh = tile_id - kv_block * bh_total;
        int bw = bh / HEADS;
        int head = bh - bw * HEADS;
        int k_base = kv_block * 64;

        const __nv_bfloat16* Q_bh = Q + bh * T * HEAD_DIM;
        const __nv_bfloat16* K_bh = K + bh * T * HEAD_DIM;
        const __nv_bfloat16* V_bh = V + bh * T * HEAD_DIM;
        float* dQ_bh = nullptr;
        if constexpr (AtomicQ) {
            dQ_bh = dQ_fp32 + bh * T * HEAD_DIM;
        }
        const float* LSE_bh = attn_LSE + bh * T;
        const float* D_bh = attn_D + bh * T;

        // Load K[k_base..+63] and V[k_base..+63] ONCE for this tile.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int chunk = tid + i * BLOCK_THREADS;
            int r = chunk >> 3;
            int c = (chunk & 7) << 3;
            int gk = k_base + r;
            bool valid = gk < T;
            const __nv_bfloat16* pk = valid ? &K_bh[gk * HEAD_DIM + c] : K_bh;
            const __nv_bfloat16* pv = valid ? &V_bh[gk * HEAD_DIM + c] : V_bh;
            cp_async_cg_16_z(&s_K[swizzle_64(r, c)], pk, valid);
            cp_async_cg_16_z(&s_V[swizzle_64(r, c)], pv, valid);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        float dK_acc[8][4];
        float dV_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                dK_acc[nt][r] = 0.0f;
                dV_acc[nt][r] = 0.0f;
            }
        }

        const int gk0 = k_base + warp_id * 16 + g_id;
        const int gk1 = gk0 + 8;

        for (int q_block = kv_block; q_block < num_blocks; ++q_block) {
            int q_base = q_block * 64;

            // Load Q[q_base..+63], dO[bw, q_base..+63, head], LSE, D.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int r = chunk >> 3;
                int c = (chunk & 7) << 3;
                int gq = q_base + r;
                bool valid = gq < T;
                const __nv_bfloat16* pq = valid ? &Q_bh[gq * HEAD_DIM + c] : Q_bh;
                const __nv_bfloat16* pdo = valid ? &dO[(bw * T + gq) * WIDTH + head * HEAD_DIM + c] : dO;
                cp_async_cg_16_z(&s_Q[swizzle_64(r, c)], pq, valid);
                cp_async_cg_16_z(&s_dO[swizzle_64(r, c)], pdo, valid);
            }
            if (tid < 64) {
                int gq = q_base + tid;
                s_LSE[tid] = (gq < T) ? ldcg_f32(&LSE_bh[gq]) : 0.0f;
                s_D[tid] = (gq < T) ? ldcg_f32(&D_bh[gq]) : 0.0f;
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            // 1. S^T[16_k, 64_q] = K_warp[16, 64] @ s_Q[64, 64]^T
            float p_t[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    p_t[nt][r] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                int sr_a = warp_id * 16 + (lane & 15);
                int sc_a = ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_K[swizzle_64(sr_a, sc_a)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int sr_b = nt * 8 + (lane & 7);
                    int sc_b = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_Q[swizzle_64(sr_b, sc_b)]);
                    mma_m16n8k16_bf16(
                        p_t[nt][0], p_t[nt][1], p_t[nt][2], p_t[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            // Convert S^T -> P^T = exp(SM_SCALE * S^T - LSE[q]) with causal/bounds masking.
            bool need_mask = (q_block == kv_block) || (q_base + 64 > T) || (k_base + 64 > T);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int qc0 = nt * 8 + 2 * t_in_g;
                int qc1 = qc0 + 1;
                float lse0 = s_LSE[qc0];
                float lse1 = s_LSE[qc1];
                if (need_mask) {
                    int gq0 = q_base + qc0;
                    int gq1 = q_base + qc1;
                    p_t[nt][0] = (gk0 <= gq0 && gk0 < T && gq0 < T) ? expf(p_t[nt][0] * SM_SCALE - lse0) : 0.0f;
                    p_t[nt][1] = (gk0 <= gq1 && gk0 < T && gq1 < T) ? expf(p_t[nt][1] * SM_SCALE - lse1) : 0.0f;
                    p_t[nt][2] = (gk1 <= gq0 && gk1 < T && gq0 < T) ? expf(p_t[nt][2] * SM_SCALE - lse0) : 0.0f;
                    p_t[nt][3] = (gk1 <= gq1 && gk1 < T && gq1 < T) ? expf(p_t[nt][3] * SM_SCALE - lse1) : 0.0f;
                } else {
                    p_t[nt][0] = expf(p_t[nt][0] * SM_SCALE - lse0);
                    p_t[nt][1] = expf(p_t[nt][1] * SM_SCALE - lse1);
                    p_t[nt][2] = expf(p_t[nt][2] * SM_SCALE - lse0);
                    p_t[nt][3] = expf(p_t[nt][3] * SM_SCALE - lse1);
                }
            }

            // 2. dV_acc[16_k, 64_d] += P^T[16_k, 64_q] @ s_dO[64_q, 64_d]
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int n_lo = 2 * ks;
                int n_hi = 2 * ks + 1;
                uint32_t a0 = pack_bf16x2(p_t[n_lo][0], p_t[n_lo][1]);
                uint32_t a1 = pack_bf16x2(p_t[n_lo][2], p_t[n_lo][3]);
                uint32_t a2 = pack_bf16x2(p_t[n_hi][0], p_t[n_hi][1]);
                uint32_t a3 = pack_bf16x2(p_t[n_hi][2], p_t[n_hi][3]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &s_dO[swizzle_64(ks * 16 + (lane & 15), nt * 8)]);
                    mma_m16n8k16_bf16(
                        dV_acc[nt][0], dV_acc[nt][1], dV_acc[nt][2], dV_acc[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            // 3. dP^T[16_k, 64_q] = V_warp[16, 64] @ s_dO[64, 64]^T
            float dp_t[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    dp_t[nt][r] = 0.0f;

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0, a1, a2, a3;
                int sr_a = warp_id * 16 + (lane & 15);
                int sc_a = ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_V[swizzle_64(sr_a, sc_a)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int sr_b = nt * 8 + (lane & 7);
                    int sc_b = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_dO[swizzle_64(sr_b, sc_b)]);
                    mma_m16n8k16_bf16(
                        dp_t[nt][0], dp_t[nt][1], dp_t[nt][2], dp_t[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            // 4. dS^T = P^T * (dP^T - D[q]); store BF16 dS^T -> s_dST and accumulate dK_acc.
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int qc0 = nt * 8 + 2 * t_in_g;
                int qc1 = qc0 + 1;
                float D0 = s_D[qc0];
                float D1 = s_D[qc1];
                dp_t[nt][0] = p_t[nt][0] * (dp_t[nt][0] - D0);
                dp_t[nt][1] = p_t[nt][1] * (dp_t[nt][1] - D1);
                dp_t[nt][2] = p_t[nt][2] * (dp_t[nt][2] - D0);
                dp_t[nt][3] = p_t[nt][3] * (dp_t[nt][3] - D1);

                int lk0 = warp_id * 16 + g_id;
                int lk1 = lk0 + 8;
                if constexpr (AtomicQ) {
                    *reinterpret_cast<uint32_t*>(&s_dST[swizzle_64(lk0, qc0)]) = pack_bf16x2(dp_t[nt][0], dp_t[nt][1]);
                    *reinterpret_cast<uint32_t*>(&s_dST[swizzle_64(lk1, qc0)]) = pack_bf16x2(dp_t[nt][2], dp_t[nt][3]);
                }
            }

            // 5. dK_acc[16_k, 64_d] += dS^T[16_k, 64_q] @ s_Q[64_q, 64_d] (scale applied in epilogue).
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int n_lo = 2 * ks;
                int n_hi = 2 * ks + 1;
                uint32_t a0 = pack_bf16x2(dp_t[n_lo][0], dp_t[n_lo][1]);
                uint32_t a1 = pack_bf16x2(dp_t[n_lo][2], dp_t[n_lo][3]);
                uint32_t a2 = pack_bf16x2(dp_t[n_hi][0], dp_t[n_hi][1]);
                uint32_t a3 = pack_bf16x2(dp_t[n_hi][2], dp_t[n_hi][3]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &s_Q[swizzle_64(ks * 16 + (lane & 15), nt * 8)]);
                    mma_m16n8k16_bf16(
                        dK_acc[nt][0], dK_acc[nt][1], dK_acc[nt][2], dK_acc[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            if constexpr (AtomicQ) {
                __syncthreads();  // All warps finished writing s_dST.

                // 6. dQ_partial[16_q, 64_d] = (s_dST)^T[16_q, 64_k] @ s_K[64_k, 64_d] -> atomicAdd to dQ_fp32.
                float dQ_acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        dQ_acc[nt][r] = 0.0f;

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    int sk = ks * 16 + (lane & 7) + ((lane >> 4) << 3);
                    int sq = warp_id * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(a0, a1, a2, a3, &s_dST[swizzle_64(sk, sq)]);

                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, &s_K[swizzle_64(ks * 16 + (lane & 15), nt * 8)]);
                        mma_m16n8k16_bf16(
                            dQ_acc[nt][0], dQ_acc[nt][1], dQ_acc[nt][2], dQ_acc[nt][3],
                            a0, a1, a2, a3, b0, b1
                        );
                    }
                }

                int gq0 = q_base + warp_id * 16 + g_id;
                int gq1 = gq0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int d0 = nt * 8 + 2 * t_in_g;
                    if (gq0 < T) {
                        atomicAdd(&dQ_bh[gq0 * HEAD_DIM + d0], dQ_acc[nt][0] * SM_SCALE);
                        atomicAdd(&dQ_bh[gq0 * HEAD_DIM + d0 + 1], dQ_acc[nt][1] * SM_SCALE);
                    }
                    if (gq1 < T) {
                        atomicAdd(&dQ_bh[gq1 * HEAD_DIM + d0], dQ_acc[nt][2] * SM_SCALE);
                        atomicAdd(&dQ_bh[gq1 * HEAD_DIM + d0 + 1], dQ_acc[nt][3] * SM_SCALE);
                    }
                }
            }

            __syncthreads();  // Ready to overwrite s_Q, s_dO, s_dST on next q_block.
        }

        // 7. Store final dK/dV either directly into packed dQKV or legacy temporary buffers.
        auto store_kv_pair = [&](int t, int d0, float ke, float ko, float ve, float vo) {
            const uint32_t vv = pack_bf16x2(ve, vo);
            if constexpr (DirectKV) {
                const int trig = t * (HEAD_DIM / 2) + d0 / 2;
                const float cs = round_bf16_to_f32(__ldg(rope_cos + trig));
                const float sn = round_bf16_to_f32(__ldg(rope_sin + trig));
                const int base = (bw * T + t) * QKV_DIM + head * HEAD_DIM + d0;
                stcg_u32(
                    dqkv + base + WIDTH,
                    inv_rope_pair(
                        round_bf16_to_f32(ke * SM_SCALE),
                        round_bf16_to_f32(ko * SM_SCALE),
                        cs, sn
                    )
                );
                stcg_u32(dqkv + base + 2 * WIDTH, vv);
            } else {
                const int idx = (bh * T + t) * HEAD_DIM + d0;
                stcg_u32(dK + idx, pack_bf16x2(ke * SM_SCALE, ko * SM_SCALE));
                stcg_u32(dV + idx, vv);
            }
        };
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int d0 = nt * 8 + 2 * t_in_g;
            if (gk0 < T) {
                store_kv_pair(gk0, d0, dK_acc[nt][0], dK_acc[nt][1], dV_acc[nt][0], dV_acc[nt][1]);
            }
            if (gk1 < T) {
                store_kv_pair(gk1, d0, dK_acc[nt][2], dK_acc[nt][3], dV_acc[nt][2], dV_acc[nt][3]);
            }
        }
    }
}


// -----------------------------------------------------------------------------
// Query-owned backward dQ experiment: one CTA owns a 64-row query block for the
// full causal prefix and writes inverse-RoPE BF16 dQ directly into packed dQKV.
// -----------------------------------------------------------------------------

__device__ void stage_flash_attn_bwd_query_owner(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* dO, const float* attn_LSE, const float* attn_D,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* dqkv, int W, int T, uint8_t* smem
) {
    const int num_q_blocks = (T + 63) >> 6;
    const int bh_total = W * HEADS;
    const int total_tiles = bh_total * num_q_blocks;

    __nv_bfloat16* kb[2] = {
        reinterpret_cast<__nv_bfloat16*>(smem + 16),
        reinterpret_cast<__nv_bfloat16*>(smem + 16) + 64 * 64
    };
    __nv_bfloat16* vb[2] = {
        reinterpret_cast<__nv_bfloat16*>(smem + 16) + 2 * 64 * 64,
        reinterpret_cast<__nv_bfloat16*>(smem + 16) + 3 * 64 * 64
    };

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        // Heaviest causal query blocks first.
        const int q_block_rev = tile_id / bh_total;
        const int bh = tile_id - q_block_rev * bh_total;
        const int q_block = (num_q_blocks - 1) - q_block_rev;
        const int bw = bh / HEADS;
        const int head = bh - bw * HEADS;
        const int q_base = q_block * 64;

        const __nv_bfloat16* Q_bh = Q + bh * T * HEAD_DIM;
        const __nv_bfloat16* K_bh = K + bh * T * HEAD_DIM;
        const __nv_bfloat16* V_bh = V + bh * T * HEAD_DIM;
        const float* LSE_bh = attn_LSE + bh * T;
        const float* D_bh = attn_D + bh * T;

        // Stage Q and token-major dO once in the first K/V banks before K/V reuse.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = tid + i * BLOCK_THREADS;
            const int r = chunk >> 3;
            const int c = (chunk & 7) << 3;
            const int gq = q_base + r;
            const bool valid = gq < T;
            const __nv_bfloat16* pq = valid ? &Q_bh[gq * HEAD_DIM + c] : Q_bh;
            const __nv_bfloat16* pdo = valid ? &dO[(bw * T + gq) * WIDTH + head * HEAD_DIM + c] : dO;
            cp_async_cg_16_z(&kb[0][swizzle_64(r, c)], pq, valid);
            cp_async_cg_16_z(&vb[0][swizzle_64(r, c)], pdo, valid);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        uint32_t qf[4][4];
        uint32_t of[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int sr = warp_id * 16 + (lane & 15);
            const int sc = ks * 16 + ((lane >> 4) << 3);
            ldmatrix_x4(
                qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                &kb[0][swizzle_64(sr, sc)]
            );
            ldmatrix_x4(
                of[ks][0], of[ks][1], of[ks][2], of[ks][3],
                &vb[0][swizzle_64(sr, sc)]
            );
        }

        const int gr0 = q_base + warp_id * 16 + g_id;
        const int gr1 = gr0 + 8;
        const float lse0 = (gr0 < T) ? ldcg_f32(&LSE_bh[gr0]) : 0.0f;
        const float lse1 = (gr1 < T) ? ldcg_f32(&LSE_bh[gr1]) : 0.0f;
        const float d0v = (gr0 < T) ? ldcg_f32(&D_bh[gr0]) : 0.0f;
        const float d1v = (gr1 < T) ? ldcg_f32(&D_bh[gr1]) : 0.0f;

        float dx[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                dx[nt][r] = 0.0f;

        auto load_kv = [&](int stage, int kv_block) {
            const int k_base = kv_block * 64;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int chunk = tid + i * BLOCK_THREADS;
                const int r = chunk >> 3;
                const int c = (chunk & 7) << 3;
                const int gk = k_base + r;
                const bool valid = gk < T;
                const __nv_bfloat16* pk = valid ? &K_bh[gk * HEAD_DIM + c] : K_bh;
                const __nv_bfloat16* pv = valid ? &V_bh[gk * HEAD_DIM + c] : V_bh;
                cp_async_cg_16_z(&kb[stage][swizzle_64(r, c)], pk, valid);
                cp_async_cg_16_z(&vb[stage][swizzle_64(r, c)], pv, valid);
            }
            cp_async_commit();
        };

        __syncthreads();  // Fragments are in registers; banks can be reused for K/V.
        const int kv_end = q_block + 1;
        load_kv(0, 0);

        for (int kv_block = 0; kv_block < kv_end; ++kv_block) {
            const int cur = kv_block & 1;
            const int nxt = cur ^ 1;
            if (kv_block + 1 < kv_end) {
                load_kv(nxt, kv_block + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            const int k_base = kv_block * 64;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float ds[2][4];
                float dp[2][4];
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ds[j][r] = 0.0f;
                        dp[j][r] = 0.0f;
                    }

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t b0, b1;
                        const int sr = (2 * g + j) * 8 + (lane & 7);
                        const int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                        ldmatrix_x2(b0, b1, &kb[cur][swizzle_64(sr, sc)]);
                        mma_m16n8k16_bf16(
                            ds[j][0], ds[j][1], ds[j][2], ds[j][3],
                            qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                            b0, b1
                        );
                        ldmatrix_x2(b0, b1, &vb[cur][swizzle_64(sr, sc)]);
                        mma_m16n8k16_bf16(
                            dp[j][0], dp[j][1], dp[j][2], dp[j][3],
                            of[ks][0], of[ks][1], of[ks][2], of[ks][3],
                            b0, b1
                        );
                    }
                }

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int qr = (r < 2) ? gr0 : gr1;
                        const int kc = k_base + (2 * g + j) * 8 + 2 * t_in_g + (r & 1);
                        const float lse = (r < 2) ? lse0 : lse1;
                        const float delta = (r < 2) ? d0v : d1v;
                        ds[j][r] = (qr < T && kc <= qr)
                            ? expf(ds[j][r] * SM_SCALE - lse) * (dp[j][r] - delta)
                            : 0.0f;
                    }
                }

                const uint32_t a0 = pack_bf16x2(ds[0][0], ds[0][1]);
                const uint32_t a1 = pack_bf16x2(ds[0][2], ds[0][3]);
                const uint32_t a2 = pack_bf16x2(ds[1][0], ds[1][1]);
                const uint32_t a3 = pack_bf16x2(ds[1][2], ds[1][3]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(
                        b0, b1,
                        &kb[cur][swizzle_64(g * 16 + (lane & 15), nt * 8)]
                    );
                    mma_m16n8k16_bf16(
                        dx[nt][0], dx[nt][1], dx[nt][2], dx[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = nt * 8 + 2 * t_in_g;
            if (gr0 < T) {
                const int trig = gr0 * (HEAD_DIM / 2) + d0 / 2;
                const float cs = round_bf16_to_f32(__ldg(rope_cos + trig));
                const float sn = round_bf16_to_f32(__ldg(rope_sin + trig));
                stcg_u32(
                    dqkv + (bw * T + gr0) * QKV_DIM + head * HEAD_DIM + d0,
                    inv_rope_pair(
                        round_bf16_to_f32(dx[nt][0] * SM_SCALE),
                        round_bf16_to_f32(dx[nt][1] * SM_SCALE),
                        cs, sn
                    )
                );
            }
            if (gr1 < T) {
                const int trig = gr1 * (HEAD_DIM / 2) + d0 / 2;
                const float cs = round_bf16_to_f32(__ldg(rope_cos + trig));
                const float sn = round_bf16_to_f32(__ldg(rope_sin + trig));
                stcg_u32(
                    dqkv + (bw * T + gr1) * QKV_DIM + head * HEAD_DIM + d0,
                    inv_rope_pair(
                        round_bf16_to_f32(dx[nt][2] * SM_SCALE),
                        round_bf16_to_f32(dx[nt][3] * SM_SCALE),
                        cs, sn
                    )
                );
            }
        }
    }
}

}  // namespace hutter_l40s
