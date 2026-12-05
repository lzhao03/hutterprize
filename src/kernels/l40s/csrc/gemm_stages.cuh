#pragma once

#include "common.cuh"

namespace hutter_l40s {

// -----------------------------------------------------------------------------
// Preamble: cast all 17 FP32 weights -> BF16, zero all 17 FP32 dW + atomic
// scratch buffers, and count valid (non-ignore) target tokens across the batch.
// -----------------------------------------------------------------------------

__device__ __forceinline__ void cast_and_zero_matrix(
    const float* src_w, __nv_bfloat16* dst_w_bf16, float* dst_dw, int numel,
    int gtid, int gstride
) {
    for (int i = gtid; i < numel; i += gstride) {
        stcg_bf16(&dst_w_bf16[i], f32_to_bf16(ldcg_f32(&src_w[i])));
        stcg_f32(&dst_dw[i], 0.0f);
    }
}

__device__ void stage_preamble(const MegakernelArgs& args, int Mw) {
    const int gtid = blockIdx.x * BLOCK_THREADS + threadIdx.x;
    const int gstride = gridDim.x * BLOCK_THREADS;

    // 1. Cast tied embedding & all 4 physical blocks' 2D weights to BF16 and zero dW.
    cast_and_zero_matrix(args.emb_w, args.emb_w_bf16, args.d_emb_w, VOCAB * WIDTH, gtid, gstride);
    #pragma unroll
    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        cast_and_zero_matrix(
            args.blocks[b].qkv_w, args.blocks_bf16[b].qkv_w, args.blocks[b].d_qkv_w,
            QKV_DIM * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].out_w, args.blocks_bf16[b].out_w, args.blocks[b].d_out_w,
            WIDTH * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].up_w, args.blocks_bf16[b].up_w, args.blocks[b].d_up_w,
            MLP_DIM * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].dn_w, args.blocks_bf16[b].dn_w, args.blocks[b].d_dn_w,
            WIDTH * MLP_DIM, gtid, gstride
        );
    }

    // 2. Zero atomic accumulation scratch buffers (invariant maintained by consumers).
    const int scratch_elems = Mw * WIDTH;
    for (int i = gtid; i < scratch_elems; i += gstride) {
        stcg_f32(&args.d_h_norm[i], 0.0f);
        stcg_f32(&args.dQ_fp32[i], 0.0f);
    }

    // 3. Count valid targets y != -100 across the entire [B, T] batch.
    const int total_tokens = args.batch_size * args.seq_len;
    unsigned int local_valid = 0u;
    for (int i = gtid; i < total_tokens; i += gstride) {
        const int64_t id = ldcg_i64(&args.x[i]);
        const int64_t tgt = ldcg_i64(&args.y[i]);
        if (id < 0 || id >= VOCAB || (tgt != IGNORE_INDEX && (tgt < 0 || tgt >= VOCAB))) {
            __trap();
        }
        if (tgt != IGNORE_INDEX) {
            local_valid += 1u;
        }
    }
    // Warp-reduce then atomicAdd once per warp.
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 16);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 8);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 4);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 2);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 1);
    if ((threadIdx.x & 31) == 0 && local_valid > 0u) {
        atomicAdd(&args.sync->valid_count, local_valid);
    }
}

// -----------------------------------------------------------------------------
// Embedding forward: x[wave_tok_offset..+Mw] -> FP32 x_in[0] [Mw, 256]
// -----------------------------------------------------------------------------

__device__ void stage_embed_fwd(const MegakernelArgs& args, int wave_tok_offset, int Mw) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    for (int r = global_warp; r < Mw; r += total_warps) {
        int64_t tok = ldcg_i64(&args.x[wave_tok_offset + r]);
        const float* src = args.emb_w + tok * WIDTH + lane * 8;
        float* dst = args.x_in[0] + r * WIDTH + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            stcg_f32(&dst[j], ldcg_f32(&src[j]));
        }
    }
}

// -----------------------------------------------------------------------------
// Embedding backward: conflict-free byte-bucket scan accumulating dh -> d_emb_w
// -----------------------------------------------------------------------------

__device__ void stage_embed_bwd(
    const MegakernelArgs& args, int wave_tok_offset, int Mw, uint8_t* smem
) {
    uint8_t* s_toks = smem + 16;  // 4096 bytes for token chunk

    constexpr int CHUNK = 4096;
    const int tid = threadIdx.x;
    const int d0 = tid;
    const int d1 = tid + 128;

    for (int v = blockIdx.x; v < VOCAB; v += gridDim.x) {
        __syncthreads();

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int base = 0; base < Mw; base += CHUNK) {
            int len = min(CHUNK, Mw - base);
            for (int i = tid; i < len; i += BLOCK_THREADS) {
                s_toks[i] = static_cast<uint8_t>(ldcg_i64(&args.x[wave_tok_offset + base + i]));
            }
            __syncthreads();

            // Warp-convergent ballot scan: all 128 threads cooperatively read matching rows.
            for (int i0 = 0; i0 < len; i0 += 32) {
                int lane = tid & 31;
                int idx = i0 + lane;
                bool match = (idx < len) && (s_toks[idx] == static_cast<uint8_t>(v));
                uint32_t mask = __ballot_sync(0xffffffffu, match);
                while (mask != 0u) {
                    int bit = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    int row = base + i0 + bit;
                    acc0 += ldcg_f32(&args.dh[row * WIDTH + d0]);
                    acc1 += ldcg_f32(&args.dh[row * WIDTH + d1]);
                }
            }
            __syncthreads();
        }

        if (acc0 != 0.0f) atomicAdd(&args.d_emb_w[v * WIDTH + d0], acc0);
        if (acc1 != 0.0f) atomicAdd(&args.d_emb_w[v * WIDTH + d1], acc1);
    }
}

// -----------------------------------------------------------------------------
// LayerNorm forward: FP32 x [Mw, 256] -> BF16 y [Mw, 256] + FP32 mean/rstd
// -----------------------------------------------------------------------------

__device__ void stage_layernorm_fwd(
    const float* x, const float* gamma, const float* beta,
    __nv_bfloat16* y_bf16, float* mean_out, float* rstd_out,
    int Mw, bool save_stats
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    float g[8], b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        g[j] = __ldg(&gamma[lane * 8 + j]);
        b[j] = __ldg(&beta[lane * 8 + j]);
    }

    for (int r = global_warp; r < Mw; r += total_warps) {
        const float* x_row = x + r * WIDTH + lane * 8;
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
        if (save_stats && lane == 0) {
            stcg_f32(&mean_out[r], mean);
            stcg_f32(&rstd_out[r], rstd);
        }

        uint4 packed;
        packed.x = pack_bf16x2((v[0] - mean) * rstd * g[0] + b[0], (v[1] - mean) * rstd * g[1] + b[1]);
        packed.y = pack_bf16x2((v[2] - mean) * rstd * g[2] + b[2], (v[3] - mean) * rstd * g[3] + b[3]);
        packed.z = pack_bf16x2((v[4] - mean) * rstd * g[4] + b[4], (v[5] - mean) * rstd * g[5] + b[5]);
        packed.w = pack_bf16x2((v[6] - mean) * rstd * g[6] + b[6], (v[7] - mean) * rstd * g[7] + b[7]);
        stcg_u4(&y_bf16[r * WIDTH + lane * 8], packed);
    }
}

// -----------------------------------------------------------------------------
// Fused LayerNorm backward + residual add + optional BF16 cast of dh,
// zeroing d_h_norm in-place as it is consumed.
// -----------------------------------------------------------------------------

__device__ void stage_layernorm_bwd_res(
    float* dh_io, __nv_bfloat16* dY_bf16_out, float* d_h_norm,
    const float* x_saved, const float* mean_saved, const float* rstd_saved,
    const float* gamma, int Mw, bool add_residual, bool write_dy_bf16
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    float g[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        g[j] = __ldg(&gamma[lane * 8 + j]);
    }

    for (int r = global_warp; r < Mw; r += total_warps) {
        float mean = ldcg_f32(&mean_saved[r]);
        float rstd = ldcg_f32(&rstd_saved[r]);
        const float* x_row = x_saved + r * WIDTH + lane * 8;
        float* dy_row = d_h_norm + r * WIDTH + lane * 8;
        float* dh_row = dh_io + r * WIDTH + lane * 8;

        float xhat[8], dg[8];
        float sg = 0.0f;
        float sgx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float xv = ldcg_f32(&x_row[j]);
            float dyv = round_bf16_to_f32(ldcg_f32(&dy_row[j]));
            stcg_f32(&dy_row[j], 0.0f);  // Restore zero-invariant for next MLP bwd.
            xhat[j] = (xv - mean) * rstd;
            dg[j] = dyv * g[j];
            sg += dg[j];
            sgx += dg[j] * xhat[j];
        }
        float mean_g = warp_sum(sg) * (1.0f / static_cast<float>(WIDTH));
        float mean_gx = warp_sum(sgx) * (1.0f / static_cast<float>(WIDTH));

        float out[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dx = rstd * (dg[j] - mean_g - xhat[j] * mean_gx);
            if (add_residual) {
                dx += ldcg_f32(&dh_row[j]);
            }
            out[j] = dx;
            stcg_f32(&dh_row[j], dx);
        }
        if (write_dy_bf16) {
            uint4 packed;
            packed.x = pack_bf16x2(out[0], out[1]);
            packed.y = pack_bf16x2(out[2], out[3]);
            packed.z = pack_bf16x2(out[4], out[5]);
            packed.w = pack_bf16x2(out[6], out[7]);
            stcg_u4(&dY_bf16_out[r * WIDTH + lane * 8], packed);
        }
    }
}

// -----------------------------------------------------------------------------
// Fused QKV GEMM + bias + in-register RoPE -> [W, H, T, 64] Q, K, V
// Tile: BM=64, BN=64 (1 exact head!), BK=32, double-buffered SMEM = 16 KiB.
// -----------------------------------------------------------------------------

__device__ void stage_qkv_rope_fwd(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* W_qkv, const float* b_qkv,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int W, int T, uint8_t* smem
) {
    const int Mw = W * T;
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int num_n_tiles = QKV_DIM / 64;  // 12 (4 Q, 4 K, 4 V)
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;
    __nv_bfloat16* s_B1 = s_B0 + 64 * 32;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1 (32 rows each)
    const int warp_n = warp_id & 1;   // 0..1 (32 cols each)
    const int g_id = lane >> 2;       // 0..7
    const int t_in_g = lane & 3;      // 0..3

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        // Preload stage 0 (k_blk = 0): 64*32/8 = 256 16B chunks = 2 per thread for A and B.
        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row = chunk >> 2;                 // 0..63
                int col = (chunk & 3) << 3;           // 0, 8, 16, 24
                int gm = m_base + row;
                bool valid_m = gm < Mw;
                const __nv_bfloat16* src_a = valid_m ? &h_norm[gm * WIDTH + k_base + col] : h_norm;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row, col)], src_a, valid_m);

                const __nv_bfloat16* src_b = &W_qkv[(n_base + row) * WIDTH + k_base + col];
                cp_async_cg_16(&s_B[stage][swizzle_32(row, col)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = warp_n * 32 + nt * 8 + (lane & 7);
                    int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_B[cur][swizzle_32(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue: add bias, round to BF16, apply in-register RoPE to Q and K, store [W, H, T, 64].
        const int which = n_tile >> 2;  // 0=Q, 1=K, 2=V
        const int head = n_tile & 3;
        __nv_bfloat16* dst_base = (which == 0) ? Q : ((which == 1) ? K : V);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d_even = warp_n * 32 + nt * 8 + 2 * t_in_g;
            int c_even = n_base + d_even;
            float b0 = round_bf16_to_f32(__ldg(&b_qkv[c_even]));
            float b1 = round_bf16_to_f32(__ldg(&b_qkv[c_even + 1]));
            int pair_idx = d_even >> 1;

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                int r1 = r0 + 8;

                if (r0 < Mw) {
                    float e = round_bf16_to_f32(acc[mt][nt][0] + b0);
                    float o = round_bf16_to_f32(acc[mt][nt][1] + b1);
                    int bw = r0 / T;
                    int t0 = r0 - bw * T;
                    if (which < 2) {
                        float cs = round_bf16_to_f32(__ldg(&rope_cos[t0 * 32 + pair_idx]));
                        float sn = round_bf16_to_f32(__ldg(&rope_sin[t0 * 32 + pair_idx]));
                        float re = round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn);
                        float ro = round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs);
                        e = re;
                        o = ro;
                    }
                    stcg_u32(
                        &dst_base[((bw * HEADS + head) * T + t0) * HEAD_DIM + d_even],
                        pack_bf16x2(e, o)
                    );
                }
                if (r1 < Mw) {
                    float e = round_bf16_to_f32(acc[mt][nt][2] + b0);
                    float o = round_bf16_to_f32(acc[mt][nt][3] + b1);
                    int bw = r1 / T;
                    int t1 = r1 - bw * T;
                    if (which < 2) {
                        float cs = round_bf16_to_f32(__ldg(&rope_cos[t1 * 32 + pair_idx]));
                        float sn = round_bf16_to_f32(__ldg(&rope_sin[t1 * 32 + pair_idx]));
                        float re = round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn);
                        float ro = round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs);
                        e = re;
                        o = ro;
                    }
                    stcg_u32(
                        &dst_base[((bw * HEADS + head) * T + t1) * HEAD_DIM + d_even],
                        pack_bf16x2(e, o)
                    );
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused OutProj GEMM + bias + residual add: x_mid = x_in + BF16(O @ W_out^T + b_out)
// -----------------------------------------------------------------------------

__device__ void stage_out_proj_res_fwd(
    const __nv_bfloat16* attn_O, const __nv_bfloat16* W_out, const float* b_out,
    const float* x_in, float* x_mid, int Mw, uint8_t* smem
) {
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;
    __nv_bfloat16* s_B1 = s_B0 + 64 * 32;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row = chunk >> 2;
                int col = (chunk & 3) << 3;
                int gm = m_base + row;
                bool valid_m = gm < Mw;
                const __nv_bfloat16* src_a = valid_m ? &attn_O[gm * WIDTH + k_base + col] : attn_O;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row, col)], src_a, valid_m);
                const __nv_bfloat16* src_b = &W_out[(n_base + row) * WIDTH + k_base + col];
                cp_async_cg_16(&s_B[stage][swizzle_32(row, col)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = warp_n * 32 + nt * 8 + (lane & 7);
                    int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_B[cur][swizzle_32(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
            int c1 = c0 + 1;
            float b0 = round_bf16_to_f32(__ldg(&b_out[c0]));
            float b1 = round_bf16_to_f32(__ldg(&b_out[c1]));
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                int r1 = r0 + 8;
                if (r0 < Mw) {
                    float y0 = round_bf16_to_f32(acc[mt][nt][0] + b0);
                    float y1 = round_bf16_to_f32(acc[mt][nt][1] + b1);
                    stcg_f32(&x_mid[r0 * WIDTH + c0], ldcg_f32(&x_in[r0 * WIDTH + c0]) + y0);
                    stcg_f32(&x_mid[r0 * WIDTH + c1], ldcg_f32(&x_in[r0 * WIDTH + c1]) + y1);
                }
                if (r1 < Mw) {
                    float y0 = round_bf16_to_f32(acc[mt][nt][2] + b0);
                    float y1 = round_bf16_to_f32(acc[mt][nt][3] + b1);
                    stcg_f32(&x_mid[r1 * WIDTH + c0], ldcg_f32(&x_in[r1 * WIDTH + c0]) + y0);
                    stcg_f32(&x_mid[r1 * WIDTH + c1], ldcg_f32(&x_in[r1 * WIDTH + c1]) + y1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused OutProj backward + D = rowsum(dO * O) for FlashAttention-2 backward.
// dO [Mw, 256] = BF16(dY_bf16 [Mw, 256] @ W_out [256, 256])
// -----------------------------------------------------------------------------

__device__ void stage_out_proj_bwd_d(
    const __nv_bfloat16* dY_bf16, const __nv_bfloat16* W_out, const __nv_bfloat16* attn_O,
    __nv_bfloat16* dO, float* attn_D, int W, int T, uint8_t* smem
) {
    const int Mw = W * T;
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4 heads!
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;  // [BK=32, BN=64] with swizzle_64
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    float* s_D_part = reinterpret_cast<float*>(s_B1 + 32 * 64);  // [64][2] = 512 B
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;  // head index 0..3
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row_a = chunk >> 2;
                int col_a = (chunk & 3) << 3;
                int gm = m_base + row_a;
                bool valid_m = gm < Mw;
                const __nv_bfloat16* src_a = valid_m ? &dY_bf16[gm * WIDTH + k_base + col_a] : dY_bf16;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row_a, col_a)], src_a, valid_m);

                int row_b = chunk >> 3;        // 0..31 (K)
                int col_b = (chunk & 7) << 3;  // 0..56 (N)
                const __nv_bfloat16* src_b = &W_out[(k_base + row_b) * WIDTH + n_base + col_b];
                cp_async_cg_16(&s_B[stage][swizzle_64(row_b, col_b)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = ks * 16 + (lane & 15);
                    int sc = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Write BF16 dO and accumulate D[r] = sum_{d=0..63} dO[r, d] * O[r, d] for this head.
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int lr0 = warp_m * 32 + mt * 16 + g_id;
            int lr1 = lr0 + 8;
            int gr0 = m_base + lr0;
            int gr1 = m_base + lr1;
            float sum0 = 0.0f;
            float sum1 = 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
                if (gr0 < Mw) {
                    float d0 = round_bf16_to_f32(acc[mt][nt][0]);
                    float d1 = round_bf16_to_f32(acc[mt][nt][1]);
                    stcg_u32(&dO[gr0 * WIDTH + c0], pack_bf16x2(d0, d1));
                    float o0 = ldcg_bf16_as_f32(&attn_O[gr0 * WIDTH + c0]);
                    float o1 = ldcg_bf16_as_f32(&attn_O[gr0 * WIDTH + c0 + 1]);
                    sum0 += d0 * o0 + d1 * o1;
                }
                if (gr1 < Mw) {
                    float d2 = round_bf16_to_f32(acc[mt][nt][2]);
                    float d3 = round_bf16_to_f32(acc[mt][nt][3]);
                    stcg_u32(&dO[gr1 * WIDTH + c0], pack_bf16x2(d2, d3));
                    float o2 = ldcg_bf16_as_f32(&attn_O[gr1 * WIDTH + c0]);
                    float o3 = ldcg_bf16_as_f32(&attn_O[gr1 * WIDTH + c0 + 1]);
                    sum1 += d2 * o2 + d3 * o3;
                }
            }
            sum0 = subwarp4_sum(sum0);
            sum1 = subwarp4_sum(sum1);
            if (t_in_g == 0) {
                s_D_part[lr0 * 2 + warp_n] = sum0;
                s_D_part[lr1 * 2 + warp_n] = sum1;
            }
        }
        __syncthreads();

        if (tid < 64) {
            int gr = m_base + tid;
            if (gr < Mw) {
                int bw = gr / T;
                int t = gr - bw * T;
                float D_val = s_D_part[tid * 2 + 0] + s_D_part[tid * 2 + 1];
                stcg_f32(&attn_D[(bw * HEADS + n_tile) * T + t], D_val);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused inverse RoPE on (dQ_fp32, dK) + pack (dQ, dK, dV) -> dQKV [Mw, 768] BF16,
// zeroing dQ_fp32 in-place to restore zero-invariant.
// -----------------------------------------------------------------------------

template <bool DirectKV>
__device__ void stage_rope_bwd_pack(
    float* dQ_fp32, const __nv_bfloat16* dK, const __nv_bfloat16* dV,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* dQKV, int W, int T
) {
    const int Mw = W * T;
    const int total_pairs = Mw * (WIDTH / 2);  // Mw * 128
    const int gtid = blockIdx.x * BLOCK_THREADS + threadIdx.x;
    const int gstride = gridDim.x * BLOCK_THREADS;

    for (int idx = gtid; idx < total_pairs; idx += gstride) {
        int row = idx >> 7;        // 0..Mw-1
        int rem = idx & 127;       // 0..127 (4 heads * 32 pairs)
        int head = rem >> 5;       // 0..3
        int p = rem & 31;          // 0..31
        int bw = row / T;
        int t = row - bw * T;
        int bhtd = ((bw * HEADS + head) * T + t) * HEAD_DIM + 2 * p;

        float dqe = round_bf16_to_f32(ldcg_f32(&dQ_fp32[bhtd]));
        float dqo = round_bf16_to_f32(ldcg_f32(&dQ_fp32[bhtd + 1]));
        stcg_f32(&dQ_fp32[bhtd], 0.0f);
        stcg_f32(&dQ_fp32[bhtd + 1], 0.0f);

        float cs = round_bf16_to_f32(__ldg(&rope_cos[t * 32 + p]));
        float sn = round_bf16_to_f32(__ldg(&rope_sin[t * 32 + p]));

        int dst_col = head * HEAD_DIM + 2 * p;
        stcg_u32(&dQKV[row * QKV_DIM + 0 * WIDTH + dst_col], inv_rope_pair(dqe, dqo, cs, sn));
        if constexpr (!DirectKV) {
            float dke = ldcg_bf16_as_f32(&dK[bhtd]);
            float dko = ldcg_bf16_as_f32(&dK[bhtd + 1]);
            uint32_t dv_pair = ldcg_u32(reinterpret_cast<const uint32_t*>(&dV[bhtd]));
            stcg_u32(&dQKV[row * QKV_DIM + 1 * WIDTH + dst_col], inv_rope_pair(dke, dko, cs, sn));
            stcg_u32(&dQKV[row * QKV_DIM + 2 * WIDTH + dst_col], dv_pair);
        }
    }
}

// -----------------------------------------------------------------------------
// General backward GEMM: C [M, 256] (FP32) = A [M, K] (BF16) @ W [K, 256] (BF16)
// Used for d_h_norm = dQKV @ W_qkv (K=768) and d_h_norm = dLogits @ W_emb (K=256).
// -----------------------------------------------------------------------------

template <int K_DIM>
__device__ void stage_gemm_a_w_fp32(
    const __nv_bfloat16* A, const __nv_bfloat16* W_mat, float* C,
    int M, uint8_t* smem
) {
    const int num_m_tiles = (M + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_a = chunk >> 2;
                int col_a = (chunk & 3) << 3;
                int gm = m_base + row_a;
                bool valid_m = gm < M;
                const __nv_bfloat16* src_a = valid_m ? &A[gm * K_DIM + k_base + col_a] : A;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row_a, col_a)], src_a, valid_m);

                int row_b = chunk >> 3;
                int col_b = (chunk & 7) << 3;
                const __nv_bfloat16* src_b = &W_mat[(k_base + row_b) * WIDTH + n_base + col_b];
                cp_async_cg_16(&s_B[stage][swizzle_64(row_b, col_b)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = K_DIM / 32;
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = ks * 16 + (lane & 15);
                    int sc = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                int r1 = r0 + 8;
                if (r0 < M) {
                    stcg_f32(&C[r0 * WIDTH + c0], acc[mt][nt][0]);
                    stcg_f32(&C[r0 * WIDTH + c0 + 1], acc[mt][nt][1]);
                }
                if (r1 < M) {
                    stcg_f32(&C[r1 * WIDTH + c0], acc[mt][nt][2]);
                    stcg_f32(&C[r1 * WIDTH + c0 + 1], acc[mt][nt][3]);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Split-K weight gradient GEMM: C [M_OUT, 256] += A^T [M_OUT, K] @ B [K, 256].
// FP32 dW accumulation intentionally differs from PyTorch autograd accumulation order.
// A is [K, M_OUT] row-major BF16, B is [K, 256] row-major BF16, C is FP32.
// Used for dW_emb (M_OUT=256), dW_out (M_OUT=256), dW_qkv (M_OUT=768).
// -----------------------------------------------------------------------------

template <int M_OUT>
__device__ void stage_gemm_at_b_accum(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
    int K_total, int split_k, uint8_t* smem
) {
    constexpr int num_m_tiles = M_OUT / 64;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    constexpr int mn_tiles = num_m_tiles * num_n_tiles;
    const int k_blocks_total = (K_total + 31) >> 5;
    const int eff_splits = max(1, min(split_k, k_blocks_total));
    const int total_tiles = mn_tiles * eff_splits;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 32 * 64;
    __nv_bfloat16* s_B0 = s_A1 + 32 * 64;
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int sk = tile_id / mn_tiles;
        int rem = tile_id - sk * mn_tiles;
        int m_tile = rem / num_n_tiles;
        int n_tile = rem - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        int kb_start = (sk * k_blocks_total) / eff_splits;
        int kb_end = ((sk + 1) * k_blocks_total) / eff_splits;
        if (kb_start >= kb_end) continue;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int kb) {
            int k_base = kb * 32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row_k = chunk >> 3;               // 0..31
                int col = (chunk & 7) << 3;           // 0..56
                int gk = k_base + row_k;
                bool valid_k = gk < K_total;
                const __nv_bfloat16* src_a = valid_k ? &A[gk * M_OUT + m_base + col] : A;
                const __nv_bfloat16* src_b = valid_k ? &B[gk * WIDTH + n_base + col] : B;
                cp_async_cg_16_z(&s_A[stage][swizzle_64(row_k, col)], src_a, valid_k);
                cp_async_cg_16_z(&s_B[stage][swizzle_64(row_k, col)], src_b, valid_k);
            }
            cp_async_commit();
        };

        load_stage(0, kb_start);

        for (int kb = kb_start; kb < kb_end; ++kb) {
            int cur = (kb - kb_start) & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < kb_end) {
                load_stage(nxt, kb + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sk_idx = ks * 16 + (lane & 7) + ((lane >> 4) << 3);
                    int sm_idx = warp_m * 32 + mt * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_64(sk_idx, sm_idx)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sk_idx = ks * 16 + (lane & 15);
                    int sn_idx = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sk_idx, sn_idx)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
                atomicAdd(&C[r0 * WIDTH + c0], acc[mt][nt][0]);
                atomicAdd(&C[r0 * WIDTH + c0 + 1], acc[mt][nt][1]);
                atomicAdd(&C[r1 * WIDTH + c0], acc[mt][nt][2]);
                atomicAdd(&C[r1 * WIDTH + c0 + 1], acc[mt][nt][3]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Final LayerNorm + Tied LM Head GEMM + Exact Cross-Entropy Loss + dLogits
// Tile: BM=16, N=256 (all 256 byte logits computed & consumed in SMEM!).
// SMEM = 8 KiB (s_h) + 16 KiB (s_W reused as FP32 s_logits) = 24 KiB.
// -----------------------------------------------------------------------------

__device__ void stage_lm_head_ce_fwd(
    const MegakernelArgs& args, int wave_tok_offset, int Mw, float inv_valid, uint8_t* smem
) {
    const int num_tiles = (Mw + 15) >> 4;

    __nv_bfloat16* s_h = reinterpret_cast<__nv_bfloat16*>(smem + 16);     // [16, 256] = 8 KiB
    __nv_bfloat16* s_W = s_h + 16 * 256;                                  // [256, 32] = 16 KiB
    float* s_logits = reinterpret_cast<float*>(s_W);                      // [16, 256] FP32 = 16 KiB (overlaps s_W)
    float* s_loss = reinterpret_cast<float*>(smem + 16 + 8192 + 16384);   // 16 floats = 64 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    float ln_g[8], ln_b[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ln_g[j] = __ldg(&args.norm_w[lane * 8 + j]);
        ln_b[j] = __ldg(&args.norm_b[lane * 8 + j]);
    }

    for (int m_tile = blockIdx.x; m_tile < num_tiles; m_tile += gridDim.x) {
        __syncthreads();

        int m_base = m_tile * 16;

        // 1. Fused Final LayerNorm on 16 rows -> L2 h_norm_final & SMEM s_h.
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lr = it * 4 + warp_id;  // 0..15
            int gr = m_base + lr;
            if (gr < Mw) {
                const float* x_row = args.h_final + gr * WIDTH + lane * 8;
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
                    stcg_f32(&args.final_mean[gr], mean);
                    stcg_f32(&args.final_rstd[gr], rstd);
                }
                uint4 packed;
                packed.x = pack_bf16x2((v[0] - mean) * rstd * ln_g[0] + ln_b[0], (v[1] - mean) * rstd * ln_g[1] + ln_b[1]);
                packed.y = pack_bf16x2((v[2] - mean) * rstd * ln_g[2] + ln_b[2], (v[3] - mean) * rstd * ln_g[3] + ln_b[3]);
                packed.z = pack_bf16x2((v[4] - mean) * rstd * ln_g[4] + ln_b[4], (v[5] - mean) * rstd * ln_g[5] + ln_b[5]);
                packed.w = pack_bf16x2((v[6] - mean) * rstd * ln_g[6] + ln_b[6], (v[7] - mean) * rstd * ln_g[7] + ln_b[7]);
                stcg_u4(&args.h_norm_final[gr * WIDTH + lane * 8], packed);
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = packed;
            } else {
                uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = zero;
            }
        }
        __syncthreads();

        // 2. Tied LM Head GEMM: logits [16, 256] = s_h [16, 256] @ emb_w_bf16 [256, 256]^T.
        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[nt][r] = 0.0f;

        const int n_base = warp_id * 64;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            int k_base = kb * 32;
            // Load emb_w_bf16 [256, 32] -> s_W (1024 chunks of 16B = 8 per thread).
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_w = chunk >> 2;         // 0..255
                int col_w = (chunk & 3) << 3;   // 0, 8, 16, 24
                cp_async_cg_16(&s_W[swizzle_32(row_w, col_w)], &args.emb_w_bf16[row_w * WIDTH + k_base + col_w]);
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0, a1, a2, a3;
                int sr = lane & 15;
                int sc = k_base + ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_h[swizzle_256(sr, sc)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int wr = n_base + nt * 8 + (lane & 7);
                    int wc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_W[swizzle_32(wr, wc)]);
                    mma_m16n8k16_bf16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
            __syncthreads();
        }

        // 3. Store BF16-rounded logits into s_logits [16, 256] (and optional logits_out).
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_base + nt * 8 + 2 * t_in_g;
            int lr0 = g_id;
            int lr1 = g_id + 8;
            float v0 = round_bf16_to_f32(acc[nt][0]);
            float v1 = round_bf16_to_f32(acc[nt][1]);
            float v2 = round_bf16_to_f32(acc[nt][2]);
            float v3 = round_bf16_to_f32(acc[nt][3]);
            s_logits[lr0 * VOCAB + c0] = v0;
            s_logits[lr0 * VOCAB + c0 + 1] = v1;
            s_logits[lr1 * VOCAB + c0] = v2;
            s_logits[lr1 * VOCAB + c0 + 1] = v3;
            if (args.logits_out != nullptr) {
                int gr0 = m_base + lr0;
                int gr1 = m_base + lr1;
                if (gr0 < Mw) {
                    stcg_u32(
                        &args.logits_out[(wave_tok_offset + gr0) * VOCAB + c0],
                        pack_bf16x2(v0, v1)
                    );
                }
                if (gr1 < Mw) {
                    stcg_u32(
                        &args.logits_out[(wave_tok_offset + gr1) * VOCAB + c0],
                        pack_bf16x2(v2, v3)
                    );
                }
            }
        }
        __syncthreads();

        // 4. Exact FP32 Softmax + Cross-Entropy + dLogits (16 subwarps of 8 threads).
        const int lr = tid >> 3;        // 0..15
        const int sl = tid & 7;         // 0..7
        const int gr = m_base + lr;
        const int v_base = sl * 32;

        float row_loss = 0.0f;
        if (gr < Mw) {
            int64_t tgt = ldcg_i64(&args.y[wave_tok_offset + gr]);
            if (tgt != IGNORE_INDEX && tgt >= 0 && tgt < VOCAB) {
                float local_max = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    local_max = fmaxf(local_max, s_logits[lr * VOCAB + v_base + j]);
                }
                float row_max = subwarp8_max(local_max);

                float local_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    local_sum += expf(s_logits[lr * VOCAB + v_base + j] - row_max);
                }
                float sum_exp = subwarp8_sum(local_sum);
                float lse = row_max + logf(sum_exp);
                if (sl == 0) {
                    row_loss = lse - s_logits[lr * VOCAB + static_cast<int>(tgt)];
                }

                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int vb = v_base + q * 8;
                    float g_out[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int vc = vb + j;
                        float p = expf(s_logits[lr * VOCAB + vc] - lse);
                        float sub = (vc == static_cast<int>(tgt)) ? 1.0f : 0.0f;
                        g_out[j] = (p - sub) * inv_valid;
                    }
                    uint4 packed;
                    packed.x = pack_bf16x2(g_out[0], g_out[1]);
                    packed.y = pack_bf16x2(g_out[2], g_out[3]);
                    packed.z = pack_bf16x2(g_out[4], g_out[5]);
                    packed.w = pack_bf16x2(g_out[6], g_out[7]);
                    stcg_u4(&args.dLogits[gr * VOCAB + vb], packed);
                }
            } else {
                uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    stcg_u4(&args.dLogits[gr * VOCAB + v_base + q * 8], zero);
                }
            }
        }
        if (sl == 0) {
            s_loss[lr] = row_loss;
        }
        __syncthreads();

        if (tid == 0) {
            float cta_loss = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                cta_loss += s_loss[r];
            }
            if (cta_loss != 0.0f) {
                atomicAdd(&args.sync->loss_sum, cta_loss);
            }
        }
    }
}

}  // namespace hutter_l40s
