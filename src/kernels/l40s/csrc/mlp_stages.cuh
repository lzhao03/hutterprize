#pragma once

#include "common.cuh"
#include "cutlass_queue_dx.cuh"
#include "gemm_stages.cuh"
#include "mlp_grad_stages.cuh"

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

// Independent up/down projection tiles. Each CTA owns 64 rows and 64 output
// channels, streaming 64 reduction channels at a time through two shared slots.
template <int In, int Out, class Store>
__device__ void stage_mlp_projection_fwd(
    const __nv_bfloat16* input, const __nv_bfloat16* weight, const float* bias,
    int rows, uint8_t* smem, Store store
) {
    constexpr int tile = 64;
    static_assert(In % tile == 0 && Out % tile == 0);
    auto* a = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    auto* b = a + 2 * tile * tile;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = (warp >> 1) * 32;
    const int warp_col = (warp & 1) * 32;
    const int tiles = ((rows + tile - 1) / tile) * (Out / tile);

    for (int id = blockIdx.x; id < tiles; id += gridDim.x) {
        const int first_row = (id / (Out / tile)) * tile;
        const int first_col = (id % (Out / tile)) * tile;
        float acc[2][4][4] = {};
        auto load = [&](int panel) {
            int slot = (panel & 1) * tile * tile;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int chunk = i * BLOCK_THREADS + threadIdx.x;
                int r = chunk >> 3;
                int c = (chunk & 7) << 3;
                int k = panel * tile + c;
                bool valid = first_row + r < rows;
                const auto* src = valid ? input + (first_row + r) * In + k : input;
                int addr = slot + swizzle_64(r, c);
                cp_async_cg_16_z(a + addr, src, valid);
                cp_async_cg_16(b + addr, weight + (first_col + r) * In + k);
            }
            cp_async_commit();
        };
        load(0);
        #pragma unroll 1
        for (int panel = 0; panel < In / tile; ++panel) {
            if (panel + 1 < In / tile) {
                load(panel + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
            int slot = (panel & 1) * tile * tile;
            #pragma unroll
            for (int k = 0; k < tile; k += 16) {
                uint32_t af[2][4];
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int r = warp_row + m * 16 + (lane & 15);
                    int c = k + ((lane >> 4) << 3);
                    ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3],
                                a + slot + swizzle_64(r, c));
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t b0, b1;
                    int r = warp_col + n * 8 + (lane & 7);
                    int c = k + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, b + slot + swizzle_64(r, c));
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        mma_m16n8k16_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                          af[m][0], af[m][1], af[m][2], af[m][3], b0, b1);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int col = first_col + warp_col + n * 8 + 2 * (lane & 3);
            float b0 = round_bf16_to_f32(__ldg(bias + col));
            float b1 = round_bf16_to_f32(__ldg(bias + col + 1));
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int row = first_row + warp_row + m * 16 + (lane >> 2) + half * 8;
                    if (row < rows) {
                        float y0 = round_bf16_to_f32(acc[m][n][2 * half] + b0);
                        float y1 = round_bf16_to_f32(acc[m][n][2 * half + 1] + b1);
                        store(row * Out + col, y0, y1);
                    }
                }
            }
        }
    }
}

__device__ void stage_mlp_up_gelu_fwd(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* W_up, const float* bias,
    __nv_bfloat16* pre, __nv_bfloat16* act, int Mw, uint8_t* smem
) {
    stage_mlp_projection_fwd<WIDTH, MLP_DIM>(h_norm, W_up, bias, Mw, smem,
        [=](int i, float z0, float z1) {
            stcg_u32(pre + i, pack_bf16x2(z0, z1));
            stcg_u32(act + i, pack_bf16x2(gelu_exact(z0), gelu_exact(z1)));
        });
}

__device__ void stage_mlp_down_res_fwd(
    const __nv_bfloat16* act, const __nv_bfloat16* W_dn, const float* bias,
    const float* residual, float* x_out, int Mw, uint8_t* smem
) {
    stage_mlp_projection_fwd<MLP_DIM, WIDTH>(act, W_dn, bias, Mw, smem,
        [=](int i, float y0, float y1) {
            stcg_f32(x_out + i, ldcg_f32(residual + i) + y0);
            stcg_f32(x_out + i + 1, ldcg_f32(residual + i + 1) + y1);
        });
}

// -----------------------------------------------------------------------------
// Fused MLP backward computes or loads BF16 preactivations, then forms
// GELU activations and derivatives and accumulates dW_dn and dW_up per split.
// MaterializeDz stores BF16 dZ for the dX owner; otherwise dX uses atomics.
// Tile: BE=32, BM=16, m_splits <= 8 -> up to 256 useful CTAs.
// -----------------------------------------------------------------------------

// The compute warps use named barrier 1 for exchanged fragments. A fifth
// warp waits on barriers 2..4 for reusable slots. Each slot's mbarrier is
// completed asynchronously by all 32 loader lanes after their copies finish.
template <int Slots, int ComputeWarps>
__device__ __forceinline__ void stage_mlp_operand_loader(
    const __nv_bfloat16* dy, const __nv_bfloat16* x, __nv_bfloat16* slots,
    uint64_t* ready, int chunk_start, int panel_count, int rows
) {
    const int lane = threadIdx.x & 31;
    for (int panel = 0; panel < panel_count; ++panel) {
        const int slot = panel % Slots;
        if (panel >= Slots) {
            asm volatile("barrier.sync %0, %1;" :: "r"(2 + slot), "n"((ComputeWarps + 1) * 32) : "memory");
        }
        auto* dst = slots + slot * 16 * WIDTH;
        const auto* src = (panel & 1) ? x : dy;
        const int first_row = (chunk_start + panel / 2) * 16;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int row = first_row + r;
            const int col = lane * 8;
            const bool valid = row < rows;
            cp_async_cg_16_z(dst + swizzle_256(r, col),
                             valid ? src + row * WIDTH + col : src, valid);
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];"
                     :: "r"(smem_u32(ready + slot)) : "memory");
    }
}

__device__ __forceinline__ unsigned long long slab_timestamp() {
    unsigned long long timestamp;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp) :: "memory");
    return timestamp;
}

__device__ __forceinline__ unsigned slab_smid() {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm;
}

template <bool Trace, bool Queued>
__device__ inline void publish_mlp_slab(
    int group, int chunks, int contribution, unsigned* counts,
    const __nv_bfloat16* dz, const __nv_bfloat16* w_up, __nv_bfloat16* dx,
    int rows, uint8_t* dx_smem, unsigned long long* trace, unsigned* queue_tail, unsigned* ready_ids
) {
    const int band_count = MLP_DIM / 32;
    const unsigned required = band_count * min(4, chunks - 4 * group);
    bool elected = false;
    if (threadIdx.x == 0) {
        unsigned prev;
        // The caller's preceding CTA barrier publishes every lane's dZ writes to lane 0.
        // The device-wide acquire/release chain joins partial bands and token splits.
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                     : "=r"(prev) : "l"(counts + group), "r"(contribution) : "memory");
        elected = prev + contribution == required;
        if (elected) {
            if constexpr (Queued) {
                const unsigned ticket = atomicAdd(queue_tail, 1u);
                if constexpr (Trace) {
                    trace[10 * group] = slab_timestamp();
                    trace[10 * group + 1] = blockIdx.x;
                    trace[10 * ((rows + 63) / 64) + 5 * group] = slab_smid();
                }
                // The release makes this group's joined dZ writes available to all four consumers.
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(ready_ids + ticket), "r"(group + 1) : "memory");
            } else if constexpr (Trace) {
                trace[2 * group] = slab_timestamp();
                trace[2 * ((rows + 63) / 64) + group] = blockIdx.x;
            }
        }
    }
    if constexpr (Queued) return;
    // Convey the election and the acquired dZ writes to the other consumer warps.
    if (__syncthreads_or(elected)) {
        stage_gemm_a_w_fp32<MLP_DIM, true>(dz, w_up, dx, rows, dx_smem, group);
        if constexpr (Trace) {
            __syncthreads();
            if (threadIdx.x == 0) trace[2 * group + 1] = slab_timestamp();
        }
    }
}

template <bool Trace, bool Cutlass>
__device__ inline void stage_slab_queue_dx(
    const __nv_bfloat16* dz, const __nv_bfloat16* w_up, __nv_bfloat16* dx, int rows, uint8_t* smem,
    const unsigned* ready_ids, int consumer_rank, int consumers, unsigned long long* trace
) {
    constexpr int quadrants = WIDTH / 64;
    const int groups = (rows + 63) / 64;
    auto* shared_group = reinterpret_cast<unsigned*>(smem);  // The GEMM scratch starts at smem + 16.
    for (int ticket = consumer_rank; ticket < groups * quadrants; ticket += consumers) {
        const int quadrant = ticket % quadrants;
        if (threadIdx.x == 0) {
            unsigned token;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(token) : "l"(ready_ids + ticket / quadrants) : "memory");
                if (token == 0) __nanosleep(64);
            } while (token == 0);
            *shared_group = token - 1;
            if constexpr (Trace) {
                trace[10 * (token - 1) + 2 + 2 * quadrant] = slab_timestamp();
                trace[10 * groups + 5 * (token - 1) + 1 + quadrant] = slab_smid();
            }
        }
        __syncthreads();
        const int group = static_cast<int>(*shared_group);
        if constexpr (Cutlass) {
#ifdef HUTTER_L40S_CUTLASS
            // Bytes 0..15 hold the published ticket ID. Retire the epilogue
            // before the same block reuses this storage for its next ticket.
            stage_cutlass_dx_tile<64>(dz, w_up, dx, rows, group, quadrant, smem + 16);
            __syncthreads();
#else
            static_assert(!Cutlass, "CUTLASS queue requires the CUTLASS-enabled extension");
#endif
        } else {
            stage_gemm_a_w_fp32<MLP_DIM, false, true>(dz, w_up, dx, rows, smem, group * quadrants + quadrant);
        }
        if constexpr (Trace) {
            __syncthreads();
            if (threadIdx.x == 0) trace[10 * group + 3 + 2 * quadrant] = slab_timestamp();
        }
    }
}

// The split reducer reads [128x128 output tile, token split, row, column].
template <bool SplitPartials128, int N>
__device__ __forceinline__ void store_mlp_weight_pair(
    float* dst, int row, int col, int split, int splits, float a, float b
) {
    if constexpr (SplitPartials128) {
        constexpr int tile = 128;
        int tile_id = (row / tile) * (N / tile) + col / tile;
        float* pair = dst + (tile_id * splits + split) * tile * tile + (row % tile) * tile + col % tile;
        asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" :: "l"(pair), "f"(a), "f"(b) : "memory");
    } else {
        atomicAdd(dst + row * N + col, a);
        atomicAdd(dst + row * N + col + 1, b);
    }
}

template <bool MaterializeDz = false, bool SavedPre = false, int OperandSlots = 0,
          bool DedicatedLoader = false, bool ParkedWarp = false, int ComputeWarps = 4,
          bool Ready64 = false, bool Trace = false, bool Queued = false, bool SplitPartials128 = false>
__device__ void stage_mlp_bwd_fused(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* dY_bf16,
    const __nv_bfloat16* W_up, const float* b_up,
    const __nv_bfloat16* W_dn,
    float* d_h_norm, float* dW_up, float* dW_dn,
    int Mw, uint8_t* smem, __nv_bfloat16* dz = nullptr,
    const __nv_bfloat16* saved_pre = nullptr, unsigned* slab_counts = nullptr,
    __nv_bfloat16* slab_dx = nullptr, unsigned long long* slab_trace = nullptr,
    unsigned* queue_tail = nullptr, unsigned* ready_ids = nullptr, int producer_blocks = 0
) {
    static_assert(!Ready64 || (MaterializeDz && SavedPre && OperandSlots == 2 &&
                              !DedicatedLoader && !ParkedWarp && ComputeWarps == 4));
    static_assert(!(Trace || Queued) || Ready64);
    static_assert(ComputeWarps == 4 || (ComputeWarps == 3 && SavedPre && MaterializeDz &&
                                         OperandSlots == 2 && (DedicatedLoader || ParkedWarp)));
    static_assert(!(DedicatedLoader && ParkedWarp));
    constexpr int COMPUTE_THREADS = ComputeWarps * 32;
    constexpr int WIDTH_CHUNKS = WIDTH / 16;
    constexpr int CHUNKS_PER_WARP = (WIDTH_CHUNKS + ComputeWarps - 1) / ComputeWarps;
    static_assert(!(DedicatedLoader || ParkedWarp) ||
                  (SavedPre && MaterializeDz && (OperandSlots == 2 || OperandSlots == 3) && BLOCK_THREADS == 128));
    static_assert(OperandSlots == 0 || (SavedPre && MaterializeDz && OperandSlots >= 2 && OperandSlots <= 4));
    constexpr bool merge_operand_barriers = OperandSlots == 2 && ComputeWarps == 4 && !DedicatedLoader && !ParkedWarp;
    static_assert(!SplitPartials128 || (SavedPre && MaterializeDz && merge_operand_barriers && !Ready64));
    constexpr int NUM_E_TILES = MLP_DIM / 32;  // 32
    constexpr int PANEL_ELEMENTS = 16 * WIDTH;
    const int num_m_chunks = (Mw + 15) >> 4;
    const int m_splits = SplitPartials128 ? mlp_dw_splits(Mw) : max(1, min(8, num_m_chunks));
    const int total_tiles = NUM_E_TILES * m_splits;

    __nv_bfloat16* s_W_up = reinterpret_cast<__nv_bfloat16*>(smem + 16);  // [32, 256] = 16 KiB
    // The ring variants reuse the unused W_up region for operand storage.
    __nv_bfloat16* s_W_dn = s_W_up + (OperandSlots ? 0 : 32 * WIDTH);     // [256, 32] = 16 KiB
    __nv_bfloat16* s_tok = s_W_dn + WIDTH * 32;                           // 8 KiB per panel
    __nv_bfloat16* s_act = s_tok + (OperandSlots ? OperandSlots : 1) * PANEL_ELEMENTS;
    __nv_bfloat16* s_dpre = s_act + 16 * 32;                              // [16, 32]  = 1 KiB
    __nv_bfloat16* s_pre = s_dpre + 16 * 32;                              // split-partials only

    auto* ready = reinterpret_cast<uint64_t*>(s_dpre + 16 * 32);
    const int tid = threadIdx.x;
    if constexpr (ParkedWarp) {
        if (tid >= COMPUTE_THREADS) return;
    }
    auto consumer_sync = []() {
        if constexpr (DedicatedLoader || ParkedWarp) {
            asm volatile("barrier.sync 1, %0;" :: "n"(ComputeWarps * 32) : "memory");
        } else {
            __syncthreads();
        }
    };
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int warp_d_base = warp_id * 64;
    auto width_chunk = [=](int i) {
        if constexpr (ComputeWarps == 3) return warp_id + i * ComputeWarps;
        return warp_id * CHUNKS_PER_WARP + i;
    };

    const int producer_stride = Queued ? producer_blocks : static_cast<int>(gridDim.x);
    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += producer_stride) {
        if constexpr (DedicatedLoader) {
            __syncthreads();  // Previous tile has retired its readiness barriers.
            if (tid < OperandSlots) {
                asm volatile("mbarrier.init.shared.b64 [%0], 32;" :: "r"(smem_u32(ready + tid)) : "memory");
            }
            __syncthreads();
        } else {
            consumer_sync();
        }

        // The queued producer cohort sees all expansion bands of earlier token splits first.
        int e_tile = Queued ? tile_id % NUM_E_TILES : tile_id / m_splits;
        int ms = Queued ? tile_id / NUM_E_TILES : tile_id - e_tile * m_splits;
        int e0 = e_tile * 32;

        int mc_start = (ms * num_m_chunks) / m_splits;
        int mc_end = ((ms + 1) * num_m_chunks) / m_splits;
        if constexpr (SplitPartials128) {
            // Match the 32-token CUTLASS split boundaries before accumulating in 16-token chunks.
            const int panels = (Mw + 31) / 32;
            mc_start = 2 * (ms * panels / m_splits);
            mc_end = min(num_m_chunks, 2 * ((ms + 1) * panels / m_splits));
        }
        const int panel_count = 2 * (mc_end - mc_start);
        auto finish_tile = [&]() {
            if constexpr (DedicatedLoader) {
                if (tile_id + gridDim.x < total_tiles) {
                    // All readers have observed the last phase before the next tile resets it.
                    asm volatile("barrier.sync 6, %0;" :: "n"((ComputeWarps + 1) * 32) : "memory");
                    if (tid < OperandSlots) {
                        asm volatile("mbarrier.inval.shared.b64 [%0];" :: "r"(smem_u32(ready + tid)) : "memory");
                    }
                }
            }
        };
        if constexpr (DedicatedLoader) {
            if (tid >= COMPUTE_THREADS) {
                stage_mlp_operand_loader<OperandSlots, ComputeWarps>(dY_bf16, h_norm, s_tok, ready, mc_start, panel_count, Mw);
                finish_tile();
                continue;
            }
        }

        // A warp loads eight full 32-channel segments with coalesced 16-byte copies.
        auto load_saved_pre = [&](int mc) {
            if (tid < 16 * 32 / 8) {
                const int r = tid / 4, col = 8 * (tid % 4);
                const int row = 16 * mc + r;
                const bool valid = row < Mw;
                const auto* src = valid ? saved_pre + row * MLP_DIM + e0 + col : saved_pre;
                cp_async_cg_16_z(s_pre + swizzle_32(r, col), src, valid);
            }
        };
        // Stage each weight panel needed by this split.
        if constexpr (SplitPartials128) load_saved_pre(mc_start);
        #pragma unroll
        for (int i = 0; i < (1024 + COMPUTE_THREADS - 1) / COMPUTE_THREADS; ++i) {
            int chunk = tid + i * COMPUTE_THREADS;
            if constexpr (ComputeWarps == 3) { if (chunk >= 1024) continue; }
            if constexpr (!SavedPre || !MaterializeDz) {
                int row_u = chunk >> 5;
                int col_u = (chunk & 31) << 3;
                cp_async_cg_16(&s_W_up[swizzle_256(row_u, col_u)], &W_up[(e0 + row_u) * WIDTH + col_u]);
            }

            int row_d = chunk >> 2;
            int col_d = (chunk & 3) << 3;
            cp_async_cg_16(&s_W_dn[swizzle_32(row_d, col_d)], &W_dn[row_d * MLP_DIM + e0 + col_d]);
        }
        cp_async_commit();
        cp_async_wait_all();
        consumer_sync();

        // Persistent register accumulators for dW_dn[64, 32] (64 regs) and dW_up[32, 64] (64 regs).
        float dW_dn_acc[CHUNKS_PER_WARP][4][4];
        float dW_up_acc[2][CHUNKS_PER_WARP * 2][4];
        #pragma unroll
        for (int mt = 0; mt < CHUNKS_PER_WARP; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    dW_dn_acc[mt][nt][r] = 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < CHUNKS_PER_WARP * 2; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    dW_up_acc[mt][nt][r] = 0.0f;

        int ec0 = warp_id * 8 + 2 * t_in_g;
        float bu0 = 0.0f, bu1 = 0.0f;
        if constexpr (!SavedPre) {
            bu0 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0]));
            bu1 = round_bf16_to_f32(__ldg(&b_up[e0 + ec0 + 1]));
        }

        auto load_tok_16 = [&](const __nv_bfloat16* src, int row0, __nv_bfloat16* dest) {
            // 16 * 256 / 8 = 512 chunks of 16B = 4 per thread.
            #pragma unroll
            for (int i = 0; i < (512 + COMPUTE_THREADS - 1) / COMPUTE_THREADS; ++i) {
                int chunk = tid + i * COMPUTE_THREADS;
                if constexpr (ComputeWarps == 3) { if (chunk >= 512) continue; }
                int r = chunk >> 5;           // 0..15
                int c = (chunk & 31) << 3;    // 0..248
                int gr = row0 + r;
                bool valid = gr < Mw;
                const __nv_bfloat16* ptr = valid ? &src[gr * WIDTH + c] : src;
                cp_async_cg_16_z(&dest[swizzle_256(r, c)], ptr, valid);
            }
            cp_async_commit();
        };

        // A panel is one operand. Consumption order is dY[0], X[0], dY[1], X[1], ...
        auto panel_buffer = [&](int panel) {
            if constexpr (OperandSlots > 0) return s_tok + (panel % OperandSlots) * PANEL_ELEMENTS;
            return s_tok;
        };
        auto prefetch_panel = [&](int panel, __nv_bfloat16* dest) {
            if (panel < panel_count) {
                load_tok_16((panel & 1) ? h_norm : dY_bf16, (mc_start + panel / 2) * 16, dest);
            }
        };
        auto wait_for_panel = [&](int panel) {
            if constexpr (DedicatedLoader) {
                // Each consumer can acquire the slot independently of other consumers.
                const uint32_t addr = smem_u32(ready + panel % OperandSlots);
                const uint32_t phase = (panel / OperandSlots) & 1;
                uint32_t complete;
                do {
                    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2;"
                                 " selp.u32 %0, 1, 0, p; }"
                                 : "=r"(complete) : "r"(addr), "r"(phase) : "memory");
                } while (!complete);
                return;
            }
            // The current panel is the oldest group. Fewer groups exist in the tail.
            if constexpr (OperandSlots >= 4) {
                if (panel + 3 < panel_count) {
                    cp_async_wait_group<3>();
                    return;
                }
            }
            if constexpr (OperandSlots >= 3) {
                if (panel + 2 < panel_count) {
                    cp_async_wait_group<2>();
                    return;
                }
            }
            if constexpr (OperandSlots >= 2) {
                if (panel + 1 < panel_count) {
                    cp_async_wait_group<1>();
                    return;
                }
            }
            cp_async_wait_all();
        };
        auto release_panel = [&](int panel, __nv_bfloat16* buffer) {
            if constexpr (DedicatedLoader) {
                if (panel + OperandSlots < panel_count) {
                    asm volatile("barrier.arrive %0, %1;" :: "r"(2 + panel % OperandSlots), "n"((ComputeWarps + 1) * 32) : "memory");
                }
            } else {
                if constexpr (OperandSlots > 0) prefetch_panel(panel + OperandSlots, buffer);
            }
        };
        if constexpr (!DedicatedLoader) {
            #pragma unroll
            for (int panel = 0; panel < OperandSlots; ++panel) {
                prefetch_panel(panel, panel_buffer(panel));
            }
        }

        for (int mc = mc_start; mc < mc_end; ++mc) {
            int row0 = mc * 16;
            const int dy_panel = 2 * (mc - mc_start);
            __nv_bfloat16* s_dy = panel_buffer(dy_panel);
            __nv_bfloat16* s_x = panel_buffer(dy_panel + 1);

            bool v_r0 = (row0 + g_id) < Mw;
            bool v_r1 = (row0 + g_id + 8) < Mw;
            if constexpr (ComputeWarps == 3) {
                wait_for_panel(dy_panel);
                if constexpr (!DedicatedLoader) consumer_sync();
            }
            // Compute each 8-column GELU/gradient strip once. With three workers,
            // warp zero owns a second strip. No group barrier is inside that extra pass.
            #pragma unroll
            for (int i = 0; i < (4 + ComputeWarps - 1) / ComputeWarps; ++i) {
                const int strip = warp_id + ComputeWarps * i;
                if constexpr (ComputeWarps == 3) { if (strip >= 4) continue; }
                const int strip_col = strip * 8 + 2 * t_in_g;
                float z0, z1, z2, z3;
                if constexpr (SavedPre) {
                    // Forward saved the rounded, biased BF16 pair in token-major order.
                    auto load_pair = [&](int row, bool valid, float& lo, float& hi) {
                        uint32_t pair;
                        if constexpr (SplitPartials128) {
                            pair = *reinterpret_cast<const uint32_t*>(s_pre + swizzle_32(row - row0, strip_col));
                        } else {
                            pair = valid ? ldcg_u32(reinterpret_cast<const uint32_t*>(
                                &saved_pre[row * MLP_DIM + e0 + strip_col])) : 0u;
                        }
                        lo = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
                        hi = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
                    };
                    load_pair(row0 + g_id, v_r0, z0, z1);
                    load_pair(row0 + g_id + 8, v_r1, z2, z3);
                } else {
                    load_tok_16(h_norm, row0, s_tok);
                    cp_async_wait_all();
                    consumer_sync();

                    float pre0 = 0.0f, pre1 = 0.0f, pre2 = 0.0f, pre3 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 16; ++ks) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        ldmatrix_x4(a0, a1, a2, a3, &s_tok[swizzle_256(lane & 15, ks * 16 + ((lane >> 4) << 3))]);
                        ldmatrix_x2(b0, b1, &s_W_up[swizzle_256(strip * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))]);
                        mma_m16n8k16_bf16(pre0, pre1, pre2, pre3, a0, a1, a2, a3, b0, b1);
                    }
                    z0 = v_r0 ? round_bf16_to_f32(pre0 + bu0) : 0.0f;
                    z1 = v_r0 ? round_bf16_to_f32(pre1 + bu1) : 0.0f;
                    z2 = v_r1 ? round_bf16_to_f32(pre2 + bu0) : 0.0f;
                    z3 = v_r1 ? round_bf16_to_f32(pre3 + bu1) : 0.0f;
                }
                float cdf0, cdf1, cdf2, cdf3;
                float act0, act1, act2, act3;
                gelu_exact_cdf_and_act(z0, cdf0, act0);
                gelu_exact_cdf_and_act(z1, cdf1, act1);
                gelu_exact_cdf_and_act(z2, cdf2, act2);
                gelu_exact_cdf_and_act(z3, cdf3, act3);
                if (!v_r0) { act0 = 0.0f; act1 = 0.0f; }
                if (!v_r1) { act2 = 0.0f; act3 = 0.0f; }
                *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id, strip_col)]) = pack_bf16x2(act0, act1);
                *reinterpret_cast<uint32_t*>(&s_act[swizzle_32(g_id + 8, strip_col)]) = pack_bf16x2(act2, act3);

                // Step 2: Make the dY panel and s_act available to all warps.
                if constexpr (OperandSlots == 0) {
                    consumer_sync();
                    load_tok_16(dY_bf16, row0, s_dy);
                }
                if constexpr (ComputeWarps == 4) {
                    wait_for_panel(dy_panel);
                    if constexpr (!DedicatedLoader) consumer_sync();
                }
                if constexpr (SplitPartials128) {
                    // The existing dY barrier retires this preactivation. Overlap the next
                    // panel with dA and dW_down; the existing wait for X publishes it.
                    if (mc + 1 < mc_end) {
                        load_saved_pre(mc + 1);
                        cp_async_commit();
                    }
                }

                // Step 3: d_act[16, 32] = s_tok(dY)[16, 256] @ s_W_dn[256, 32].
                float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, &s_dy[swizzle_256(lane & 15, ks * 16 + ((lane >> 4) << 3))]);
                    ldmatrix_x2_trans(b0, b1, &s_W_dn[swizzle_32(ks * 16 + (lane & 15), strip * 8)]);
                    mma_m16n8k16_bf16(da0, da1, da2, da3, a0, a1, a2, a3, b0, b1);
                }

                // Round d_act to BF16 (matching PyTorch down_dx boundary), apply exact GELU' -> s_dpre.
                float dp0 = v_r0 ? gelu_exact_grad_from_cdf(z0, cdf0, round_bf16_to_f32(da0)) : 0.0f;
                float dp1 = v_r0 ? gelu_exact_grad_from_cdf(z1, cdf1, round_bf16_to_f32(da1)) : 0.0f;
                float dp2 = v_r1 ? gelu_exact_grad_from_cdf(z2, cdf2, round_bf16_to_f32(da2)) : 0.0f;
                float dp3 = v_r1 ? gelu_exact_grad_from_cdf(z3, cdf3, round_bf16_to_f32(da3)) : 0.0f;
                const uint32_t dp_pair0 = pack_bf16x2(dp0, dp1);
                const uint32_t dp_pair1 = pack_bf16x2(dp2, dp3);
                *reinterpret_cast<uint32_t*>(&s_dpre[swizzle_32(g_id, strip_col)]) = dp_pair0;
                *reinterpret_cast<uint32_t*>(&s_dpre[swizzle_32(g_id + 8, strip_col)]) = dp_pair1;
                if constexpr (MaterializeDz && !SplitPartials128) {
                    if (v_r0) {
                        stcg_u32(&dz[(row0 + g_id) * MLP_DIM + e0 + strip_col], dp_pair0);
                    }
                    if (v_r1) {
                        stcg_u32(&dz[(row0 + g_id + 8) * MLP_DIM + e0 + strip_col], dp_pair1);
                    }
                }
            }
            // The four cooperative warps already published s_act when acquiring dY.
            if constexpr (!merge_operand_barriers) consumer_sync();

            // Step 4: dW_dn_acc[64, 32] += s_tok(dY)^T[64, 16] @ s_act[16, 32].
            {
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    ldmatrix_x2_trans(b_frag[nt][0], b_frag[nt][1], &s_act[swizzle_32(lane & 15, nt * 8)]);
                }
                #pragma unroll
                for (int mt = 0; mt < CHUNKS_PER_WARP; ++mt) {
                    uint32_t a0, a1, a2, a3;
                    const int chunk = width_chunk(mt);
                    if constexpr (ComputeWarps == 3) { if (chunk >= WIDTH_CHUNKS) continue; }
                    int sk = (lane & 7) + ((lane >> 4) << 3);
                    int sm = chunk * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(a0, a1, a2, a3, &s_dy[swizzle_256(sk, sm)]);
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

            // With two cooperative slots X is the newest committed copy. One block
            // barrier publishes X and dZ and retires all readers before dY is refilled.
            if constexpr (merge_operand_barriers) cp_async_wait_group<0>();
            if constexpr (!DedicatedLoader) consumer_sync();
            if constexpr (OperandSlots > 0) release_panel(dy_panel, s_dy);
            else load_tok_16(h_norm, row0, s_x);

            if constexpr (SplitPartials128) {
                // The same barrier that publishes X has made the complete dZ tile visible.
                // Write it in full sectors for the later dX kernel.
                if (tid < 16 * 32 / 8) {
                    const int r = tid / 4, col = (tid % 4) * 8;
                    if (row0 + r < Mw) {
                        const auto value = *reinterpret_cast<const uint4*>(s_dpre + swizzle_32(r, col));
                        stcg_u4(dz + (row0 + r) * MLP_DIM + e0 + col, value);
                    }
                }
            }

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
            if constexpr (!merge_operand_barriers) {
                wait_for_panel(dy_panel + 1);
                if constexpr (!DedicatedLoader) consumer_sync();
            }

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
                for (int nt = 0; nt < CHUNKS_PER_WARP * 2; ++nt) {
                    const int chunk = width_chunk(nt / 2);
                    if constexpr (ComputeWarps == 3) { if (chunk >= WIDTH_CHUNKS) continue; }
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &s_x[swizzle_256(lane & 15, chunk * 16 + (nt & 1) * 8)]);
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
            if constexpr (DedicatedLoader) release_panel(dy_panel + 1, s_x);
            consumer_sync();  // Previous s_act and s_dpre must be retired before the next chunk.
            if constexpr (!DedicatedLoader && OperandSlots > 0) release_panel(dy_panel + 1, s_x);
            if constexpr (Ready64) {
                // A token split may end in the middle of a group: publish exactly
                // the 16-row chunks this block supplied to this 64-row group.
                if (((mc + 1) & 3) == 0 || mc + 1 == mc_end) {
                    const int group = mc / 4;
                    const int contribution = mc + 1 - max(mc_start, 4 * group);
                    auto* dx_smem = reinterpret_cast<uint8_t*>(s_dpre + 16 * 32);
                    publish_mlp_slab<Trace, Queued>(group, num_m_chunks, contribution, slab_counts,
                        dz, W_up, slab_dx, Mw, dx_smem, slab_trace, queue_tail, ready_ids);
                }
            }
        }

        // Flush split-accumulated dW_dn[256, 32] and dW_up[32, 256] once per CTA (<= 8 splits).
        #pragma unroll
        for (int mt = 0; mt < CHUNKS_PER_WARP; ++mt) {
            const int chunk = width_chunk(mt);
            if constexpr (ComputeWarps == 3) { if (chunk >= WIDTH_CHUNKS) continue; }
            int r0 = chunk * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = e0 + nt * 8 + 2 * t_in_g;
                store_mlp_weight_pair<SplitPartials128, MLP_DIM>(dW_dn, r0, c0, ms, m_splits,
                    dW_dn_acc[mt][nt][0], dW_dn_acc[mt][nt][1]);
                store_mlp_weight_pair<SplitPartials128, MLP_DIM>(dW_dn, r1, c0, ms, m_splits,
                    dW_dn_acc[mt][nt][2], dW_dn_acc[mt][nt][3]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = e0 + mt * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < CHUNKS_PER_WARP * 2; ++nt) {
                const int chunk = width_chunk(nt / 2);
                if constexpr (ComputeWarps == 3) { if (chunk >= WIDTH_CHUNKS) continue; }
                int c0 = chunk * 16 + (nt & 1) * 8 + 2 * t_in_g;
                store_mlp_weight_pair<SplitPartials128, WIDTH>(dW_up, r0, c0, ms, m_splits,
                    dW_up_acc[mt][nt][0], dW_up_acc[mt][nt][1]);
                store_mlp_weight_pair<SplitPartials128, WIDTH>(dW_up, r1, c0, ms, m_splits,
                    dW_up_acc[mt][nt][2], dW_up_acc[mt][nt][3]);
            }
        }
        if constexpr (Trace) {
            __syncthreads();
            constexpr int fields = Queued ? 15 : 3;
            if (tid == 0) atomicMax(slab_trace + fields * ((Mw + 63) / 64), slab_timestamp());
        }
        finish_tile();
    }
}


template <int OperandSlots, bool DedicatedLoader>
__device__ void stage_mlp_bwd_three_consumers(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* dy, const __nv_bfloat16* w_down,
    float* dw_up, float* dw_down, int rows, uint8_t* smem,
    __nv_bfloat16* dz, const __nv_bfloat16* pre
) {
    stage_mlp_bwd_fused<true, true, OperandSlots, DedicatedLoader, !DedicatedLoader, 3>(
        h_norm, dy, nullptr, nullptr, w_down, nullptr, dw_up, dw_down, rows, smem, dz, pre);
}

}  // namespace hutter_l40s
