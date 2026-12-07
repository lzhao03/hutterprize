#pragma once

#include "gemm_stages.cuh"

namespace hutter_l40s {

// Two 16 KiB weight panels. The 32-row arm exchanges GELU between warps;
// larger arms keep normalized inputs here and exchange GELU within registers.
template <int RowsPerBlock>
constexpr size_t chained_mlp_smem_bytes =
    (2 * WIDTH * 32 + (RowsPerBlock == 32 ? 32 * 32 : RowsPerBlock * WIDTH)) * sizeof(__nv_bfloat16);

template <bool FullSectors, bool CheckAlignment = false>
__device__ __forceinline__ float2 chained_mlp_bias_pair(const float* bias) {
    float2 pair;
    if constexpr (CheckAlignment) {
        pair = load_readonly_f32_pair(bias);
    } else if constexpr (FullSectors) {
        pair = __ldg(reinterpret_cast<const float2*>(bias));
    } else {
        pair = make_float2(__ldg(bias), __ldg(bias + 1));
    }
    return make_float2(round_bf16_to_f32(pair.x), round_bf16_to_f32(pair.y));
}

// Four lanes own eight BF16 values of one row in each 16x8 MMA fragment.
// Exchange one packed pair between corresponding lanes of adjacent rows so
// each group of eight lanes can store sixteen contiguous BF16s per instruction.
__device__ __forceinline__ void store_mlp_pre_sectors(
    __nv_bfloat16* saved_pre, int rows, int row, int first_col, int lane,
    uint32_t left, uint32_t right
) {
    const bool odd_row = (lane & 4) != 0;
    const uint32_t exchanged = __shfl_xor_sync(0xffffffffu, odd_row ? left : right, 4);
    const int even_row = row & ~1;
    const int col = first_col + 2 * (lane & 7);
    if (even_row < rows) {
        stcg_u32(saved_pre + even_row * MLP_DIM + col, odd_row ? exchanged : left);
    }
    if (even_row + 1 < rows) {
        stcg_u32(saved_pre + (even_row + 1) * MLP_DIM + col, odd_row ? right : exchanged);
    }
}

// A block owns token rows and all 256 output channels. Both matrix products
// accumulate in ascending K order, with the normal BF16 rounding before and
// after exact GELU. Only the preactivation needed by backward is saved.
template <int RowsPerBlock, bool FullSectors = false, bool FuseLn2 = false, bool SharedResidual = false>
__device__ void stage_chained_mlp(
    std::conditional_t<FuseLn2, __nv_bfloat16*, const __nv_bfloat16*> normalized,
    const __nv_bfloat16* up, const float* up_bias,
    const __nv_bfloat16* down, const float* down_bias, const float* residual,
    __nv_bfloat16* saved_pre, float* output, int rows, uint8_t* smem,
    const float* ln_weight = nullptr, const float* ln_bias = nullptr,
    float* ln_mean = nullptr, float* ln_rstd = nullptr
) {
    static_assert(RowsPerBlock == 32 || RowsPerBlock == 64 || RowsPerBlock == 128);
    static_assert(!FullSectors || RowsPerBlock == 128);
    static_assert(!FuseLn2 || FullSectors);
    static_assert(!SharedResidual || FuseLn2);
    constexpr int threads = RowsPerBlock == 128 ? 256 : 128;
    constexpr int column_warps = RowsPerBlock == 32 ? 2 : 1;
    constexpr int panel = 32;
    constexpr int up_fragments = panel / (8 * column_warps);
    constexpr int down_fragments = WIDTH / (8 * column_warps);
    static_assert(WIDTH == 256 && MLP_DIM == 1024);
    auto* up_smem = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* down_smem = up_smem + panel * WIDTH;
    auto* extra_smem = down_smem + WIDTH * panel;
    auto* x_smem = RowsPerBlock == 32 ? up_smem : extra_smem;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int warp_row = (warp / column_warps) * 16;
    const int warp_col = warp % column_warps;
    const int first_row = blockIdx.x * RowsPerBlock;

    // The narrow arm can hold X in registers. The larger arms use shared X
    // so the 128 FP32 output accumulators per lane can all stay in registers.
    uint32_t input[WIDTH / 16][4];
    if constexpr (!FuseLn2) {
        #pragma unroll
        for (int chunk = tid; chunk < RowsPerBlock * WIDTH / 8; chunk += threads) {
            const int row = chunk / (WIDTH / 8), col = (chunk % (WIDTH / 8)) * 8;
            const bool valid = first_row + row < rows;
            const auto* src = valid ? normalized + (first_row + row) * WIDTH + col : normalized;
            cp_async_cg_16_z(x_smem + swizzle_256(row, col), src, valid);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
    }
    if constexpr (RowsPerBlock == 32) {
        #pragma unroll
        for (int k = 0; k < WIDTH / 16; ++k) {
            auto& a = input[k];
            const int r = warp_row + (lane & 15), c = k * 16 + (lane / 16) * 8;
            ldmatrix_x4(a[0], a[1], a[2], a[3], x_smem + swizzle_256(r, c));
        }
        __syncthreads();
    }

    auto load_up = [&](int e) {
        #pragma unroll
        for (int chunk = tid; chunk < panel * WIDTH / 8; chunk += threads) {
            const int row = chunk / (WIDTH / 8), col = (chunk % (WIDTH / 8)) * 8;
            cp_async_cg_16(up_smem + swizzle_256(row, col), up + (e + row) * WIDTH + col);
        }
        cp_async_commit();
    };
    auto load_down = [&](int e) {
        #pragma unroll
        for (int chunk = tid; chunk < WIDTH * panel / 8; chunk += threads) {
            const int row = chunk / (panel / 8), col = (chunk % (panel / 8)) * 8;
            cp_async_cg_16(down_smem + swizzle_32(row, col), down + row * MLP_DIM + e + col);
        }
        cp_async_commit();
    };

    float out[down_fragments][4] = {};
    load_up(0);
    if constexpr (FuseLn2) {
        // Each block owns every output channel of its rows. Save the rounded
        // rows once for dW and feed the same values to MMA from shared memory.
        stage_layernorm_fwd<true, true, true, false, RowsPerBlock, threads / 32, SharedResidual>(
            residual, ln_weight, ln_bias, normalized, ln_mean, ln_rstd, rows, true, first_row, x_smem);
    }
    cp_async_wait_all();
    __syncthreads();
    #pragma unroll 1
    for (int e = 0; e < MLP_DIM; e += panel) {
        // The down weights arrive while this block computes up and GELU.
        load_down(e);
        float pre[up_fragments][4] = {};
        constexpr int k_unroll = RowsPerBlock == 32 ? WIDTH / 16 : 1;
        #pragma unroll k_unroll
        for (int k = 0; k < WIDTH / 16; ++k) {
            uint32_t a[4];
            if constexpr (RowsPerBlock == 32) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = input[k][i];
            } else {
                const int r = warp_row + (lane & 15), c = k * 16 + (lane / 16) * 8;
                ldmatrix_x4(a[0], a[1], a[2], a[3], x_smem + swizzle_256(r, c));
            }
            #pragma unroll
            for (int n = 0; n < up_fragments; ++n) {
                const int r = warp_col * (panel / column_warps) + n * 8 + (lane & 7);
                const int c = k * 16 + ((lane / 8) & 1) * 8;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, up_smem + swizzle_256(r, c));
                auto& p = pre[n];
                mma_m16n8k16_bf16(p[0], p[1], p[2], p[3], a[0], a[1], a[2], a[3], b0, b1);
            }
        }

        uint32_t act[panel / 16][4];
        uint32_t saved_left[2];
        #pragma unroll
        for (int n = 0; n < up_fragments; ++n) {
            const int col = warp_col * (panel / column_warps) + n * 8 + 2 * (lane & 3);
            const float2 bias = chained_mlp_bias_pair<FullSectors, FuseLn2>(up_bias + e + col);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = warp_row + lane / 4 + 8 * half;
                const float z0 = round_bf16_to_f32(pre[n][2 * half] + bias.x);
                const float z1 = round_bf16_to_f32(pre[n][2 * half + 1] + bias.y);
                const uint32_t packed_pre = pack_bf16x2(z0, z1);
                if constexpr (FullSectors) {
                    if ((n & 1) == 0) {
                        saved_left[half] = packed_pre;
                    } else {
                        store_mlp_pre_sectors(saved_pre, rows, first_row + r, e + (n - 1) * 8,
                                              lane, saved_left[half], packed_pre);
                    }
                } else if (first_row + r < rows) {
                    stcg_u32(saved_pre + (first_row + r) * MLP_DIM + e + col, packed_pre);
                }
                const uint32_t pair = pack_bf16x2(gelu_exact(z0), gelu_exact(z1));
                if constexpr (column_warps == 1) {
                    // Two adjacent 16x8 accumulator fragments form exactly
                    // the four packed registers of an m16n8k16 A fragment.
                    act[n / 2][2 * (n % 2) + half] = pair;
                } else {
                    *reinterpret_cast<uint32_t*>(extra_smem + swizzle_32(r, col)) = pair;
                }
            }
        }
        cp_async_wait_all();
        __syncthreads();  // Down weights and any shared activation are ready; up slot is free.
        if (e + panel < MLP_DIM) load_up(e + panel);

        #pragma unroll
        for (int k = 0; k < panel / 16; ++k) {
            auto& a = act[k];
            if constexpr (column_warps == 2) {
                const int r = warp_row + (lane & 15);
                const int c = k * 16 + (lane / 16) * 8;
                ldmatrix_x4(a[0], a[1], a[2], a[3], extra_smem + swizzle_32(r, c));
            }
            #pragma unroll
            for (int n = 0; n < down_fragments; ++n) {
                const int r = warp_col * (WIDTH / column_warps) + n * 8 + (lane & 7);
                const int c = k * 16 + ((lane / 8) & 1) * 8;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, down_smem + swizzle_32(r, c));
                auto& d = out[n];
                mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
        if (e + panel < MLP_DIM) {
            cp_async_wait_all();
            __syncthreads();  // Next up weights are ready; down slot is free.
        }
    }

    #pragma unroll
    for (int n = 0; n < down_fragments; ++n) {
        const int col = warp_col * (WIDTH / column_warps) + n * 8 + 2 * (lane & 3);
        const float2 bias = chained_mlp_bias_pair<FullSectors, FuseLn2>(down_bias + col);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = first_row + warp_row + lane / 4 + 8 * half;
            if (r < rows) {
                const int i = r * WIDTH + col;
                const float y0 = round_bf16_to_f32(out[n][2 * half] + bias.x);
                const float y1 = round_bf16_to_f32(out[n][2 * half + 1] + bias.y);
                if constexpr (SharedResidual) {
                    const auto* pair = reinterpret_cast<const float2*>(residual + shared_residual_index(r - first_row, col));
                    *reinterpret_cast<float2*>(output + i) = make_float2(pair->x + y0, pair->y + y1);
                } else if constexpr (FullSectors) {
                    add_residual_pair(residual + i, output + i, y0, y1);
                } else {
                    stcg_f32(output + i, ldcg_f32(residual + i) + y0);
                    stcg_f32(output + i + 1, ldcg_f32(residual + i + 1) + y1);
                }
            }
        }
    }
}

}  // namespace hutter_l40s
