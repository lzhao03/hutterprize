#pragma once

#include "common.cuh"

namespace hutter_l40s {

__host__ __device__ constexpr int mlp_dw_splits(int rows) {
    const int splits = 1 + (rows - 1) / 256;
    return splits < 8 ? splits : 8;
}

// dA = dY @ W_down and dW = left^T @ right both use K-by-N right operands.
// For dW, each CTA reduces a disjoint range of token panels for one weight tile.
template <bool TransposeLeft, int FixedDim, int N, class Store>
__device__ void stage_mlp_gradient_gemm(
    const __nv_bfloat16* left, const __nv_bfloat16* right, int rows, uint8_t* smem, Store store
) {
    constexpr int tile = 64;
    static_assert(FixedDim % tile == 0 && N % tile == 0);
    const int m_size = TransposeLeft ? FixedDim : rows;
    const int k_size = TransposeLeft ? rows : FixedDim;
    const int panels = (k_size + tile - 1) / tile;
    const int splits = TransposeLeft ? mlp_dw_splits(rows) : 1;
    const int tiles = ((m_size + tile - 1) / tile) * (N / tile);

    auto* a = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    auto* b = a + 2 * tile * tile;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = (warp >> 1) * 32;
    const int warp_col = (warp & 1) * 32;

    for (int id = blockIdx.x; id < splits * tiles; id += gridDim.x) {
        const int split = id / tiles;
        const int out_tile = id % tiles;
        const int m0 = out_tile / (N / tile) * tile;
        const int n0 = out_tile % (N / tile) * tile;
        const int begin = split * panels / splits;
        const int end = (split + 1) * panels / splits;
        float acc[2][4][4] = {};

        auto load = [&](int panel) {
            const int k0 = panel * tile;
            const int slot = (panel & 1) * tile * tile;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int chunk = i * BLOCK_THREADS + threadIdx.x;
                const int r = chunk >> 3;
                const int c = (chunk & 7) << 3;
                const int addr = slot + swizzle_64(r, c);
                if constexpr (TransposeLeft) {
                    const bool valid = k0 + r < k_size;
                    const auto* src = valid ? left + (k0 + r) * FixedDim + m0 + c : left;
                    cp_async_cg_16_z(a + addr, src, valid);
                } else {
                    const bool valid = m0 + r < m_size;
                    const auto* src = valid ? left + (m0 + r) * FixedDim + k0 + c : left;
                    cp_async_cg_16_z(a + addr, src, valid);
                }
                const bool valid = k0 + r < k_size;
                const auto* src = valid ? right + (k0 + r) * N + n0 + c : right;
                cp_async_cg_16_z(b + addr, src, valid);
            }
            cp_async_commit();
        };

        load(begin);
        #pragma unroll 1
        for (int panel = begin; panel < end; ++panel) {
            if (panel + 1 < end) {
                load(panel + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
            const int slot = (panel & 1) * tile * tile;
            #pragma unroll
            for (int k = 0; k < tile; k += 16) {
                uint32_t af[2][4];
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    if constexpr (TransposeLeft) {
                        const int r = k + (lane & 7) + ((lane >> 4) << 3);
                        const int c = warp_row + m * 16 + (((lane >> 3) & 1) << 3);
                        ldmatrix_x4_trans(af[m][0], af[m][1], af[m][2], af[m][3],
                                          a + slot + swizzle_64(r, c));
                    } else {
                        const int r = warp_row + m * 16 + (lane & 15);
                        const int c = k + ((lane >> 4) << 3);
                        ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3],
                                    a + slot + swizzle_64(r, c));
                    }
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t b0, b1;
                    const int r = k + (lane & 15);
                    const int c = warp_col + n * 8;
                    ldmatrix_x2_trans(b0, b1, b + slot + swizzle_64(r, c));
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
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = warp_col + n * 8 + 2 * (lane & 3);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = warp_row + m * 16 + (lane >> 2) + half * 8;
                    if (TransposeLeft || m0 + r < m_size) {
                        store(out_tile * splits + split, r * tile + c, (m0 + r) * N + n0 + c,
                              acc[m][n][half * 2], acc[m][n][half * 2 + 1]);
                    }
                }
            }
        }
    }
}

// This is the final reader of each saved preactivation. Its owning lane can
// replace it with the rounded activation used by dW_down in the next stage.
__device__ void stage_mlp_dz_gelu(
    const __nv_bfloat16* dy, const __nv_bfloat16* down, __nv_bfloat16* saved_pre,
    __nv_bfloat16* dz, int rows, uint8_t* smem
) {
    stage_mlp_gradient_gemm<false, WIDTH, MLP_DIM>(dy, down, rows, smem,
        [=](int, int, int i, float da0, float da1) {
            const uint32_t pair = ldcg_u32(reinterpret_cast<const uint32_t*>(saved_pre + i));
            const float z0 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
            const float z1 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
            float cdf0, cdf1, act0, act1;
            gelu_exact_cdf_and_act(z0, cdf0, act0);
            gelu_exact_cdf_and_act(z1, cdf1, act1);
            const float dp0 = gelu_exact_grad_from_cdf(z0, cdf0, round_bf16_to_f32(da0));
            const float dp1 = gelu_exact_grad_from_cdf(z1, cdf1, round_bf16_to_f32(da1));
            stcg_u32(dz + i, pack_bf16x2(dp0, dp1));
            stcg_u32(saved_pre + i, pack_bf16x2(act0, act1));
        });
}

template <int M, int N>
__device__ void stage_mlp_dw_partials(
    const __nv_bfloat16* left, const __nv_bfloat16* right, float* partials, int rows, uint8_t* smem
) {
    stage_mlp_gradient_gemm<true, M, N>(left, right, rows, smem,
        [=](int partial_tile, int within, int, float v0, float v1) {
            float* dst = partials + partial_tile * (64 * 64) + within;
            asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" :: "l"(dst), "f"(v0), "f"(v1) : "memory");
        });
}

// Layout is [matrix, output tile, token split, tile, tile]. Each thread owns four
// neighboring weights, adding splits and visits in a fixed order.
template <int tile = 64>
__device__ void stage_mlp_dw_reduce(const float* partials, float* dw_up, float* dw_down, int rows) {
    static_assert(WIDTH % tile == 0 && MLP_DIM % tile == 0 && tile % 4 == 0);
    constexpr int count = WIDTH * MLP_DIM;
    const int splits = mlp_dw_splits(rows);
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;
    for (int vec = thread; vec < 2 * count / 4; vec += stride) {
        const int i = vec * 4;
        const bool down = i >= count;
        const int index = down ? i - count : i;
        const int n = down ? MLP_DIM : WIDTH;
        const int row = index / n;
        const int col = index % n;
        const int out_tile = (row / tile) * (n / tile) + col / tile;
        const int within = (row % tile) * tile + col % tile;
        const float* src = partials + (down ? splits * count : 0) + out_tile * splits * tile * tile + within;
        float* dst = (down ? dw_down : dw_up) + index;
        float4 sum = {};
        for (int split = 0; split < splits; ++split) {
            float4 v;
            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(src + split * tile * tile) : "memory");
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        const uint4 prev = ldcg_u4(dst);
        stcg_u4(dst, make_uint4(__float_as_uint(__uint_as_float(prev.x) + sum.x),
                                __float_as_uint(__uint_as_float(prev.y) + sum.y),
                                __float_as_uint(__uint_as_float(prev.z) + sum.z),
                                __float_as_uint(__uint_as_float(prev.w) + sum.w)));
    }
}

}  // namespace hutter_l40s
