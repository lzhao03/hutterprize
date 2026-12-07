#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cute/arch/mma_sm90_gmma.hpp>

namespace h100_wg {

using BF16 = __nv_bfloat16;
constexpr int panel = 64;
constexpr int panel_bytes = panel * panel * sizeof(BF16);

// The 1024-byte boundaries make the TMA and GMMA 128-byte swizzles have phase zero.
struct alignas(1024) Pipeline {
    BF16 weights[2][panel * panel];
    uint64_t full[2], empty[2];
};

inline CUresult encode_weight(CUtensorMap* map, const BF16* weights, int k, int n) {
    const cuuint64_t extents[] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(n)};
    const cuuint64_t strides[] = {k * sizeof(BF16)};
    const cuuint32_t box[] = {panel, panel}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
                                 const_cast<BF16*>(weights), extents, strides, box, steps,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ uint32_t shared_address(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void wait_phase(const uint64_t* bar, int parity) {
    asm volatile("{ .reg .pred ready; poll: "
                 "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; "
                 "@!ready bra.uni poll; }"
                 :: "r"(shared_address(bar)), "r"(parity) : "memory");
}

template<int K>
__device__ __forceinline__ void copy_panel(Pipeline& pipe, const CUtensorMap* weight_map,
                                           int weight_row_base, int ticket) {
    const int slot = ticket & 1;
    const int k = ticket % (K / panel) * panel;
    const int n = weight_row_base + ticket / (K / panel) * panel;
    const uint32_t full = shared_address(&pipe.full[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(full), "r"(panel_bytes) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(shared_address(pipe.weights[slot])), "l"(weight_map),
                    "r"(k), "r"(n), "r"(full) : "memory");
}

// B is K-major and 128B swizzled. Eight 128B rows separate successive core
// matrices along N. Each warpgroup owns a 32-row subpanel beginning at row 0 or 32.
__device__ __forceinline__ uint64_t descriptor(const BF16* first) {
    constexpr uint64_t sw128 = 1ull << 62;
    constexpr uint64_t stride_8_rows = 64ull << 32;
    constexpr uint64_t leading = 1ull << 16;
    return sw128 | stride_8_rows | leading | (shared_address(first) >> 4);
}

template<int R, int K>
__device__ __forceinline__ uint32_t pair_a(const BF16* input, int row, int k) {
    if constexpr (R < 64) {
        if (row >= R) return 0;
    }
    return *reinterpret_cast<const uint32_t*>(input + row * K + k);
}

using Op = cute::SM90::GMMA::MMA_64x32x16_F32BF16BF16_RS<
    cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;

template<int R, int K>
__device__ __forceinline__ void multiply_panel(const BF16* input, int k, const BF16* weights,
                                                float (&d)[16]) {
    const int tid = threadIdx.x % 128;
    const int row = (tid / 32) * 16 + (tid % 32) / 4;
    const int col = 2 * (tid % 4);
    const BF16* group_weights = weights + (threadIdx.x / 128) * 32 * panel;
    // Keep the four sets of register A fragments live through wait_group.
    // K+0 and K+8 are packed adjacent BF16 pairs for row and row+8.
    uint32_t a[4][4];
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        const int ak = k + f * 16 + col;
        a[f][0] = pair_a<R,K>(input, row, ak);
        a[f][1] = pair_a<R,K>(input, row + 8, ak);
        a[f][2] = pair_a<R,K>(input, row, ak + 8);
        a[f][3] = pair_a<R,K>(input, row + 8, ak + 8);
        #pragma unroll
        for (int i = 0; i < 4; ++i) cute::warpgroup_fence_operand(a[f][i]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(d[i]);
    cute::warpgroup_arrive();
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        Op::fma(a[f][0], a[f][1], a[f][2], a[f][3], descriptor(group_weights + 16*f),
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
                d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]);
    }
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) cute::warpgroup_fence_operand(a[f][i]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(d[i]);
}

__device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// One 256-thread CTA computes R rows (32 or 64) and N outputs. A already
// lives in shared memory. Two warpgroup consumers jointly retire each weight
// slot. Only the elected TMA issuer needs to wait for both consumer credits.
template<int R, int K, int N, class Store>
__device__ __forceinline__ void linear(const BF16* input, const CUtensorMap* weight_map, int weight_row_base,
                                      const float* bias, Pipeline& pipe, Store store) {
    static_assert((R == 32 || R == 64) && K % panel == 0 && N % panel == 0);
    constexpr int tickets = (K / panel) * (N / panel);
    static_assert(tickets >= 2);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(shared_address(&pipe.full[s])) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(shared_address(&pipe.empty[s])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        copy_panel<K>(pipe, weight_map, weight_row_base, 0);
        copy_panel<K>(pipe, weight_map, weight_row_base, 1);
    }
    const int tid = threadIdx.x % 128;
    const int group_col = (threadIdx.x / 128) * 32;
    const int row = (tid / 32) * 16 + (tid % 32) / 4;
    for (int n = 0; n < N; n += panel) {
        float d[16] = {};
        for (int k = 0; k < K; k += panel) {
            const int ticket = n / panel * (K / panel) + k / panel;
            const int slot = ticket & 1, phase = (ticket / 2) & 1;
            wait_phase(&pipe.full[slot], phase);
            multiply_panel<R,K>(input, k, pipe.weights[slot], d);
            if (tid == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(shared_address(&pipe.empty[slot])) : "memory");
            }
            if (threadIdx.x == 0 && ticket + 2 < tickets) {
                wait_phase(&pipe.empty[slot], phase);
                copy_panel<K>(pipe, weight_map, weight_row_base, ticket + 2);
            }
        }
        #pragma unroll
        for (int block = 0; block < 4; ++block) {
            const int c = n + group_col + 2 * (tid % 4) + 8 * block;
            const float even_bias = rounded(bias[c]), odd_bias = rounded(bias[c + 1]);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = row + half * 8, i = 4 * block + half * 2;
                if (r < R) store(r, c, rounded(d[i] + even_bias), rounded(d[i + 1] + odd_bias));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(shared_address(&pipe.full[s])) : "memory");
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(shared_address(&pipe.empty[s])) : "memory");
        }
    }
    __syncthreads();
}
} // namespace h100_wg
