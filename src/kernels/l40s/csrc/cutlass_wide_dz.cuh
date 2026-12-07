#pragma once

#ifdef HUTTER_L40S_CUTLASS
#include "common.cuh"
#include "cutlass_queue_dx.cuh"

namespace hutter_l40s {

// XOR 16-byte chunks across eight adjacent rows. This keeps each vector
// aligned and spreads the eight rows written by an MMA lane group over banks.
__device__ __forceinline__ int dz128_smem_offset(int row, int col) {
    return 2 * (128 * row + (col ^ ((row & 7) << 3)));
}

__device__ __forceinline__ void gelu_backward_pair(
    uint32_t z_pair, uint32_t da_pair, uint32_t& dz_pair, uint32_t& act_pair
) {
    const float z0 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(z_pair)));
    const float z1 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(z_pair >> 16)));
    const float da0 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(da_pair)));
    const float da1 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(da_pair >> 16)));
    float cdf0, cdf1, act0, act1;
    gelu_exact_cdf_and_act(z0, cdf0, act0);
    gelu_exact_cdf_and_act(z1, cdf1, act1);
    dz_pair = pack_bf16x2(gelu_exact_grad_from_cdf(z0, cdf0, da0),
                          gelu_exact_grad_from_cdf(z1, cdf1, da1));
    act_pair = pack_bf16x2(act0, act1);
}

__device__ void stage_cutlass_dz128(
    const __nv_bfloat16* dy, const __nv_bfloat16* down, __nv_bfloat16* saved_pre,
    __nv_bfloat16* dz, int rows, uint8_t* smem
) {
    using Element = cutlass::bfloat16_t;
    using Layout = cutlass::layout::RowMajor;
    using Mma = typename CutlassDxGemm<128>::Mma;
    static_assert(Mma::FragmentC::kElements == 128 && WIDTH % 32 == 0 && MLP_DIM % 128 == 0);
    static_assert(sizeof(CutlassDxGemm<128>::SharedStorage) >= 128 * 128 * sizeof(Element));
    auto& storage = *reinterpret_cast<typename Mma::SharedStorage*>(smem);
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid & 31;
    const int first_row = (blockIdx.x / (MLP_DIM / 128)) * 128;
    const int first_col = (blockIdx.x % (MLP_DIM / 128)) * 128;

    typename Mma::IteratorA a(typename Mma::IteratorA::Params(Layout(WIDTH)),
        reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(dy)),
        {rows, WIDTH}, tid, {first_row, 0});
    typename Mma::IteratorB b(typename Mma::IteratorB::Params(Layout(MLP_DIM)),
        reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(down)),
        {WIDTH, MLP_DIM}, tid, {0, first_col});
    Mma mma(storage, tid, warp, lane);
    typename Mma::FragmentC accum;
    accum.clear();
    mma(WIDTH / Mma::Shape::kK, accum, a, b, accum);
    __syncthreads();

    // Round dA at the original BF16 boundary while converting the MMA fragment
    // layout to a row tile. No FP32 or BF16 dA is written to global memory.
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = (warp / 2) * 64 + 8 * n + 2 * (lane & 3);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = (warp % 2) * 64 + 16 * m + (lane >> 2) + 8 * half;
                const int i = 4 * (4 * n + m) + 2 * half;
                const uint32_t addr = base + dz128_smem_offset(row, col);
                asm volatile("st.shared.u32 [%0], %1;" ::
                             "r"(addr), "r"(pack_bf16x2(accum[i], accum[i + 1])) : "memory");
            }
        }
    }
    __syncthreads();

    // Every 16 threads read and overwrite a disjoint 128-channel row segment.
    // The phase boundary covers all writes, including on partial token tiles.
    #pragma unroll 1
    for (int row = tid / 16; row < 128 && first_row + row < rows; row += BLOCK_THREADS / 16) {
        const int col = (tid % 16) * 8;
        const int out = (first_row + row) * MLP_DIM + first_col + col;
        const uint32_t addr = base + dz128_smem_offset(row, col);
        uint4 da, grad, act;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" :
                     "=r"(da.x), "=r"(da.y), "=r"(da.z), "=r"(da.w) : "r"(addr) : "memory");
        const uint4 pre = ldcg_u4(saved_pre + out);
        gelu_backward_pair(pre.x, da.x, grad.x, act.x);
        gelu_backward_pair(pre.y, da.y, grad.y, act.y);
        gelu_backward_pair(pre.z, da.z, grad.z, act.z);
        gelu_backward_pair(pre.w, da.w, grad.w, act.w);
        stcg_u4(dz + out, grad);
        stcg_u4(saved_pre + out, act);
    }
}

}  // namespace hutter_l40s
#endif
