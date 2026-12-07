#pragma once

#include "mlp_stages.cuh"

namespace hutter_l40s {

// One CTA owns a 32-channel expansion band and a disjoint token split.
// Its two 16-row operands, activation, preactivation and dZ panels fit in shared memory.
constexpr int FUSED_GELU_DW_SMEM_BYTES =
    16 + (WIDTH * 32 + 2 * 16 * WIDTH + 3 * 16 * 32) * sizeof(__nv_bfloat16);

__host__ __device__ constexpr int fused_gelu_dw_blocks(int rows) {
    return (MLP_DIM / 32) * mlp_dw_splits(rows);
}

__device__ __forceinline__ void stage_fused_gelu_dw(
    const __nv_bfloat16* dy, const __nv_bfloat16* down, const __nv_bfloat16* saved_pre,
    const __nv_bfloat16* x, __nv_bfloat16* dz, float* partials, int rows, uint8_t* smem
) {
    float* down_partials = partials + mlp_dw_splits(rows) * WIDTH * MLP_DIM;
    stage_mlp_bwd_fused<true, true, 2, false, false, 4, false, false, false, true>(
        x, dy, nullptr, nullptr, down, nullptr, partials, down_partials, rows, smem, dz, saved_pre);
}

}  // namespace hutter_l40s
