#pragma once

#ifdef HUTTER_L40S_CUTLASS
#include "gemm_stages.cuh"
#include "cutlass_queue_dx.cuh"

namespace hutter_l40s {

constexpr int FUSED_DX_NORM_ROWS = 64;
constexpr int FUSED_DX_NORM_THREADS = 256;
using FusedDxTile = cutlass::gemm::GemmShape<FUSED_DX_NORM_ROWS, WIDTH, 32>;
using FusedDxWarp = cutlass::gemm::GemmShape<32, 64, 32>;

// CUTLASS's default two-stage GEMM uses register-mediated operand loads.
// Reuse its SM80 asynchronous iterators and construct a two-stage cp.async
// mainloop so two complete-row CTAs can fit in the SM's shared memory.
using FusedDxConfig = cutlass::gemm::threadblock::DefaultMma<
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    float, cutlass::layout::RowMajor, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    FusedDxTile, FusedDxWarp, cutlass::gemm::GemmShape<16, 8, 16>, 3, cutlass::arch::OpMultiplyAdd>;
using FusedDxMma = cutlass::gemm::threadblock::MmaMultistage<
    FusedDxTile, FusedDxConfig::IteratorA, FusedDxConfig::MmaCore::SmemIteratorA,
    FusedDxConfig::MmaCore::kCacheOpA, FusedDxConfig::IteratorB, FusedDxConfig::MmaCore::SmemIteratorB,
    FusedDxConfig::MmaCore::kCacheOpB, float, cutlass::layout::RowMajor, FusedDxConfig::MmaCore::MmaPolicy, 2>;
constexpr size_t FUSED_DX_NORM_SMEM_BYTES = sizeof(FusedDxMma::SharedStorage);
static_assert(FusedDxMma::WarpCount::kCount * 32 == FUSED_DX_NORM_THREADS);
static_assert(FusedDxMma::FragmentC::kElements == 64);
static_assert(FUSED_DX_NORM_SMEM_BYTES >= FUSED_DX_NORM_ROWS * WIDTH * sizeof(__nv_bfloat16));
static_assert(FUSED_DX_NORM_SMEM_BYTES <= 48 * 1024);

template <int In, bool AddResidual, bool ByteInput = false>
__device__ void stage_fused_dx_norm(
    const __nv_bfloat16* grad, const __nv_bfloat16* weight, float* dh, __nv_bfloat16* dy,
    const float* saved_x, const float* mean, const float* rstd, const float* gamma,
    int rows, bool write_dy, uint8_t* smem, const int64_t* tokens = nullptr
) {
    using Element = cutlass::bfloat16_t;
    using Layout = cutlass::layout::RowMajor;
    static_assert(In % FusedDxTile::kK == 0);
    const int first_row = blockIdx.x * FUSED_DX_NORM_ROWS;
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid & 31;
    FusedDxMma::IteratorA a(FusedDxMma::IteratorA::Params(Layout(In)),
        reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(grad)), {rows, In}, tid, {first_row, 0});
    FusedDxMma::IteratorB b(FusedDxMma::IteratorB::Params(Layout(WIDTH)),
        reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(weight)), {In, WIDTH}, tid, {0, 0});
    auto& storage = *reinterpret_cast<FusedDxMma::SharedStorage*>(smem);
    FusedDxMma mma(storage, tid, warp, lane);
    FusedDxMma::FragmentC accum;
    accum.clear();
    mma(In / FusedDxTile::kK, accum, a, b, accum);

    // MmaMultistage ends with cp.async.wait_all and a CTA barrier.
    // Repurpose its operand storage for the rounded
    // dX tile; scatter 4-byte MMA pairs so each LN warp can load a 256-wide row.
    auto* tile_dx = reinterpret_cast<__nv_bfloat16*>(smem);
    const int warp_row = (warp % 2) * FusedDxWarp::kM;
    const int warp_col = (warp / 2) * FusedDxWarp::kN;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = warp_col + n * 8 + 2 * (lane & 3);
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = warp_row + 16 * m + (lane >> 2) + 8 * half;
                const int i = 4 * (m + 2 * n) + 2 * half;
                auto* dst = reinterpret_cast<uint32_t*>(tile_dx + swizzle_256(row, col));
                *dst = pack_bf16x2(accum[i], accum[i + 1]);
            }
        }
    }
    __syncthreads();
    stage_shared_dx_norm<AddResidual, ByteInput>(dh, dy, tile_dx, saved_x, mean, rstd, gamma,
                            first_row, min(FUSED_DX_NORM_ROWS, rows - first_row), write_dy, tokens);
}

}  // namespace hutter_l40s
#endif
