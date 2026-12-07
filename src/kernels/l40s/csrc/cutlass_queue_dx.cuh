#pragma once

#ifdef HUTTER_L40S_CUTLASS
#include "cutlass/gemm/kernel/default_gemm.h"
#include "megakernel_types.h"

namespace hutter_l40s {

using CutlassDxOutput = cutlass::epilogue::thread::LinearCombination<
    cutlass::bfloat16_t, 8, float, float, cutlass::epilogue::thread::ScaleType::Nothing>;
template <int Tile>
using CutlassDxGemm = typename cutlass::gemm::kernel::DefaultGemm<
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<Tile, Tile, 32>, cutlass::gemm::GemmShape<Tile / 2, Tile / 2, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, CutlassDxOutput,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3, false, cutlass::arch::OpMultiplyAdd>::GemmKernel;

template <int Tile, int In = MLP_DIM>
__device__ inline void stage_cutlass_dx_tile(
    const __nv_bfloat16* grad, const __nv_bfloat16* weight, __nv_bfloat16* dx,
    int rows, int row_tile, int column_tile, uint8_t* smem
) {
    using Element = cutlass::bfloat16_t;
    using Gemm = CutlassDxGemm<Tile>;
    using Mma = typename Gemm::Mma;
    using Epilogue = typename Gemm::Epilogue;
    using OutputIterator = typename Epilogue::OutputTileIterator;
    using Layout = cutlass::layout::RowMajor;
    static_assert(Gemm::kThreadCount == BLOCK_THREADS);
    static_assert(alignof(typename Gemm::SharedStorage) <= 16);
    auto& storage = *reinterpret_cast<typename Gemm::SharedStorage*>(smem);
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid & 31;
    const int row = row_tile * Tile, col = column_tile * Tile;

    // CUTLASS 2.x iterators take a mutable pointer even for read-only operands.
    static_assert(In % Mma::Shape::kK == 0);
    typename Mma::IteratorA a(typename Mma::IteratorA::Params(Layout(In)), reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(grad)),
                     {rows, In}, tid, {row, 0});
    typename Mma::IteratorB b(typename Mma::IteratorB::Params(Layout(WIDTH)), reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(weight)),
                     {In, WIDTH}, tid, {0, col});
    Mma mma(storage.main_loop, tid, warp, lane);
    typename Mma::FragmentC accum;
    accum.clear();
    mma(In / Mma::Shape::kK, accum, a, b, accum);

    OutputIterator out(typename OutputIterator::Params(Layout(WIDTH)), reinterpret_cast<Element*>(dx),
                       {rows, WIDTH}, tid, {row, col});
    Epilogue epilogue(storage.epilogue, tid, warp, lane);
    epilogue(CutlassDxOutput(CutlassDxOutput::Params()), out, accum, out);
}

}  // namespace hutter_l40s
#endif
