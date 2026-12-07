#pragma once

#ifdef HUTTER_L40S_CUTLASS
#include "cutlass/gemm/kernel/default_gemm.h"
#include "mlp_grad_stages.cuh"

namespace hutter_l40s {

using CutlassDw128Output = cutlass::epilogue::thread::LinearCombination<
    float, 4, float, float, cutlass::epilogue::thread::ScaleType::Nothing>;
using CutlassDw128Gemm = typename cutlass::gemm::kernel::DefaultGemm<
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor, 8,
    cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, CutlassDw128Output,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3, false, cutlass::arch::OpMultiplyAdd>::GemmKernel;

__host__ __device__ constexpr int cutlass_dw128_blocks(int rows) {
    return 2 * (WIDTH * MLP_DIM / (128 * 128)) * mlp_dw_splits(rows);
}

// One launch computes both weight gradients. A block owns one 128-square
// output tile for one token split of either dZ^T X or dY^T GELU(Z).
__device__ inline void stage_cutlass_dw128(
    const __nv_bfloat16* dz, const __nv_bfloat16* x, const __nv_bfloat16* dy,
    const __nv_bfloat16* gelu, float* partials, int rows, uint8_t* smem
) {
    using Element = cutlass::bfloat16_t;
    using RowMajor = cutlass::layout::RowMajor;
    using ColumnMajor = cutlass::layout::ColumnMajor;
    using Mma = CutlassDw128Gemm::Mma;
    using Epilogue = CutlassDw128Gemm::Epilogue;
    using OutputIterator = Epilogue::OutputTileIterator;
    constexpr int tile = Mma::Shape::kM;
    constexpr int panel = Mma::Shape::kK;
    constexpr int tiles = WIDTH * MLP_DIM / (tile * tile);
    static_assert(CutlassDw128Gemm::kThreadCount == BLOCK_THREADS);
    static_assert(alignof(CutlassDw128Gemm::SharedStorage) <= 16);
    static_assert(Mma::Shape::kN == tile && WIDTH % tile == 0 && MLP_DIM % tile == 0);

    const int splits = mlp_dw_splits(rows);
    const int id = blockIdx.x;
    const int out_tile = id % tiles;
    const int split = id / tiles % splits;
    const int matrix = id / (tiles * splits);
    const int m = matrix == 0 ? MLP_DIM : WIDTH;
    const int n = matrix == 0 ? WIDTH : MLP_DIM;
    const int m0 = out_tile / (n / tile) * tile;
    const int n0 = out_tile % (n / tile) * tile;
    const int panels = (rows + panel - 1) / panel;
    const int first_panel = split * panels / splits;
    const int last_panel = (split + 1) * panels / splits;
    const int begin = first_panel * panel;
    const int valid_k = min(rows, last_panel * panel) - begin;
    const int thread = threadIdx.x;
    const int warp = cutlass::canonical_warp_idx_sync();
    const int lane = thread & 31;
    auto& storage = *reinterpret_cast<CutlassDw128Gemm::SharedStorage*>(smem);

    // Left is the column-major view of a row-major token-by-channel operand.
    const auto* left = (matrix == 0 ? dz : dy) + begin * m;
    const auto* right = (matrix == 0 ? x : gelu) + begin * n;
    Mma::IteratorA a(Mma::IteratorA::Params(ColumnMajor(m)),
                     reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(left)),
                     {m, valid_k}, thread, {m0, 0});
    Mma::IteratorB b(Mma::IteratorB::Params(RowMajor(n)),
                     reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(right)),
                     {valid_k, n}, thread, {0, n0});
    Mma mma(storage.main_loop, thread, warp, lane);
    Mma::FragmentC accum;
    accum.clear();
    mma(last_panel - first_panel, accum, a, b, accum);

    const int partial_tile = (matrix * tiles + out_tile) * splits + split;
    OutputIterator out(OutputIterator::Params(RowMajor(tile)), partials + partial_tile * tile * tile,
                       {tile, tile}, thread, {0, 0});
    Epilogue epilogue(storage.epilogue, thread, warp, lane);
    epilogue(CutlassDw128Output(CutlassDw128Output::Params()), out, accum, out);
}

}  // namespace hutter_l40s
#endif
