// SM75 grouped Gram and spectral update products for width-256 ANVIL II.
#include <cuda_runtime.h>
#include <algorithm>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"

namespace {
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int MaxShapes = 8;
constexpr int Width = 256;

struct Bank {
    Half* matrix;
    Half* out;
    int length;
    int count;
    int start;
};

struct Parameters {
    Bank banks[MaxShapes];
    Half* square;
    int count;
    int max_length;
    float beta;
};

template <typename Kernel, bool Gram>
struct MatrixBatch {
    using Mma = typename Kernel::Mma;
    using Epilogue = typename Kernel::Epilogue;
    using EpilogueOp = typename Kernel::EpilogueOutputOp;
    using LayoutA = typename Mma::IteratorA::Layout;
    using LayoutB = typename Mma::IteratorB::Layout;
    static constexpr int Threads = Kernel::kThreadCount;

    union Storage {
        typename Mma::SharedStorage main_loop;
        typename Epilogue::SharedStorage epilogue;
    };

    __device__ void operator()(const Parameters& p, Storage& shared) {
        const int matrix = blockIdx.y;
        int bank = 0;
        while (matrix >= p.banks[bank].start + p.banks[bank].count) ++bank;
        const auto& batch = p.banks[bank];
        const int length = batch.length;
        constexpr int BM = Mma::Shape::kM;
        constexpr int BN = Mma::Shape::kN;
        constexpr int BK = Mma::Shape::kK;
        const int n = Gram ? Width : length;
        const int k = Gram ? length : Width;
        const int column_tiles = (n + BN - 1) / BN;
        const int row_tiles = Width / BM;
        const int tile = blockIdx.x;
        if (tile >= row_tiles * column_tiles) return;
        const int matrix_offset = (matrix - batch.start) * Width * length;
        Half* x = batch.matrix + matrix_offset;
        Half* square = p.square + matrix * Width * Width;
        Half* out = Gram ? square : batch.out + matrix_offset;
        const int tid = threadIdx.x;
        const int warp = cutlass::canonical_warp_idx_sync();
        const int lane = tid % 32;
        const int m0 = (tile / column_tiles) * BM;
        const int n0 = (tile % column_tiles) * BN;
        typename Mma::IteratorA read_a(LayoutA(k), Gram ? x : square, {Width, k}, tid, {m0, 0});
        typename Mma::IteratorB read_b(LayoutB(length), x, {k, n}, tid, {0, n0});
        typename Mma::FragmentC acc;
        acc.clear();
        Mma mma(shared.main_loop, tid, warp, lane);
        mma((k + BK - 1) / BK, acc, read_a, read_b, acc);
        typename Epilogue::OutputTileIterator::Params layout{Row(n)};
        typename Epilogue::OutputTileIterator dst(layout, out, {Width, n}, tid, {m0, n0});
        typename Epilogue::OutputTileIterator src(layout, Gram ? out : x, {Width, n}, tid, {m0, n0});
        Epilogue epilogue(shared.epilogue, tid, warp, lane);
        epilogue(EpilogueOp(typename EpilogueOp::Params(1.f, Gram ? 0.f : p.beta)), dst, acc, src);
    }
};

template <typename Op>
__global__ void pipeline(const __grid_constant__ Parameters params) {
    extern __shared__ int buffer[];
    Op{}(params, *reinterpret_cast<typename Op::Storage*>(buffer));
}

template <bool Gram>
int launch(Parameters const& p, cudaStream_t stream) {
    constexpr int tile_size = 128;
    using BLayout = std::conditional_t<Gram, Col, Row>;
    using Epilogue = cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
        Half, Row, cutlass::ComplexTransform::kNone, 8, Half, BLayout, cutlass::ComplexTransform::kNone, 8,
        Half, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<tile_size, tile_size, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
    using Op = MatrixBatch<Kernel, Gram>;
    constexpr int shared = sizeof(typename Op::Storage);
    if constexpr (shared > 49152) {
        auto err = cudaFuncSetAttribute(pipeline<Op>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    const int columns = Gram ? Width : p.max_length;
    const int row_tiles = Width / tile_size;
    const int column_tiles = (columns + tile_size - 1) / tile_size;
    dim3 grid(row_tiles * column_tiles, p.count);
    pipeline<Op><<<grid, Op::Threads, shared, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" int hutter_batch_anvil(
    Half** x, Half** out, const int* counts, const int* widths, Half* square,
    int shapes, int gram, float beta, cudaStream_t stream) {
    if (shapes <= 0 || shapes > MaxShapes) return -1;
    Parameters p{};
    p.square = square;
    p.beta = beta;
    for (int i = 0; i < shapes; ++i) {
        p.banks[i] = {x[i], out[i], widths[i], counts[i], p.count};
        p.max_length = std::max(p.max_length, widths[i]);
        p.count += counts[i];
    }
    return gram ? launch<true>(p, stream) : launch<false>(p, stream);
}
