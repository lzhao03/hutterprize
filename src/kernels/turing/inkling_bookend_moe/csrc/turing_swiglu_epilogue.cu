// SM75 grouped GEMMs with fused capped SwiGLU epilogues.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"

namespace {
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
constexpr int Width = 256;
constexpr int Hidden = 680;
constexpr int Experts = 4;
constexpr int Rows = 16384;

__device__ __forceinline__ float tanh_fast(float input) {
    float result;
    asm("tanh.approx.f32 %0, %1;" : "=f"(result) : "f"(input));
    return result;
}

template<class Base>
class SwigluIterator : public Base {
    using Map = typename Base::ThreadMap;
    const Half* preactivation_;
    Half* gradient_;
    const Half* bias_;

public:
    CUTLASS_DEVICE SwigluIterator(typename Base::Params params, const Half* preactivation,
                                 const Half* bias, Half* gradient, cutlass::MatrixCoord size,
                                 int tid, cutlass::MatrixCoord origin)
        : Base(params, nullptr, size, tid, origin), preactivation_(preactivation),
          gradient_(gradient), bias_(bias) {}

    CUTLASS_DEVICE void store(const typename Base::Fragment& f) const {
        constexpr int V = Base::kElementsPerAccess;
        static_assert(V == 8);
        using Vec = cutlass::AlignedArray<Half, V>;
        #pragma unroll
        for (int cluster = 0; cluster < Map::Iterations::kCluster; ++cluster) {
            #pragma unroll
            for (int group = 0; group < Map::Iterations::kGroup; ++group) {
                #pragma unroll
                for (int row = 0; row < Map::Iterations::kRow; ++row) {
                    const int frag_row = row + Map::Iterations::kRow * (group + Map::Iterations::kGroup * cluster);
                    const int y = this->thread_start_row() + row * Map::Delta::kRow
                        + group * Map::Delta::kGroup + cluster * Map::Delta::kCluster;
                    #pragma unroll
                    for (int column = 0; column < Map::Iterations::kColumn; ++column) {
                        const int x = this->thread_start_column() + column * Map::Delta::kColumn;
                        if (y >= this->extent_row() || x >= this->extent_column()) continue;
                        const int fstart = (frag_row * Map::Iterations::kColumn + column) * V;
                        const int index = y * (2 * Hidden) + x;
                        Vec gate = *reinterpret_cast<const Vec*>(preactivation_ + index);
                        Vec up = *reinterpret_cast<const Vec*>(preactivation_ + index + Hidden);
                        const Vec gb = *reinterpret_cast<const Vec*>(bias_ + x);
                        const Vec ub = *reinterpret_cast<const Vec*>(bias_ + x + Hidden);
                        #pragma unroll
                        for (int i = 0; i < V; ++i) {
                            const float g = float(gate[i]) + float(gb[i]);
                            const float u = float(up[i]) + float(ub[i]);
                            const float tg = tanh_fast(g * .25f);
                            const float tu = tanh_fast(u * .04f);
                            const float sig = __fdividef(1.f, 1.f + __expf(-g));
                            const float act = 4.f * tg * sig;
                            // The FP32 GEMM result is rounded to FP16 by the epilogue before this step.
                            const float dy = float(f[fstart + i]);
                            gate[i] = Half(dy * (25.f * tu) * (sig * (1.f - tg * tg) + act * (1.f - sig)));
                            up[i] = Half(dy * act * (1.f - tu * tu));
                        }
                        *reinterpret_cast<Vec*>(gradient_ + index) = gate;
                        *reinterpret_cast<Vec*>(gradient_ + index + Hidden) = up;
                    }
                }
            }
        }
    }
};

template<class Base>
class DownScatterIterator : public Base {
    using Map = typename Base::ThreadMap;
    const Half* bias_;
    const Half* scale_;
    const int64_t* order_;
    Half* out_;

public:
    CUTLASS_DEVICE DownScatterIterator(typename Base::Params params, const Half* bias,
                                      const Half* scale, const int64_t* order, Half* out,
                                      cutlass::MatrixCoord size, int tid, cutlass::MatrixCoord origin)
        : Base(params, nullptr, size, tid, origin), bias_(bias), scale_(scale), order_(order), out_(out) {}

    CUTLASS_DEVICE void store(const typename Base::Fragment& f) const {
        constexpr int V = Base::kElementsPerAccess;
        static_assert(V == 8);
        using Vec = cutlass::AlignedArray<Half, V>;
        #pragma unroll
        for (int cluster = 0; cluster < Map::Iterations::kCluster; ++cluster) {
            #pragma unroll
            for (int group = 0; group < Map::Iterations::kGroup; ++group) {
                #pragma unroll
                for (int row = 0; row < Map::Iterations::kRow; ++row) {
                    const int frag_row = row + Map::Iterations::kRow * (group + Map::Iterations::kGroup * cluster);
                    const int y = this->thread_start_row() + row * Map::Delta::kRow
                        + group * Map::Delta::kGroup + cluster * Map::Delta::kCluster;
                    if (y >= this->extent_row()) continue;
                    const int64_t original = order_[y];
                    const float scale = float(scale_[original]);
                    #pragma unroll
                    for (int column = 0; column < Map::Iterations::kColumn; ++column) {
                        const int x = this->thread_start_column() + column * Map::Delta::kColumn;
                        if (x >= this->extent_column()) continue;
                        const int fstart = (frag_row * Map::Iterations::kColumn + column) * V;
                        const Vec bias = *reinterpret_cast<const Vec*>(bias_ + x);
                        Vec value;
                        #pragma unroll
                        for (int i = 0; i < V; ++i) {
                            value[i] = Half((float(f[fstart + i]) + float(bias[i])) * scale);
                        }
                        *reinterpret_cast<Vec*>(out_ + original * Width + x) = value;
                    }
                }
            }
        }
    }
};

struct DownScatterParams {
    Half* hidden;
    Half* weight;
    const Half* bias;
    const Half* scale;
    const int64_t* order;
    Half* out;
    const int* offsets;
};

template<class Kernel>
struct DownScatterGemm {
    using Mma = typename Kernel::Mma;
    using StockEpilogue = typename Kernel::Epilogue;
    using Iterator = DownScatterIterator<typename StockEpilogue::OutputTileIterator>;
    using Op = typename StockEpilogue::OutputOp;
    using Epilogue = cutlass::epilogue::threadblock::Epilogue<
        typename StockEpilogue::Shape, typename StockEpilogue::WarpMmaOperator,
        StockEpilogue::kPartitionsK, Iterator, typename StockEpilogue::AccumulatorFragmentIterator,
        typename StockEpilogue::WarpTileIterator, typename StockEpilogue::SharedLoadIterator,
        Op, typename StockEpilogue::Padding, StockEpilogue::Base::kFragmentsPerIteration>;
    union Storage {
        typename Mma::SharedStorage main;
        typename Epilogue::SharedStorage epi;
    };
    static constexpr int Threads = Kernel::kThreadCount;

    CUTLASS_DEVICE void run(DownScatterParams p, Storage& storage) {
        constexpr int M = Mma::Shape::kM;
        constexpr int N = Mma::Shape::kN;
        constexpr int K = Mma::Shape::kK;
        constexpr int NTiles = (Width + N - 1) / N;
        int ends[Experts];
        int tiles = 0;
        #pragma unroll
        for (int expert = 0; expert < Experts; ++expert) {
            tiles += (p.offsets[expert + 1] - p.offsets[expert] + M - 1) / M;
            ends[expert] = tiles;
        }
        const int tile = blockIdx.x / NTiles;
        if (tile >= tiles) return;
        const int e = (tile >= ends[0]) + (tile >= ends[1]) + (tile >= ends[2]);
        const int start = p.offsets[e];
        const int rows = p.offsets[e + 1] - start;
        const int m = (tile - (e == 0 ? 0 : ends[e - 1])) * M;
        const int n = (blockIdx.x % NTiles) * N;
        const int tid = threadIdx.x;
        const int warp = cutlass::canonical_warp_idx_sync();
        const int lane = tid % 32;
        typename Mma::IteratorA a(Row(Hidden), p.hidden + start * Hidden, {rows, Hidden}, tid, {m, 0});
        typename Mma::IteratorB b(cutlass::layout::ColumnMajor(Hidden), p.weight + e * Width * Hidden,
                                  {Hidden, Width}, tid, {0, n});
        typename Mma::FragmentC sum;
        sum.clear();
        Mma mma(storage.main, tid, warp, lane);
        mma((Hidden + K - 1) / K, sum, a, b, sum);
        typename Iterator::Params layout{Row(Width)};
        Iterator dest(layout, p.bias, p.scale, p.order + start, p.out,
                      {rows, Width}, tid, {m, n});
        Epilogue epilogue(storage.epi, tid, warp, lane);
        epilogue(Op(typename Op::Params(1.f, 0.f)), dest, sum);
    }
};

template<class Kernel>
__global__ void down_scatter_entry(const __grid_constant__ DownScatterParams p) {
    extern __shared__ int shared[];
    using Fused = DownScatterGemm<Kernel>;
    Fused{}.run(p, *reinterpret_cast<typename Fused::Storage*>(shared));
}

template<int M, int N, int K, int WarpM, int WarpN>
int launch_down_scatter(DownScatterParams p, cudaStream_t stream) {
    using Output = cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
        Half, Row, cutlass::ComplexTransform::kNone, 8,
        Half, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
        Half, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<M, N, K>, cutlass::gemm::GemmShape<WarpM, WarpN, K>,
        cutlass::gemm::GemmShape<16, 8, 8>, Output,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
    using Fused = DownScatterGemm<Kernel>;
    constexpr int shared = sizeof(typename Fused::Storage);
    constexpr int blocks = (Rows / M + Experts - 1) * ((Width + N - 1) / N);
    if constexpr (shared > 49152) {
        auto status = cudaFuncSetAttribute(down_scatter_entry<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    down_scatter_entry<Kernel><<<blocks, Fused::Threads, shared, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

struct BackwardParams {
    Half* x;
    Half* w;
    const Half* preactivation;
    const Half* bias;
    Half* out;
    const int* offsets;
};

template<class Kernel>
struct SwigluGemm {
    using Mma = typename Kernel::Mma;
    using StockEpilogue = typename Kernel::Epilogue;
    using Iterator = SwigluIterator<typename StockEpilogue::OutputTileIterator>;
    using Op = typename StockEpilogue::OutputOp;
    using Epilogue = cutlass::epilogue::threadblock::Epilogue<
        typename StockEpilogue::Shape, typename StockEpilogue::WarpMmaOperator,
        StockEpilogue::kPartitionsK, Iterator, typename StockEpilogue::AccumulatorFragmentIterator,
        typename StockEpilogue::WarpTileIterator, typename StockEpilogue::SharedLoadIterator,
        Op, typename StockEpilogue::Padding, StockEpilogue::Base::kFragmentsPerIteration>;
    union Storage {
        typename Mma::SharedStorage main;
        typename Epilogue::SharedStorage epi;
    };
    static constexpr int Threads = Kernel::kThreadCount;

    CUTLASS_DEVICE void run(BackwardParams p, Storage& storage) {
        constexpr int M = Mma::Shape::kM;
        constexpr int N = Mma::Shape::kN;
        constexpr int K = Mma::Shape::kK;
        constexpr int NTiles = (Hidden + N - 1) / N;
        int ends[Experts];
        int tiles = 0;
        #pragma unroll
        for (int expert = 0; expert < Experts; ++expert) {
            tiles += (p.offsets[expert + 1] - p.offsets[expert] + M - 1) / M;
            ends[expert] = tiles;
        }
        const int tile = blockIdx.x / NTiles;
        if (tile >= tiles) return;
        const int e = (tile >= ends[0]) + (tile >= ends[1]) + (tile >= ends[2]);
        const int start = p.offsets[e];
        const int rows = p.offsets[e + 1] - start;
        const int m = (tile - (e == 0 ? 0 : ends[e - 1])) * M;
        const int n = (blockIdx.x % NTiles) * N;
        const int tid = threadIdx.x;
        const int warp = cutlass::canonical_warp_idx_sync();
        const int lane = tid % 32;
        typename Mma::IteratorA a(Row(Width), p.x + start * Width, {rows, Width}, tid, {m, 0});
        typename Mma::IteratorB b(Row(Hidden), p.w + e * Hidden * Width,
                                  {Width, Hidden}, tid, {0, n});
        typename Mma::FragmentC sum;
        sum.clear();
        Mma mma(storage.main, tid, warp, lane);
        mma(Width / K, sum, a, b, sum);
        typename Iterator::Params layout{Row(Hidden)};
        Iterator dest(layout, p.preactivation + start * 2 * Hidden, p.bias,
                      p.out + start * 2 * Hidden, {rows, Hidden}, tid, {m, n});
        Epilogue epilogue(storage.epi, tid, warp, lane);
        epilogue(Op(typename Op::Params(1.f, 0.f)), dest, sum);
    }
};

template<class Kernel>
__global__ void backward_entry(const __grid_constant__ BackwardParams p) {
    extern __shared__ int shared[];
    using Fused = SwigluGemm<Kernel>;
    Fused{}.run(p, *reinterpret_cast<typename Fused::Storage*>(shared));
}

template<int M, int N, int K, int WarpM, int WarpN>
int launch_backward(BackwardParams p, cudaStream_t stream) {
    using Output = cutlass::epilogue::thread::LinearCombination<Half, 8, float, float>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
        Half, Row, cutlass::ComplexTransform::kNone, 8, Half, Row, cutlass::ComplexTransform::kNone, 8,
        Half, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<M, N, K>, cutlass::gemm::GemmShape<WarpM, WarpN, K>,
        cutlass::gemm::GemmShape<16, 8, 8>, Output,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
    using Fused = SwigluGemm<Kernel>;
    constexpr int shared = sizeof(typename Fused::Storage);
    constexpr int blocks = (Rows / M + Experts - 1) * ((Hidden + N - 1) / N);
    if constexpr (shared > 49152) {
        auto status = cudaFuncSetAttribute(backward_entry<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        if (status != cudaSuccess) return static_cast<int>(status);
    }
    backward_entry<Kernel><<<blocks, Fused::Threads, shared, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

BackwardParams backward_params(Half* gradient, Half* weight, const Half* preactivation,
                               const Half* bias, Half* out, const int* offsets) {
    return BackwardParams{gradient, weight, preactivation, bias, out, offsets};
}

}  // namespace

extern "C" int hutter_down_scatter_forward(
    Half* hidden, Half* weight, const Half* bias, Half* out, const int64_t* order,
    const Half* scale, const int* offsets, int tile, cudaStream_t stream) {
    DownScatterParams params{hidden, weight, bias, scale, order, out, offsets};
    if (tile == 0) return launch_down_scatter<128, 128, 16, 64, 64>(params, stream);
    if (tile == 1) return launch_down_scatter<128, 128, 32, 64, 64>(params, stream);
    if (tile == 2) return launch_down_scatter<128, 64, 32, 64, 32>(params, stream);
    return launch_down_scatter<128, 128, 32, 64, 64>(params, stream);
}

extern "C" int hutter_capped_swiglu_backward(
    Half* gradient, Half* weight, const Half* preactivation, const Half* bias, Half* out,
    const int* offsets, cudaStream_t stream) {
    return launch_backward<64, 64, 32, 32, 32>(
        backward_params(gradient, weight, preactivation, bias, out, offsets), stream);
}
