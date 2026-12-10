// Device-scheduled SM75 grouped GEMMs for the top-1 expert MLP.
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"

namespace {

using Input = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Problem = cutlass::gemm::GemmCoord;

enum Operation { Forward = 0, InputGradient = 1, WeightGradient = 2, GeluGradient = 3 };
constexpr int kExperts = 4;

template <Operation op>
using Output = std::conditional_t<op == WeightGradient, float, Input>;

template <typename Out>
struct Arguments {
    Problem* problems;
    Input** a;
    Input** b;
    Out** c;
    Out** d;
    int64_t* lda;
    int64_t* ldb;
    int64_t* ldd;

    Arguments(int64_t* storage, int groups)
        : problems(reinterpret_cast<Problem*>(storage)),
          a(reinterpret_cast<Input**>(storage + 2 * groups)),
          b(reinterpret_cast<Input**>(storage + 3 * groups)),
          c(reinterpret_cast<Out**>(storage + 4 * groups)),
          d(reinterpret_cast<Out**>(storage + 5 * groups)),
          lda(storage + 6 * groups),
          ldb(storage + 7 * groups),
          ldd(storage + 8 * groups) {
        static_assert(sizeof(Problem) <= 2 * sizeof(int64_t));
    }
};

template <Operation op>
__global__ void build_arguments(
    Arguments<Output<op>> args, Input* a, Input* b, Output<op>* c, Output<op>* d,
    int32_t const* offsets, int n, int k, int splits) {
    int group = threadIdx.x;
    if (group >= kExperts * splits) {
        return;
    }
    int expert = group % kExperts;
    int first = offsets[expert];
    int last = offsets[expert + 1];
    if constexpr (op == WeightGradient) {
        // n and k are output and input features. Divide each expert's token
        // dimension into independent FP32 partials for its weight gradient.
        int chunk = ((last - first + splits * 32 - 1) / (splits * 32)) * 32;
        int start = min(last, first + (group / kExperts) * chunk);
        int end = min(last, start + chunk);
        args.problems[group] = Problem(n, k, end - start);
        args.a[group] = a + start * n;
        args.b[group] = b + start * k;
        args.d[group] = d + group * n * k;
        args.lda[group] = n;
        args.ldb[group] = k;
        args.ldd[group] = k;
    } else {
        args.problems[group] = Problem(last - first, n, k);
        args.a[group] = a + first * k;
        args.b[group] = b + expert * n * k;
        args.d[group] = d + first * n;
        args.lda[group] = k;
        args.ldb[group] = op == Forward ? k : n;
        args.ldd[group] = n;
    }
    if constexpr (op == GeluGradient) {
        args.c[group] = c + first * n;
    } else {
        args.c[group] = args.d[group];
    }
}

class GeluBackwardEpilogue : public cutlass::epilogue::thread::LinearCombination<Input, 8, float, float> {
    using Base = cutlass::epilogue::thread::LinearCombination<Input, 8, float, float>;

public:
    using Base::Base;
    using Base::operator();

    CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }

    CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const& acc, FragmentSource const& pre) const {
        FragmentOutput result;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i) {
            float x = float(pre[i]);
            // Round the matmul as in the unfused FP16 path before GELU backward.
            float grad = float(Input(acc[i]));
            float pdf = 0.3989422804014327f * __expf(-0.5f * x * x);
            // Abramowitz and Stegun 26.2.17 reuses the PDF for the CDF.
            float t = __fdividef(1.0f, 1.0f + 0.2316419f * fabsf(x));
            float poly = fmaf(1.330274429f, t, -1.821255978f);
            poly = fmaf(poly, t, 1.781477937f);
            poly = fmaf(poly, t, -0.356563782f);
            poly = fmaf(poly, t, 0.319381530f);
            float tail = pdf * t * poly;
            float cdf = x < 0.0f ? tail : 1.0f - tail;
            result[i] = Input(grad * (cdf + x * pdf));
        }
        return result;
    }
};

template <Operation op, int TileM = 64, int TileN = 128, int WarpM = 32, int WarpN = 64, int TileK = 32>
int launch(
    void* a, void* b, void* c, void* d, int32_t const* offsets, int64_t* storage,
    int n, int k, int splits, int blocks, cudaStream_t stream) {
    using Out = Output<op>;
    using LayoutA = std::conditional_t<op == WeightGradient, Col, Row>;
    using LayoutB = std::conditional_t<op == Forward, Col, Row>;
    using Epilogue = std::conditional_t<op == GeluGradient, GeluBackwardEpilogue,
        cutlass::epilogue::thread::LinearCombination<Out, 16 / sizeof(Out), float, float>>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
        Input, LayoutA, cutlass::ComplexTransform::kNone, 8,
        Input, LayoutB, cutlass::ComplexTransform::kNone, 8,
        Out, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
        cutlass::gemm::GemmShape<TileM, TileN, TileK>, cutlass::gemm::GemmShape<WarpM, WarpN, TileK>,
        cutlass::gemm::GemmShape<16, 8, 8>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmGrouped<Kernel>;
    int groups = kExperts * splits;
    Arguments<Out> args(storage, groups);
    build_arguments<op><<<1, 32, 0, stream>>>(
        args, static_cast<Input*>(a), static_cast<Input*>(b), static_cast<Out*>(c),
        static_cast<Out*>(d), offsets, n, k, splits);
    if (cudaGetLastError() != cudaSuccess) {
        return -1;
    }
    typename Gemm::Arguments config(args.problems, groups, blocks, {1.0f, 0.0f},
        args.a, args.b, args.c, args.d, args.lda, args.ldb, args.ldd, args.ldd);
    Gemm gemm;
    return static_cast<int>(gemm(config, nullptr, stream));
}

template <Operation op>
int dispatch(
    void* a, void* b, void* c, void* d, int32_t const* offsets, int64_t* storage,
    int n, int k, int splits, int tile, int blocks, cudaStream_t stream) {
    if (tile == 1) {
        return launch<op, 128, 128, 64, 64>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
    }
    if (tile == 2) {
        return launch<op, 128, 64, 64, 32>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
    }
    if (tile == 3) {
        return launch<op, 64, 64, 32, 32>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
    }
    if (tile == 4) {
        return launch<op, 128, 128, 64, 64, 16>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
    }
    if (tile == 5 && op == WeightGradient) {
        return launch<op, 128, 64, 64, 32, 64>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
    }
    return launch<op>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
}

} // namespace

extern "C" int hutter_grouped_gemm_tuned_swiglu() { return 1; }

extern "C" int hutter_grouped_gemm(
    int operation, void* a, void* b, void* c, void* d, int32_t const* offsets, int64_t* storage,
    int n, int k, int splits, int tile, int blocks, cudaStream_t stream) {
    switch (operation) {
        case Forward: return dispatch<Forward>(a, b, c, d, offsets, storage, n, k, splits, tile, blocks, stream);
        case InputGradient:
            return dispatch<InputGradient>(a, b, c, d, offsets, storage, n, k, splits, tile, blocks, stream);
        case WeightGradient:
            return dispatch<WeightGradient>(a, b, c, d, offsets, storage, n, k, splits, tile, blocks, stream);
        case GeluGradient:
            return launch<GeluGradient>(a, b, c, d, offsets, storage, n, k, splits, blocks, stream);
        default: return -2;
    }
}
