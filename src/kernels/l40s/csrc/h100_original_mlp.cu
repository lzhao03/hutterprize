#include "h100_original_mlp.cuh"
#include "chained_mlp_stages.cuh"
#include "h100_visit_wgmma.cuh"

#include <utility>

namespace {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
namespace gmma = cute::SM90::GMMA;
constexpr int tile_rows = 128, channels = 32, tiles = MLP_DIM / channels;
constexpr int tile_bytes = channels * WIDTH * sizeof(Bf);
struct alignas(64) Maps { CUtensorMap up, down; };
struct alignas(1024) Weights {
    Bf up[4][channels][64];      // four 128B-swizzled 64-wide K slices
    Bf down[WIDTH][channels];    // one 64B-swizzled 32-wide K slice
};

template<int Depth> struct alignas(1024) Shared {
    static constexpr int slots = Depth + 1;
    Bf x[4][tile_rows][64];
    union {
        Bf normalized[tile_rows * WIDTH];
        Weights weights[slots];
    };
    uint64_t ready[slots], released[slots];
};

template<int Depth> constexpr size_t shared_bytes = sizeof(Shared<Depth>) + alignof(Shared<Depth>) - 1;
static_assert(shared_bytes<4> <= 227 * 1024);

CUresult encode(CUtensorMap& map, const Bf* src, int k, int n, unsigned box_k, unsigned box_n,
                CUtensorMapSwizzle swizzle) {
    const cuuint64_t extents[] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(n)};
    const cuuint64_t strides[] = {k * sizeof(Bf)};
    const cuuint32_t box[] = {box_k, box_n}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<Bf*>(src), extents, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void tma(Bf* dst, const CUtensorMap* map, int k, int n, uint32_t barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::
                 "r"(h100_wg::shared_address(dst)), "l"(map), "r"(k), "r"(n), "r"(barrier) : "memory");
}

template<int Depth>
__device__ __forceinline__ void load_panel(Shared<Depth>& s, const Maps& maps, int panel) {
    const int slot = panel % s.slots;
    const uint32_t ready = h100_wg::shared_address(&s.ready[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                 "r"(ready), "r"(2 * tile_bytes) : "memory");
    #pragma unroll
    for (int part = 0; part < 4; ++part)
        tma(&s.weights[slot].up[part][0][0], &maps.up, part * 64, panel * channels, ready);
    tma(&s.weights[slot].down[0][0], &maps.down, panel * channels, 0, ready);
}

// With a K-major 64B swizzle, eight rows occupy 512 bytes and the swizzle code is 2.
__device__ __forceinline__ uint64_t down_descriptor(const Bf* addr) {
    return (2ull << 62) | (32ull << 32) | (1ull << 16) | (h100_wg::shared_address(addr) >> 4);
}

template<class T, int N>
__device__ __forceinline__ void fence_regs(T (&values)[N]) {
    #pragma unroll
    for (int i = 0; i < N; ++i) cute::warpgroup_fence_operand(values[i]);
}

using Up = gmma::MMA_64x32x16_F32BF16BF16_SS<gmma::Major::K, gmma::Major::K>;
using Down = gmma::MMA_64x256x16_F32BF16BF16_RS<gmma::Major::K, gmma::Major::K>;

template<int... I>
__device__ __forceinline__ void issue_up(uint64_t x, uint64_t w, float (&z)[16],
                                         std::integer_sequence<int, I...>) {
    Up::fma(x, w, z[I]...);
}
template<int... I>
__device__ __forceinline__ void issue_down(const uint32_t* a, uint64_t w, float (&out)[128],
                                           std::integer_sequence<int, I...>) {
    Down::fma(a[0], a[1], a[2], a[3], w, out[I]...);
}

template<int Depth>
__device__ __forceinline__ void up(Shared<Depth>& s, int panel, float (&z)[16]) {
    const int slot = panel % s.slots;
    h100_wg::wait_phase(&s.ready[slot], (panel / s.slots) & 1);
    const int row = (threadIdx.x / 128) * 64;
    fence_regs(z);
    cute::warpgroup_arrive();
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            issue_up(h100_wg::descriptor(&s.x[part][row][k]),
                     h100_wg::descriptor(&s.weights[slot].up[part][0][k]), z,
                     std::make_integer_sequence<int,16>{});
        }
    }
    cute::warpgroup_commit_batch();
}

__device__ __forceinline__ void activate(const H100Visit& p, const H100VisitTape& tape,
                                         int panel, float (&z)[16], uint32_t (&a)[8]) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * tile_rows + (threadIdx.x / 32) * 16 + lane / 4;
    const int rows = p.seq * p.batch;
    #pragma unroll
    for (int n = 0; n < 4; n += 2) {
        uint32_t saved[2][2];
        #pragma unroll
        for (int fragment = 0; fragment < 2; ++fragment) {
            const int col = panel * channels + (n + fragment) * 8 + 2 * (lane & 3);
            const auto bias = chained_mlp_bias_pair<true, true>(p.up_b + col);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int i = (n + fragment) * 4 + half * 2;
                const float z0 = round_bf16_to_f32(z[i] + bias.x);
                const float z1 = round_bf16_to_f32(z[i + 1] + bias.y);
                saved[fragment][half] = pack_bf16x2(z0, z1);
                a[n * 2 + fragment * 2 + half] = pack_bf16x2(gelu_exact(z0), gelu_exact(z1));
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half)
            store_mlp_pre_sectors(tape.pre, rows, row + 8 * half, panel * channels + n * 8,
                                  lane, saved[0][half], saved[1][half]);
    }
}

// First issue independent up GEMMs, then wait only for the oldest result.
// At the start of each GELU the remaining groups are either later up GEMMs
// or earlier downs. Distinct register arrays keep their operands alive.
template<int Count, int Depth>
__device__ __forceinline__ void panel_group(Shared<Depth>& s, const Maps& maps, const H100Visit& p,
                                             const H100VisitTape& tape, int first, float (&out)[128]) {
    float z[Count][16] = {};
    uint32_t a[Count][8];
    #pragma unroll
    for (int i = 0; i < Count; ++i) up(s, first + i, z[i]);
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        cute::warpgroup_wait<Count - 1>();
        fence_regs(z[i]);
        const int panel = first + i;
        activate(p, tape, panel, z[i], a[i]);
        fence_regs(a[i]);
        cute::warpgroup_arrive();
        const Weights& w = s.weights[panel % s.slots];
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            issue_down(a[i] + 4 * k, down_descriptor(&w.down[0][16 * k]), out,
                       std::make_integer_sequence<int,128>{});
        cute::warpgroup_commit_batch();
    }
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        fence_regs(a[i]);
        const int panel = first + i, next = panel + s.slots;
        if (next < tiles) {
            const int slot = panel % s.slots;
            if ((threadIdx.x % 128) == 0) {
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::
                             "r"(h100_wg::shared_address(&s.released[slot])) : "memory");
            }
            if (threadIdx.x == 0) {
                h100_wg::wait_phase(&s.released[slot], (panel / s.slots) & 1);
                load_panel(s, maps, next);
            }
        }
    }
}

#ifdef HUTTER_MLP_REGISTER_CAP
#define MLP_REGISTERS __maxnreg__(HUTTER_MLP_REGISTER_CAP)
#else
#define MLP_REGISTERS __launch_bounds__(256, 1)
#endif

template<int Depth>
__global__ MLP_REGISTERS void original_async_mlp(H100Visit p, H100VisitTape tape,
                                                 const __grid_constant__ Maps maps) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    constexpr uintptr_t mask = alignof(Shared<Depth>) - 1;
    const uintptr_t aligned = (reinterpret_cast<uintptr_t>(dynamic) + mask) & ~mask;
    auto& s = *reinterpret_cast<Shared<Depth>*>(aligned);
    const int first = blockIdx.x * tile_rows, rows = p.seq * p.batch;
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < s.slots; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::
                         "r"(h100_wg::shared_address(&s.ready[i])) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" ::
                         "r"(h100_wg::shared_address(&s.released[i])) : "memory");
        }
    }
    stage_layernorm_fwd<true,true,true,false,tile_rows,8>(
        p.mid, p.ln2_w, p.ln2_b, tape.ln2, tape.mean2, tape.rstd2, rows, true, first, s.normalized);
    __syncthreads();
    // Change only shared layout. The old normalization values and saved rows
    // stay identical, and x is then reused by all 32 up projections.
    for (int chunk = threadIdx.x; chunk < tile_rows * WIDTH / 8; chunk += 256) {
        const int r = chunk / (WIDTH / 8), c = (chunk % (WIDTH / 8)) * 8;
        *reinterpret_cast<uint4*>(&s.x[c / 64][r][swizzle_64(r,c % 64) & 63]) =
            *reinterpret_cast<const uint4*>(s.normalized + swizzle_256(r,c));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < s.slots; ++i) load_panel(s, maps, i);
    }

    float out[128] = {};
    fence_regs(out);
    #pragma unroll 1
    for (int panel = 0; panel < tiles - tiles % Depth; panel += Depth)
        panel_group<Depth>(s, maps, p, tape, panel, out);
    if constexpr (tiles % Depth != 0)
        panel_group<tiles % Depth>(s, maps, p, tape, tiles - tiles % Depth, out);
    fence_regs(out);
    const int lane = threadIdx.x & 31, row = first + (threadIdx.x / 32) * 16 + lane / 4;
    #pragma unroll
    for (int n = 0; n < WIDTH / 8; ++n) {
        const int col = n * 8 + 2 * (lane & 3);
        const float2 bias = chained_mlp_bias_pair<true,true>(p.down_b + col);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row + h * 8, i = r * WIDTH + col;
            if (r < rows)
                add_residual_pair(p.mid + i, p.y + i, round_bf16_to_f32(out[4*n + 2*h] + bias.x),
                                  round_bf16_to_f32(out[4*n + 2*h + 1] + bias.y));
        }
    }
}
#undef MLP_REGISTERS

template<int Depth>
cudaError_t launch(const H100Visit& p, const H100VisitTape& tape, const Maps& maps, cudaStream_t stream) {
    original_async_mlp<Depth><<<(p.batch*p.seq + tile_rows - 1) / tile_rows,256,shared_bytes<Depth>,stream>>>(
        p, tape, maps);
    return cudaGetLastError();
}
} // namespace

cudaError_t configure_h100_original_mlp() {
    auto status = cudaFuncSetAttribute(original_async_mlp<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<1>);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(original_async_mlp<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<2>);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(original_async_mlp<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<3>);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(original_async_mlp<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<4>);
    return status;
}

cudaError_t h100_original_mlp_resources(int depth, cudaFuncAttributes* attr) {
    switch (depth) {
    case 1: return cudaFuncGetAttributes(attr, original_async_mlp<1>);
    case 2: return cudaFuncGetAttributes(attr, original_async_mlp<2>);
    case 3: return cudaFuncGetAttributes(attr, original_async_mlp<3>);
    case 4: return cudaFuncGetAttributes(attr, original_async_mlp<4>);
    default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_h100_original_mlp(const H100Visit& p, const H100VisitTape& tape, int depth, cudaStream_t stream) {
    Maps maps{};
    if (p.batch <= 0 || p.seq <= 0 || depth < 1 || depth > 4) return cudaErrorInvalidValue;
    if (encode(maps.up,p.up_w,WIDTH,MLP_DIM,64,channels,CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS ||
        encode(maps.down,p.down_w,MLP_DIM,WIDTH,channels,WIDTH,CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (depth == 1) return launch<1>(p, tape, maps, stream);
    if (depth == 2) return launch<2>(p, tape, maps, stream);
    if (depth == 3) return launch<3>(p, tape, maps, stream);
    return launch<4>(p, tape, maps, stream);
}
