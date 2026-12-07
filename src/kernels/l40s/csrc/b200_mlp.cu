#include "b200_mlp.cuh"
#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_api.cuh"
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_prefix_route.cuh"
#endif
#include "chained_mlp_stages.cuh"

#include <initializer_list>
#include <type_traits>

namespace {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
constexpr int rows_per_block = 128;

#ifdef HUTTER_B200_BLOCK_DIAGNOSE
// The up epilogue rounds Z to BF16 before GELU. Generate its entire finite
// input domain with the same CUDA math and output rounding as the timed path.
__device__ __align__(128) uint16_t gelu_lut[1 << 16];
__global__ void fill_gelu_lut() {
    const uint16_t index = static_cast<uint16_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const float z = bf16_to_f32(u16_to_bf16(index));
    gelu_lut[index] = bf16_to_u16(__float2bfloat16_rn(gelu_exact(z)));
}
#endif

struct alignas(64) WeightMaps { CUtensorMap up, down; };
template<int N> struct alignas(1024) Weights {
    Bf up[4][N][64];
    Bf down[WIDTH][N];
};
template<B200MlpSchedule Schedule> struct alignas(1024) Shared {
#ifdef HUTTER_B200_MLP_PIPE
    static constexpr bool split_weights = Schedule == B200MlpSchedule::WideSplitWeights;
#else
    static constexpr bool split_weights = false;
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
    static constexpr bool identity = Schedule == B200MlpSchedule::WideTmemIdentity ||
                                     Schedule == B200MlpSchedule::WideTmemIdentityNoPre;
    static constexpr bool skip_pre = Schedule == B200MlpSchedule::WideTmemNoPre ||
                                     Schedule == B200MlpSchedule::WideTmemIdentityNoPre;
    static constexpr bool lookup = Schedule == B200MlpSchedule::WideTmemGeluLut;
    static constexpr bool direct_ln = Schedule == B200MlpSchedule::WideTmemDirectLn;
#else
    static constexpr bool identity = false, skip_pre = false, lookup = false, direct_ln = false;
#endif
    static constexpr bool wide_tmem = Schedule == B200MlpSchedule::WideTmemActivation ||
                                      identity || skip_pre || lookup || direct_ln || split_weights;
    static constexpr bool wide = Schedule == B200MlpSchedule::WideUpOverlap || wide_tmem;
    static constexpr bool tmem_activation = Schedule == B200MlpSchedule::TmemActivation || wide_tmem;
    static constexpr int panel_width = wide ? 64 : 32;
    static constexpr int activation_column = WIDTH + 2 * panel_width;
    static_assert(activation_column + panel_width / 2 <= 512);
    static constexpr int weight_slots = Schedule == B200MlpSchedule::UpDownPrefetch ? 3 : 2;
    static constexpr bool overlap_down = split_weights || Schedule == B200MlpSchedule::UpDownOverlap ||
                                         Schedule == B200MlpSchedule::UpDownPrefetch;
    static constexpr int activated_slots = overlap_down ? 2 : 1;
    Bf x[4][rows_per_block][64];
    union {
        Bf normalized[rows_per_block * WIDTH];
        Weights<panel_width> weights[weight_slots];
    };
    Bf activated[activated_slots][tmem_activation ? 1 : rows_per_block * panel_width];
    uint64_t weight_ready[weight_slots], up_ready[2], down_done[activated_slots];
    uint32_t tmem;
    uint64_t down_weight_ready[split_weights ? 2 : 1];
};
template<B200MlpSchedule S> constexpr size_t shared_bytes = sizeof(Shared<S>) + alignof(Shared<S>) - 1;
static_assert(shared_bytes<B200MlpSchedule::UpDownPrefetch> <= 227 * 1024);
static_assert(shared_bytes<B200MlpSchedule::WideUpOverlap> <= 227 * 1024);

CUresult encode(CUtensorMap& map, const Bf* src, int k, int n, unsigned box_k,
                unsigned box_n, CUtensorMapSwizzle swizzle) {
    const cuuint64_t extents[] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(n)};
    const cuuint64_t strides[] = {k * sizeof(Bf)};
    const cuuint32_t box[] = {box_k, box_n}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<Bf*>(src), extents, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ uint32_t smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void init_bar(uint64_t* ptr) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(ptr)) : "memory");
}

__device__ __forceinline__ void wait_bar(const uint64_t* ptr, int phase) {
    asm volatile("{ .reg .pred ready; again: "
                 "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1; "
                 "@!ready bra.uni again; }" :: "r"(smem(ptr)), "r"(phase) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void commit(uint64_t* ptr) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(smem(ptr)) : "memory");
}

__device__ __forceinline__ void copy(Bf* dst, const CUtensorMap* map, int k, int n, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::
                 "r"(smem(dst)), "l"(map), "r"(k), "r"(n), "r"(bar) : "memory");
}

template<B200MlpSchedule S>
__device__ __forceinline__ void load_up_weights(Shared<S>& s, const WeightMaps& maps, int panel) {
    constexpr int panel_width = Shared<S>::panel_width;
    constexpr int panel_bytes = panel_width * WIDTH * sizeof(Bf);
    const int slot = panel % s.weight_slots;
    const uint32_t bar = smem(&s.weight_ready[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                 "r"(bar), "r"(s.split_weights ? panel_bytes : 2 * panel_bytes) : "memory");
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        copy(&s.weights[slot].up[k][0][0], &maps.up, k * 64, panel * panel_width, bar);
}

template<B200MlpSchedule S>
__device__ __forceinline__ void load_down_weights(Shared<S>& s, const WeightMaps& maps, int panel) {
    constexpr int width = Shared<S>::panel_width;
    const int slot = panel % s.weight_slots;
    const uint32_t bar = smem(s.split_weights ? &s.down_weight_ready[slot] : &s.weight_ready[slot]);
    if constexpr (Shared<S>::split_weights)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
                     "r"(bar), "r"(int(width * WIDTH * sizeof(Bf))) : "memory");
    copy(&s.weights[slot].down[0][0], &maps.down, panel * width, 0, bar);
}

template<B200MlpSchedule S>
__device__ __forceinline__ void load_weights(Shared<S>& s, const WeightMaps& maps, int panel) {
    load_up_weights(s, maps, panel);
    load_down_weights(s, maps, panel);
}

// The SM100 K-major descriptor encodes offsets in units of 16 bytes. Both
// SW64 and SW128 arrays begin on a zero-swizzle-phase 1024-byte boundary.
template<int SwizzleBytes>
__device__ __forceinline__ uint64_t descriptor(const Bf* ptr) {
    constexpr uint64_t layout = SwizzleBytes == 128 ? 2ull : 4ull;
    return (layout << 61) | (1ull << 46) | (uint64_t(SwizzleBytes / 2) << 32)
           | (1ull << 16) | (smem(ptr) >> 4);
}

template<int N, class OperandA>
__device__ __forceinline__ void mma(uint32_t dst, OperandA a, uint64_t b, bool accumulate) {
    // BF16 A/B, FP32 D, K-major inputs, M=128, N encoded in groups of eight.
    constexpr uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((N / 8) << 17) | ((rows_per_block / 16) << 24);
    if constexpr (std::is_same_v<OperandA, uint32_t>) {
        asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5}, acc; }"
                     :: "r"(dst), "r"(a), "l"(b), "r"(idesc), "r"(uint32_t(accumulate)),
                        "r"(0u) : "memory");
    } else {
        asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                     :: "r"(dst), "l"(a), "l"(b), "r"(idesc), "r"(uint32_t(accumulate)),
                        "r"(0u) : "memory");
    }
}

template<B200MlpSchedule S>
__device__ __forceinline__ void issue_up(Shared<S>& s, uint32_t base, int panel) {
    constexpr int panel_width = Shared<S>::panel_width;
    const int up_slot = panel & 1, weight_slot = panel % s.weight_slots;
    wait_bar(&s.weight_ready[weight_slot], (panel / s.weight_slots) & 1);
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        #pragma unroll
        for (int k = 0; k < 64; k += 16)
            mma<panel_width>(base + WIDTH + up_slot * panel_width, descriptor<128>(&s.x[part][0][k]),
                descriptor<128>(&s.weights[weight_slot].up[part][0][k]), part != 0 || k != 0);
    }
    commit(&s.up_ready[up_slot]);
}

__device__ __forceinline__ void load16(uint32_t tmem, float (&f)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=f"(f[4]), "=f"(f[5]),
                   "=f"(f[6]), "=f"(f[7]), "=f"(f[8]), "=f"(f[9]), "=f"(f[10]), "=f"(f[11]),
                   "=f"(f[12]), "=f"(f[13]), "=f"(f[14]), "=f"(f[15]) : "r"(tmem) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template<class State>
__device__ __forceinline__ void activate_chunk(Bf* activated_tile, uint32_t tmem, const H100Visit& p,
                                               const H100VisitTape& tape, uint32_t up_tile,
                                               int panel, int first, int subpanel) {
    // Within each 32-column slice, the two groups own disjoint sets of 16
    // columns and each visits all 128 TMEM rows.
    constexpr int panel_width = State::panel_width;
    const int r = threadIdx.x & 127, col = subpanel + (threadIdx.x / 128) * 16;
    float z[16];
    load16(up_tile + ((r & ~31) << 16) + col, z);
    #pragma unroll
    for (int c = 0; c < 16; c += 8) {
        uint32_t saved[4], activated[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = c + 2 * i;
            const float2 bias = chained_mlp_bias_pair<true,true>(p.up_b + panel * panel_width + col + j);
            float z0 = round_bf16_to_f32(z[j] + bias.x);
            float z1 = round_bf16_to_f32(z[j + 1] + bias.y);
            saved[i] = pack_bf16x2(z0, z1);
            if constexpr (State::identity) activated[i] = saved[i];
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
            else if constexpr (State::lookup) {
                const uint32_t lo = __ldg(gelu_lut + (saved[i] & 0xffff));
                const uint32_t hi = __ldg(gelu_lut + (saved[i] >> 16));
                activated[i] = lo | (hi << 16);
            }
#endif
            else activated[i] = pack_bf16x2(gelu_exact(z0), gelu_exact(z1));
        }
        if constexpr (State::tmem_activation) {
            // TMEM A stores one token per lane and two consecutive BF16 K
            // entries per 32-bit column. The store address is warp-uniform.
            const uint32_t addr = tmem + State::activation_column + ((r & ~31) << 16) + (col + c) / 2
                                + (State::split_weights ? (panel & 1) * (panel_width / 2) : 0);
            asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                         :: "r"(addr), "r"(activated[0]), "r"(activated[1]),
                            "r"(activated[2]), "r"(activated[3]) : "memory");
        } else {
            const int idx = State::wide ? swizzle_64(r, col + c) : swizzle_32(r, col + c);
            *reinterpret_cast<uint4*>(activated_tile + idx) = make_uint4(activated[0], activated[1],
                                                                         activated[2], activated[3]);
        }
        if constexpr (!State::skip_pre) {
            if (first + r < p.batch * p.seq)
                stcg_u4(tape.pre + (first + r) * MLP_DIM + panel * panel_width + col + c,
                        make_uint4(saved[0], saved[1], saved[2], saved[3]));
        }
    }
}

__device__ __forceinline__ void write_output(const H100Visit& p, uint32_t tmem, int first) {
    const int r = threadIdx.x & 127, group_col = (threadIdx.x / 128) * 16;
    for (int tile = 0; tile < WIDTH; tile += 32) {
        const int col = tile + group_col;
        float y[16];
        load16(tmem + ((r & ~31) << 16) + col, y);
        if (first + r < p.seq * p.batch) {
            #pragma unroll
            for (int c = 0; c < 16; c += 4) {
                const int i = (first + r) * WIDTH + col + c;
                const uint4 x = ldcg_u4(p.mid + i);
                const float2 b0 = chained_mlp_bias_pair<true,true>(p.down_b + col + c);
                const float2 b1 = chained_mlp_bias_pair<true,true>(p.down_b + col + c + 2);
                stcg_u4(p.y + i, make_uint4(
                    __float_as_uint(__uint_as_float(x.x) + round_bf16_to_f32(y[c] + b0.x)),
                    __float_as_uint(__uint_as_float(x.y) + round_bf16_to_f32(y[c + 1] + b0.y)),
                    __float_as_uint(__uint_as_float(x.z) + round_bf16_to_f32(y[c + 2] + b1.x)),
                    __float_as_uint(__uint_as_float(x.w) + round_bf16_to_f32(y[c + 3] + b1.y))));
            }
        }
    }
}

template<B200MlpSchedule Schedule>
__global__ __launch_bounds__(256,1) void b200_fused_mlp(H100Visit p, H100VisitTape tape,
                                                       const __grid_constant__ WeightMaps maps) {
    using State = Shared<Schedule>;
    constexpr bool overlap_up = Schedule != B200MlpSchedule::Serial;
    constexpr int panel_width = State::panel_width, panels = MLP_DIM / panel_width;
    constexpr int down_swizzle = panel_width * sizeof(Bf);
    extern __shared__ __align__(128) uint8_t dynamic[];
    constexpr uintptr_t mask = alignof(State) - 1;
    auto& s = *reinterpret_cast<State*>((reinterpret_cast<uintptr_t>(dynamic) + mask) & ~mask);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int i = 0; i < s.weight_slots; ++i) init_bar(&s.weight_ready[i]);
        if constexpr (State::split_weights) {
            static_assert(State::activation_column + 2 * State::panel_width / 2 <= 512);
            init_bar(&s.down_weight_ready[0]); init_bar(&s.down_weight_ready[1]);
        }
        init_bar(&s.up_ready[0]); init_bar(&s.up_ready[1]);
        #pragma unroll
        for (int i = 0; i < s.activated_slots; ++i) init_bar(&s.down_done[i]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (State::direct_ln) {
            // LayerNorm writes s.x directly, leaving both weight slots free.
            #pragma unroll
            for (int i = 0; i < s.weight_slots; ++i) load_weights(s, maps, i);
        }
    }
    if (threadIdx.x < 32) {
        // The 256-column down accumulator is followed by two up tiles and,
        // for TS variants, a packed activation tile. All fit in 512 columns.
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     :: "r"(smem(&s.tmem)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    const int first = blockIdx.x * rows_per_block;
    stage_layernorm_fwd<true,true,true,false,rows_per_block,8,false,State::direct_ln>(p.mid, p.ln2_w, p.ln2_b,
        tape.ln2, tape.mean2, tape.rstd2, p.seq * p.batch, true, first, State::direct_ln ? &s.x[0][0][0] : s.normalized);
    if constexpr (!State::direct_ln) {
        __syncthreads();
        for (int i = threadIdx.x; i < rows_per_block * WIDTH / 8; i += 256) {
            const int r = i / (WIDTH / 8), c = i % (WIDTH / 8) * 8;
            *reinterpret_cast<uint4*>(&s.x[c / 64][r][swizzle_64(r, c % 64) & 63]) =
                *reinterpret_cast<const uint4*>(s.normalized + swizzle_256(r, c));
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint32_t tmem = s.tmem;
    if (threadIdx.x == 0) {
        if constexpr (!State::direct_ln) {
            #pragma unroll
            for (int i = 0; i < s.weight_slots; ++i) load_weights(s, maps, i);
        }
        if constexpr (overlap_up) issue_up(s, tmem, 0);
    }
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        const int slot = panel & 1, activated_slot = panel % s.activated_slots;
        const int weight_slot = panel % s.weight_slots;
        if (threadIdx.x == 0) {
            if constexpr (overlap_up) {
                if (panel + 1 < panels) issue_up(s, tmem, panel + 1);
            } else {
                issue_up(s, tmem, panel);
            }
        }
        wait_bar(&s.up_ready[slot], (panel / 2) & 1);
        if constexpr (State::split_weights) {
            // Up weights can retire before GELU or the matching down MMA runs.
            if (threadIdx.x == 0 && panel + 2 < panels) load_up_weights(s, maps, panel + 2);
        }
        if constexpr (State::overlap_down) {
            // Down(p-2) is the last reader of this activation tile. Down(p-1)
            // occupies the other slot and may still be running during GELU(p).
            if (panel >= 2) wait_bar(&s.down_done[activated_slot], ((panel - 2) / 2) & 1);
        }
        #pragma unroll
        for (int subpanel = 0; subpanel < panel_width; subpanel += 32)
            activate_chunk<State>(s.activated[activated_slot], tmem, p, tape,
                                  tmem + WIDTH + slot * panel_width, panel, first, subpanel);
        if constexpr (State::tmem_activation)
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if constexpr (State::split_weights)
                wait_bar(&s.down_weight_ready[weight_slot], (panel / 2) & 1);
            const auto activation = tmem + State::activation_column
                                  + (State::split_weights ? activated_slot * (panel_width / 2) : 0);
            #pragma unroll
            for (int k = 0; k < panel_width; k += 16) {
                const auto b = descriptor<down_swizzle>(&s.weights[weight_slot].down[0][k]);
                if constexpr (State::tmem_activation)
                    mma<WIDTH>(tmem, activation + uint32_t(k / 2), b, panel != 0 || k != 0);
                else
                    mma<WIDTH>(tmem, descriptor<down_swizzle>(&s.activated[activated_slot][k]),
                               b, panel != 0 || k != 0);
            }
            commit(&s.down_done[activated_slot]);
        }
        if constexpr (State::split_weights) {
            // Let down(panel) run while the next activation is prepared. Refill
            // only the down-weight slot whose prior consumer has retired.
            if (threadIdx.x == 0 && panel >= 1 && panel + 1 < panels) {
                wait_bar(&s.down_done[(panel - 1) & 1], ((panel - 1) / 2) & 1);
                load_down_weights(s, maps, panel + 1);
            }
        } else if constexpr (State::overlap_down) {
            const int next = panel + 2, retiring = next - s.weight_slots;
            if (threadIdx.x == 0 && retiring >= 0 && next < panels) {
                // The TMA refill must wait for the prior user of this weight
                // slot; the other warps can start the following activation.
                wait_bar(&s.down_done[retiring & 1], (retiring / 2) & 1);
                load_weights(s, maps, next);
            }
        } else {
            wait_bar(&s.down_done[0], panel & 1);
            if (threadIdx.x == 0 && panel + 2 < panels) load_weights(s, maps, panel + 2);
        }
    }
    if constexpr (State::overlap_down)
        wait_bar(&s.down_done[(panels - 1) & 1], ((panels - 1) / 2) & 1);
    write_output(p, tmem, first);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tmem) : "memory");
    }
}

// Use the same specialization for resource queries, dynamic SMEM limits and
// launches so each schedule reserves only its own buffers.
template<class Action>
cudaError_t with_schedule(B200MlpSchedule schedule, Action action) {
    using S = B200MlpSchedule;
    switch (schedule) {
        case S::Serial:         return action(std::integral_constant<S, S::Serial>{});
        case S::UpOverlap:      return action(std::integral_constant<S, S::UpOverlap>{});
        case S::UpDownOverlap:  return action(std::integral_constant<S, S::UpDownOverlap>{});
        case S::UpDownPrefetch: return action(std::integral_constant<S, S::UpDownPrefetch>{});
        case S::TmemActivation: return action(std::integral_constant<S, S::TmemActivation>{});
        case S::WideUpOverlap:  return action(std::integral_constant<S, S::WideUpOverlap>{});
        case S::WideTmemActivation: return action(std::integral_constant<S, S::WideTmemActivation>{});
#ifdef HUTTER_B200_MLP_PIPE
        case S::WideSplitWeights: return action(std::integral_constant<S, S::WideSplitWeights>{});
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
        case S::WideTmemIdentity: return action(std::integral_constant<S, S::WideTmemIdentity>{});
        case S::WideTmemNoPre: return action(std::integral_constant<S, S::WideTmemNoPre>{});
        case S::WideTmemIdentityNoPre: return action(std::integral_constant<S, S::WideTmemIdentityNoPre>{});
        case S::WideTmemGeluLut: return action(std::integral_constant<S, S::WideTmemGeluLut>{});
        case S::WideTmemDirectLn: return action(std::integral_constant<S, S::WideTmemDirectLn>{});
#endif
    }
    return cudaErrorInvalidValue;
}
} // namespace

#ifdef HUTTER_B200_BLOCK_DIAGNOSE
cudaError_t init_b200_mlp_gelu_lut(cudaStream_t stream) {
    fill_gelu_lut<<<256,256,0,stream>>>();
    return cudaGetLastError();
}
#endif

cudaError_t configure_b200_mlp() {
    using S = B200MlpSchedule;
    for (const S schedule : {S::Serial, S::UpOverlap, S::UpDownOverlap, S::UpDownPrefetch, S::TmemActivation,
                             S::WideUpOverlap, S::WideTmemActivation,
#ifdef HUTTER_B200_MLP_PIPE
                             S::WideSplitWeights,
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
                             S::WideTmemIdentity, S::WideTmemNoPre, S::WideTmemIdentityNoPre,
                             S::WideTmemGeluLut, S::WideTmemDirectLn,
#endif
                             }) {
        const auto status = with_schedule(schedule, [](auto tag) {
            constexpr S s = decltype(tag)::value;
            return cudaFuncSetAttribute(b200_fused_mlp<s>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        shared_bytes<s>);
        });
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

cudaError_t b200_mlp_resources(B200MlpSchedule schedule, cudaFuncAttributes* attr) {
    return with_schedule(schedule, [attr](auto tag) {
        return cudaFuncGetAttributes(attr, b200_fused_mlp<decltype(tag)::value>);
    });
}

cudaError_t launch_b200_mlp(const H100Visit& p, const H100VisitTape& tape,
                            B200MlpSchedule schedule, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0) return cudaErrorInvalidValue;
    const int blocks = (p.batch * p.seq + rows_per_block - 1) / rows_per_block;
    return with_schedule(schedule, [&](auto tag) {
        constexpr B200MlpSchedule s = decltype(tag)::value;
        constexpr int panel_width = Shared<s>::panel_width;
        constexpr auto down_swizzle = Shared<s>::wide ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
        WeightMaps maps{};
        if (encode(maps.up, p.up_w, WIDTH, MLP_DIM, 64, panel_width, CU_TENSOR_MAP_SWIZZLE_128B) != CUDA_SUCCESS ||
            encode(maps.down, p.down_w, MLP_DIM, WIDTH, panel_width, WIDTH, down_swizzle) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
        b200_fused_mlp<s><<<blocks,256,shared_bytes<s>,stream>>>(p, tape, maps);
        return cudaGetLastError();
    });
}

#ifdef HUTTER_B200_MLP_PIPE
#include "b200_mlp_pipe.cuh"
#endif
