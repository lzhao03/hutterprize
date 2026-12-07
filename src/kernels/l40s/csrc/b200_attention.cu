#include "b200_attention.cuh"
#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_api.cuh"
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_prefix_route.cuh"
#endif
#ifdef HUTTER_B200_QUEUE_GAP
#include "b200_gap_reference.cuh"
#endif
#include "common.cuh"
#if defined(HUTTER_B200_HEAD_HANDOFF) || defined(HUTTER_B200_GLOBAL_HANDOFF)
#include <cooperative_groups.h>
#endif
#ifdef HUTTER_B200_GLOBAL_HANDOFF
#include <algorithm>
#include "b200_out_row_core.cuh"
#endif

namespace {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
constexpr int q_rows = 128, kv_rows = 64;
static_assert(HEAD_DIM == 64);
struct alignas(64) Maps { CUtensorMap q, k, v; };
template<bool TmemP> struct alignas(1024) Shared {
    Bf q[q_rows * HEAD_DIM], k[2][kv_rows * HEAD_DIM], v[2][kv_rows * HEAD_DIM];
    Bf p[TmemP ? 1 : q_rows * kv_rows];
    uint64_t q_ready, kv_ready[2], mma_done;
    uint32_t tmem;
#ifdef HUTTER_B200_QK_LOOKAHEAD
    uint64_t pv_done, qk_odd_done;
#endif
#ifdef HUTTER_B200_ATTN_CLC
    alignas(16) uint4 clc_response;
    uint64_t clc_ready;
    int next_tile;
#endif
    uint64_t v_ready[2];
};
template<bool TmemP> constexpr int shared_bytes = sizeof(Shared<TmemP>) + alignof(Shared<TmemP>) - 1;

CUresult encode(CUtensorMap& map, const Bf* ptr, int rows, unsigned tile_rows) {
    const cuuint64_t shape[] = {HEAD_DIM, cuuint64_t(rows)}, strides[] = {HEAD_DIM * sizeof(Bf)};
    const cuuint32_t box[] = {HEAD_DIM, tile_rows}, step[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<Bf*>(ptr), shape, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

bool prepare_maps(const H100Visit& p, const H100VisitTape& tape, Maps& maps) {
    if (p.seq <= 0 || p.batch <= 0 || !p.q || !p.k || !p.v || !p.attn || !tape.lse) return false;
    const int rows = p.batch * HEADS * p.seq;
    return encode(maps.q, p.q, rows, q_rows) == CUDA_SUCCESS &&
           encode(maps.k, p.k, rows, kv_rows) == CUDA_SUCCESS &&
           encode(maps.v, p.v, rows, kv_rows) == CUDA_SUCCESS;
}

__device__ __forceinline__ unsigned addr(const void* p) { return __cvta_generic_to_shared(p); }

__device__ __forceinline__ void init(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(addr(bar)) : "memory");
}

__device__ __forceinline__ void expect(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void wait(uint64_t* bar, int phase) {
    asm volatile("{ .reg .pred done; again: mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;"
                 " @!done bra.uni again; } tcgen05.fence::after_thread_sync;"
                 :: "r"(addr(bar)), "r"(phase) : "memory");
}

__device__ __forceinline__ void copy(Bf* dst, const CUtensorMap* map, int row, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {0, %2}], [%3];"
                 :: "r"(addr(dst)), "l"(map), "r"(row), "r"(addr(bar)) : "memory");
}

template<bool TmemP>
__device__ __forceinline__ void load_kv(Shared<TmemP>& s, const Maps& maps, int base, int kv) {
    const int slot = kv & 1;
    auto* bar = s.kv_ready + slot;
    expect(bar, 2 * kv_rows * HEAD_DIM * sizeof(Bf));
    copy(s.k[slot], &maps.k, base + kv * kv_rows, bar);
    copy(s.v[slot], &maps.v, base + kv * kv_rows, bar);
}

template<bool Value, bool TmemP>
__device__ __forceinline__ void load_kv_operand(Shared<TmemP>& s, const Maps& maps, int base, int kv) {
    const int slot = kv & 1;
    auto* bar = (Value ? s.v_ready : s.kv_ready) + slot;
    expect(bar, kv_rows * HEAD_DIM * sizeof(Bf));
    copy(Value ? s.v[slot] : s.k[slot], Value ? &maps.v : &maps.k, base + kv * kv_rows, bar);
}

__device__ __forceinline__ uint64_t attention_clock() {
    uint64_t stamp;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(stamp) :: "memory");
    return stamp;
}

__device__ __forceinline__ uint64_t desc(const Bf* p) {
    return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | (addr(p) >> 4);
}

template<bool PV, bool TmemA, bool Commit = true, int K = HEAD_DIM>
__device__ __forceinline__ void product(uint32_t d, uint32_t tmem_a, const Bf* shared_a,
                                         const Bf* b, bool accumulate, uint64_t* done) {
    // F32 D, BF16 A/B. V is N-contiguous, so PV uses the MN-major B form.
    constexpr unsigned idesc = (1u<<4) | (1u<<7) | (1u<<10) | (unsigned(PV)<<16) |
                               ((kv_rows/8)<<17) | ((q_rows/16)<<24);
    #pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto bd = desc(b + (PV ? k * HEAD_DIM : k));
        const unsigned acc = k != 0 || accumulate;
        if constexpr (TmemA) {
            asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5}, p; }"
                         :: "r"(d), "r"(tmem_a + k/2), "l"(bd), "r"(idesc), "r"(acc), "r"(0u) : "memory");
        } else {
            asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
                         :: "r"(d), "l"(desc(shared_a + k)), "l"(bd), "r"(idesc), "r"(acc), "r"(0u) : "memory");
        }
    }
    if constexpr (Commit)
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(addr(done)) : "memory");
}

__device__ __forceinline__ void read16(uint32_t ptr, float* f) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=f"(f[4]), "=f"(f[5]),
                   "=f"(f[6]), "=f"(f[7]), "=f"(f[8]), "=f"(f[9]), "=f"(f[10]), "=f"(f[11]),
                   "=f"(f[12]), "=f"(f[13]), "=f"(f[14]), "=f"(f[15]) : "r"(ptr) : "memory");
}

__device__ __forceinline__ void wait_ld() {
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void store4(uint32_t ptr, uint4 v) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void read_scores(uint32_t row_addr, float (&scores)[kv_rows]) {
    #pragma unroll
    for (int c = 0; c < kv_rows; c += 16) read16(row_addr + c, scores + c);
    wait_ld();
}

template<bool TmemP, bool CountRescale = false, bool Fast = false>
__device__ __forceinline__ void softmax(Shared<TmemP>& s, uint32_t row_addr, uint32_t out_addr, int kv, int qpos,
                                        float (&scores)[kv_rows], float& maximum, float& sum,
                                        unsigned* counts, int seq) {
    float next = maximum;
    float partial_max[4] = {maximum, maximum, maximum, maximum};
    #pragma unroll
    for (int c = 0; c < kv_rows; ++c) {
        scores[c] = kv * kv_rows + c <= qpos ? scores[c] * SM_SCALE : -INFINITY;
        if constexpr (Fast) partial_max[c % 4] = fmaxf(partial_max[c % 4], scores[c]);
        else next = fmaxf(next, scores[c]);
    }
    if constexpr (Fast) next = fmaxf(fmaxf(partial_max[0], partial_max[1]), fmaxf(partial_max[2], partial_max[3]));
    const float alpha = maximum == -INFINITY ? 0.f : expf(maximum - next);
    if constexpr (CountRescale) {
        if (kv) {
            const unsigned changed = __ballot_sync(0xffffffffu, alpha != 1.f);
            const unsigned live = __ballot_sync(0xffffffffu, qpos < seq);
            if (threadIdx.x % 32 == 0) {
                atomicAdd(counts, 1u);
                atomicAdd(counts + 1, unsigned(changed != 0));
                atomicAdd(counts + 2, unsigned(__popc(changed & live)));
            }
        }
    }
    if (kv && __any_sync(0xffffffffu, alpha != 1.f)) {
        // All 32 lanes must participate in a TMEM operation.
        constexpr int chunk = Fast ? 32 : 16;
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += chunk) {
            float out[chunk];
            read16(out_addr + c, out);
            if constexpr (Fast) read16(out_addr + c + 16, out + 16);
            wait_ld();
            #pragma unroll
            for (int i = 0; i < chunk; i += 4)
                store4(out_addr + c + i, make_uint4(__float_as_uint(out[i]*alpha),
                    __float_as_uint(out[i+1]*alpha), __float_as_uint(out[i+2]*alpha),
                    __float_as_uint(out[i+3]*alpha)));
        }
    }
    // Reproduce the reference's four lane-local sums and XOR(2), XOR(1)
    // reduction while each thread owns all 64 scores of a row.
    float sums[4] = {};
    #pragma unroll
    for (int c = 0; c < kv_rows; c += 16) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) scores[c+i] = expf(scores[c+i] - next);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = c + 2*j;
            sums[j] += (scores[i] + scores[i+1]) + (scores[i+8] + scores[i+9]);
        }
        #pragma unroll
        for (int i = c; i < c+16; i += 8) {
            const auto packed = make_uint4(pack_bf16x2(scores[i], scores[i+1]),
                pack_bf16x2(scores[i+2], scores[i+3]), pack_bf16x2(scores[i+4], scores[i+5]),
                pack_bf16x2(scores[i+6], scores[i+7]));
            if constexpr (TmemP) store4(row_addr + i/2, packed);
            else *reinterpret_cast<uint4*>(s.p+swizzle_64(threadIdx.x,i)) = packed;
        }
    }
    sum = sum * alpha + ((sums[0]+sums[2]) + (sums[1]+sums[3]));
    maximum = next;
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync; "
                 "fence.proxy.async.shared::cta;" ::: "memory");
}

#ifdef HUTTER_B200_ATTN_CLC
// The cancellation state fits in the existing alignment padding.
static_assert(sizeof(Shared<true>) == 49 * 1024);
__device__ __forceinline__ void invalidate(uint64_t* bar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(addr(bar)) : "memory");
}

__device__ __forceinline__ int claimed_tile(Shared<true>& s, int phase) {
    wait(&s.clc_ready, phase);
    int next;
    asm volatile("{ .reg .b128 reply; .reg .pred ok; "
                 "ld.shared.b128 reply, [%1]; "
                 "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 ok, reply; "
                 "mov.b32 %0, -1; "
                 "@ok clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, reply; "
                 "fence.proxy.async.shared::cta; }"
                 : "=r"(next) : "r"(addr(&s.clc_response)) : "memory");
    return next;
}
#endif

template<bool TmemP, bool Clc = false, bool Lookahead = false, bool CountRescale = false,
         unsigned TmemColumns = Lookahead && TmemP ? 256 : 128, int Variant = 0, bool Instrument = false>
__device__ __forceinline__ int attention_tile(const H100Visit& p, const H100VisitTape& tape,
                                               const Maps& maps, Shared<TmemP>& s, unsigned tile,
                                               bool first = true, int phase = 0, unsigned* counts = nullptr,
                                               uint64_t* cycles = nullptr) {
    const int bh = tile % (p.batch * HEADS), head_base = bh * p.seq;
    const int qbase = ((p.seq + q_rows - 1) / q_rows - 1 - tile / (p.batch * HEADS)) * q_rows;
    const int qpos = qbase + threadIdx.x, kv_tiles = (min(qbase + q_rows, p.seq) + kv_rows - 1) / kv_rows;
    static_assert(!Lookahead || !Clc);
    constexpr bool pingpong = Lookahead && TmemP;
    constexpr bool split_kv = Variant == 2;
    static_assert(!(Variant || Instrument) || (TmemP && !Lookahead && !Clc && TmemColumns == 128));
    constexpr unsigned output_col = pingpong ? 2 * kv_rows : kv_rows;
    if (threadIdx.x == 0) {
#ifdef HUTTER_B200_ATTN_CLC
        if constexpr (Clc) {
            if (first) init(&s.clc_ready);
            else {
                // Every copy and MMA on the previous tile has completed. Restart
                // their phases at zero, independently of its causal KV length.
                invalidate(&s.q_ready); invalidate(&s.kv_ready[0]);
                invalidate(&s.kv_ready[1]); invalidate(&s.mma_done);
            }
        }
#endif
        init(&s.q_ready); init(&s.kv_ready[0]); init(&s.kv_ready[1]); init(&s.mma_done);
        if constexpr (split_kv) { init(&s.v_ready[0]); init(&s.v_ready[1]); }
#ifdef HUTTER_B200_QK_LOOKAHEAD
        if constexpr (Lookahead) init(&s.pv_done);
        if constexpr (pingpong) init(&s.qk_odd_done);
#endif
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.q_ready, q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.q, &maps.q, head_base + qbase, &s.q_ready);
        if constexpr (split_kv) {
            load_kv_operand<false>(s,maps,head_base,0);
            if (kv_tiles > 1) load_kv_operand<false>(s,maps,head_base,1);
            load_kv_operand<true>(s,maps,head_base,0);
            if (kv_tiles > 1) load_kv_operand<true>(s,maps,head_base,1);
        } else {
            load_kv(s,maps,head_base,0);
            if (kv_tiles > 1) load_kv(s,maps,head_base,1);
        }
    }
    if (first && threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(addr(&s.tmem)), "n"(TmemColumns) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    const uint32_t tmem = s.tmem, row_addr = tmem + ((threadIdx.x & ~31u) << 16);
    float maximum = -INFINITY, sum = 0.f;
    if (threadIdx.x == 0) {
        wait(&s.q_ready, 0);
        if constexpr (Lookahead) {
            wait(&s.kv_ready[0], 0);
            product<false,false>(tmem, 0, s.q, s.k[0], false, &s.mma_done);
        }
    }
    uint64_t k_cycles = 0, qk_to_pv_cycles = 0;
    for (int kv = 0; kv < kv_tiles; ++kv) {
        const int slot = kv & 1;
        if constexpr (!Lookahead) {
            if (threadIdx.x == 0) {
                uint64_t start_k = 0, end_k = 0;
                if constexpr (Instrument) start_k = attention_clock();
                wait(s.kv_ready+slot, (kv/2)&1);
                if constexpr (Instrument) end_k = attention_clock();
                product<false,false>(tmem, 0, s.q, s.k[slot], false, &s.mma_done);
                if constexpr (Instrument) k_cycles += end_k - start_k;
            }
        }
        auto* qk_done = &s.mma_done;
#ifdef HUTTER_B200_QK_LOOKAHEAD
        if constexpr (pingpong) if (slot) qk_done = &s.qk_odd_done;
#endif
        wait(qk_done, pingpong ? (kv / 2) & 1 : Lookahead ? slot : 0);
        uint64_t qk_observed = 0;
        if constexpr (Instrument) {
            if (threadIdx.x == 0) qk_observed = attention_clock();
        }
        // QK completion releases K in this slot while PV still owns V.
        if constexpr (split_kv) {
            if (threadIdx.x == 0 && kv+2 < kv_tiles) load_kv_operand<false>(s,maps,head_base,kv+2);
        }
        const unsigned score_col = pingpong ? slot * kv_rows : 0;
        float scores[kv_rows];
        if constexpr (!pingpong) read_scores(row_addr, scores);
        if constexpr (Lookahead) {
            if (kv + 1 < kv_tiles) {
                if constexpr (!pingpong) {
                    // The shared-P variant reuses the score columns immediately.
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    __syncthreads();
                }
                if (threadIdx.x == 0) {
                    wait(&s.kv_ready[slot ^ 1], ((kv + 1) / 2) & 1);
                    auto* next_done = &s.mma_done;
#ifdef HUTTER_B200_QK_LOOKAHEAD
                    if constexpr (pingpong) if (!slot) next_done = &s.qk_odd_done;
#endif
                    const unsigned next_col = pingpong ? (slot ^ 1) * kv_rows : 0;
                    product<false,false>(tmem + next_col, 0, s.q, s.k[slot ^ 1], false, next_done);
                }
            }
        }
        // Ping-pong keeps S/P[j] disjoint from S[j+1] until PV[j] has consumed P[j].
        if constexpr (pingpong) read_scores(row_addr + score_col, scores);
        softmax<TmemP,CountRescale,Variant == 1>(s, row_addr + score_col, row_addr + output_col, kv, qpos,
                                    scores, maximum, sum, counts, p.seq);
        __syncthreads();
        auto* pv_done = &s.mma_done;
#ifdef HUTTER_B200_QK_LOOKAHEAD
        if constexpr (Lookahead) pv_done = &s.pv_done;
#endif
        if (threadIdx.x == 0) {
            if constexpr (split_kv) wait(&s.v_ready[slot], (kv/2)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            uint64_t pv_issue = 0;
            if constexpr (Instrument) pv_issue = attention_clock();
            product<true,TmemP>(tmem + output_col, tmem + score_col, s.p, s.v[slot], kv != 0, pv_done);
            if constexpr (Instrument) qk_to_pv_cycles += pv_issue - qk_observed;
        }
        wait(pv_done, Lookahead ? slot : 1);
        if (threadIdx.x == 0 && kv+2 < kv_tiles) {
            if constexpr (split_kv) load_kv_operand<true>(s,maps,head_base,kv+2);
            else load_kv(s,maps,head_base,kv+2);
        }
        // The original schedule shares a barrier for QK and PV. Lookahead
        // protects its separate barrier epochs at the score and P handoffs.
        if constexpr (!Lookahead) __syncthreads();
    }
    if constexpr (Instrument) {
        if (threadIdx.x == 0) {
            cycles[3 * tile] = k_cycles;
            cycles[3 * tile + 1] = qk_to_pv_cycles;
            cycles[3 * tile + 2] = kv_tiles;
        }
    }
#ifdef HUTTER_B200_ATTN_CLC
    if constexpr (Clc) {
        // Claim late so short CTAs can take the pending work. The request
        // completes asynchronously while this tile normalizes and stores O.
        if (threadIdx.x == 0) {
            expect(&s.clc_ready, sizeof(s.clc_response));
            asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 "
                         "[%0], [%1];" :: "r"(addr(&s.clc_response)), "r"(addr(&s.clc_ready)) : "memory");
        }
    }
#endif
    const float inv = 1.f / sum;
    auto* dst = p.attn + ((bh / HEADS * p.seq + qpos) * WIDTH + bh % HEADS * HEAD_DIM);
    #pragma unroll
    for (int c = 0; c < HEAD_DIM; c += 16) {
        float out[16];
        read16(row_addr + output_col + c, out);
        wait_ld();
        if (qpos < p.seq) {
            #pragma unroll
            for (int j = 0; j < 16; j += 8)
                stcg_u4(dst+c+j, make_uint4(pack_bf16x2(out[j]*inv,out[j+1]*inv),
                    pack_bf16x2(out[j+2]*inv,out[j+3]*inv),pack_bf16x2(out[j+4]*inv,out[j+5]*inv),
                    pack_bf16x2(out[j+6]*inv,out[j+7]*inv)));
        }
    }
    if (qpos < p.seq) stcg_f32(tape.lse + head_base + qpos, maximum + logf(sum));
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#ifdef HUTTER_B200_ATTN_CLC
    if constexpr (Clc) {
        if (threadIdx.x == 0) s.next_tile = claimed_tile(s, phase);
    }
#endif
    __syncthreads();
#ifdef HUTTER_B200_ATTN_CLC
    if constexpr (Clc) return s.next_tile;
#endif
    return -1;
}

template<unsigned Columns = 128>
__device__ __forceinline__ void release_tmem(uint32_t tmem) {
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(Columns) : "memory");
    }
}

template<bool TmemP, bool Lookahead, unsigned TmemColumns, int Variant = 0, bool Instrument = false>
__device__ __forceinline__ void run_causal_attention(const H100Visit& p, const H100VisitTape& tape,
                                                      const Maps& maps, uint64_t* cycles = nullptr) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<Shared<TmemP>*>((reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023));
    attention_tile<TmemP,false,Lookahead,false,TmemColumns,Variant,Instrument>(p, tape, maps, s, blockIdx.x,
                                                                              true, 0, nullptr, cycles);
    release_tmem<TmemColumns>(s.tmem);
}

#ifdef HUTTER_B200_ATTN_128
template<int Variant, bool Instrument>
__global__ __launch_bounds__(128) void b200_attention_128(H100Visit p, H100VisitTape tape,
                                                        const __grid_constant__ Maps maps, uint64_t* cycles) {
    run_causal_attention<true,false,128,Variant,Instrument>(p, tape, maps, cycles);
}
#endif

template<bool TmemP, bool Lookahead = false>
__global__ __launch_bounds__(128) void b200_causal_attention(H100Visit p, H100VisitTape tape,
                                                             const __grid_constant__ Maps maps) {
    run_causal_attention<TmemP,Lookahead,Lookahead && TmemP ? 256 : 128>(p, tape, maps);
}

#ifdef HUTTER_B200_QK_LOOKAHEAD
__global__ __launch_bounds__(128) void b200_causal_attention_padded(H100Visit p, H100VisitTape tape,
                                                                    const __grid_constant__ Maps maps) {
    // Same score and output offsets as the serial control; only the reservation changes.
    run_causal_attention<true,false,256>(p, tape, maps);
}

__global__ __launch_bounds__(128) void b200_count_attention_rescales(H100Visit p, H100VisitTape tape,
                                                                    const __grid_constant__ Maps maps,
                                                                    unsigned* counts) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<Shared<true>*>((reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023));
    attention_tile<true,false,false,true>(p, tape, maps, s, blockIdx.x, true, 0, counts);
    release_tmem(s.tmem);
}
#endif

#ifdef HUTTER_B200_ATTN_CLC
template<bool Count>
__global__ __launch_bounds__(128) void b200_causal_attention_clc(H100Visit p, H100VisitTape tape,
                                                                 const __grid_constant__ Maps maps,
                                                                 unsigned* counts) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<Shared<true>*>((reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023));
    int tile = blockIdx.x, phase = 0;
    bool first = true;
    do {
        const int next = attention_tile<true,true>(p, tape, maps, s, tile, first, phase);
        if constexpr (Count) {
            if (threadIdx.x == 0) {
                atomicAdd(counts + (first ? 0 : 1), 1u);
                atomicAdd(counts + 2, 1u);
                atomicAdd(counts + 3 + tile, 1u);
            }
        }
        first = false;
        phase ^= 1;
        tile = next;
    } while (tile >= 0);
    release_tmem(s.tmem);
}
#endif
} // namespace

cudaError_t configure_b200_attention() {
    auto rc = cudaFuncSetAttribute(b200_causal_attention<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  shared_bytes<false>);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(b200_causal_attention<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes<true>);
}

cudaError_t b200_attention_resources(bool tmem_probability,cudaFuncAttributes* attr) {
    return tmem_probability ? cudaFuncGetAttributes(attr,b200_causal_attention<true>)
                            : cudaFuncGetAttributes(attr,b200_causal_attention<false>);
}

cudaError_t launch_b200_attention(const H100Visit& p,const H100VisitTape& tape,bool tmem_probability,
                                  cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    if (tmem_probability)
        b200_causal_attention<true><<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps);
    else b200_causal_attention<false><<<grid,128,shared_bytes<false>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

#ifdef HUTTER_B200_ATTN_128
template<int Variant>
static cudaError_t configure_128_variant(bool instrument) {
    return cudaFuncSetAttribute(instrument ? b200_attention_128<Variant,true> : b200_attention_128<Variant,false>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<true>);
}

cudaError_t configure_b200_attention_128(int variant, bool instrument) {
    switch (variant) {
        case 0:
            return instrument ? configure_128_variant<0>(true) : configure_b200_attention();
        case 1: return configure_128_variant<1>(instrument);
        case 2: return configure_128_variant<2>(instrument);
        default: return cudaErrorInvalidValue;
    }
}

template<int Variant>
static void launch_128_variant(const H100Visit& p, const H100VisitTape& tape, const Maps& maps,
                               int grid, cudaStream_t stream, uint64_t* cycles) {
    if (cycles) b200_attention_128<Variant,true><<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps,cycles);
    else b200_attention_128<Variant,false><<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps,nullptr);
}

cudaError_t launch_b200_attention_128(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                      int variant, uint64_t* cycles) {
    if (variant == 0 && !cycles) return launch_b200_attention(p, tape, true, stream);
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    switch (variant) {
        case 0: launch_128_variant<0>(p,tape,maps,grid,stream,cycles); break;
        case 1: launch_128_variant<1>(p,tape,maps,grid,stream,cycles); break;
        case 2: launch_128_variant<2>(p,tape,maps,grid,stream,cycles); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_QK_LOOKAHEAD
cudaError_t configure_b200_attention_qk_padded() {
    return cudaFuncSetAttribute(b200_causal_attention_padded, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes<true>);
}

cudaError_t launch_b200_attention_qk_padded(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    b200_causal_attention_padded<<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t configure_b200_attention_qk_lookahead() {
    return cudaFuncSetAttribute(b200_causal_attention<false,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes<false>);
}

template<bool TmemP>
static cudaError_t launch_qk_lookahead(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    b200_causal_attention<TmemP,true><<<grid,128,shared_bytes<TmemP>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t launch_b200_attention_qk_lookahead(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_qk_lookahead<false>(p,tape,stream);
}

cudaError_t configure_b200_attention_qk_pingpong() {
    return cudaFuncSetAttribute(b200_causal_attention<true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes<true>);
}

cudaError_t launch_b200_attention_qk_pingpong(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_qk_lookahead<true>(p,tape,stream);
}

cudaError_t launch_b200_attention_rescale_counts(const H100Visit& p, const H100VisitTape& tape,
                                                cudaStream_t stream, unsigned* counts) {
    Maps maps{};
    if (!counts || !prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const auto rc = cudaFuncSetAttribute(b200_count_attention_rescales, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         shared_bytes<true>);
    if (rc != cudaSuccess) return rc;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    b200_count_attention_rescales<<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps,counts);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_ATTN_CLC
cudaError_t configure_b200_attention_clc() {
    const auto rc = cudaFuncSetAttribute(b200_causal_attention_clc<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<true>);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(b200_causal_attention_clc<true>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<true>);
}

cudaError_t launch_b200_attention_clc(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                      unsigned* counts) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    if (counts)
        b200_causal_attention_clc<true><<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps,counts);
    else
        b200_causal_attention_clc<false><<<grid,128,shared_bytes<true>,stream>>>(p,tape,maps,nullptr);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_QUERY_TILING
#include "b200_query_tiling.cuh"
#endif
#ifdef HUTTER_B200_QUERY_GROUPS
#include "b200_query_groups.cuh"
#ifdef HUTTER_B200_QUERY_COMPACT
#include "b200_query_compact.cuh"
#include "b200_query_correction.cuh"
#ifdef HUTTER_B200_QUERY_LANES
#include "b200_query_lanes.cuh"
#ifdef B200_TAIL_HELPER_BENCH
#include "b200_tail_helpers.cuh"
#endif
#ifdef HUTTER_B200_ATTENTION_DONATION
#include "b200_attention_donation.cuh"
#endif
#ifdef HUTTER_B200_QKV_READY_ATTENTION
#include "b200_qkv_ready_kernel.cuh"
#endif
#ifdef HUTTER_B200_EARLY_KEYS
#include "b200_query_split_keys.cuh"
#endif
#endif
#endif
#endif
