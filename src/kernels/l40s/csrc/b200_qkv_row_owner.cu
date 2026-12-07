#include "b200_qkv_row_owner.cuh"
#ifdef HUTTER_B200_ATTENTION_DONATION
#include "b200_attention_donation_api.cuh"
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_prefix_route.cuh"
#endif
#include "gemm_stages.cuh"

#include <initializer_list>

namespace {
#ifdef HUTTER_QKV_ROW_OWNER_BODY_ONLY
namespace qkv_ready_owner {
#endif
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
constexpr int rows = 64, cols = 256, depth = 64, slices = WIDTH / depth, owner_threads = 288;
static_assert(WIDTH == cols && HEAD_DIM == 64 && slices == 4);

struct alignas(1024) OwnerShared {
    Bf x[slices][rows][depth];
    Bf w[2][cols][depth];
    uint64_t ready[2], done[3][slices];
    uint32_t tmem;
};
constexpr int owner_smem = sizeof(OwnerShared) + alignof(OwnerShared) - 1;

__device__ __forceinline__ void owner_init(uint64_t* b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void owner_wait(uint64_t* b, int phase) {
    asm volatile("{ .reg .pred p; again: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                 " @!p bra.uni again; } tcgen05.fence::after_thread_sync;"
                 :: "r"(smem_u32(b)), "r"(phase) : "memory");
}
__device__ __forceinline__ uint64_t owner_desc(const Bf* p) {
    return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | (smem_u32(p) >> 4);
}

__device__ __forceinline__ void fetch_weights(OwnerShared& s, const CUtensorMap* map, int ticket) {
    const int slot = ticket & 1;
    const unsigned bar = smem_u32(&s.ready[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(unsigned(sizeof(s.w[slot]))) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(s.w[slot])), "l"(map), "r"((ticket % slices) * depth),
                    "r"((ticket / slices) * cols), "r"(bar) : "memory");
}

template<int Panel, bool SeparateLoader = false>
__device__ __forceinline__ void project_owner(OwnerShared& s, const CUtensorMap* map, uint32_t tmem) {
    constexpr uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((cols / 8) << 17) | ((rows / 16) << 24);
    // PTX layout F uses 16 lanes of every 32. K occupies the complementary
    // lanes in the same 256 columns; V reuses Q after all Q reads complete.
    const uint32_t acc = tmem + ((Panel & 1) << 20);
    #pragma unroll
    for (int part = 0; part < slices; ++part) {
        const int ticket = Panel * slices + part;
        const int slot = ticket & 1;
        owner_wait(&s.ready[slot], (ticket / 2) & 1);
        #pragma unroll
        for (int k = 0; k < depth; k += 16)
            asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0;"
                         " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                         :: "r"(acc), "l"(owner_desc(&s.x[part][0][k])), "l"(owner_desc(&s.w[slot][0][k])),
                            "r"(idesc), "r"(unsigned(part != 0 || k != 0)), "r"(0u) : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(smem_u32(&s.done[Panel][part])) : "memory");
        if (!SeparateLoader && ticket > 0 && ticket + 1 < 3*slices) {
            const int prev = ticket - 1;
            owner_wait(&s.done[prev / slices][prev % slices], 0);
            fetch_weights(s, map, ticket + 1);
        }
    }
}

struct OwnerRope { uint2 coeff[HEAD_DIM/16][2]; };

__device__ __forceinline__ void preload_owner_rope(const H100Visit& p, int first, OwnerRope& rope) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = first + (warp % 4) * 16 + lane / 4;
    const int frequency = (lane & 2) + 4 * (lane & 1);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int base = ((row + 8*h) % 1024) * (HEAD_DIM/2) + frequency;
        #pragma unroll
        for (int group = 0; group < HEAD_DIM / 16; ++group) {
            const float2 cs = load_readonly_f32_pair(p.rope_cos + base + 8*group);
            const float2 sn = load_readonly_f32_pair(p.rope_sin + base + 8*group);
            rope.coeff[group][h] = make_uint2(pack_bf16x2(cs.x,sn.x), pack_bf16x2(cs.y,sn.y));
        }
    }
}

__device__ __forceinline__ uint32_t owner_rotate(uint32_t pair, uint32_t coefficient) {
    const float e = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
    const float o = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
    const float cs = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coefficient)));
    const float sn = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coefficient >> 16)));
    return pack_bf16x2(round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn),
                       round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs));
}

template<int Panel, bool PackChannelHalves = false>
__device__ __forceinline__ void write_owner(const H100Visit& p, uint32_t tmem, int first, const OwnerRope& rope) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rank = warp % 4, half = warp / 4;
    const int first_row = (first / 1024) * HEADS * 1024 + first % 1024 + rank*16 + lane/4;
    const int band = PackChannelHalves ? half : (Panel&1);
    const int col_base = PackChannelHalves ? (Panel&1) : half;
    const unsigned address = tmem + ((rank*32 + band*16) << 16) + col_base*(cols/2);
    auto* dst = Panel == 0 ? p.q : (Panel == 1 ? p.k : p.v);
    #pragma unroll
    for (int offset = 0; offset < cols / 2; offset += 32) {
        float v[16];
        asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                     : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                       "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                       "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(address + offset) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if constexpr (Panel == 0) {
            if (offset == cols/2 - 32)
                asm volatile("tcgen05.fence::before_thread_sync; bar.arrive 2, 288;" ::: "memory");
        }
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int col = half*(cols/2) + offset + chunk*16;
            const int bias = Panel*WIDTH + col + 2*(lane%4);
            const float2 a = load_readonly_f32_pair(p.qkv_b + bias);
            const float2 b = load_readonly_f32_pair(p.qkv_b + bias + 8);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = chunk*8 + 2*h;
                const uint32_t lo = pack_bf16x2(v[j] + round_bf16_to_f32(a.x), v[j+1] + round_bf16_to_f32(a.y));
                const uint32_t hi = pack_bf16x2(v[j+4] + round_bf16_to_f32(b.x), v[j+5] + round_bf16_to_f32(b.y));
                auto* target = dst + (first_row + 8*h + (col / HEAD_DIM)*1024)*HEAD_DIM + col%HEAD_DIM;
                if constexpr (Panel < 2) {
                    const uint2 c = rope.coeff[(offset / 16 + chunk) % (HEAD_DIM / 16)][h];
                    store_mma_bf16_sector(target, lane % 4, lo, hi, [&](uint2 val, int) {
                        return make_uint2(owner_rotate(val.x,c.x),owner_rotate(val.y,c.y));
                    });
                } else store_mma_bf16_sector(target, lane % 4, lo, hi);
            }
        }
    }
}

template<bool Early, bool SeparateLoader, bool Persistent = false>
__device__ __forceinline__ void row_owner_body(const H100Visit& p, const H100VisitTape& tape,
                                               const CUtensorMap& map, int first = blockIdx.x * rows,
                                               uint32_t allocation = 0) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<OwnerShared*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    if (threadIdx.x == (SeparateLoader ? owner_threads : 256)) {
        owner_init(s.ready); owner_init(s.ready+1);
        #pragma unroll
        for (int panel = 0; panel < 3; ++panel)
            #pragma unroll
            for (int part = 0; part < slices; ++part) owner_init(&s.done[panel][part]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fetch_weights(s, &map, 0); fetch_weights(s, &map, 1);
    }
    if (!Persistent && threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem_u32(&s.tmem)), "n"(cols) : "memory");
    }
    if (threadIdx.x < 256) {
        stage_layernorm_fwd<true,true,true,false,rows,8,false,true,true,rows>(
            p.x,p.ln1_w,p.ln1_b,tape.ln1,tape.mean1,tape.rstd1,p.batch*p.seq,true,first,&s.x[0][0][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = Persistent ? allocation : s.tmem;
    if (SeparateLoader && threadIdx.x >= owner_threads) {
        if (threadIdx.x == owner_threads) {
            #pragma unroll
            for (int ticket = 2; ticket < 3*slices; ++ticket) {
                const int oldest = ticket - 2;
                owner_wait(&s.done[oldest / slices][oldest % slices], 0);
                fetch_weights(s, &map, ticket);
            }
        }
    } else if (threadIdx.x >= 256) {
        if (threadIdx.x == 256) {
            // Q and K use disjoint TMEM lanes. Their consumers already wait
            // for completion; only V's reuse of Q storage needs the reader join.
            project_owner<0,SeparateLoader>(s,&map,tmem);
            if constexpr (!Early) owner_wait(&s.done[0][slices-1],0);
            project_owner<1,SeparateLoader>(s,&map,tmem);
            if constexpr (!Early) owner_wait(&s.done[1][slices-1],0);
        }
        asm volatile("bar.sync 2, 288; tcgen05.fence::after_thread_sync;" ::: "memory");
        if (threadIdx.x == 256) project_owner<2,SeparateLoader>(s,&map,tmem);
    } else {
        OwnerRope rope;
        preload_owner_rope(p,first,rope);
        owner_wait(&s.done[0][slices-1],0);
        write_owner<0>(p,tmem,first,rope);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        owner_wait(&s.done[1][slices-1],0);
        write_owner<1>(p,tmem,first,rope);
        asm volatile("tcgen05.fence::before_thread_sync; bar.sync 1, 256;" ::: "memory");
        owner_wait(&s.done[2][slices-1],0);
        write_owner<2>(p,tmem,first,rope);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if constexpr (Persistent) {
        if (threadIdx.x < 2+3*slices) {
            const unsigned i = threadIdx.x;
            uint64_t* bar = i < 2 ? &s.ready[i] : &s.done[(i-2)/slices][(i-2)%slices];
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(bar)) : "memory");
        }
    } else if (threadIdx.x < 32) {
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(cols) : "memory");
    }
}
#ifdef HUTTER_QKV_ROW_OWNER_BODY_ONLY
} // namespace qkv_ready_owner
} // namespace
#else
__global__ __launch_bounds__(owner_threads,2) void row_owner_projection(H100Visit p, H100VisitTape tape,
                                                                         const __grid_constant__ CUtensorMap map) {
    row_owner_body<false,false>(p,tape,map);
}
#ifdef HUTTER_B200_ATTENTION_DONATION
__global__ __launch_bounds__(owner_threads,2) void trace_native_qkv(
        H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap weights,
        unsigned long long* records) {
    unsigned long long start = 0;
    if (threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start) :: "memory");
    row_owner_body<false,false>(p,tape,weights);
    if (threadIdx.x == 0) {
        unsigned long long end;
        unsigned sm;
        asm volatile("mov.u64 %0, %%globaltimer; mov.u32 %1, %%smid;" : "=l"(end), "=r"(sm) :: "memory");
        records[3*blockIdx.x] = start;
        records[3*blockIdx.x+1] = end;
        records[3*blockIdx.x+2] = sm;
    }
}
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
template<bool Trace>
__global__ __launch_bounds__(owner_threads,2) void prefix_row_qkv(
        H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap map,
        int sequences, B200PrefixPart part, unsigned long long* timestamps) {
    b200_prefix::stamp<Trace>(timestamps,0);
    row_owner_body<false,false>(p,tape,map,b200_prefix::first_row<rows>(p.seq,sequences,part));
    b200_prefix::stamp<Trace>(timestamps,1);
}
#endif

#ifdef HUTTER_B200_HEAD_HANDOFF
template<bool SeparateLoader>
__global__ __launch_bounds__(owner_threads + (SeparateLoader ? 32 : 0),2)
void lookahead_owner_projection(H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap map) {
    row_owner_body<true,SeparateLoader>(p,tape,map);
}
#endif
} // namespace

cudaError_t configure_b200_qkv_row_owner() {
    auto configure = [](auto kernel) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,owner_smem);
        return rc == cudaSuccess ? cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,
                                                        cudaSharedmemCarveoutMaxShared) : rc;
    };
#ifdef HUTTER_B200_ATTENTION_DONATION
    const auto rc = configure(trace_native_qkv);
    if (rc != cudaSuccess) return rc;
#endif
    return configure(row_owner_projection);
}
namespace {
bool owner_weight_map(const H100Visit& p, CUtensorMap& map) {
    const cuuint64_t extents[] = {WIDTH,3*WIDTH}, stride[] = {WIDTH*sizeof(Bf)};
    const cuuint32_t box[] = {depth,cols}, steps[] = {1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,
        const_cast<Bf*>(p.qkv_w),extents,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
template<bool Early, bool SeparateLoader>
cudaError_t launch_owner(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq != 1024 || !p.x || !p.qkv_w || !p.qkv_b || !p.ln1_w || !p.ln1_b ||
        !p.rope_cos || !p.rope_sin || !p.q || !p.k || !p.v || !tape.mean1 || !tape.rstd1 || !tape.ln1)
        return cudaErrorInvalidValue;
    CUtensorMap map{};
    if (!owner_weight_map(p,map)) return cudaErrorInvalidValue;
    const int blocks = p.batch*p.seq/rows;
#ifdef HUTTER_B200_HEAD_HANDOFF
    if constexpr (Early)
        lookahead_owner_projection<SeparateLoader><<<blocks,owner_threads + (SeparateLoader ? 32 : 0),
                                                     owner_smem,stream>>>(p,tape,map);
    else
#endif
        row_owner_projection<<<blocks,owner_threads,owner_smem,stream>>>(p,tape,map);
    return cudaGetLastError();
}
} // namespace
cudaError_t launch_b200_qkv_row_owner(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_owner<false,false>(p,tape,stream);
}
#ifdef HUTTER_B200_QKV_READY_ATTENTION
bool b200_qkv_ready_weight_map(const H100Visit& p, CUtensorMap& map) { return owner_weight_map(p,map); }
#endif
#ifdef HUTTER_B200_HEAD_HANDOFF
cudaError_t configure_b200_qkv_lookahead_owner() {
    for (auto kernel : {lookahead_owner_projection<false>, lookahead_owner_projection<true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,owner_smem);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}
cudaError_t launch_b200_qkv_lookahead_owner(const H100Visit& p, const H100VisitTape& tape,
                                            bool separate_loader, cudaStream_t stream) {
    return separate_loader ? launch_owner<true,true>(p,tape,stream) : launch_owner<true,false>(p,tape,stream);
}
#endif
cudaError_t b200_qkv_row_owner_resources(cudaFuncAttributes* attr, int* blocks_per_sm) {
    auto rc = cudaFuncGetAttributes(attr,row_owner_projection);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,row_owner_projection,owner_threads,owner_smem) : rc;
}

#ifdef HUTTER_B200_ATTENTION_DONATION

cudaError_t launch_b200_native_qkv_donation_trace(
        const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream, unsigned long long* records) {
    if (!records || (p.batch != 16 && p.batch != 32) || p.seq != 1024) return cudaErrorInvalidValue;
    CUtensorMap weights{};
    if (!owner_weight_map(p,weights)) return cudaErrorInvalidValue;
    trace_native_qkv<<<p.batch*p.seq/rows,owner_threads,owner_smem,stream>>>(p,tape,weights,records);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_PREFIX_VISITS
cudaError_t configure_b200_prefix_qkv() {
    auto rc = b200_prefix::configure(prefix_row_qkv<false>,owner_smem,true);
    return rc == cudaSuccess ? b200_prefix::configure(prefix_row_qkv<true>,owner_smem,true) : rc;
}
cudaError_t launch_b200_prefix_qkv(const H100Visit& p, const H100VisitTape& tape, int sequences,
                                   B200PrefixPart part, cudaStream_t stream, unsigned long long* timestamps) {
    CUtensorMap map{};
    if (!b200_prefix::valid(p,sequences) || !owner_weight_map(p,map)) return cudaErrorInvalidValue;
    const int grid = b200_prefix::count(p.batch*p.seq/rows,sequences*(b200_prefix::tokens/rows),part);
    if (timestamps) prefix_row_qkv<true><<<grid,owner_threads,owner_smem,stream>>>(p,tape,map,sequences,part,timestamps);
    else prefix_row_qkv<false><<<grid,owner_threads,owner_smem,stream>>>(p,tape,map,sequences,part,nullptr);
    return cudaGetLastError();
}
#endif
#ifdef HUTTER_B200_ATTN_LAYOUTS
#include "b200_qkv_layout_tests.cuh"
#endif
#endif // HUTTER_QKV_ROW_OWNER_BODY_ONLY
