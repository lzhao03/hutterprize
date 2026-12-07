#pragma once

#include "h100_visit_reference.cuh"
#include "common.cuh"

namespace b200_out_row {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
constexpr int rows = 64, cols = WIDTH, depth = 64, slices = WIDTH / depth, threads = 288;
static_assert(cols == 256 && slices == 4);

template<int PanelCols>
struct alignas(1024) OutTile {
    Bf a[2][rows][depth];
    Bf b[2][PanelCols][depth];
    uint64_t ready[2], done[slices];
    uint32_t tmem;
};
using OutShared = OutTile<cols>;
struct OutMaps { CUtensorMap input, weight; };
constexpr int smem_bytes = sizeof(OutShared) + alignof(OutShared) - 1;

__device__ __forceinline__ void init(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void wait(uint64_t* bar, int phase) {
    asm volatile("{ .reg .pred p; again: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                 " @!p bra.uni again; } tcgen05.fence::after_thread_sync;"
                 :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}
__device__ __forceinline__ uint64_t desc(const Bf* p) {
    return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | (smem_u32(p) >> 4);
}
__device__ __forceinline__ void copy_panel(Bf* dst, const CUtensorMap* map, int x, int y, unsigned ready) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(ready) : "memory");
}
template<int PanelCols>
__device__ __forceinline__ void fetch(OutTile<PanelCols>& s, const OutMaps& maps, int first, int part,
                                     int first_col = 0) {
    const int slot = part & 1;
    const unsigned bar = smem_u32(&s.ready[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "n"(sizeof(s.a[slot])+sizeof(s.b[slot])) : "memory");
    copy_panel(&s.a[slot][0][0], &maps.input, part*depth, first, bar);
    copy_panel(&s.b[slot][0][0], &maps.weight, part*depth, first_col, bar);
}
template<int PanelCols>
__device__ __forceinline__ void project(OutTile<PanelCols>& s, const OutMaps& maps, int first, uint32_t tmem,
                                       int first_col = 0) {
    constexpr uint32_t idesc = (1u<<4) | (1u<<7) | (1u<<10) | ((PanelCols/8)<<17) | ((rows/16)<<24);
    #pragma unroll
    for (int part = 0; part < slices; ++part) {
        const int slot = part & 1;
        wait(&s.ready[slot], part / 2);
        #pragma unroll
        for (int k = 0; k < depth; k += 16) {
            asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0;"
                         " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                         :: "r"(tmem), "l"(desc(&s.a[slot][0][k])), "l"(desc(&s.b[slot][0][k])),
                            "r"(idesc), "r"(unsigned(part != 0 || k != 0)), "r"(0u) : "memory");
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(smem_u32(&s.done[part])) : "memory");
        if (part > 0 && part + 1 < slices) {
            wait(&s.done[part-1],0);
            fetch(s,maps,first,part+1,first_col);
        }
    }
}

template<int PanelCols>
__device__ __forceinline__ void write_output(const H100Visit& p, OutTile<PanelCols>& s, int first, uint32_t tmem,
                                            int first_col = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int phys_row = (warp%4)*32, row = first + (warp%4)*16 + lane/4;
    const int tile_col = (warp/4)*(PanelCols/2);
    const int col = first_col + tile_col + 2*(lane%4);
    const uint32_t address = tmem + (phys_row << 16) + tile_col;
    auto element = [&](int pair) { return (row + 8*(pair & 1))*cols + col + 8*(pair/2); };
    constexpr int lookahead = 4, pairs = PanelCols/8;
    float2 residual[lookahead];
    #pragma unroll
    for (int i = 0; i < lookahead; ++i) residual[i] = load_residual_pair(p.x + element(i));
    wait(&s.done[slices-1],0);
    #pragma unroll
    for (int chunk = 0; chunk < PanelCols/64; ++chunk) {
        float v[16];
        asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                     : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                       "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                       "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(address + 32*chunk) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int pair = chunk * 8 + j;
            const float2 b = load_readonly_f32_pair(p.out_b + col + 8*(pair/2));
            const float b0 = round_bf16_to_f32(b.x), b1 = round_bf16_to_f32(b.y);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = pair+h, slot = i % lookahead;
                const float2 x = residual[slot];
                if (i+lookahead < pairs) residual[slot] = load_residual_pair(p.x + element(i+lookahead));
                store_residual_sum(p.mid + element(i), x, round_bf16_to_f32(v[2*(j+h)] + b0),
                                   round_bf16_to_f32(v[2*(j+h)+1] + b1));
            }
        }
    }
}
template<bool PersistentTmem = false, bool Trace = false>
__device__ __forceinline__ void run(const H100Visit& p, const OutMaps& maps, int first,
                                    uint32_t saved_tmem = 0, uint64_t* first_fetch_time = nullptr) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<OutShared*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    if (threadIdx.x == 256) {
        init(&s.ready[0]); init(&s.ready[1]);
        #pragma unroll
        for (int i=0;i<slices;++i) init(&s.done[i]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (Trace) {
            uint64_t start;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start) :: "memory");
            *first_fetch_time = start;
        }
        fetch(s,maps,first,0); fetch(s,maps,first,1);
    }
    if constexpr (!PersistentTmem) {
        if (threadIdx.x < 32)
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                         "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                         :: "r"(smem_u32(&s.tmem)), "n"(cols) : "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = PersistentTmem ? saved_tmem : s.tmem;
    if (threadIdx.x == 256) project(s,maps,first,tmem);
    if (threadIdx.x < 256) {
        write_output(p,s,first,tmem);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if constexpr (PersistentTmem) {
        // Another attention or projection tile can repurpose this shared storage.
        if (threadIdx.x == 256) {
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(&s.ready[i])) : "memory");
            #pragma unroll
            for (int i = 0; i < slices; ++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(&s.done[i])) : "memory");
        }
        __syncthreads();
    } else {
        if (threadIdx.x < 32)
            asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                         :: "r"(tmem), "n"(cols) : "memory");
    }
}

inline CUresult encode(CUtensorMap& map,const Bf* data,int total_rows,int tile_height) {
    const cuuint64_t extents[] = {WIDTH,static_cast<cuuint64_t>(total_rows)}, stride[] = {WIDTH*sizeof(Bf)};
    const cuuint32_t box[] = {depth,static_cast<cuuint32_t>(tile_height)}, steps[] = {1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<Bf*>(data),extents,stride,
        box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline bool prepare_maps(const H100Visit& p, OutMaps& maps) {
    return encode(maps.input,p.attn,p.batch*p.seq,rows) == CUDA_SUCCESS &&
           encode(maps.weight,p.out_w,WIDTH,cols) == CUDA_SUCCESS;
}
} // namespace b200_out_row
