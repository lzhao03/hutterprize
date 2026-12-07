// Isolated 64-token BF16 up projection with bias, preactivation tape, and exact GELU.
#include "b200_skinny_test.cuh"
#include "common.cuh"

namespace {
using Bf = __nv_bfloat16;
using namespace hutter_l40s;
constexpr int token_tile = 64, hidden_tile = 128, input = 256, hidden = 1024;
constexpr int k_tile = 64, parts = input / k_tile, panels = hidden / hidden_tile;
constexpr int epilogue_threads = 256, threads = epilogue_threads + 32;

struct alignas(64) Maps { CUtensorMap x, w; };

struct alignas(1024) Shared {
    Bf x[parts][token_tile][k_tile], w[parts][hidden_tile][k_tile];
    uint64_t x_ready, w_ready[panels], mma_done[panels], epilogue_done[panels];
    uint32_t tmem;
};
constexpr int shared_bytes = sizeof(Shared) + alignof(Shared) - 1;

__device__ __forceinline__ unsigned address(const void* p) { return unsigned(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void bar_init(uint64_t* b, unsigned arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(address(b)), "r"(arrivals) : "memory");
}
__device__ __forceinline__ void bar_wait(const uint64_t* b) {
    asm volatile("{ .reg .pred p; sleepy: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; "
                 "@!p bra.uni sleepy; } tcgen05.fence::after_thread_sync;" :: "r"(address(b)) : "memory");
}
template<int TileRows>
__device__ __forceinline__ void load_tile(Bf (&tile)[parts][TileRows][k_tile], const CUtensorMap* map,
                                          int first, uint64_t* ready) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                 :: "r"(address(ready)), "n"(sizeof(tile)) : "memory");
    #pragma unroll
    for (int k = 0; k < parts; ++k) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0],[%1,{%2,%3}],[%4];"
                     :: "r"(address(&tile[k][0][0])), "l"(map), "r"(k*k_tile),
                        "r"(first), "r"(address(ready)) : "memory");
    }
}
__device__ __forceinline__ uint64_t matrix_descriptor(const Bf* p) {
    return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | (address(p) >> 4);
}

template<bool Transposed>
__device__ __forceinline__ void issue_panel(Shared& s, uint32_t dest, int panel) {
    constexpr int m = Transposed ? hidden_tile : token_tile;
    constexpr int n = Transposed ? token_tile : hidden_tile;
    constexpr uint32_t id = (1u<<4) | (1u<<7) | (1u<<10) | ((n/8)<<17) | ((m/16)<<24);
    #pragma unroll
    for (int k = 0; k < input; k += 16) {
        const uint64_t x = matrix_descriptor(&s.x[k/k_tile][0][k%k_tile]);
        const uint64_t w = matrix_descriptor(&s.w[k/k_tile][0][k%k_tile]);
        asm volatile("{ .reg .pred acc; setp.ne.u32 acc,%4,0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},acc; }"
                     :: "r"(dest), "l"(Transposed ? w : x), "l"(Transposed ? x : w),
                        "r"(id), "r"(unsigned(k != 0)), "r"(0u) : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(address(&s.mma_done[panel])) : "memory");
}

// The 64-row atom populates 16 TMEM lanes per physical warp. Use the fused
// MLP's existing register ordering and two-word, full-sector store pattern.
__device__ __forceinline__ void normal_epilogue(uint32_t base, int first, int col, const float* bias,
                                                Bf* pre, Bf* act) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int row0 = first + (warp%4)*16 + lane/4;
    const int col0 = (warp/4)*64;
    #pragma unroll
    for (int offset = col0; offset < col0+64; offset += 32) {
        float v[16];
        const uint32_t addr = base + ((warp%4)*32u << 16) + offset;
        asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16]; "
                     "tcgen05.wait::ld.sync.aligned;"
                     : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),
                       "=f"(v[6]),"=f"(v[7]),"=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),
                       "=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15]) : "r"(addr) : "memory");
        #pragma unroll
        for (int chunk=0; chunk<2; ++chunk) {
            const int group = col + offset + 16*chunk;
            const int c = group + (lane%4)*2;
            const float2 lo = load_readonly_f32_pair(bias+c), hi = load_readonly_f32_pair(bias+c+8);
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int j = 8*chunk+2*h;
                const float z0 = round_bf16_to_f32(v[j]+round_bf16_to_f32(lo.x));
                const float z1 = round_bf16_to_f32(v[j+1]+round_bf16_to_f32(lo.y));
                const float z2 = round_bf16_to_f32(v[j+4]+round_bf16_to_f32(hi.x));
                const float z3 = round_bf16_to_f32(v[j+5]+round_bf16_to_f32(hi.y));
                const int index = (row0+8*h)*hidden+group;
                store_mma_bf16_sector(pre+index,lane%4,pack_bf16x2(z0,z1),pack_bf16x2(z2,z3));
                store_mma_bf16_sector(act+index,lane%4,pack_bf16x2(gelu_exact(z0),gelu_exact(z1)),
                                      pack_bf16x2(gelu_exact(z2),gelu_exact(z3)));
            }
        }
    }
}

// M=128 uses every TMEM datapath. A lane owns one hidden channel, and
// consecutive TMEM columns are tokens. Each warp stores adjacent channels.
__device__ __forceinline__ void transposed_epilogue(uint32_t base, int first, int col, const float* bias,
                                                    Bf* pre, Bf* act) {
    const int warp = threadIdx.x/32, channel = (warp%4)*32 + threadIdx.x%32;
    const int token0 = (warp/4)*32;
    const float b = round_bf16_to_f32(__ldg(bias+col+channel));
    #pragma unroll
    for (int token=token0; token<token0+32; token+=8) {
        const uint32_t addr = base + ((warp%4)*32u << 16) + token;
        float v[8];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8]; "
                     "tcgen05.wait::ld.sync.aligned;"
                     : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),
                       "=f"(v[6]),"=f"(v[7]) : "r"(addr) : "memory");
        #pragma unroll
        for (int j=0; j<8; ++j) {
            const float z = round_bf16_to_f32(v[j]+b);
            const int idx = (first+token+j)*hidden + col+channel;
            const auto pbits = __bfloat16_as_ushort(__float2bfloat16_rn(z));
            const auto abits = __bfloat16_as_ushort(__float2bfloat16_rn(gelu_exact(z)));
            asm volatile("st.global.cg.b16 [%0],%1;" :: "l"(pre+idx), "h"(pbits) : "memory");
            asm volatile("st.global.cg.b16 [%0],%1;" :: "l"(act+idx), "h"(abits) : "memory");
        }
    }
}

template<bool Transposed>
__global__ void skinny_up(const __grid_constant__ Maps maps, const float* bias, Bf* pre, Bf* act) {
    extern __shared__ __align__(128) unsigned char raw[];
    auto& s = *reinterpret_cast<Shared*>((reinterpret_cast<uintptr_t>(raw)+1023)&~uintptr_t(1023));
    constexpr int n = Transposed ? token_tile : hidden_tile;
    const int first = blockIdx.x*token_tile;
    if (threadIdx.x == 0) bar_init(&s.x_ready,1);
    if (threadIdx.x < panels) {
        bar_init(&s.w_ready[threadIdx.x],1);
        bar_init(&s.mma_done[threadIdx.x],1);
        bar_init(&s.epilogue_done[threadIdx.x],epilogue_threads/32);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (threadIdx.x<32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(address(&s.tmem)), "n"(2*n) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t base = s.tmem;
    if (threadIdx.x == epilogue_threads) {
        load_tile(s.x,&maps.x,first,&s.x_ready);
        load_tile(s.w,&maps.w,0,&s.w_ready[0]);
        bar_wait(&s.x_ready);
        #pragma unroll 1
        for (int panel=0; panel<panels; ++panel) {
            bar_wait(&s.w_ready[panel]);
            if (panel>=2) bar_wait(&s.epilogue_done[panel-2]);
            issue_panel<Transposed>(s,base+(panel%2)*n,panel);
            if (panel+1 < panels) {
                // Once MMA has consumed the weights, load the next panel over this epilogue.
                bar_wait(&s.mma_done[panel]);
                load_tile(s.w,&maps.w,(panel+1)*hidden_tile,&s.w_ready[panel+1]);
            }
        }
    } else if (threadIdx.x < epilogue_threads) {
        #pragma unroll 1
        for (int panel=0; panel<panels; ++panel) {
            bar_wait(&s.mma_done[panel]);
            const uint32_t tile = base + (panel%2)*n;
            if constexpr (Transposed) transposed_epilogue(tile,first,panel*hidden_tile,bias,pre,act);
            else normal_epilogue(tile,first,panel*hidden_tile,bias,pre,act);
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!(threadIdx.x%32)) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"
                                                :: "r"(address(&s.epilogue_done[panel])) : "memory");
        }
    }
    __syncthreads();
    if (threadIdx.x<32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(base), "n"(2*n) : "memory");
}

CUresult encode(CUtensorMap& map, const Bf* p, unsigned extent, unsigned tile) {
    const cuuint64_t dims[] = {input,extent}, stride[] = {input*sizeof(Bf)};
    const cuuint32_t box[] = {k_tile,tile}, steps[] = {1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<Bf*>(p),
        dims,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}

cudaError_t configure_skinny_up() {
    for (auto kernel : {skinny_up<false>,skinny_up<true>}) {
        const auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_skinny_up(bool transposed, const Bf* x, const Bf* w, const float* bias,
                             Bf* pre, Bf* act, int rows, cudaStream_t stream) {
    if (rows <= 0 || rows%token_tile) return cudaErrorInvalidValue;
    Maps maps{};
    if (encode(maps.x,x,rows,token_tile) != CUDA_SUCCESS || encode(maps.w,w,hidden,hidden_tile) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    if (transposed) skinny_up<true><<<rows/token_tile,threads,shared_bytes,stream>>>(maps,bias,pre,act);
    else skinny_up<false><<<rows/token_tile,threads,shared_bytes,stream>>>(maps,bias,pre,act);
    return cudaGetLastError();
}
