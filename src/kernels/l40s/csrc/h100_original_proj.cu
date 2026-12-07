#include "h100_original_proj.cuh"
#include "gemm_stages.cuh"
#include "h100_visit_wgmma.cuh"
#include <utility>

namespace {
using namespace hutter_l40s;
using BF = __nv_bfloat16;
using h100_wg::descriptor;
using h100_wg::shared_address;
using h100_wg::wait_phase;
using RS = cute::SM90::GMMA::MMA_64x128x16_F32BF16BF16_RS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
using SS = cute::SM90::GMMA::MMA_64x128x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
using Indices = std::make_index_sequence<64>;

constexpr int k_panel = 64, tile_n = 128, panel_bytes = k_panel * tile_n * sizeof(BF);
struct alignas(64) Maps {
    CUtensorMap qkv, out, attn;
};
thread_local Maps maps;
thread_local const BF *mapped_qkv, *mapped_out, *mapped_attn;
thread_local int mapped_rows;

CUresult encode_panel(CUtensorMap* map, const BF* data, int rows) {
    const cuuint64_t dims[] = {WIDTH, static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[] = {WIDTH * sizeof(BF)};
    const cuuint32_t box[] = {k_panel, tile_n}, steps[] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<BF*>(data),
        dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

struct alignas(1024) QkvScratch {
    BF weight[4][tile_n * k_panel], normalized[64 * WIDTH];
    uint64_t full[4];
};
struct alignas(1024) OutScratch {
    BF weight[2][tile_n * k_panel], input[2][tile_n * k_panel];
    uint64_t full[2], empty[2];
};

template<class S>
constexpr int smem_bytes = sizeof(S) + alignof(S) - 1;
template<class S>
__device__ __forceinline__ S& aligned_scratch(char* base) {
    return *reinterpret_cast<S*>((reinterpret_cast<uintptr_t>(base) + alignof(S) - 1) & ~(uintptr_t(alignof(S)) - 1));
}
__device__ __forceinline__ void init_bar(uint64_t& b, int consumers) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(shared_address(&b)), "r"(consumers) : "memory");
}
__device__ __forceinline__ void expect_bytes(uint64_t& b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(shared_address(&b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void copy_panel(BF* dst, const CUtensorMap* map, int k, int row, uint64_t& b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(shared_address(dst)), "l"(map), "r"(k), "r"(row), "r"(shared_address(&b)) : "memory");
}
template<size_t... I>
__device__ __forceinline__ void mma_rs(const uint32_t (&a)[4], uint64_t b, float (&d)[64], std::index_sequence<I...>) {
    RS::fma(a[0], a[1], a[2], a[3], b, d[I]...);
}
template<size_t... I>
__device__ __forceinline__ void mma_ss(uint64_t a, uint64_t b, float (&d)[64], std::index_sequence<I...>) {
    SS::fma(a, b, d[I]...);
}

__device__ __forceinline__ void load_qkv_weight(QkvScratch& s, const CUtensorMap* map, int k, int n) {
    expect_bytes(s.full[k], panel_bytes);
    copy_panel(s.weight[k], map, k*k_panel, n*tile_n, s.full[k]);
}

__global__ __launch_bounds__(128) void original_qkv_wgmma(H100Visit p, H100VisitTape t, const __grid_constant__ Maps m) {
    extern __shared__ __align__(128) char raw[];
    QkvScratch& s = aligned_scratch<QkvScratch>(raw);
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k=0;k<4;++k) init_bar(s.full[k],1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        #pragma unroll
        for (int k=0;k<4;++k) load_qkv_weight(s,&m.qkv,k,0);
    }
    const int first_row = 64*blockIdx.x, rows = p.batch*p.seq;
    stage_layernorm_fwd<true,true,true,false>(p.x,p.ln1_w,p.ln1_b,t.ln1,t.mean1,t.rstd1,
                                              rows,true,first_row,s.normalized);
    __syncthreads();
    const int row = 16*(threadIdx.x/32) + (threadIdx.x%32)/4;
    const int lane_pair = threadIdx.x%4;
    uint32_t a[WIDTH/16][4];
    #pragma unroll
    for (int i=0;i<WIDTH/16;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int r=row+8*(j&1), c=i*16+2*lane_pair+8*(j/2);
            a[i][j]=*reinterpret_cast<const uint32_t*>(s.normalized+swizzle_256(r,c));
            cute::warpgroup_fence_operand(a[i][j]);
        }
    }
    // The same normalized 64-row tile feeds all six 128-column output tiles.
    #pragma unroll 1
    for (int n=0;n<3*WIDTH/tile_n;++n) {
        float d[64]={};
        #pragma unroll
        for (int i=0;i<64;++i) cute::warpgroup_fence_operand(d[i]);
        cute::warpgroup_arrive();
        #pragma unroll
        for (int k=0;k<4;++k) {
            wait_phase(&s.full[k],n&1);
            #pragma unroll
            for (int f=0;f<4;++f) mma_rs(a[k*4+f],descriptor(s.weight[k]+16*f),d,Indices{});
            cute::warpgroup_commit_batch();
            // Two K groups can be in flight. Refill the prior weight slot for
            // the next output tile only after its last asynchronous reader retires.
            if (k>0) {
                cute::warpgroup_wait<1>();
                if (threadIdx.x==0 && n+1<3*WIDTH/tile_n) load_qkv_weight(s,&m.qkv,k-1,n+1);
            }
        }
        cute::warpgroup_wait<0>();
        if (threadIdx.x==0 && n+1<3*WIDTH/tile_n) load_qkv_weight(s,&m.qkv,3,n+1);
        #pragma unroll
        for (int i=0;i<64;++i) cute::warpgroup_fence_operand(d[i]);

        const int kind=n/2;
        BF* dst=kind==0?p.q:(kind==1?p.k:p.v);
        #pragma unroll
        for (int block=0;block<16;block+=2) {
            const int col=n*tile_n+8*block;
            const float2 b0=load_readonly_f32_pair(p.qkv_b+col+2*lane_pair);
            const float2 b1=load_readonly_f32_pair(p.qkv_b+col+8+2*lane_pair);
            #pragma unroll
            for (int half=0;half<2;++half) {
                const int r=first_row+row+half*8, h=(col%WIDTH)/HEAD_DIM, dim=col%HEAD_DIM;
                const int batch=r/p.seq, pos=r%p.seq, i=4*block+2*half;
                BF* target=dst+((batch*HEADS+h)*p.seq+pos)*HEAD_DIM+dim;
                uint32_t lo=pack_bf16x2(d[i]+round_bf16_to_f32(b0.x),d[i+1]+round_bf16_to_f32(b0.y));
                uint32_t hi=pack_bf16x2(d[i+4]+round_bf16_to_f32(b1.x),d[i+5]+round_bf16_to_f32(b1.y));
                if (kind<2) {
                    int trig=pos*(HEAD_DIM/2)+dim/2;
                    store_mma_rope_sector<false>(target,lane_pair,lo,hi,p.rope_cos+trig,p.rope_sin+trig);
                } else {
                    store_mma_bf16_sector(target,lane_pair,lo,hi);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<WIDTH/16;++i)
        #pragma unroll
        for (int j=0;j<4;++j) cute::warpgroup_fence_operand(a[i][j]);
}

__device__ __forceinline__ void load_out_panel(OutScratch& s, const Maps& m, int k, int row, int col) {
    const int slot=k&1;
    expect_bytes(s.full[slot],2*panel_bytes);
    copy_panel(s.input[slot],&m.attn,k*k_panel,row,s.full[slot]);
    copy_panel(s.weight[slot],&m.out,k*k_panel,col,s.full[slot]);
}

template<bool EarlyResidual>
__global__ __launch_bounds__(256) void original_out_wgmma(H100Visit p, const __grid_constant__ Maps m) {
    extern __shared__ __align__(128) char raw[];
    OutScratch& s=aligned_scratch<OutScratch>(raw);
    const int row0=128*(blockIdx.x/2), col0=128*(blockIdx.x%2);
    const int wg=threadIdx.x/128, tid=threadIdx.x%128;
    const int row=row0+wg*64+16*(tid/32)+(tid%32)/4;
    const int col=col0+2*(tid%4);
    if (threadIdx.x==0) {
        #pragma unroll
        for (int i=0;i<2;++i) { init_bar(s.full[i],1); init_bar(s.empty[i],2); }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        load_out_panel(s,m,0,row0,col0);
        load_out_panel(s,m,1,row0,col0);
    }
    __syncthreads();
    float2 residual[32];
    float d[64]={};
    #pragma unroll
    for (int i=0;i<64;++i) cute::warpgroup_fence_operand(d[i]);
    cute::warpgroup_arrive();
    #pragma unroll
    for (int k=0;k<4;++k) {
        const int slot=k&1;
        wait_phase(&s.full[slot],k/2);
        #pragma unroll
        for (int f=0;f<4;++f) {
            mma_ss(descriptor(s.input[slot]+wg*64*k_panel+16*f),
                   descriptor(s.weight[slot]+16*f),d,Indices{});
        }
        cute::warpgroup_commit_batch();
        if constexpr (EarlyResidual) {
            if (k==0) {
                // Read residuals during the first asynchronous GEMM group. This
                // intentionally extends their live ranges up to the epilogue.
                #pragma unroll
                for (int b=0;b<16;++b) {
                    #pragma unroll
                    for (int h=0;h<2;++h) {
                        auto& v=residual[2*b+h];
                        asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
                            : "=f"(v.x),"=f"(v.y) : "l"(p.x+(row+8*h)*WIDTH+col+8*b) : "memory");
                    }
                }
            }
        }
        if (k==1 || k==2) {
            cute::warpgroup_wait<1>();
            const int old=(k-1)&1;
            if (tid==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::
                                     "r"(shared_address(&s.empty[old])) : "memory");
            if (threadIdx.x==0) {
                wait_phase(&s.empty[old],0);
                load_out_panel(s,m,k+1,row0,col0);
            }
        }
    }
    cute::warpgroup_wait<0>();
    #pragma unroll
    for (int i=0;i<64;++i) cute::warpgroup_fence_operand(d[i]);
    #pragma unroll
    for (int b=0;b<16;++b) {
        float2 bias=load_readonly_f32_pair(p.out_b+col+8*b);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int i=4*b+2*h, off=(row+8*h)*WIDTH+col+8*b;
            const float y0=round_bf16_to_f32(d[i]+round_bf16_to_f32(bias.x));
            const float y1=round_bf16_to_f32(d[i+1]+round_bf16_to_f32(bias.y));
            if constexpr (EarlyResidual) {
                auto v=residual[2*b+h];
                asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" ::
                             "l"(p.mid+off),"f"(v.x+y0),"f"(v.y+y1) : "memory");
            } else {
                add_residual_pair(p.x+off,p.mid+off,y0,y1);
            }
        }
    }
}

} // namespace

cudaError_t configure_h100_original_proj(const H100Visit& p) {
    const int rows=p.batch*p.seq;
    if (rows<=0 || rows%128 || p.seq%64) return cudaErrorInvalidValue;
    if (encode_panel(&maps.qkv,p.qkv_w,3*WIDTH)!=CUDA_SUCCESS ||
        encode_panel(&maps.out,p.out_w,WIDTH)!=CUDA_SUCCESS ||
        encode_panel(&maps.attn,p.attn,rows)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    mapped_qkv=p.qkv_w; mapped_out=p.out_w; mapped_attn=p.attn; mapped_rows=rows;
    auto err=cudaFuncSetAttribute(original_qkv_wgmma,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_bytes<QkvScratch>);
    if (err==cudaSuccess) err=cudaFuncSetAttribute(original_out_wgmma<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_bytes<OutScratch>);
    if (err==cudaSuccess) err=cudaFuncSetAttribute(original_out_wgmma<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem_bytes<OutScratch>);
    return err;
}
cudaError_t launch_h100_original_qkv(const H100Visit& p,const H100VisitTape& t,cudaStream_t stream) {
    if (p.qkv_w!=mapped_qkv || p.batch*p.seq!=mapped_rows || p.seq<=0 || p.seq%64) return cudaErrorInvalidValue;
    original_qkv_wgmma<<<mapped_rows/64,128,smem_bytes<QkvScratch>,stream>>>(p,t,maps);
    return cudaGetLastError();
}
cudaError_t launch_h100_original_out(const H100Visit& p,const H100VisitTape&,int depth,cudaStream_t stream) {
    if (p.out_w!=mapped_out || p.attn!=mapped_attn || p.batch*p.seq!=mapped_rows) return cudaErrorInvalidValue;
    int blocks=2*mapped_rows/128;
    if (depth==1) original_out_wgmma<false><<<blocks,256,smem_bytes<OutScratch>,stream>>>(p,maps);
    else if (depth==2) original_out_wgmma<true><<<blocks,256,smem_bytes<OutScratch>,stream>>>(p,maps);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
cudaError_t h100_original_proj_resources(int stage,int depth,cudaFuncAttributes* attr) {
    if (stage==0 && depth==1) return cudaFuncGetAttributes(attr,original_qkv_wgmma);
    if (stage==1 && depth==1) return cudaFuncGetAttributes(attr,original_out_wgmma<false>);
    if (stage==1 && depth==2) return cudaFuncGetAttributes(attr,original_out_wgmma<true>);
    return cudaErrorInvalidValue;
}
