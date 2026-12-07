#include "h100_original_attn.cuh"
#include "flash_attn_stages.cuh"
#include "h100_visit_wgmma.cuh"
#include <utility>

namespace {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;
using Major = cute::SM90::GMMA::Major;
using Scores = cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_RS<Major::K, Major::K>;
using Values = cute::SM90::GMMA::MMA_64x64x16_F32BF16BF16_RS<Major::K, Major::MN>;
constexpr int tile = 64;
using RegA = uint32_t[4][4];
using Acc = float[32];
struct alignas(64) Maps { CUtensorMap k, v; };
struct alignas(1024) Shared {
    Bf k[2][tile*tile], v[2][tile*tile];
    uint64_t k_ready[2], v_ready[2];
};
constexpr int shared_bytes = sizeof(Shared) + alignof(Shared) - 1;
int grid = 0;

__device__ __forceinline__ void transfer(Bf* dst, const CUtensorMap* src, int row, uint64_t* ready) {
    const unsigned bar = smem_u32(ready);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(int(tile*tile*sizeof(Bf))) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(0), "r"(row), "r"(bar) : "memory");
}

template<class Op, size_t... I>
__device__ __forceinline__ void issue(const uint32_t (&a)[4], uint64_t b, Acc& d,
                                     cute::SM90::GMMA::ScaleOut scale, std::index_sequence<I...>) {
    Op::fma(a[0], a[1], a[2], a[3], b, d[I]..., scale);
}

template<class T, int N>
__device__ __forceinline__ void keep(T (&array)[N]) {
    #pragma unroll
    for (int i=0; i<N; ++i) cute::warpgroup_fence_operand(array[i]);
}

template<bool IsScore>
__device__ __forceinline__ void product(RegA& a, const Bf* shared_b, Acc& d) {
    cute::warpgroup_arrive();
    #pragma unroll
    for (int f=0; f<4; ++f) {
        // Keys are transposed in QK. For PV, V is N-contiguous and moving
        // 16 steps along K advances 16 full shared rows. Both have SW128.
        const auto b = h100_wg::descriptor(shared_b + f*16*(IsScore ? 1 : tile));
        using Op = std::conditional_t<IsScore, Scores, Values>;
        auto scale = IsScore && f==0 ? cute::SM90::GMMA::ScaleOut::Zero : cute::SM90::GMMA::ScaleOut::One;
        issue<Op>(a[f], b, d, scale, std::make_index_sequence<32>{});
    }
    cute::warpgroup_commit_batch();
}

__device__ __forceinline__ void normalize(Acc& s, Acc& out, RegA& probability,
                                          float (&maxima)[2], float (&sums)[2],
                                          int row, int column, bool diagonal) {
    #pragma unroll
    for (int half=0; half<2; ++half) {
        float maximum = -INFINITY;
        #pragma unroll
        for (int n=0; n<8; ++n) {
            const int i = n*4+half*2, col = column+n*8;
            s[i] = !diagonal || col<=row+8*half ? s[i]*SM_SCALE : -INFINITY;
            s[i+1] = !diagonal || col+1<=row+8*half ? s[i+1]*SM_SCALE : -INFINITY;
            maximum = fmaxf(maximum,fmaxf(s[i],s[i+1]));
        }
        const float next = fmaxf(maxima[half],subwarp4_max(maximum));
        const float alpha = maxima[half]==-INFINITY ? 0.f : expf(maxima[half]-next);
        float sum = 0.f;
        #pragma unroll
        for (int pair=0; pair<4; ++pair) {
            const int i=8*pair+2*half;
            const float p0=expf(s[i]-next), p1=expf(s[i+1]-next);
            const float p2=expf(s[i+4]-next), p3=expf(s[i+5]-next);
            sum += (p0+p1)+(p2+p3);
            probability[pair][half] = pack_bf16x2(p0,p1);
            probability[pair][half+2] = pack_bf16x2(p2,p3);
            out[i]*=alpha; out[i+1]*=alpha; out[i+4]*=alpha; out[i+5]*=alpha;
        }
        sums[half] *= alpha;
        sums[half] += subwarp4_sum(sum);
        maxima[half] = next;
    }
}

template<int Depth>
__global__ __launch_bounds__(128,2) void original_attn_wgmma(H100Visit p, H100VisitTape tape,
                                                            const __grid_constant__ Maps maps) {
    extern __shared__ __align__(128) unsigned char storage[];
    const auto base = (reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023);
    auto& sh = *reinterpret_cast<Shared*>(base);
    const int lane = threadIdx.x % 32, row=(threadIdx.x/32)*16+lane/4, col=2*(lane%4);
    const int heads=p.batch*HEADS, tiles=p.seq/tile;
    for (int id=blockIdx.x, offset=id; id<heads*tiles; advance_attention_tile<true>(id,offset)) {
        const int bh=id%heads, qtile=tiles-1-id/heads, base_row=bh*p.seq;
        if (threadIdx.x==0) {
            #pragma unroll
            for (int i=0; i<2; ++i) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&sh.k_ready[i])) : "memory");
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&sh.v_ready[i])) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        auto load = [&](int kv) {
            if (threadIdx.x==0) {
                const int slot=kv&1, first=base_row+kv*tile;
                transfer(sh.k[slot],&maps.k,first,&sh.k_ready[slot]);
                transfer(sh.v[slot],&maps.v,first,&sh.v_ready[slot]);
            }
        };
        load(0);
        if (qtile>0) load(1);
        RegA q;
        const auto* input=p.q+(base_row+qtile*tile)*HEAD_DIM;
        #pragma unroll
        for (int f=0; f<4; ++f) {
            #pragma unroll
            for (int component=0; component<4; ++component) {
                const int r=row+(component%2)*8, c=f*16+col+(component/2)*8;
                q[f][component]=__ldg(reinterpret_cast<const uint32_t*>(input+r*tile+c));
            }
            keep(q[f]);
        }
        auto score = [&](int kv, Acc& s) {
            h100_wg::wait_phase(&sh.k_ready[kv&1],(kv/2)&1);
            // Discard the previous contents of this accumulator in the first MMA.
            if constexpr (Depth != 3) {
                #pragma unroll
                for (int i=0; i<32; ++i) s[i]=0;
                keep(s);
            }
            product<true>(q,sh.k[kv&1],s);
        };
        float maxima[2]{-INFINITY,-INFINITY}, sums[2]{};
        Acc out{};
        auto consume = [&](int kv, Acc& s) {
            keep(s);
            RegA probability;
            normalize(s,out,probability,maxima,sums,row,col,kv==qtile);
            h100_wg::wait_phase(&sh.v_ready[kv&1],(kv/2)&1);
            if constexpr (Depth == 3) cute::warpgroup_wait<0>();
            #pragma unroll
            for (int f=0; f<4; ++f) keep(probability[f]);
            keep(out);
            product<false>(probability,sh.v[kv&1],out);
            // Retire PV before rescaling O for the next iteration, or refilling V.
            cute::warpgroup_wait<0>();
            keep(out);
            #pragma unroll
            for (int f=0; f<4; ++f) keep(probability[f]);
            if (kv+2<=qtile) {
                __syncthreads();
                load(kv+2);
            }
        };
        Acc even;
        if constexpr (Depth==1) {
            // Give both TMA slots fixed parity within each loop body, as in the
            // lookahead path. Retire each WGMMA group and keep both its output
            // and register A operands live at that point before reusing them.
            auto serial_tile = [&](int kv, Acc& scores) {
                score(kv, scores);
                cute::warpgroup_wait<0>();
                #pragma unroll
                for (int f = 0; f < 4; ++f) keep(q[f]);
                consume(kv, scores);
            };
            Acc odd;
            for (int kv = 0; kv <= qtile; kv += 2) {
                serial_tile(kv, even);
                if (kv + 1 <= qtile) serial_tile(kv + 1, odd);
            }
        } else if constexpr (Depth == 2) {
            Acc odd;
            score(0,even);
            cute::warpgroup_wait<0>();
            for (int kv=0; kv<=qtile; kv+=2) {
                if (kv+1<=qtile) score(kv+1,odd);
                consume(kv,even);  // Score(kv+1) overlaps this register softmax.
                if (kv+1<=qtile) {
                    if (kv+2<=qtile) score(kv+2,even);
                    consume(kv+1,odd);
                }
            }
        } else {
            // One accumulator belongs exclusively to WGMMA. Move the retired
            // fragment before resetting it for the next QK, and place the next
            // wait after softmax but before beginning another accumulator's PV.
            Acc pipeline{};
            keep(pipeline);
            score(0, pipeline);
            cute::warpgroup_wait<0>();
            for (int kv = 0; kv <= qtile; ++kv) {
                keep(pipeline);
                Acc retired;
                #pragma unroll
                for (int i = 0; i < 32; ++i)
                    asm volatile("mov.b32 %0, %1;" : "=f"(retired[i]) : "f"(pipeline[i]));
                if (kv + 1 <= qtile) score(kv + 1, pipeline);
                consume(kv, retired);
            }
        }
        #pragma unroll
        for (int f=0; f<4; ++f) keep(q[f]);
        const int head=bh%HEADS, batch=bh/HEADS;
        #pragma unroll
        for (int half=0; half<2; ++half) {
            const int r=qtile*tile+row+half*8;
            const float inv=1.f/sums[half];
            auto* dst=p.attn+(batch*p.seq+r)*WIDTH+head*HEAD_DIM;
            #pragma unroll
            for (int n=0; n<8; n+=2) {
                store_attention_fragment<true>(dst,n,lane%4,[&](int frag,int) {
                    const int i=4*frag+2*half;
                    return pack_bf16x2(out[i]*inv,out[i+1]*inv);
                });
            }
            if (lane%4==0) stcg_f32(tape.lse+base_row+r,maxima[half]+logf(sums[half]));
        }
        __syncthreads();
        if (threadIdx.x==0) {
            #pragma unroll
            for (int i=0; i<2; ++i) {
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(&sh.k_ready[i])) : "memory");
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(smem_u32(&sh.v_ready[i])) : "memory");
            }
        }
    }
}
} // namespace

cudaError_t configure_h100_original_attn() {
    int device, sms;
    auto rc=cudaGetDevice(&device);
    if (rc!=cudaSuccess) return rc;
    rc=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc==cudaSuccess) grid=2*sms;
    return rc;
}

cudaError_t launch_h100_original_attn(const H100Visit& p,const H100VisitTape& tape,int depth,cudaStream_t stream) {
    if (!grid || p.batch<1 || p.seq<1 || p.seq%tile || depth<1 || depth>3) return cudaErrorInvalidValue;
    Maps maps;
    const int rows=p.batch*HEADS*p.seq;
    if (h100_wg::encode_weight(&maps.k,p.k,tile,rows)!=CUDA_SUCCESS ||
        h100_wg::encode_weight(&maps.v,p.v,tile,rows)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    if (depth==1) original_attn_wgmma<1><<<grid,128,shared_bytes,stream>>>(p,tape,maps);
    else if (depth==2) original_attn_wgmma<2><<<grid,128,shared_bytes,stream>>>(p,tape,maps);
    else original_attn_wgmma<3><<<grid,128,shared_bytes,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t h100_original_attn_resources(int depth,cudaFuncAttributes* attrs) {
    if (depth==1) return cudaFuncGetAttributes(attrs,original_attn_wgmma<1>);
    if (depth==2) return cudaFuncGetAttributes(attrs,original_attn_wgmma<2>);
    if (depth==3) return cudaFuncGetAttributes(attrs,original_attn_wgmma<3>);
    return cudaErrorInvalidValue;
}
