// Isolated BF16 [16384,256] @ [1024,256]^T. Each CTA owns 256 output channels.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using Bf = __nv_bfloat16;
using Cycles = unsigned long long;
constexpr int rows = 16384, input = 256, output = 1024, columns = 256, part = 64, stages = input/part;
constexpr int threads = 256, rounds = 17, repeats = 8;
void check(cudaError_t status) {
    if (status != cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(status)); std::exit(1); }
}
void blas_check(cublasStatus_t status) {
    if(status != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr,"cuBLAS error %d\n",int(status)); std::exit(1); }
}
template<class T> T* device(size_t count) {
    T* ptr;
    check(cudaMalloc(&ptr,count*sizeof(T)));
    return ptr;
}
struct alignas(64) Maps { CUtensorMap x, w; };
void encode(CUtensorMap& map, Bf* src, unsigned extent, unsigned box_rows) {
    const cuuint64_t dims[] = {input,extent}, stride[] = {input*sizeof(Bf)};
    const cuuint32_t box[] = {part,box_rows}, steps[] = {1,1};
    CUresult ret=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,src,dims,stride,box,steps,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(ret != CUDA_SUCCESS) { std::fprintf(stderr,"tensor map encode error %d\n",int(ret)); std::exit(1); }
}
template<int M> struct alignas(1024) Shared {
    Bf x[stages][M][part], w[stages][columns][part];
    uint64_t w_ready[2][stages], x_ready[2], done[2];
    uint32_t tmem;
};
struct Trace { Cycles x_wait, w_wait, math, operand_phase; };
__device__ unsigned smem(const void* x) { return unsigned(__cvta_generic_to_shared(x)); }
__device__ void init(uint64_t* b) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(smem(b)) : "memory");
}
__device__ void expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(smem(b)), "r"(bytes) : "memory");
}
__device__ void copy(Bf* dst,const CUtensorMap* map,int k,int n,uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%2,%3}],[%4];" :: "r"(smem(dst)), "l"(map), "r"(k), "r"(n), "r"(smem(b)) : "memory");
}
__device__ void wait(const uint64_t* b) {
    asm volatile("{ .reg .pred p; again: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; "
                 "@!p bra.uni again; } tcgen05.fence::after_thread_sync;" :: "r"(smem(b)) : "memory");
}
__device__ uint64_t desc(const Bf* addr) {
    return (2ull<<61) | (1ull<<46) | (64ull<<32) | (1ull<<16) | (smem(addr)>>4);
}
template<int M> __device__ void issue(uint32_t dest,const Bf* a,const Bf* b,bool add) {
    constexpr uint32_t id=(1u<<4)|(1u<<7)|(1u<<10)|((columns/8)<<17)|((M/16)<<24);
    asm volatile("{ .reg .pred p; setp.ne.u32 p,%4,0; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,"
                 "{%5,%5,%5,%5},p; }" :: "r"(dest),"l"(desc(a)),"l"(desc(b)),"r"(id),"r"(unsigned(add)),"r"(0u) : "memory");
}
template<bool Enabled> __device__ Cycles ticks() {
    if constexpr (Enabled) { Cycles t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
    return 0;
}
template<int M> __device__ void fetch_weight(Shared<M>& s,const Maps& maps,int panel,int k,int group) {
    auto* ready=&s.w_ready[group][k];
    expect(ready,columns*part*sizeof(Bf));
    copy(&s.w[k][0][0],&maps.w,k*part,panel*columns,ready);
}
__device__ uint32_t pack(float a, float b) {
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(b)))<<16);
}
template<int M> __device__ void save(Bf* y,uint32_t base,int row,int col) {
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, col_half=(warp/4)*(columns/2);
    #pragma unroll
    for(int half=0;half<M/64;++half) {
        const int row_base=row + (warp%4)*(M/4) + 16*half + lane/4;
        const uint32_t addr=base + (((warp%4)*32+16*half)<<16) + col_half;
        #pragma unroll
        for(int offset=0;offset<columns/2;offset+=32) {
            float v[16];
            asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
                         "tcgen05.wait::ld.sync.aligned;" :
                         "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
                         "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
                         : "r"(addr+offset) : "memory");
            #pragma unroll
            for(int chunk=0;chunk<2;++chunk) {
                #pragma unroll
                for(int h=0;h<2;++h) {
                    const int j=8*chunk+2*h;
                    const uint32_t lo=pack(v[j],v[j+1]), hi=pack(v[j+4],v[j+5]);
                    const bool odd=lane&1;
                    const uint32_t peer=__shfl_xor_sync(0xffffffff,odd?lo:hi,1,4);
                    const int c=col+col_half+offset+16*chunk+(lane&2)*2+(lane&1)*8;
                    auto* target=y+(row_base+8*h)*output+c;
                    asm volatile("st.global.cg.v2.u32 [%0],{%1,%2};" :: "l"(target),"r"(odd?peer:lo),"r"(odd?hi:peer) : "memory");
                }
            }
        }
    }
}

template<int M,int Groups,bool Bulk,bool Keep,bool Timed>
__global__ void project(const __grid_constant__ Maps maps,Bf* y,Trace* traces) {
    extern __shared__ __align__(128) unsigned char raw[];
    auto& s=*reinterpret_cast<Shared<M>*>((reinterpret_cast<uintptr_t>(raw)+1023)&~uintptr_t(1023));
    const int panel=blockIdx.x%(output/columns), first=blockIdx.x/(output/columns)*Groups*M;
    if(threadIdx.x<Groups*stages) init(&s.w_ready[threadIdx.x/stages][threadIdx.x%stages]);
    if(threadIdx.x<Groups) { init(&s.x_ready[threadIdx.x]); init(&s.done[threadIdx.x]); }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if(threadIdx.x<32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],256;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(smem(&s.tmem)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t base=s.tmem;
    #pragma unroll
    for(int g=0;g<Groups;++g) {
        const int row=first+g*M;
        if(threadIdx.x==0) {
            Trace trace{};
            const Cycles begin=ticks<Timed>();
            expect(&s.x_ready[g],sizeof(s.x));
            #pragma unroll
            for(int k=0;k<stages;++k) copy(&s.x[k][0][0],&maps.x,k*part,row,&s.x_ready[g]);
            if constexpr(Bulk) {
                if(!Keep || g==0)
                    for(int k=0;k<stages;++k) fetch_weight(s,maps,panel,k,g);
            } else fetch_weight(s,maps,panel,0,g);
            const Cycles xs=ticks<Timed>();
            wait(&s.x_ready[g]);
            trace.x_wait=ticks<Timed>()-xs;
            #pragma unroll
            for(int k=0;k<stages;++k) {
                if(!Keep || g==0) {
                    const Cycles ws=ticks<Timed>();
                    wait(&s.w_ready[g][k]);
                    trace.w_wait+=ticks<Timed>()-ws;
                }
                if constexpr(!Bulk) {
                    if(k+1<stages) fetch_weight(s,maps,panel,k+1,g);
                }
                #pragma unroll
                for(int h=0;h<part;h+=16) issue<M>(base,&s.x[k][0][h],&s.w[k][0][h],k||h);
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                         :: "r"(smem(&s.done[g])) : "memory");
            wait(&s.done[g]);
            trace.operand_phase=ticks<Timed>()-begin;
            // Includes issue, TMA submission, and the final MMA drain.
            trace.math=trace.operand_phase-trace.x_wait-trace.w_wait;
            if constexpr(Timed) traces[blockIdx.x*Groups+g]=trace;
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        save<M>(y,base,row,panel*columns);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    if(threadIdx.x<32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,256;" :: "r"(base) : "memory");
}

__global__ void fill(Bf* p,int n,uint32_t seed) {
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        uint32_t h=i+seed;
        h ^= h>>16; h*=0x7feb352du; h ^= h>>15; h*=0x846ca68bu; h ^= h>>16;
        // Exact BF16 and exact FP32 sums make indexing mistakes unambiguous.
        p[i]=__float2bfloat16(float(int(h%17)-8)*0.0625f);
    }
}
__global__ void compare(const Bf* y,const Bf* reference,unsigned* errors) {
    unsigned cnt=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<rows*output;i+=gridDim.x*blockDim.x)
        cnt+=__bfloat162float(y[i])!=__bfloat162float(reference[i]);
    if(cnt) atomicAdd(errors,cnt);
}
template<class T> double quantile(std::vector<T> data,double p) {
    auto pos=data.begin()+size_t((data.size()-1)*p);
    std::nth_element(data.begin(),pos,data.end());
    return *pos;
}
struct Arm {
    const char* name;
    int m, groups, blocks, smem, active;
    Maps maps;
    void (*launch)(Maps,Bf*,Trace*,int,cudaStream_t);
    cudaGraphExec_t graph{};
    std::vector<float> times;
    std::array<std::vector<Cycles>,2> waits, phases;
    unsigned errors=0;
};
template<int M,int Groups,bool Bulk,bool Keep> Arm arm(const char* name,Bf* x,Bf* weights) {
    constexpr int size=sizeof(Shared<M>)+1023, blocks=rows/M/Groups*(output/columns);
    Arm result{name,M,Groups,blocks,size};
    encode(result.maps.x,x,rows,M); encode(result.maps.w,weights,output,columns);
    check(cudaFuncSetAttribute(project<M,Groups,Bulk,Keep,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,size));
    check(cudaFuncSetAttribute(project<M,Groups,Bulk,Keep,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,size));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&result.active,project<M,Groups,Bulk,Keep,false>,threads,size));
    result.launch=[](Maps maps,Bf* y,Trace* trace,int,cudaStream_t stream) {
        if(trace) project<M,Groups,Bulk,Keep,true><<<blocks,threads,size,stream>>>(maps,y,trace);
        else project<M,Groups,Bulk,Keep,false><<<blocks,threads,size,stream>>>(maps,y,nullptr);
    };
    return result;
}
}
int main() {
    cudaDeviceProp props; check(cudaGetDeviceProperties(&props,0)); if(props.major!=10||props.minor!=0) return 2;
    cudaStream_t stream; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    Bf* x=device<Bf>(rows*input), *w=device<Bf>(input*output), *y=device<Bf>(rows*output), *ref=device<Bf>(rows*output);
    auto* trace=device<Trace>(rows/64*(output/columns));
    auto* errors=device<unsigned>(1);
    fill<<<256,256,0,stream>>>(x,rows*input,11); fill<<<256,256,0,stream>>>(w,input*output,193);
    cublasHandle_t handle; blas_check(cublasCreate(&handle)); blas_check(cublasSetStream(handle,stream));
    const float alpha=1, beta=0;
    blas_check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,output,rows,input,&alpha,w,CUDA_R_16BF,input,
        x,CUDA_R_16BF,input,&beta,ref,CUDA_R_16BF,output,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    check(cudaStreamSynchronize(stream));
    std::array arms={arm<64,1,false,false>("staged",x,w),arm<128,1,false,false>("staged",x,w),
        arm<64,1,true,false>("all_ahead",x,w),arm<128,1,true,false>("all_ahead",x,w),
        arm<64,2,true,false>("pair_reload",x,w),arm<128,2,true,false>("pair_reload",x,w),
        arm<64,2,true,true>("pair_reuse",x,w),arm<128,2,true,true>("pair_reuse",x,w)};
    for(auto& a:arms) {
        check(cudaMemsetAsync(y,0xff,rows*output*sizeof(Bf),stream));
        a.launch(a.maps,y,nullptr,a.blocks,stream);
        check(cudaMemsetAsync(errors,0,sizeof(*errors),stream));
        compare<<<512,256,0,stream>>>(y,ref,errors); check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(&a.errors,errors,sizeof(*errors),cudaMemcpyDeviceToHost));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        for(int i=0;i<repeats;++i) a.launch(a.maps,y,nullptr,a.blocks,stream);
        cudaGraph_t graph; check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&a.graph,graph,0)); check(cudaGraphDestroy(graph));
    }
    cudaEvent_t start,done; check(cudaEventCreate(&start)); check(cudaEventCreate(&done));
    for(int i=0;i<4;++i) for(auto& a:arms) check(cudaGraphLaunch(a.graph,stream));
    check(cudaStreamSynchronize(stream));
    for(int r=0;r<rounds;++r) for(int j=0;j<int(arms.size());++j) {
        auto& a=arms[(r+((r&1)?int(arms.size())-j:j))%arms.size()];
        check(cudaEventRecord(start,stream)); check(cudaGraphLaunch(a.graph,stream)); check(cudaEventRecord(done,stream));
        check(cudaEventSynchronize(done)); float ms; check(cudaEventElapsedTime(&ms,start,done)); a.times.push_back(ms*1000/repeats);
    }
    for(auto& a:arms) {
        for(int r=0;r<3;++r) {
            a.launch(a.maps,y,trace,a.blocks,stream); check(cudaStreamSynchronize(stream));
            std::vector<Trace> records(a.blocks*a.groups);
            check(cudaMemcpy(records.data(),trace,records.size()*sizeof(Trace),cudaMemcpyDeviceToHost));
            for(size_t i=0;i<records.size();++i) {
                a.waits[i%a.groups].push_back(records[i].w_wait);
                a.phases[i%a.groups].push_back(records[i].operand_phase);
            }
        }
    }
    std::printf("RESULT {\"rows\":%d,\"input\":%d,\"output\":%d,\"sms\":%d,\"rounds\":%d,\"repeats\":%d,\"cases\":[",
                rows,input,output,props.multiProcessorCount,rounds,repeats);
    bool pass=true;
    for(auto& a:arms) {
        const double us=quantile(a.times,.5), flops=2.*rows*input*output;
        std::printf("%s{\"schedule\":\"%s\",\"m\":%d,\"n\":256,\"groups\":%d,\"blocks\":%d,"
                    "\"active_blocks_limit\":%d,\"shared_bytes\":%d,\"wrong_elements\":%u,"
                    "\"p10_us\":%.4f,\"p50_us\":%.4f,\"p90_us\":%.4f,\"pflops\":%.6f,\"trace\":[",
                    &a==&arms[0]?"":",",a.name,a.m,a.groups,a.blocks,a.active,a.smem,a.errors,
                    quantile(a.times,.1),us,quantile(a.times,.9),flops/(us*1e9));
        for(int g=0;g<a.groups;++g) std::printf("%s{\"weight_wait_cycles_p50\":%.0f,\"operand_phase_cycles_p50\":%.0f}",
                    g?",":"",quantile(a.waits[g],.5),quantile(a.phases[g],.5));
        std::printf("],\"samples_us\":[");
        for(size_t i=0;i<a.times.size();++i) std::printf("%s%.4f",i?",":"",a.times[i]);
        std::printf("]}"); pass &= a.errors==0;
        check(cudaGraphExecDestroy(a.graph));
    }
    std::printf("],\"outputs_pass\":%s}\n",pass?"true":"false");
    return pass?0:1;
}
