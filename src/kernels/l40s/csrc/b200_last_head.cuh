// Included by the attention translation unit after the persistent tile helpers.
#include "b200_last_head_api.cuh"

namespace {
namespace last_out = b200_out_row;
constexpr int last_panel_cols = 128;
using LastPanel = last_out::OutTile<last_panel_cols>;
constexpr int last_smem = sizeof(LastPanel) + alignof(LastPanel) - 1;
static_assert(last_smem <= shared_bytes<true>);

template<bool Trace>
__device__ __forceinline__ void last_head_project(const H100Visit& p,const last_out::OutMaps& maps,
        int tile,uint32_t tmem,unsigned long long* trace) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<LastPanel*>((reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023));
    const int row = tile*last_out::rows;
    if (threadIdx.x == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
    // Both output panels reuse the attention allocation; the K accumulation order stays the same.
    for (int col=0; col<WIDTH; col+=last_panel_cols) {
        if (threadIdx.x == 0) {
            last_out::init(s.ready); last_out::init(s.ready+1);
            #pragma unroll
            for (int i=0;i<last_out::slices;++i) last_out::init(s.done+i);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if constexpr (Trace) if (col == 0) trace[5*tile+HEADS] = global_read_timer();
            last_out::fetch(s,maps,row,0,col);
            last_out::fetch(s,maps,row,1,col);
        }
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (threadIdx.x == 0) last_out::project(s,maps,row,tmem,col);
        last_out::write_output(p,s,row,tmem,col);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int i=0;i<2;++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(addr(s.ready+i)) : "memory");
            #pragma unroll
            for (int i=0;i<last_out::slices;++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(addr(s.done+i)) : "memory");
        }
    }
}

template<bool Trace>
__global__ __launch_bounds__(256,3) void b200_last_head_direct(
        H100Visit p,H100VisitTape tape,const __grid_constant__ Maps maps,
        const __grid_constant__ last_out::OutMaps out,unsigned* counters,unsigned long long* trace,bool project) {
    __shared__ uint32_t allocation;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;
    const int job = blockIdx.x;
    unsigned long long* record = nullptr;
    if constexpr (Trace) {
        record = trace + 5*(p.batch*(p.seq/64)) + 5*job;
        if (threadIdx.x == 0) {
            unsigned sm;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
            record[0] = sm;
            record[1] = global_read_timer();
        }
    }
    const unsigned winners = persistent_attention<Trace,true>(p,tape,maps,job,tmem,counters,trace);
    if constexpr (Trace) if (threadIdx.x == 0) record[4] = global_read_timer();
    if (project) {
        #pragma unroll
        for (int half=0;half<2;++half) {
            if (winners & (1u << half))
                last_head_project<Trace>(p,out,physical_projection_tile(p,job,half),tmem,trace);
        }
    }
    if constexpr (Trace) if (threadIdx.x == 0) {
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        record[2] = sm;
        record[3] = global_read_timer();
    }
    release_tmem<128>(tmem);
}
}

cudaError_t configure_b200_last_head() {
    for (const auto kernel : {b200_last_head_direct<false>,b200_last_head_direct<true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_last_head_resources(cudaFuncAttributes* attr,int* blocks,bool traced) {
    const auto kernel = traced ? b200_last_head_direct<true> : b200_last_head_direct<false>;
    const auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,kernel,256,shared_bytes<true>) : rc;
}

cudaError_t launch_b200_last_head(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                 unsigned* counters,unsigned long long* trace,bool project) {
    Maps maps{};
    last_out::OutMaps out{};
    if (!counters || p.seq!=1024 || !p.mid || !p.x || !p.out_w || !p.out_b || !prepare_maps(p,tape,maps) ||
        last_out::encode(out.input,p.attn,p.batch*p.seq,last_out::rows) != CUDA_SUCCESS ||
        last_out::encode(out.weight,p.out_w,WIDTH,last_panel_cols) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    const int tiles = p.batch*(p.seq/64);
    const auto rc = cudaMemsetAsync(counters,0,tiles*sizeof(*counters),stream);
    if (rc != cudaSuccess) return rc;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(p.batch*HEADS*(p.seq/q_rows));
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = shared_bytes<true>;
    config.stream = stream;
    const auto kernel = trace ? b200_last_head_direct<true> : b200_last_head_direct<false>;
    return cudaLaunchKernelEx(&config,kernel,p,tape,maps,out,counters,trace,project);
}

#ifdef HUTTER_B200_LAST_HEAD_CONTROL
namespace {
__global__ __launch_bounds__(256,3) void b200_last_head_projection_tiles(
        H100Visit p,const __grid_constant__ last_out::OutMaps maps,bool paired) {
    __shared__ uint32_t allocation;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;
    const int tile = paired ? 2*blockIdx.x : blockIdx.x;
    last_head_project<false>(p,maps,tile,tmem,nullptr);
    if (paired) last_head_project<false>(p,maps,tile+1,tmem,nullptr);
    release_tmem<128>(tmem);
}
}

cudaError_t configure_b200_last_head_projection() {
    auto rc = cudaFuncSetAttribute(b200_last_head_projection_tiles,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   shared_bytes<true>);
    return rc == cudaSuccess ? cudaFuncSetAttribute(b200_last_head_projection_tiles,
        cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared) : rc;
}

cudaError_t b200_last_head_projection_resources(cudaFuncAttributes* attr,int* blocks) {
    const auto rc = cudaFuncGetAttributes(attr,b200_last_head_projection_tiles);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks,b200_last_head_projection_tiles,256,shared_bytes<true>) : rc;
}

cudaError_t launch_b200_last_head_projection(const H100Visit& p,cudaStream_t stream,bool paired) {
    last_out::OutMaps out{};
    if (p.batch <= 0 || p.seq != 1024 || !p.attn || !p.mid || !p.x || !p.out_w || !p.out_b ||
        last_out::encode(out.input,p.attn,p.batch*p.seq,last_out::rows) != CUDA_SUCCESS ||
        last_out::encode(out.weight,p.out_w,WIDTH,last_panel_cols) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    const int grid = (p.batch*(p.seq/last_out::rows))/(paired ? 2 : 1);
    b200_last_head_projection_tiles<<<grid,256,shared_bytes<true>,stream>>>(p,out,paired);
    return cudaGetLastError();
}
#endif
