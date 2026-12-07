// The attention and compact Wo bodies share a 128-column TMEM allocation.
#include "b200_compact_queue_api.cuh"

namespace {
__device__ __forceinline__ unsigned compact_queue_smid() {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    return sm;
}

__device__ __forceinline__ int compact_queue_job(CompactQueuePolicy policy,unsigned* scratch,int tiles,
                                                unsigned seed) {
    const int jobs = 2*tiles, words = queue_bitmap_words(tiles);
    unsigned* bitmap = scratch + tiles;
    unsigned* next_head = bitmap + words;
    unsigned* finished_heads = next_head + 1;
    // Every producer has an admitted CTA before a consumer can wait. This
    // holds even if the ordinary grid is dispatched in an unexpected order.
    if (policy == CompactQueuePolicy::BatchGate || policy == CompactQueuePolicy::IndexedReady) {
        int ticket = 0;
        if ((threadIdx.x & 31) == 0) {
            ticket = int(atomicAdd(next_head,1u));
            if (ticket >= jobs) {
                const bool batch = policy == CompactQueuePolicy::BatchGate;
                auto* gate = batch ? finished_heads : scratch+(ticket-jobs);
                while (handoff_acquire(gate) < unsigned(batch ? jobs : HEADS)) __nanosleep(64);
            }
        }
        return __shfl_sync(0xffffffffu,ticket,0);
    }
    const int ready_tile = claim_ready_projection(bitmap,words,seed);
    if (ready_tile >= 0) return jobs + ready_tile;
    const int head = claim_queue_attention(next_head,jobs);
    if (head >= 0) return head;
    for (;;) {
        const int tile = claim_ready_projection(bitmap,words,seed);
        if (tile >= 0) return jobs + tile;
        __nanosleep(64);
    }
}

template<bool Trace>
__device__ __forceinline__ void compact_queue_project(const H100Visit& p,const last_out::OutMaps& out,
                                    int tile,int tiles,unsigned tmem,unsigned long long* trace) {
    if constexpr (Trace) if (threadIdx.x == 0) trace[5*tiles+2*tile+1] = blockIdx.x+1;
    last_head_project<Trace>(p,out,tile,tmem,trace);
}

template<bool Trace>
__global__ __launch_bounds__(256,3) void b200_compact_queue_workers_kernel(
        H100Visit p,H100VisitTape tape,const __grid_constant__ Maps maps,
        const __grid_constant__ last_out::OutMaps out,CompactQueuePolicy policy,
        unsigned* scratch,unsigned long long* trace) {
    const int tiles = p.batch*(p.seq/64), jobs = 2*tiles, words = queue_bitmap_words(tiles);
    auto* finished = scratch + tiles + words + 1;
    unsigned long long* record = nullptr;
    if constexpr (Trace) if (threadIdx.x == 0) {
        record = trace + 7*tiles + 4*jobs + 4*blockIdx.x;
        record[0] = compact_queue_smid();
        record[1] = global_read_timer();
    }
    __shared__ uint32_t allocation;
    __shared__ int assigned;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
        const int job = policy == CompactQueuePolicy::RetireEmpty ? int(blockIdx.x) :
                           compact_queue_job(policy,scratch,tiles,blockIdx.x);
        // Transfer a winning lane's acquire to lane zero, the TMA issuer.
        __syncwarp();
        if (threadIdx.x == 0) assigned = job;
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tmem = allocation;
    const int job = assigned;
    if (job < jobs) {
        unsigned long long* attention = nullptr;
        if constexpr (Trace) if (threadIdx.x == 0) {
            attention = trace + 7*tiles + 4*job;
            attention[0] = compact_queue_smid();
            attention[1] = blockIdx.x+1;
            attention[2] = global_read_timer();
        }
        run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,Trace,false,true>(
            p,tape,maps,nullptr,job,tmem,scratch,trace);
        if (threadIdx.x == 0) {
            if constexpr (Trace) attention[3] = global_read_timer();
            if (policy == CompactQueuePolicy::BatchGate || policy == CompactQueuePolicy::RetireEmpty)
                asm volatile("atom.acq_rel.gpu.global.add.u32 _, [%0], 1;" :: "l"(finished) : "memory");
        }
        if (policy == CompactQueuePolicy::RetireEmpty) {
            // Every producer drains until it observes an empty bitmap. The
            // last producer acquired all previous publications through the
            // completion chain, including publications by retired CTAs.
            unsigned seed = blockIdx.x;
            for (;;) {
                if (threadIdx.x < 32) {
                    __syncwarp();
                    const int tile = claim_ready_projection(scratch+tiles,words,seed);
                    __syncwarp();
                    if (threadIdx.x == 0) assigned = tile;
                }
                __syncthreads();
                const int tile = assigned;
                if (tile < 0) break;
                compact_queue_project<Trace>(p,out,tile,tiles,tmem,trace);
                seed += 17;
            }
        }
    } else {
        compact_queue_project<Trace>(p,out,job-jobs,tiles,tmem,trace);
    }
    release_tmem<128>(tmem);
    if constexpr (Trace) if (threadIdx.x == 0) {
        record[2] = compact_queue_smid();
        record[3] = global_read_timer();
    }
}
}

int b200_compact_queue_workers(CompactQueuePolicy policy,int tiles) {
    return (policy == CompactQueuePolicy::RetireEmpty ? 2 : 3)*tiles;
}

int b200_compact_queue_scratch_words(int tiles) { return tiles+queue_bitmap_words(tiles)+2; }

int b200_compact_queue_trace_words(CompactQueuePolicy policy,int tiles) {
    return 7*tiles + 4*(2*tiles) + 4*b200_compact_queue_workers(policy,tiles);
}

cudaError_t configure_b200_compact_queue() {
    for (auto kernel : {b200_compact_queue_workers_kernel<false>,b200_compact_queue_workers_kernel<true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_compact_queue_resources(CompactQueuePolicy,bool traced,cudaFuncAttributes* attr,int* blocks) {
    const auto kernel = traced ? b200_compact_queue_workers_kernel<true> : b200_compact_queue_workers_kernel<false>;
    const auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,kernel,256,shared_bytes<true>) : rc;
}

cudaError_t launch_b200_compact_queue(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                     CompactQueuePolicy policy,unsigned* scratch,unsigned long long* trace) {
    Maps maps{};
    last_out::OutMaps out{};
    if (!scratch || p.batch <= 0 || p.seq != 1024 || !p.attn || !p.mid || !p.x || !p.out_w || !p.out_b ||
        !prepare_maps(p,tape,maps) || last_out::encode(out.input,p.attn,p.batch*p.seq,last_out::rows) != CUDA_SUCCESS ||
        last_out::encode(out.weight,p.out_w,WIDTH,last_panel_cols) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    const int tiles = p.batch*(p.seq/64);
    const auto rc = cudaMemsetAsync(scratch,0,b200_compact_queue_scratch_words(tiles)*sizeof(*scratch),stream);
    if (rc != cudaSuccess) return rc;
    const auto kernel = trace ? b200_compact_queue_workers_kernel<true> : b200_compact_queue_workers_kernel<false>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(b200_compact_queue_workers(policy,tiles));
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = shared_bytes<true>;
    cfg.stream = stream;
    return cudaLaunchKernelEx(&cfg,kernel,p,tape,maps,out,policy,scratch,trace);
}
