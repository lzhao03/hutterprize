// Diagnostics for the ordinary persistent queue. The uninstrumented timing kernel
// is a separate entry point. No new CTA join is needed to collect the timeline.
namespace {
__global__ __launch_bounds__(b200_out_row::threads,2) void b200_queue_gap_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out, unsigned* counters,
        unsigned long long* task_trace, unsigned long long* worker_trace,
        unsigned long long* readiness_trace) {
    const int tiles = p.batch * (p.seq / 64), jobs = 2*tiles;
    auto* worker = worker_trace + 6*blockIdx.x;
    if (threadIdx.x == 0) {
        const auto entry = global_read_timer();
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        worker[0] = entry;
        worker[5] = sm;
    }
    __shared__ uint32_t allocation;
    __shared__ int assigned;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;

    unsigned seed = blockIdx.x;
    unsigned long long dispatch_start = 0;
    if (threadIdx.x == 0) worker[1] = dispatch_start = global_read_timer();
    if (threadIdx.x >= 256) {
        const int first = next_queue_task(counters,tiles,true,seed);
        __syncwarp();
        if (threadIdx.x == 256) assigned = first;
    }
    __syncthreads();
    int task = assigned;
    for (;;) {
        if (task >= 0 && threadIdx.x == 0) {
            auto* record = task_trace + 4*task;
            record[0] = dispatch_start;
            record[3] = blockIdx.x;
            record[1] = global_read_timer();
        }
        if (task >= jobs) {
            const int tile = task-jobs;
            if (threadIdx.x == 256) readiness_trace[5*tiles + 2*tile + 1] = blockIdx.x+1;
            all_worker_project<true>(p,out,tile,tmem,readiness_trace);
        } else if (task >= 0 && threadIdx.x < 256) {
            run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,true,false,true>(
                p,tape,maps,nullptr,task,tmem,counters,readiness_trace);
        }
        __syncthreads();
        // Same compute lane for every boundary, including after the post-body
        // join. Lane 256 alone would finish "attention" before the math warps.
        if (threadIdx.x == 0 && task >= 0) {
            dispatch_start = global_read_timer();
            task_trace[4*task + 2] = dispatch_start;
        }
        if (threadIdx.x >= 256) {
            const int next = next_queue_task(counters,tiles,task >= jobs,seed);
            __syncwarp();
            if (threadIdx.x == 256) assigned = next;
            seed += 17;
        }
        __syncthreads();
        task = assigned;
        if (task < 0) break;
    }
    if (threadIdx.x == 0) {
        worker[3] = global_read_timer();
        worker[2] = dispatch_start;
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
    if (threadIdx.x == 0) worker[4] = global_read_timer();
}

// Controls keep both bodies in one binary and allocate the mixed worker's
// shared memory/TMEM. Demand for a single job type removes dependency polling.
__global__ __launch_bounds__(b200_out_row::threads,2) void b200_queue_gap_stage_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out, unsigned* counters, bool projection) {
    const int tiles = p.batch*(p.seq/64);
    const int tasks = projection ? tiles : 2*tiles;
    unsigned* next = counters + tiles + queue_bitmap_words(tiles);
    __shared__ uint32_t allocation;
    __shared__ int assigned;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;
    for (;;) {
        if (threadIdx.x >= 256) {
            const int task = claim_queue_attention(next,tasks);
            __syncwarp();
            if (threadIdx.x == 256) assigned = task;
        }
        __syncthreads();
        const int task = assigned;
        if (task < 0) break;
        if (projection) {
            all_worker_project<false>(p,out,task,tmem,nullptr);
        } else if (threadIdx.x < 256) {
            run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,false,false,true>(
                p,tape,maps,nullptr,task,tmem,counters,nullptr);
        }
        __syncthreads();
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
}

cudaError_t b200_gap_prepare(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                             int blocks,unsigned* scratch,Maps& maps,b200_out_row::OutMaps& out,
                             cudaLaunchConfig_t& cfg) {
    if (blocks <= 0 || !scratch || p.batch <= 0 || p.seq != 1024 || !p.mid || !p.x || !p.out_w || !p.out_b ||
        !prepare_maps(p,tape,maps) || !b200_out_row::prepare_maps(p,out)) return cudaErrorInvalidValue;
    cfg.gridDim = dim3(blocks);
    cfg.blockDim = dim3(b200_out_row::threads);
    cfg.dynamicSmemBytes = all_worker_bytes;
    cfg.stream = stream;
    return cudaMemsetAsync(scratch,0,b200_global_queue_scratch_words(p.batch*(p.seq/64))*sizeof(unsigned),stream);
}
} // namespace

cudaError_t configure_b200_queue_gap() {
    const void* kernels[] = {(const void*)b200_queue_gap_workers,(const void*)b200_queue_gap_stage_workers};
    for (auto kernel : kernels) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,all_worker_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_queue_gap_resources(int* blocks_per_sm,cudaFuncAttributes* attr) {
    auto rc = cudaFuncGetAttributes(attr,b200_queue_gap_workers);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,b200_queue_gap_workers,b200_out_row::threads,all_worker_bytes) : rc;
}

cudaError_t launch_b200_queue_gap(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                  int blocks,unsigned* scratch,unsigned long long* task_trace,
                                  unsigned long long* worker_trace,unsigned long long* readiness_trace) {
    if (!task_trace || !worker_trace || !readiness_trace) return cudaErrorInvalidValue;
    Maps maps{};
    b200_out_row::OutMaps out{};
    cudaLaunchConfig_t cfg{};
    auto rc = b200_gap_prepare(p,tape,stream,blocks,scratch,maps,out,cfg);
    return rc == cudaSuccess ? cudaLaunchKernelEx(&cfg,b200_queue_gap_workers,p,tape,maps,out,scratch,
                                                  task_trace,worker_trace,readiness_trace) : rc;
}

cudaError_t launch_b200_queue_gap_stage(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                        int blocks,unsigned* scratch,bool projection) {
    Maps maps{};
    b200_out_row::OutMaps out{};
    cudaLaunchConfig_t cfg{};
    auto rc = b200_gap_prepare(p,tape,stream,blocks,scratch,maps,out,cfg);
    return rc == cudaSuccess ? cudaLaunchKernelEx(&cfg,b200_queue_gap_stage_workers,p,tape,maps,out,scratch,projection) : rc;
}
