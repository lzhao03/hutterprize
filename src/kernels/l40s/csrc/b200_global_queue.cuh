// Included after the persistent attention and 64x256 output-projection helpers.
namespace {
__host__ __device__ constexpr int queue_bitmap_words(int tiles) { return (tiles+31)/32; }

template<bool Trace>
__device__ __forceinline__ void publish_queue_tile(unsigned* counters, int tiles, int tile,
                                                   unsigned long long* trace) {
    // The fourth head acquired all three earlier releases on the tile counter.
    if constexpr (Trace) trace[5*tiles + 2*tile] = blockIdx.x+1;
    const unsigned bit = 1u << (tile & 31);
    asm volatile("atom.acq_rel.gpu.global.or.b32 _, [%0], %1;" ::
                 "l"(counters + tiles + tile/32), "r"(bit) : "memory");
}

__device__ __forceinline__ unsigned queue_load(const unsigned* ptr) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ unsigned rotated_first_bit(unsigned mask, unsigned start) {
    const unsigned rotated = __funnelshift_r(mask,mask,start);
    return (unsigned(__ffs(rotated)-1) + start) & 31u;
}

// One scheduler warp per CTA searches up to 32 words concurrently. A bit is
// inserted and cleared once, so a failed clear can never claim a stale tile.
__device__ __forceinline__ int claim_ready_projection(unsigned* bitmap, int words, unsigned seed) {
    const int lane = threadIdx.x & 31;
    for (int base = 0; base < words; base += 32) {
        const int word = base+lane;
        unsigned bits = word < words ? queue_load(bitmap+word) : 0;
        unsigned candidates = __ballot_sync(0xffffffffu,bits != 0);
        while (candidates) {
            const unsigned chooser = rotated_first_bit(candidates,seed % unsigned(min(32,words-base)));
            int tile = -1;
            if (unsigned(lane) == chooser) {
                const unsigned bit = rotated_first_bit(bits,(seed >> 3) + seed);
                const unsigned flag = 1u << bit;
                unsigned old;
                asm volatile("atom.acq_rel.gpu.global.and.b32 %0, [%1], %2;"
                             : "=r"(old) : "l"(bitmap+word),"r"(~flag) : "memory");
                if (old & flag) tile = 32*word + bit;
                bits = old & ~flag;
            }
            tile = __shfl_sync(0xffffffffu,tile,chooser);
            if (tile >= 0) return tile;
            candidates = __ballot_sync(0xffffffffu,bits != 0);
        }
    }
    return -1;
}

__device__ __forceinline__ int claim_queue_attention(unsigned* next, int jobs) {
    int job = -1;
    if ((threadIdx.x & 31) == 0 && queue_load(next) < unsigned(jobs)) {
        const unsigned candidate = atomicAdd(next,1u);
        if (candidate < unsigned(jobs)) job = int(candidate);
    }
    return __shfl_sync(0xffffffffu,job,0);
}

// Nonnegative task IDs are attention jobs followed by projection tiles.
// Only after all tiles have been claimed can a worker permanently retire.
__device__ __forceinline__ int next_queue_task(unsigned* counters, int tiles, bool prefer_attention,
                                                unsigned seed) {
    const int jobs = 2*tiles, words = queue_bitmap_words(tiles);
    unsigned* bitmap = counters + tiles;
    unsigned* next = bitmap + words;
    unsigned* claimed = next + 1;
    for (;;) {
        if (prefer_attention) {
            const int a = claim_queue_attention(next,jobs);
            if (a >= 0) return a;
        }
        const int tile = claim_ready_projection(bitmap,words,seed);
        if (tile >= 0) {
            if ((threadIdx.x & 31) == 0) atomicAdd(claimed,1u);
            return jobs+tile;
        }
        if (!prefer_attention) {
            const int a = claim_queue_attention(next,jobs);
            if (a >= 0) return a;
        }
        unsigned total = 0;
        if ((threadIdx.x & 31) == 0) total = queue_load(claimed);
        if (__shfl_sync(0xffffffffu,total,0) == unsigned(tiles)) return -1;
        __nanosleep(128);
    }
}

template<bool Trace>
__global__ __launch_bounds__(b200_out_row::threads,2) void b200_queue_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out, bool alternate, unsigned* counters,
        unsigned long long* trace) {
    const int tiles = p.batch*(p.seq/64), jobs = 2*tiles;
    const int next_job_word = tiles + queue_bitmap_words(tiles);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < next_job_word+2; i += gridDim.x*blockDim.x)
        counters[i] = i == next_job_word ? min(int(gridDim.x),jobs) : 0;
    __shared__ uint32_t allocation;
    __shared__ int assigned;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    cooperative_groups::this_grid().sync();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;
    unsigned seed = blockIdx.x;
    // The first wave only has attention work. Assign it without atomic contention.
    int task = int(blockIdx.x) < jobs ? int(blockIdx.x) : -1;
    for (;;) {
        if (task >= jobs) {
            const int tile = task-jobs;
            if constexpr (Trace) if (threadIdx.x == 256) trace[5*tiles + 2*tile + 1] = blockIdx.x+1;
            all_worker_project<Trace>(p,out,tile,tmem,trace);
        } else if (task >= 0 && threadIdx.x < 256) {
            run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,Trace,false,true>(
                p,tape,maps,nullptr,task,tmem,counters,trace);
        }
        __syncthreads();
        if (threadIdx.x >= 256) {
            // Lane 256 also issues projection TMA. The warp synchronizes a
            // successful acquire from whichever lane cleared the ready bit.
            const int next = next_queue_task(counters,tiles,alternate && task >= jobs,seed);
            __syncwarp();
            if (threadIdx.x == 256) assigned = next;
            seed += 17;
        }
        __syncthreads();
        task = assigned;
        if (task < 0) break;
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
}
} // namespace

int b200_global_queue_scratch_words(int tiles) { return tiles + queue_bitmap_words(tiles) + 2; }

cudaError_t configure_b200_global_queue() {
    const decltype(&b200_queue_workers<false>) kernels[]{b200_queue_workers<false>,b200_queue_workers<true>};
    for (auto kernel : kernels) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,all_worker_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_global_queue_resources(int policy, bool trace, int* grid, int* blocks_per_sm,
                                       cudaFuncAttributes* attr) {
    if (policy < 0 || policy > 1) return cudaErrorInvalidValue;
    const auto kernel = trace ? b200_queue_workers<true> : b200_queue_workers<false>;
    int device, sms, capacity;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncGetAttributes(attr,kernel);
    if (rc != cudaSuccess) return rc;
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity,kernel,b200_out_row::threads,all_worker_bytes);
    if (rc != cudaSuccess) return rc;
    *blocks_per_sm = std::min(capacity,2);  // Each worker holds 256 of the SM's 512 TMEM columns.
    *grid = *blocks_per_sm * sms;
    return *grid ? cudaSuccess : cudaErrorInvalidConfiguration;
}

cudaError_t launch_b200_global_queue(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                    int policy, unsigned* scratch, unsigned long long* trace) {
    Maps maps{};
    b200_out_row::OutMaps out{};
    if (!scratch || p.batch <= 0 || p.seq != 1024 || !p.mid || !p.x || !p.out_w || !p.out_b ||
        !prepare_maps(p,tape,maps) || !b200_out_row::prepare_maps(p,out)) return cudaErrorInvalidValue;
    int grid, blocks_per_sm;
    cudaFuncAttributes resources{};
    auto rc = b200_global_queue_resources(policy,trace != nullptr,&grid,&blocks_per_sm,&resources);
    if (rc != cudaSuccess) return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(b200_out_row::threads);
    cfg.dynamicSmemBytes = all_worker_bytes;
    cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg,trace ? b200_queue_workers<true> : b200_queue_workers<false>,
                              p,tape,maps,out,policy == 1,scratch,trace);
}

#ifdef HUTTER_B200_QUEUE_RESIDENCY
namespace {
#include "b200_residency_probe.cuh"

// Ordinary grids may dispatch in waves. Starting the attention counter at zero
// makes every job claimable even when some requested CTAs have not been admitted.
// Cooperative tracing retains the original block-index first wave.
template<bool Cooperative, bool Trace>
__global__ __launch_bounds__(b200_out_row::threads,2) void b200_queue_grid_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out, unsigned* counters, unsigned long long* trace) {
    const int tiles = p.batch * (p.seq / 64), jobs = 2 * tiles;
    const int next_job_word = tiles + queue_bitmap_words(tiles);
    if constexpr (Cooperative) {
        for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < next_job_word+2; i += gridDim.x*blockDim.x)
            counters[i] = i == next_job_word ? min(int(gridDim.x),jobs) : 0;
    }
    __shared__ uint32_t allocation;
    __shared__ int assigned;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    if constexpr (Cooperative) cooperative_groups::this_grid().sync();
    else __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;
    if constexpr (Trace) if (threadIdx.x == 0) b200_trace_resident(trace,tiles,true);

    unsigned seed = blockIdx.x;
    int task = int(blockIdx.x) < jobs ? int(blockIdx.x) : -1;
    if constexpr (!Cooperative) {
        if (threadIdx.x >= 256) {
            const int first = next_queue_task(counters,tiles,true,seed);
            __syncwarp();
            if (threadIdx.x == 256) assigned = first;
        }
        __syncthreads();
        task = assigned;
    }
    for (;;) {
        if (task >= jobs) {
            const int tile = task-jobs;
            if constexpr (Trace) if (threadIdx.x == 256) trace[5*tiles + 2*tile + 1] = blockIdx.x+1;
            all_worker_project<Trace>(p,out,tile,tmem,trace);
        } else if (task >= 0 && threadIdx.x < 256) {
            run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,Trace,false,true>(
                p,tape,maps,nullptr,task,tmem,counters,trace);
        }
        __syncthreads();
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
    if constexpr (Trace) if (threadIdx.x == 0) b200_trace_resident(trace,tiles,false);
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
}
} // namespace

cudaError_t configure_b200_queue_residency() {
    const decltype(&b200_queue_grid_workers<false,false>) kernels[]{
        b200_queue_grid_workers<false,false>, b200_queue_grid_workers<false,true>, b200_queue_grid_workers<true,true>};
    for (auto kernel : kernels) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,all_worker_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_queue_residency_resources(bool cooperative,int* blocks_per_sm,cudaFuncAttributes* attr) {
    const void* kernel = cooperative ? (const void*)b200_queue_workers<false> :
                                       (const void*)b200_queue_grid_workers<false,false>;
    auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,kernel,b200_out_row::threads,all_worker_bytes) : rc;
}

cudaError_t b200_queue_dynamic_smem_budget(size_t* one_block, size_t* two_blocks, int* per_sm, int* reserved_per_block) {
    int device = 0;
    auto rc = cudaGetDevice(&device);
    if (rc == cudaSuccess) rc = cudaDeviceGetAttribute(per_sm,cudaDevAttrMaxSharedMemoryPerMultiprocessor,device);
    if (rc == cudaSuccess) rc = cudaDeviceGetAttribute(reserved_per_block,cudaDevAttrReservedSharedMemoryPerBlock,device);
    if (rc == cudaSuccess) rc = cudaOccupancyAvailableDynamicSMemPerBlock(
        one_block,b200_queue_workers<false>,1,b200_out_row::threads);
    if (rc == cudaSuccess) rc = cudaOccupancyAvailableDynamicSMemPerBlock(
        two_blocks,b200_queue_workers<false>,2,b200_out_row::threads);
    return rc;
}

cudaError_t launch_b200_queue_residency(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                        int blocks,bool cooperative,unsigned* scratch,unsigned long long* trace) {
    Maps maps{};
    b200_out_row::OutMaps out{};
    if (blocks <= 0 || !scratch || p.batch <= 0 || p.seq != 1024 || !p.mid || !p.x || !p.out_w || !p.out_b ||
        !prepare_maps(p,tape,maps) || !b200_out_row::prepare_maps(p,out)) return cudaErrorInvalidValue;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks); cfg.blockDim = dim3(b200_out_row::threads);
    cfg.dynamicSmemBytes = all_worker_bytes; cfg.stream = stream;
    cudaLaunchAttribute attr{};
    if (cooperative) {
        attr.id = cudaLaunchAttributeCooperative;
        attr.val.cooperative = 1;
        cfg.attrs = &attr; cfg.numAttrs = 1;
        if (!trace)
            return cudaLaunchKernelEx(&cfg,b200_queue_workers<false>,p,tape,maps,out,true,scratch,trace);
        return cudaLaunchKernelEx(&cfg,b200_queue_grid_workers<true,true>,p,tape,maps,out,scratch,trace);
    }
    const size_t bytes = b200_global_queue_scratch_words(p.batch*(p.seq/64)) * sizeof(unsigned);
    auto rc = cudaMemsetAsync(scratch,0,bytes,stream);
    if (rc != cudaSuccess) return rc;
    return cudaLaunchKernelEx(&cfg,trace ? b200_queue_grid_workers<false,true> : b200_queue_grid_workers<false,false>,
                              p,tape,maps,out,scratch,trace);
}
#ifdef HUTTER_B200_QUEUE_GAP
#include "b200_queue_gap.cuh"
#endif
#endif
