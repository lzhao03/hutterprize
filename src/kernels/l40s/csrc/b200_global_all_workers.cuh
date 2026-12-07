// Included after the common global-handoff attention producer and projection helpers.
namespace {
constexpr int all_worker_bytes = b200_out_row::smem_bytes;
static_assert(all_worker_bytes >= shared_bytes<true>);

template<bool Trace>
__device__ __forceinline__ void all_worker_project(const H100Visit& p, const b200_out_row::OutMaps& out,
                                                   int tile, uint32_t tmem, unsigned long long* trace) {
    // The new consumer uses the async proxy for the TMA global input read.
    if (threadIdx.x == 256) asm volatile("fence.proxy.async.global;" ::: "memory");
    uint64_t* stamp = nullptr;
    if constexpr (Trace) stamp = reinterpret_cast<uint64_t*>(trace + 5 * tile + HEADS);
    b200_out_row::run<true,Trace>(p,out,tile * b200_out_row::rows,tmem,stamp);
}

template<bool TileReady, bool Trace>
__global__ __launch_bounds__(b200_out_row::threads,2) void b200_global_all_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out, unsigned* counters, unsigned long long* trace) {
    const int half_tiles = p.batch * (p.seq / b200_out_row::rows);
    const int head_jobs = (half_tiles / 2) * HEADS;
    const auto grid = cooperative_groups::this_grid();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= half_tiles; i += gridDim.x * blockDim.x)
        counters[i] = 0;
    // Both stages reuse a single 256-column allocation, even as scratch changes role.
    __shared__ uint32_t allocation;
    __shared__ unsigned winners;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    grid.sync();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = allocation;

    for (int job = blockIdx.x; job < head_jobs; job += gridDim.x) {
        if (threadIdx.x < 256) {
            const unsigned mask = persistent_attention<Trace,true>(p,tape,maps,job,tmem,counters,trace);
            if constexpr (TileReady) {
                if (threadIdx.x == 0) winners = mask;
            }
        }
        __syncthreads();
        if constexpr (TileReady) {
            const unsigned mask = winners;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (mask & (1u << half))
                    all_worker_project<Trace>(p,out,physical_projection_tile(p,job,half),tmem,trace);
            }
            // Every warp has consumed winners before another job can override it.
            __syncthreads();
        }
    }
    if constexpr (!TileReady) {
        grid.sync();
        for (int task = blockIdx.x; task < half_tiles; task += gridDim.x) {
            const int tile = physical_projection_tile(p,(task/2)*HEADS,task % 2);
            all_worker_project<Trace>(p,out,tile,tmem,trace);
        }
    }
    // All projection readers and all eight attention warps have already joined.
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
}

using AllWorkerKernel = decltype(&b200_global_all_workers<false,false>);
constexpr AllWorkerKernel all_worker_kernels[]{
    b200_global_all_workers<false,false>, b200_global_all_workers<true,false>,
    b200_global_all_workers<false,true>, b200_global_all_workers<true,true>,
};
} // namespace

cudaError_t configure_b200_global_all() {
    for (auto kernel : all_worker_kernels) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,all_worker_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_global_all_resources(int* workers, int* shared) {
    int device, sms;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    // TMEM has 512 columns per SM. Use the same cooperative grid for both gates
    // and their instrumented variants, even if register demand differs.
    int blocks = 2;
    for (auto kernel : all_worker_kernels) {
        int limit;
        rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&limit,kernel,b200_out_row::threads,all_worker_bytes);
        if (rc != cudaSuccess) return rc;
        if (limit < blocks) blocks = limit;
    }
    *workers = blocks * sms;
    *shared = all_worker_bytes;
    return blocks > 0 ? cudaSuccess : cudaErrorInvalidConfiguration;
}

#ifdef HUTTER_B200_GLOBAL_QUEUE
cudaError_t b200_static_independent_resources(bool trace, int* capacity_per_sm, int* grid_blocks,
                                              int* registers_per_thread) {
    const auto kernel = all_worker_kernels[trace ? 3 : 1];
    int device, sms, blocks;
    cudaFuncAttributes attr{};
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncGetAttributes(&attr,kernel);
    if (rc != cudaSuccess) return rc;
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,b200_out_row::threads,all_worker_bytes);
    if (rc != cudaSuccess) return rc;
    *capacity_per_sm = std::min(blocks,2);  // Each worker allocates 256 of 512 TMEM columns.
    *grid_blocks = sms * *capacity_per_sm;
    *registers_per_thread = attr.numRegs;
    return *capacity_per_sm ? cudaSuccess : cudaErrorInvalidConfiguration;
}
#endif

namespace {
cudaError_t launch_global_all(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                              bool tile_ready, unsigned* counters, unsigned long long* trace, int grid) {
    Maps maps{};
    b200_out_row::OutMaps out{};
    if (!counters || p.seq != 1024 || p.batch <= 0 || !p.mid || !p.out_w || !p.out_b || !p.x ||
        !prepare_maps(p,tape,maps) || !b200_out_row::prepare_maps(p,out)) return cudaErrorInvalidValue;
    if (!grid) {
        int shared;
        const auto rc = b200_global_all_resources(&grid,&shared);
        if (rc != cudaSuccess) return rc;
    }
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(b200_out_row::threads);
    config.dynamicSmemBytes = all_worker_bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    const auto kernel = all_worker_kernels[(trace ? 2 : 0) + int(tile_ready)];
    return cudaLaunchKernelEx(&config,kernel,p,tape,maps,out,counters,trace);
}
} // namespace

cudaError_t launch_b200_global_all(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                   bool tile_ready, unsigned* counters, unsigned long long* trace) {
    return launch_global_all(p,tape,stream,tile_ready,counters,trace,0);
}

#ifdef HUTTER_B200_GLOBAL_QUEUE
cudaError_t launch_b200_static_independent(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                          unsigned* counters, unsigned long long* trace) {
    int capacity, grid, registers;
    const auto rc = b200_static_independent_resources(trace != nullptr,&capacity,&grid,&registers);
    if (rc != cudaSuccess) return rc;
    return launch_global_all(p,tape,stream,true,counters,trace,grid);
}
#endif
