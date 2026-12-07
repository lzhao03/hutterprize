// Included at file scope by the B200 attention translation unit.
namespace {
__device__ __forceinline__ unsigned long long global_read_timer() {
    unsigned long long stamp;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp) :: "memory");
    return stamp;
}

__device__ __forceinline__ int physical_projection_tile(const H100Visit& p, int job, int half) {
    const int batch = job / HEADS % p.batch;
    const int query_group = p.seq/q_rows - 1 - job/(HEADS*p.batch);
    return batch*(p.seq/64) + 2*query_group + half;
}

template<bool Trace, bool Claim>
__device__ __forceinline__ unsigned persistent_attention(const H100Visit& p, const H100VisitTape& t,
                                                        const Maps& maps, int job, unsigned tmem,
                                                        unsigned* counters, unsigned long long* trace) {
    return run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,Trace,Claim>(
        p,t,maps,nullptr,job,tmem,counters,trace);
}

__device__ __forceinline__ unsigned handoff_acquire(unsigned* address) {
    unsigned observed;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(observed) : "l"(address) : "memory");
    return observed;
}

// Both gate policies use one binary, the same resident grid and the same
// per-tile readiness publications. Only the consumer's batch gate differs.
template<bool Trace>
__global__ __launch_bounds__(288,2) void b200_global_workers(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        const __grid_constant__ b200_out_row::OutMaps out_maps,
        bool tile_ready, unsigned* counters, unsigned long long* trace) {
    const int tiles = p.batch * p.seq / 64, groups = gridDim.x / 3;
    const int group = blockIdx.x / 3, role = blockIdx.x % 3;
    __shared__ unsigned tmem_base;
    __shared__ int next;
    const unsigned columns = role < 2 ? 128u : 256u;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&tmem_base)), "r"(columns) : "memory");
    }
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i <= tiles; i += gridDim.x*blockDim.x)
        counters[i] = 0;
    cooperative_groups::this_grid().sync();
    const unsigned tmem = tmem_base;
    if (role < 2) {
        if (threadIdx.x < 256) {
            for (int job = 2*group+role; job < 2*tiles; job += 2*groups)
                persistent_attention<Trace,false>(p,tape,maps,job,tmem,counters,trace);
            if (threadIdx.x == 0)
                asm volatile("atom.acq_rel.gpu.global.add.u32 _, [%0], 1;" :: "l"(counters+tiles) : "memory");
        }
    } else {
        // Each consumer owns disjoint tile IDs. Scan past unfinished tiles so
        // a slow head cannot block a different ready tile assigned to this CTA.
        if (threadIdx.x == 256 && !tile_ready)
            while (handoff_acquire(counters + tiles) != unsigned(2*groups)) __nanosleep(64);
        for (int consumed = group; consumed < tiles; consumed += groups) {
            if (threadIdx.x == 256) {
                int choice = -1;
                while (choice < 0) {
                    for (int ordinal = group; ordinal < tiles; ordinal += groups) {
                        const int tile = physical_projection_tile(p,4*(ordinal/2),ordinal%2);
                        if (handoff_acquire(counters + tile) == HEADS) {
                            choice = tile;
                            break;
                        }
                    }
                    if (choice < 0) __nanosleep(64);
                }
                // This CTA is the sole consumer. A fifth value marks the tile
                // consumed after acquiring all four producers' atomic chain.
                asm volatile("st.relaxed.gpu.global.u32 [%0], 5; fence.proxy.async.global;"
                             :: "l"(counters + choice) : "memory");
                next = choice;
            }
            __syncthreads();
            const int tile = next;
            auto* stamp = Trace ? reinterpret_cast<uint64_t*>(trace + 5*tile + 4) : nullptr;
            b200_out_row::run<true,Trace>(p,out_maps,64*tile,tmem,stamp);
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "r"(columns) : "memory");
}
} // namespace

cudaError_t configure_b200_global_handoff() {
    const decltype(&b200_global_workers<false>) kernels[]{b200_global_workers<false>,b200_global_workers<true>};
    for (auto kernel : kernels) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,b200_out_row::smem_bytes);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_global_handoff_resources(int* producers, int* consumers, int* shared_bytes) {
    int device = 0, sms = 0, resident = 2;  // 512 TMEM columns / worst-case 256 per CTA.
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    const decltype(&b200_global_workers<false>) kernels[]{b200_global_workers<false>,b200_global_workers<true>};
    for (auto kernel : kernels) {
        int capacity = 0;
        rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capacity,kernel,288,b200_out_row::smem_bytes);
        if (rc != cudaSuccess) return rc;
        resident = std::min(resident,capacity);
    }
    *consumers = resident * sms / 3;
    *producers = 2 * *consumers;
    *shared_bytes = b200_out_row::smem_bytes;
    return *consumers ? cudaSuccess : cudaErrorInvalidConfiguration;
}

cudaError_t launch_b200_global_handoff(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                       bool tile_ready,unsigned* counters,unsigned long long* trace) {
    Maps maps{};
    b200_out_row::OutMaps out_maps{};
    if (p.seq != 1024 || !p.x || !p.out_b || !p.mid || !p.out_w || !counters ||
        !prepare_maps(p,tape,maps) || !b200_out_row::prepare_maps(p,out_maps)) return cudaErrorInvalidValue;
    int producers, consumers, bytes;
    const auto rc = b200_global_handoff_resources(&producers,&consumers,&bytes);
    if (rc != cudaSuccess) return rc;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(producers+consumers); cfg.blockDim = dim3(288); cfg.dynamicSmemBytes = bytes;
    cfg.stream = stream; cfg.attrs = &attr; cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg,trace ? b200_global_workers<true> : b200_global_workers<false>,
                              p,tape,maps,out_maps,tile_ready,counters,trace);
}
