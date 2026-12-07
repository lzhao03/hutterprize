// Keep one warp for MMA issue and one for TMA. The two-block launch bound lets
// ptxas choose a register count appropriate to each block size on SM100.
namespace {
template<int Threads, bool Trace>
__global__ __launch_bounds__(Threads,2) void sweep_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps, B200MatmulGap* records) {
    constexpr int worker_warps = Threads/32-2;
    __shared__ uint64_t published[mlp_pipe::panels*mlp_pipe::down_parts];
    if constexpr (Trace)
        mlp_pipe::loader_body<1,0,false,B200MatmulGap,1,4,worker_warps>(p,tape,maps,records+blockIdx.x,published);
    else
        mlp_pipe::loader_body<1,0,false,void,1,4,worker_warps>(p,tape,maps,nullptr,published);
}

template<class F>
cudaError_t with_sweep_threads(int threads, F f) {
    switch (threads) {
        case 192: return f(std::integral_constant<int,192>{});
        case 224: return f(std::integral_constant<int,224>{});
        case 256: return f(std::integral_constant<int,256>{});
        case 288: return f(std::integral_constant<int,288>{});
        case 320: return f(std::integral_constant<int,320>{});
        case 384: return f(std::integral_constant<int,384>{});
        default: return cudaErrorInvalidValue;
    }
}
}

cudaError_t configure_b200_sweep_mlp(int threads) {
    return with_sweep_threads(threads,[](auto size) {
        constexpr int n = decltype(size)::value;
        for (auto kernel : {sweep_mlp<n,false>, sweep_mlp<n,true>}) {
            auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,refill_bytes);
            if (rc != cudaSuccess) return rc;
            rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
            if (rc != cudaSuccess) return rc;
        }
        return cudaSuccess;
    });
}

cudaError_t launch_b200_sweep_mlp(const H100Visit& p, const H100VisitTape& tape, int threads, cudaStream_t stream,
                                  B200MatmulGap* records) {
    WeightMaps maps{};
    const auto rc = mlp_pipe::loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int blocks = (p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    return with_sweep_threads(threads,[&](auto size) {
        constexpr int n = decltype(size)::value;
        if (records) sweep_mlp<n,true><<<blocks,n,refill_bytes,stream>>>(p,tape,maps,records);
        else sweep_mlp<n,false><<<blocks,n,refill_bytes,stream>>>(p,tape,maps,nullptr);
        return cudaGetLastError();
    });
}

cudaError_t b200_sweep_resources(int threads, cudaFuncAttributes* attr, int* blocks_per_sm, int* block_threads,
                                 int* dynamic_bytes) {
    *block_threads = threads;
    *dynamic_bytes = refill_bytes;
    return with_sweep_threads(threads,[&](auto size) {
        auto kernel = sweep_mlp<decltype(size)::value,false>;
        const auto rc = cudaFuncGetAttributes(attr,kernel);
        return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            blocks_per_sm,kernel,threads,refill_bytes) : rc;
    });
}
