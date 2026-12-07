// Keep the three shared weight slots, but retire each K32 slice as soon as
// its two MMA instructions complete. GELU still waits for the entire up panel.
namespace {
constexpr int refill_bytes = mlp_pipe::loader_bytes<1,0,-4>;
static_assert(refill_bytes == mlp_pipe::loader_bytes<2,0,-4>,
              "The extra retirement barriers must fit in the existing shared-memory padding");

template<bool Trace>
__global__ __launch_bounds__(mlp_pipe::loader_threads,2) void early_refill_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps, B200MatmulGap* records) {
    __shared__ uint64_t published[mlp_pipe::panels*mlp_pipe::down_parts];
    const int first = blockIdx.x * mlp_pipe::rows;
    if constexpr (Trace)
        mlp_pipe::loader_body<1,0,false,B200MatmulGap,1,4>(p,tape,maps,records+blockIdx.x,published,first);
    else
        mlp_pipe::loader_body<1,0,false,void,1,4>(p,tape,maps,nullptr,published,first);
}
}

cudaError_t configure_b200_refill_mlp() {
    for (auto kernel : {early_refill_mlp<true>, early_refill_mlp<false>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,refill_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_refill_mlp(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                    B200MatmulGap* records) {
    WeightMaps maps{};
    const auto rc = mlp_pipe::loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int grid = (p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    if (records)
        early_refill_mlp<true><<<grid,mlp_pipe::loader_threads,refill_bytes,stream>>>(p,tape,maps,records);
    else
        early_refill_mlp<false><<<grid,mlp_pipe::loader_threads,refill_bytes,stream>>>(p,tape,maps,nullptr);
    return cudaGetLastError();
}

cudaError_t b200_refill_mlp_resources(cudaFuncAttributes* attr, int* blocks_per_sm, int* threads, int* dynamic_bytes) {
    *threads = mlp_pipe::loader_threads;
    *dynamic_bytes = refill_bytes;
    const auto rc = cudaFuncGetAttributes(attr,early_refill_mlp<false>);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,early_refill_mlp<false>,*threads,refill_bytes) : rc;
}
