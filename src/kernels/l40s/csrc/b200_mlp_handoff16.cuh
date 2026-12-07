namespace {
constexpr int handoff16_bytes = mlp_pipe::loader_bytes<1,0,-4>;

template<bool Trace>
__global__ __launch_bounds__(mlp_pipe::loader_threads,2) void handoff16_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps, B200MatmulGap* records) {
    // Separate one-shot readiness barriers for the two down MMAs sharing a K32 weight tile.
    __shared__ uint64_t published[mlp_pipe::panels * mlp_pipe::down_parts * 2];
    const int first = blockIdx.x * mlp_pipe::rows;
    if constexpr (Trace)
        mlp_pipe::loader_body<1,0,false,B200MatmulGap,1,4,0,true>(
            p,tape,maps,records+blockIdx.x,published,first);
    else
        mlp_pipe::loader_body<1,0,false,void,1,4,0,true>(p,tape,maps,nullptr,published,first);
}
}

cudaError_t configure_b200_handoff16_mlp() {
    for (auto kernel : {handoff16_mlp<true>, handoff16_mlp<false>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,handoff16_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_handoff16_mlp(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                      B200MatmulGap* records) {
    WeightMaps maps{};
    auto rc = mlp_pipe::loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int grid = (p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    if (records)
        handoff16_mlp<true><<<grid,mlp_pipe::loader_threads,handoff16_bytes,stream>>>(p,tape,maps,records);
    else
        handoff16_mlp<false><<<grid,mlp_pipe::loader_threads,handoff16_bytes,stream>>>(p,tape,maps,nullptr);
    return cudaGetLastError();
}

cudaError_t b200_handoff16_mlp_resources(cudaFuncAttributes* attr, int* blocks_per_sm, int* threads, int* dynamic_bytes) {
    *threads = mlp_pipe::loader_threads;
    *dynamic_bytes = handoff16_bytes;
    auto rc = cudaFuncGetAttributes(attr,handoff16_mlp<false>);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,handoff16_mlp<false>,*threads,*dynamic_bytes) : rc;
}
