// Same 64-token MMA, 256 TMEM columns and TMA slots as early_refill_mlp.
// With 512 threads the two-block launch bound allows 64 registers per thread.
namespace {
constexpr int warp16_threads = 16 * 32;
template<int MinBlocks, bool Trace>
__global__ __launch_bounds__(warp16_threads, MinBlocks) void warp16_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps, B200MatmulGap* records) {
    __shared__ uint64_t published[mlp_pipe::panels * mlp_pipe::down_parts];
    if constexpr (Trace)
        mlp_pipe::loader_body<1,0,false,B200MatmulGap,1,4,14>(p,tape,maps,records+blockIdx.x,published);
    else
        mlp_pipe::loader_body<1,0,false,void,1,4,14>(p,tape,maps,nullptr,published);
}
}

cudaError_t configure_b200_warp16_mlp(bool cap64) {
    for (auto kernel : {cap64 ? warp16_mlp<2,false> : warp16_mlp<1,false>,
                        cap64 ? warp16_mlp<2,true>  : warp16_mlp<1,true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,refill_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_warp16_mlp(const H100Visit& p, const H100VisitTape& tape, bool cap64, cudaStream_t stream,
                                   B200MatmulGap* records) {
    WeightMaps maps{};
    const auto rc = mlp_pipe::loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int blocks = (p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    if (cap64) {
        if (records) warp16_mlp<2,true><<<blocks,warp16_threads,refill_bytes,stream>>>(p,tape,maps,records);
        else warp16_mlp<2,false><<<blocks,warp16_threads,refill_bytes,stream>>>(p,tape,maps,nullptr);
    } else {
        if (records) warp16_mlp<1,true><<<blocks,warp16_threads,refill_bytes,stream>>>(p,tape,maps,records);
        else warp16_mlp<1,false><<<blocks,warp16_threads,refill_bytes,stream>>>(p,tape,maps,nullptr);
    }
    return cudaGetLastError();
}

cudaError_t b200_warp16_resources(bool cap64, cudaFuncAttributes* attr, int* blocks_per_sm, int* threads, int* dynamic_bytes) {
    *threads = warp16_threads;
    *dynamic_bytes = refill_bytes;
    auto kernel = cap64 ? warp16_mlp<2,false> : warp16_mlp<1,false>;
    const auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,kernel,warp16_threads,refill_bytes) : rc;
}
