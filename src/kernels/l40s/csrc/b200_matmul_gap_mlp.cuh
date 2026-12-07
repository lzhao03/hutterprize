namespace {
__global__ __launch_bounds__(mlp_pipe::loader_threads,2) void b200_mlp_gap(H100Visit p,H100VisitTape tape,
                                      const __grid_constant__ WeightMaps maps, B200MatmulGap* records) {
    __shared__ uint64_t published[mlp_pipe::panels*mlp_pipe::down_parts];
    mlp_pipe::loader_body<2,0,false,B200MatmulGap,1,4>(p,tape,maps,records+blockIdx.x,published,
                                                        blockIdx.x*mlp_pipe::rows);
}
}
cudaError_t configure_b200_mlp_gap() {
    const auto rc=cudaFuncSetAttribute(b200_mlp_gap,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        mlp_pipe::loader_bytes<2,0,-4>);
    return rc == cudaSuccess ? cudaFuncSetAttribute(b200_mlp_gap,cudaFuncAttributePreferredSharedMemoryCarveout,
                                                      cudaSharedmemCarveoutMaxShared) : rc;
}
cudaError_t launch_b200_mlp_gap(const H100Visit& p,const H100VisitTape& tape,B200MatmulGap* records,
                                cudaStream_t stream) {
    WeightMaps maps{};
    const auto rc=mlp_pipe::loader_maps(p,tape,maps);
    if (rc != cudaSuccess || !records) return rc != cudaSuccess ? rc : cudaErrorInvalidValue;
    const int grid=(p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    b200_mlp_gap<<<grid,mlp_pipe::loader_threads,mlp_pipe::loader_bytes<2,0,-4>,stream>>>(p,tape,maps,records);
    return cudaGetLastError();
}
