// Compiled in the rolling MLP translation unit so the traced CTA uses its exact operations.
cudaError_t configure_b200_mlp_trace() {
    using namespace mlp_pipe;
    auto status = cudaFuncSetAttribute(traced_rolling,cudaFuncAttributeMaxDynamicSharedMemorySize,loader_bytes<2,0>);
    if (status != cudaSuccess) return status;
    return cudaFuncSetAttribute(traced_rolling,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
}

cudaError_t launch_b200_mlp_trace(const H100Visit& p, const H100VisitTape& tape, B200MlpIssuerTrace* trace,
                                  int sample_block, cudaStream_t stream) {
    using namespace mlp_pipe;
    WeightMaps maps{};
    const auto status = loader_maps(p,tape,maps);
    if (status != cudaSuccess) return status;
    const int blocks = (p.batch*p.seq+rows-1)/rows;
    if (!trace || sample_block < 0 || sample_block >= blocks) return cudaErrorInvalidValue;
    traced_rolling<<<blocks,loader_threads,loader_bytes<2,0>,stream>>>(p,tape,maps,trace,sample_block);
    return cudaGetLastError();
}
