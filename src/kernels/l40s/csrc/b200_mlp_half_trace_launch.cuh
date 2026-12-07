// Included after the production loader, outside the mlp_pipe namespace.
namespace {
namespace mlp_pipe {
template<int Mode>
__global__ __launch_bounds__(loader_threads,1) void half_traced(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps,
        B200MlpHalfTrace* out, int rotation) {
    __shared__ uint64_t published[2*panels*down_parts];
    __shared__ B200MlpHalfTrace sample;
    static_assert(panels*down_parts == 32);
    if (threadIdx.x == 0) sample = {};
    if (threadIdx.x == 0) sample.ticket = (blockIdx.x+rotation)%32;
    // Producers and the issuer first use sample after loader_body's setup barrier.
    loader_body<2,0,false,B200MlpHalfTrace,Mode>(p,tape,maps,&sample,published,blockIdx.x*128);
    // loader_body's final CTA barrier precedes the read of every recorded interval.
    if (threadIdx.x == 0) out[blockIdx.x] = sample;
}
} // namespace mlp_pipe
} // namespace

cudaError_t configure_b200_mlp_half_trace() {
    using namespace mlp_pipe;
    for (auto fn : {half_traced<5>,half_traced<6>}) {
        auto rc = cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,loader_bytes<2,0,5>);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_mlp_half_trace(const H100Visit& p, const H100VisitTape& tape,
                                       bool early, B200MlpHalfTrace* records, int rotation, cudaStream_t stream) {
    using namespace mlp_pipe;
    if (!records || rotation < 0 || rotation >= 32) return cudaErrorInvalidValue;
    WeightMaps maps{};
    const auto rc = loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int grid = (p.batch*p.seq+127)/128;
    if (early)
        half_traced<6><<<grid,loader_threads,loader_bytes<2,0,6>,stream>>>(p,tape,maps,records,rotation);
    else
        half_traced<5><<<grid,loader_threads,loader_bytes<2,0,5>,stream>>>(p,tape,maps,records,rotation);
    return cudaGetLastError();
}
