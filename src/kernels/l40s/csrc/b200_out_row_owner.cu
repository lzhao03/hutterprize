#include "b200_out_row_owner.cuh"
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_prefix_route.cuh"
#endif
#include "b200_out_row_core.cuh"
#ifdef HUTTER_B200_QUEUE_GAP
#include "b200_gap_reference.cuh"
#endif

namespace out = b200_out_row;
namespace {
__global__ __launch_bounds__(out::threads,2) void out_row_owner(
        H100Visit p, const __grid_constant__ out::OutMaps maps) {
    out::run(p,maps,blockIdx.x * out::rows);
}
} // namespace

#ifdef HUTTER_B200_QUEUE_GAP
namespace {
__global__ __launch_bounds__(out::threads,2) void b200_reference_projection_timed(
        H100Visit p, const __grid_constant__ out::OutMaps maps, unsigned long long* times) {
    unsigned long long start = 0;
    if (threadIdx.x == 0) start = b200_reference_time();
    out::run(p,maps,blockIdx.x * out::rows);
    if (threadIdx.x == 0) {
        times[2 * blockIdx.x] = start;
        times[2 * blockIdx.x + 1] = b200_reference_time();
    }
}
}

cudaError_t configure_b200_gap_reference_projection() {
    const auto rc = cudaFuncSetAttribute(b200_reference_projection_timed,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,out::smem_bytes);
    return rc == cudaSuccess ? cudaFuncSetAttribute(b200_reference_projection_timed,
          cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared) : rc;
}

cudaError_t b200_gap_reference_projection(const H100Visit& p, unsigned long long* times, cudaStream_t stream) {
    out::OutMaps maps{};
    if (!times || !out::prepare_maps(p,maps)) return cudaErrorInvalidValue;
    b200_reference_projection_timed<<<p.batch*p.seq/out::rows,out::threads,out::smem_bytes,stream>>>(p,maps,times);
    return cudaGetLastError();
}
#endif

cudaError_t configure_b200_out_row_owner() {
    const auto rc = cudaFuncSetAttribute(out_row_owner,cudaFuncAttributeMaxDynamicSharedMemorySize,out::smem_bytes);
    return rc == cudaSuccess ? cudaFuncSetAttribute(out_row_owner,cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   cudaSharedmemCarveoutMaxShared) : rc;
}
cudaError_t launch_b200_out_row_owner(const H100Visit& p, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq != 1024 || !p.attn || !p.out_w || !p.out_b || !p.x || !p.mid)
        return cudaErrorInvalidValue;
    out::OutMaps maps{};
    if (!out::prepare_maps(p,maps)) return cudaErrorInvalidValue;
    out_row_owner<<<p.batch*p.seq/out::rows,out::threads,out::smem_bytes,stream>>>(p,maps);
    return cudaGetLastError();
}
cudaError_t b200_out_row_owner_resources(cudaFuncAttributes* attr, int* blocks_per_sm) {
    auto rc = cudaFuncGetAttributes(attr,out_row_owner);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,out_row_owner,out::threads,out::smem_bytes) : rc;
}

#ifdef HUTTER_B200_PREFIX_VISITS
namespace {
template<bool Trace>
__global__ __launch_bounds__(out::threads,2) void prefix_output_projection(
        H100Visit p, const __grid_constant__ out::OutMaps maps, int sequences,
        B200PrefixPart part, unsigned long long* timestamps) {
    b200_prefix::stamp<Trace>(timestamps,0);
    out::run(p,maps,b200_prefix::first_row<out::rows>(p.seq,sequences,part));
    b200_prefix::stamp<Trace>(timestamps,1);
}
} // namespace

cudaError_t configure_b200_prefix_out() {
    auto rc = b200_prefix::configure(prefix_output_projection<false>,out::smem_bytes,true);
    return rc == cudaSuccess ? b200_prefix::configure(prefix_output_projection<true>,out::smem_bytes,true) : rc;
}
cudaError_t launch_b200_prefix_out(const H100Visit& p, const H100VisitTape&, int sequences,
                                   B200PrefixPart part, cudaStream_t stream, unsigned long long* timestamps) {
    out::OutMaps maps{};
    if (!b200_prefix::valid(p,sequences) || !out::prepare_maps(p,maps)) return cudaErrorInvalidValue;
    const int grid = b200_prefix::count(p.batch*p.seq/out::rows,sequences*(b200_prefix::tokens/out::rows),part);
    if (timestamps) prefix_output_projection<true><<<grid,out::threads,out::smem_bytes,stream>>>(p,maps,sequences,part,timestamps);
    else prefix_output_projection<false><<<grid,out::threads,out::smem_bytes,stream>>>(p,maps,sequences,part,nullptr);
    return cudaGetLastError();
}
#endif
