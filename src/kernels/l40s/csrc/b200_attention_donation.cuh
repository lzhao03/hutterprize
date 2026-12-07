// Included after b200_query_lanes.cuh in b200_attention.cu.
#include "b200_attention_donation_api.cuh"

namespace {
namespace donation {
constexpr int group_sequences = 16, group_jobs = group_sequences * HEADS;
constexpr int batch_size = 2 * group_sequences, longest_jobs = batch_size * HEADS;
constexpr int threads = 256;
static_assert(HEADS == 4 && q_rows == 128);

// Spread each increment of the donation budget over different sequences.
__host__ __device__ constexpr int helper_job(int group, int slot) {
    return group * group_jobs + (slot % group_sequences) * HEADS + slot / group_sequences;
}

__host__ __device__ constexpr bool is_candidate(int job, int count) {
    const int within_group = job % group_jobs;
    return job < longest_jobs && within_group / HEADS + (within_group % HEADS) * group_sequences < count;
}

__device__ __forceinline__ unsigned long long stamp() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

template<bool Helper, bool Trace>
__global__ __launch_bounds__(threads) void run(H100Visit p, H100VisitTape tape,
        const __grid_constant__ Maps maps, int count, int group, unsigned* claims,
        unsigned long long* trace) {
    const int job = Helper ? helper_job(group, blockIdx.x) : int(blockIdx.x);
    if (Helper || is_candidate(job, count)) {
        __shared__ unsigned acquired;
        if (threadIdx.x == 0) acquired = atomicCAS(claims + job, 0u, Helper ? 2u : 1u) == 0u;
        __syncthreads();
        if (!acquired) return;
    }
    if constexpr (Trace) if (threadIdx.x == 0) trace[2 * job] = stamp();
    run_four_lanes_per_row<true,true,true,true,true>(p, tape, maps, nullptr, job);
    if constexpr (Trace) if (threadIdx.x == 0) trace[2 * job + 1] = stamp();
}
} // namespace donation
} // namespace

cudaError_t configure_b200_attention_donation() {
    for (const auto kernel : {donation::run<false,false>, donation::run<true,false>,
                              donation::run<false,true>, donation::run<true,true>}) {
        const auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<true>);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_attention_donation(const H100Visit& p, const H100VisitTape& tape,
                                          int count, int group, unsigned* claims,
                                          unsigned long long* trace, cudaStream_t stream) {
    if (p.batch != donation::batch_size || p.seq != 1024 || count < 0 || count > donation::group_jobs ||
        group < -1 || group > 1 || (count && !claims)) return cudaErrorInvalidValue;
    const bool helper = group >= 0;
    if (helper && !count) return cudaSuccess;
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = helper ? count : donation::longest_jobs * (p.seq / q_rows);
    const auto kernel = helper
        ? (trace ? donation::run<true,true> : donation::run<true,false>)
        : (trace ? donation::run<false,true> : donation::run<false,false>);
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(donation::threads);
    config.dynamicSmemBytes = shared_bytes<true>;
    config.stream = stream;
    return cudaLaunchKernelEx(&config,kernel,p,tape,maps,count,group,claims,trace);
}

cudaError_t b200_attention_donation_resources(bool helper, bool traced, int* threads,
                                             int* dynamic_shared, int* registers, int* active) {
    const auto kernel = helper
        ? (traced ? donation::run<true,true> : donation::run<true,false>)
        : (traced ? donation::run<false,true> : donation::run<false,false>);
    cudaFuncAttributes attr{};
    auto rc = cudaFuncGetAttributes(&attr, kernel);
    if (rc != cudaSuccess) return rc;
    *threads = donation::threads;
    *dynamic_shared = shared_bytes<true>;
    *registers = attr.numRegs;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(active, kernel, *threads, *dynamic_shared);
}
