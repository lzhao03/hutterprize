#pragma once

#include "h100_visit_reference.cuh"

enum class B200PrefixPart { Prefix, Remainder };

namespace b200_prefix {
constexpr int tokens = 128;

inline bool valid(const H100Visit& p, int sequences) {
    return p.batch > 0 && p.seq == 1024 && sequences > 0 && sequences <= p.batch;
}

inline int count(int all, int prefix, B200PrefixPart part) {
    return part == B200PrefixPart::Prefix ? prefix : all-prefix;
}

// Row-local kernels use sequence-major tiles. Cut the first 128 rows from
// each selected sequence; the remainder retains its original relative order.
template<int Rows>
__device__ __forceinline__ int first_row(int seq, int sequences, B200PrefixPart part) {
    static_assert(tokens % Rows == 0);
    const int tile = blockIdx.x, width = seq/Rows, head = tokens/Rows;
    if (part == B200PrefixPart::Prefix) return (tile/head*width + tile%head)*Rows;
    const int skipped = tile < sequences*(width-head) ? tile/(width-head)+1 : sequences;
    return (tile + skipped*head)*Rows;
}

template<class Kernel>
inline cudaError_t configure(Kernel kernel, int shared_bytes, bool max_carveout) {
    auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
    if (rc == cudaSuccess && max_carveout)
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
    return rc;
}

template<bool Trace>
__device__ __forceinline__ void stamp(unsigned long long* out, int side) {
    if constexpr (Trace) {
        if (threadIdx.x == 0) {
            unsigned long long time;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time) :: "memory");
            out[2*blockIdx.x+side] = time;
        }
    }
}
} // namespace b200_prefix

// Optional trace has one [entry ns, exit ns] pair per physical block.
cudaError_t launch_b200_prefix_qkv(const H100Visit&, const H100VisitTape&, int, B200PrefixPart,
                                   cudaStream_t, unsigned long long* = nullptr);
cudaError_t launch_b200_prefix_attention(const H100Visit&, const H100VisitTape&, int, B200PrefixPart,
                                         cudaStream_t, unsigned long long* = nullptr);
cudaError_t launch_b200_prefix_out(const H100Visit&, const H100VisitTape&, int, B200PrefixPart,
                                   cudaStream_t, unsigned long long* = nullptr);
cudaError_t launch_b200_prefix_mlp(const H100Visit&, const H100VisitTape&, int, B200PrefixPart,
                                   cudaStream_t, unsigned long long* = nullptr);

cudaError_t configure_b200_prefix_qkv();
cudaError_t configure_b200_prefix_attention();
cudaError_t configure_b200_prefix_out();
cudaError_t configure_b200_prefix_mlp();

inline cudaError_t configure_b200_prefix_routes() {
    auto rc = configure_b200_prefix_qkv();
    if (rc == cudaSuccess) rc = configure_b200_prefix_attention();
    if (rc == cudaSuccess) rc = configure_b200_prefix_out();
    return rc == cudaSuccess ? configure_b200_prefix_mlp() : rc;
}
