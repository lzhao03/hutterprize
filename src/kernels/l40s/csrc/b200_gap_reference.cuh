#pragma once
#include "h100_visit_reference.cuh"

cudaError_t configure_b200_gap_reference();
cudaError_t configure_b200_gap_reference_projection();
cudaError_t b200_gap_reference_attention(const H100Visit&, const H100VisitTape&, unsigned long long*, cudaStream_t);
cudaError_t b200_gap_reference_projection(const H100Visit&, unsigned long long*, cudaStream_t);

// One record per native grid tile. The final timestamp follows warp zero's TMEM release.
__device__ __forceinline__ unsigned long long b200_reference_time() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}
