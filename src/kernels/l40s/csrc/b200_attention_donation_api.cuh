#pragma once
#include "h100_visit_reference.cuh"

// At B32, the longest query tile has 4 heads x 32 sequences. Each of two
// 16-sequence producer groups can donate up to 64 of these jobs. Clear all
// 128 claim words once per visit: 0 = free, 1 = bulk, 2 = helper.
cudaError_t configure_b200_attention_donation();
cudaError_t launch_b200_attention_donation(const H100Visit&, const H100VisitTape&,
                                          int candidates_per_group, int helper_group,
                                          unsigned* claims, unsigned long long* trace, cudaStream_t);
// helper_group is 0 or 1 for helpers, -1 for bulk. Optional trace is
// [native logical attention block][start ns, end ns] across all 1024 jobs.
cudaError_t b200_attention_donation_resources(bool helper, bool traced, int* threads,
                                             int* dynamic_shared, int* registers, int* active);
cudaError_t launch_b200_native_qkv_donation_trace(const H100Visit&, const H100VisitTape&,
                                                 cudaStream_t, unsigned long long* records);
