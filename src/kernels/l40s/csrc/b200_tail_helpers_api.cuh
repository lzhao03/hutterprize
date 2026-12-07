#pragma once
#include "h100_visit_reference.cuh"

cudaError_t configure_b200_tail_helpers();
// Two grids may run concurrently. The selected grid handles jobs [0,selected)
// in native long-query-first order. The other grid handles the remaining jobs.
// A split selected job uses a cluster of two CTAs. Each computes half the keys.
// Trace layout, in globaltimer ns, per logical attention job:
// owner start, owner partial ready, helper start, helper partial ready,
// owner end (including cleanup), owner merge start. Unused slots stay zero.
cudaError_t launch_b200_tail_helpers(const H100Visit&, const H100VisitTape&, int selected,
                                    bool selected_grid, bool split, unsigned long long* trace,
                                    cudaStream_t);
// The caller's device array is a permutation of all 1,024 logical jobs.
// Selected entries can be in any causal query group, including the first.
cudaError_t launch_b200_tail_helpers_list(const H100Visit&, const H100VisitTape&, int selected,
                                         bool selected_grid, bool split, const int* logical_jobs,
                                         unsigned long long* trace, cudaStream_t);
