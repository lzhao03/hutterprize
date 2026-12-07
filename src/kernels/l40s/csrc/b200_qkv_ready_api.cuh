#pragma once
#include "h100_visit_reference.cuh"

// Caller clears this workspace in the same stream before every invocation.
int b200_qkv_ready_scratch_words(int batch);
cudaError_t configure_b200_qkv_ready();
cudaError_t b200_qkv_ready_resources(bool traced, int* grid, int* threads, int* smem,
                                     int* registers, int* occupancy);
// Optional trace is two globaltimer stamps per job, QKV physical tile IDs first,
// then the native causal attention logical block IDs.
cudaError_t launch_b200_qkv_ready(const H100Visit&, const H100VisitTape&, unsigned* scratch,
                                  unsigned long long* trace, cudaStream_t stream);
