#pragma once

#include "h100_visit_reference.cuh"

// Configure once outside graph capture for the QKV/output weights and attention buffer.
cudaError_t configure_h100_original_proj(const H100Visit&);
cudaError_t launch_h100_original_qkv(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t launch_h100_original_out(const H100Visit&, const H100VisitTape&, int depth, cudaStream_t);
cudaError_t h100_original_proj_resources(int stage, int depth, cudaFuncAttributes*);
