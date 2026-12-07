#pragma once

#include "h100_visit_reference.cuh"

cudaError_t configure_h100_original_attn();
cudaError_t launch_h100_original_attn(const H100Visit&, const H100VisitTape&, int depth, cudaStream_t);
cudaError_t h100_original_attn_resources(int depth, cudaFuncAttributes*);
