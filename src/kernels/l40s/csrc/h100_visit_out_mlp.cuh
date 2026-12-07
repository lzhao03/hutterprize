#pragma once
#include "h100_visit_reference.cuh"

cudaError_t configure_h100_preserved_out_mlp();
cudaError_t launch_h100_preserved_out_mlp(const H100Visit&, const H100VisitTape&, cudaStream_t);
