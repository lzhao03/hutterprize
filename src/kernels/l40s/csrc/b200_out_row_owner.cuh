#pragma once
#include "h100_visit_reference.cuh"

cudaError_t configure_b200_out_row_owner();
cudaError_t launch_b200_out_row_owner(const H100Visit& p, cudaStream_t stream);
cudaError_t b200_out_row_owner_resources(cudaFuncAttributes* attributes, int* blocks_per_sm);
