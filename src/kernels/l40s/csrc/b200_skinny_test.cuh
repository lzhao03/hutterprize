#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

cudaError_t configure_skinny_up();
cudaError_t launch_skinny_up(bool transposed, const __nv_bfloat16* x, const __nv_bfloat16* w,
                             const float* bias, __nv_bfloat16* pre, __nv_bfloat16* act,
                             int rows, cudaStream_t stream);
