#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// One ordinary forward visit. Inputs and outputs use [batch, sequence, width].
// Weight matrices are row-major [output, input]. Rotary tables use [sequence, 32].
struct H100Visit {
    int batch, seq;
    const float *x, *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    const __nv_bfloat16 *qkv_w, *out_w, *up_w, *down_w;
    const float *qkv_b, *out_b, *up_b, *down_b, *rope_cos, *rope_sin;
    __nv_bfloat16 *q, *k, *v, *attn;
    float *mid, *y;
};

cudaError_t configure_h100_visit();
cudaError_t launch_h100_visit(const H100Visit& args, bool fused, cudaStream_t stream);

// Construct once per set of weight addresses, outside CUDA graph capture.
struct alignas(64) H100VisitWeightMaps {
    CUtensorMap qkv, out, up, down;
};
cudaError_t prepare_h100_visit_weight_maps(const H100Visit& args, H100VisitWeightMaps& maps);
cudaError_t launch_h100_visit_hopper(const H100Visit& args, const H100VisitWeightMaps& maps,
                                     cudaStream_t stream);
