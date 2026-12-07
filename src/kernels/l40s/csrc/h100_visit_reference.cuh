#pragma once

#include "h100_visit_kernels.cuh"

// Saved activations for the four forward operators used in the training graph.
// ln1/ln2: [B,T,256], pre: [B,T,1024], means/rstds: [B,T], lse: [B,4,T].
struct H100VisitTape {
    __nv_bfloat16 *ln1, *ln2, *pre;
    float *mean1, *rstd1, *mean2, *rstd2, *lse;
};

cudaError_t configure_h100_reference();
cudaError_t launch_h100_reference_qkv(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t launch_h100_reference_attention(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t launch_h100_reference_out(const H100Visit&, const H100VisitTape&, cudaStream_t);
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
cudaError_t launch_b200_out_residual_prefetch(const H100Visit&, int pairs_ahead, cudaStream_t);
#endif
cudaError_t launch_h100_reference_mlp(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t launch_h100_reference(const H100Visit&, const H100VisitTape&, cudaStream_t);
