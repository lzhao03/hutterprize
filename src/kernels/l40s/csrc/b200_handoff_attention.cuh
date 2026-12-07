#pragma once
#include "b200_matmul_gap_api.cuh"

cudaError_t configure_b200_handoff_attention();
cudaError_t launch_b200_handoff_attention(const H100Visit& p, const H100VisitTape& tape,
                                          cudaStream_t stream, B200MatmulGap* records = nullptr);
cudaError_t b200_handoff_attention_resources(cudaFuncAttributes* attr, int* blocks_per_sm);

#ifdef HUTTER_B200_ATTN_LAYOUTS
cudaError_t configure_b200_attention_layout_test();
cudaError_t launch_b200_attention_layout_control(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
cudaError_t launch_b200_attention_layout_test(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                             B200MatmulGap* records = nullptr);
#endif
