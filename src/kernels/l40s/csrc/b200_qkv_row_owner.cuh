#pragma once

#include "h100_visit_reference.cuh"

cudaError_t configure_b200_qkv_row_owner();
cudaError_t launch_b200_qkv_row_owner(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
cudaError_t b200_qkv_row_owner_resources(cudaFuncAttributes* attr, int* blocks_per_sm);
#ifdef HUTTER_B200_ATTN_LAYOUTS
cudaError_t configure_b200_qkv_layout_tests();
cudaError_t launch_b200_qkv_layout_test(const H100Visit&, const H100VisitTape&, bool transposed, cudaStream_t);
cudaError_t launch_b200_qkv_v_layout_test(const H100Visit&, const H100VisitTape&, cudaStream_t);
#endif
#ifdef HUTTER_B200_HEAD_HANDOFF
cudaError_t configure_b200_qkv_lookahead_owner();
cudaError_t launch_b200_qkv_lookahead_owner(const H100Visit& p, const H100VisitTape& tape,
                                            bool separate_loader, cudaStream_t stream);
#endif
