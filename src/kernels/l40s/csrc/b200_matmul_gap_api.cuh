#pragma once
#include "h100_visit_reference.cuh"
#include <cstdint>

// Issuer lane clock64 readings on a single CTA. Never difference these across SMs.
struct B200MatmulGap { unsigned long long ticks[10]; };
cudaError_t configure_b200_mlp_gap();
cudaError_t configure_b200_attention_gap();
cudaError_t launch_b200_mlp_gap(const H100Visit&, const H100VisitTape&, B200MatmulGap*, cudaStream_t);
cudaError_t launch_b200_attention_gap(const H100Visit&, const H100VisitTape&, B200MatmulGap*, cudaStream_t);

#ifdef HUTTER_B200_HANDOFF_REFILL
cudaError_t configure_b200_refill_mlp();
cudaError_t launch_b200_refill_mlp(const H100Visit&, const H100VisitTape&, cudaStream_t, B200MatmulGap* = nullptr);
cudaError_t b200_refill_mlp_resources(cudaFuncAttributes*, int* blocks_per_sm, int* threads, int* dynamic_bytes);
#endif

#ifdef HUTTER_B200_MLP_HANDOFF16
cudaError_t configure_b200_handoff16_mlp();
cudaError_t launch_b200_handoff16_mlp(const H100Visit&, const H100VisitTape&, cudaStream_t, B200MatmulGap* = nullptr);
cudaError_t b200_handoff16_mlp_resources(cudaFuncAttributes*, int* blocks_per_sm, int* threads, int* dynamic_bytes);
#endif

#ifdef HUTTER_B200_MLP_WARP16
cudaError_t configure_b200_warp16_mlp(bool cap64);
cudaError_t launch_b200_warp16_mlp(const H100Visit&, const H100VisitTape&, bool cap64, cudaStream_t,
                                   B200MatmulGap* records = nullptr);
cudaError_t b200_warp16_resources(bool cap64, cudaFuncAttributes*, int* blocks_per_sm, int* threads, int* dynamic_bytes);
#endif

#ifdef HUTTER_B200_MLP_WARP_SWEEP
cudaError_t configure_b200_sweep_mlp(int threads);
cudaError_t launch_b200_sweep_mlp(const H100Visit&, const H100VisitTape&, int threads, cudaStream_t,
                                  B200MatmulGap* records = nullptr);
cudaError_t b200_sweep_resources(int threads, cudaFuncAttributes*, int* blocks_per_sm, int* block_threads, int* dynamic_bytes);
#endif
