#pragma once

#include "h100_visit_reference.cuh"

// A single middle-stage launch. The caller runs the regular QKV and MLP stages.
cudaError_t launch_h100_preserved_attention_out(const H100Visit&, const H100VisitTape&, cudaStream_t);

// Full three-launch visit with the same saved activations as the four-launch reference.
cudaError_t launch_h100_visit_attention_handoff(const H100Visit&, const H100VisitTape&, cudaStream_t);
