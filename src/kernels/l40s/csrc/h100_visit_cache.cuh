#pragma once

#include "h100_visit_reference.cuh"

// Run QKV and attention on eight sequences at a time, then the full-width
// production output projection and MLP on the complete batch.
cudaError_t launch_h100_visit_cache(const H100Visit&, const H100VisitTape&, cudaStream_t);
