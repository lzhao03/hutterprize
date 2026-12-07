#include "h100_visit_cache.cuh"
#include "megakernel_types.h"

#include <algorithm>
#include <cstddef>

cudaError_t launch_h100_visit_cache(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch < 1 || p.seq < 1 || p.seq % 64) return cudaErrorInvalidValue;
    constexpr int group_size = 8;
    for (int first = 0; first < p.batch; first += group_size) {
        // All activations use batch as the outermost dimension, including the
        // head-major Q/K/V and LSE. Rotary coefficients depend only on position.
        const std::size_t row = static_cast<std::size_t>(first) * p.seq;
        const std::size_t feature = row * hutter_l40s::WIDTH;
        H100Visit group = p;
        group.batch = std::min(group_size, p.batch - first);
        group.x += feature;
        group.q += feature;
        group.k += feature;
        group.v += feature;
        group.attn += feature;
        H100VisitTape saved = tape;
        saved.ln1 += feature;
        saved.mean1 += row;
        saved.rstd1 += row;
        saved.lse += row * hutter_l40s::HEADS;
        auto status = launch_h100_reference_qkv(group, saved, stream);
        if (status != cudaSuccess) return status;
        status = launch_h100_reference_attention(group, saved, stream);
        if (status != cudaSuccess) return status;
    }
    const auto status = launch_h100_reference_out(p, tape, stream);
    if (status != cudaSuccess) return status;
    return launch_h100_reference_mlp(p, tape, stream);
}
