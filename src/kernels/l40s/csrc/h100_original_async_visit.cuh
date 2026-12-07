#pragma once

#include "h100_original_attn.cuh"
#include "h100_original_mlp.cuh"
#include "h100_original_proj.cuh"

struct H100AsyncSchedule {
    int qkv = 0;
    int attention = 0;
    int output = 0;
    int mlp = 0;
};

inline cudaError_t launch_h100_async_visit(const H100Visit& p, const H100VisitTape& tape,
                                           H100AsyncSchedule schedule, cudaStream_t stream) {
    auto result = schedule.qkv ? launch_h100_original_qkv(p, tape, stream)
                               : launch_h100_reference_qkv(p, tape, stream);
    if (result != cudaSuccess) return result;
    result = schedule.attention ? launch_h100_original_attn(p, tape, schedule.attention, stream)
                                : launch_h100_reference_attention(p, tape, stream);
    if (result != cudaSuccess) return result;
    result = schedule.output ? launch_h100_original_out(p, tape, schedule.output, stream)
                             : launch_h100_reference_out(p, tape, stream);
    if (result != cudaSuccess) return result;
    return schedule.mlp ? launch_h100_original_mlp(p, tape, schedule.mlp, stream)
                        : launch_h100_reference_mlp(p, tape, stream);
}
