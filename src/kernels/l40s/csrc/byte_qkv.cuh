#pragma once

#include "gemm_stages.cuh"

namespace hutter_l40s {

constexpr int BYTE_QKV_TABLE_TILES = (VOCAB / 64) * (QKV_DIM / (2 * HEAD_DIM));

// The first visit's input is a byte embedding. Only RoPE depends on position.
// Distribute the four 64-byte tiles and six column tiles across 24 CTAs.
__device__ void stage_byte_qkv_table(const MegakernelArgs& args, uint8_t* smem) {
    const auto& bp = args.blocks[0];
    stage_qkv_rope_fwd<true, true, false, true, true, true>(
        nullptr, args.blocks_bf16[0].qkv_w, bp.qkv_b, nullptr, nullptr,
        args.byte_qkv, args.byte_qkv + WIDTH, args.byte_qkv + 2 * WIDTH, 1, VOCAB, smem,
        args.emb_w, bp.n1_w, bp.n1_b, args.byte_mean, args.byte_rstd, args.byte_ln);
}

template <bool BuiltInThisKernel = false>
__device__ void stage_byte_qkv_gather(const MegakernelArgs& args, int wave) {
    constexpr int rows_per_group = 8;
    constexpr int features_per_lane = 8;
    static_assert(WIDTH == 32 * features_per_lane && HEAD_DIM % features_per_lane == 0);
    const int lane = threadIdx.x & 31;
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int T = args.seq_len;
    const int rows = args.wave_size * T;
    const int col = lane * features_per_lane;
    const int head = col / HEAD_DIM;
    const int dim = col % HEAD_DIM;

    // The cooperative path publishes its tables through L2 at the grid barrier.
    // The separate gather can use the read-only cache after the build has retired.
    auto load_stat = [](const float* p) {
        if constexpr (BuiltInThisKernel) return ldcg_f32(p);
        else return __ldg(p);
    };
    auto load_features = [](const __nv_bfloat16* p) {
        if constexpr (BuiltInThisKernel) return ldcg_u4(p);
        else return __ldg(reinterpret_cast<const uint4*>(p));
    };

    // T is a multiple of 16. Eight lanes gather the byte IDs and publish both
    // sets of saved statistics with one full sector per store instruction.
    for (int group = global_warp * rows_per_group; group < rows; group += total_warps * rows_per_group) {
        int byte = 0;
        if (lane < rows_per_group) {
            byte = static_cast<int>(ldcg_i64(args.x + wave * rows + group + lane));
            stcg_f32(args.ln1_mean[0] + group + lane, load_stat(args.byte_mean + byte));
            stcg_f32(args.ln1_rstd[0] + group + lane, load_stat(args.byte_rstd + byte));
        }
        #pragma unroll 1
        for (int offset = 0; offset < rows_per_group; ++offset) {
            const int token = __shfl_sync(0xffffffffu, byte, offset);
            const int row = group + offset;
            const int t = row % T;
            const auto* src = args.byte_qkv + token * QKV_DIM + col;
            const auto* ln = args.byte_ln + token * WIDTH + col;
            const uint4 q = load_features(src);
            const uint4 k = load_features(src + WIDTH);
            const uint4 v = load_features(src + 2 * WIDTH);
            stcg_u4(args.ln1_out[0] + row * WIDTH + col, load_features(ln));

            const int trig = t * (HEAD_DIM / 2) + dim / 2;
            const float2 c0 = load_readonly_f32_pair(args.rope_cos + trig);
            const float2 c1 = load_readonly_f32_pair(args.rope_cos + trig + 2);
            const float2 s0 = load_readonly_f32_pair(args.rope_sin + trig);
            const float2 s1 = load_readonly_f32_pair(args.rope_sin + trig + 2);
            auto rotate = [&](uint4 pairs) {
                return make_uint4(rotate_bf16_pair<false>(pairs.x, c0.x, s0.x),
                                  rotate_bf16_pair<false>(pairs.y, c0.y, s0.y),
                                  rotate_bf16_pair<false>(pairs.z, c1.x, s1.x),
                                  rotate_bf16_pair<false>(pairs.w, c1.y, s1.y));
            };
            const int dst = (((row / T) * HEADS + head) * T + t) * HEAD_DIM + dim;
            stcg_u4(args.Q[0] + dst, rotate(q));
            stcg_u4(args.K[0] + dst, rotate(k));
            stcg_u4(args.V[0] + dst, v);
        }
    }
}

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void byte_qkv_build_gather(const __grid_constant__ MegakernelArgs args) {
    extern __shared__ __align__(16) uint8_t smem[];
    if (blockIdx.x < BYTE_QKV_TABLE_TILES) stage_byte_qkv_table(args, smem);
    // Any token position may need rows produced by any of the table CTAs.
    cooperative_groups::this_grid().sync();
    stage_byte_qkv_gather<true>(args, 0);
}

}  // namespace hutter_l40s
