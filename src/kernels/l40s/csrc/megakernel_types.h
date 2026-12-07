#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hutter_l40s {

// Exact architecture constants for the 3.23M-parameter looped RoPE byte Transformer.
constexpr int VOCAB = 256;
constexpr int MAX_CONTEXT = 1024;
constexpr int WIDTH = 256;
constexpr int HEADS = 4;
constexpr int HEAD_DIM = 64;
constexpr int QKV_DIM = 3 * WIDTH;  // 768
constexpr int MLP_DIM = 4 * WIDTH;  // 1024
constexpr int PHYS_BLOCKS = 4;
constexpr int NUM_APPS = 6;
constexpr int BLOCK_THREADS = 128;  // 4 warps per CTA; targets 2 CTAs/SM on L40S (284 CTAs).
constexpr int WARPS_PER_BLOCK = BLOCK_THREADS / 32;

// Paired adds the two-head projection and compact normalization. Retiled also splits MLP backward.
enum class Schedule {
    Original, OwnerDx, Combined, Split, Paired, Retiled, PairedRing2, PairedRing3, PairedRing4,
    PairedWarp2, PairedWarp3, PairedPark2, PairedWarp2Occ, PairedWarp2Three, PairedPark2Three,
    PairedReady64, PairedLate64, PairedReady64Trace,
    PairedQueue64, PairedQueue64Late, PairedQueue64Trace,
    PairedRing2LnQkv, PairedRing2LnQkvReuse, PairedPanelDx, PairedPanelSplit,
    PairedDwReady, PairedDwLate, PairedDwReadyTrace, PairedDwLateTrace, PairedDwForceTrace,
    LoopStaggerSeparate, LoopStaggerShared, LoopSameVisitShared, LoopAllVisitsShared,
    LoopQueue64, LoopQueue64Trace, LoopQueue64Cutlass, LoopQueue64CutlassTrace,
    LoopDx64, LoopDx128,
    LoopWideQkv, LoopWideForward, LoopWideDw, LoopWideQkvForward, LoopWideAll,
    LoopWideQkvOut, LoopWideQkvDwDz, LoopWideQkvOutDwDz,
    LoopOnchipMlp32, LoopOnchipMlp64, LoopOnchipMlp128, LoopOnchipMlp128FullSectors, LoopDenseFullSectors,
    LoopAttentionFullSectors, LoopPackedNormRope, LoopFusedDxNorm, LoopByteQkv, LoopByteQkvOneLaunch, LoopLn2Mlp,
    LoopGeluDw, LoopKvPrefetch
};

constexpr bool all_visits_queue(Schedule s) {
    return s == Schedule::LoopQueue64 || s == Schedule::LoopQueue64Trace ||
           s == Schedule::LoopQueue64Cutlass || s == Schedule::LoopQueue64CutlassTrace;
}

constexpr bool queue64_traced(Schedule s) {
    return s == Schedule::PairedQueue64Trace || s == Schedule::LoopQueue64Trace ||
           s == Schedule::LoopQueue64CutlassTrace;
}

constexpr bool fused_ln2_mlp_schedule(Schedule s) {
    return s == Schedule::LoopLn2Mlp || s == Schedule::LoopGeluDw || s == Schedule::LoopKvPrefetch;
}

constexpr bool cooperative_byte_qkv_schedule(Schedule s) {
    return s == Schedule::LoopByteQkvOneLaunch || fused_ln2_mlp_schedule(s);
}

constexpr bool byte_qkv_schedule(Schedule s) {
    return s == Schedule::LoopByteQkv || cooperative_byte_qkv_schedule(s);
}

constexpr bool fused_dx_schedule(Schedule s) {
    return s == Schedule::LoopFusedDxNorm || byte_qkv_schedule(s);
}

constexpr bool packed_norm_rope(Schedule s) {
    return s == Schedule::LoopPackedNormRope || fused_dx_schedule(s);
}

constexpr bool full_sector_attention(Schedule s) {
    return s == Schedule::LoopAttentionFullSectors || packed_norm_rope(s);
}

constexpr bool full_sector_dense(Schedule s) {
    return s == Schedule::LoopDenseFullSectors || full_sector_attention(s);
}

constexpr bool full_sector_mlp(Schedule s) {
    return s == Schedule::LoopOnchipMlp128FullSectors || full_sector_dense(s);
}

constexpr bool onchip_mlp(Schedule s) {
    return s == Schedule::LoopOnchipMlp32 || s == Schedule::LoopOnchipMlp64 ||
           s == Schedule::LoopOnchipMlp128 || full_sector_mlp(s);
}

constexpr bool wide_mlp_dz(Schedule s) {
    return s == Schedule::LoopWideQkvDwDz || s == Schedule::LoopWideQkvOutDwDz || onchip_mlp(s);
}

constexpr bool wide_qkv_dx(Schedule s) {
    return s == Schedule::LoopWideQkv || s == Schedule::LoopWideQkvForward || s == Schedule::LoopWideAll ||
           s == Schedule::LoopWideQkvOut || wide_mlp_dz(s);
}

constexpr bool wide_projections(Schedule s) {
    return s == Schedule::LoopWideForward || s == Schedule::LoopWideQkvForward || s == Schedule::LoopWideAll;
}

constexpr bool wide_mlp_dw(Schedule s) {
    return s == Schedule::LoopWideDw || s == Schedule::LoopWideAll || wide_mlp_dz(s);
}

constexpr bool standalone_cutlass_dx(Schedule s) {
    return s == Schedule::LoopDx64 || s == Schedule::LoopDx128 || wide_qkv_dx(s) || wide_projections(s) || wide_mlp_dw(s);
}

constexpr bool loop_group_schedule(Schedule s) {
    return s == Schedule::LoopStaggerSeparate || s == Schedule::LoopStaggerShared ||
           s == Schedule::LoopSameVisitShared || s == Schedule::LoopAllVisitsShared || all_visits_queue(s) ||
           standalone_cutlass_dx(s);
}

constexpr bool dual_dw_schedule(Schedule s) {
    return s == Schedule::PairedDwReady || s == Schedule::PairedDwLate || s == Schedule::PairedDwReadyTrace ||
           s == Schedule::PairedDwLateTrace || s == Schedule::PairedDwForceTrace;
}

constexpr bool dual_dw_traced(Schedule s) {
    return s == Schedule::PairedDwReadyTrace || s == Schedule::PairedDwLateTrace || s == Schedule::PairedDwForceTrace;
}

constexpr float LN_EPS = 1e-5f;
constexpr float SM_SCALE = 0.125f;  // 1 / sqrt(64)
constexpr float INV_SQRT2 = 0.70710678118654752440f;
constexpr float INV_SQRT_2PI = 0.39894228040143267794f;
constexpr int64_t IGNORE_INDEX = -100;

struct PersistentSync {
    unsigned int valid_count;
    float loss_sum;
};

struct BlockParams {
    // Frozen 1D FP32 parameters
    const float* n1_w;     // [256]
    const float* n1_b;     // [256]
    const float* qkv_b;    // [768]
    const float* out_b;    // [256]
    const float* n2_w;     // [256]
    const float* n2_b;     // [256]
    const float* up_b;     // [1024]
    const float* dn_b;     // [256]

    // Trainable 2D FP32 weights (read in preamble -> cast to BF16)
    const float* qkv_w;    // [768, 256]
    const float* out_w;    // [256, 256]
    const float* up_w;     // [1024, 256]
    const float* dn_w;     // [256, 1024]

    // Trainable 2D FP32 gradient outputs (accumulated across all apps & waves)
    float* d_qkv_w;        // [768, 256]
    float* d_out_w;        // [256, 256]
    float* d_up_w;         // [1024, 256]
    float* d_dn_w;         // [256, 1024]
};

struct BlockWeightsBF16 {
    __nv_bfloat16* qkv_w;  // [768, 256]
    __nv_bfloat16* out_w;  // [256, 256]
    __nv_bfloat16* up_w;   // [1024, 256]
    __nv_bfloat16* dn_w;   // [256, 1024]
};

struct MegakernelArgs {
    // Batch geometry
    int batch_size;        // B (divisible by wave_size)
    int seq_len;           // T (<= 1024, divisible by 16; optimal 1024)
    int wave_size;         // W (sequences per wave, e.g. 2 or 4)

    // Inputs & outputs
    const int64_t* x;      // [B, T] byte token ids in [0, 255]
    const int64_t* y;      // [B, T] targets in [0, 255] or -100
    const float* rope_cos; // [T, 32] FP32
    const float* rope_sin; // [T, 32] FP32
    float* loss_out;       // [1] FP32 mean cross-entropy loss
    __nv_bfloat16* logits_out;  // optional [B, T, 256] BF16 (nullptr during fast training)

    // Model parameters (17 trainable 2D matrices, 34 frozen 1D vectors)
    const float* emb_w;    // [256, 256] FP32
    float* d_emb_w;        // [256, 256] FP32
    const float* norm_w;   // [256] FP32
    const float* norm_b;   // [256] FP32
    BlockParams blocks[PHYS_BLOCKS];

    // Per-launch workspace pointers
    PersistentSync* sync;
    __nv_bfloat16* emb_w_bf16;                 // [256, 256]
    BlockWeightsBF16 blocks_bf16[PHYS_BLOCKS];
    __nv_bfloat16* byte_qkv;          // [VOCAB, QKV_DIM], before rotation
    __nv_bfloat16* byte_ln;           // [VOCAB, WIDTH], first LayerNorm output
    float* byte_mean;                 // [VOCAB]
    float* byte_rstd;                 // [VOCAB]

    // Per-wave saved activations across 6 applications (Mw = W * T)
    float* x_in[NUM_APPS];            // [Mw, 256] FP32
    float* x_mid[NUM_APPS];           // [Mw, 256] FP32
    __nv_bfloat16* attn_O[NUM_APPS];  // [Mw, 256] BF16 ([W, T, H, 64])
    float* attn_LSE[NUM_APPS];        // [W, H, T] FP32
    float* ln1_mean[NUM_APPS];        // [Mw] FP32
    float* ln1_rstd[NUM_APPS];        // [Mw] FP32
    float* ln2_mean[NUM_APPS];        // [Mw] FP32
    float* ln2_rstd[NUM_APPS];        // [Mw] FP32

    // Final layer saved activations for active wave
    float* h_final;                   // [Mw, 256] FP32
    __nv_bfloat16* h_norm_final;      // [Mw, 256] BF16
    float* final_mean;                // [Mw] FP32
    float* final_rstd;                // [Mw] FP32

    // Per-application saved LN1/QKV activations across 6 apps (no physical-block aliasing)
    __nv_bfloat16* ln1_out[NUM_APPS];  // [Mw, 256] BF16
    __nv_bfloat16* Q[NUM_APPS];        // [W, H, T, 64] BF16
    __nv_bfloat16* K[NUM_APPS];        // [W, H, T, 64] BF16
    __nv_bfloat16* V[NUM_APPS];        // [W, H, T, 64] BF16
    __nv_bfloat16* mlp_pre[NUM_APPS];  // optional [Mw, 1024] rounded pre-GELU values
    __nv_bfloat16* ln2_out[NUM_APPS];  // paired/retiled: [Mw, 256] retained until backward

    // Active-layer scratch buffers for active wave
    __nv_bfloat16* h_norm;            // [Mw, 256] BF16 (LN2 recompute)
    float* dh;                        // [Mw, 256] FP32
    __nv_bfloat16* dY_bf16;           // [Mw, 256] BF16
    __nv_bfloat16* dO;                // [Mw, 256] BF16 ([W, T, H, 64])
    float* attn_D;                    // [W, H, T] FP32
    float* dQ_fp32;                   // [W, H, T, 64] FP32 (atomic target, kept zeroed)
    __nv_bfloat16* dK;                // micro-control-only [W, H, T, 64] BF16, nullptr in training
    __nv_bfloat16* dV;                // micro-control-only [W, H, T, 64] BF16, nullptr in training
    __nv_bfloat16* dQKV;              // [Mw, 768] BF16
    __nv_bfloat16* dLogits;           // [Mw, 256] BF16
    float* d_h_norm;                  // [Mw, 256] FP32 (atomic target for MLP bwd, kept zeroed)
    __nv_bfloat16* d_h_norm_bf16;     // paired/retiled: BF16 full-overwrite input to LayerNorm backward
    float* mlp_dw_parts;              // retiled: split up/down weight gradients; aliases dQKV scratch
    __nv_bfloat16* mlp_dz;            // optional [Mw, 1024] BF16; also split-forward GELU output
    unsigned int* slab_counts;        // ready64 only: contributor counts for ceil(Mw / 64) row groups
    unsigned long long* slab_trace;   // optional per-wave, per-visit globaltimer diagnostics
};

void launch_looped_rope_megakernel(
    MegakernelArgs args, uint8_t* ws_base, cudaStream_t stream, bool staged,
    Schedule schedule = Schedule::Original
);
void launch_mlp_backward_part(MegakernelArgs args, cudaStream_t stream, bool materialize_dz);
void launch_mlp_owner_dx(MegakernelArgs args, cudaStream_t stream);
std::tuple<int, int, int, int> mlp_bwd_launch_resources(int slots, const std::string& fifth_warp);
using StagedKernelResources = std::tuple<int, int, int, int>;
std::map<std::string, StagedKernelResources> ln1_qkv_launch_resources();
// Resident CTAs/SM, registers/thread, dynamic SMEM/CTA, local bytes/thread.
using LoopProjectionResources = std::tuple<int, int, int, int>;
std::map<std::string, LoopProjectionResources> loop_projection_resources();
StagedKernelResources panel_dx_launch_resources();
std::map<std::string, StagedKernelResources> ready_dw_launch_resources();
using QueueKernelResources = std::tuple<int, int, int, int, int, int>;
std::map<std::string, QueueKernelResources> queue64_launch_resources();
// Blocks/SM, registers/thread, dynamic SMEM/block, grid blocks, threads/block, local bytes/thread.
using DxTileResources = std::tuple<int, int, int, int, int, int>;
std::map<std::string, DxTileResources> standalone_dx_resources(int rows);
void launch_attn_backward_pack(MegakernelArgs args, cudaStream_t stream, bool direct, bool query_owner);
size_t workspace_size_bytes(int wave_size, int seq_len, Schedule schedule = Schedule::Original);

}  // namespace hutter_l40s
