#pragma once

#include <cstddef>
#include <cstdint>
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
    __nv_bfloat16* mlp_dz;            // optional [Mw, 1024] BF16 owner-dX scratch
};

void launch_looped_rope_megakernel(
    MegakernelArgs args, uint8_t* ws_base, cudaStream_t stream, bool staged, bool owner_dx = false
);
void launch_mlp_backward_part(MegakernelArgs args, cudaStream_t stream, bool materialize_dz);
void launch_mlp_owner_dx(MegakernelArgs args, cudaStream_t stream);
void launch_attn_backward_pack(MegakernelArgs args, cudaStream_t stream, bool direct, bool query_owner);
size_t workspace_size_bytes(int wave_size, int seq_len, bool owner_dx = false);

}  // namespace hutter_l40s
