#include "common.cuh"
#include "flash_attn_stages.cuh"
#include "gemm_stages.cuh"
#include "mlp_stages.cuh"

#include <cstdio>
#include <climits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace hutter_l40s {

// Max dynamic SMEM across all stages is 43,024 B (stage_mlp_bwd_fused); 44,032 B (43 KiB)
// leaves room for 2 resident CTAs per SM in SM89's 100 KiB SMEM carveout.
constexpr size_t MEGAKERNEL_SMEM_BYTES = 44032;

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("hutter_l40s CUDA error at ") + what + ": " + cudaGetErrorString(err)
        );
    }
}

enum class Op {
    Init,
    Embed,
    Ln1,
    Qkv,
    Attention,
    OutResidual,
    MlpResidual,
    Head,
    HeadDx,
    HeadDw,
    HeadLnBwd,
    Ln2Recompute,
    MlpBwd,
    MlpBwdDz,
    MlpDxOwner,
    Ln2Bwd,
    OutBwd,
    OutDw,
    AttnBwd,
    AttnBwdLegacy,
    RopeBwd,
    RopeBwdLegacy,
    QkvDx,
    QkvDw,
    Ln1Bwd,
    EmbedBwd,
    MeanLoss,
    AttnBwdKVOnly,
    AttnBwdQueryOwner
};

__device__ __forceinline__ int physical_block_for_app(int app) {
    constexpr int app_block[NUM_APPS] = {0, 1, 2, 1, 2, 3};
    return app_block[app];
}

template <Op op>
__device__ __forceinline__ void execute_op(const MegakernelArgs& args, int wave, int app, uint8_t* smem) {
    const int W = args.wave_size;
    const int T = args.seq_len;
    const int Mw = W * T;
    const int wave_tok_offset = wave * Mw;
    const int phys = physical_block_for_app(app);
    const BlockParams& bp = args.blocks[phys];
    const BlockWeightsBF16& bw = args.blocks_bf16[phys];
    const int sk_256 = max(1, min(16, Mw / 256));
    const int sk_768 = max(1, min(8, Mw / 256));

    if constexpr (op == Op::Init) {
        stage_preamble(args, Mw);
    } else if constexpr (op == Op::Embed) {
        stage_embed_fwd(args, wave_tok_offset, Mw);
    } else if constexpr (op == Op::Ln1) {
        stage_layernorm_fwd(
            args.x_in[app], bp.n1_w, bp.n1_b, args.ln1_out[app],
            args.ln1_mean[app], args.ln1_rstd[app], Mw, true
        );
    } else if constexpr (op == Op::Qkv) {
        stage_qkv_rope_fwd(
            args.ln1_out[app], bw.qkv_w, bp.qkv_b, args.rope_cos, args.rope_sin,
            args.Q[app], args.K[app], args.V[app], W, T, smem
        );
    } else if constexpr (op == Op::Attention) {
        stage_flash_attn_fwd(
            args.Q[app], args.K[app], args.V[app], args.attn_O[app], args.attn_LSE[app],
            W, T, smem
        );
    } else if constexpr (op == Op::OutResidual) {
        stage_out_proj_res_fwd(
            args.attn_O[app], bw.out_w, bp.out_b, args.x_in[app], args.x_mid[app], Mw, smem
        );
    } else if constexpr (op == Op::MlpResidual) {
        float* x_next = (app + 1 < NUM_APPS) ? args.x_in[app + 1] : args.h_final;
        stage_ln2_mlp_res_fwd(
            args.x_mid[app], bp.n2_w, bp.n2_b,
            bw.up_w, bp.up_b, bw.dn_w, bp.dn_b,
            x_next, args.ln2_mean[app], args.ln2_rstd[app], Mw, smem
        );
    } else if constexpr (op == Op::Head) {
        const unsigned int valid_count = atomicAdd(&args.sync->valid_count, 0u);
        const float inv_valid = (valid_count > 0u) ? (1.0f / static_cast<float>(valid_count)) : 0.0f;
        stage_lm_head_ce_fwd(args, wave_tok_offset, Mw, inv_valid, smem);
    } else if constexpr (op == Op::HeadDx) {
        stage_gemm_a_w_fp32<VOCAB>(args.dLogits, args.emb_w_bf16, args.d_h_norm, Mw, smem);
    } else if constexpr (op == Op::HeadDw) {
        stage_gemm_at_b_accum<VOCAB>(args.dLogits, args.h_norm_final, args.d_emb_w, Mw, sk_256, smem);
    } else if constexpr (op == Op::HeadLnBwd) {
        stage_layernorm_bwd_res(
            args.dh, args.dY_bf16, args.d_h_norm,
            args.h_final, args.final_mean, args.final_rstd, args.norm_w,
            Mw, false, true
        );
    } else if constexpr (op == Op::Ln2Recompute) {
        stage_layernorm_fwd(
            args.x_mid[app], bp.n2_w, bp.n2_b, args.h_norm,
            nullptr, nullptr, Mw, false
        );
    } else if constexpr (op == Op::MlpBwd) {
        stage_mlp_bwd_fused(
            args.h_norm, args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w,
            args.d_h_norm, bp.d_up_w, bp.d_dn_w, Mw, smem
        );
    } else if constexpr (op == Op::MlpBwdDz) {
        stage_mlp_bwd_fused<true>(
            args.h_norm, args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w,
            args.d_h_norm, bp.d_up_w, bp.d_dn_w, Mw, smem, args.mlp_dz
        );
    } else if constexpr (op == Op::MlpDxOwner) {
        stage_gemm_a_w_fp32<MLP_DIM>(args.mlp_dz, bw.up_w, args.d_h_norm, Mw, smem);
    } else if constexpr (op == Op::Ln2Bwd) {
        stage_layernorm_bwd_res(
            args.dh, args.dY_bf16, args.d_h_norm,
            args.x_mid[app], args.ln2_mean[app], args.ln2_rstd[app], bp.n2_w,
            Mw, true, true
        );
    } else if constexpr (op == Op::OutBwd) {
        stage_out_proj_bwd_d(
            args.dY_bf16, bw.out_w, args.attn_O[app], args.dO, args.attn_D,
            W, T, smem
        );
    } else if constexpr (op == Op::OutDw) {
        stage_gemm_at_b_accum<WIDTH>(args.dY_bf16, args.attn_O[app], bp.d_out_w, Mw, sk_256, smem);
    } else if constexpr (op == Op::AttnBwd || op == Op::AttnBwdLegacy || op == Op::AttnBwdKVOnly) {
        stage_flash_attn_bwd<op != Op::AttnBwdLegacy, op != Op::AttnBwdKVOnly>(
            args.Q[app], args.K[app], args.V[app], args.dO, args.attn_LSE[app], args.attn_D,
            args.dQ_fp32, args.dK, args.dV, W, T, smem,
            args.dQKV, args.rope_cos, args.rope_sin
        );
    } else if constexpr (op == Op::AttnBwdQueryOwner) {
        stage_flash_attn_bwd_query_owner(
            args.Q[app], args.K[app], args.V[app], args.dO, args.attn_LSE[app], args.attn_D,
            args.rope_cos, args.rope_sin, args.dQKV, W, T, smem
        );
    } else if constexpr (op == Op::RopeBwd || op == Op::RopeBwdLegacy) {
        stage_rope_bwd_pack<op == Op::RopeBwd>(
            args.dQ_fp32, args.dK, args.dV, args.rope_cos, args.rope_sin,
            args.dQKV, W, T
        );
    } else if constexpr (op == Op::QkvDx) {
        stage_gemm_a_w_fp32<QKV_DIM>(args.dQKV, bw.qkv_w, args.d_h_norm, Mw, smem);
    } else if constexpr (op == Op::QkvDw) {
        stage_gemm_at_b_accum<QKV_DIM>(args.dQKV, args.ln1_out[app], bp.d_qkv_w, Mw, sk_768, smem);
    } else if constexpr (op == Op::Ln1Bwd) {
        stage_layernorm_bwd_res(
            args.dh, args.dY_bf16, args.d_h_norm,
            args.x_in[app], args.ln1_mean[app], args.ln1_rstd[app], bp.n1_w,
            Mw, true, (app > 0)
        );
    } else if constexpr (op == Op::EmbedBwd) {
        stage_embed_bwd(args, wave_tok_offset, Mw, smem);
    } else if constexpr (op == Op::MeanLoss) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            const unsigned int valid_count = atomicAdd(&args.sync->valid_count, 0u);
            const float inv_valid = (valid_count > 0u) ? (1.0f / static_cast<float>(valid_count)) : 0.0f;
            const float total_loss = atomicAdd(&args.sync->loss_sum, 0.0f);
            stcg_f32(args.loss_out, valid_count ? total_loss * inv_valid : NAN);
        }
    }
}

#pragma nv_exec_check_disable
template <bool OwnerDx = false, class Emit>
__host__ __device__ inline void training_program(Emit& emit, int waves) {
    emit.template run<Op::Init>(0, 0);
    for (int wave = 0; wave < waves; ++wave) {
        emit.template run<Op::Embed>(wave, 0);
        for (int app = 0; app < NUM_APPS; ++app) {
            emit.template run<Op::Ln1>(wave, app);
            emit.template run<Op::Qkv>(wave, app);
            emit.template run<Op::Attention>(wave, app);
            emit.template run<Op::OutResidual>(wave, app);
            emit.template run<Op::MlpResidual>(wave, app);
        }
        emit.template run<Op::Head>(wave, 0);
        emit.template run<Op::HeadDx>(wave, 0);
        emit.template run<Op::HeadDw>(wave, 0);
        emit.template run<Op::HeadLnBwd>(wave, 0);
        for (int app = NUM_APPS - 1; app >= 0; --app) {
            emit.template run<Op::Ln2Recompute>(wave, app);
            if constexpr (OwnerDx) {
                emit.template run<Op::MlpBwdDz>(wave, app);
                emit.template run<Op::MlpDxOwner>(wave, app);
            } else {
                emit.template run<Op::MlpBwd>(wave, app);
            }
            emit.template run<Op::Ln2Bwd>(wave, app);
            emit.template run<Op::OutBwd>(wave, app);
            emit.template run<Op::OutDw>(wave, app);
            emit.template run<Op::AttnBwd>(wave, app);
            emit.template run<Op::RopeBwd>(wave, app);
            emit.template run<Op::QkvDx>(wave, app);
            emit.template run<Op::QkvDw>(wave, app);
            emit.template run<Op::Ln1Bwd>(wave, app);
        }
        emit.template run<Op::EmbedBwd>(wave, 0);
    }
    emit.template run<Op::MeanLoss>(0, 0);
}

struct PersistentEmitter {
    const MegakernelArgs& args;
    uint8_t* smem;

    template <Op op>
    __device__ __forceinline__ void run(int wave, int app) const {
        execute_op<op>(args, wave, app, smem);
        if constexpr (op != Op::MeanLoss) {
            cooperative_groups::this_grid().sync();
        }
    }
};

__global__ __launch_bounds__(BLOCK_THREADS, 2)
void looped_rope_l40s_megakernel(const __grid_constant__ MegakernelArgs args) {
    extern __shared__ __align__(16) uint8_t smem[];
    PersistentEmitter emit{args, smem};
    training_program(emit, args.batch_size / args.wave_size);
}

template <Op op>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void staged_kernel(const __grid_constant__ MegakernelArgs args, int wave, int app) {
    extern __shared__ __align__(16) uint8_t smem[];
    execute_op<op>(args, wave, app, smem);
}

struct StagedEmitter {
    const MegakernelArgs& args;
    int grid;
    cudaStream_t stream;

    template <Op op>
    void run(int wave, int app) const {
        staged_kernel<op><<<static_cast<unsigned int>(grid), BLOCK_THREADS, MEGAKERNEL_SMEM_BYTES, stream>>>(
            args, wave, app
        );
        check_cuda(cudaGetLastError(), "staged_kernel launch");
    }
};

// -----------------------------------------------------------------------------
// Host-side workspace layout & cooperative kernel launcher
// -----------------------------------------------------------------------------

namespace {

inline size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

size_t compute_workspace_bytes(int W, int T, bool owner_dx) {
    const size_t Mw = static_cast<size_t>(W) * static_cast<size_t>(T);
    size_t off = 0;
    auto add = [&](size_t bytes) { off = align256(off + bytes); };

    // PersistentSync
    add(sizeof(PersistentSync));

    // BF16 weights: emb + 4 physical blocks
    add(VOCAB * WIDTH * sizeof(__nv_bfloat16));
    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        add(QKV_DIM * WIDTH * sizeof(__nv_bfloat16));
        add(WIDTH * WIDTH * sizeof(__nv_bfloat16));
        add(MLP_DIM * WIDTH * sizeof(__nv_bfloat16));
        add(WIDTH * MLP_DIM * sizeof(__nv_bfloat16));
    }

    // Per-wave saved activations across 6 apps
    for (int app = 0; app < NUM_APPS; ++app) {
        add(Mw * WIDTH * sizeof(float));           // x_in
        add(Mw * WIDTH * sizeof(float));           // x_mid
        add(Mw * WIDTH * sizeof(__nv_bfloat16));   // attn_O
        add(static_cast<size_t>(W) * HEADS * T * sizeof(float));  // attn_LSE
        add(Mw * sizeof(float));                   // ln1_mean
        add(Mw * sizeof(float));                   // ln1_rstd
        add(Mw * sizeof(float));                   // ln2_mean
        add(Mw * sizeof(float));                   // ln2_rstd
        add(Mw * WIDTH * sizeof(__nv_bfloat16));   // ln1_out
        add(Mw * WIDTH * sizeof(__nv_bfloat16));   // Q
        add(Mw * WIDTH * sizeof(__nv_bfloat16));   // K
        add(Mw * WIDTH * sizeof(__nv_bfloat16));   // V
    }

    // Final layer saved activations
    add(Mw * WIDTH * sizeof(float));               // h_final
    add(Mw * WIDTH * sizeof(__nv_bfloat16));       // h_norm_final
    add(Mw * sizeof(float));                       // final_mean
    add(Mw * sizeof(float));                       // final_rstd

    // Active-layer scratch buffers
    add(Mw * WIDTH * sizeof(__nv_bfloat16));       // h_norm
    add(Mw * WIDTH * sizeof(float));               // dh
    add(Mw * WIDTH * sizeof(__nv_bfloat16));       // dY_bf16
    add(Mw * WIDTH * sizeof(__nv_bfloat16));       // dO
    add(static_cast<size_t>(W) * HEADS * T * sizeof(float));  // attn_D
    add(Mw * WIDTH * sizeof(float));               // dQ_fp32
    add(Mw * QKV_DIM * sizeof(__nv_bfloat16));     // dQKV
    add(Mw * VOCAB * sizeof(__nv_bfloat16));       // dLogits
    add(Mw * WIDTH * sizeof(float));               // d_h_norm
    if (owner_dx) {
        add(Mw * MLP_DIM * sizeof(__nv_bfloat16));  // mlp_dz
    }

    return off;
}

void bind_workspace_pointers(MegakernelArgs& args, uint8_t* base, bool owner_dx) {
    const size_t Mw = static_cast<size_t>(args.wave_size) * static_cast<size_t>(args.seq_len);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* ptr = base + off;
        off = align256(off + bytes);
        return ptr;
    };

    args.sync = reinterpret_cast<PersistentSync*>(alloc(sizeof(PersistentSync)));
    args.emb_w_bf16 = reinterpret_cast<__nv_bfloat16*>(alloc(VOCAB * WIDTH * sizeof(__nv_bfloat16)));
    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        args.blocks_bf16[b].qkv_w = reinterpret_cast<__nv_bfloat16*>(alloc(QKV_DIM * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].out_w = reinterpret_cast<__nv_bfloat16*>(alloc(WIDTH * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].up_w = reinterpret_cast<__nv_bfloat16*>(alloc(MLP_DIM * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].dn_w = reinterpret_cast<__nv_bfloat16*>(alloc(WIDTH * MLP_DIM * sizeof(__nv_bfloat16)));
    }
    for (int app = 0; app < NUM_APPS; ++app) {
        args.x_in[app] = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
        args.x_mid[app] = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
        args.attn_O[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
        args.attn_LSE[app] = reinterpret_cast<float*>(
            alloc(static_cast<size_t>(args.wave_size) * HEADS * args.seq_len * sizeof(float))
        );
        args.ln1_mean[app] = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
        args.ln1_rstd[app] = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
        args.ln2_mean[app] = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
        args.ln2_rstd[app] = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
        args.ln1_out[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
        args.Q[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
        args.K[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
        args.V[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    }
    args.h_final = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    args.h_norm_final = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.final_mean = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
    args.final_rstd = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));

    args.h_norm = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.dh = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    args.dY_bf16 = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.dO = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.attn_D = reinterpret_cast<float*>(
        alloc(static_cast<size_t>(args.wave_size) * HEADS * args.seq_len * sizeof(float))
    );
    args.dQ_fp32 = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    args.dQKV = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * QKV_DIM * sizeof(__nv_bfloat16)));
    args.dLogits = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * VOCAB * sizeof(__nv_bfloat16)));
    args.d_h_norm = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    if (owner_dx) {
        args.mlp_dz = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * MLP_DIM * sizeof(__nv_bfloat16)));
    }
}

int resident_grid() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");

    static std::mutex occupancy_mu;
    static std::unordered_map<int, int> occupancy_grid;
    std::lock_guard<std::mutex> lock(occupancy_mu);
    auto it = occupancy_grid.find(device);
    if (it != occupancy_grid.end()) {
        return it->second;
    }

    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
    if (prop.major != 8 || prop.minor != 9) {
        throw std::runtime_error("hutter_l40s megakernel requires SM89 (L40S)");
    }
    if (!prop.cooperativeLaunch) {
        throw std::runtime_error("Device does not support cooperative kernel launch");
    }
    check_cuda(
        cudaFuncSetAttribute(
            looped_rope_l40s_megakernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(PreferredSharedMemoryCarveout)"
    );
    int blocks_per_sm = 0;
    check_cuda(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm,
            looped_rope_l40s_megakernel,
            BLOCK_THREADS,
            MEGAKERNEL_SMEM_BYTES
        ),
        "cudaOccupancyMaxActiveBlocksPerMultiprocessor"
    );
    if (blocks_per_sm < 1) {
        throw std::runtime_error("Megakernel failed to achieve >= 1 active CTA per SM on this GPU");
    }
    const int grid_blocks = blocks_per_sm * prop.multiProcessorCount;
    occupancy_grid[device] = grid_blocks;
    return grid_blocks;
}

}  // namespace

size_t workspace_size_bytes(int wave_size, int seq_len, bool owner_dx) {
    if (wave_size <= 0 || seq_len <= 0 || seq_len > MAX_CONTEXT || (seq_len % 16) != 0) {
        throw std::invalid_argument("seq_len must be a positive multiple of 16 no larger than 1024");
    }
    if (wave_size > INT_MAX / (seq_len * QKV_DIM)) {
        throw std::invalid_argument("wave_size is too large for 32-bit megakernel indexing");
    }
    if (owner_dx && wave_size > INT_MAX / (seq_len * MLP_DIM)) {
        throw std::invalid_argument("wave_size is too large for 32-bit owner-dX indexing");
    }
    return compute_workspace_bytes(wave_size, seq_len, owner_dx);
}

void launch_looped_rope_megakernel(
    MegakernelArgs args, uint8_t* ws_base, cudaStream_t stream, bool staged, bool owner_dx
) {
    if (ws_base == nullptr) {
        throw std::runtime_error("hutter_l40s megakernel workspace must not be null");
    }
    if (owner_dx && !staged) {
        throw std::runtime_error("persistent owner-dX execution is not implemented");
    }

    const int grid_blocks = resident_grid();
    bind_workspace_pointers(args, ws_base, owner_dx);
    check_cuda(cudaMemsetAsync(args.sync, 0, sizeof(PersistentSync), stream), "cudaMemsetAsync(sync)");

    if (staged) {
        StagedEmitter emit{args, grid_blocks, stream};
        if (owner_dx) {
            training_program<true>(emit, args.batch_size / args.wave_size);
        } else {
            training_program(emit, args.batch_size / args.wave_size);
        }
    } else {
        void* kernel_args[] = {&args};
        dim3 grid(static_cast<unsigned int>(grid_blocks));
        dim3 block(BLOCK_THREADS);
        check_cuda(
            cudaLaunchCooperativeKernel(
                reinterpret_cast<const void*>(looped_rope_l40s_megakernel),
                grid,
                block,
                kernel_args,
                MEGAKERNEL_SMEM_BYTES,
                stream
            ),
            "cudaLaunchCooperativeKernel"
        );
    }
}

void launch_mlp_backward_part(MegakernelArgs args, cudaStream_t stream, bool materialize_dz) {
    const int grid_blocks = resident_grid();
    if (materialize_dz) {
        staged_kernel<Op::MlpBwdDz><<<static_cast<unsigned int>(grid_blocks), BLOCK_THREADS, MEGAKERNEL_SMEM_BYTES, stream>>>(
            args, 0, 0
        );
    } else {
        staged_kernel<Op::MlpBwd><<<static_cast<unsigned int>(grid_blocks), BLOCK_THREADS, MEGAKERNEL_SMEM_BYTES, stream>>>(
            args, 0, 0
        );
    }
    check_cuda(cudaGetLastError(), "isolated mlp backward launch");
}

void launch_mlp_owner_dx(MegakernelArgs args, cudaStream_t stream) {
    const int grid_blocks = resident_grid();
    staged_kernel<Op::MlpDxOwner><<<static_cast<unsigned int>(grid_blocks), BLOCK_THREADS, MEGAKERNEL_SMEM_BYTES, stream>>>(
        args, 0, 0
    );
    check_cuda(cudaGetLastError(), "isolated mlp owner-dx launch");
}

void launch_attn_backward_pack(MegakernelArgs args, cudaStream_t stream, bool direct, bool query_owner) {
    StagedEmitter emit{args, resident_grid(), stream};
    if (query_owner) {
        emit.run<Op::AttnBwdKVOnly>(0, 0);
        emit.run<Op::AttnBwdQueryOwner>(0, 0);
    } else if (direct) {
        emit.run<Op::AttnBwd>(0, 0);
        emit.run<Op::RopeBwd>(0, 0);
    } else {
        emit.run<Op::AttnBwdLegacy>(0, 0);
        emit.run<Op::RopeBwdLegacy>(0, 0);
    }
}

}  // namespace hutter_l40s
