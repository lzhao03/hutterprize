#include "common.cuh"
#include "flash_attn_stages.cuh"
#include "gemm_stages.cuh"
#include "mlp_stages.cuh"
#include "chained_mlp_stages.cuh"
#include "mlp_grad_stages.cuh"
#include "cutlass_wide_dw.cuh"
#include "cutlass_wide_dz.cuh"
#include "fused_gelu_dw.cuh"
#include "fused_dx_norm.cuh"
#include "byte_qkv.cuh"
#include "mlp_owner_stages.cuh"
#include "mlp_ready_dw_stages.cuh"
#include "stagger_stages.cuh"

#include <algorithm>
#include <cstdio>
#include <climits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace hutter_l40s {

// The baseline stages reserve 43 KiB.
constexpr size_t MEGAKERNEL_SMEM_BYTES = 44032;
#ifdef HUTTER_L40S_CUTLASS
static_assert(16 + sizeof(CutlassDxGemm<64>::SharedStorage) <= MEGAKERNEL_SMEM_BYTES);
#endif
constexpr size_t MLP_RING4_SMEM_BYTES = MEGAKERNEL_SMEM_BYTES + 16 * WIDTH * sizeof(__nv_bfloat16);

constexpr size_t LN1_QKV_SMEM_BYTES = (64 * WIDTH + 2 * (2 * HEAD_DIM) * 32) * sizeof(__nv_bfloat16);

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
    AttnBwdQueryOwner,
    BalancedAttention,
    BalancedAttnBwdKV,
    BalancedAttnBwdQ,
    Ln2Forward,
    MlpUpGelu,
    MlpDownResidual,
    MlpBwdSaved,
    MlpDzGelu,
    MlpDwUp,
    MlpDwDown,
    MlpDwReduce,
    MlpBwdRing2,
    MlpBwdRing3,
    MlpBwdRing4,
    MlpBwdWarp2,
    MlpBwdWarp3,
    MlpBwdPark2,
    MlpBwdWarp2Occ,
    MlpBwdWarp2Three,
    MlpBwdPark2Three,
    MlpReady64,
    MlpReady64Trace,
    MlpDxSlab64,
    MlpQueue64,
    MlpQueue64Late,
    MlpQueue64Trace,
    Ln1Qkv,
    Ln1QkvReuse,
    MlpPanelDx,
    MlpPanelPublish,
    MlpDualDw,
    MlpDualDwRepair,
    MlpDualDwForce,
    MlpQueue64Cutlass,
    MlpQueue64CutlassTrace,
    MlpDxCutlass64,
    MlpDxCutlass128,
    QkvDxCutlass128,
    MlpDwCutlass128,
    MlpDwReduce128,
    MlpDzGelu128,
    MlpOnchip32,
    MlpOnchip64,
    MlpOnchip128,
    MlpOnchip128FullSectors,
    EmbedFullSectors,
    Ln2ForwardFullSectors,
    OutResidualFullSectors,
    Ln1QkvReuseFullSectors,
    BalancedAttentionFullSectors,
    HeadFullSectors,
    HeadDxFullSectors,
    HeadDwFullSectors,
    OutDwFullSectors,
    BalancedAttnBwdKVFullSectors,
    BalancedAttnBwdQFullSectors,
    QkvDwFullSectors,
    Ln1QkvReusePacked,
    Ln2ForwardPacked,
    HeadPacked,
    HeadLnBwdPacked,
    Ln2BwdPacked,
    OutBwdPacked,
    BalancedAttnBwdKVPacked,
    BalancedAttnBwdQPacked,
    Ln1BwdPacked,
    MlpDxLn2Fused,
    QkvDxLn1Fused,
    HeadDxLnFused,
    ByteQkvTable,
    ByteQkvGather,
    ByteOutResidual,
    ByteQkvDxLn1Fused,
    MlpLn2Onchip128,
    MlpGeluDwFused,
    BalancedAttnBwdKVPrefetch
};

template <Schedule S>
constexpr bool queued_schedule = S == Schedule::PairedQueue64 || S == Schedule::PairedQueue64Late ||
                                 S == Schedule::PairedQueue64Trace || all_visits_queue(S);

template <Op op>
constexpr bool cutlass_consumer = op == Op::MlpQueue64Cutlass || op == Op::MlpQueue64CutlassTrace;

template <Op op>
constexpr bool traced_queue_op = op == Op::MlpQueue64Trace || op == Op::MlpQueue64CutlassTrace;

__host__ __device__ constexpr bool panel_dx_schedule(Schedule s) {
    return s == Schedule::PairedPanelDx || s == Schedule::PairedPanelSplit;
}

template <Schedule S>
constexpr bool fused_ln1_qkv = S == Schedule::PairedRing2LnQkv || S == Schedule::PairedRing2LnQkvReuse ||
                               panel_dx_schedule(S) || dual_dw_schedule(S) || loop_group_schedule(S);

template <Op op>
constexpr int chained_mlp_rows = op == Op::MlpOnchip32 ? 32 : op == Op::MlpOnchip64 ? 64 :
                                 (op == Op::MlpOnchip128 || op == Op::MlpOnchip128FullSectors ||
                                  op == Op::MlpLn2Onchip128) ? 128 : 0;

constexpr Op chained_mlp_op(Schedule s) {
    return s == Schedule::LoopOnchipMlp32 ? Op::MlpOnchip32 : s == Schedule::LoopOnchipMlp64 ? Op::MlpOnchip64 :
           s == Schedule::LoopOnchipMlp128 ? Op::MlpOnchip128 : fused_ln2_mlp_schedule(s) ? Op::MlpLn2Onchip128 :
           full_sector_mlp(s) ? Op::MlpOnchip128FullSectors : Op::Init;
}

template <Op op>
constexpr bool out_residual = op == Op::OutResidual || op == Op::OutResidualFullSectors;

template <Op op>
constexpr size_t staged_smem_bytes = chained_mlp_rows<op> ? chained_mlp_smem_bytes<chained_mlp_rows<op>> :
                                     op == Op::MlpBwdRing4 ? MLP_RING4_SMEM_BYTES :
                                     op == Op::MlpPanelDx || op == Op::MlpPanelPublish ? MLP_PANEL_DX_SMEM_BYTES :
                                     op == Op::MlpDualDw || op == Op::MlpDualDwRepair || op == Op::MlpDualDwForce ?
                                         MLP_DUAL_DW_SMEM_BYTES :
                                     op == Op::Ln1Qkv || op == Op::Ln1QkvReuse ||
                                     op == Op::Ln1QkvReuseFullSectors || op == Op::Ln1QkvReusePacked ? LN1_QKV_SMEM_BYTES :
                                     MEGAKERNEL_SMEM_BYTES;

template <Op op>
constexpr bool cutlass_dx_op = op == Op::MlpDxCutlass64 || op == Op::MlpDxCutlass128 || op == Op::QkvDxCutlass128;

template <Op op>
constexpr bool fused_dx_norm = op == Op::MlpDxLn2Fused || op == Op::QkvDxLn1Fused ||
                               op == Op::HeadDxLnFused || op == Op::ByteQkvDxLn1Fused;

template <>
constexpr size_t staged_smem_bytes<Op::ByteQkvTable> = LN1_QKV_SMEM_BYTES;
template <>
constexpr size_t staged_smem_bytes<Op::ByteQkvGather> = 0;
template <>
constexpr size_t staged_smem_bytes<Op::ByteOutResidual> = WIDE_PROJECTION_SMEM_BYTES;

template <Op op>
constexpr int dx_tile = op == Op::MlpDxCutlass64 ? 64 : 128;

template <Op op>
int dx_grid(int rows) {
    return (1 + (rows - 1) / dx_tile<op>) * (WIDTH / dx_tile<op>);
}

#ifdef HUTTER_L40S_CUTLASS
template <>
constexpr size_t staged_smem_bytes<Op::MlpDxLn2Fused> = FUSED_DX_NORM_SMEM_BYTES;
template <>
constexpr size_t staged_smem_bytes<Op::QkvDxLn1Fused> = FUSED_DX_NORM_SMEM_BYTES;
template <>
constexpr size_t staged_smem_bytes<Op::ByteQkvDxLn1Fused> = FUSED_DX_NORM_SMEM_BYTES;
template <>
constexpr size_t staged_smem_bytes<Op::HeadDxLnFused> = FUSED_DX_NORM_SMEM_BYTES;
static_assert(FUSED_DX_NORM_SMEM_BYTES <= 48 * 1024);
static_assert(FUSED_DX_NORM_THREADS == 256);
template <>
constexpr size_t staged_smem_bytes<Op::MlpDxCutlass64> = sizeof(CutlassDxGemm<64>::SharedStorage);
template <>
constexpr size_t staged_smem_bytes<Op::MlpDxCutlass128> = sizeof(CutlassDxGemm<128>::SharedStorage);
template <>
constexpr size_t staged_smem_bytes<Op::QkvDxCutlass128> = sizeof(CutlassDxGemm<128>::SharedStorage);
template <>
constexpr size_t staged_smem_bytes<Op::MlpDzGelu128> = sizeof(CutlassDxGemm<128>::SharedStorage);
template <>
constexpr size_t staged_smem_bytes<Op::MlpDwCutlass128> = sizeof(CutlassDw128Gemm::SharedStorage);
template <>
constexpr size_t staged_smem_bytes<Op::MlpGeluDwFused> = FUSED_GELU_DW_SMEM_BYTES;
static_assert(FUSED_GELU_DW_SMEM_BYTES <= 48 * 1024);
static_assert(staged_smem_bytes<Op::MlpDxCutlass128> <= 48 * 1024);
static_assert(staged_smem_bytes<Op::MlpDwCutlass128> <= 48 * 1024);
#endif

template <Op op>
constexpr bool has_loader_warp = op == Op::MlpBwdWarp2 || op == Op::MlpBwdWarp3 || op == Op::MlpBwdWarp2Occ;

template <Op op>
constexpr bool has_fifth_warp = has_loader_warp<op> || op == Op::MlpBwdPark2;

template <Op op>
constexpr int staged_threads = (chained_mlp_rows<op> == 128 || fused_dx_norm<op>) ? 256 : BLOCK_THREADS + (has_fifth_warp<op> ? 32 : 0);

template <Op op>
constexpr int staged_min_blocks = (has_fifth_warp<op> && op != Op::MlpBwdWarp2Occ) || chained_mlp_rows<op> == 128 ? 1 : 2;

__device__ __forceinline__ int physical_block_for_app(int app) {
    constexpr int app_block[NUM_APPS] = {0, 1, 2, 1, 2, 3};
    return app_block[app];
}

template <bool Paired>
__device__ __forceinline__ auto norm_grad_buffer(const MegakernelArgs& args) {
    if constexpr (Paired) return args.d_h_norm_bf16;
    else return args.d_h_norm;
}

template <Op op, bool Paired = false, bool HalfWave = false>
__device__ __forceinline__ void execute_op(const MegakernelArgs& args, int wave, int app, uint8_t* smem, int group = 0) {
    const int W = HalfWave ? args.wave_size / 2 : args.wave_size;
    const int T = args.seq_len;
    const int Mw = W * T;
    const int row = HalfWave ? group * Mw : 0;
    const int feature = row * WIDTH;
    const int wave_tok_offset = wave * Mw;
    const int phys = physical_block_for_app(app);
    const BlockParams& bp = args.blocks[phys];
    const BlockWeightsBF16& bw = args.blocks_bf16[phys];
    const int sk_256 = max(1, min(16, Mw / 256));
    const int sk_768 = max(1, min(8, Mw / 256));

    if constexpr (op == Op::Init) {
        stage_preamble<Paired>(args, Mw);
    } else if constexpr (op == Op::ByteQkvTable) {
        stage_byte_qkv_table(args, smem);
    } else if constexpr (op == Op::ByteQkvGather) {
        stage_byte_qkv_gather(args, wave);
#ifdef HUTTER_L40S_CUTLASS
    } else if constexpr (op == Op::ByteOutResidual) {
        stage_byte_residual(args.attn_O[0], bw.out_w, bp.out_b, args.emb_w, args.x + wave_tok_offset,
                            args.x_mid[0], Mw, smem);
#endif
    } else if constexpr (op == Op::Embed || op == Op::EmbedFullSectors) {
        stage_embed_fwd<op == Op::EmbedFullSectors>(args, wave_tok_offset, Mw);
    } else if constexpr (op == Op::Ln1) {
        stage_layernorm_fwd(
            args.x_in[app], bp.n1_w, bp.n1_b, args.ln1_out[app],
            args.ln1_mean[app], args.ln1_rstd[app], Mw, true
        );
    } else if constexpr (op == Op::Ln1Qkv || op == Op::Ln1QkvReuse ||
                         op == Op::Ln1QkvReuseFullSectors || op == Op::Ln1QkvReusePacked) {
        constexpr bool packed = op == Op::Ln1QkvReusePacked;
        stage_qkv_rope_fwd<true, true, op != Op::Ln1Qkv, packed || op == Op::Ln1QkvReuseFullSectors, packed>(
            nullptr, bw.qkv_w, bp.qkv_b, args.rope_cos, args.rope_sin,
            args.Q[app] + feature, args.K[app] + feature, args.V[app] + feature, W, T, smem, args.x_in[app] + feature,
            bp.n1_w, bp.n1_b, args.ln1_mean[app] + row, args.ln1_rstd[app] + row, args.ln1_out[app] + feature
        );
    } else if constexpr (op == Op::Qkv) {
        stage_qkv_rope_fwd<Paired>(
            args.ln1_out[app], bw.qkv_w, bp.qkv_b, args.rope_cos, args.rope_sin,
            args.Q[app], args.K[app], args.V[app], W, T, smem
        );
    } else if constexpr (op == Op::Attention || op == Op::BalancedAttention || op == Op::BalancedAttentionFullSectors) {
        stage_flash_attn_fwd<op != Op::Attention, op == Op::BalancedAttentionFullSectors>(
            args.Q[app] + feature, args.K[app] + feature, args.V[app] + feature,
            args.attn_O[app] + feature, args.attn_LSE[app] + row * HEADS, W, T, smem
        );
    } else if constexpr (out_residual<op>) {
        stage_out_proj_res_fwd(
            args.attn_O[app] + feature, bw.out_w, bp.out_b, args.x_in[app] + feature, args.x_mid[app] + feature, Mw, smem
        );
    } else if constexpr (op == Op::MlpResidual) {
        float* x_next = (app + 1 < NUM_APPS) ? args.x_in[app + 1] : args.h_final;
        stage_ln2_mlp_res_fwd(
            args.x_mid[app], bp.n2_w, bp.n2_b,
            bw.up_w, bp.up_b, bw.dn_w, bp.dn_b,
            x_next, args.ln2_mean[app], args.ln2_rstd[app], Mw, smem
        );
    } else if constexpr (chained_mlp_rows<op> != 0) {
        float* next = app + 1 < NUM_APPS ? args.x_in[app + 1] : args.h_final;
        constexpr bool fuse_ln2 = op == Op::MlpLn2Onchip128;
        stage_chained_mlp<chained_mlp_rows<op>, op == Op::MlpOnchip128FullSectors || fuse_ln2, fuse_ln2>(
            args.ln2_out[app], bw.up_w, bp.up_b, bw.dn_w, bp.dn_b, args.x_mid[app],
            args.mlp_pre[app], next, Mw, smem, bp.n2_w, bp.n2_b, args.ln2_mean[app], args.ln2_rstd[app]);
    } else if constexpr (op == Op::MlpUpGelu) {
        stage_mlp_up_gelu_fwd(Paired ? args.ln2_out[app] + feature : args.h_norm, bw.up_w, bp.up_b,
                              args.mlp_pre[app] + row * MLP_DIM, args.mlp_dz + row * MLP_DIM, Mw, smem);
    } else if constexpr (op == Op::MlpDownResidual) {
        float* x_next = (app + 1 < NUM_APPS) ? args.x_in[app + 1] : args.h_final;
        stage_mlp_down_res_fwd(args.mlp_dz + row * MLP_DIM, bw.dn_w, bp.dn_b,
                               args.x_mid[app] + feature, x_next + feature, Mw, smem);
    } else if constexpr (op == Op::Head || op == Op::HeadFullSectors || op == Op::HeadPacked) {
        const unsigned int valid_count = atomicAdd(&args.sync->valid_count, 0u);
        const float inv_valid = (valid_count > 0u) ? (1.0f / static_cast<float>(valid_count)) : 0.0f;
        stage_lm_head_ce_fwd<op != Op::Head, op == Op::HeadPacked>(args, wave_tok_offset, Mw, inv_valid, smem);
    } else if constexpr (op == Op::HeadDx || op == Op::HeadDxFullSectors) {
        stage_gemm_a_w_fp32<VOCAB, false, false, op == Op::HeadDxFullSectors>(args.dLogits, args.emb_w_bf16, norm_grad_buffer<Paired>(args), Mw, smem);
    } else if constexpr (op == Op::HeadDw || op == Op::HeadDwFullSectors) {
        stage_gemm_at_b_accum<VOCAB, op == Op::HeadDwFullSectors>(args.dLogits, args.h_norm_final, args.d_emb_w, Mw, sk_256, smem);
    } else if constexpr (op == Op::HeadLnBwd || op == Op::HeadLnBwdPacked) {
        stage_layernorm_bwd_res<op == Op::HeadLnBwdPacked>(
            args.dh, args.dY_bf16, norm_grad_buffer<Paired>(args),
            args.h_final, args.final_mean, args.final_rstd, args.norm_w,
            Mw, false, true
        );
    } else if constexpr (op == Op::Ln2Recompute || op == Op::Ln2Forward ||
                         op == Op::Ln2ForwardFullSectors || op == Op::Ln2ForwardPacked) {
        constexpr bool packed = op == Op::Ln2ForwardPacked;
        stage_layernorm_fwd<false, packed || op == Op::Ln2ForwardFullSectors, packed>(
            args.x_mid[app] + feature, bp.n2_w, bp.n2_b, Paired ? args.ln2_out[app] + feature : args.h_norm,
            args.ln2_mean[app] + row, args.ln2_rstd[app] + row, Mw, op != Op::Ln2Recompute
        );
    } else if constexpr (op == Op::MlpBwd) {
        stage_mlp_bwd_fused(
            args.h_norm, args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w,
            args.d_h_norm, bp.d_up_w, bp.d_dn_w, Mw, smem
        );
    } else if constexpr (op == Op::MlpReady64 || op == Op::MlpReady64Trace) {
        constexpr bool trace = op == Op::MlpReady64Trace;
        unsigned long long* timings = nullptr;
        if constexpr (trace) {
            const int groups = (Mw + 63) / 64;
            timings = args.slab_trace + (static_cast<size_t>(wave) * NUM_APPS + app) * (3 * groups + 1);
        }
        stage_mlp_bwd_fused<true, true, 2, false, false, 4, true, trace>(
            args.ln2_out[app], args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w, nullptr,
            bp.d_up_w, bp.d_dn_w, Mw, smem, args.mlp_dz, args.mlp_pre[app],
            args.slab_counts, args.d_h_norm_bf16, timings
        );
    } else if constexpr (op == Op::MlpDxSlab64) {
        stage_slab_dx_delayed(args.mlp_dz, bw.up_w, args.d_h_norm_bf16, Mw, smem);
    } else if constexpr (op == Op::MlpBwdWarp2Three || op == Op::MlpBwdPark2Three) {
        stage_mlp_bwd_three_consumers<2, op == Op::MlpBwdWarp2Three>(
            args.ln2_out[app], args.dY_bf16, bw.dn_w, bp.d_up_w, bp.d_dn_w,
            Mw, smem, args.mlp_dz, args.mlp_pre[app]
        );
    } else if constexpr (op == Op::MlpBwdDz || op == Op::MlpBwdSaved ||
                         op == Op::MlpBwdRing2 || op == Op::MlpBwdRing3 || op == Op::MlpBwdRing4 ||
                         has_fifth_warp<op>) {
        constexpr int slots = op == Op::MlpBwdRing4 ? 4 :
                              op == Op::MlpBwdRing3 || op == Op::MlpBwdWarp3 ? 3 :
                              op == Op::MlpBwdRing2 || has_fifth_warp<op> ? 2 : 0;
        stage_mlp_bwd_fused<true, op != Op::MlpBwdDz, slots, has_loader_warp<op>, op == Op::MlpBwdPark2>(
            Paired ? args.ln2_out[app] : args.h_norm, args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w,
            args.d_h_norm, bp.d_up_w, bp.d_dn_w, Mw, smem, args.mlp_dz, args.mlp_pre[app]
        );
    } else if constexpr (op == Op::MlpDzGelu) {
        stage_mlp_dz_gelu(args.dY_bf16, bw.dn_w, args.mlp_pre[app], args.mlp_dz, Mw, smem);
    } else if constexpr (op == Op::MlpPanelDx) {
        stage_mlp_panel_dx(args.dY_bf16, bw.dn_w, bw.up_w, args.mlp_pre[app], args.mlp_dz,
                           args.d_h_norm_bf16, Mw, smem);
    } else if constexpr (op == Op::MlpPanelPublish || op == Op::MlpDualDw || op == Op::MlpDualDwRepair ||
                         op == Op::MlpDualDwForce) {
        // These ops use the second template parameter only for timestamp instrumentation.
        constexpr bool trace = Paired;
        const int groups = (Mw + 31) / 32;
        unsigned long long* stamps = nullptr;
        if constexpr (trace) stamps = args.slab_trace + (static_cast<size_t>(wave) * NUM_APPS + app) * (2 * groups + 1);
        // Each visit clears its private flags before forking the consumer stream.
        constexpr unsigned epoch = 1;
        if constexpr (op == Op::MlpPanelPublish) {
            stage_mlp_panel_dx<true, trace>(args.dY_bf16, bw.dn_w, bw.up_w, args.mlp_pre[app], args.mlp_dz,
                                            args.d_h_norm_bf16, Mw, smem, args.slab_counts, epoch, stamps);
        } else {
            constexpr bool repair = op == Op::MlpDualDwRepair;
            if constexpr (repair && trace) {
                if (blockIdx.x == 0 && threadIdx.x == 0) stamps[2 * groups] = args.slab_counts[groups + mlp_dual_dw_tasks(Mw)];
            }
            stage_mlp_ready_dual_dw<!repair, trace, repair, op == Op::MlpDualDwForce>(
                args.dY_bf16, args.ln2_out[app], args.mlp_dz, args.mlp_pre[app], bp.d_up_w, bp.d_dn_w,
                Mw, smem, args.slab_counts, epoch, stamps);
        }
    } else if constexpr (op == Op::MlpDwUp) {
        stage_mlp_dw_partials<MLP_DIM, WIDTH>(args.mlp_dz, args.ln2_out[app], args.mlp_dw_parts, Mw, smem);
    } else if constexpr (op == Op::MlpDwDown) {
        float* down_parts = args.mlp_dw_parts + mlp_dw_splits(Mw) * WIDTH * MLP_DIM;
        stage_mlp_dw_partials<WIDTH, MLP_DIM>(args.dY_bf16, args.mlp_pre[app], down_parts, Mw, smem);
    } else if constexpr (op == Op::MlpDwReduce) {
        stage_mlp_dw_reduce(args.mlp_dw_parts, bp.d_up_w, bp.d_dn_w, Mw);
    } else if constexpr (op == Op::MlpDxOwner) {
        stage_gemm_a_w_fp32<MLP_DIM>(args.mlp_dz, bw.up_w, norm_grad_buffer<Paired>(args), Mw, smem);
#ifdef HUTTER_L40S_CUTLASS
    } else if constexpr (op == Op::MlpDzGelu128) {
        stage_cutlass_dz128(args.dY_bf16, bw.dn_w, args.mlp_pre[app], args.mlp_dz, Mw, smem);
    } else if constexpr (op == Op::MlpDwCutlass128) {
        stage_cutlass_dw128(args.mlp_dz, args.ln2_out[app], args.dY_bf16, args.mlp_pre[app],
                            args.mlp_dw_parts, Mw, smem);
    } else if constexpr (op == Op::MlpGeluDwFused) {
        stage_fused_gelu_dw(args.dY_bf16, bw.dn_w, args.mlp_pre[app], args.ln2_out[app],
                            args.mlp_dz, args.mlp_dw_parts, Mw, smem);
    } else if constexpr (op == Op::MlpDwReduce128) {
        stage_mlp_dw_reduce<128>(args.mlp_dw_parts, bp.d_up_w, bp.d_dn_w, Mw);
    } else if constexpr (op == Op::MlpDxLn2Fused) {
        stage_fused_dx_norm<MLP_DIM, true>(args.mlp_dz, bw.up_w, args.dh, args.dY_bf16,
            args.x_mid[app], args.ln2_mean[app], args.ln2_rstd[app], bp.n2_w, Mw, true, smem);
    } else if constexpr (op == Op::QkvDxLn1Fused) {
        stage_fused_dx_norm<QKV_DIM, true>(args.dQKV, bw.qkv_w, args.dh, args.dY_bf16,
            args.x_in[app], args.ln1_mean[app], args.ln1_rstd[app], bp.n1_w, Mw, app > 0, smem);
    } else if constexpr (op == Op::ByteQkvDxLn1Fused) {
        stage_fused_dx_norm<QKV_DIM, true, true>(args.dQKV, bw.qkv_w, args.dh, args.dY_bf16, args.emb_w,
            args.ln1_mean[0], args.ln1_rstd[0], bp.n1_w, Mw, false, smem, args.x + wave_tok_offset);
    } else if constexpr (op == Op::HeadDxLnFused) {
        stage_fused_dx_norm<VOCAB, false>(args.dLogits, args.emb_w_bf16, args.dh, args.dY_bf16,
            args.h_final, args.final_mean, args.final_rstd, args.norm_w, Mw, true, smem);
    } else if constexpr (op == Op::QkvDxCutlass128) {
        constexpr int columns = WIDTH / 128;
        stage_cutlass_dx_tile<128, QKV_DIM>(args.dQKV, bw.qkv_w, args.d_h_norm_bf16, Mw,
                                             blockIdx.x / columns, blockIdx.x % columns, smem);
    } else if constexpr (cutlass_dx_op<op>) {
        constexpr int tile = dx_tile<op>;
        constexpr int columns = WIDTH / tile;
        stage_cutlass_dx_tile<tile>(args.mlp_dz, bw.up_w, args.d_h_norm_bf16, Mw,
                                    blockIdx.x / columns, blockIdx.x % columns, smem);
#endif
    } else if constexpr (op == Op::Ln2Bwd || op == Op::Ln2BwdPacked) {
        stage_layernorm_bwd_res<op == Op::Ln2BwdPacked>(
            args.dh, args.dY_bf16, norm_grad_buffer<Paired>(args),
            args.x_mid[app], args.ln2_mean[app], args.ln2_rstd[app], bp.n2_w,
            Mw, true, true
        );
    } else if constexpr (op == Op::OutBwd || op == Op::OutBwdPacked) {
        stage_out_proj_bwd_d<op == Op::OutBwdPacked>(
            args.dY_bf16, bw.out_w, args.attn_O[app], args.dO, args.attn_D,
            W, T, smem
        );
    } else if constexpr (op == Op::OutDw || op == Op::OutDwFullSectors) {
        stage_gemm_at_b_accum<WIDTH, op == Op::OutDwFullSectors>(args.dY_bf16, args.attn_O[app], bp.d_out_w, Mw, sk_256, smem);
    } else if constexpr (op == Op::AttnBwd || op == Op::AttnBwdLegacy || op == Op::AttnBwdKVOnly ||
                         op == Op::BalancedAttnBwdKV || op == Op::BalancedAttnBwdKVFullSectors ||
                         op == Op::BalancedAttnBwdKVPacked || op == Op::BalancedAttnBwdKVPrefetch) {
        constexpr bool prefetch = op == Op::BalancedAttnBwdKVPrefetch;
        constexpr bool packed = op == Op::BalancedAttnBwdKVPacked || prefetch;
        constexpr bool full_sectors = packed || op == Op::BalancedAttnBwdKVFullSectors;
        stage_flash_attn_bwd<op != Op::AttnBwdLegacy, op == Op::AttnBwd || op == Op::AttnBwdLegacy,
                             full_sectors || op == Op::BalancedAttnBwdKV, full_sectors, packed, prefetch>(
            args.Q[app], args.K[app], args.V[app], args.dO, args.attn_LSE[app], args.attn_D,
            args.dQ_fp32, args.dK, args.dV, W, T, smem,
            args.dQKV, args.rope_cos, args.rope_sin
        );
    } else if constexpr (op == Op::AttnBwdQueryOwner || op == Op::BalancedAttnBwdQ ||
                         op == Op::BalancedAttnBwdQFullSectors || op == Op::BalancedAttnBwdQPacked) {
        constexpr bool packed = op == Op::BalancedAttnBwdQPacked;
        stage_flash_attn_bwd_query_owner<op != Op::AttnBwdQueryOwner, packed || op == Op::BalancedAttnBwdQFullSectors, packed>(
            args.Q[app], args.K[app], args.V[app], args.dO, args.attn_LSE[app], args.attn_D,
            args.rope_cos, args.rope_sin, args.dQKV, W, T, smem
        );
    } else if constexpr (op == Op::RopeBwd || op == Op::RopeBwdLegacy) {
        stage_rope_bwd_pack<op == Op::RopeBwd>(
            args.dQ_fp32, args.dK, args.dV, args.rope_cos, args.rope_sin,
            args.dQKV, W, T
        );
    } else if constexpr (op == Op::QkvDx) {
        stage_gemm_a_w_fp32<QKV_DIM>(args.dQKV, bw.qkv_w, norm_grad_buffer<Paired>(args), Mw, smem);
    } else if constexpr (op == Op::QkvDw || op == Op::QkvDwFullSectors) {
        stage_gemm_at_b_accum<QKV_DIM, op == Op::QkvDwFullSectors>(args.dQKV, args.ln1_out[app], bp.d_qkv_w, Mw, sk_768, smem);
    } else if constexpr (op == Op::Ln1Bwd || op == Op::Ln1BwdPacked) {
        stage_layernorm_bwd_res<op == Op::Ln1BwdPacked>(
            args.dh, args.dY_bf16, norm_grad_buffer<Paired>(args),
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
template <Schedule S, bool FromBytes = false, class Emit>
__host__ __device__ inline void forward_visit(Emit& emit, int wave, int app) {
    constexpr bool Paired = S >= Schedule::Paired;
    constexpr bool Split = S >= Schedule::Split;
    constexpr bool coalesce = full_sector_attention(S);
    constexpr bool packed = packed_norm_rope(S);
    if constexpr (FromBytes) {
        emit.template byte_qkv_forward<S>(wave);
    } else if constexpr (fused_ln1_qkv<S>) {
        emit.template run<packed ? Op::Ln1QkvReusePacked : coalesce ? Op::Ln1QkvReuseFullSectors :
                          S == Schedule::PairedRing2LnQkv ? Op::Ln1Qkv : Op::Ln1QkvReuse, Paired>(wave, app);
    } else {
        emit.template run<Op::Ln1>(wave, app);
        emit.template run<Op::Qkv, Paired>(wave, app);
    }
    emit.template run<coalesce ? Op::BalancedAttentionFullSectors : Split ? Op::BalancedAttention : Op::Attention>(wave, app);
    emit.template run<FromBytes ? Op::ByteOutResidual : full_sector_dense(S) ? Op::OutResidualFullSectors : Op::OutResidual>(wave, app);
    if constexpr (Split) {
        if constexpr (!fused_ln2_mlp_schedule(S)) {
            constexpr Op ln2 = packed ? Op::Ln2ForwardPacked : full_sector_dense(S) ? Op::Ln2ForwardFullSectors : Op::Ln2Forward;
            emit.template run<ln2, Paired>(wave, app);
        }
        if constexpr (onchip_mlp(S)) {
            emit.template run<chained_mlp_op(S)>(wave, app);
        } else {
            emit.template run<Op::MlpUpGelu, Paired>(wave, app);
            emit.template run<Op::MlpDownResidual>(wave, app);
        }
    } else {
        emit.template run<Op::MlpResidual>(wave, app);
    }
}

#pragma nv_exec_check_disable
template <Schedule S, class Emit>
__host__ __device__ inline void training_program(Emit& emit, int waves) {
    constexpr bool Paired = S >= Schedule::Paired;
    constexpr bool Split = S >= Schedule::Split;
    constexpr bool coalesce = full_sector_attention(S);
    constexpr bool packed = packed_norm_rope(S);
    constexpr bool fused_dx = fused_dx_schedule(S);
    emit.template run<Op::Init, Paired>(0, 0);
    if constexpr (S == Schedule::LoopByteQkv) emit.template run<Op::ByteQkvTable>(0, 0);
    for (int wave = 0; wave < waves; ++wave) {
        if constexpr (!byte_qkv_schedule(S)) {
            emit.template run<full_sector_dense(S) ? Op::EmbedFullSectors : Op::Embed>(wave, 0);
        }
        if constexpr (loop_group_schedule(S)) {
            emit.template loop_forward<S>(wave);
        } else {
            for (int app = 0; app < NUM_APPS; ++app) forward_visit<S>(emit, wave, app);
        }
        emit.template run<packed ? Op::HeadPacked : coalesce ? Op::HeadFullSectors : Op::Head>(wave, 0);
        if constexpr (!fused_dx) {
            emit.template run<coalesce ? Op::HeadDxFullSectors : Op::HeadDx, Paired>(wave, 0);
        }
        emit.template run<coalesce ? Op::HeadDwFullSectors : Op::HeadDw>(wave, 0);
        emit.template run<fused_dx ? Op::HeadDxLnFused : packed ? Op::HeadLnBwdPacked : Op::HeadLnBwd, Paired>(wave, 0);
        for (int app = NUM_APPS - 1; app >= 0; --app) {
            if constexpr (dual_dw_schedule(S)) {
                emit.template dual_dw<S>(wave, app);
            } else if constexpr (wide_mlp_dw(S)) {
                if constexpr (S == Schedule::LoopGeluDw) {
                    emit.template run<Op::MlpGeluDwFused>(wave, app);
                } else {
                    emit.template run<wide_mlp_dz(S) ? Op::MlpDzGelu128 : Op::MlpDzGelu>(wave, app);
                    emit.template run<Op::MlpDwCutlass128>(wave, app);
                }
                emit.template run<Op::MlpDwReduce128>(wave, app);
            } else if constexpr (S == Schedule::Retiled || panel_dx_schedule(S)) {
                emit.template run<S == Schedule::PairedPanelDx ? Op::MlpPanelDx : Op::MlpDzGelu>(wave, app);
                if constexpr (S == Schedule::PairedPanelSplit) emit.template run<Op::MlpDxOwner, Paired>(wave, app);
                emit.template run<Op::MlpDwUp>(wave, app);
                emit.template run<Op::MlpDwDown>(wave, app);
                emit.template run<Op::MlpDwReduce>(wave, app);
            } else if constexpr (queued_schedule<S>) {
                constexpr Op op = S == Schedule::LoopQueue64CutlassTrace ? Op::MlpQueue64CutlassTrace :
                                  S == Schedule::LoopQueue64Cutlass ? Op::MlpQueue64Cutlass :
                                  queue64_traced(S) ? Op::MlpQueue64Trace :
                                  S == Schedule::PairedQueue64Late ? Op::MlpQueue64Late : Op::MlpQueue64;
                emit.template run<op, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedReady64 || S == Schedule::PairedReady64Trace) {
                emit.template run<S == Schedule::PairedReady64 ? Op::MlpReady64 : Op::MlpReady64Trace, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedRing2 || S == Schedule::PairedLate64 || fused_ln1_qkv<S>) {
                emit.template run<Op::MlpBwdRing2, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedRing3) {
                emit.template run<Op::MlpBwdRing3, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedRing4) {
                emit.template run<Op::MlpBwdRing4, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedWarp2) {
                emit.template run<Op::MlpBwdWarp2, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedWarp3) {
                emit.template run<Op::MlpBwdWarp3, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedPark2) {
                emit.template run<Op::MlpBwdPark2, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedWarp2Occ) {
                emit.template run<Op::MlpBwdWarp2Occ, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedWarp2Three) {
                emit.template run<Op::MlpBwdWarp2Three, Paired>(wave, app);
            } else if constexpr (S == Schedule::PairedPark2Three) {
                emit.template run<Op::MlpBwdPark2Three, Paired>(wave, app);
            } else {
                if constexpr (!Paired) emit.template run<Op::Ln2Recompute>(wave, app);
                if constexpr (S >= Schedule::OwnerDx) {
                    emit.template run<Split ? Op::MlpBwdSaved : Op::MlpBwdDz, Paired>(wave, app);
                } else {
                    emit.template run<Op::MlpBwd>(wave, app);
                }
            }
            if constexpr (S == Schedule::PairedLate64) {
                emit.template run<Op::MlpDxSlab64, Paired>(wave, app);
            } else if constexpr (fused_dx) {
                emit.template run<Op::MlpDxLn2Fused, Paired>(wave, app);
            } else if constexpr (standalone_cutlass_dx(S)) {
                emit.template run<S == Schedule::LoopDx64 ? Op::MlpDxCutlass64 : Op::MlpDxCutlass128, Paired>(wave, app);
            } else if constexpr (S >= Schedule::OwnerDx && !queued_schedule<S> && !panel_dx_schedule(S) && !dual_dw_schedule(S) &&
                                 S != Schedule::PairedReady64 && S != Schedule::PairedReady64Trace) {
                emit.template run<Op::MlpDxOwner, Paired>(wave, app);
            }
            if constexpr (!fused_dx) emit.template run<packed ? Op::Ln2BwdPacked : Op::Ln2Bwd, Paired>(wave, app);
            emit.template run<packed ? Op::OutBwdPacked : Op::OutBwd>(wave, app);
            emit.template run<coalesce ? Op::OutDwFullSectors : Op::OutDw>(wave, app);
            if constexpr (S >= Schedule::Combined) {
                constexpr Op kv = S == Schedule::LoopKvPrefetch ? Op::BalancedAttnBwdKVPrefetch :
                                  packed ? Op::BalancedAttnBwdKVPacked : coalesce ? Op::BalancedAttnBwdKVFullSectors :
                                  Split ? Op::BalancedAttnBwdKV : Op::AttnBwdKVOnly;
                constexpr Op q = packed ? Op::BalancedAttnBwdQPacked : coalesce ? Op::BalancedAttnBwdQFullSectors :
                                 Split ? Op::BalancedAttnBwdQ : Op::AttnBwdQueryOwner;
                emit.template run<kv>(wave, app);
                emit.template run<q>(wave, app);
            } else {
                emit.template run<Op::AttnBwd>(wave, app);
                emit.template run<Op::RopeBwd>(wave, app);
            }
            if constexpr (!fused_dx) emit.template run<wide_qkv_dx(S) ? Op::QkvDxCutlass128 : Op::QkvDx, Paired>(wave, app);
            emit.template run<coalesce ? Op::QkvDwFullSectors : Op::QkvDw>(wave, app);
            if constexpr (byte_qkv_schedule(S)) {
                if (app == 0) emit.template run<Op::ByteQkvDxLn1Fused, Paired>(wave, app);
                else emit.template run<Op::QkvDxLn1Fused, Paired>(wave, app);
            } else {
                emit.template run<fused_dx ? Op::QkvDxLn1Fused : packed ? Op::Ln1BwdPacked : Op::Ln1Bwd, Paired>(wave, app);
            }
        }
        emit.template run<Op::EmbedBwd>(wave, 0);
    }
    emit.template run<Op::MeanLoss>(0, 0);
}

struct PersistentEmitter {
    const MegakernelArgs& args;
    uint8_t* smem;

    template <Op op, bool Paired = false>
    __device__ __forceinline__ void run(int wave, int app) const {
        execute_op<op, Paired>(args, wave, app, smem);
        if constexpr (op != Op::MeanLoss) {
            cooperative_groups::this_grid().sync();
        }
    }
};

template <Schedule S = Schedule::Original>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void looped_rope_l40s_megakernel(const __grid_constant__ MegakernelArgs args) {
    extern __shared__ __align__(16) uint8_t smem[];
    PersistentEmitter emit{args, smem};
    training_program<S>(emit, args.batch_size / args.wave_size);
}

template <Op op, bool Paired = false>
__global__ __launch_bounds__(staged_threads<op>, staged_min_blocks<op>)
void staged_kernel(const __grid_constant__ MegakernelArgs args, int wave, int app) {
    extern __shared__ __align__(16) uint8_t smem[];
    execute_op<op, Paired>(args, wave, app, smem);
}

// Each y-plane owns complete sequences. Stage helpers stripe their local rows over x.
template <Op op, bool Paired>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void loop_group_kernel(const __grid_constant__ MegakernelArgs args, int app_a, int app_b, int first_group) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int app = blockIdx.y == 0 ? app_a : app_b;
    execute_op<op, Paired, true>(args, 0, app, smem, first_group + blockIdx.y);
}

// The two groups visit the same physical weights, and each keeps the saves of its own logical visit.
template <Op op, bool Wide = false>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void loop_shared_projection(const __grid_constant__ MegakernelArgs args, int a, int b) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int rows = (args.wave_size / 2) * args.seq_len;
    const int feature = rows * WIDTH;
    const int mlp = rows * MLP_DIM;
    const int phys = physical_block_for_app(a);
    const auto& w = args.blocks_bf16[phys];
    const auto& p = args.blocks[phys];
    if constexpr (out_residual<op>) {
        stage_stagger_residual<WIDTH, Wide, op == Op::OutResidualFullSectors>(
            args.attn_O[a], args.attn_O[b] + feature, w.out_w, p.out_b,
            args.x_in[a], args.x_in[b] + feature, args.x_mid[a], args.x_mid[b] + feature, rows, smem);
    } else if constexpr (op == Op::MlpUpGelu) {
        stage_stagger_mlp_up<Wide>(
            args.ln2_out[a], args.ln2_out[b] + feature, w.up_w, p.up_b,
            args.mlp_pre[a], args.mlp_pre[b] + mlp, args.mlp_dz, args.mlp_dz + mlp, rows, smem);
    } else {
        static_assert(op == Op::MlpDownResidual);
        float* next_a = a + 1 < NUM_APPS ? args.x_in[a + 1] : args.h_final;
        float* next_b = b + 1 < NUM_APPS ? args.x_in[b + 1] : args.h_final;
        stage_stagger_residual<MLP_DIM, Wide>(
            args.mlp_dz, args.mlp_dz + mlp, w.dn_w, p.dn_b,
            args.x_mid[a], args.x_mid[b] + feature, next_a, next_b + feature, rows, smem);
    }
}

// Independent producer and consumer blocks. A cooperative launch bounds the
// grid so consumers waiting for a ticket cannot prevent producers from running.
template <Op op>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void queued_mlp_handoff(const __grid_constant__ MegakernelArgs args, int wave, int app, int producers) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr bool trace = traced_queue_op<op>;
    const int rows = args.wave_size * args.seq_len;
    const int groups = (rows + 63) / 64;
    unsigned* tail = args.slab_counts + groups;
    unsigned* ids = tail + 1;
    unsigned long long* timings = nullptr;
    if constexpr (trace) {
        timings = args.slab_trace + (static_cast<size_t>(wave) * NUM_APPS + app) * (15 * groups + 1);
    }
    const int phys = physical_block_for_app(app);
    const auto& bp = args.blocks[phys];
    const auto& bw = args.blocks_bf16[phys];
    if (static_cast<int>(blockIdx.x) < producers) {
        stage_mlp_bwd_fused<true, true, 2, false, false, 4, true, trace, true>(
            args.ln2_out[app], args.dY_bf16, bw.up_w, bp.up_b, bw.dn_w, nullptr, bp.d_up_w, bp.d_dn_w,
            rows, smem, args.mlp_dz, args.mlp_pre[app], args.slab_counts, args.d_h_norm_bf16, timings,
            tail, ids, producers
        );
    }
    if constexpr (op == Op::MlpQueue64Late) cooperative_groups::this_grid().sync();
    if (static_cast<int>(blockIdx.x) >= producers) {
        stage_slab_queue_dx<trace, cutlass_consumer<op>>(
            args.mlp_dz, bw.up_w, args.d_h_norm_bf16, rows, smem, ids,
            static_cast<int>(blockIdx.x) - producers, static_cast<int>(gridDim.x) - producers, timings);
    }
}

namespace {
template <Op op>
std::pair<int, int> queue_occupancy() {
    auto kernel = queued_mlp_handoff<op>;
    check_cuda(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared), "queue64 shared-memory carveout");
    int blocks_per_sm = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, BLOCK_THREADS,
                                                             MEGAKERNEL_SMEM_BYTES), "queue64 occupancy");
    cudaFuncAttributes attr{};
    check_cuda(cudaFuncGetAttributes(&attr, kernel), "queue64 kernel attributes");
    return {blocks_per_sm, attr.numRegs};
}

struct QueueDevice {
    int sms;
    std::pair<int, int> early, late, trace;
#ifdef HUTTER_L40S_CUTLASS
    std::pair<int, int> cutlass, cutlass_trace;
#endif
};

QueueDevice queue_device() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "queue64 current device");
    static std::mutex mutex;
    static std::unordered_map<int, QueueDevice> devices;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = devices.find(device);
    if (it == devices.end()) {
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, device), "queue64 device properties");
        if (!prop.cooperativeLaunch) throw std::runtime_error("queue64 requires cooperative launch");
        QueueDevice info{prop.multiProcessorCount, queue_occupancy<Op::MlpQueue64>(),
                         queue_occupancy<Op::MlpQueue64Late>(), queue_occupancy<Op::MlpQueue64Trace>()};
#ifdef HUTTER_L40S_CUTLASS
        info.cutlass = queue_occupancy<Op::MlpQueue64Cutlass>();
        info.cutlass_trace = queue_occupancy<Op::MlpQueue64CutlassTrace>();
#endif
        it = devices.emplace(device, info).first;
    }
    return it->second;
}

// Keep complete teams of four consumers (one 64x64 output quadrant each)
// and complete producer cohorts of 32 expansion bands when capacity permits.
std::pair<int, int> queue_grid(const QueueDevice& d, bool trace, bool cutlass = false) {
    int residency = std::min(d.early.first, d.late.first);
    if (trace) residency = std::min(residency, d.trace.first);
#ifdef HUTTER_L40S_CUTLASS
    if (cutlass) {
        residency = std::min(residency, d.cutlass.first);
        if (trace) residency = std::min(residency, d.cutlass_trace.first);
    }
#endif
    const int grid = (residency * d.sms / 4) * 4;
    if (grid < 8) throw std::runtime_error("queue64 requires at least eight resident blocks");
    const int producers = std::max(4, (3 * grid / 4 / 32) * 32);
    return {grid, producers};
}
}  // namespace

std::map<std::string, QueueKernelResources> queue64_launch_resources() {
    const auto d = queue_device();
    auto describe = [&](std::pair<int, int> occ, bool trace, bool cutlass = false) -> QueueKernelResources {
        const auto [grid, producers] = queue_grid(d, trace, cutlass);
        return {occ.first, occ.second, MEGAKERNEL_SMEM_BYTES, grid, producers, grid - producers};
    };
    std::map<std::string, QueueKernelResources> resources{
        {"early", describe(d.early, false)}, {"late", describe(d.late, false)}, {"trace", describe(d.trace, true)}};
#ifdef HUTTER_L40S_CUTLASS
    resources["cutlass"] = describe(d.cutlass, false, true);
    resources["cutlass_trace"] = describe(d.cutlass_trace, true, true);
#endif
    return resources;
}

namespace {
struct DwFork {
    const int device;
    int sms = 0;
    cudaStream_t side = nullptr;
    cudaEvent_t start = nullptr, done = nullptr;

    explicit DwFork(int dev) : device(dev) {
        check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "dual dW SM count");
        try {
            check_cuda(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "dual dW side stream");
            check_cuda(cudaEventCreateWithFlags(&start, cudaEventDisableTiming), "dual dW fork event");
            check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "dual dW join event");
        } catch (...) {
            destroy();
            throw;
        }
    }
    DwFork(const DwFork&) = delete;
    DwFork& operator=(const DwFork&) = delete;
    void destroy() noexcept {
        if (start) cudaEventDestroy(start);
        if (done) cudaEventDestroy(done);
        if (side) cudaStreamDestroy(side);
    }
    ~DwFork() {
        int current;
        if (cudaGetDevice(&current) != cudaSuccess) return;
        if (current != device && cudaSetDevice(device) != cudaSuccess) return;
        destroy();
        if (current != device) cudaSetDevice(current);
    }
};

// Each calling thread, device and origin stream has an independent capture branch.
DwFork& dw_fork(cudaStream_t origin) {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "dual dW current device");
    thread_local std::map<std::pair<int, uintptr_t>, DwFork> branches;
    auto key = std::make_pair(device, reinterpret_cast<uintptr_t>(origin));
    return branches.try_emplace(key, device).first->second;
}
int dw_producer_grid(int sms) { return sms + sms / 3; }
int dw_consumer_grid(int sms) { return std::max(1, std::min(64, sms / 2)); }

int byte_qkv_resident_grid() {
    int device;
    check_cuda(cudaGetDevice(&device), "byte QKV current device");
    static std::mutex mutex;
    static std::unordered_map<int, int> capacity;
    std::lock_guard<std::mutex> lock(mutex);
    if (auto it = capacity.find(device); it != capacity.end()) return it->second;
    check_cuda(cudaFuncSetAttribute(byte_qkv_build_gather, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   LN1_QKV_SMEM_BYTES), "byte QKV shared memory");
    int sms, blocks_per_sm;
    check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "byte QKV SM count");
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, byte_qkv_build_gather,
                                                            BLOCK_THREADS, LN1_QKV_SMEM_BYTES),
               "byte QKV cooperative occupancy");
    if (blocks_per_sm < 1) throw std::runtime_error("No resident blocks for byte QKV build and gather");
    return capacity.emplace(device, blocks_per_sm * sms).first->second;
}
}  // namespace

struct StagedEmitter {
    const MegakernelArgs& args;
    int grid;
    cudaStream_t stream;
    DwFork* branch = nullptr;

    template <Schedule S>
    void byte_qkv_forward(int wave) const {
        if constexpr (cooperative_byte_qkv_schedule(S)) {
            if (wave == 0) {
                const int gather_tiles = (args.wave_size * args.seq_len + 31) / 32;
                const int blocks = std::min(byte_qkv_resident_grid(), std::max(BYTE_QKV_TABLE_TILES, gather_tiles));
                void* params[] = {const_cast<MegakernelArgs*>(&args)};
                check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(byte_qkv_build_gather),
                                                       dim3(blocks), dim3(BLOCK_THREADS), params,
                                                       LN1_QKV_SMEM_BYTES, stream), "byte QKV build and gather");
                return;
            }
        }
        run<Op::ByteQkvGather>(wave, 0);
    }

    template <Schedule S>
    struct ForwardGroups {
        const StagedEmitter& full;
        int first_group;
        int partner_app;  // -1 for the leading and trailing single-group visits.

        template <Op op, bool Paired = false>
        void run(int wave, int app) const {
            if constexpr (S != Schedule::LoopStaggerSeparate &&
                          (out_residual<op> || op == Op::MlpUpGelu || op == Op::MlpDownResidual)) {
                if (partner_app >= 0) {
                    constexpr bool Wide = wide_projections(S) ||
                        (out_residual<op> &&
                         (S == Schedule::LoopWideQkvOut || S == Schedule::LoopWideQkvOutDwDz || onchip_mlp(S)));
                    constexpr size_t smem = Wide ? WIDE_PROJECTION_SMEM_BYTES : STAGGER_PROJECTION_SMEM_BYTES;
                    int blocks = full.grid;
                    if constexpr (Wide) {
                        constexpr int columns = op == Op::MlpUpGelu ? MLP_DIM : WIDTH;
                        const int rows = full.args.wave_size * full.args.seq_len;
                        blocks = ((rows + 127) / 128) * (columns / 128);
                    }
                    loop_shared_projection<op, Wide><<<blocks, BLOCK_THREADS, smem, full.stream>>>(
                        full.args, app, partner_app);
                    check_cuda(cudaGetLastError(), "shared loop projection launch");
                    return;
                }
            }
            if constexpr (onchip_mlp(S)) {
                full.run<op, Paired>(wave, app);
            } else {
                if (partner_app == app) {
                    full.run<op, Paired>(wave, app);
                    return;
                }
                const int groups = partner_app >= 0 ? 2 : 1;
                const dim3 blocks((full.grid + groups - 1) / groups, groups);
                loop_group_kernel<op, Paired><<<blocks, BLOCK_THREADS, staged_smem_bytes<op>, full.stream>>>(
                    full.args, app, partner_app, first_group);
                check_cuda(cudaGetLastError(), "loop group launch");
            }
        }
    };

    template <Schedule S>
    void loop_forward(int wave) const {
        using Groups = ForwardGroups<S>;
        constexpr bool share_all = S == Schedule::LoopAllVisitsShared || all_visits_queue(S) || standalone_cutlass_dx(S);
        if constexpr (S == Schedule::LoopSameVisitShared || share_all) {
            constexpr bool from_bytes = byte_qkv_schedule(S);
            if constexpr (from_bytes) forward_visit<S, true>(*this, wave, 0);
            for (int app = from_bytes ? 1 : 0; app < NUM_APPS; ++app) {
                if (share_all || app == 1 || app == 2) {
                    Groups both{*this, 0, app};
                    forward_visit<S>(both, wave, app);
                } else {
                    forward_visit<S>(*this, wave, app);
                }
            }
        } else {
            forward_visit<S>(*this, wave, 0);
            Groups leader{*this, 0, -1};
            Groups trailer{*this, 1, -1};
            for (int app = 1; app <= 2; ++app) forward_visit<S>(leader, wave, app);
            for (int app = 3; app <= 4; ++app) {
                Groups both{*this, 0, app - 2};
                forward_visit<S>(both, wave, app);
            }
            for (int app = 3; app <= 4; ++app) forward_visit<S>(trailer, wave, app);
            forward_visit<S>(*this, wave, 5);
        }
    }

    template <Schedule S>
    void dual_dw(int wave, int app) const {
        constexpr bool trace = dual_dw_traced(S);
        constexpr bool late = S == Schedule::PairedDwLate || S == Schedule::PairedDwLateTrace;
        constexpr Op consumer = S == Schedule::PairedDwForceTrace ? Op::MlpDualDwForce : Op::MlpDualDw;
        const int rows = args.wave_size * args.seq_len;
        const int groups = (rows + 31) / 32;
        const int producers = std::min(groups, dw_producer_grid(branch->sms));
        const int consumers = std::min(mlp_dual_dw_tasks(rows), dw_consumer_grid(branch->sms));
        const size_t flags = groups + mlp_dual_dw_tasks(rows) + 1;
        check_cuda(cudaMemsetAsync(args.slab_counts, 0, flags * sizeof(unsigned), stream), "dual dW flags");
        if constexpr (!late) check_cuda(cudaEventRecord(branch->start, stream), "dual dW early fork");
        staged_kernel<Op::MlpPanelPublish, trace><<<producers, BLOCK_THREADS, MLP_PANEL_DX_SMEM_BYTES, stream>>>(args, wave, app);
        check_cuda(cudaGetLastError(), "dual dW panel producer");
        if constexpr (late) check_cuda(cudaEventRecord(branch->start, stream), "dual dW delayed fork");
        check_cuda(cudaStreamWaitEvent(branch->side, branch->start, 0), "dual dW side wait");
        staged_kernel<consumer, trace><<<consumers, BLOCK_THREADS, MLP_DUAL_DW_SMEM_BYTES, branch->side>>>(args, wave, app);
        check_cuda(cudaGetLastError(), "dual dW accumulation");
        check_cuda(cudaEventRecord(branch->done, branch->side), "dual dW side done");
        check_cuda(cudaStreamWaitEvent(stream, branch->done, 0), "dual dW join");
        // Submitting a kernel never guarantees concurrence with another stream.
        // Finish any abandoned, uncommitted tasks after both branches have joined.
        staged_kernel<Op::MlpDualDwRepair, trace><<<consumers, BLOCK_THREADS, MLP_DUAL_DW_SMEM_BYTES, stream>>>(args, wave, app);
        check_cuda(cudaGetLastError(), "dual dW deferred tasks");
    }

    template <Op op, bool Paired = false>
    void run(int wave, int app) const {
        if constexpr (op == Op::MlpQueue64 || op == Op::MlpQueue64Late || traced_queue_op<op> || cutlass_consumer<op>) {
            const int groups = (args.wave_size * args.seq_len + 63) / 64;
            check_cuda(cudaMemsetAsync(args.slab_counts, 0, (2 * groups + 1) * sizeof(unsigned), stream),
                       "cudaMemsetAsync(queue64 counters, tail, IDs)");
            auto [blocks, producers] = queue_grid(queue_device(), traced_queue_op<op>, cutlass_consumer<op>);
            void* params[] = {const_cast<MegakernelArgs*>(&args), &wave, &app, &producers};
            check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(queued_mlp_handoff<op>),
                                                   dim3(blocks), dim3(BLOCK_THREADS), params, MEGAKERNEL_SMEM_BYTES, stream),
                       "queue64 cooperative launch");
        } else {
            if constexpr (op == Op::MlpReady64 || op == Op::MlpReady64Trace) {
                const int groups = (args.wave_size * args.seq_len + 63) / 64;
                check_cuda(cudaMemsetAsync(args.slab_counts, 0, groups * sizeof(unsigned), stream),
                           "cudaMemsetAsync(slab counters)");
            }
            int blocks = grid;
            if constexpr (op == Op::ByteQkvTable) blocks = BYTE_QKV_TABLE_TILES;
            if constexpr (op == Op::ByteQkvGather) blocks = std::min(512, (args.wave_size * args.seq_len + 31) / 32);
            if constexpr (op == Op::ByteOutResidual) blocks = ((args.wave_size * args.seq_len + 127) / 128) * (WIDTH / 128);
            if constexpr (chained_mlp_rows<op> != 0) {
                blocks = (args.wave_size * args.seq_len + chained_mlp_rows<op> - 1) / chained_mlp_rows<op>;
            }
            if constexpr (cutlass_dx_op<op>) blocks = dx_grid<op>(args.wave_size * args.seq_len);
#ifdef HUTTER_L40S_CUTLASS
            if constexpr (fused_dx_norm<op>) {
                blocks = 1 + (args.wave_size * args.seq_len - 1) / FUSED_DX_NORM_ROWS;
            }
            if constexpr (op == Op::MlpDwCutlass128) blocks = cutlass_dw128_blocks(args.wave_size * args.seq_len);
            if constexpr (op == Op::MlpGeluDwFused) blocks = fused_gelu_dw_blocks(args.wave_size * args.seq_len);
            if constexpr (op == Op::MlpDzGelu128) {
                blocks = ((args.wave_size * args.seq_len + 127) / 128) * (MLP_DIM / 128);
            }
#endif
            staged_kernel<op, Paired><<<static_cast<unsigned int>(blocks), staged_threads<op>, staged_smem_bytes<op>, stream>>>(
                args, wave, app
            );
            check_cuda(cudaGetLastError(), "staged_kernel launch");
        }
    }
};

// -----------------------------------------------------------------------------
// Host-side workspace layout & cooperative kernel launcher
// -----------------------------------------------------------------------------

namespace {

inline size_t align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

// A null base measures exactly the same layout used for a live launch.
size_t layout_workspace(MegakernelArgs& args, uint8_t* base, Schedule schedule) {
    const bool paired = schedule >= Schedule::Paired;
    const size_t Mw = static_cast<size_t>(args.wave_size) * static_cast<size_t>(args.seq_len);
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* ptr = base ? base + off : nullptr;
        off = align256(off + bytes);
        return ptr;
    };

    args.sync = reinterpret_cast<PersistentSync*>(alloc(sizeof(PersistentSync)));
    const bool byte_qkv = byte_qkv_schedule(schedule);
    if (byte_qkv) {
        args.byte_qkv = reinterpret_cast<__nv_bfloat16*>(alloc(VOCAB * QKV_DIM * sizeof(__nv_bfloat16)));
        args.byte_ln = reinterpret_cast<__nv_bfloat16*>(alloc(VOCAB * WIDTH * sizeof(__nv_bfloat16)));
        args.byte_mean = reinterpret_cast<float*>(alloc(VOCAB * sizeof(float)));
        args.byte_rstd = reinterpret_cast<float*>(alloc(VOCAB * sizeof(float)));
    }
    args.emb_w_bf16 = reinterpret_cast<__nv_bfloat16*>(alloc(VOCAB * WIDTH * sizeof(__nv_bfloat16)));
    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        args.blocks_bf16[b].qkv_w = reinterpret_cast<__nv_bfloat16*>(alloc(QKV_DIM * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].out_w = reinterpret_cast<__nv_bfloat16*>(alloc(WIDTH * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].up_w = reinterpret_cast<__nv_bfloat16*>(alloc(MLP_DIM * WIDTH * sizeof(__nv_bfloat16)));
        args.blocks_bf16[b].dn_w = reinterpret_cast<__nv_bfloat16*>(alloc(WIDTH * MLP_DIM * sizeof(__nv_bfloat16)));
    }
    for (int app = 0; app < NUM_APPS; ++app) {
        args.x_in[app] = byte_qkv && app == 0 ? nullptr : reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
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
        if (paired) {
            args.ln2_out[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
        }
        if (schedule >= Schedule::Split) {
            args.mlp_pre[app] = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * MLP_DIM * sizeof(__nv_bfloat16)));
        }
    }
    args.h_final = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    args.h_norm_final = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.final_mean = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));
    args.final_rstd = reinterpret_cast<float*>(alloc(Mw * sizeof(float)));

    if (!paired) {
        args.h_norm = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    }
    args.dh = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    args.dY_bf16 = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.dO = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    args.attn_D = reinterpret_cast<float*>(
        alloc(static_cast<size_t>(args.wave_size) * HEADS * args.seq_len * sizeof(float))
    );
    if (schedule < Schedule::Combined) {
        args.dQ_fp32 = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    } else {
        args.dQ_fp32 = nullptr;
    }
    size_t packed_bytes = Mw * QKV_DIM * sizeof(__nv_bfloat16);
    const bool separate_mlp_dw = schedule == Schedule::Retiled || panel_dx_schedule(schedule) || wide_mlp_dw(schedule);
    if (separate_mlp_dw) {
        // MLP finishes consuming partials before attention writes its packed QKV gradients.
        const size_t partial_bytes = 2ULL * mlp_dw_splits(static_cast<int>(Mw)) * WIDTH * MLP_DIM * sizeof(float);
        packed_bytes = std::max(packed_bytes, partial_bytes);
    }
    args.dQKV = reinterpret_cast<__nv_bfloat16*>(alloc(packed_bytes));
    if (separate_mlp_dw) args.mlp_dw_parts = reinterpret_cast<float*>(args.dQKV);
    args.dLogits = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * VOCAB * sizeof(__nv_bfloat16)));
    if (paired && !fused_dx_schedule(schedule)) {
        args.d_h_norm_bf16 = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * WIDTH * sizeof(__nv_bfloat16)));
    } else if (!paired) {
        args.d_h_norm = reinterpret_cast<float*>(alloc(Mw * WIDTH * sizeof(float)));
    }
    if (schedule >= Schedule::OwnerDx) {
        args.mlp_dz = reinterpret_cast<__nv_bfloat16*>(alloc(Mw * MLP_DIM * sizeof(__nv_bfloat16)));
    }
    if (dual_dw_schedule(schedule)) {
        const size_t groups = (Mw + 31) / 32;
        args.slab_counts = reinterpret_cast<unsigned*>(alloc((groups + mlp_dual_dw_tasks(static_cast<int>(Mw)) + 1) * sizeof(unsigned)));
    } else if (schedule == Schedule::PairedReady64 || schedule == Schedule::PairedReady64Trace) {
        args.slab_counts = reinterpret_cast<unsigned int*>(alloc(((Mw + 63) / 64) * sizeof(unsigned int)));
    } else if (schedule == Schedule::PairedQueue64 || schedule == Schedule::PairedQueue64Late ||
               schedule == Schedule::PairedQueue64Trace || all_visits_queue(schedule)) {
        args.slab_counts = reinterpret_cast<unsigned int*>(alloc((2 * ((Mw + 63) / 64) + 1) * sizeof(unsigned)));
    }
    return off;
}

template <Schedule S = Schedule::Original, bool EnableRing4 = false, Op Chained = Op::Init>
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
    if constexpr (EnableRing4) {
        check_cuda(cudaFuncSetAttribute(staged_kernel<Op::MlpBwdRing4, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, MLP_RING4_SMEM_BYTES),
                   "cudaFuncSetAttribute(ring4 dynamic shared memory)");
    }
    if constexpr (chained_mlp_rows<Chained> != 0 && staged_smem_bytes<Chained> > 48 * 1024) {
        check_cuda(cudaFuncSetAttribute(staged_kernel<Chained>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        staged_smem_bytes<Chained>), "set on-chip MLP shared memory");
    }
    check_cuda(
        cudaFuncSetAttribute(
            looped_rope_l40s_megakernel<S>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(PreferredSharedMemoryCarveout)"
    );
    int blocks_per_sm = 0;
    check_cuda(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm,
            looped_rope_l40s_megakernel<S>,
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

size_t workspace_size_bytes(int wave_size, int seq_len, Schedule schedule) {
    if (wave_size <= 0 || seq_len <= 0 || seq_len > MAX_CONTEXT || (seq_len % 16) != 0) {
        throw std::invalid_argument("seq_len must be a positive multiple of 16 no larger than 1024");
    }
    const int columns = schedule >= Schedule::OwnerDx ? MLP_DIM : QKV_DIM;
    if (wave_size > INT_MAX / (seq_len * columns)) {
        throw std::invalid_argument("wave_size is too large for 32-bit megakernel indexing");
    }
    MegakernelArgs args{};
    args.wave_size = wave_size;
    args.seq_len = seq_len;
    return layout_workspace(args, nullptr, schedule);
}

namespace {
template <Schedule S>
void launch_schedule(MegakernelArgs& args, bool staged, cudaStream_t stream) {
    // Staged-only variants use the same launch geometry as their control.
    constexpr bool paired_ring = S >= Schedule::PairedRing2;
    constexpr Schedule grid_schedule = paired_ring ? Schedule::Paired :
                                       S == Schedule::OwnerDx ? Schedule::Original : S;
    const int grid_blocks = resident_grid<grid_schedule, S == Schedule::PairedRing4, chained_mlp_op(S)>();
    if (staged) {
        StagedEmitter emit{args, grid_blocks, stream};
        if constexpr (dual_dw_schedule(S)) emit.branch = &dw_fork(stream);
        training_program<S>(emit, args.batch_size / args.wave_size);
    } else if constexpr (!paired_ring && S != Schedule::OwnerDx) {
        void* kernel_args[] = {&args};
        check_cuda(cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(looped_rope_l40s_megakernel<S>), dim3(grid_blocks),
            dim3(BLOCK_THREADS), kernel_args, MEGAKERNEL_SMEM_BYTES, stream), "cudaLaunchCooperativeKernel");
    } else {
        throw std::invalid_argument("selected L40S schedule requires the staged launcher");
    }
}
}  // namespace

void launch_looped_rope_megakernel(
    MegakernelArgs args, uint8_t* ws_base, cudaStream_t stream, bool staged, Schedule schedule
) {
    if (!ws_base) throw std::invalid_argument("megakernel workspace must not be null");
    layout_workspace(args, ws_base, schedule);
    check_cuda(cudaMemsetAsync(args.sync, 0, sizeof(PersistentSync), stream), "cudaMemsetAsync(sync)");
    switch (schedule) {
        case Schedule::Original: return launch_schedule<Schedule::Original>(args, staged, stream);
        case Schedule::OwnerDx: return launch_schedule<Schedule::OwnerDx>(args, staged, stream);
        case Schedule::Combined: return launch_schedule<Schedule::Combined>(args, staged, stream);
        case Schedule::Split: return launch_schedule<Schedule::Split>(args, staged, stream);
        case Schedule::Paired: return launch_schedule<Schedule::Paired>(args, staged, stream);
        case Schedule::Retiled: return launch_schedule<Schedule::Retiled>(args, staged, stream);
        case Schedule::PairedRing2: return launch_schedule<Schedule::PairedRing2>(args, staged, stream);
        case Schedule::PairedRing2LnQkv: return launch_schedule<Schedule::PairedRing2LnQkv>(args, staged, stream);
        case Schedule::PairedRing2LnQkvReuse: return launch_schedule<Schedule::PairedRing2LnQkvReuse>(args, staged, stream);
        case Schedule::LoopStaggerSeparate: return launch_schedule<Schedule::LoopStaggerSeparate>(args, staged, stream);
        case Schedule::LoopStaggerShared: return launch_schedule<Schedule::LoopStaggerShared>(args, staged, stream);
        case Schedule::LoopSameVisitShared: return launch_schedule<Schedule::LoopSameVisitShared>(args, staged, stream);
        case Schedule::LoopAllVisitsShared: return launch_schedule<Schedule::LoopAllVisitsShared>(args, staged, stream);
        case Schedule::LoopQueue64: return launch_schedule<Schedule::LoopQueue64>(args, staged, stream);
        case Schedule::LoopQueue64Trace: return launch_schedule<Schedule::LoopQueue64Trace>(args, staged, stream);
#ifdef HUTTER_L40S_CUTLASS
        case Schedule::LoopDx64: return launch_schedule<Schedule::LoopDx64>(args, staged, stream);
        case Schedule::LoopDx128: return launch_schedule<Schedule::LoopDx128>(args, staged, stream);
        case Schedule::LoopWideQkv: return launch_schedule<Schedule::LoopWideQkv>(args, staged, stream);
        case Schedule::LoopWideForward: return launch_schedule<Schedule::LoopWideForward>(args, staged, stream);
        case Schedule::LoopWideDw: return launch_schedule<Schedule::LoopWideDw>(args, staged, stream);
        case Schedule::LoopWideQkvForward: return launch_schedule<Schedule::LoopWideQkvForward>(args, staged, stream);
        case Schedule::LoopWideAll: return launch_schedule<Schedule::LoopWideAll>(args, staged, stream);
        case Schedule::LoopWideQkvOut: return launch_schedule<Schedule::LoopWideQkvOut>(args, staged, stream);
        case Schedule::LoopWideQkvDwDz: return launch_schedule<Schedule::LoopWideQkvDwDz>(args, staged, stream);
        case Schedule::LoopWideQkvOutDwDz: return launch_schedule<Schedule::LoopWideQkvOutDwDz>(args, staged, stream);
        case Schedule::LoopOnchipMlp32: return launch_schedule<Schedule::LoopOnchipMlp32>(args, staged, stream);
        case Schedule::LoopOnchipMlp64: return launch_schedule<Schedule::LoopOnchipMlp64>(args, staged, stream);
        case Schedule::LoopOnchipMlp128: return launch_schedule<Schedule::LoopOnchipMlp128>(args, staged, stream);
        case Schedule::LoopOnchipMlp128FullSectors:
            return launch_schedule<Schedule::LoopOnchipMlp128FullSectors>(args, staged, stream);
        case Schedule::LoopDenseFullSectors:
            return launch_schedule<Schedule::LoopDenseFullSectors>(args, staged, stream);
        case Schedule::LoopAttentionFullSectors:
            return launch_schedule<Schedule::LoopAttentionFullSectors>(args, staged, stream);
        case Schedule::LoopPackedNormRope:
            return launch_schedule<Schedule::LoopPackedNormRope>(args, staged, stream);
        case Schedule::LoopFusedDxNorm:
            return launch_schedule<Schedule::LoopFusedDxNorm>(args, staged, stream);
        case Schedule::LoopByteQkv:
            return launch_schedule<Schedule::LoopByteQkv>(args, staged, stream);
        case Schedule::LoopByteQkvOneLaunch:
            return launch_schedule<Schedule::LoopByteQkvOneLaunch>(args, staged, stream);
        case Schedule::LoopLn2Mlp:
            return launch_schedule<Schedule::LoopLn2Mlp>(args, staged, stream);
        case Schedule::LoopGeluDw:
            return launch_schedule<Schedule::LoopGeluDw>(args, staged, stream);
        case Schedule::LoopKvPrefetch:
            return launch_schedule<Schedule::LoopKvPrefetch>(args, staged, stream);
        case Schedule::LoopQueue64Cutlass: return launch_schedule<Schedule::LoopQueue64Cutlass>(args, staged, stream);
        case Schedule::LoopQueue64CutlassTrace: return launch_schedule<Schedule::LoopQueue64CutlassTrace>(args, staged, stream);
#else
        case Schedule::LoopDx64:
        case Schedule::LoopDx128:
        case Schedule::LoopWideQkv:
        case Schedule::LoopWideForward:
        case Schedule::LoopWideDw:
        case Schedule::LoopWideQkvForward:
        case Schedule::LoopWideAll:
        case Schedule::LoopWideQkvOut:
        case Schedule::LoopWideQkvDwDz:
        case Schedule::LoopWideQkvOutDwDz:
        case Schedule::LoopOnchipMlp32:
        case Schedule::LoopOnchipMlp64:
        case Schedule::LoopOnchipMlp128:
        case Schedule::LoopOnchipMlp128FullSectors:
        case Schedule::LoopDenseFullSectors:
        case Schedule::LoopAttentionFullSectors:
        case Schedule::LoopPackedNormRope:
        case Schedule::LoopFusedDxNorm:
        case Schedule::LoopByteQkv:
        case Schedule::LoopByteQkvOneLaunch:
        case Schedule::LoopLn2Mlp:
        case Schedule::LoopGeluDw:
        case Schedule::LoopKvPrefetch:
        case Schedule::LoopQueue64Cutlass:
        case Schedule::LoopQueue64CutlassTrace:
            throw std::invalid_argument("Build with HUTTER_CUTLASS_INCLUDE set to the CUTLASS include directory");
#endif
        case Schedule::PairedPanelDx: return launch_schedule<Schedule::PairedPanelDx>(args, staged, stream);
        case Schedule::PairedPanelSplit: return launch_schedule<Schedule::PairedPanelSplit>(args, staged, stream);
        case Schedule::PairedDwReady: return launch_schedule<Schedule::PairedDwReady>(args, staged, stream);
        case Schedule::PairedDwLate: return launch_schedule<Schedule::PairedDwLate>(args, staged, stream);
        case Schedule::PairedDwReadyTrace: return launch_schedule<Schedule::PairedDwReadyTrace>(args, staged, stream);
        case Schedule::PairedDwLateTrace: return launch_schedule<Schedule::PairedDwLateTrace>(args, staged, stream);
        case Schedule::PairedDwForceTrace: return launch_schedule<Schedule::PairedDwForceTrace>(args, staged, stream);
        case Schedule::PairedRing3: return launch_schedule<Schedule::PairedRing3>(args, staged, stream);
        case Schedule::PairedRing4: return launch_schedule<Schedule::PairedRing4>(args, staged, stream);
        case Schedule::PairedWarp2: return launch_schedule<Schedule::PairedWarp2>(args, staged, stream);
        case Schedule::PairedWarp3: return launch_schedule<Schedule::PairedWarp3>(args, staged, stream);
        case Schedule::PairedPark2: return launch_schedule<Schedule::PairedPark2>(args, staged, stream);
        case Schedule::PairedWarp2Occ: return launch_schedule<Schedule::PairedWarp2Occ>(args, staged, stream);
        case Schedule::PairedWarp2Three: return launch_schedule<Schedule::PairedWarp2Three>(args, staged, stream);
        case Schedule::PairedPark2Three: return launch_schedule<Schedule::PairedPark2Three>(args, staged, stream);
        case Schedule::PairedReady64: return launch_schedule<Schedule::PairedReady64>(args, staged, stream);
        case Schedule::PairedLate64: return launch_schedule<Schedule::PairedLate64>(args, staged, stream);
        case Schedule::PairedReady64Trace: return launch_schedule<Schedule::PairedReady64Trace>(args, staged, stream);
        case Schedule::PairedQueue64: return launch_schedule<Schedule::PairedQueue64>(args, staged, stream);
        case Schedule::PairedQueue64Late: return launch_schedule<Schedule::PairedQueue64Late>(args, staged, stream);
        case Schedule::PairedQueue64Trace: return launch_schedule<Schedule::PairedQueue64Trace>(args, staged, stream);
    }
    throw std::invalid_argument("unknown L40S training schedule");
}

namespace {
template <Op op, bool Paired = true>
StagedKernelResources staged_resources() {
    const int grid_blocks = resident_grid<Schedule::Paired, op == Op::MlpBwdRing4>();
    constexpr int smem_bytes = static_cast<int>(staged_smem_bytes<op>);
    int blocks_per_sm;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, staged_kernel<op, Paired>, staged_threads<op>, smem_bytes), "staged kernel occupancy");
    cudaFuncAttributes attributes{};
    check_cuda(cudaFuncGetAttributes(&attributes, staged_kernel<op, Paired>), "staged kernel attributes");
    return {blocks_per_sm, attributes.numRegs, smem_bytes, grid_blocks};
}
}  // namespace

std::map<std::string, StagedKernelResources> ln1_qkv_launch_resources() {
    return {{"ln1", staged_resources<Op::Ln1, false>()}, {"qkv", staged_resources<Op::Qkv>()},
            {"fused", staged_resources<Op::Ln1Qkv>()}, {"fused_reuse", staged_resources<Op::Ln1QkvReuse>()}};
}

namespace {
template <typename Kernel>
LoopProjectionResources projection_resources(Kernel kernel, int smem, int threads = BLOCK_THREADS) {
    int blocks_per_sm;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, smem),
               "loop projection occupancy");
    cudaFuncAttributes attributes{};
    check_cuda(cudaFuncGetAttributes(&attributes, kernel), "loop projection attributes");
    return {blocks_per_sm, attributes.numRegs, smem, static_cast<int>(attributes.localSizeBytes)};
}

template <Op op, bool Paired>
void add_projection_resources(std::map<std::string, LoopProjectionResources>& result, const std::string& name) {
    result["full_" + name] = projection_resources(staged_kernel<op, Paired>, staged_smem_bytes<op>);
    result["group_" + name] = projection_resources(loop_group_kernel<op, Paired>, staged_smem_bytes<op>);
    result["shared_" + name] = projection_resources(loop_shared_projection<op>, STAGGER_PROJECTION_SMEM_BYTES);
#ifdef HUTTER_L40S_CUTLASS
    result["wide_" + name] = projection_resources(loop_shared_projection<op, true>, WIDE_PROJECTION_SMEM_BYTES);
#endif
}
template <Op op>
DxTileResources dx_tile_resources(int rows) {
    auto [blocks_per_sm, regs, smem, local] = projection_resources(staged_kernel<op, true>, staged_smem_bytes<op>);
    int grid;
    if constexpr (cutlass_dx_op<op>) grid = dx_grid<op>(rows);
    else grid = resident_grid<Schedule::Paired>();
    return {blocks_per_sm, regs, smem, grid, staged_threads<op>, local};
}

template <Op op>
LoopProjectionResources chained_resources() {
    resident_grid<Schedule::Paired, false, op>();
    return projection_resources(staged_kernel<op>, staged_smem_bytes<op>, staged_threads<op>);
}
}  // namespace

std::map<std::string, DxTileResources> standalone_dx_resources(int rows) {
    if (rows < 1 || rows > INT_MAX / MLP_DIM) throw std::invalid_argument("invalid dX row count");
    std::map<std::string, DxTileResources> result{{"owner64", dx_tile_resources<Op::MlpDxOwner>(rows)}};
#ifdef HUTTER_L40S_CUTLASS
    result["cutlass64"] = dx_tile_resources<Op::MlpDxCutlass64>(rows);
    result["cutlass128"] = dx_tile_resources<Op::MlpDxCutlass128>(rows);
#endif
    return result;
}

std::map<std::string, LoopProjectionResources> loop_projection_resources() {
    std::map<std::string, LoopProjectionResources> result;
    add_projection_resources<Op::OutResidual, false>(result, "out");
    add_projection_resources<Op::MlpUpGelu, true>(result, "up");
    add_projection_resources<Op::MlpDownResidual, false>(result, "down");
#ifdef HUTTER_L40S_CUTLASS
    result["onchip32"] = chained_resources<Op::MlpOnchip32>();
    result["onchip64"] = chained_resources<Op::MlpOnchip64>();
    result["onchip128"] = chained_resources<Op::MlpOnchip128>();
    result["onchip128_full_sectors"] = chained_resources<Op::MlpOnchip128FullSectors>();
    result["ln2_onchip128"] = chained_resources<Op::MlpLn2Onchip128>();
    result["gelu_dw_fused"] = projection_resources(staged_kernel<Op::MlpGeluDwFused>,
                                                  staged_smem_bytes<Op::MlpGeluDwFused>);
    result["attn_kv_control"] = projection_resources(staged_kernel<Op::BalancedAttnBwdKVPacked>,
                                                    staged_smem_bytes<Op::BalancedAttnBwdKVPacked>);
    result["attn_kv_prefetch"] = projection_resources(staged_kernel<Op::BalancedAttnBwdKVPrefetch>,
                                                     staged_smem_bytes<Op::BalancedAttnBwdKVPrefetch>);
#endif
    return result;
}

std::map<std::string, StagedKernelResources> ready_dw_launch_resources() {
    int device, sms;
    check_cuda(cudaGetDevice(&device), "dual dW current device");
    check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "dual dW SM count");
    auto producer = staged_resources<Op::MlpPanelPublish, false>();
    auto consumer = staged_resources<Op::MlpDualDw, false>();
    std::get<3>(producer) = dw_producer_grid(sms);
    std::get<3>(consumer) = dw_consumer_grid(sms);
    return {{"producer", producer}, {"consumer", consumer}};
}

StagedKernelResources panel_dx_launch_resources() {
    return staged_resources<Op::MlpPanelDx, false>();
}

std::tuple<int, int, int, int> mlp_bwd_launch_resources(int slots, const std::string& fifth_warp) {
    if (slots == 2 && fifth_warp == "ready64") return staged_resources<Op::MlpReady64>();
    if (slots == 2 && fifth_warp == "late64") return staged_resources<Op::MlpDxSlab64>();
    if (fifth_warp == "loader") {
        if (slots == 2) return staged_resources<Op::MlpBwdWarp2>();
        if (slots == 3) return staged_resources<Op::MlpBwdWarp3>();
        throw std::invalid_argument("loader warp supports two or three slots");
    }
    if (fifth_warp == "parked" && slots == 2) return staged_resources<Op::MlpBwdPark2>();
    if (fifth_warp == "loader_occ2" && slots == 2) return staged_resources<Op::MlpBwdWarp2Occ>();
    if (fifth_warp == "three_loader" && slots == 2) return staged_resources<Op::MlpBwdWarp2Three>();
    if (fifth_warp == "three_parked" && slots == 2) return staged_resources<Op::MlpBwdPark2Three>();
    if (fifth_warp != "none") throw std::invalid_argument("unsupported fifth warp or slot count");
    switch (slots) {
        case 0: return staged_resources<Op::MlpBwdSaved>();
        case 2: return staged_resources<Op::MlpBwdRing2>();
        case 3: return staged_resources<Op::MlpBwdRing3>();
        case 4: return staged_resources<Op::MlpBwdRing4>();
        default: throw std::invalid_argument("unsupported MLP backward ring depth");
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
