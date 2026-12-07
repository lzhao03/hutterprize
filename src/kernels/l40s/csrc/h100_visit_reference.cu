#include "h100_visit_reference.cuh"

#include "chained_mlp_stages.cuh"
#include "flash_attn_stages.cuh"
#include "stagger_stages.cuh"

namespace {
using namespace hutter_l40s;

// Use the same ordinary-visit device stages as staged_loop_ln2_mlp; the small
// wrappers replace the full training workspace and expose a single visit.
__global__ __launch_bounds__(128, 2) void reference_qkv(H100Visit p, H100VisitTape tape) {
    extern __shared__ __align__(16) uint8_t smem[];
    stage_qkv_rope_fwd<true, true, true, true, true>(
        nullptr, p.qkv_w, p.qkv_b, p.rope_cos, p.rope_sin, p.q, p.k, p.v, p.batch, p.seq,
        smem, p.x, p.ln1_w, p.ln1_b, tape.mean1, tape.rstd1, tape.ln1);
}

__global__ __launch_bounds__(128, 2) void reference_attention(H100Visit p, H100VisitTape tape) {
    extern __shared__ __align__(16) uint8_t smem[];
    stage_flash_attn_fwd<true, true>(p.q, p.k, p.v, p.attn, tape.lse, p.batch, p.seq, smem);
}

__global__ __launch_bounds__(128, 2) void reference_out(H100Visit p) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int half_rows = p.batch * p.seq / 2;
    const int offset = half_rows * WIDTH;
    stage_stagger_residual<WIDTH, true, true>(
        p.attn, p.attn + offset, p.out_w, p.out_b, p.x, p.x + offset,
        p.mid, p.mid + offset, half_rows, smem);
}

#ifdef HUTTER_B200_RESIDUAL_PREFETCH
template <int PairsAhead>
__global__ __launch_bounds__(128, 2) void out_residual_prefetch(H100Visit p) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* out = p.mid;
    stage_wide_projection<WIDTH, WIDTH, true, false, false, PairsAhead>(
        p.attn, p.out_w, p.out_b, p.batch * p.seq, smem,
        [=](float2 residual, int i, float y0, float y1) {
            store_residual_sum(out + i, residual, y0, y1);
        }, nullptr, p.x);
}
#endif

__global__ __launch_bounds__(256, 1) void reference_mlp(H100Visit p, H100VisitTape tape) {
    extern __shared__ __align__(16) uint8_t smem[];
    stage_chained_mlp<128, true, true>(
        tape.ln2, p.up_w, p.up_b, p.down_w, p.down_b, p.mid, tape.pre, p.y,
        p.batch * p.seq, smem, p.ln2_w, p.ln2_b, tape.mean2, tape.rstd2);
}

int attention_blocks = 0;
constexpr int qkv_smem = (64 * WIDTH + 2 * 2 * HEAD_DIM * 32) * sizeof(__nv_bfloat16);
}

cudaError_t configure_h100_reference() {
    int device, sms;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    attention_blocks = 2 * sms;
    return cudaFuncSetAttribute(reference_mlp, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                hutter_l40s::chained_mlp_smem_bytes<128>);
}

cudaError_t launch_h100_reference_qkv(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (!attention_blocks || p.batch < 1 || p.seq < 1 || p.seq % 64) return cudaErrorInvalidValue;
    reference_qkv<<<attention_blocks, 128, qkv_smem, stream>>>(p, tape);
    return cudaGetLastError();
}

cudaError_t launch_h100_reference_attention(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    reference_attention<<<attention_blocks, 128, 44032, stream>>>(p, tape);
    return cudaGetLastError();
}

cudaError_t launch_h100_reference_out(const H100Visit& p, const H100VisitTape&, cudaStream_t stream) {
    const int rows = p.batch * p.seq;
    reference_out<<<2 * ((rows + 127) / 128), 128, hutter_l40s::WIDE_PROJECTION_SMEM_BYTES, stream>>>(p);
    return cudaGetLastError();
}

#ifdef HUTTER_B200_RESIDUAL_PREFETCH
cudaError_t launch_b200_out_residual_prefetch(const H100Visit& p, int pairs_ahead, cudaStream_t stream) {
    if (p.batch < 1 || p.seq < 1) return cudaErrorInvalidValue;
    const int blocks = 2 * ((p.batch * p.seq + 127) / 128);
    constexpr size_t smem = hutter_l40s::WIDE_PROJECTION_SMEM_BYTES;
    if (pairs_ahead == 2) out_residual_prefetch<2><<<blocks, 128, smem, stream>>>(p);
    else if (pairs_ahead == 4) out_residual_prefetch<4><<<blocks, 128, smem, stream>>>(p);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
#endif

cudaError_t launch_h100_reference_mlp(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    const int rows = p.batch * p.seq;
    reference_mlp<<<(rows + 127) / 128, 256, hutter_l40s::chained_mlp_smem_bytes<128>, stream>>>(p, tape);
    return cudaGetLastError();
}

cudaError_t launch_h100_reference(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    cudaError_t err = launch_h100_reference_qkv(p, tape, stream);
    if (err == cudaSuccess) err = launch_h100_reference_attention(p, tape, stream);
    if (err == cudaSuccess) err = launch_h100_reference_out(p, tape, stream);
    if (err == cudaSuccess) err = launch_h100_reference_mlp(p, tape, stream);
    return err;
}
