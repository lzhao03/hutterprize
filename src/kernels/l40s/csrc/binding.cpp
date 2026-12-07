#include <torch/extension.h>
#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <cstdint>

#include "megakernel_types.h"

using hutter_l40s::Schedule;

namespace {

void check_tensor(
    const torch::Tensor& t,
    const char* name,
    torch::ScalarType dtype,
    std::initializer_list<int64_t> expected_shape,
    const torch::Device& device
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == device, name, " must be on the same CUDA device as inputs");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has unexpected dtype");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        t.dim() == static_cast<int64_t>(expected_shape.size()),
        name, " has wrong rank"
    );
    int64_t idx = 0;
    for (int64_t dim_val : expected_shape) {
        TORCH_CHECK(t.size(idx) == dim_val, name, " has unexpected shape at dim ", idx);
        ++idx;
    }
}

template <bool Staged, Schedule S = Schedule::Original>
auto megakernel_forward_backward_impl(
    const torch::Tensor& x,
    const torch::Tensor& y,
    const torch::Tensor& rope_cos,
    const torch::Tensor& rope_sin,
    const torch::Tensor& emb_w,
    const torch::Tensor& norm_w,
    const torch::Tensor& norm_b,
    const std::vector<torch::Tensor>& block_weights_2d,
    const std::vector<torch::Tensor>& block_params_1d,
    int64_t wave_size,
    bool return_logits
) {
    using namespace hutter_l40s;

    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA tensors");
    const auto device = x.device();
    TORCH_CHECK(y.device() == device, "y must be on the same CUDA device as x");
    c10::cuda::CUDAGuard device_guard(device);

    TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "x and y must be 2D [B, T]");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have identical shapes");
    TORCH_CHECK(x.scalar_type() == torch::kInt64 && y.scalar_type() == torch::kInt64, "x and y must be int64");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and y must be contiguous");

    const int64_t B = x.size(0);
    const int64_t T = x.size(1);
    TORCH_CHECK(B > 0 && T > 0 && T <= MAX_CONTEXT, "T must be in [1, 1024]");
    TORCH_CHECK((T % 16) == 0, "seq_len T must be a multiple of 16");
    TORCH_CHECK(B <= INT_MAX / (T * QKV_DIM), "batch too large for 32-bit indexing");
    TORCH_CHECK(wave_size > 0 && wave_size <= B && (B % wave_size) == 0,
                "wave_size must divide batch_size B");
    if constexpr (hutter_l40s::loop_group_schedule(S)) {
        TORCH_CHECK(wave_size % 2 == 0, "loop group schedules require an even wave_size");
    }

    check_tensor(rope_cos, "rope_cos", torch::kFloat32, {T, HEAD_DIM / 2}, device);
    check_tensor(rope_sin, "rope_sin", torch::kFloat32, {T, HEAD_DIM / 2}, device);
    check_tensor(emb_w, "emb_w", torch::kFloat32, {VOCAB, WIDTH}, device);
    check_tensor(norm_w, "norm_w", torch::kFloat32, {WIDTH}, device);
    check_tensor(norm_b, "norm_b", torch::kFloat32, {WIDTH}, device);

    TORCH_CHECK(
        static_cast<int>(block_weights_2d.size()) == PHYS_BLOCKS * 4,
        "Expected 16 block 2D weights (4 physical blocks * [qkv, out, up, dn])"
    );
    TORCH_CHECK(
        static_cast<int>(block_params_1d.size()) == PHYS_BLOCKS * 8,
        "Expected 32 block 1D tensors (4 physical blocks * [n1_w, n1_b, qkv_b, out_b, n2_w, n2_b, up_b, dn_b])"
    );

    auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto bf16_opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);

    torch::Tensor loss_out = torch::empty({}, f32_opts);
    c10::optional<torch::Tensor> logits_opt;
    __nv_bfloat16* logits_ptr = nullptr;
    if (return_logits) {
        torch::Tensor logits = torch::empty({B, T, VOCAB}, bf16_opts);
        logits_ptr = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
        logits_opt = logits;
    }

    // Allocate 17 FP32 gradient tensors matching [emb_w, blocks[0..3].(qkv, out, up, dn)].
    std::vector<torch::Tensor> grads;
    grads.reserve(1 + PHYS_BLOCKS * 4);
    grads.push_back(torch::empty({VOCAB, WIDTH}, f32_opts));

    Schedule schedule = S;
    MegakernelArgs args{};
    args.batch_size = static_cast<int>(B);
    args.seq_len = static_cast<int>(T);
    args.wave_size = static_cast<int>(wave_size);
    args.x = x.data_ptr<int64_t>();
    args.y = y.data_ptr<int64_t>();
    args.rope_cos = rope_cos.data_ptr<float>();
    args.rope_sin = rope_sin.data_ptr<float>();
    args.loss_out = loss_out.data_ptr<float>();
    args.logits_out = logits_ptr;
    args.emb_w = emb_w.data_ptr<float>();
    args.d_emb_w = grads[0].data_ptr<float>();
    args.norm_w = norm_w.data_ptr<float>();
    args.norm_b = norm_b.data_ptr<float>();

    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        const auto& qkv_w = block_weights_2d[b * 4 + 0];
        const auto& out_w = block_weights_2d[b * 4 + 1];
        const auto& up_w = block_weights_2d[b * 4 + 2];
        const auto& dn_w = block_weights_2d[b * 4 + 3];

        check_tensor(qkv_w, "block.qkv.weight", torch::kFloat32, {QKV_DIM, WIDTH}, device);
        check_tensor(out_w, "block.out.weight", torch::kFloat32, {WIDTH, WIDTH}, device);
        check_tensor(up_w, "block.ff.0.weight", torch::kFloat32, {MLP_DIM, WIDTH}, device);
        check_tensor(dn_w, "block.ff.2.weight", torch::kFloat32, {WIDTH, MLP_DIM}, device);

        const auto& n1_w = block_params_1d[b * 8 + 0];
        const auto& n1_b = block_params_1d[b * 8 + 1];
        const auto& qkv_b = block_params_1d[b * 8 + 2];
        const auto& out_b = block_params_1d[b * 8 + 3];
        const auto& n2_w = block_params_1d[b * 8 + 4];
        const auto& n2_b = block_params_1d[b * 8 + 5];
        const auto& up_b = block_params_1d[b * 8 + 6];
        const auto& dn_b = block_params_1d[b * 8 + 7];

        check_tensor(n1_w, "block.n1.weight", torch::kFloat32, {WIDTH}, device);
        check_tensor(n1_b, "block.n1.bias", torch::kFloat32, {WIDTH}, device);
        check_tensor(qkv_b, "block.qkv.bias", torch::kFloat32, {QKV_DIM}, device);
        check_tensor(out_b, "block.out.bias", torch::kFloat32, {WIDTH}, device);
        check_tensor(n2_w, "block.n2.weight", torch::kFloat32, {WIDTH}, device);
        check_tensor(n2_b, "block.n2.bias", torch::kFloat32, {WIDTH}, device);
        check_tensor(up_b, "block.ff.0.bias", torch::kFloat32, {MLP_DIM}, device);
        check_tensor(dn_b, "block.ff.2.bias", torch::kFloat32, {WIDTH}, device);

        auto d_qkv = torch::empty({QKV_DIM, WIDTH}, f32_opts);
        auto d_out = torch::empty({WIDTH, WIDTH}, f32_opts);
        auto d_up = torch::empty({MLP_DIM, WIDTH}, f32_opts);
        auto d_dn = torch::empty({WIDTH, MLP_DIM}, f32_opts);

        args.blocks[b].n1_w = n1_w.data_ptr<float>();
        args.blocks[b].n1_b = n1_b.data_ptr<float>();
        args.blocks[b].qkv_b = qkv_b.data_ptr<float>();
        args.blocks[b].out_b = out_b.data_ptr<float>();
        args.blocks[b].n2_w = n2_w.data_ptr<float>();
        args.blocks[b].n2_b = n2_b.data_ptr<float>();
        args.blocks[b].up_b = up_b.data_ptr<float>();
        args.blocks[b].dn_b = dn_b.data_ptr<float>();
        if constexpr (full_sector_mlp(S) && !fused_ln2_mlp_schedule(S)) {
            // A contiguous FP32 view can start one float past an aligned allocation.
            if ((reinterpret_cast<uintptr_t>(args.blocks[b].up_b) |
                 reinterpret_cast<uintptr_t>(args.blocks[b].dn_b)) % 8 != 0) {
                schedule = Schedule::LoopOnchipMlp128;
            }
        }

        args.blocks[b].qkv_w = qkv_w.data_ptr<float>();
        args.blocks[b].out_w = out_w.data_ptr<float>();
        args.blocks[b].up_w = up_w.data_ptr<float>();
        args.blocks[b].dn_w = dn_w.data_ptr<float>();

        args.blocks[b].d_qkv_w = d_qkv.data_ptr<float>();
        args.blocks[b].d_out_w = d_out.data_ptr<float>();
        args.blocks[b].d_up_w = d_up.data_ptr<float>();
        args.blocks[b].d_dn_w = d_dn.data_ptr<float>();

        grads.push_back(std::move(d_qkv));
        grads.push_back(std::move(d_out));
        grads.push_back(std::move(d_up));
        grads.push_back(std::move(d_dn));
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    auto workspace = torch::empty(
        {static_cast<int64_t>(workspace_size_bytes(static_cast<int>(wave_size), static_cast<int>(T), schedule))},
        x.options().dtype(torch::kUInt8)
    );
    torch::Tensor slab_trace;
    constexpr bool traced = S == Schedule::PairedReady64Trace || queue64_traced(S) || dual_dw_traced(S);
    if constexpr (traced) {
        constexpr int rows_per_group = dual_dw_traced(S) ? 32 : 64;
        const int64_t groups = (wave_size * T + rows_per_group - 1) / rows_per_group;
        constexpr int fields = dual_dw_traced(S) ? 2 : queue64_traced(S) ? 15 : 3;
        slab_trace = torch::zeros({B / wave_size, int64_t(NUM_APPS), fields * groups + 1}, x.options());
        args.slab_trace = reinterpret_cast<unsigned long long*>(slab_trace.data_ptr<int64_t>());
    }
    launch_looped_rope_megakernel(args, workspace.data_ptr<uint8_t>(), stream, Staged, schedule);

    if constexpr (traced) {
        return std::make_tuple(std::move(loss_out), std::move(logits_opt), std::move(grads), std::move(slab_trace));
    } else {
        return std::make_tuple(std::move(loss_out), std::move(logits_opt), std::move(grads));
    }
}

template <Schedule S = Schedule::Original>
int64_t get_workspace_bytes_impl(int64_t wave_size, int64_t seq_len) {
    TORCH_CHECK(wave_size > 0, "wave_size must be positive");
    TORCH_CHECK(seq_len > 0 && seq_len <= hutter_l40s::MAX_CONTEXT, "seq_len must be in [1, 1024]");
    TORCH_CHECK((seq_len % 16) == 0, "seq_len must be a multiple of 16");
    TORCH_CHECK(
        wave_size <= INT_MAX / (seq_len * hutter_l40s::QKV_DIM),
        "wave_size too large for 32-bit megakernel indexing"
    );
    if constexpr (S >= Schedule::OwnerDx) {
        TORCH_CHECK(
            wave_size <= INT_MAX / (seq_len * hutter_l40s::MLP_DIM),
            "wave_size too large for 32-bit owner-dX indexing"
        );
    }
    return static_cast<int64_t>(
        hutter_l40s::workspace_size_bytes(static_cast<int>(wave_size), static_cast<int>(seq_len), S)
    );
}

void check_aligned16(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " data pointer must be 16-byte aligned");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mlp_backward_parts_cuda(
    const torch::Tensor& h,
    const torch::Tensor& dy,
    const torch::Tensor& up,
    const torch::Tensor& bias,
    const torch::Tensor& down,
    bool materialize
) {
    using namespace hutter_l40s;
    TORCH_CHECK(h.is_cuda() && dy.is_cuda() && up.is_cuda() && bias.is_cuda() && down.is_cuda(),
                "all mlp_backward_parts inputs must be CUDA tensors");
    const auto device = h.device();
    c10::cuda::CUDAGuard device_guard(device);
    TORCH_CHECK(dy.device() == device && up.device() == device && bias.device() == device && down.device() == device,
                "all mlp_backward_parts inputs must be on the same CUDA device");
    TORCH_CHECK(h.dim() == 2 && h.size(1) == WIDTH && h.scalar_type() == torch::kBFloat16 && h.is_contiguous(),
                "h must be contiguous BF16 [M, 256]");
    TORCH_CHECK(dy.dim() == 2 && dy.sizes() == h.sizes() && dy.scalar_type() == torch::kBFloat16 && dy.is_contiguous(),
                "dy must be contiguous BF16 [M, 256]");
    const int64_t M64 = h.size(0);
    TORCH_CHECK(M64 > 0 && (M64 % 16) == 0 && M64 <= INT_MAX / MLP_DIM,
                "M must be a positive multiple of 16 no larger than INT_MAX / 1024");
    check_tensor(up, "up", torch::kBFloat16, {MLP_DIM, WIDTH}, device);
    check_tensor(bias, "bias", torch::kFloat32, {MLP_DIM}, device);
    check_tensor(down, "down", torch::kBFloat16, {WIDTH, MLP_DIM}, device);
    check_aligned16(h, "h");
    check_aligned16(dy, "dy");
    check_aligned16(up, "up");
    check_aligned16(down, "down");

    auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto bf16_opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
    torch::Tensor first = materialize
        ? torch::empty({M64, MLP_DIM}, bf16_opts)
        : torch::zeros({M64, WIDTH}, f32_opts);
    torch::Tensor d_up = torch::zeros({MLP_DIM, WIDTH}, f32_opts);
    torch::Tensor d_down = torch::zeros({WIDTH, MLP_DIM}, f32_opts);

    MegakernelArgs args{};
    args.batch_size = 1;
    args.wave_size = 1;
    args.seq_len = static_cast<int>(M64);
    args.h_norm = reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>());
    args.dY_bf16 = reinterpret_cast<__nv_bfloat16*>(dy.data_ptr<at::BFloat16>());
    args.blocks_bf16[0].up_w = reinterpret_cast<__nv_bfloat16*>(up.data_ptr<at::BFloat16>());
    args.blocks_bf16[0].dn_w = reinterpret_cast<__nv_bfloat16*>(down.data_ptr<at::BFloat16>());
    args.blocks[0].up_b = bias.data_ptr<float>();
    args.blocks[0].d_up_w = d_up.data_ptr<float>();
    args.blocks[0].d_dn_w = d_down.data_ptr<float>();
    if (materialize) {
        args.mlp_dz = reinterpret_cast<__nv_bfloat16*>(first.data_ptr<at::BFloat16>());
    } else {
        args.d_h_norm = first.data_ptr<float>();
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    launch_mlp_backward_part(args, stream, materialize);
    return std::make_tuple(std::move(first), std::move(d_up), std::move(d_down));
}

torch::Tensor mlp_owner_dx_cuda(const torch::Tensor& dz, const torch::Tensor& up) {
    using namespace hutter_l40s;
    TORCH_CHECK(dz.is_cuda() && up.is_cuda(), "dz and up must be CUDA tensors");
    const auto device = dz.device();
    c10::cuda::CUDAGuard device_guard(device);
    TORCH_CHECK(up.device() == device, "dz and up must be on the same CUDA device");
    TORCH_CHECK(dz.dim() == 2 && dz.size(1) == MLP_DIM && dz.scalar_type() == torch::kBFloat16 && dz.is_contiguous(),
                "dz must be contiguous BF16 [M, 1024]");
    const int64_t M64 = dz.size(0);
    TORCH_CHECK(M64 > 0 && (M64 % 16) == 0 && M64 <= INT_MAX / MLP_DIM,
                "M must be a positive multiple of 16 no larger than INT_MAX / 1024");
    check_tensor(up, "up", torch::kBFloat16, {MLP_DIM, WIDTH}, device);
    check_aligned16(dz, "dz");
    check_aligned16(up, "up");

    torch::Tensor dx = torch::empty(
        {M64, WIDTH}, torch::TensorOptions().device(device).dtype(torch::kFloat32)
    );
    MegakernelArgs args{};
    args.batch_size = 1;
    args.wave_size = 1;
    args.seq_len = static_cast<int>(M64);
    args.mlp_dz = reinterpret_cast<__nv_bfloat16*>(dz.data_ptr<at::BFloat16>());
    args.blocks_bf16[0].up_w = reinterpret_cast<__nv_bfloat16*>(up.data_ptr<at::BFloat16>());
    args.d_h_norm = dx.data_ptr<float>();

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    launch_mlp_owner_dx(args, stream);
    return dx;
}


torch::Tensor attn_backward_pack_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& dout,
    const torch::Tensor& lse,
    const torch::Tensor& delta,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    bool direct,
    bool query_owner,
    const c10::optional<torch::Tensor>& dq_scratch
) {
    using namespace hutter_l40s;
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && dout.is_cuda() &&
                lse.is_cuda() && delta.is_cuda() && cos.is_cuda() && sin.is_cuda(),
                "all attn_backward_pack inputs must be CUDA tensors");
    const auto device = q.device();
    c10::cuda::CUDAGuard device_guard(device);
    TORCH_CHECK(k.device() == device && v.device() == device && dout.device() == device &&
                lse.device() == device && delta.device() == device && cos.device() == device && sin.device() == device,
                "all attn_backward_pack inputs must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 4, "q must be [B, 4, T, 64]");
    const int64_t B = q.size(0);
    const int64_t T = q.size(2);
    TORCH_CHECK(B > 0, "B must be positive");
    TORCH_CHECK(T >= 16 && T <= MAX_CONTEXT && (T % 16) == 0,
                "T must be a multiple of 16 in [16, 1024]");
    TORCH_CHECK(B <= INT_MAX / (T * QKV_DIM), "batch too large for 32-bit dQKV indexing");
    TORCH_CHECK(!query_owner || direct, "query_owner requires direct=true");
    TORCH_CHECK(!(query_owner && dq_scratch.has_value()), "dq_scratch must not be supplied when query_owner=true");

    check_tensor(q, "q", torch::kBFloat16, {B, HEADS, T, HEAD_DIM}, device);
    check_tensor(k, "k", torch::kBFloat16, {B, HEADS, T, HEAD_DIM}, device);
    check_tensor(v, "v", torch::kBFloat16, {B, HEADS, T, HEAD_DIM}, device);
    check_tensor(dout, "dout", torch::kBFloat16, {B, T, WIDTH}, device);
    check_tensor(lse, "lse", torch::kFloat32, {B, HEADS, T}, device);
    check_tensor(delta, "delta", torch::kFloat32, {B, HEADS, T}, device);
    check_tensor(cos, "cos", torch::kFloat32, {T, HEAD_DIM / 2}, device);
    check_tensor(sin, "sin", torch::kFloat32, {T, HEAD_DIM / 2}, device);
    check_aligned16(q, "q");
    check_aligned16(k, "k");
    check_aligned16(v, "v");
    check_aligned16(dout, "dout");
    check_aligned16(cos, "cos");
    check_aligned16(sin, "sin");

    auto f32_opts = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto bf16_opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
    torch::Tensor dq_owned;
    if (!query_owner && !dq_scratch.has_value()) {
        dq_owned = torch::zeros({B, HEADS, T, HEAD_DIM}, f32_opts);
    }
    torch::Tensor dqkv = torch::empty({B, T, QKV_DIM}, bf16_opts);
    torch::Tensor dk, dv;

    MegakernelArgs args{};
    args.batch_size = static_cast<int>(B);
    args.wave_size = static_cast<int>(B);
    args.seq_len = static_cast<int>(T);
    args.Q[0] = reinterpret_cast<__nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    args.K[0] = reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    args.V[0] = reinterpret_cast<__nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    args.dO = reinterpret_cast<__nv_bfloat16*>(dout.data_ptr<at::BFloat16>());
    args.attn_LSE[0] = lse.data_ptr<float>();
    args.attn_D = delta.data_ptr<float>();
    args.rope_cos = cos.data_ptr<float>();
    args.rope_sin = sin.data_ptr<float>();
    if (!query_owner) {
        if (dq_scratch.has_value()) {
            const torch::Tensor& scratch = *dq_scratch;
            TORCH_CHECK(scratch.is_cuda() && scratch.device() == device,
                        "dq_scratch must be a CUDA tensor on the same device");
            TORCH_CHECK(scratch.scalar_type() == torch::kFloat32 && scratch.is_contiguous(),
                        "dq_scratch must be contiguous FP32");
            TORCH_CHECK(scratch.dim() == 4 && scratch.size(0) == B && scratch.size(1) == HEADS &&
                        scratch.size(2) == T && scratch.size(3) == HEAD_DIM,
                        "dq_scratch must have shape [B, 4, T, 64]");
            at::assert_no_overlap(scratch, q);
            at::assert_no_overlap(scratch, k);
            at::assert_no_overlap(scratch, v);
            at::assert_no_overlap(scratch, dout);
            at::assert_no_overlap(scratch, lse);
            at::assert_no_overlap(scratch, delta);
            at::assert_no_overlap(scratch, cos);
            at::assert_no_overlap(scratch, sin);
            args.dQ_fp32 = scratch.data_ptr<float>();
        } else {
            args.dQ_fp32 = dq_owned.data_ptr<float>();
        }
    }
    args.dQKV = reinterpret_cast<__nv_bfloat16*>(dqkv.data_ptr<at::BFloat16>());
    if (!direct) {
        dk = torch::empty_like(q);
        dv = torch::empty_like(v);
        args.dK = reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>());
        args.dV = reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>());
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    launch_attn_backward_pack(args, stream, direct, query_owner);
    return dqkv;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "forward_backward",
        &megakernel_forward_backward_impl<false>,
        "L40S persistent megakernel for the 3.23M looped RoPE byte Transformer (forward + CE loss + backward)"
    );
    m.def(
        "forward_backward_staged",
        &megakernel_forward_backward_impl<true>,
        "L40S staged megakernel for the 3.23M looped RoPE byte Transformer (forward + CE loss + backward)"
    );
    m.def(
        "forward_backward_staged_owner",
        &megakernel_forward_backward_impl<true, Schedule::OwnerDx>,
        "L40S staged owner-dX megakernel for the 3.23M looped RoPE byte Transformer"
    );
    m.def(
        "forward_backward_staged_combined",
        &megakernel_forward_backward_impl<true, Schedule::Combined>,
        "L40S staged combined owner-dX/query-owner megakernel for the 3.23M looped RoPE byte Transformer"
    );
    m.def(
        "forward_backward_persistent_combined",
        &megakernel_forward_backward_impl<false, Schedule::Combined>,
        "L40S persistent combined owner-dX/query-owner megakernel for the 3.23M looped RoPE byte Transformer"
    );
    m.def(
        "forward_backward_staged_split", &megakernel_forward_backward_impl<true, Schedule::Split>,
        "Staged split MLP and balanced attention"
    );
    m.def(
        "forward_backward_persistent_split", &megakernel_forward_backward_impl<false, Schedule::Split>,
        "Persistent split MLP and balanced attention"
    );
    m.def("forward_backward_staged_paired", &megakernel_forward_backward_impl<true, Schedule::Paired>);
    m.def("forward_backward_staged_paired_ring2", &megakernel_forward_backward_impl<true, Schedule::PairedRing2>);
    m.def("forward_backward_staged_paired_ring2_lnqkv", &megakernel_forward_backward_impl<true, Schedule::PairedRing2LnQkv>);
    m.def("forward_backward_staged_paired_ring2_lnqkv_reuse", &megakernel_forward_backward_impl<true, Schedule::PairedRing2LnQkvReuse>);
    m.def("forward_backward_staged_loop_stagger_separate", &megakernel_forward_backward_impl<true, Schedule::LoopStaggerSeparate>);
    m.def("forward_backward_staged_loop_stagger_shared", &megakernel_forward_backward_impl<true, Schedule::LoopStaggerShared>);
    m.def("forward_backward_staged_loop_same_visit_shared", &megakernel_forward_backward_impl<true, Schedule::LoopSameVisitShared>);
    m.def("forward_backward_staged_loop_all_visits_shared", &megakernel_forward_backward_impl<true, Schedule::LoopAllVisitsShared>);
    m.def("forward_backward_staged_loop_all_visits_dx64", &megakernel_forward_backward_impl<true, Schedule::LoopDx64>);
    m.def("forward_backward_staged_loop_all_visits_dx128", &megakernel_forward_backward_impl<true, Schedule::LoopDx128>);
    m.def("forward_backward_staged_loop_wide_qkv", &megakernel_forward_backward_impl<true, Schedule::LoopWideQkv>);
    m.def("forward_backward_staged_loop_wide_forward", &megakernel_forward_backward_impl<true, Schedule::LoopWideForward>);
    m.def("forward_backward_staged_loop_wide_dw", &megakernel_forward_backward_impl<true, Schedule::LoopWideDw>);
    m.def("forward_backward_staged_loop_wide_qkv_forward", &megakernel_forward_backward_impl<true, Schedule::LoopWideQkvForward>);
    m.def("forward_backward_staged_loop_wide_all", &megakernel_forward_backward_impl<true, Schedule::LoopWideAll>);
    m.def("forward_backward_staged_loop_wide_qkv_out", &megakernel_forward_backward_impl<true, Schedule::LoopWideQkvOut>);
    m.def("forward_backward_staged_loop_wide_qkv_dw_dz", &megakernel_forward_backward_impl<true, Schedule::LoopWideQkvDwDz>);
    m.def("forward_backward_staged_loop_wide_qkv_out_dw_dz", &megakernel_forward_backward_impl<true, Schedule::LoopWideQkvOutDwDz>);
    m.def("forward_backward_staged_loop_onchip_mlp32", &megakernel_forward_backward_impl<true, Schedule::LoopOnchipMlp32>);
    m.def("forward_backward_staged_loop_onchip_mlp64", &megakernel_forward_backward_impl<true, Schedule::LoopOnchipMlp64>);
    m.def("forward_backward_staged_loop_onchip_mlp128", &megakernel_forward_backward_impl<true, Schedule::LoopOnchipMlp128>);
    m.def("forward_backward_staged_loop_onchip_mlp128_full_sectors",
          &megakernel_forward_backward_impl<true, Schedule::LoopOnchipMlp128FullSectors>);
    m.def("forward_backward_staged_loop_dense_full_sectors",
          &megakernel_forward_backward_impl<true, Schedule::LoopDenseFullSectors>);
    m.def("forward_backward_staged_loop_attention_full_sectors",
          &megakernel_forward_backward_impl<true, Schedule::LoopAttentionFullSectors>);
    m.def("forward_backward_staged_loop_packed_norm_rope",
          &megakernel_forward_backward_impl<true, Schedule::LoopPackedNormRope>);
    m.def("forward_backward_staged_loop_fused_dx_norm",
          &megakernel_forward_backward_impl<true, Schedule::LoopFusedDxNorm>);
    m.def("forward_backward_staged_loop_byte_qkv",
          &megakernel_forward_backward_impl<true, Schedule::LoopByteQkv>);
    m.def("forward_backward_staged_loop_byte_qkv_one_launch",
          &megakernel_forward_backward_impl<true, Schedule::LoopByteQkvOneLaunch>);
    m.def("forward_backward_staged_loop_ln2_mlp",
          &megakernel_forward_backward_impl<true, Schedule::LoopLn2Mlp>);
    m.def("forward_backward_staged_loop_gelu_dw",
          &megakernel_forward_backward_impl<true, Schedule::LoopGeluDw>);
    m.def("forward_backward_staged_loop_kv_prefetch",
          &megakernel_forward_backward_impl<true, Schedule::LoopKvPrefetch>);
    m.def("standalone_dx_resources", &hutter_l40s::standalone_dx_resources);
    m.def("forward_backward_staged_loop_all_visits_queue64", &megakernel_forward_backward_impl<true, Schedule::LoopQueue64>);
    m.def("forward_backward_staged_loop_all_visits_queue64_trace", &megakernel_forward_backward_impl<true, Schedule::LoopQueue64Trace>);
    m.def("forward_backward_staged_loop_all_visits_queue64_cutlass", &megakernel_forward_backward_impl<true, Schedule::LoopQueue64Cutlass>);
    m.def("forward_backward_staged_loop_all_visits_queue64_cutlass_trace", &megakernel_forward_backward_impl<true, Schedule::LoopQueue64CutlassTrace>);
    m.def("forward_backward_staged_paired_panel_dx", &megakernel_forward_backward_impl<true, Schedule::PairedPanelDx>);
    m.def("forward_backward_staged_paired_panel_split", &megakernel_forward_backward_impl<true, Schedule::PairedPanelSplit>);
    m.def("forward_backward_staged_paired_dw_ready", &megakernel_forward_backward_impl<true, Schedule::PairedDwReady>);
    m.def("forward_backward_staged_paired_dw_late", &megakernel_forward_backward_impl<true, Schedule::PairedDwLate>);
    m.def("forward_backward_staged_paired_dw_ready_trace", &megakernel_forward_backward_impl<true, Schedule::PairedDwReadyTrace>);
    m.def("forward_backward_staged_paired_dw_late_trace", &megakernel_forward_backward_impl<true, Schedule::PairedDwLateTrace>);
    m.def("forward_backward_staged_paired_dw_force_trace", &megakernel_forward_backward_impl<true, Schedule::PairedDwForceTrace>);
    m.def("loop_projection_resources", &hutter_l40s::loop_projection_resources);
    m.def("ready_dw_launch_resources", &hutter_l40s::ready_dw_launch_resources);
    m.def("panel_dx_launch_resources", &hutter_l40s::panel_dx_launch_resources,
          "Maximum blocks/SM, registers/thread, shared bytes/block and grid blocks for the panel dX kernel.");
    m.def("ln1_qkv_launch_resources", &hutter_l40s::ln1_qkv_launch_resources,
          "Maximum blocks/SM, registers/thread, dynamic shared bytes/block and grid blocks for each LN1/QKV stage.");
    m.def("forward_backward_staged_paired_ready64", &megakernel_forward_backward_impl<true, Schedule::PairedReady64>);
    m.def("forward_backward_staged_paired_late64", &megakernel_forward_backward_impl<true, Schedule::PairedLate64>);
    m.def("forward_backward_staged_paired_ready64_trace", &megakernel_forward_backward_impl<true, Schedule::PairedReady64Trace>,
          "Return normal outputs plus (ready ns, dX done ns) pairs, one owner block ID per group, then last producer finish ns.");
    m.def("forward_backward_staged_paired_queue64", &megakernel_forward_backward_impl<true, Schedule::PairedQueue64>);
    m.def("forward_backward_staged_paired_queue64_late", &megakernel_forward_backward_impl<true, Schedule::PairedQueue64Late>);
    m.def("forward_backward_staged_paired_queue64_trace", &megakernel_forward_backward_impl<true, Schedule::PairedQueue64Trace>,
          "Return outputs and ready/owner/quadrant timestamps, publisher and consumer SM IDs and last producer finish.");
    m.def("queue64_launch_resources", &hutter_l40s::queue64_launch_resources,
          "Per-mode maximum blocks/SM, registers/thread, dynamic shared bytes/block, grid, producer and consumer blocks.");
    m.def("forward_backward_staged_paired_ring3", &megakernel_forward_backward_impl<true, Schedule::PairedRing3>);
    m.def("forward_backward_staged_paired_ring4", &megakernel_forward_backward_impl<true, Schedule::PairedRing4>);
    m.def("forward_backward_staged_paired_warp2", &megakernel_forward_backward_impl<true, Schedule::PairedWarp2>);
    m.def("forward_backward_staged_paired_warp3", &megakernel_forward_backward_impl<true, Schedule::PairedWarp3>);
    m.def("forward_backward_staged_paired_park2", &megakernel_forward_backward_impl<true, Schedule::PairedPark2>);
    m.def("forward_backward_staged_paired_warp2_occ2", &megakernel_forward_backward_impl<true, Schedule::PairedWarp2Occ>);
    m.def("forward_backward_staged_paired_warp2_three", &megakernel_forward_backward_impl<true, Schedule::PairedWarp2Three>);
    m.def("forward_backward_staged_paired_park2_three", &megakernel_forward_backward_impl<true, Schedule::PairedPark2Three>);
    m.def("mlp_bwd_launch_resources", &hutter_l40s::mlp_bwd_launch_resources,
          "Maximum resident blocks per SM, registers per thread, dynamic shared bytes per block and grid blocks. "
          "Warp modes: none, loader, parked, loader_occ2, three_loader, three_parked.",
          pybind11::arg("slots"), pybind11::arg("fifth_warp") = "none");
    m.def("forward_backward_persistent_paired", &megakernel_forward_backward_impl<false, Schedule::Paired>);
    m.def("workspace_bytes_paired", &get_workspace_bytes_impl<Schedule::Paired>);
    m.def("workspace_bytes_ready64", &get_workspace_bytes_impl<Schedule::PairedReady64>);
    m.def("workspace_bytes_queue64", &get_workspace_bytes_impl<Schedule::PairedQueue64>);
    m.def("forward_backward_staged_retiled", &megakernel_forward_backward_impl<true, Schedule::Retiled>);
    m.def("forward_backward_persistent_retiled", &megakernel_forward_backward_impl<false, Schedule::Retiled>);
    m.def("workspace_bytes_ready_dw", &get_workspace_bytes_impl<Schedule::PairedDwReady>);
    m.def("workspace_bytes_retiled", &get_workspace_bytes_impl<Schedule::Retiled>);
    m.def(
        "workspace_bytes_split", &get_workspace_bytes_impl<Schedule::Split>,
        "Compute split MLP workspace bytes for (wave_size, seq_len)"
    );
    m.def(
        "workspace_bytes",
        &get_workspace_bytes_impl<Schedule::Original>,
        "Compute device workspace bytes required for (wave_size, seq_len)"
    );
    m.def(
        "workspace_bytes_owner",
        &get_workspace_bytes_impl<Schedule::OwnerDx>,
        "Compute owner-dX device workspace bytes required for (wave_size, seq_len)"
    );
    m.def(
        "workspace_bytes_combined",
        &get_workspace_bytes_impl<Schedule::Combined>,
        "Compute combined owner-dX/query-owner device workspace bytes required for (wave_size, seq_len)"
    );
    m.def(
        "mlp_backward_parts",
        &mlp_backward_parts_cuda,
        "Isolated fused MLP backward producer and weight gradients",
        pybind11::arg("h"),
        pybind11::arg("dy"),
        pybind11::arg("up"),
        pybind11::arg("bias"),
        pybind11::arg("down"),
        pybind11::arg("materialize")
    );
    m.def(
        "mlp_owner_dx",
        &mlp_owner_dx_cuda,
        "Isolated owner MLP dX GEMM",
        pybind11::arg("dz"),
        pybind11::arg("up")
    );
    m.def(
        "attn_backward_pack",
        &attn_backward_pack_cuda,
        "Isolated attention backward and packed inverse-RoPE dQKV; optional dq_scratch is caller-owned, dedicated, prezeroed and single-stream",
        pybind11::arg("q"),
        pybind11::arg("k"),
        pybind11::arg("v"),
        pybind11::arg("dout"),
        pybind11::arg("lse"),
        pybind11::arg("delta"),
        pybind11::arg("cos"),
        pybind11::arg("sin"),
        pybind11::arg("direct"),
        pybind11::arg("query_owner") = false,
        pybind11::arg("dq_scratch") = pybind11::none()
    );
}
