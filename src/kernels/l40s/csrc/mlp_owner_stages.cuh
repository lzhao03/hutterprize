#pragma once

#include "mlp_ready_dw_stages.cuh"

namespace hutter_l40s {

constexpr size_t MLP_PANEL_DX_SMEM_BYTES = (WIDTH * 32 + 32 * WIDTH + 32 * 32) * sizeof(__nv_bfloat16);

// One CTA owns 32 token rows across all 256 dX channels. It consumes each
// rounded 32-channel dZ panel locally and keeps its dX sum in registers.
// Only the later weight-gradient GEMMs need the global dZ and GELU outputs.
template <bool Publish = false, bool Trace = false>
__device__ void stage_mlp_panel_dx(
    const __nv_bfloat16* dy, const __nv_bfloat16* down, const __nv_bfloat16* up,
    __nv_bfloat16* saved_pre, __nv_bfloat16* dz, __nv_bfloat16* dx, int rows, uint8_t* smem,
    unsigned* flags = nullptr, unsigned epoch = 0, unsigned long long* trace = nullptr
) {
    constexpr int tokens = 32, channels = 32;
    static_assert(WIDTH == 256 && MLP_DIM % channels == 0 && WARPS_PER_BLOCK == 4);
    auto* s_down = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* s_up = s_down + WIDTH * channels;
    auto* s_dz = s_up + channels * WIDTH;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_row = (warp >> 1) * 16;
    const int warp_half = warp & 1;

    auto load_down = [&](int e) {
        #pragma unroll
        for (int chunk = tid; chunk < WIDTH * channels / 8; chunk += BLOCK_THREADS) {
            const int r = chunk / (channels / 8), c = chunk % (channels / 8) * 8;
            cp_async_cg_16(s_down + swizzle_32(r, c), down + r * MLP_DIM + e + c);
        }
        cp_async_commit();
    };

    for (int tile = blockIdx.x; tile < (rows + tokens - 1) / tokens; tile += gridDim.x) {
        const int base = tile * tokens;
        // Temporarily use the down-weight slot to distribute the dY fragments.
        // Each warp's dY fragments remain in registers for all 32 hidden panels.
        #pragma unroll
        for (int chunk = tid; chunk < tokens * WIDTH / 8; chunk += BLOCK_THREADS) {
            const int r = chunk / (WIDTH / 8), c = chunk % (WIDTH / 8) * 8;
            const bool valid = base + r < rows;
            const auto* src = valid ? dy + (base + r) * WIDTH + c : dy;
            cp_async_cg_16_z(s_down + swizzle_256(r, c), src, valid);
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
        uint32_t dy_frag[WIDTH / 16][4];
        #pragma unroll
        for (int k = 0; k < WIDTH / 16; ++k) {
            auto& a = dy_frag[k];
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        s_down + swizzle_256(warp_row + (lane & 15), k * 16 + ((lane >> 4) * 8)));
        }
        __syncthreads();
        load_down(0);
        float dx_acc[WIDTH / 2 / 8][4] = {};

        #pragma unroll 1
        for (int e = 0; e < MLP_DIM; e += channels) {
            // The new down panel is ready and all warps finished the prior up panel.
            cp_async_wait_all();
            __syncthreads();
            #pragma unroll
            for (int chunk = tid; chunk < channels * WIDTH / 8; chunk += BLOCK_THREADS) {
                const int r = chunk / (WIDTH / 8), c = chunk % (WIDTH / 8) * 8;
                cp_async_cg_16(s_up + swizzle_256(r, c), up + (e + r) * WIDTH + c);
            }
            cp_async_commit();

            float da[channels / 2 / 8][4] = {};
            #pragma unroll
            for (int k = 0; k < WIDTH / 16; ++k) {
                const auto& a = dy_frag[k];
                #pragma unroll
                for (int n = 0; n < channels / 2 / 8; ++n) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, s_down + swizzle_32(k * 16 + (lane & 15), warp_half * 16 + n * 8));
                    mma_m16n8k16_bf16(da[n][0], da[n][1], da[n][2], da[n][3], a[0], a[1], a[2], a[3], b0, b1);
                }
            }
            #pragma unroll
            for (int n = 0; n < channels / 2 / 8; ++n) {
                const int c = warp_half * 16 + n * 8 + 2 * (lane & 3);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = warp_row + (lane >> 2) + half * 8;
                    uint32_t packed_dz = 0;
                    if (base + r < rows) {
                        const int i = (base + r) * MLP_DIM + e + c;
                        const uint32_t pair = ldcg_u32(reinterpret_cast<const uint32_t*>(saved_pre + i));
                        const float z0 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
                        const float z1 = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
                        float cdf0, cdf1, act0, act1;
                        gelu_exact_cdf_and_act(z0, cdf0, act0);
                        gelu_exact_cdf_and_act(z1, cdf1, act1);
                        packed_dz = pack_bf16x2(
                            gelu_exact_grad_from_cdf(z0, cdf0, round_bf16_to_f32(da[n][2 * half])),
                            gelu_exact_grad_from_cdf(z1, cdf1, round_bf16_to_f32(da[n][2 * half + 1])));
                        stcg_u32(dz + i, packed_dz);
                        stcg_u32(saved_pre + i, pack_bf16x2(act0, act1));
                    }
                    *reinterpret_cast<uint32_t*>(s_dz + swizzle_32(r, c)) = packed_dz;
                }
            }

            // dZ and the up weights are ready; backing storage for the down
            // weights can be refilled while all four warps accumulate dX.
            cp_async_wait_all();
            __syncthreads();
            if (e + channels < MLP_DIM) load_down(e + channels);
            #pragma unroll
            for (int k = 0; k < channels; k += 16) {
                uint32_t a[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], s_dz + swizzle_32(warp_row + (lane & 15), k + ((lane >> 4) * 8)));
                #pragma unroll
                for (int n = 0; n < WIDTH / 2 / 8; ++n) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, s_up + swizzle_256(k + (lane & 15), warp_half * (WIDTH / 2) + n * 8));
                    mma_m16n8k16_bf16(dx_acc[n][0], dx_acc[n][1], dx_acc[n][2], dx_acc[n][3],
                                       a[0], a[1], a[2], a[3], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int n = 0; n < WIDTH / 2 / 8; ++n) {
            const int c = warp_half * (WIDTH / 2) + n * 8 + 2 * (lane & 3);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = base + warp_row + (lane >> 2) + half * 8;
                if (r < rows) stcg_u32(dx + r * WIDTH + c, pack_bf16x2(dx_acc[n][2 * half], dx_acc[n][2 * half + 1]));
            }
        }
        if constexpr (Publish) {
            // Join all writer lanes before publishing this group's dZ and GELU.
            __syncthreads();
            if (tid == 0) {
                if constexpr (Trace) trace[tile] = mlp_ready_time();
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flags + tile), "r"(epoch) : "memory");
            }
        }
    }
}

}  // namespace hutter_l40s
