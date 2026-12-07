#pragma once

#include "common.cuh"
#ifdef HUTTER_L40S_CUTLASS
#include "cutlass/gemm/kernel/default_gemm.h"
#endif

namespace hutter_l40s {

constexpr size_t STAGGER_PROJECTION_SMEM_BYTES = 2 * 3 * 64 * 64 * sizeof(__nv_bfloat16);
constexpr size_t WIDE_PROJECTION_SMEM_BYTES = 48 * 1024;

#ifdef HUTTER_L40S_CUTLASS
// Same-visit inputs and outputs form one contiguous row plane. CUTLASS reads
// the row-major [Out, In] weight as a column-major [In, Out] matrix.
template <int In, int Out, bool FullSectors, bool ByteResidual = false, bool PairedSubtiles = false,
          int ResidualLookahead = 0, class Store>
__device__ void stage_wide_projection(
    const __nv_bfloat16* input, const __nv_bfloat16* weight, const float* bias,
    int rows, uint8_t* smem, Store store, const int64_t* tokens = nullptr, const float* residual = nullptr
) {
    using Element = cutlass::bfloat16_t;
    using Row = cutlass::layout::RowMajor;
    using Column = cutlass::layout::ColumnMajor;
    using Output = cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;
    using Gemm = typename cutlass::gemm::kernel::DefaultGemm<
        Element, Row, 8, Element, Column, 8, Element, Row, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>, Output,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
        3, false, cutlass::arch::OpMultiplyAdd>::GemmKernel;
    using Mma = typename Gemm::Mma;
    static_assert(Gemm::kThreadCount == BLOCK_THREADS && In % 32 == 0 && Out % 128 == 0);
    static_assert(sizeof(typename Mma::SharedStorage) <= WIDE_PROJECTION_SMEM_BYTES);
    static_assert(Mma::FragmentC::kElements == 128);
    auto& storage = *reinterpret_cast<typename Mma::SharedStorage*>(smem);
    const int tid = PairedSubtiles ? threadIdx.x % BLOCK_THREADS : threadIdx.x;
    const int warp = PairedSubtiles ? tid / 32 : cutlass::canonical_warp_idx_sync();
    const int lane = tid & 31;
    // Two four-warp groups can cover both column tiles of one 128-row tile.
    // Each group has its own CUTLASS shared storage and the same barrier schedule.
    static_assert(!PairedSubtiles || Out == 256);
    const int first_tile = PairedSubtiles ? 2 * blockIdx.x + threadIdx.x / BLOCK_THREADS : blockIdx.x;
    const unsigned tile_stride = PairedSubtiles ? 2 * gridDim.x : gridDim.x;
    const int tiles = ((rows + 127) / 128) * (Out / 128);
    for (int tile = first_tile; tile < tiles; tile += tile_stride) {
        const int first_row = (tile / (Out / 128)) * 128;
        const int first_col = (tile % (Out / 128)) * 128;
        typename Mma::IteratorA a(typename Mma::IteratorA::Params(Row(In)),
            reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(input)),
            {rows, In}, tid, {first_row, 0});
        typename Mma::IteratorB b(typename Mma::IteratorB::Params(Column(In)),
            reinterpret_cast<Element*>(const_cast<__nv_bfloat16*>(weight)),
            {In, Out}, tid, {0, first_col});
        Mma mma(storage, tid, warp, lane);
        typename Mma::FragmentC accum;
        accum.clear();
        mma(In / 32, accum, a, b, accum);

        // CUTLASS SM80 indexes its warp tiles M-first. Within a warp its
        // accumulator is an N-major array of 16x8 instruction fragments.
        const int warp_row = first_row + (warp % 2) * 64;
        const int warp_col = first_col + (warp / 2) * 64;
        // Each lane writes eight pairs down a column, then moves eight columns across.
        // The unrolled ring carries only ResidualLookahead FP32 pairs in registers.
        static_assert(ResidualLookahead == 0 || (!ByteResidual && FullSectors &&
                      (ResidualLookahead == 2 || ResidualLookahead == 4)));
        const auto load_pair = [&](int pair) {
            const int row = warp_row + (lane >> 2) + (pair % 8) * 8;
            const int col = warp_col + 2 * (lane & 3) + (pair / 8) * 8;
            return row < rows ? load_residual_pair(residual + row * Out + col) : make_float2(0.f, 0.f);
        };
        float2 ring[ResidualLookahead ? ResidualLookahead : 1];
        if constexpr (ResidualLookahead > 0) {
            #pragma unroll
            for (int p = 0; p < ResidualLookahead; ++p) ring[p] = load_pair(p);
        }
        // Keep the 64 token IDs distributed across the warp while writing all columns.
        int token_ids[2];
        if constexpr (ByteResidual) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int r = warp_row + 32 * k + lane;
                token_ids[k] = r < rows ? static_cast<int>(ldcg_i64(tokens + r)) : 0;
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = warp_col + n * 8 + 2 * (lane & 3);
            float2 bias_pair;
            if (FullSectors && reinterpret_cast<uintptr_t>(bias) % alignof(float2) == 0) {
                bias_pair = __ldg(reinterpret_cast<const float2*>(bias + col));
            } else {
                bias_pair = make_float2(__ldg(bias + col), __ldg(bias + col + 1));
            }
            const float b0 = round_bf16_to_f32(bias_pair.x);
            const float b1 = round_bf16_to_f32(bias_pair.y);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = warp_row + m * 16 + (lane >> 2) + half * 8;
                    const auto source = [&] {
                        if constexpr (ResidualLookahead > 0) {
                            const int pair = 8 * n + 2 * m + half;
                            const int slot = pair % ResidualLookahead;
                            const float2 ready = ring[slot];
                            if (pair + ResidualLookahead < 64) ring[slot] = load_pair(pair + ResidualLookahead);
                            return ready;
                        } else if constexpr (ByteResidual) {
                            return __shfl_sync(0xffffffffu, token_ids[m / 2], (m % 2) * 16 + half * 8 + (lane >> 2));
                        } else {
                            return 0;
                        }
                    }();
                    if (row < rows) {
                        const int i = 4 * (4 * n + m) + 2 * half;
                        store(source, row * Out + col, round_bf16_to_f32(accum[i] + b0),
                              round_bf16_to_f32(accum[i + 1] + b1));
                    }
                }
            }
        }
        if (tile + tile_stride < tiles) __syncthreads();
    }
}

static __device__ void stage_byte_residual(
    const __nv_bfloat16* attn, const __nv_bfloat16* weight, const float* bias,
    const float* embedding, const int64_t* tokens, float* out, int rows, uint8_t* smem
) {
    stage_wide_projection<WIDTH, WIDTH, true, true>(attn, weight, bias, rows, smem,
        [=](int byte, int i, float y0, float y1) {
            const float* pair = embedding + byte * WIDTH + i % WIDTH;
            if (reinterpret_cast<uintptr_t>(embedding) % alignof(float2) == 0) {
                add_residual_pair(pair, out + i, y0, y1);
            } else {
                stcg_f32(out + i, __ldg(pair) + y0);
                stcg_f32(out + i + 1, __ldg(pair + 1) + y1);
            }
        }, tokens);
}
#endif

// The two inputs belong to different sequence groups visiting the same physical
// block. Each warp holds independent accumulators for both visits. Its B fragment
// stays in registers while both sets of A fragments consume it.
template <int In, int Out, bool Wide, bool FullSectors = false, class Store>
__device__ void stage_stagger_projection(
    const __nv_bfloat16* input_a, const __nv_bfloat16* input_b,
    const __nv_bfloat16* weight, const float* bias, int rows, uint8_t* smem, Store store
) {
    if constexpr (Wide) {
#ifdef HUTTER_L40S_CUTLASS
        stage_wide_projection<In, Out, FullSectors>(input_a, weight, bias, 2 * rows, smem, store);
#else
        static_assert(!Wide, "wide forward projections require CUTLASS");
#endif
        return;
    }
    constexpr int tile = 64;
    constexpr int panel_size = tile * tile;
    static_assert(In % tile == 0 && Out % tile == 0 && BLOCK_THREADS == 128);
    auto* buffers = reinterpret_cast<__nv_bfloat16*>(smem);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = (warp >> 1) * 32;
    const int warp_col = (warp & 1) * 32;
    const int tiles = ((rows + tile - 1) / tile) * (Out / tile);

    for (int id = blockIdx.x; id < tiles; id += gridDim.x) {
        const int first_row = (id / (Out / tile)) * tile;
        const int first_col = (id % (Out / tile)) * tile;
        float acc[2][2][4][4] = {};
        auto load = [&](int panel) {
            auto* slot = buffers + (panel & 1) * 3 * panel_size;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int chunk = i * BLOCK_THREADS + threadIdx.x;
                const int r = chunk >> 3;
                const int c = (chunk & 7) << 3;
                const int k = panel * tile + c;
                const bool valid = first_row + r < rows;
                const int src = valid ? (first_row + r) * In + k : 0;
                auto* dst = slot + swizzle_64(r, c);
                cp_async_cg_16_z(dst, input_a + src, valid);
                cp_async_cg_16_z(dst + panel_size, input_b + src, valid);
                cp_async_cg_16(dst + 2 * panel_size, weight + (first_col + r) * In + k);
            }
            cp_async_commit();
        };
        load(0);
        #pragma unroll 1
        for (int panel = 0; panel < In / tile; ++panel) {
            if (panel + 1 < In / tile) {
                load(panel + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
            const auto* slot = buffers + (panel & 1) * 3 * panel_size;
            #pragma unroll
            for (int k = 0; k < tile; k += 16) {
                uint32_t af[2][2][4];
                #pragma unroll
                for (int visit = 0; visit < 2; ++visit) {
                    #pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        const int r = warp_row + m * 16 + (lane & 15);
                        const int c = k + ((lane >> 4) << 3);
                        auto& a = af[visit][m];
                        ldmatrix_x4(a[0], a[1], a[2], a[3],
                                    slot + visit * panel_size + swizzle_64(r, c));
                    }
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int r = warp_col + n * 8 + (lane & 7);
                    const int c = k + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, slot + 2 * panel_size + swizzle_64(r, c));
                    #pragma unroll
                    for (int visit = 0; visit < 2; ++visit) {
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            auto& d = acc[visit][m][n];
                            auto& a = af[visit][m];
                            mma_m16n8k16_bf16(d[0], d[1], d[2], d[3],
                                              a[0], a[1], a[2], a[3], b0, b1);
                        }
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col = first_col + warp_col + n * 8 + 2 * (lane & 3);
            const float b0 = round_bf16_to_f32(__ldg(bias + col));
            const float b1 = round_bf16_to_f32(__ldg(bias + col + 1));
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int row = first_row + warp_row + m * 16 + (lane >> 2) + half * 8;
                    if (row < rows) {
                        #pragma unroll
                        for (int visit = 0; visit < 2; ++visit) {
                            const auto& d = acc[visit][m][n];
                            store(visit, row * Out + col,
                                  round_bf16_to_f32(d[2 * half] + b0),
                                  round_bf16_to_f32(d[2 * half + 1] + b1));
                        }
                    }
                }
            }
        }
    }
}

template <bool Wide = false>
__device__ void stage_stagger_mlp_up(
    const __nv_bfloat16* input_a, const __nv_bfloat16* input_b,
    const __nv_bfloat16* weight, const float* bias, __nv_bfloat16* pre_a, __nv_bfloat16* pre_b,
    __nv_bfloat16* act_a, __nv_bfloat16* act_b, int rows, uint8_t* smem
) {
    stage_stagger_projection<WIDTH, MLP_DIM, Wide>(input_a, input_b, weight, bias, rows, smem,
        [=](int visit, int i, float z0, float z1) {
            stcg_u32((visit ? pre_b : pre_a) + i, pack_bf16x2(z0, z1));
            stcg_u32((visit ? act_b : act_a) + i, pack_bf16x2(gelu_exact(z0), gelu_exact(z1)));
        });
}

template <int In, bool Wide = false, bool FullSectors = false>
__device__ void stage_stagger_residual(
    const __nv_bfloat16* input_a, const __nv_bfloat16* input_b,
    const __nv_bfloat16* weight, const float* bias, const float* residual_a, const float* residual_b,
    float* out_a, float* out_b, int rows, uint8_t* smem
) {
    stage_stagger_projection<In, WIDTH, Wide, FullSectors>(input_a, input_b, weight, bias, rows, smem,
        [=](int visit, int i, float y0, float y1) {
            const auto* residual = visit ? residual_b : residual_a;
            auto* out = visit ? out_b : out_a;
            if constexpr (FullSectors) {
                add_residual_pair(residual + i, out + i, y0, y1);
            } else {
                stcg_f32(out + i, ldcg_f32(residual + i) + y0);
                stcg_f32(out + i + 1, ldcg_f32(residual + i + 1) + y1);
            }
        });
}

}  // namespace hutter_l40s
