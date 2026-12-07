#pragma once

#include "common.cuh"
#include <type_traits>

namespace hutter_l40s {

// -----------------------------------------------------------------------------
// Preamble: cast all 17 FP32 weights -> BF16, zero all 17 FP32 dW + atomic
// scratch buffers, and count valid (non-ignore) target tokens across the batch.
// -----------------------------------------------------------------------------

__device__ __forceinline__ void cast_and_zero_matrix(
    const float* src_w, __nv_bfloat16* dst_w_bf16, float* dst_dw, int numel,
    int gtid, int gstride
) {
    for (int i = gtid; i < numel; i += gstride) {
        stcg_bf16(&dst_w_bf16[i], f32_to_bf16(ldcg_f32(&src_w[i])));
        stcg_f32(&dst_dw[i], 0.0f);
    }
}

template <bool OverwriteNormGrad = false>
__device__ void stage_preamble(const MegakernelArgs& args, int Mw) {
    const int gtid = blockIdx.x * BLOCK_THREADS + threadIdx.x;
    const int gstride = gridDim.x * BLOCK_THREADS;

    // 1. Cast tied embedding & all 4 physical blocks' 2D weights to BF16 and zero dW.
    cast_and_zero_matrix(args.emb_w, args.emb_w_bf16, args.d_emb_w, VOCAB * WIDTH, gtid, gstride);
    #pragma unroll
    for (int b = 0; b < PHYS_BLOCKS; ++b) {
        cast_and_zero_matrix(
            args.blocks[b].qkv_w, args.blocks_bf16[b].qkv_w, args.blocks[b].d_qkv_w,
            QKV_DIM * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].out_w, args.blocks_bf16[b].out_w, args.blocks[b].d_out_w,
            WIDTH * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].up_w, args.blocks_bf16[b].up_w, args.blocks[b].d_up_w,
            MLP_DIM * WIDTH, gtid, gstride
        );
        cast_and_zero_matrix(
            args.blocks[b].dn_w, args.blocks_bf16[b].dn_w, args.blocks[b].d_dn_w,
            WIDTH * MLP_DIM, gtid, gstride
        );
    }

    // 2. Zero atomic accumulation scratch buffers (invariant maintained by consumers).
    const int scratch_elems = Mw * WIDTH;
    if (!OverwriteNormGrad || args.dQ_fp32 != nullptr) {
        for (int i = gtid; i < scratch_elems; i += gstride) {
            if constexpr (!OverwriteNormGrad) stcg_f32(&args.d_h_norm[i], 0.0f);
            if (args.dQ_fp32 != nullptr) stcg_f32(&args.dQ_fp32[i], 0.0f);
        }
    }

    // 3. Count valid targets y != -100 across the entire [B, T] batch.
    const int total_tokens = args.batch_size * args.seq_len;
    unsigned int local_valid = 0u;
    for (int i = gtid; i < total_tokens; i += gstride) {
        const int64_t id = ldcg_i64(&args.x[i]);
        const int64_t tgt = ldcg_i64(&args.y[i]);
        if (id < 0 || id >= VOCAB || (tgt != IGNORE_INDEX && (tgt < 0 || tgt >= VOCAB))) {
            __trap();
        }
        if (tgt != IGNORE_INDEX) {
            local_valid += 1u;
        }
    }
    // Warp-reduce then atomicAdd once per warp.
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 16);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 8);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 4);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 2);
    local_valid += __shfl_xor_sync(0xffffffffu, local_valid, 1);
    if ((threadIdx.x & 31) == 0 && local_valid > 0u) {
        atomicAdd(&args.sync->valid_count, local_valid);
    }
}

// -----------------------------------------------------------------------------
// Embedding forward: x[wave_tok_offset..+Mw] -> FP32 x_in[0] [Mw, 256]
// -----------------------------------------------------------------------------

template <bool FullSectors = false>
__device__ void stage_embed_fwd(const MegakernelArgs& args, int wave_tok_offset, int Mw) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    for (int r = global_warp; r < Mw; r += total_warps) {
        int64_t tok = ldcg_i64(&args.x[wave_tok_offset + r]);
        const float* src = args.emb_w + tok * WIDTH;
        float* dst = args.x_in[0] + r * WIDTH;
        if constexpr (FullSectors) {
            if (reinterpret_cast<uintptr_t>(src) % alignof(uint4) == 0) {
                #pragma unroll
                for (int col = lane * 4; col < WIDTH; col += 32 * 4) {
                    stcg_u4(dst + col, ldcg_u4(src + col));
                }
                continue;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = FullSectors ? 32 * j + lane : lane * 8 + j;
            stcg_f32(dst + col, ldcg_f32(src + col));
        }
    }
}

// -----------------------------------------------------------------------------
// Embedding backward: conflict-free byte-bucket scan accumulating dh -> d_emb_w
// -----------------------------------------------------------------------------

static __device__ void stage_embed_bwd(
    const MegakernelArgs& args, int wave_tok_offset, int Mw, uint8_t* smem
) {
    uint8_t* s_toks = smem + 16;  // 4096 bytes for token chunk

    constexpr int CHUNK = 4096;
    const int tid = threadIdx.x;
    const int d0 = tid;
    const int d1 = tid + 128;

    for (int v = blockIdx.x; v < VOCAB; v += gridDim.x) {
        __syncthreads();

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (int base = 0; base < Mw; base += CHUNK) {
            int len = min(CHUNK, Mw - base);
            for (int i = tid; i < len; i += BLOCK_THREADS) {
                s_toks[i] = static_cast<uint8_t>(ldcg_i64(&args.x[wave_tok_offset + base + i]));
            }
            __syncthreads();

            // Warp-convergent ballot scan: all 128 threads cooperatively read matching rows.
            for (int i0 = 0; i0 < len; i0 += 32) {
                int lane = tid & 31;
                int idx = i0 + lane;
                bool match = (idx < len) && (s_toks[idx] == static_cast<uint8_t>(v));
                uint32_t mask = __ballot_sync(0xffffffffu, match);
                while (mask != 0u) {
                    int bit = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    int row = base + i0 + bit;
                    acc0 += ldcg_f32(&args.dh[row * WIDTH + d0]);
                    acc1 += ldcg_f32(&args.dh[row * WIDTH + d1]);
                }
            }
            __syncthreads();
        }

        if (acc0 != 0.0f) atomicAdd(&args.d_emb_w[v * WIDTH + d0], acc0);
        if (acc1 != 0.0f) atomicAdd(&args.d_emb_w[v * WIDTH + d1], acc1);
    }
}

// -----------------------------------------------------------------------------
// LayerNorm forward: FP32 x [Mw, 256] -> BF16 y [Mw, 256] + FP32 mean/rstd
// -----------------------------------------------------------------------------

// The warp owns a full row, eight naturally aligned consecutive floats per lane.
__device__ __forceinline__ void load_ln_f32x8(const float* src, float (&v)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const uint4 u = ldcg_u4(src + j);
        v[j] = __uint_as_float(u.x);
        v[j + 1] = __uint_as_float(u.y);
        v[j + 2] = __uint_as_float(u.z);
        v[j + 3] = __uint_as_float(u.w);
    }
}

// Two neighboring lanes cooperate on two complete 32-byte sectors, then swap
// the four middle words so each lane owns its original eight consecutive floats.
struct LnSectorPair { uint4 lo, hi; };

template <bool ReadOnly>
__device__ __forceinline__ LnSectorPair load_ln_sector_pair(const float* row, int lane) {
    const float* first = row + (lane & ~1) * 8 + (lane & 1) * 4;
    const uint4 lo = ReadOnly ? __ldg(reinterpret_cast<const uint4*>(first)) : ldcg_u4(first);
    const uint4 hi = ReadOnly ? __ldg(reinterpret_cast<const uint4*>(first + 8)) : ldcg_u4(first + 8);
    return {lo, hi};
}

__device__ __forceinline__ void unpack_ln_sector_pair(LnSectorPair pair, int lane, float (&v)[8]) {
    const bool odd = (lane & 1) != 0;
    const uint4 lo = pair.lo, hi = pair.hi;
    const uint32_t low[4] = {lo.x, lo.y, lo.z, lo.w};
    const uint32_t high[4] = {hi.x, hi.y, hi.z, hi.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? low[j] : high[j], 1);
        v[j] = __uint_as_float(odd ? peer : low[j]);
        v[4 + j] = __uint_as_float(odd ? high[j] : peer);
    }
}

template <bool ReadOnly>
__device__ __forceinline__ void load_ln_full_sectors(const float* row, int lane, float (&v)[8]) {
    if constexpr (ReadOnly) {
        // Gamma and beta may be contiguous slices with a non-vector-aligned base.
        if (reinterpret_cast<uintptr_t>(row) % alignof(uint4) != 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __ldg(row + lane * 8 + j);
            return;
        }
    }
    unpack_ln_sector_pair(load_ln_sector_pair<ReadOnly>(row, lane), lane, v);
}

// Inverse lane exchange of load_ln_full_sectors for the FP32 residual gradient.
__device__ __forceinline__ void store_ln_full_sectors(float* row, int lane, const float (&v)[8]) {
    const bool odd = lane & 1;
    float* first = row + (lane & ~1) * 8 + (lane & 1) * 4;
    uint32_t lo[4], hi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t a = __float_as_uint(v[j]), b = __float_as_uint(v[j + 4]);
        const uint32_t peer = __shfl_xor_sync(0xffffffffu, odd ? a : b, 1);
        lo[j] = odd ? peer : a;
        hi[j] = odd ? b : peer;
    }
    stcg_u4(first, make_uint4(lo[0], lo[1], lo[2], lo[3]));
    stcg_u4(first + 8, make_uint4(hi[0], hi[1], hi[2], hi[3]));
}

// An MMA warp accesses eight residual rows at once. Offset the groups of eight
// adjacent FP32 channels across shared-memory banks while preserving vector alignment.
__device__ __forceinline__ int shared_residual_index(int row, int col) {
    return row * WIDTH + (col ^ ((row & 3) * 8));
}

template <bool TileLocal = false, bool FullSectors = false, bool PackStats = false, bool ReadOnlyInput = false,
          int TileRows = 64, int TileWarps = WARPS_PER_BLOCK, bool SharedResidual = false, bool PanelMajor = false,
          bool PrefetchRow = false, int PanelRows = TileRows, bool InterleaveRowHalves = false>
__device__ __forceinline__ void stage_layernorm_fwd(
    const float* x, const float* gamma, const float* beta,
    __nv_bfloat16* y_bf16, float* mean_out, float* rstd_out,
    int Mw, bool save_stats, int first_row = 0, __nv_bfloat16* shared_rows = nullptr
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    static_assert(!PanelMajor || (TileLocal && WIDTH % 64 == 0 && PanelRows >= TileRows));
    static_assert(!InterleaveRowHalves || (PanelMajor && TileRows == 128 && PanelRows == 128));
    const auto shared_index = [lane](int row) {
        const int col = lane * 8;
        // Each TMEM warp band then contains 16 rows from each logical 64-token half.
        if constexpr (InterleaveRowHalves) row = (row & 15) + ((row & 48) << 1) + ((row & 64) >> 2);
        // A K-major MMA descriptor reads consecutive [TileRows, 64] panels.
        if constexpr (PanelMajor) return (col / 64) * PanelRows * 64 + swizzle_64(row, col % 64);
        return swizzle_256(row, col);
    };

    float g[8], b[8];
    if constexpr (FullSectors) {
        load_ln_full_sectors<true>(gamma, lane, g);
        load_ln_full_sectors<true>(beta, lane, b);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            g[j] = __ldg(&gamma[lane * 8 + j]);
            b[j] = __ldg(&beta[lane * 8 + j]);
        }
    }

    // Eight successive rows per warp let lanes 0..7 publish two complete
    // sectors of statistics. Each row retains its original arithmetic order.
    constexpr int rows_per_group = PackStats ? 8 : 1;
    const int first = TileLocal ? first_row + warp_id * rows_per_group : global_warp * rows_per_group;
    const int end = TileLocal ? first_row + TileRows : Mw;
    const int stride = (TileLocal ? TileWarps : total_warps) * rows_per_group;
    static_assert(!PrefetchRow || (TileLocal && FullSectors && PackStats && !ReadOnlyInput && !SharedResidual));
    LnSectorPair prefetched;
    if constexpr (PrefetchRow) {
        if (first < end && first < Mw) prefetched = load_ln_sector_pair<false>(x + first * WIDTH, lane);
    }
    for (int group = first; group < end; group += stride) {
        float saved_mean = 0.f, saved_rstd = 0.f;
        #pragma unroll 1
        for (int offset = 0; offset < rows_per_group; ++offset) {
            const int r = group + offset;
            if constexpr (TileLocal) {
                if (r >= Mw) {
                    *reinterpret_cast<uint4*>(&shared_rows[shared_index(r - first_row)]) = make_uint4(0, 0, 0, 0);
                    continue;
                }
            }
            const int input_row = SharedResidual ? r - first_row : r;
            const float* x_row = x + input_row * WIDTH + lane * 8;
            float v[8];
            if constexpr (PrefetchRow) {
                const LnSectorPair current = prefetched;
                // Cross the gap between this warp's two groups of eight rows.
                // Leave the next input in load registers until its own lane exchange.
                const int next = offset + 1 < rows_per_group ? r + 1 : group + stride;
                if (next < end && next < Mw) prefetched = load_ln_sector_pair<false>(x + next * WIDTH, lane);
                unpack_ln_sector_pair(current, lane, v);
            } else if constexpr (SharedResidual) {
                static_assert(FullSectors && TileLocal);
                const auto* src = reinterpret_cast<const float4*>(x + shared_residual_index(input_row, lane * 8));
                const float4 lo = src[0], hi = src[1];
                v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
                v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
            } else if constexpr (FullSectors) load_ln_full_sectors<ReadOnlyInput>(x + r * WIDTH, lane, v);
            else if constexpr (TileLocal) load_ln_f32x8(x_row, v);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if constexpr (!TileLocal && !FullSectors) v[j] = ldcg_f32(&x_row[j]);
                s += v[j];
            }
            float mean = warp_sum(s) * (1.0f / static_cast<float>(WIDTH));
            float sq = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float d = v[j] - mean;
                sq += d * d;
            }
            float rstd = rsqrtf(warp_sum(sq) * (1.0f / static_cast<float>(WIDTH)) + LN_EPS);
            if (save_stats) {
                if constexpr (PackStats) {
                    if (lane == offset) {
                        saved_mean = mean;
                        saved_rstd = rstd;
                    }
                } else if (lane == 0) {
                    stcg_f32(&mean_out[r], mean);
                    stcg_f32(&rstd_out[r], rstd);
                }
            }

            uint4 packed;
            packed.x = pack_bf16x2((v[0] - mean) * rstd * g[0] + b[0], (v[1] - mean) * rstd * g[1] + b[1]);
            packed.y = pack_bf16x2((v[2] - mean) * rstd * g[2] + b[2], (v[3] - mean) * rstd * g[3] + b[3]);
            packed.z = pack_bf16x2((v[4] - mean) * rstd * g[4] + b[4], (v[5] - mean) * rstd * g[5] + b[5]);
            packed.w = pack_bf16x2((v[6] - mean) * rstd * g[6] + b[6], (v[7] - mean) * rstd * g[7] + b[7]);
            if constexpr (TileLocal) {
                *reinterpret_cast<uint4*>(&shared_rows[shared_index(r - first_row)]) = packed;
                if (!save_stats) continue;  // Only the first output tile saves global inputs for backward.
            }
            stcg_u4(&y_bf16[r * WIDTH + lane * 8], packed);
        }
        if constexpr (PackStats) {
            if (save_stats && lane < 8 && group + lane < Mw) {
                stcg_f32(mean_out + group + lane, saved_mean);
                stcg_f32(rstd_out + group + lane, saved_rstd);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused LayerNorm backward + residual add + optional BF16 cast of dh,
// zeroing FP32 accumulation scratch as it is consumed. BF16 scratch is written
// in full by the next GEMM and is read only here.
// -----------------------------------------------------------------------------

template <bool FullSectors = false, bool SharedDX = false, bool ByteInput = false, typename Grad>
__device__ void stage_layernorm_bwd_res(
    float* dh_io, __nv_bfloat16* dY_bf16_out, Grad* d_h_norm,
    const float* x_saved, const float* mean_saved, const float* rstd_saved,
    const float* gamma, int Mw, bool add_residual, bool write_dy_bf16, int first_row = 0,
    const int64_t* tokens = nullptr
) {
    constexpr bool packed_grad = std::is_same_v<std::remove_const_t<Grad>, __nv_bfloat16>;
    static_assert(packed_grad || std::is_same_v<Grad, float>);
    static_assert(!SharedDX || (FullSectors && packed_grad));
    static_assert(!ByteInput || SharedDX);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = SharedDX ? blockDim.x >> 5 : gridDim.x * WARPS_PER_BLOCK;
    const int owning_warp = SharedDX ? warp_id : blockIdx.x * WARPS_PER_BLOCK + warp_id;

    float g[8];
    if constexpr (FullSectors) {
        load_ln_full_sectors<true>(gamma, lane, g);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) g[j] = __ldg(&gamma[lane * 8 + j]);
    }

    constexpr int rows_per_group = FullSectors ? 8 : 1;
    const int stride = total_warps * rows_per_group;
    for (int group = owning_warp * rows_per_group; group < Mw; group += stride) {
        float saved_mean = 0.f, saved_rstd = 0.f;
        int saved_byte = 0;
        if constexpr (FullSectors) {
            if (lane < 8) {
                saved_mean = ldcg_f32(mean_saved + first_row + group + lane);
                saved_rstd = ldcg_f32(rstd_saved + first_row + group + lane);
                if constexpr (ByteInput) saved_byte = static_cast<int>(ldcg_i64(tokens + first_row + group + lane));
            }
        }
        #pragma unroll 1
        for (int offset = 0; offset < rows_per_group; ++offset) {
            const int r = first_row + group + offset;
            float mean, rstd;
            if constexpr (FullSectors) {
                mean = __shfl_sync(0xffffffffu, saved_mean, offset);
                rstd = __shfl_sync(0xffffffffu, saved_rstd, offset);
            } else {
                mean = ldcg_f32(&mean_saved[r]);
                rstd = ldcg_f32(&rstd_saved[r]);
            }
            const int x_index = ByteInput ? __shfl_sync(0xffffffffu, saved_byte, offset) : r;
            const float* x_base = x_saved + x_index * WIDTH;
            const float* x_row = x_base + lane * 8;
            // The fused GEMM rounds to BF16 in a swizzled shared tile. All
            // other arguments use global row coordinates in both schedules.
            const int dy_index = SharedDX ? swizzle_256(group + offset, lane * 8) : r * WIDTH + lane * 8;
            Grad* dy_row = d_h_norm + dy_index;
            float* dh_row = dh_io + r * WIDTH + lane * 8;

            float xhat[8], dg[8];
            float values[8], gradient[8], residual[8];
            if constexpr (packed_grad) {
                if constexpr (FullSectors) load_ln_full_sectors<ByteInput>(x_base, lane, values);
                else load_ln_f32x8(x_row, values);
                const uint4 u = SharedDX ? *reinterpret_cast<const uint4*>(dy_row) : ldcg_u4(dy_row);
                const uint32_t pair[4] = {u.x, u.y, u.z, u.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gradient[2 * j] = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair[j])));
                    gradient[2 * j + 1] = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair[j] >> 16)));
                }
            }
            float sg = 0.0f;
            float sgx = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xv, dyv;
                if constexpr (packed_grad) {
                    xv = values[j];
                    dyv = gradient[j];
                } else {
                    xv = ldcg_f32(&x_row[j]);
                    dyv = round_bf16_to_f32(ldcg_f32(&dy_row[j]));
                    stcg_f32(&dy_row[j], 0.0f);
                }
                xhat[j] = (xv - mean) * rstd;
                dg[j] = dyv * g[j];
                sg += dg[j];
                sgx += dg[j] * xhat[j];
            }
            float mean_g = warp_sum(sg) * (1.0f / static_cast<float>(WIDTH));
            float mean_gx = warp_sum(sgx) * (1.0f / static_cast<float>(WIDTH));

            float out[8];
            if constexpr (packed_grad) {
                if (add_residual) {
                    if constexpr (FullSectors) load_ln_full_sectors<false>(dh_io + r * WIDTH, lane, residual);
                    else load_ln_f32x8(dh_row, residual);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float dx = rstd * (dg[j] - mean_g - xhat[j] * mean_gx);
                if (add_residual) {
                    if constexpr (packed_grad) dx += residual[j];
                    else dx += ldcg_f32(&dh_row[j]);
                }
                out[j] = dx;
                if constexpr (!packed_grad) stcg_f32(&dh_row[j], dx);
            }
            if constexpr (packed_grad && FullSectors) {
                store_ln_full_sectors(dh_io + r * WIDTH, lane, out);
            } else if constexpr (packed_grad) {
                #pragma unroll
                for (int j = 0; j < 8; j += 4) {
                    stcg_u4(dh_row + j, make_uint4(__float_as_uint(out[j]), __float_as_uint(out[j + 1]),
                                                  __float_as_uint(out[j + 2]), __float_as_uint(out[j + 3])));
                }
            }
            if (write_dy_bf16) {
                uint4 packed;
                packed.x = pack_bf16x2(out[0], out[1]);
                packed.y = pack_bf16x2(out[2], out[3]);
                packed.z = pack_bf16x2(out[4], out[5]);
                packed.w = pack_bf16x2(out[6], out[7]);
                stcg_u4(&dY_bf16_out[r * WIDTH + lane * 8], packed);
            }
        }
    }
}

template <bool AddResidual, bool ByteInput = false>
__device__ __forceinline__ void stage_shared_dx_norm(
    float* dh, __nv_bfloat16* dy_out, const __nv_bfloat16* tile_dx,
    const float* x_saved, const float* mean_saved, const float* rstd_saved,
    const float* gamma, int first_row, int valid_rows, bool write_dy, const int64_t* tokens = nullptr
) {
    // The caller has synchronized its GEMM epilogue, and each tile contains
    // whole groups of eight rows (supported sequence lengths are multiples of 16).
    stage_layernorm_bwd_res<true, true, ByteInput>(dh, dy_out, tile_dx, x_saved, mean_saved, rstd_saved,
                                                  gamma, valid_rows, AddResidual, write_dy, first_row, tokens);
}

// -----------------------------------------------------------------------------
// Fused QKV GEMM + bias + in-register RoPE -> [W, H, T, 64] Q, K, V
// Tile: 64 tokens x (1 or 2 heads), BK=32, double-buffered SMEM = 16 or 24 KiB.
// -----------------------------------------------------------------------------

template <bool TwoHeads = false, bool FuseLn = false, bool ReuseLn = false, bool FullSectorLn = false,
          bool FullSectorRope = false, bool ByteTable = false>
__device__ void stage_qkv_rope_fwd(
    const __nv_bfloat16* h_norm, const __nv_bfloat16* W_qkv, const float* b_qkv,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V,
    int W, int T, uint8_t* smem, const float* x = nullptr,
    const float* ln_weight = nullptr, const float* ln_bias = nullptr,
    float* mean_out = nullptr, float* rstd_out = nullptr, __nv_bfloat16* saved_ln = nullptr
) {
    static_assert(!FuseLn || TwoHeads);
    static_assert(!ReuseLn || FuseLn);
    static_assert(!ByteTable || (FuseLn && FullSectorLn && FullSectorRope));
    const int Mw = W * T;
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int heads_per_tile = TwoHeads ? 2 : 1;
    constexpr int tile_cols = heads_per_tile * HEAD_DIM;
    constexpr int warp_cols = tile_cols / 2;
    constexpr int warp_n_fragments = warp_cols / 8;
    static_assert(HEADS % heads_per_tile == 0);
    constexpr int num_n_tiles = QKV_DIM / tile_cols;
    const int total_tiles = num_m_tiles * num_n_tiles;

    // Fused layout: 32 KiB of normalized rows and two 8 KiB QKV weight panels.
    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(FuseLn ? smem : smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A0 + (FuseLn ? 64 * WIDTH : 2 * 64 * 32);
    __nv_bfloat16* s_B1 = s_B0 + tile_cols * 32;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;  // 0..1 (32 rows each)
    const int warp_n = warp_id & 1;   // 0..1 (warp_cols columns each)
    const int g_id = lane >> 2;       // 0..7
    const int t_in_g = lane & 3;      // 0..3

    auto project_tile = [&](int m_tile, int n_tile) {
        __syncthreads();

        int m_base = m_tile * 64;
        int n_base = n_tile * tile_cols;

        float acc[2][warp_n_fragments][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < warp_n_fragments; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        // Load one input panel, shared by all output heads in this tile.
        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row = chunk >> 2;                 // 0..63
                int col = (chunk & 3) << 3;           // 0, 8, 16, 24
                if constexpr (!FuseLn) {
                    int gm = m_base + row;
                    bool valid_m = gm < Mw;
                    const __nv_bfloat16* src_a = valid_m ? &h_norm[gm * WIDTH + k_base + col] : h_norm;
                    cp_async_cg_16_z(&s_A[stage][swizzle_32(row, col)], src_a, valid_m);
                }

                #pragma unroll
                for (int h = 0; h < heads_per_tile; ++h) {
                    int wr = row + h * HEAD_DIM;
                    const __nv_bfloat16* src_b = &W_qkv[(n_base + wr) * WIDTH + k_base + col];
                    cp_async_cg_16(&s_B[stage][swizzle_32(wr, col)], src_b);
                }
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);
        if constexpr (FuseLn) {
            if (!ReuseLn || n_tile == 0) {
                stage_layernorm_fwd<true, FullSectorLn, FullSectorRope, ByteTable>(x, ln_weight, ln_bias, saved_ln, mean_out, rstd_out,
                                          Mw, n_tile == 0, m_base, s_A0);
            }
        }

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        FuseLn ? &s_A0[swizzle_256(sr, kb * 32 + sc)] : &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < warp_n_fragments; ++nt) {
                    uint32_t b0, b1;
                    int sr = warp_n * warp_cols + nt * 8 + (lane & 7);
                    int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_B[cur][swizzle_32(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue: add bias, round to BF16, apply in-register RoPE to Q and K, store [W, H, T, 64].
        const int which = n_base / WIDTH;  // 0=Q, 1=K, 2=V
        const int warp_first_col = n_base + warp_n * warp_cols;
        const int head = (warp_first_col % WIDTH) / HEAD_DIM;
        __nv_bfloat16* dst_base = (which == 0) ? Q : ((which == 1) ? K : V);

        #pragma unroll
        for (int nt = 0; nt < warp_n_fragments; nt += FullSectorRope ? 2 : 1) {
            const int first_col = warp_first_col + nt * 8;
            const int first_dim = first_col % HEAD_DIM;
            const int lane_col = first_col + 2 * t_in_g;
            auto load_bias = [&](int c) {
                float2 b;
                if constexpr (FullSectorRope) b = load_readonly_f32_pair(b_qkv + c);
                else b = make_float2(__ldg(b_qkv + c), __ldg(b_qkv + c + 1));
                return make_float2(round_bf16_to_f32(b.x), round_bf16_to_f32(b.y));
            };
            const float2 bias = load_bias(lane_col);
            float2 next_bias;
            if constexpr (FullSectorRope) next_bias = load_bias(lane_col + 8);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                auto store_row = [&](int r, int reg) {
                    if (r >= Mw) return;
                    const int bw = r / T;
                    const int t = r - bw * T;
                    __nv_bfloat16* dst = ByteTable
                        ? dst_base + r * QKV_DIM + head * HEAD_DIM + first_dim
                        : dst_base + ((bw * HEADS + head) * T + t) * HEAD_DIM + first_dim;
                    const int trig = t * (HEAD_DIM / 2) + first_dim / 2;
                    const float even = acc[mt][nt][reg] + bias.x;
                    const float odd = acc[mt][nt][reg + 1] + bias.y;
                    if constexpr (FullSectorRope) {
                        const uint32_t low = pack_bf16x2(even, odd);
                        const uint32_t high = pack_bf16x2(acc[mt][nt + 1][reg] + next_bias.x,
                                                         acc[mt][nt + 1][reg + 1] + next_bias.y);
                        if constexpr (ByteTable) {
                            store_mma_bf16_sector(dst, t_in_g, low, high);
                        } else if (which < 2) {
                            store_mma_rope_sector<false>(dst, t_in_g, low, high, rope_cos + trig, rope_sin + trig);
                        } else {
                            store_mma_bf16_sector(dst, t_in_g, low, high);
                        }
                    } else {
                        float e = round_bf16_to_f32(even);
                        float o = round_bf16_to_f32(odd);
                        if (which < 2) {
                            const float cs = round_bf16_to_f32(__ldg(rope_cos + trig + t_in_g));
                            const float sn = round_bf16_to_f32(__ldg(rope_sin + trig + t_in_g));
                            const float re = round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn);
                            o = round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs);
                            e = re;
                        }
                        stcg_u32(dst + 2 * t_in_g, pack_bf16x2(e, o));
                    }
                };
                const int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                store_row(r0, 0);
                store_row(r0 + 8, 2);
            }
        }
    };

    if constexpr (ReuseLn) {
        for (int m = blockIdx.x; m < num_m_tiles; m += gridDim.x) {
            #pragma unroll 1
            for (int n = 0; n < num_n_tiles; ++n) project_tile(m, n);
        }
    } else {
        for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            project_tile(tile / num_n_tiles, tile % num_n_tiles);
        }
    }
}

// -----------------------------------------------------------------------------
// Fused OutProj GEMM + bias + residual add: x_mid = x_in + BF16(O @ W_out^T + b_out)
// -----------------------------------------------------------------------------

static __device__ void stage_out_proj_res_fwd(
    const __nv_bfloat16* attn_O, const __nv_bfloat16* W_out, const float* b_out,
    const float* x_in, float* x_mid, int Mw, uint8_t* smem
) {
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;
    __nv_bfloat16* s_B1 = s_B0 + 64 * 32;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row = chunk >> 2;
                int col = (chunk & 3) << 3;
                int gm = m_base + row;
                bool valid_m = gm < Mw;
                const __nv_bfloat16* src_a = valid_m ? &attn_O[gm * WIDTH + k_base + col] : attn_O;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row, col)], src_a, valid_m);
                const __nv_bfloat16* src_b = &W_out[(n_base + row) * WIDTH + k_base + col];
                cp_async_cg_16(&s_B[stage][swizzle_32(row, col)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = warp_n * 32 + nt * 8 + (lane & 7);
                    int sc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_B[cur][swizzle_32(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
            int c1 = c0 + 1;
            float b0 = round_bf16_to_f32(__ldg(&b_out[c0]));
            float b1 = round_bf16_to_f32(__ldg(&b_out[c1]));
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                int r1 = r0 + 8;
                if (r0 < Mw) {
                    float y0 = round_bf16_to_f32(acc[mt][nt][0] + b0);
                    float y1 = round_bf16_to_f32(acc[mt][nt][1] + b1);
                    stcg_f32(&x_mid[r0 * WIDTH + c0], ldcg_f32(&x_in[r0 * WIDTH + c0]) + y0);
                    stcg_f32(&x_mid[r0 * WIDTH + c1], ldcg_f32(&x_in[r0 * WIDTH + c1]) + y1);
                }
                if (r1 < Mw) {
                    float y0 = round_bf16_to_f32(acc[mt][nt][2] + b0);
                    float y1 = round_bf16_to_f32(acc[mt][nt][3] + b1);
                    stcg_f32(&x_mid[r1 * WIDTH + c0], ldcg_f32(&x_in[r1 * WIDTH + c0]) + y0);
                    stcg_f32(&x_mid[r1 * WIDTH + c1], ldcg_f32(&x_in[r1 * WIDTH + c1]) + y1);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused OutProj backward + D = rowsum(dO * O) for FlashAttention-2 backward.
// dO [Mw, 256] = BF16(dY_bf16 [Mw, 256] @ W_out [256, 256])
// -----------------------------------------------------------------------------

// Invert the lane exchange used by store_mma_bf16_sector. Each group of four
// lanes reads one aligned sector and recovers its two original MMA fragments.
__device__ __forceinline__ void load_mma_bf16_sector(
    const __nv_bfloat16* row16, int t_in_g, uint32_t& low, uint32_t& high
) {
    const bool odd = t_in_g & 1;
    const int col = (t_in_g & 2) * 2 + (t_in_g & 1) * 8;
    uint32_t first, second;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];"
                 : "=r"(first), "=r"(second) : "l"(row16 + col) : "memory");
    const unsigned group = 0xfu << (threadIdx.x & 28);
    const uint32_t peer = __shfl_xor_sync(group, odd ? first : second, 1, 4);
    low = odd ? peer : first;
    high = odd ? second : peer;
}

template <bool FullSectors = false>
__device__ void stage_out_proj_bwd_d(
    const __nv_bfloat16* dY_bf16, const __nv_bfloat16* W_out, const __nv_bfloat16* attn_O,
    __nv_bfloat16* dO, float* attn_D, int W, int T, uint8_t* smem
) {
    const int Mw = W * T;
    const int num_m_tiles = (Mw + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4 heads!
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = s_A1 + 64 * 32;  // [BK=32, BN=64] with swizzle_64
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    float* s_D_part = reinterpret_cast<float*>(s_B1 + 32 * 64);  // [64][2] = 512 B
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;  // head index 0..3
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row_a = chunk >> 2;
                int col_a = (chunk & 3) << 3;
                int gm = m_base + row_a;
                bool valid_m = gm < Mw;
                const __nv_bfloat16* src_a = valid_m ? &dY_bf16[gm * WIDTH + k_base + col_a] : dY_bf16;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row_a, col_a)], src_a, valid_m);

                int row_b = chunk >> 3;        // 0..31 (K)
                int col_b = (chunk & 7) << 3;  // 0..56 (N)
                const __nv_bfloat16* src_b = &W_out[(k_base + row_b) * WIDTH + n_base + col_b];
                cp_async_cg_16(&s_B[stage][swizzle_64(row_b, col_b)], src_b);
            }
            cp_async_commit();
        };

        constexpr int K_STEPS = WIDTH / 32;  // 8
        load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < K_STEPS) {
                load_stage(nxt, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = ks * 16 + (lane & 15);
                    int sc = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Write BF16 dO and accumulate D[r] = sum_{d=0..63} dO[r, d] * O[r, d] for this head.
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int lr0 = warp_m * 32 + mt * 16 + g_id;
            int lr1 = lr0 + 8;
            int gr0 = m_base + lr0;
            int gr1 = m_base + lr1;
            float sum0 = 0.0f;
            float sum1 = 0.0f;

            auto finish_pair = [&](int row, int reg, int nt, float& sum) {
                const int base = row * WIDTH + n_base + warp_n * 32 + nt * 8;
                const float d0 = round_bf16_to_f32(acc[mt][nt][reg]);
                const float d1 = round_bf16_to_f32(acc[mt][nt][reg + 1]);
                if constexpr (FullSectors) {
                    const float d2 = round_bf16_to_f32(acc[mt][nt + 1][reg]);
                    const float d3 = round_bf16_to_f32(acc[mt][nt + 1][reg + 1]);
                    uint32_t low, high;
                    load_mma_bf16_sector(attn_O + base, t_in_g, low, high);
                    store_mma_bf16_sector(dO + base, t_in_g, pack_bf16x2(d0, d1), pack_bf16x2(d2, d3));
                    // Keep the original two FP32 products and addition per fragment,
                    // and accumulate neighboring fragments in their original order.
                    sum += d0 * bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(low)))
                         + d1 * bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(low >> 16)));
                    sum += d2 * bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(high)))
                         + d3 * bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(high >> 16)));
                } else {
                    const int col = base + 2 * t_in_g;
                    stcg_u32(dO + col, pack_bf16x2(d0, d1));
                    const float o0 = ldcg_bf16_as_f32(attn_O + col);
                    const float o1 = ldcg_bf16_as_f32(attn_O + col + 1);
                    sum += d0 * o0 + d1 * o1;
                }
            };
            #pragma unroll
            for (int nt = 0; nt < 4; nt += FullSectors ? 2 : 1) {
                if (gr0 < Mw) finish_pair(gr0, 0, nt, sum0);
                if (gr1 < Mw) finish_pair(gr1, 2, nt, sum1);
            }
            sum0 = subwarp4_sum(sum0);
            sum1 = subwarp4_sum(sum1);
            if (t_in_g == 0) {
                s_D_part[lr0 * 2 + warp_n] = sum0;
                s_D_part[lr1 * 2 + warp_n] = sum1;
            }
        }
        __syncthreads();

        if (tid < 64) {
            int gr = m_base + tid;
            if (gr < Mw) {
                int bw = gr / T;
                int t = gr - bw * T;
                float D_val = s_D_part[tid * 2 + 0] + s_D_part[tid * 2 + 1];
                stcg_f32(&attn_D[(bw * HEADS + n_tile) * T + t], D_val);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused inverse RoPE on (dQ_fp32, dK) + pack (dQ, dK, dV) -> dQKV [Mw, 768] BF16,
// zeroing dQ_fp32 in-place to restore zero-invariant.
// -----------------------------------------------------------------------------

template <bool DirectKV>
__device__ void stage_rope_bwd_pack(
    float* dQ_fp32, const __nv_bfloat16* dK, const __nv_bfloat16* dV,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* dQKV, int W, int T
) {
    const int Mw = W * T;
    const int total_pairs = Mw * (WIDTH / 2);  // Mw * 128
    const int gtid = blockIdx.x * BLOCK_THREADS + threadIdx.x;
    const int gstride = gridDim.x * BLOCK_THREADS;

    for (int idx = gtid; idx < total_pairs; idx += gstride) {
        int row = idx >> 7;        // 0..Mw-1
        int rem = idx & 127;       // 0..127 (4 heads * 32 pairs)
        int head = rem >> 5;       // 0..3
        int p = rem & 31;          // 0..31
        int bw = row / T;
        int t = row - bw * T;
        int bhtd = ((bw * HEADS + head) * T + t) * HEAD_DIM + 2 * p;

        float dqe = round_bf16_to_f32(ldcg_f32(&dQ_fp32[bhtd]));
        float dqo = round_bf16_to_f32(ldcg_f32(&dQ_fp32[bhtd + 1]));
        stcg_f32(&dQ_fp32[bhtd], 0.0f);
        stcg_f32(&dQ_fp32[bhtd + 1], 0.0f);

        float cs = round_bf16_to_f32(__ldg(&rope_cos[t * 32 + p]));
        float sn = round_bf16_to_f32(__ldg(&rope_sin[t * 32 + p]));

        int dst_col = head * HEAD_DIM + 2 * p;
        stcg_u32(&dQKV[row * QKV_DIM + 0 * WIDTH + dst_col], inv_rope_pair(dqe, dqo, cs, sn));
        if constexpr (!DirectKV) {
            float dke = ldcg_bf16_as_f32(&dK[bhtd]);
            float dko = ldcg_bf16_as_f32(&dK[bhtd + 1]);
            uint32_t dv_pair = ldcg_u32(reinterpret_cast<const uint32_t*>(&dV[bhtd]));
            stcg_u32(&dQKV[row * QKV_DIM + 1 * WIDTH + dst_col], inv_rope_pair(dke, dko, cs, sn));
            stcg_u32(&dQKV[row * QKV_DIM + 2 * WIDTH + dst_col], dv_pair);
        }
    }
}

// -----------------------------------------------------------------------------
// General backward GEMM: C [M, 256] = A [M, K] (BF16) @ W [K, 256] (BF16).
// Accumulate in FP32, then store FP32 or round once for the BF16 LayerNorm input.
// Used for d_h_norm = dQKV @ W_qkv (K=768) and d_h_norm = dLogits @ W_emb (K=256).
// -----------------------------------------------------------------------------

template <int K_DIM, bool OneSlab = false, bool OneTile = false, bool FullSectorStore = false, typename Out>
__device__ void stage_gemm_a_w_fp32(
    const __nv_bfloat16* A, const __nv_bfloat16* W_mat, Out* C,
    int M, uint8_t* smem, int work_id = 0
) {
    static_assert(!(OneTile && OneSlab));
    constexpr bool merge_panel_barriers = K_DIM == MLP_DIM && !OneSlab;
    constexpr int K_STEPS = K_DIM / 32;
    // The next output tile may prime slot 0 while other warps finish reading slot 1.
    static_assert(!merge_panel_barriers || K_DIM % 64 == 0);
    constexpr bool packed_grad = std::is_same_v<Out, __nv_bfloat16>;
    constexpr bool pair_tiles = FullSectorStore && packed_grad;
    static_assert(packed_grad || std::is_same_v<Out, float>);
    const int num_m_tiles = (M + 63) >> 6;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    const int total_tiles = num_m_tiles * num_n_tiles;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 64 * 32;
    __nv_bfloat16* s_B0 = OneSlab ? s_A1 : s_A1 + 64 * 32;
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    // A ready group owns 64 rows and computes its four output tiles on one CTA.
    const int first_tile = OneSlab ? work_id * num_n_tiles : OneTile ? work_id : static_cast<int>(blockIdx.x);
    const int end_tile = OneSlab ? first_tile + num_n_tiles : OneTile ? first_tile + 1 : total_tiles;
    const int tile_stride = (OneSlab || OneTile) ? 1 : static_cast<int>(gridDim.x);
    for (int tile_id = first_tile; tile_id < end_tile; tile_id += tile_stride) {
        if constexpr (!merge_panel_barriers) __syncthreads();

        int m_tile = tile_id / num_n_tiles;
        int n_tile = tile_id - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int k_base) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_a = chunk >> 2;
                int col_a = (chunk & 3) << 3;
                int gm = m_base + row_a;
                bool valid_m = gm < M;
                const __nv_bfloat16* src_a = valid_m ? &A[gm * K_DIM + k_base + col_a] : A;
                cp_async_cg_16_z(&s_A[stage][swizzle_32(row_a, col_a)], src_a, valid_m);

                int row_b = chunk >> 3;
                int col_b = (chunk & 7) << 3;
                const __nv_bfloat16* src_b = &W_mat[(k_base + row_b) * WIDTH + n_base + col_b];
                cp_async_cg_16(&s_B[stage][swizzle_64(row_b, col_b)], src_b);
            }
            cp_async_commit();
        };

        if constexpr (!OneSlab) load_stage(0, 0);

        #pragma unroll
        for (int kb = 0; kb < K_STEPS; ++kb) {
            int cur = OneSlab ? 0 : kb & 1;
            if constexpr (OneSlab) {
                // Dedicated 8 KiB scratch leaves both live MLP producer slots intact.
                load_stage(0, kb * 32);
                cp_async_wait_all();
            } else if constexpr (merge_panel_barriers) {
                cp_async_wait_group<0>();
            } else if (kb + 1 < K_STEPS) {
                load_stage(cur ^ 1, (kb + 1) * 32);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
            if constexpr (merge_panel_barriers) {
                // All current copies are visible and all warps have retired the opposite slot.
                if (kb + 1 < K_STEPS) load_stage(cur ^ 1, (kb + 1) * 32);
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sr = warp_m * 32 + mt * 16 + (lane & 15);
                    int sc = ks * 16 + ((lane >> 4) << 3);
                    ldmatrix_x4(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_32(sr, sc)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sr = ks * 16 + (lane & 15);
                    int sc = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sr, sc)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            if constexpr (!merge_panel_barriers) __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 4; nt += pair_tiles ? 2 : 1) {
            int tile_col = n_base + warp_n * 32 + nt * 8;
            int c0 = tile_col + 2 * t_in_g;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
                int r1 = r0 + 8;
                if (r0 < M) {
                    if constexpr (pair_tiles) {
                        store_mma_bf16_sector(&C[r0 * WIDTH + tile_col], t_in_g,
                            pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]),
                            pack_bf16x2(acc[mt][nt + 1][0], acc[mt][nt + 1][1]));
                    } else if constexpr (packed_grad) {
                        stcg_u32(&C[r0 * WIDTH + c0], pack_bf16x2(acc[mt][nt][0], acc[mt][nt][1]));
                    } else {
                        stcg_f32(&C[r0 * WIDTH + c0], acc[mt][nt][0]);
                        stcg_f32(&C[r0 * WIDTH + c0 + 1], acc[mt][nt][1]);
                    }
                }
                if (r1 < M) {
                    if constexpr (pair_tiles) {
                        store_mma_bf16_sector(&C[r1 * WIDTH + tile_col], t_in_g,
                            pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]),
                            pack_bf16x2(acc[mt][nt + 1][2], acc[mt][nt + 1][3]));
                    } else if constexpr (packed_grad) {
                        stcg_u32(&C[r1 * WIDTH + c0], pack_bf16x2(acc[mt][nt][2], acc[mt][nt][3]));
                    } else {
                        stcg_f32(&C[r1 * WIDTH + c0], acc[mt][nt][2]);
                        stcg_f32(&C[r1 * WIDTH + c0 + 1], acc[mt][nt][3]);
                    }
                }
            }
        }
    }
}

__device__ inline void stage_slab_dx_delayed(
    const __nv_bfloat16* dz, const __nv_bfloat16* w_up, __nv_bfloat16* dx, int rows, uint8_t* smem
) {
    const int groups = (rows + 63) / 64;
    for (int group = blockIdx.x; group < groups; group += gridDim.x)
        stage_gemm_a_w_fp32<MLP_DIM, true>(dz, w_up, dx, rows, smem, group);
}

// -----------------------------------------------------------------------------
// Split-K weight gradient GEMM: C [M_OUT, 256] += A^T [M_OUT, K] @ B [K, 256].
// FP32 dW accumulation intentionally differs from PyTorch autograd accumulation order.
// A is [K, M_OUT] row-major BF16, B is [K, 256] row-major BF16, C is FP32.
// Used for dW_emb (M_OUT=256), dW_out (M_OUT=256), dW_qkv (M_OUT=768).
// -----------------------------------------------------------------------------

template <int M_OUT, bool FullSectors = false>
__device__ void stage_gemm_at_b_accum(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
    int K_total, int split_k, uint8_t* smem
) {
    constexpr int num_m_tiles = M_OUT / 64;
    constexpr int num_n_tiles = WIDTH / 64;  // 4
    constexpr int mn_tiles = num_m_tiles * num_n_tiles;
    const int k_blocks_total = (K_total + 31) >> 5;
    const int eff_splits = max(1, min(split_k, k_blocks_total));
    const int total_tiles = mn_tiles * eff_splits;

    __nv_bfloat16* s_A0 = reinterpret_cast<__nv_bfloat16*>(smem + 16);
    __nv_bfloat16* s_A1 = s_A0 + 32 * 64;
    __nv_bfloat16* s_B0 = s_A1 + 32 * 64;
    __nv_bfloat16* s_B1 = s_B0 + 32 * 64;
    __nv_bfloat16* s_A[2] = {s_A0, s_A1};
    __nv_bfloat16* s_B[2] = {s_B0, s_B1};

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        __syncthreads();

        int sk = tile_id / mn_tiles;
        int rem = tile_id - sk * mn_tiles;
        int m_tile = rem / num_n_tiles;
        int n_tile = rem - m_tile * num_n_tiles;
        int m_base = m_tile * 64;
        int n_base = n_tile * 64;

        int kb_start = (sk * k_blocks_total) / eff_splits;
        int kb_end = ((sk + 1) * k_blocks_total) / eff_splits;
        if (kb_start >= kb_end) continue;

        float acc[2][4][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt)
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[mt][nt][r] = 0.0f;

        auto load_stage = [&](int stage, int kb) {
            int k_base = kb * 32;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int chunk = tid + i * BLOCK_THREADS;  // 0..255
                int row_k = chunk >> 3;               // 0..31
                int col = (chunk & 7) << 3;           // 0..56
                int gk = k_base + row_k;
                bool valid_k = gk < K_total;
                const __nv_bfloat16* src_a = valid_k ? &A[gk * M_OUT + m_base + col] : A;
                const __nv_bfloat16* src_b = valid_k ? &B[gk * WIDTH + n_base + col] : B;
                cp_async_cg_16_z(&s_A[stage][swizzle_64(row_k, col)], src_a, valid_k);
                cp_async_cg_16_z(&s_B[stage][swizzle_64(row_k, col)], src_b, valid_k);
            }
            cp_async_commit();
        };

        load_stage(0, kb_start);

        for (int kb = kb_start; kb < kb_end; ++kb) {
            int cur = (kb - kb_start) & 1;
            int nxt = cur ^ 1;
            if (kb + 1 < kb_end) {
                load_stage(nxt, kb + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_frag[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int sk_idx = ks * 16 + (lane & 7) + ((lane >> 4) << 3);
                    int sm_idx = warp_m * 32 + mt * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x4_trans(
                        a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                        &s_A[cur][swizzle_64(sk_idx, sm_idx)]
                    );
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    int sk_idx = ks * 16 + (lane & 15);
                    int sn_idx = warp_n * 32 + nt * 8;
                    ldmatrix_x2_trans(b0, b1, &s_B[cur][swizzle_64(sk_idx, sn_idx)]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_bf16(
                            acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                            b0, b1
                        );
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = m_base + warp_m * 32 + mt * 16 + g_id;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = n_base + warp_n * 32 + nt * 8 + 2 * t_in_g;
                if constexpr (FullSectors) {
                    // Two four-lane MMA row groups share one 8-float row per
                    // instruction. Exchange one value per lane for each row pair.
                    const int odd_row = g_id & 1;
                    const int col = c0 + odd_row;
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const float even_col = acc[mt][nt][2 * half];
                        const float odd_col = acc[mt][nt][2 * half + 1];
                        const float exchanged = __shfl_xor_sync(
                            0xffffffffu, odd_row ? even_col : odd_col, 4);
                        const int first_row = r0 - odd_row + 8 * half;
                        atomicAdd(&C[first_row * WIDTH + col], odd_row ? exchanged : even_col);
                        atomicAdd(&C[(first_row + 1) * WIDTH + col], odd_row ? odd_col : exchanged);
                    }
                } else {
                    atomicAdd(&C[r0 * WIDTH + c0], acc[mt][nt][0]);
                    atomicAdd(&C[r0 * WIDTH + c0 + 1], acc[mt][nt][1]);
                    atomicAdd(&C[r1 * WIDTH + c0], acc[mt][nt][2]);
                    atomicAdd(&C[r1 * WIDTH + c0 + 1], acc[mt][nt][3]);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Final LayerNorm + Tied LM Head GEMM + Exact Cross-Entropy Loss + dLogits
// Tile: BM=16, N=256 (all 256 byte logits computed & consumed in SMEM!).
// SMEM = 8 KiB (s_h) + 16 KiB (s_W reused as FP32 s_logits) = 24 KiB.
// -----------------------------------------------------------------------------

template <bool FullSectorStore = false, bool FullSectorNorm = false>
__device__ void stage_lm_head_ce_fwd(
    const MegakernelArgs& args, int wave_tok_offset, int Mw, float inv_valid, uint8_t* smem
) {
    const int num_tiles = (Mw + 15) >> 4;

    __nv_bfloat16* s_h = reinterpret_cast<__nv_bfloat16*>(smem + 16);     // [16, 256] = 8 KiB
    __nv_bfloat16* s_W = s_h + 16 * 256;                                  // [256, 32] = 16 KiB
    float* s_logits = reinterpret_cast<float*>(s_W);                      // [16, 256] FP32 = 16 KiB (overlaps s_W)
    float* s_loss = reinterpret_cast<float*>(smem + 16 + 8192 + 16384);   // 16 floats = 64 B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

    float ln_g[8], ln_b[8];
    if constexpr (FullSectorNorm) {
        load_ln_full_sectors<true>(args.norm_w, lane, ln_g);
        load_ln_full_sectors<true>(args.norm_b, lane, ln_b);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ln_g[j] = __ldg(&args.norm_w[lane * 8 + j]);
            ln_b[j] = __ldg(&args.norm_b[lane * 8 + j]);
        }
    }

    for (int m_tile = blockIdx.x; m_tile < num_tiles; m_tile += gridDim.x) {
        __syncthreads();

        int m_base = m_tile * 16;

        // 1. Fused Final LayerNorm on 16 rows -> L2 h_norm_final & SMEM s_h.
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lr = it * 4 + warp_id;  // 0..15
            int gr = m_base + lr;
            if (gr < Mw) {
                const float* x_row = args.h_final + gr * WIDTH + lane * 8;
                float v[8];
                if constexpr (FullSectorNorm) load_ln_full_sectors<false>(args.h_final + gr * WIDTH, lane, v);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if constexpr (!FullSectorNorm) v[j] = ldcg_f32(&x_row[j]);
                    s += v[j];
                }
                float mean = warp_sum(s) * (1.0f / static_cast<float>(WIDTH));
                float sq = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float d = v[j] - mean;
                    sq += d * d;
                }
                float rstd = rsqrtf(warp_sum(sq) * (1.0f / static_cast<float>(WIDTH)) + LN_EPS);
                if (lane == 0) {
                    if constexpr (FullSectorNorm) {
                        // Borrow loss scratch before the logits/softmax phase.
                        s_loss[lr] = mean;
                        s_loss[16 + lr] = rstd;
                    } else {
                        stcg_f32(&args.final_mean[gr], mean);
                        stcg_f32(&args.final_rstd[gr], rstd);
                    }
                }
                uint4 packed;
                packed.x = pack_bf16x2((v[0] - mean) * rstd * ln_g[0] + ln_b[0], (v[1] - mean) * rstd * ln_g[1] + ln_b[1]);
                packed.y = pack_bf16x2((v[2] - mean) * rstd * ln_g[2] + ln_b[2], (v[3] - mean) * rstd * ln_g[3] + ln_b[3]);
                packed.z = pack_bf16x2((v[4] - mean) * rstd * ln_g[4] + ln_b[4], (v[5] - mean) * rstd * ln_g[5] + ln_b[5]);
                packed.w = pack_bf16x2((v[6] - mean) * rstd * ln_g[6] + ln_b[6], (v[7] - mean) * rstd * ln_g[7] + ln_b[7]);
                stcg_u4(&args.h_norm_final[gr * WIDTH + lane * 8], packed);
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = packed;
            } else {
                uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_h[swizzle_256(lr, lane * 8)]) = zero;
            }
        }
        __syncthreads();

        if constexpr (FullSectorNorm) {
            if (tid < 16 && m_base + tid < Mw) {
                stcg_f32(args.final_mean + m_base + tid, s_loss[tid]);
                stcg_f32(args.final_rstd + m_base + tid, s_loss[16 + tid]);
            }
        }

        // 2. Tied LM Head GEMM: logits [16, 256] = s_h [16, 256] @ emb_w_bf16 [256, 256]^T.
        float acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[nt][r] = 0.0f;

        const int n_base = warp_id * 64;
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            int k_base = kb * 32;
            // Load emb_w_bf16 [256, 32] -> s_W (1024 chunks of 16B = 8 per thread).
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int chunk = tid + i * BLOCK_THREADS;
                int row_w = chunk >> 2;         // 0..255
                int col_w = (chunk & 3) << 3;   // 0, 8, 16, 24
                cp_async_cg_16(&s_W[swizzle_32(row_w, col_w)], &args.emb_w_bf16[row_w * WIDTH + k_base + col_w]);
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a0, a1, a2, a3;
                int sr = lane & 15;
                int sc = k_base + ks * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(a0, a1, a2, a3, &s_h[swizzle_256(sr, sc)]);

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    int wr = n_base + nt * 8 + (lane & 7);
                    int wc = ks * 16 + (((lane >> 3) & 1) << 3);
                    ldmatrix_x2(b0, b1, &s_W[swizzle_32(wr, wc)]);
                    mma_m16n8k16_bf16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
            __syncthreads();
        }

        // 3. Store BF16-rounded logits into s_logits [16, 256] (and optional logits_out).
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_base + nt * 8 + 2 * t_in_g;
            int lr0 = g_id;
            int lr1 = g_id + 8;
            float v0 = round_bf16_to_f32(acc[nt][0]);
            float v1 = round_bf16_to_f32(acc[nt][1]);
            float v2 = round_bf16_to_f32(acc[nt][2]);
            float v3 = round_bf16_to_f32(acc[nt][3]);
            s_logits[lr0 * VOCAB + c0] = v0;
            s_logits[lr0 * VOCAB + c0 + 1] = v1;
            s_logits[lr1 * VOCAB + c0] = v2;
            s_logits[lr1 * VOCAB + c0 + 1] = v3;
            if (!FullSectorNorm && args.logits_out != nullptr) {
                int gr0 = m_base + lr0;
                int gr1 = m_base + lr1;
                if (gr0 < Mw) {
                    stcg_u32(
                        &args.logits_out[(wave_tok_offset + gr0) * VOCAB + c0],
                        pack_bf16x2(v0, v1)
                    );
                }
                if (gr1 < Mw) {
                    stcg_u32(
                        &args.logits_out[(wave_tok_offset + gr1) * VOCAB + c0],
                        pack_bf16x2(v2, v3)
                    );
                }
            }
        }
        if constexpr (FullSectorNorm) {
            if (args.logits_out != nullptr) {
                #pragma unroll
                for (int nt = 0; nt < 8; nt += 2) {
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int gr = m_base + g_id + 8 * half;
                        if (gr < Mw) {
                            store_mma_bf16_sector(args.logits_out + (wave_tok_offset + gr) * VOCAB + n_base + 8 * nt,
                                t_in_g, pack_bf16x2(acc[nt][2 * half], acc[nt][2 * half + 1]),
                                pack_bf16x2(acc[nt + 1][2 * half], acc[nt + 1][2 * half + 1]));
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 4. Exact FP32 Softmax + Cross-Entropy + dLogits (16 subwarps of 8 threads).
        const int lr = tid >> 3;        // 0..15
        const int sl = tid & 7;         // 0..7
        const int gr = m_base + lr;
        const int v_base = sl * 32;
        // Keep the softmax reduction order. Only redistribute its independent outputs.
        const int out_base = FullSectorStore ? sl * 8 : v_base;
        constexpr int out_stride = FullSectorStore ? 64 : 8;

        float row_loss = 0.0f;
        if (gr < Mw) {
            int64_t tgt = ldcg_i64(&args.y[wave_tok_offset + gr]);
            if (tgt != IGNORE_INDEX && tgt >= 0 && tgt < VOCAB) {
                float local_max = -INFINITY;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    local_max = fmaxf(local_max, s_logits[lr * VOCAB + v_base + j]);
                }
                float row_max = subwarp8_max(local_max);

                float local_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    local_sum += expf(s_logits[lr * VOCAB + v_base + j] - row_max);
                }
                float sum_exp = subwarp8_sum(local_sum);
                float lse = row_max + logf(sum_exp);
                if (sl == 0) {
                    row_loss = lse - s_logits[lr * VOCAB + static_cast<int>(tgt)];
                }

                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int vb = out_base + q * out_stride;
                    float g_out[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int vc = vb + j;
                        float p = expf(s_logits[lr * VOCAB + vc] - lse);
                        float sub = (vc == static_cast<int>(tgt)) ? 1.0f : 0.0f;
                        g_out[j] = (p - sub) * inv_valid;
                    }
                    uint4 packed;
                    packed.x = pack_bf16x2(g_out[0], g_out[1]);
                    packed.y = pack_bf16x2(g_out[2], g_out[3]);
                    packed.z = pack_bf16x2(g_out[4], g_out[5]);
                    packed.w = pack_bf16x2(g_out[6], g_out[7]);
                    stcg_u4(&args.dLogits[gr * VOCAB + vb], packed);
                }
            } else {
                uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    stcg_u4(&args.dLogits[gr * VOCAB + out_base + q * out_stride], zero);
                }
            }
        }
        if (sl == 0) {
            s_loss[lr] = row_loss;
        }
        __syncthreads();

        if (tid == 0) {
            float cta_loss = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                cta_loss += s_loss[r];
            }
            if (cta_loss != 0.0f) {
                atomicAdd(&args.sync->loss_sum, cta_loss);
            }
        }
    }
}

}  // namespace hutter_l40s
