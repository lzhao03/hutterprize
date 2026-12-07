#pragma once

#include <cmath>
#include <cuda.h>
#include <cooperative_groups.h>

#include "megakernel_types.h"

namespace hutter_l40s {

// -----------------------------------------------------------------------------
// BF16 conversion & packing helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float round_bf16_to_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const uint32_t lo_bits = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint32_t hi_bits = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return lo_bits | (hi_bits << 16);
}

__device__ __forceinline__ uint32_t inv_rope_pair(float e, float o, float cs, float sn) {
    return pack_bf16x2(
        round_bf16_to_f32(e * cs) + round_bf16_to_f32(o * sn),
        round_bf16_to_f32(o * cs) - round_bf16_to_f32(e * sn)
    );
}

__device__ __forceinline__ uint16_t bf16_to_u16(__nv_bfloat16 x) {
    return __bfloat16_as_ushort(x);
}

__device__ __forceinline__ __nv_bfloat16 u16_to_bf16(uint16_t x) {
    return __ushort_as_bfloat16(x);
}

// -----------------------------------------------------------------------------
// L2-coherent loads/stores (bypass L1 so cross-barrier reads are always fresh)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float ldcg_f32(const float* p) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(p) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t ldcg_u32(const uint32_t* p) {
    uint32_t val;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(val) : "l"(p) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ldcg_u4(const void* p) {
    uint4 val;
    asm volatile(
        "ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
        : "l"(p)
        : "memory"
    );
    return val;
}

__device__ __forceinline__ __nv_bfloat16 ldcg_bf16(const __nv_bfloat16* p) {
    uint16_t raw;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(raw) : "l"(p) : "memory");
    return u16_to_bf16(raw);
}

__device__ __forceinline__ float ldcg_bf16_as_f32(const __nv_bfloat16* p) {
    return bf16_to_f32(ldcg_bf16(p));
}

__device__ __forceinline__ int64_t ldcg_i64(const int64_t* p) {
    int64_t val;
    asm volatile("ld.global.cg.s64 %0, [%1];\n" : "=l"(val) : "l"(p) : "memory");
    return val;
}

__device__ __forceinline__ void stcg_f32(float* p, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(p), "f"(val) : "memory");
}

__device__ __forceinline__ float2 load_residual_pair(const float* residual) {
    float2 pair;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(pair.x), "=f"(pair.y) : "l"(residual) : "memory");
    return pair;
}

__device__ __forceinline__ void store_residual_sum(float* output, float2 pair, float y0, float y1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" :: "l"(output), "f"(pair.x + y0), "f"(pair.y + y1) : "memory");
}

__device__ __forceinline__ void add_residual_pair(const float* residual, float* output, float y0, float y1) {
    store_residual_sum(output, load_residual_pair(residual), y0, y1);
}

__device__ __forceinline__ void stcg_bf16(__nv_bfloat16* p, __nv_bfloat16 val) {
    uint16_t raw = bf16_to_u16(val);
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(p), "h"(raw) : "memory");
}

__device__ __forceinline__ void stcg_u32(void* p, uint32_t val) {
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(p), "r"(val) : "memory");
}

// Four MMA lanes own BF16 pairs in each of two adjacent 8-column fragments.
// Exchange one word per adjacent lane pair to form four aligned 8-byte stores.
template <class Transform>
__device__ __forceinline__ void store_mma_bf16_sector(
    __nv_bfloat16* row16, int t_in_g, uint32_t low, uint32_t high, Transform transform
) {
    const bool odd = t_in_g & 1;
    const unsigned group = 0xfu << (threadIdx.x & 28);
    const uint32_t neighbor = __shfl_xor_sync(group, odd ? low : high, 1, 4);
    const int col = (t_in_g & 2) * 2 + (t_in_g & 1) * 8;
    const uint2 words = transform(make_uint2(odd ? neighbor : low, odd ? high : neighbor), col);
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                 :: "l"(row16 + col), "r"(words.x), "r"(words.y)
                 : "memory");
}

__device__ __forceinline__ void store_mma_bf16_sector(
    __nv_bfloat16* row16, int t_in_g, uint32_t low, uint32_t high
) {
    store_mma_bf16_sector(row16, t_in_g, low, high, [](uint2 words, int) { return words; });
}

__device__ __forceinline__ float2 load_readonly_f32_pair(const float* p) {
    if (reinterpret_cast<uintptr_t>(p) % alignof(float2) == 0) {
        return __ldg(reinterpret_cast<const float2*>(p));
    }
    // Contiguous user tensors can have an odd FP32 storage offset.
    return make_float2(__ldg(p), __ldg(p + 1));
}

template <bool Inverse>
__device__ __forceinline__ uint32_t rotate_bf16_pair(uint32_t pair, float cs, float sn) {
    const float e = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
    const float o = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
    cs = round_bf16_to_f32(cs);
    sn = round_bf16_to_f32(sn);
    if constexpr (Inverse) return inv_rope_pair(e, o, cs, sn);
    return pack_bf16x2(round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn),
                       round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs));
}

template <bool Inverse>
__device__ __forceinline__ void store_mma_rope_sector(
    __nv_bfloat16* row16, int t_in_g, uint32_t low, uint32_t high, const float* cos8, const float* sin8
) {
    // Rotate after the exchange: each lane now owns two adjacent pairs and
    // loads their two adjacent coefficients from each eight-float table segment.
    store_mma_bf16_sector(row16, t_in_g, low, high, [&](uint2 words, int col) {
        const float2 cs = load_readonly_f32_pair(cos8 + col / 2);
        const float2 sn = load_readonly_f32_pair(sin8 + col / 2);
        return make_uint2(rotate_bf16_pair<Inverse>(words.x, cs.x, sn.x),
                          rotate_bf16_pair<Inverse>(words.y, cs.y, sn.y));
    });
}

__device__ __forceinline__ void stcg_u4(void* p, uint4 val) {
    asm volatile(
        "st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(p), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
        : "memory"
    );
}

// -----------------------------------------------------------------------------
// SM89 PTX primitives: cp.async, ldmatrix, mma.sync.m16n8k16
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool valid) {
    uint32_t addr = smem_u32(smem_ptr);
    int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
        : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// -----------------------------------------------------------------------------
// Bank-conflict-free SMEM swizzle indexers (for BF16 tiles)
// -----------------------------------------------------------------------------

// Stride = 32 BF16 (64 B): c' = c ^ ((row >> 1) & 3) -> 0-way conflicts for 8-row ldmatrix/trans.
__device__ __forceinline__ int swizzle_32(int row, int col) {
    return (row << 5) | ((((col >> 3) & 3) ^ ((row >> 1) & 3)) << 3) | (col & 7);
}

// Stride = 64 BF16 (128 B): c' = c ^ (row & 7) -> 0-way conflicts for 8-row ldmatrix/trans.
__device__ __forceinline__ int swizzle_64(int row, int col) {
    return (row << 6) | ((((col >> 3) & 7) ^ (row & 7)) << 3) | (col & 7);
}

// Stride = 256 BF16 (512 B): four independent 64-BF16 swizzle_64 panels.
__device__ __forceinline__ int swizzle_256(int row, int col) {
    return (row << 8) | (col & 0xC0) | ((((col >> 3) & 7) ^ (row & 7)) << 3) | (col & 7);
}

// -----------------------------------------------------------------------------
// Warp reductions & exact GELU
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4, 8);
    v += __shfl_xor_sync(mask, v, 2, 8);
    v += __shfl_xor_sync(mask, v, 1, 8);
    return v;
}

__device__ __forceinline__ float subwarp8_max(float v) {
    const unsigned mask = 0xffu << (threadIdx.x & 24);
    v = fmaxf(v, __shfl_xor_sync(mask, v, 4, 8));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 2, 8));
    v = fmaxf(v, __shfl_xor_sync(mask, v, 1, 8));
    return v;
}

__device__ __forceinline__ float subwarp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float gelu_exact(float z) {
    return 0.5f * z * (1.0f + erff(z * INV_SQRT2));
}

__device__ __forceinline__ void gelu_exact_cdf_and_act(float z, float& cdf, float& act) {
    cdf = 0.5f * (1.0f + erff(z * INV_SQRT2));
    act = z * cdf;
}

__device__ __forceinline__ float gelu_exact_grad_from_cdf(float z, float cdf, float da) {
    float pdf = INV_SQRT_2PI * expf(-0.5f * z * z);
    return da * (cdf + z * pdf);
}

}  // namespace hutter_l40s
