#pragma once

#include "mlp_grad_stages.cuh"

namespace hutter_l40s {

constexpr int MLP_READY_ROWS = 32;
constexpr int MLP_DW_TILE = 64;
constexpr int MLP_DW_TILES = (MLP_DIM / MLP_DW_TILE) * (WIDTH / MLP_DW_TILE);
constexpr size_t MLP_DUAL_DW_SMEM_BYTES = 2 * 4 * MLP_READY_ROWS * MLP_DW_TILE * sizeof(__nv_bfloat16);

__host__ __device__ constexpr int mlp_dual_dw_tasks(int rows) {
    return MLP_DW_TILES * mlp_dw_splits(rows);
}

__device__ __forceinline__ unsigned long long mlp_ready_time() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ bool mlp_group_ready(const unsigned* flag, unsigned epoch) {
    unsigned seen;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(flag) : "memory");
    return seen == epoch;
}

// A single lane acquires the flag; the CTA barrier makes the producer's
// released writes visible to the lanes issuing the asynchronous global loads.
__device__ __forceinline__ bool mlp_wait_group(const unsigned* flag, const unsigned* misses, unsigned epoch) {
    bool timed_out = false;
    if (threadIdx.x == 0 && !mlp_group_ready(flag, epoch)) {
        const auto start = mlp_ready_time();
        while (!mlp_group_ready(flag, epoch)) {
            unsigned missed;
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(missed) : "l"(misses) : "memory");
            if (missed != 0 || mlp_ready_time() - start >= 5000000ull) {
                timed_out = true;
                break;
            }
            __nanosleep(64);
        }
    }
    return !__syncthreads_or(timed_out);
}

// left and right are 32 tokens by 64 channels. The output fragment is a
// 32-by-32 warp quadrant of left^T @ right, accumulated directly in FP32.
__device__ __forceinline__ void mlp_dw_mma(
    const __nv_bfloat16* left, const __nv_bfloat16* right, float (&acc)[2][4][4]
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < MLP_READY_ROWS; k += 16) {
        uint32_t a[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int r = k + (lane & 7) + ((lane >> 4) << 3);
            const int c = (warp >> 1) * 32 + m * 16 + (((lane >> 3) & 1) << 3);
            ldmatrix_x4_trans(a[m][0], a[m][1], a[m][2], a[m][3], left + swizzle_64(r, c));
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b0, b1;
            const int r = k + (lane & 15);
            const int c = (warp & 1) * 32 + n * 8;
            ldmatrix_x2_trans(b0, b1, right + swizzle_64(r, c));
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                mma_m16n8k16_bf16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                                  a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
            }
        }
    }
}

// The ready flags are followed by one retry epoch per task and a timeout count.
// A timed-out task has no visible weight updates; an ordered repair launch
// after both streams join reruns exactly those tasks, even on a serial device.
template <bool Wait, bool Trace, bool RetryMissed = false, bool ForceMiss = false>
__device__ void stage_mlp_ready_dual_dw(
    const __nv_bfloat16* dy, const __nv_bfloat16* x, const __nv_bfloat16* dz, const __nv_bfloat16* act,
    float* dw_up, float* dw_down, int rows, uint8_t* smem, unsigned* flags, unsigned epoch,
    unsigned long long* trace
) {
    static_assert(!Wait || !RetryMissed);
    static_assert(!ForceMiss || (Wait && !RetryMissed));
    constexpr int panel = MLP_READY_ROWS * MLP_DW_TILE;
    const int groups = (rows + MLP_READY_ROWS - 1) / MLP_READY_ROWS;
    const int splits = mlp_dw_splits(rows);
    const int tasks = splits * MLP_DW_TILES;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    auto* shared = reinterpret_cast<__nv_bfloat16*>(smem);
    if constexpr (RetryMissed) {
        if (ldcg_u32(flags + groups + tasks) == 0) return;
    }

    for (int id = blockIdx.x; id < tasks; id += gridDim.x) {
        if constexpr (RetryMissed) {
            if (ldcg_u32(flags + groups + id) != epoch) continue;
        }
        const int split = id / MLP_DW_TILES;
        const int tile = id % MLP_DW_TILES;
        const int e0 = tile / (WIDTH / MLP_DW_TILE) * MLP_DW_TILE;
        const int d0 = tile % (WIDTH / MLP_DW_TILE) * MLP_DW_TILE;
        const int first = split * groups / splits;
        const int end = (split + 1) * groups / splits;
        auto load = [&](int group) {
            auto* slot = shared + (group & 1) * 4 * panel;
            #pragma unroll
            for (int i = 0; i < panel / (BLOCK_THREADS * 8); ++i) {
                const int v = tid + i * BLOCK_THREADS;
                const int r = v >> 3;
                const int c = (v & 7) * 8;
                const int row = group * MLP_READY_ROWS + r;
                const bool valid = row < rows;
                const int addr = swizzle_64(r, c);
                const int ei = valid ? row * MLP_DIM + e0 + c : 0;
                const int di = valid ? row * WIDTH + d0 + c : 0;
                cp_async_cg_16_z(slot + addr, dz + ei, valid);
                cp_async_cg_16_z(slot + panel + addr, x + di, valid);
                cp_async_cg_16_z(slot + 2 * panel + addr, dy + di, valid);
                cp_async_cg_16_z(slot + 3 * panel + addr, act + ei, valid);
            }
            cp_async_commit();
        };
        bool missed = ForceMiss && id % 4 == 0;
        if constexpr (Wait) {
            if (!missed) missed = !mlp_wait_group(flags + first, flags + groups + tasks, epoch);
        }
        if (!missed) load(first);
        float gu[2][4][4] = {}, gd[2][4][4] = {};
        for (int group = first; !missed && group < end; ++group) {
            bool prefetch = group + 1 < end;
            if constexpr (Wait) {
                if (prefetch) prefetch = __syncthreads_or(tid == 0 && mlp_group_ready(flags + group + 1, epoch));
            }
            if (prefetch) {
                load(group + 1);
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();
            auto* slot = shared + (group & 1) * 4 * panel;
            mlp_dw_mma(slot, slot + panel, gu);
            mlp_dw_mma(slot + 2 * panel, slot + 3 * panel, gd);
            if constexpr (Trace) {
                if (tile == 0 && tid == 0) {
                    // Make the timestamp depend on actual results from both MMA chains.
                    unsigned long long done;
                    asm volatile("{ .reg .pred p; setp.num.f32 p, %1, %2; "
                                 "mov.u64 %0, 0; @p mov.u64 %0, %%globaltimer; }"
                                 : "=l"(done) : "f"(gu[0][0][0]), "f"(gd[0][0][0]) : "memory");
                    trace[groups + group] = done;
                }
            }
            __syncthreads();
            if constexpr (Wait) {
                if (!prefetch && group + 1 < end) {
                    missed = !mlp_wait_group(flags + group + 1, flags + groups + tasks, epoch);
                    if (!missed) load(group + 1);
                }
            }
        }
        if (missed) {
            if (tid == 0) {
                flags[groups + id] = epoch;
                atomicAdd(flags + groups + tasks, 1u);
            }
            continue;
        }

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = (warp & 1) * 32 + n * 8 + 2 * (lane & 3);
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = (warp >> 1) * 32 + m * 16 + (lane >> 2) + half * 8;
                    float* u = dw_up + (e0 + r) * WIDTH + d0 + c;
                    float* d = dw_down + (d0 + r) * MLP_DIM + e0 + c;
                    atomicAdd(u, gu[m][n][2 * half]);
                    atomicAdd(u + 1, gu[m][n][2 * half + 1]);
                    atomicAdd(d, gd[m][n][2 * half]);
                    atomicAdd(d + 1, gd[m][n][2 * half + 1]);
                }
            }
        }
    }
}

}  // namespace hutter_l40s
