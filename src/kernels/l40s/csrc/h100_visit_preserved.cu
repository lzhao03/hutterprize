#include "h100_visit_preserved.cuh"
#include "flash_attn_stages.cuh"

#include <cooperative_groups.h>

namespace {
using namespace hutter_l40s;
using BF = __nv_bfloat16;
constexpr int tile = 64;
constexpr int tile_elements = tile * tile;
constexpr int tile_bytes = tile_elements * sizeof(BF);
constexpr int scratch_bytes = (HEADS + 2) * tile_bytes;
static_assert(HEADS == 4 && HEAD_DIM == tile && WIDTH == HEADS * tile);

__device__ __forceinline__ unsigned remote_address(unsigned local, unsigned rank) {
    unsigned addr;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(addr) : "r"(local), "r"(rank));
    return addr;
}

__device__ __forceinline__ void load_out_weights(
    const H100Visit& p, BF* buffer, int first_col, int head
) {
    #pragma unroll
    for (int chunk = threadIdx.x; chunk < tile_elements / 8; chunk += BLOCK_THREADS) {
        const int r = chunk / 8, c = (chunk % 8) * 8;
        cp_async_cg_16(buffer + swizzle_64(r, c), p.out_w + (first_col + r) * WIDTH + head * tile + c);
    }
    cp_async_commit();
}

__device__ void project_head_columns(const H100Visit& p, const BF* activations, BF* weights,
                                     int first_row, int first_col) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_row = (warp / 2) * 32, warp_col = (warp % 2) * 32;
    float acc[2][4][4] = {};
    // The weight panel for head zero was issued during the cluster exchange.
    #pragma unroll 1
    for (int head = 0; head < HEADS; ++head) {
        const int cur = head & 1;
        if (head + 1 < HEADS) {
            load_out_weights(p, weights + (cur ^ 1) * tile_elements, first_col, head + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < tile; k += 16) {
            uint32_t a[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r = warp_row + m * 16 + (lane & 15);
                const int c = k + ((lane >> 4) * 8);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            activations + head * tile_elements + swizzle_64(r, c));
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int r = warp_col + n * 8 + (lane & 7);
                const int c = k + (((lane >> 3) & 1) * 8);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, weights + cur * tile_elements + swizzle_64(r, c));
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    auto& d = acc[m][n];
                    mma_m16n8k16_bf16(d[0], d[1], d[2], d[3],
                                      a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int col = first_col + warp_col + n * 8 + 2 * (lane & 3);
        const float2 bias = __ldg(reinterpret_cast<const float2*>(p.out_b + col));
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = first_row + warp_row + m * 16 + (lane >> 2) + half * 8;
                const int i = row * WIDTH + col;
                const auto& d = acc[m][n];
                add_residual_pair(p.x + i, p.mid + i,
                    round_bf16_to_f32(d[half * 2] + round_bf16_to_f32(bias.x)),
                    round_bf16_to_f32(d[half * 2 + 1] + round_bf16_to_f32(bias.y)));
            }
        }
    }
}

// Four adjacent blocks own the four heads of one 64-row query tile. After the
// original attention loop they own 64 output channels each for the same rows.
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void preserved_attention_out(H100Visit p, H100VisitTape tape) {
    extern __shared__ __align__(128) uint8_t smem[];
    auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank();
    const int query = p.seq / tile - 1 - blockIdx.x / (p.batch * HEADS);
    const int batch = (blockIdx.x / HEADS) % p.batch;
    BF* heads = reinterpret_cast<BF*>(smem);
    BF* local_head = heads + rank * tile_elements;
    stage_flash_attn_fwd<false, true, true>(
        p.q, p.k, p.v, p.attn, tape.lse, p.batch, p.seq, smem, local_head);

    BF* weights = heads + HEADS * tile_elements;
    // The receive barrier borrows the unused second weight slot until all three
    // incoming head tiles have arrived. This keeps the whole CTA within 48 KiB.
    const unsigned barrier = __cvta_generic_to_shared(weights + tile_elements);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(barrier), "r"((HEADS - 1) * tile_bytes) : "memory");
    }
    // Publish each writer's generic-proxy stores to the async-copy engine.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    cluster.sync();
    if (threadIdx.x == 0) {
        const unsigned src = __cvta_generic_to_shared(local_head);
        #pragma unroll
        for (int peer = 1; peer < HEADS; ++peer) {
            const int dest_rank = (rank + peer) % HEADS;
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
                         "[%0], [%1], %2, [%3];"
                         :: "r"(remote_address(src, dest_rank)), "r"(src), "r"(tile_bytes),
                            "r"(remote_address(barrier, dest_rank)) : "memory");
        }
    }
    load_out_weights(p, weights, rank * tile, 0);
    // Every receiver has its own barrier. It can begin its GEMM as soon as its
    // three remote copies complete; the send buffer remains live until exit.
    asm volatile("{ .reg .pred ready; wait_heads: "
                 "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0;"
                 "@!ready bra.uni wait_heads; }" :: "r"(barrier) : "memory");
    __syncthreads();
    if (threadIdx.x == 0)
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(barrier) : "memory");
    __syncthreads();
    project_head_columns(p, heads, weights, batch * p.seq + query * tile, rank * tile);
    cluster.sync();
}
}

cudaError_t launch_h100_preserved_attention_out(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0 || p.seq % tile) return cudaErrorInvalidValue;
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {HEADS, 1, 1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(p.batch * (p.seq / tile) * HEADS);
    config.blockDim = dim3(BLOCK_THREADS);
    config.dynamicSmemBytes = scratch_bytes;
    config.stream = stream;
    config.attrs = &cluster;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, preserved_attention_out, p, tape);
}

cudaError_t launch_h100_visit_attention_handoff(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    auto status = launch_h100_reference_qkv(p, tape, stream);
    if (status == cudaSuccess) status = launch_h100_preserved_attention_out(p, tape, stream);
    if (status == cudaSuccess) status = launch_h100_reference_mlp(p, tape, stream);
    return status;
}
