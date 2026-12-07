#include "h100_visit_out_mlp.cuh"
#include "chained_mlp_stages.cuh"
#include "stagger_stages.cuh"

namespace {
using namespace hutter_l40s;
constexpr int tile_rows = 128;
constexpr size_t projection_scratch = 2 * WIDE_PROJECTION_SMEM_BYTES;
static_assert(projection_scratch == chained_mlp_smem_bytes<tile_rows>);
constexpr size_t shared_bytes = projection_scratch + tile_rows * WIDTH * sizeof(float);

__global__ __launch_bounds__(256, 1) void preserved_out_mlp(H100Visit p, H100VisitTape tape) {
    extern __shared__ __align__(128) uint8_t smem[];
    auto* shared_mid = reinterpret_cast<float*>(smem + projection_scratch);
    const int rows = p.batch * p.seq;
    uint8_t* gemm_scratch = smem + (threadIdx.x / BLOCK_THREADS) * WIDE_PROJECTION_SMEM_BYTES;
    stage_wide_projection<WIDTH, WIDTH, true, false, true>(
        p.attn, p.out_w, p.out_b, rows, gemm_scratch,
        [&](int, int idx, float y0, float y1) {
            float r0, r1;
            asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];"
                         : "=f"(r0), "=f"(r1) : "l"(p.x + idx) : "memory");
            const float2 mid = make_float2(r0 + y0, r1 + y1);
            const int row = (idx / WIDTH) % tile_rows;
            *reinterpret_cast<float2*>(shared_mid + shared_residual_index(row, idx % WIDTH)) = mid;
            // Backward still needs this activation. Forward consumes the shared copy.
            asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};"
                         :: "l"(p.mid + idx), "f"(mid.x), "f"(mid.y) : "memory");
        });
    __syncthreads();
    stage_chained_mlp<tile_rows, true, true, true>(
        tape.ln2, p.up_w, p.up_b, p.down_w, p.down_b, shared_mid, tape.pre, p.y,
        rows, smem, p.ln2_w, p.ln2_b, tape.mean2, tape.rstd2);
}
}  // namespace

cudaError_t configure_h100_preserved_out_mlp() {
    return cudaFuncSetAttribute(preserved_out_mlp, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
}

cudaError_t launch_h100_preserved_out_mlp(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    const int rows = p.batch * p.seq;
    preserved_out_mlp<<<(rows + tile_rows - 1) / tile_rows, 256, shared_bytes, stream>>>(p, tape);
    return cudaGetLastError();
}
