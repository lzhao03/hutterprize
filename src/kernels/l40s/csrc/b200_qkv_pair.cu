// Included by b200_qkv.cu so both schedules use the same LayerNorm, bias,
// BF16, RoPE, and output-lane mapping.
namespace {
constexpr int pair_rows = 2 * tile_rows, pair_cols = 2 * tile_cols;
constexpr int pair_panels = 3 * WIDTH / pair_cols;
constexpr int pair_tmem_cols = 2 * pair_cols;
static_assert(pair_rows == 256 && pair_cols == WIDTH && pair_panels == 3);

__device__ __forceinline__ void expect_pair_weight(uint64_t* ready) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(ready)), "r"(unsigned(2 * sizeof(Weight))) : "memory");
}

__device__ __forceinline__ void fetch_pair_weight(Shared& s, const CUtensorMap* map,
                                                  int panel, int rank) {
    // Each CTA loads its own 128 output columns. Clearing the SM100 peer bit
    // makes both TMA engines credit the same barrier in the even CTA.
    const uint32_t ready = smem_u32(&s.weight_ready[panel & 1]) & 0xfeffffffu;
    auto& w = weights(s, panel);
    #pragma unroll
    for (int part = 0; part < WIDTH / k_panel; ++part) {
        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :: "r"(smem_u32(&w[part][0][0])), "l"(map), "r"(part * k_panel),
                        "r"(panel * pair_cols + rank * tile_cols), "r"(ready) : "memory");
    }
}

__device__ __forceinline__ void project_pair(Shared& s, uint32_t tmem, int panel) {
    const int slot = panel & 1;
    wait_bar(&s.weight_ready[slot], panel / 2);
    // Arm the V transfers before Q completion can wake either producer.
    if (panel == 0) expect_pair_weight(&s.weight_ready[0]);
    auto& w = weights(s, panel);
    constexpr unsigned idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((pair_cols / 8) << 17) | ((pair_rows / 16) << 24);
    #pragma unroll
    for (int part = 0; part < WIDTH / k_panel; ++part) {
        #pragma unroll
        for (int k = 0; k < k_panel; k += 16) {
            const unsigned accumulate = part != 0 || k != 0;
            asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                         "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, "
                         "{%5,%5,%5,%5,%5,%5,%5,%5}, acc; }"
                         :: "r"(tmem + slot * pair_cols), "l"(descriptor(&s.x[part][0][k])),
                            "l"(descriptor(&w[part][0][k])), "r"(idesc), "r"(accumulate),
                            "r"(0u) : "memory");
        }
    }
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
                 "[%0], %1;" :: "r"(smem_u32(&s.mma_done[slot])), "h"(uint16_t(3)) : "memory");
}

__global__ __launch_bounds__(256) void b200_qkv_pair_projection(
        H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap map) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    auto& s = *reinterpret_cast<Shared*>((reinterpret_cast<uintptr_t>(dynamic) + 1023) & ~uintptr_t(1023));
    const auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank();
    if (threadIdx.x == 0) {
        init_bar(&s.mma_done[0]); init_bar(&s.mma_done[1]);
        if (rank == 0) {
            init_bar(&s.weight_ready[0]); init_bar(&s.weight_ready[1]);
            expect_pair_weight(&s.weight_ready[0]); expect_pair_weight(&s.weight_ready[1]);
        }
        asm volatile("fence.proxy.async.shared::cta; fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster.sync();
    if (threadIdx.x == 0) fetch_pair_weight(s, &map, 0, rank);
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(smem_u32(&s.tmem)), "n"(pair_tmem_cols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }
    const int first = blockIdx.x * tile_rows;
    stage_layernorm_fwd<true,true,true,false,tile_rows,8>(p.x, p.ln1_w, p.ln1_b, tape.ln1,
        tape.mean1, tape.rstd1, p.batch * p.seq, true, first, s.normalized);
    __syncthreads();
    RopeCache rope;
    load_rope_cache(p, first, rope);
    for (int i = threadIdx.x; i < tile_rows * WIDTH / 8; i += blockDim.x) {
        const int row = i / (WIDTH / 8), col = (i % (WIDTH / 8)) * 8;
        *reinterpret_cast<uint4*>(&s.x[col / k_panel][row][swizzle_64(row, col % k_panel) & 63]) =
            *reinterpret_cast<const uint4*>(s.normalized + swizzle_256(row, col));
    }
    // Both activation tiles must be visible before the leader issues Q.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    cluster.sync();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = s.tmem;
    if (threadIdx.x == 0) {
        fetch_pair_weight(s, &map, 1, rank);
        if (rank == 0) project_pair(s, tmem, 0);
    }
    #pragma unroll 1
    for (int panel = 0; panel < pair_panels; ++panel) {
        wait_bar(&s.mma_done[panel & 1], panel / 2);
        if (threadIdx.x == 0 && panel + 1 < pair_panels) {
            if (panel == 0) fetch_pair_weight(s, &map, 2, rank);
            if (rank == 0) project_pair(s, tmem, panel + 1);
        }
        // Both CTAs get all 256 output channels for their own 128 rows.
        // The existing writer adds 128 to the TMEM address for an odd half.
        const uint32_t accumulator = tmem + (panel & 1) * pair_cols;
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int output_half = panel * 2 + half;
            if (panel < 2) write_panel_coalesced<true,true>(p, accumulator, first, output_half, rope);
            else write_panel_coalesced<false>(p, accumulator, first, output_half, rope);
        }
        if (panel != 1) {
            // V reuses Q's TMEM slot. Final deallocation releases both slots.
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            cluster.sync();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(pair_tmem_cols) : "memory");
}
} // namespace

cudaError_t configure_b200_qkv_pair() {
    return cudaFuncSetAttribute(b200_qkv_pair_projection, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes);
}

cudaError_t launch_b200_qkv_pair(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0 || !p.x || !p.qkv_w || !p.qkv_b || !p.ln1_w || !p.ln1_b ||
        !p.rope_cos || !p.rope_sin || !p.q || !p.k || !p.v || !tape.mean1 || !tape.rstd1 || !tape.ln1)
        return cudaErrorInvalidValue;
    CUtensorMap map{};
    const cuuint64_t extents[] = {WIDTH, 3 * WIDTH}, stride[] = {WIDTH * sizeof(Bf)};
    const cuuint32_t box[] = {k_panel, tile_cols}, steps[] = {1, 1};
    const auto rc = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<Bf*>(p.qkv_w), extents, stride, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return cudaErrorInvalidValue;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 2; attr.val.clusterDim.y = 1; attr.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    const int pairs = (p.batch * p.seq + pair_rows - 1) / pair_rows;
    config.gridDim = dim3(2 * pairs);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, b200_qkv_pair_projection, p, tape, map);
}
