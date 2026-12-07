// Included inside the B200 attention TU after the TMEM lane-read helpers.
struct alignas(1024) HeadProjection {
    Bf weight[2][HEAD_DIM * HEAD_DIM];
    uint64_t ready[2], done[HEADS];
};
static_assert(HEADS == 4 && HEAD_DIM == 64 && q_rows == 128);
static_assert(alignof(HeadProjection) <= alignof(Shared<true>));

CUresult encode_head_weight(CUtensorMap& map, const Bf* weights, cuuint32_t channels = HEAD_DIM) {
    const cuuint64_t shape[] = {WIDTH, WIDTH}, stride[] = {WIDTH * sizeof(Bf)};
    const cuuint32_t box[] = {HEAD_DIM, channels}, step[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
        const_cast<Bf*>(weights), shape, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

__device__ __forceinline__ void head_weight(HeadProjection& out, const CUtensorMap* map,
                                           int rank, int head) {
    const int slot = head & 1;
    expect(out.ready + slot, sizeof(out.weight[slot]));
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(addr(out.weight[slot])), "l"(map), "r"(head * HEAD_DIM),
                    "r"(rank * HEAD_DIM), "r"(addr(out.ready + slot)) : "memory");
}

template<bool Lookahead>
__device__ __forceinline__ void head_projection_begin(HeadProjection& out, const CUtensorMap* map, int rank) {
    if (threadIdx.x == 0) {
        init(out.ready); init(out.ready + 1);
        #pragma unroll
        for (int h = 0; h < HEADS; ++h) init(out.done + h);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (Lookahead) {
            head_weight(out, map, rank, 0);
            head_weight(out, map, rank, 1);
        }
    }
}

template<int Rows = q_rows>
__device__ __forceinline__ void gather_head(Bf* dst, const Bf* source, int head) {
    // The source and destination use the same SW128 layout. Preserve that
    // layout with aligned 16-byte transfers between adjacent warp lanes.
    unsigned peer;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(addr(source)), "r"(head));
    constexpr int vectors = Rows * HEAD_DIM * sizeof(Bf) / sizeof(uint4);
    #pragma unroll
    for (int i = threadIdx.x; i < vectors; i += 256) {
        uint4 value;
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                     : "r"(peer + i * unsigned(sizeof(uint4))) : "memory");
        reinterpret_cast<uint4*>(dst)[i] = value;
    }
}

template<bool Lookahead, bool HalfRows = false, typename Projection>
__device__ __forceinline__ void head_output(const H100Visit& p, Projection& out,
                                            int rank, int first, unsigned tmem) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_row = (warp % 4) * 32 + (HalfRows ? 0 : (warp / 4) * 16);
    const int warp_col = HalfRows ? (warp / 4) * 64 : 0;
    const int row = first + (HalfRows ? (rank / 2) * 64 + (warp % 4) * 16 : warp_row) + lane / 4;
    const int col = (HalfRows ? (rank % 2) * 128 : rank * HEAD_DIM) + warp_col + 2 * (lane % 4);
    const unsigned tile = tmem + (unsigned(warp_row) << 16) + warp_col;
    constexpr int ahead = 4, pairs = 16;
    float2 residual[ahead];
    auto element = [&](int i) { return (row + 8 * (i & 1)) * WIDTH + col + 8 * (i / 2); };
    if constexpr (Lookahead) {
        #pragma unroll
        for (int i = 0; i < ahead; ++i) residual[i] = load_residual_pair(p.x + element(i));
    }
    wait(out.done + HEADS - 1, 0);
    #pragma unroll
    for (int i = 0; i < pairs; i += 4) {
        LaneScores v[2];
        read_two_lane_scores(tile + 4 * i, v[0], v[1]);
        wait_ld();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const auto bias = load_readonly_f32_pair(p.out_b + col + 4 * i + 8 * j);
            const float b0 = round_bf16_to_f32(bias.x), b1 = round_bf16_to_f32(bias.y);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int pair = i + 2 * j + r, index = element(pair);
                float2 x;
                if constexpr (Lookahead) {
                    x = residual[pair % ahead];
                    if (pair + ahead < pairs)
                        residual[pair % ahead] = load_residual_pair(p.x + element(pair + ahead));
                } else {
                    x = load_residual_pair(p.x + index);
                }
                store_residual_sum(p.mid + index, x, round_bf16_to_f32(v[j].x[2*r] + b0),
                                   round_bf16_to_f32(v[j].x[2*r+1] + b1));
            }
        }
    }
}

template<bool Lookahead>
__device__ __forceinline__ void head_project(const H100Visit& p, Shared<true>& s, HeadProjection& out,
                                              const CUtensorMap* map, int rank, int first, unsigned tmem) {
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();  // Every rank now exposes its complete BF16 context in s.q.
    #pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const int slot = h & 1;
        // In the pipelined arm only the older of the two slots must be free.
        if constexpr (Lookahead) {
            if (h >= 2) wait(out.done + h - 2, 0);
        } else {
            if (h) wait(out.done + h - 1, 0);
        }
        if (threadIdx.x == 0 && (!Lookahead || h >= 2)) head_weight(out, map, rank, h);
        // Attention's two K tiles and two V tiles each become a 128×64
        // gather slot. The local head stays in its original context buffer.
        auto* a = slot ? reinterpret_cast<Bf*>(&s.v) : reinterpret_cast<Bf*>(&s.k);
        if (rank != h) gather_head(a, s.q, h);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) {
            wait(out.ready + slot, h / 2);
            product<false,false>(tmem, 0, rank == h ? s.q : a, out.weight[slot], h != 0, out.done + h);
        }
    }
    head_output<Lookahead>(p, out, rank, first, tmem);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    cluster.sync();  // All remote reads finish before any rank exits the cluster.
}
