// Included after the paired-query kernel to reuse its TMEM layout and math.
namespace {
__device__ __forceinline__ bool query_event_ready(uint64_t* barrier, int phase) {
    unsigned ready;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;"
                 " selp.u32 %0, 1, 0, p; }" : "=r"(ready) : "r"(addr(barrier)), "r"(phase) : "memory");
    return ready != 0;
}

__device__ __forceinline__ void issue_ready_groups(QueryPairShared& s, const Maps& maps, int base,
                                                    int tiles_a, int tiles_b) {
    enum QueryStage { NeedKeys, NeedWeights, NeedOutput };
    const int end[2] = {tiles_a, tiles_b};
    const int tiles = max(tiles_a, tiles_b);
    int tile[2] = {0, 0}, loaded = min(2, tiles);
    QueryStage stage[2] = {NeedKeys, NeedKeys};
    wait(&s.kv.q_ready, 0);
    while (tile[0] < tiles_a || tile[1] < tiles_b) {
        // Service PV as soon as all four owner warps have published P and corrected O.
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = tile[g];
            if (stage[g] == NeedWeights && query_event_ready(&s.weights_ready[g], j & 1)) {
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const unsigned score = s.kv.tmem + 128 * g;
                product<true,true>(score + 64, score, s.kv.p, s.kv.v[j & 1], j != 0, &s.output_ready[g]);
                stage[g] = NeedOutput;
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            if (stage[g] == NeedOutput && query_event_ready(&s.output_ready[g], tile[g] & 1)) {
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                ++tile[g];
                stage[g] = NeedKeys;
            }
        }
        // tile[g] counts completed PVs. The slot for 'loaded' last held 'loaded - 2'.
        if (loaded < tiles && tile[0] >= min(loaded - 1, tiles_a) && tile[1] >= min(loaded - 1, tiles_b)) {
            load_kv(s.kv, maps, base, loaded++);
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int j = tile[g];
            if (stage[g] == NeedKeys && j < end[g] && j < loaded &&
                query_event_ready(&s.kv.kv_ready[j & 1], (j >> 1) & 1)) {
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                product<false,false>(s.kv.tmem + 128 * g, 0, g ? s.second_q : s.kv.q,
                                     s.kv.k[j & 1], false, &s.scores_ready[g]);
                stage[g] = NeedWeights;
            }
        }
    }
}

template<int Group>
__device__ __forceinline__ void consume_query_group(QueryPairShared& s, const H100Visit& p,
                                                    const H100VisitTape& tape, int bh, int qbase, int tiles) {
    if (!tiles) return;
    // Each four-warp group addresses all 128 TMEM rows of its own column range.
    const unsigned local = threadIdx.x & 127u;
    const unsigned row = s.kv.tmem + ((local & ~31u) << 16);
    const int qpos = qbase + int(local);
    float maximum = -INFINITY, sum = 0.f;
    for (int j = 0; j < tiles; ++j)
        pair_softmax<Group,false,false>(s, row, j, qpos, maximum, sum, p.seq);
    store_query_group<Group>(s, p, tape, row, bh, qpos, tiles, maximum, sum);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

template<bool ReadyFirst>
__device__ __forceinline__ void run_two_softmax_groups(const H100Visit& p, const H100VisitTape& tape,
                                                       const Maps& maps) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<QueryPairShared*>((reinterpret_cast<uintptr_t>(storage) + 1023) & ~uintptr_t(1023));
    const int bh = blockIdx.x % (p.batch * HEADS), base = bh * p.seq;
    const int pairs = (p.seq + 2*q_rows - 1) / (2*q_rows);
    const int qa = (pairs - 1 - int(blockIdx.x) / (p.batch * HEADS)) * 2*q_rows, qb = qa + q_rows;
    const int tiles_a = (min(qb,p.seq) + kv_rows - 1) / kv_rows;
    const int tiles_b = qb < p.seq ? (min(qb + q_rows,p.seq) + kv_rows - 1) / kv_rows : 0;
    if (threadIdx.x == 256) {
        init(&s.kv.q_ready);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            init(&s.kv.kv_ready[g]);
            init(&s.scores_ready[g]);
            init(&s.output_ready[g]);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;"
                         :: "r"(addr(&s.weights_ready[g])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.kv.q_ready, (1 + (tiles_b > 0)) * q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.kv.q, &maps.q, base + qa, &s.kv.q_ready);
        if (tiles_b) copy(s.second_q, &maps.q, base + qb, &s.kv.q_ready);
        load_kv(s.kv, maps, base, 0);
        if (max(tiles_a,tiles_b) > 1) load_kv(s.kv, maps, base, 1);
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     :: "r"(addr(&s.kv.tmem)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 256) {
        if constexpr (ReadyFirst) issue_ready_groups(s, maps, base, tiles_a, tiles_b);
        else issue_query_pair<false,false>(s, maps, base, tiles_a, tiles_b, nullptr);
    } else if (threadIdx.x < 128) {
        consume_query_group<0>(s, p, tape, bh, qa, tiles_a);
    } else if (threadIdx.x < 256) {
        consume_query_group<1>(s, p, tape, bh, qb, tiles_b);
    }
    __syncthreads();
    release_tmem<256>(s.kv.tmem);
}

template<bool ReadyFirst>
__global__ __launch_bounds__(288) void b200_two_softmax_groups(H100Visit p, H100VisitTape tape,
                                                              const __grid_constant__ Maps maps) {
    run_two_softmax_groups<ReadyFirst>(p, tape, maps);
}

#ifdef HUTTER_B200_QUERY_LANES
__global__ __launch_bounds__(288,2) void b200_two_softmax_groups_resident(H100Visit p, H100VisitTape tape,
                                                                        const __grid_constant__ Maps maps) {
    run_two_softmax_groups<true>(p, tape, maps);
}
#endif
} // namespace

cudaError_t configure_b200_attention_groups(int design) {
#ifdef HUTTER_B200_QUERY_LANES
    if (design == 2) return cudaFuncSetAttribute(b200_two_softmax_groups_resident,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, query_pair_bytes);
#endif
    if (design != 0 && design != 1) return cudaErrorInvalidValue;
    return cudaFuncSetAttribute(design ? b200_two_softmax_groups<true> : b200_two_softmax_groups<false>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, query_pair_bytes);
}

cudaError_t launch_b200_attention_groups(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                         int design) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch * HEADS * ((p.seq + 2*q_rows - 1) / (2*q_rows));
    if (design == 0) b200_two_softmax_groups<false><<<blocks,288,query_pair_bytes,stream>>>(p,tape,maps);
    else if (design == 1) b200_two_softmax_groups<true><<<blocks,288,query_pair_bytes,stream>>>(p,tape,maps);
#ifdef HUTTER_B200_QUERY_LANES
    else if (design == 2) b200_two_softmax_groups_resident<<<blocks,288,query_pair_bytes,stream>>>(p,tape,maps);
#endif
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
