// Included by b200_attention.cu to share its matrix instructions and exact softmax.
namespace {
struct alignas(1024) QueryPairShared {
    Shared<true> kv;
    Bf second_q[q_rows * HEAD_DIM];
    uint64_t scores_ready[2], weights_ready[2], output_ready[2];
    uint64_t seen_at[2];
};
constexpr size_t query_pair_bytes = sizeof(QueryPairShared) + alignof(QueryPairShared) - 1;

__device__ __forceinline__ uint64_t query_clock() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
    return value;
}

template<int Group, bool Split, bool Probe>
__device__ __forceinline__ void pair_qk(QueryPairShared& s, int tile, uint64_t& k_wait) {
    auto& kv = s.kv;
    const int slot = tile & 1;
    uint64_t start;
    if constexpr (Probe) start = query_clock();
    wait(&kv.kv_ready[slot], (tile >> 1) & 1);
    if constexpr (Probe) k_wait += query_clock() - start;
    product<false,false>(kv.tmem + 128 * Group, 0, Group ? s.second_q : kv.q,
                         kv.k[slot], false, &s.scores_ready[Group]);
}

template<int Group, bool Split, bool Probe>
__device__ __forceinline__ void pair_pv(QueryPairShared& s, int tile, uint64_t& gap) {
    auto& kv = s.kv;
    wait(&s.weights_ready[Group], tile & 1);
    if constexpr (Split) wait(&kv.v_ready[tile & 1], (tile >> 1) & 1);
    const unsigned scores = kv.tmem + 128 * Group;
    if constexpr (Probe) gap += query_clock() - s.seen_at[Group];
    product<true,true>(scores + 64, scores, kv.p, kv.v[tile & 1], tile != 0, &s.output_ready[Group]);
}

template<bool Split, bool Probe>
__device__ __forceinline__ void issue_query_pair(QueryPairShared& s, const Maps& maps, int base,
                                                 int tiles_a, int tiles_b, uint64_t* cycles) {
    // Group A ends at most two K/V tiles before its adjacent group B.
    const int tiles = max(tiles_a, tiles_b);
    uint64_t k_wait = 0, gap = 0;
    wait(&s.kv.q_ready, 0);
    pair_qk<0,Split,Probe>(s, 0, k_wait);
    if (tiles_b) pair_qk<1,Split,Probe>(s, 0, k_wait);
    for (int tile = 0; tile < tiles; ++tile) {
        if constexpr (Split) {
            if (tile + 2 < tiles) {
                if (tile < tiles_a) wait(&s.scores_ready[0], tile & 1);
                if (tile < tiles_b) wait(&s.scores_ready[1], tile & 1);
                load_kv_operand<false>(s.kv, maps, base, tile + 2);
            }
        }
        if (tile < tiles_a) {
            pair_pv<0,Split,Probe>(s, tile, gap);
            wait(&s.output_ready[0], tile & 1);
            if (tile + 1 < tiles_a) pair_qk<0,Split,Probe>(s, tile + 1, k_wait);
        }
        if (tile < tiles_b) {
            pair_pv<1,Split,Probe>(s, tile, gap);
            wait(&s.output_ready[1], tile & 1);
        }
        if (tile + 2 < tiles) {
            if constexpr (Split) load_kv_operand<true>(s.kv, maps, base, tile + 2);
            else load_kv(s.kv, maps, base, tile + 2);
        }
        if (tile + 1 < tiles_b) pair_qk<1,Split,Probe>(s, tile + 1, k_wait);
    }
    if constexpr (Probe) {
        cycles[3 * blockIdx.x] = k_wait;
        cycles[3 * blockIdx.x + 1] = gap;
        cycles[3 * blockIdx.x + 2] = tiles_a + tiles_b;
    }
}

template<int Group, bool Fast, bool Probe>
__device__ __forceinline__ void pair_softmax(QueryPairShared& s, unsigned row, int tile, int qpos,
                                              float& maximum, float& sum, int seq) {
    wait(&s.scores_ready[Group], tile & 1);
    if constexpr (Probe) if (threadIdx.x == 0) s.seen_at[Group] = query_clock();
    float scores[kv_rows];
    const unsigned score_row = row + 128 * Group;
    read_scores(score_row, scores);
    softmax<true,false,Fast>(s.kv, score_row, score_row + 64, tile, qpos,
                             scores, maximum, sum, nullptr, seq);
    // Four warp-leader arrivals publish every row, including any corrections to O.
    __syncwarp();
    if (!(threadIdx.x & 31))
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                     :: "r"(addr(&s.weights_ready[Group])) : "memory");
}

template<int Group>
__device__ __forceinline__ void store_query_group(QueryPairShared& s, const H100Visit& p,
                                                  const H100VisitTape& tape, unsigned row, int bh,
                                                  int qpos, int tiles, float maximum, float sum) {
    wait(&s.output_ready[Group], (tiles - 1) & 1);
    const float inv = 1.f / sum;
    auto* dst = p.attn + ((bh / HEADS * p.seq + qpos) * WIDTH + bh % HEADS * HEAD_DIM);
    #pragma unroll
    for (int c = 0; c < HEAD_DIM; c += 16) {
        float out[16];
        read16(row + 128 * Group + 64 + c, out);
        wait_ld();
        if (qpos < p.seq) {
            #pragma unroll
            for (int j = 0; j < 16; j += 8)
                stcg_u4(dst+c+j, make_uint4(pack_bf16x2(out[j]*inv,out[j+1]*inv),
                    pack_bf16x2(out[j+2]*inv,out[j+3]*inv), pack_bf16x2(out[j+4]*inv,out[j+5]*inv),
                    pack_bf16x2(out[j+6]*inv,out[j+7]*inv)));
        }
    }
    if (qpos < p.seq) stcg_f32(tape.lse + bh*p.seq + qpos, maximum + logf(sum));
}

template<int Base, bool Probe>
__global__ __launch_bounds__(160) void b200_independent_query_pair(H100Visit p, H100VisitTape tape,
                                               const __grid_constant__ Maps maps, uint64_t* cycles) {
    constexpr bool split = Base == 2;
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<QueryPairShared*>((reinterpret_cast<uintptr_t>(storage) + 1023) & ~uintptr_t(1023));
    const int bh = blockIdx.x % (p.batch * HEADS), base = bh * p.seq;
    const int pairs = (p.seq + 2*q_rows - 1) / (2*q_rows);
    const int qa = (pairs - 1 - int(blockIdx.x) / (p.batch * HEADS)) * 2*q_rows, qb = qa + q_rows;
    const int tiles_a = (min(qb,p.seq) + kv_rows - 1) / kv_rows;
    const int tiles_b = qb < p.seq ? (min(qb + q_rows,p.seq) + kv_rows - 1) / kv_rows : 0;
    if (threadIdx.x == 128) {
        init(&s.kv.q_ready);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            init(&s.kv.kv_ready[g]);
            if constexpr (split) init(&s.kv.v_ready[g]);
            init(&s.scores_ready[g]);
            init(&s.output_ready[g]);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;"
                         :: "r"(addr(&s.weights_ready[g])) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.kv.q_ready, (1 + (tiles_b > 0)) * q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.kv.q, &maps.q, base + qa, &s.kv.q_ready);
        if (tiles_b) copy(s.second_q, &maps.q, base + qb, &s.kv.q_ready);
        const bool second_kv = max(tiles_a,tiles_b) > 1;
        if constexpr (split) {
            load_kv_operand<false>(s.kv, maps, base, 0);
            if (second_kv) load_kv_operand<false>(s.kv, maps, base, 1);
            load_kv_operand<true>(s.kv, maps, base, 0);
            if (second_kv) load_kv_operand<true>(s.kv, maps, base, 1);
        } else {
            load_kv(s.kv, maps, base, 0);
            if (second_kv) load_kv(s.kv, maps, base, 1);
        }
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     :: "r"(addr(&s.kv.tmem)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 128) {
        issue_query_pair<split,Probe>(s, maps, base, tiles_a, tiles_b, cycles);
    } else if (threadIdx.x < 128) {
        const unsigned row = s.kv.tmem + ((threadIdx.x & ~31u) << 16);
        float max_a = -INFINITY, sum_a = 0.f, max_b = -INFINITY, sum_b = 0.f;
        for (int j = 0; j < max(tiles_a,tiles_b); ++j) {
            if (j < tiles_a)
                pair_softmax<0,Base==1,Probe>(s,row,j,qa+threadIdx.x,max_a,sum_a,p.seq);
            if (j < tiles_b)
                pair_softmax<1,Base==1,Probe>(s,row,j,qb+threadIdx.x,max_b,sum_b,p.seq);
        }
        store_query_group<0>(s,p,tape,row,bh,qa+threadIdx.x,tiles_a,max_a,sum_a);
        if (tiles_b) store_query_group<1>(s,p,tape,row,bh,qb+threadIdx.x,tiles_b,max_b,sum_b);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    release_tmem<256>(s.kv.tmem);
}

template<bool Probe>
cudaError_t configure_query_pair(int base_variant) {
    switch (base_variant) {
        case 0: return cudaFuncSetAttribute(b200_independent_query_pair<0,Probe>,cudaFuncAttributeMaxDynamicSharedMemorySize,query_pair_bytes);
        case 1: return cudaFuncSetAttribute(b200_independent_query_pair<1,Probe>,cudaFuncAttributeMaxDynamicSharedMemorySize,query_pair_bytes);
        case 2: return cudaFuncSetAttribute(b200_independent_query_pair<2,Probe>,cudaFuncAttributeMaxDynamicSharedMemorySize,query_pair_bytes);
        default: return cudaErrorInvalidValue;
    }
}

template<bool Probe>
cudaError_t launch_query_pair(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                             int base_variant, uint64_t* cycles) {
    Maps maps{};
    if ((Probe && !cycles) || !prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch * HEADS * ((p.seq + 2*q_rows - 1) / (2*q_rows));
    switch (base_variant) {
        case 0: b200_independent_query_pair<0,Probe><<<blocks,160,query_pair_bytes,stream>>>(p,tape,maps,cycles); break;
        case 1: b200_independent_query_pair<1,Probe><<<blocks,160,query_pair_bytes,stream>>>(p,tape,maps,cycles); break;
        case 2: b200_independent_query_pair<2,Probe><<<blocks,160,query_pair_bytes,stream>>>(p,tape,maps,cycles); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace

cudaError_t configure_b200_attention_query(int base_variant) {
    return configure_query_pair<false>(base_variant);
}

cudaError_t launch_b200_attention_query(const H100Visit& p, const H100VisitTape& tape,
                                        cudaStream_t stream, int base_variant) {
    return launch_query_pair<false>(p,tape,stream,base_variant,nullptr);
}

cudaError_t configure_b200_attention_query_probe(int base_variant) {
    return configure_query_pair<true>(base_variant);
}

cudaError_t launch_b200_attention_query_probe(const H100Visit& p, const H100VisitTape& tape,
                                              cudaStream_t stream, int base_variant, uint64_t* cycles) {
    return launch_query_pair<true>(p,tape,stream,base_variant,cycles);
}
