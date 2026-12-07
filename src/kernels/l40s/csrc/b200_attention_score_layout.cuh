// Included in the attention implementation's anonymous namespace.
constexpr int score_layout_bytes = shared_bytes<true> + q_rows * kv_rows * sizeof(float);

__device__ __forceinline__ void score_keys_by_queries(unsigned destination, const Bf* k, const Bf* q,
                                                       uint64_t* done) {
    constexpr uint32_t descriptor = (1u<<4) | (1u<<7) | (1u<<10)
                                  | ((q_rows/8)<<17) | ((kv_rows/16)<<24);
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; d += 16) {
        asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                     :: "r"(destination), "l"(desc(k+d)), "l"(desc(q+d)), "r"(descriptor),
                        "r"(unsigned(d != 0)), "r"(0u) : "memory");
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(addr(done)) : "memory");
}

__device__ __forceinline__ int score_exchange_index(int query, int key) {
    // For both lane layouts, the eight varying row bits/values and the four
    // adjacent-pair positions together address 32 distinct shared-memory banks.
    return query*kv_rows + (key ^ ((query & 1) | ((query & 6) << 2)));
}

__device__ __forceinline__ void exchange_key_major_scores(unsigned tile, float* scratch,
                                                           LaneScores (&scores)[kv_rows/8]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_key = (warp%4)*16 + lane/4, pair = 2*(lane%4);
    const int query_half = (warp/4)*64;
    const unsigned source = tile + ((warp%4)*32u << 16) + query_half;
    LaneScores native[8];
    #pragma unroll
    for (int i = 0; i < 8; i+=2) read_two_lane_scores(source+8*i,native[i],native[i+1]);
    wait_ld();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = query_half + 8*i + pair + j%2;
            scratch[score_exchange_index(q,first_key+8*(j/2))] = native[i].x[j];
        }
    }
    __syncthreads();
    // Restore the incumbent four-lanes-per-query ownership for masking, max,
    // sum, output rescaling, and the TMEM P operand of the following PV.
    const int first_query = (warp%4)*32 + (warp/4)*16 + lane/4;
    #pragma unroll
    for (int i = 0; i < kv_rows/8; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            scores[i].x[j] = scratch[score_exchange_index(first_query+8*(j/2),8*i+pair+j%2)];
    }
    // The pre-PV block join also completes these reads before the next tile.
}
