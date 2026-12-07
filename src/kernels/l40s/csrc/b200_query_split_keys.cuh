// One 2-CTA cluster owns a query tile. The suffix uses the prefix maximum as
// its exponent origin, but starts with an empty numerator and denominator.
#include <cooperative_groups.h>

namespace {
struct SplitPartial {
    float numerator[q_rows][HEAD_DIM], maximum[q_rows], sum[q_rows];
};
struct SplitKeyShared {
    union {
        Shared<true> tile;
        SplitPartial partial;
    };
    float seed[q_rows];
};
static_assert(sizeof(SplitPartial) <= sizeof(Shared<true>));
constexpr size_t split_key_bytes = sizeof(SplitKeyShared) + alignof(SplitKeyShared) - 1;

__device__ __forceinline__ unsigned long long split_key_time() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ void split_key_weights(unsigned row_addr, int tile, int qbase,
                                                  int row0, int col, bool first,
                                                  float (&maximum)[2], float (&alpha)[2],
                                                  float (&partial)[2]) {
    ScoreTile scores;
    read_score_tile(row_addr, scores);
    float next[2] = {maximum[0], maximum[1]};
    scale_key_scores(scores, tile, qbase, row0, col, next);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 2, 4));
        next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 1, 4));
        alpha[r] = first ? 0.f : expf(maximum[r] - next[r]);
        maximum[r] = next[r];
    }
    const bool rescale = !first && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
    #pragma unroll
    for (int k = 0; k < kv_rows / 8; k += 2) {
        LaneScores old[2];
        if (rescale) read_two_lane_scores(row_addr+64+8*k, old[0], old[1]);
        publish_key_probabilities(row_addr+4*k, scores[k], scores[k+1], maximum, partial);
        if (rescale) {
            wait_ld();
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) old[i].x[j] *= alpha[j/2];
                write_lane_scores(row_addr+64+8*(k+i), old[i]);
            }
        }
    }
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
}

template<bool Trace>
__global__ __launch_bounds__(256) void b200_four_lanes_split_keys(
        H100Visit p, H100VisitTape tape, const __grid_constant__ Maps maps,
        unsigned long long* trace, bool early) {
    const auto cluster = cooperative_groups::this_cluster();
    const bool suffix = cluster.block_rank() == 1;
    const int group = blockIdx.x / 2;
    const int bh = group % (p.batch * HEADS), base = bh * p.seq;
    const int qbase = ((p.seq+q_rows-1)/q_rows - 1 - group/(p.batch*HEADS)) * q_rows;
    const int tiles = (min(qbase+q_rows,p.seq)+kv_rows-1)/kv_rows;
    const int cut = max(1, tiles/2);
    const int begin = suffix ? cut : 0, end = suffix ? tiles : cut;
    const int handoff = suffix ? begin : (early ? (3*cut+3)/4 : cut);

    extern __shared__ __align__(128) unsigned char dynamic[];
    auto& sm = *reinterpret_cast<SplitKeyShared*>((reinterpret_cast<uintptr_t>(dynamic)+1023) & ~uintptr_t(1023));
    auto& s = sm.tile;
    if (threadIdx.x == 0) {
        init(&s.q_ready); init(s.kv_ready); init(s.kv_ready+1); init(&s.mma_done);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.q_ready, q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.q, &maps.q, base+qbase, &s.q_ready);
        if (begin < end) load_kv(s,maps,base,begin);
        if (begin+1 < end) load_kv(s,maps,base,begin+1);
        if constexpr (Trace) if (suffix && begin == end) {
            trace[4*group+1] = 0;
            trace[4*group+3] = 0;
        }
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&s.tmem)) : "memory");
    }
    __syncthreads();
    const unsigned tmem = s.tmem;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warp_row = (warp%4)*32 + (warp/4)*16;
    const unsigned row_addr = tmem + (unsigned(warp_row) << 16);
    const int row = warp_row + lane/4, col = 2*(lane%4);
    float maximum[2] = {-INFINITY,-INFINITY}, sum[2] = {};
    if (threadIdx.x == 0) wait(&s.q_ready,0);
    for (int tile = begin;; ++tile) {
        if (tile == handoff) {
            if (!suffix && col == 0) {
                sm.seed[row] = maximum[0]; sm.seed[row+8] = maximum[1];
            }
            if constexpr (Trace) if (!suffix && threadIdx.x == 0) trace[group*4] = split_key_time();
            // The suffix arrives here before its first QK. Both CTAs proceed
            // independently after releasing the prefix seed, including when
            // the prefix still has PV products to compute.
            cluster.sync();
            if (suffix) {
                const float* seed = cluster.map_shared_rank(sm.seed, 0);
                maximum[0] = seed[row]; maximum[1] = seed[row+8];
            }
        }
        if (tile == end) break;
        const bool first = tile == begin;
        const int slot = tile & 1;
        if (threadIdx.x == 0) {
            wait(&s.kv_ready[slot], ((tile-begin)/2)&1);
            if constexpr (Trace) if (first && suffix) trace[4*group+1] = split_key_time();
            product<false,false>(tmem, 0, s.q, s.k[slot], false, &s.mma_done);
        }
        wait(&s.mma_done, 0);
        float alpha[2], partial[2] = {};
        split_key_weights(row_addr, tile, qbase, qbase+row, col, first, maximum, alpha, partial);
        __syncthreads();
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            product<true,true>(tmem+64, tmem, s.p, s.v[slot], !first, &s.mma_done);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = partial[r];
            m += __shfl_xor_sync(0xffffffffu,m,2,4);
            m += __shfl_xor_sync(0xffffffffu,m,1,4);
            sum[r] = sum[r]*alpha[r]+m;
        }
        wait(&s.mma_done, 1);
        if (threadIdx.x == 0) {
            if constexpr (Trace) if (tile+1 == end) trace[4*group+2+suffix] = split_key_time();
            if (tile+2 < end) load_kv(s,maps,base,tile+2);
        }
        __syncthreads();
    }

    // Reuse the suffix CTA's now-idle operand storage for its FP32 state.
    // Its partner owns the final normalization and BF16 conversion.
    if (suffix) {
        if (col == 0) {
            sm.partial.maximum[row] = maximum[0]; sm.partial.maximum[row+8] = maximum[1];
            sm.partial.sum[row] = sum[0]; sm.partial.sum[row+8] = sum[1];
        }
        #pragma unroll
        for (int k = 0; k < HEAD_DIM/8; ++k) {
            LaneScores out{};
            if (begin < end) {
                read_lane_scores(row_addr+64+8*k,out);
                wait_ld();
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                *reinterpret_cast<float2*>(&sm.partial.numerator[row+8*r][8*k+col]) =
                    make_float2(out.x[2*r],out.x[2*r+1]);
        }
    }
    cluster.sync();
    if (!suffix) {
        const auto* other = cluster.map_shared_rank(&sm.partial, 1);
        float a[2], b[2], inv[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int local = row+8*r;
            const float peer_max = other->maximum[local];
            const float m = fmaxf(maximum[r],peer_max);
            a[r] = expf(maximum[r]-m); b[r] = expf(peer_max-m);
            const float total = sum[r]*a[r]+other->sum[local]*b[r];
            inv[r] = 1.f/total;
            if (col == 0 && qbase+local < p.seq) stcg_f32(tape.lse+base+qbase+local, m+logf(total));
        }
        #pragma unroll
        for (int k = 0; k < HEAD_DIM/8; ++k) {
            LaneScores out;
            read_lane_scores(row_addr+64+8*k,out);
            wait_ld();
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int local = row+8*r, pos = qbase+local;
                if (pos < p.seq) {
                    const auto peer = *reinterpret_cast<const float2*>(&other->numerator[local][8*k+col]);
                    const float lo = (out.x[2*r]*a[r]+peer.x*b[r])*inv[r];
                    const float hi = (out.x[2*r+1]*a[r]+peer.y*b[r])*inv[r];
                    Bf* dst = p.attn + ((bh / HEADS*p.seq+pos)*WIDTH + (bh%HEADS)*HEAD_DIM+8*k+col);
                    stcg_u32(dst,pack_bf16x2(lo,hi));
                }
            }
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    cluster.sync();  // All remote loads must finish before the suffix exits.
    release_tmem<128>(tmem);
}
}  // namespace

cudaError_t configure_b200_attention_split_keys() {
    const auto rc = cudaFuncSetAttribute(b200_four_lanes_split_keys<false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, split_key_bytes);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(b200_four_lanes_split_keys<true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, split_key_bytes);
}

cudaError_t launch_b200_attention_split_keys(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                             unsigned long long* trace, bool early) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {2,1,1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(2*p.batch*HEADS*((p.seq+q_rows-1)/q_rows));
    config.blockDim = dim3(256); config.dynamicSmemBytes = split_key_bytes; config.stream = stream;
    config.attrs = &attr; config.numAttrs = 1;
    if (trace) return cudaLaunchKernelEx(&config,b200_four_lanes_split_keys<true>,p,tape,maps,trace,early);
    return cudaLaunchKernelEx(&config,b200_four_lanes_split_keys<false>,p,tape,maps,trace,early);
}

cudaError_t b200_attention_split_keys_resources(cudaFuncAttributes* attr, int* blocks_per_sm) {
    const auto rc = cudaFuncGetAttributes(attr,b200_four_lanes_split_keys<false>);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,b200_four_lanes_split_keys<false>,256,split_key_bytes) : rc;
}
