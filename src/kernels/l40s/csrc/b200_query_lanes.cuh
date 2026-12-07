// tcgen05.16x256b assigns four threads to each of two 8-column row fragments.
// Each thread gets two adjacent FP32 columns on row r, then the same columns on r+8.
namespace {
struct LaneScores { float x[4]; };
__device__ __forceinline__ void read_lane_scores(unsigned src, LaneScores& v) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x[0]), "=f"(v.x[1]), "=f"(v.x[2]), "=f"(v.x[3]) : "r"(src) : "memory");
}
__device__ __forceinline__ void read_two_lane_scores(unsigned src, LaneScores& a, LaneScores& b) {
    // The second four-register fragment starts eight FP32 columns to the right.
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=f"(a.x[0]), "=f"(a.x[1]), "=f"(a.x[2]), "=f"(a.x[3]),
                   "=f"(b.x[0]), "=f"(b.x[1]), "=f"(b.x[2]), "=f"(b.x[3]) : "r"(src) : "memory");
}
__device__ __forceinline__ void write_lane_scores(unsigned dst, const LaneScores& v) {
    asm volatile("tcgen05.st.sync.aligned.16x256b.x1.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(dst), "f"(v.x[0]), "f"(v.x[1]), "f"(v.x[2]), "f"(v.x[3]) : "memory");
}
template<bool NativePack>
__device__ __forceinline__ uint32_t pack_lane_pair(float lo, float hi) {
    if constexpr (NativePack) {
        uint32_t packed;
        // PTX places its first FP32 source in the high half of the destination.
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
        return packed;
    }
    return pack_bf16x2(lo,hi);
}
template<bool NativePack>
__device__ __forceinline__ void write_lane_weights(unsigned dst, const LaneScores& v) {
    // Two BF16s pack into each .16x128b word at the same row and column pair.
    asm volatile("tcgen05.st.sync.aligned.16x128b.x1.b32 [%0], {%1,%2};"
                 :: "r"(dst), "r"(pack_lane_pair<NativePack>(v.x[0],v.x[1])),
                    "r"(pack_lane_pair<NativePack>(v.x[2],v.x[3])) : "memory");
}
__device__ __forceinline__ void write_two_lane_weights(unsigned dst, const LaneScores& a, const LaneScores& b) {
    asm volatile("tcgen05.st.sync.aligned.16x128b.x2.b32 [%0], {%1,%2,%3,%4};"
                 :: "r"(dst), "r"(pack_lane_pair<true>(a.x[0],a.x[1])), "r"(pack_lane_pair<true>(a.x[2],a.x[3])),
                    "r"(pack_lane_pair<true>(b.x[0],b.x[1])), "r"(pack_lane_pair<true>(b.x[2],b.x[3]))
                 : "memory");
}

#if defined(HUTTER_B200_PAIRED_KEYS) || defined(HUTTER_B200_EARLY_KEYS)
using ScoreTile = LaneScores[kv_rows / 8];

__device__ __forceinline__ void read_score_tile(unsigned row_addr, ScoreTile& scores) {
    #pragma unroll
    for (int k = 0; k < kv_rows / 8; k += 2) read_two_lane_scores(row_addr + 8*k, scores[k], scores[k+1]);
    wait_ld();
}

__device__ __forceinline__ void scale_key_scores(ScoreTile& scores, int key_tile, int qbase,
                                                 int row0, int col, float (&next)[2]) {
    const bool diagonal = key_tile >= qbase / kv_rows;
    #pragma unroll
    for (int k = 0; k < kv_rows / 8; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = key_tile * kv_rows + 8*k + col + j%2;
            float& v = scores[k].x[j];
            v = diagonal && key > row0 + 8*(j/2) ? -INFINITY : v * SM_SCALE;
            next[j/2] = fmaxf(next[j/2], v);
        }
    }
}

__device__ __forceinline__ void publish_key_probabilities(unsigned dst, LaneScores& a, LaneScores& b,
                                                          const float (&maximum)[2], float (&partial)[2]) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a.x[j] = __expf(a.x[j] - maximum[j/2]);
        b.x[j] = __expf(b.x[j] - maximum[j/2]);
    }
    write_two_lane_weights(dst, a, b);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int j = 2*r;
        partial[r] += (a.x[j] + a.x[j+1]) + (b.x[j] + b.x[j+1]);
    }
}

#endif

#ifdef HUTTER_B200_PAIRED_KEYS
// The first four key tiles use the incumbent recurrence. Later pairs share a
// normalization origin and a single output rescale, without adding TMEM columns.
constexpr int paired_key_prefix = 4;
__device__ __forceinline__ void process_key_pair(Shared<true>& s, const Maps& maps,
                                                  int head_base, int qbase, int tile, int tiles,
                                                  unsigned tmem, unsigned row_addr, int row0, int col,
                                                  float (&maximum)[2], float (&sum)[2]) {
    // Pairs begin at even tiles. Both K and V operands are already in flight.
    const int phase = (tile / 2) & 1;
    if (threadIdx.x == 0) {
        wait(&s.kv_ready[0], phase);
        product<false,false>(tmem, 0, s.q, s.k[0], false, &s.mma_done);
    }
    wait(&s.mma_done, 0);
    ScoreTile first, second;
    read_score_tile(row_addr, first);
    // All outstanding score loads must finish before QK1 overwrites QK0.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        wait(&s.kv_ready[1], phase);
        product<false,false>(tmem, 0, s.q, s.k[1], false, &s.v_ready[0]);
    }
    float next[2] = {maximum[0], maximum[1]};
    scale_key_scores(first, tile, qbase, row0, col, next);
    // A dedicated barrier for QK1 leaves the main barrier's phase sequence
    // identical to a single tile (one QK0 completion and one PV completion).
    wait(&s.v_ready[0], ((tile - paired_key_prefix) / 2) & 1);
    read_score_tile(row_addr, second);
    scale_key_scores(second, tile+1, qbase, row0, col, next);
    float alpha[2], partial[2] = {};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 2, 4));
        next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 1, 4));
        alpha[r] = expf(maximum[r] - next[r]);
        maximum[r] = next[r];
    }
    const bool rescale = __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
    #pragma unroll
    for (int k = 0; k < kv_rows / 8; k += 2) {
        LaneScores o[2];
        if (rescale) read_two_lane_scores(row_addr + 64 + 8*k, o[0], o[1]);
        publish_key_probabilities(row_addr + 4*k, first[k], first[k+1], maximum, partial);
        publish_key_probabilities(row_addr + 32 + 4*k, second[k], second[k+1], maximum, partial);
        if (rescale) {
            wait_ld();
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) o[i].x[j] *= alpha[j/2];
                write_lane_scores(row_addr + 64 + 8*(k+i), o[i]);
            }
        }
    }
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // One issuer, one accumulation chain and one completion for all eight MMAs.
        product<true,true,false>(tmem+64, tmem, s.p, s.v[0], true, &s.mma_done);
        product<true,true>(tmem+64, tmem+32, s.p, s.v[1], true, &s.mma_done);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        float m = partial[r];
        m += __shfl_xor_sync(0xffffffffu, m, 2, 4);
        m += __shfl_xor_sync(0xffffffffu, m, 1, 4);
        sum[r] = sum[r] * alpha[r] + m;
    }
    wait(&s.mma_done, 1);
    if (threadIdx.x == 0) {
        if (tile+2 < tiles) load_kv(s, maps, head_base, tile+2);
        if (tile+3 < tiles) load_kv(s, maps, head_base, tile+3);
    }
    __syncthreads();
}
#endif

#ifdef HUTTER_B200_HEAD_HANDOFF
#include "b200_head_projection.cuh"
static_assert(alignof(HeadProjection) <= alignof(Shared<true>) && HEADS == 4);
constexpr size_t head_handoff_bytes = shared_bytes<true> + sizeof(HeadProjection);
#ifdef HUTTER_B200_HEAD_HALF
#include "b200_head_half_projection.cuh"
static_assert(alignof(HeadHalfProjection) <= alignof(Shared<true>));
constexpr size_t head_half_bytes = shared_bytes<true> + sizeof(HeadHalfProjection);
#endif
#endif
enum class HeadHandoff { None, Bulk, Lookahead, Half, LocalFirst };
#ifdef HUTTER_B200_GLOBAL_QUEUE
template<bool Trace>
__device__ __forceinline__ void publish_queue_tile(unsigned* counters, int tiles, int tile,
                                                   unsigned long long* trace);
#endif

template<bool Persistent>
__device__ __forceinline__ void attention_worker_join() {
    if constexpr (Persistent) asm volatile("bar.sync 1, 256;" ::: "memory");
    else __syncthreads();
}

struct FullKeyRange { static constexpr bool partial = false; };

#ifdef HUTTER_B200_ATTN_LAYOUTS
#include "b200_attention_score_layout.cuh"
#endif

template<bool VisibleTiles, bool ShortExp, bool NativePack = false, bool WideTmem = false,
         bool OverlapRescale = false, bool PairedKeys = false, bool SlicePV = false,
         HeadHandoff Handoff = HeadHandoff::None, bool Persistent = false, bool Trace = false,
         bool Claim = false, bool Queue = false, bool PublishContext = true, bool MatmulGap = false,
         class KeyRange = FullKeyRange, bool BucketSoftmax = false, bool TransposeScores = false,
         bool ReserveScoreLayout = TransposeScores>
__device__ __forceinline__ unsigned run_four_lanes_per_row(const H100Visit& p, const H100VisitTape& tape,
                                                       const Maps& maps, const CUtensorMap* out_map = nullptr,
                                                       int logical_block = blockIdx.x, unsigned persistent_tmem = 0,
                                                       unsigned* counters = nullptr, unsigned long long* trace = nullptr,
                                                       KeyRange keys = {}) {
    static_assert(kv_rows == HEAD_DIM && kv_rows == 64 && q_rows == 128);
    static_assert(!TransposeScores || ReserveScoreLayout);
    static_assert(!ReserveScoreLayout || (BucketSoftmax && !Persistent && !PairedKeys && !SlicePV));
    constexpr int tmem_columns = ReserveScoreLayout ? 256 : 128;
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<Shared<true>*>((reinterpret_cast<uintptr_t>(storage)+1023) & ~uintptr_t(1023));
    const int bh = logical_block % (p.batch * HEADS), head_base = bh * p.seq;
    const int qbase = (((p.seq + q_rows - 1) / q_rows) - 1 - logical_block / (p.batch*HEADS)) * q_rows;
    int first_tile = 0, tiles = (min(qbase+q_rows,p.seq)+kv_rows-1) / kv_rows;
    if constexpr (KeyRange::partial) {
        static_assert(!Persistent && !PairedKeys && !SlicePV && Handoff == HeadHandoff::None);
        first_tile = keys.first;
        tiles = keys.end;
    }
    if (threadIdx.x == 0) {
        if constexpr (Claim) s.tmem = 0;  // Holds the two elected projection bits.
        init(&s.q_ready); init(s.kv_ready); init(s.kv_ready+1); init(&s.mma_done);
        if constexpr (PairedKeys) init(&s.v_ready[0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.q_ready, q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.q,&maps.q,head_base+qbase,&s.q_ready);
        load_kv(s,maps,head_base,first_tile);
        if (first_tile+1 < tiles) load_kv(s,maps,head_base,first_tile+1);
    }
#ifdef HUTTER_B200_HEAD_HANDOFF
    if constexpr (Handoff == HeadHandoff::Bulk || Handoff == HeadHandoff::Lookahead)
        head_projection_begin<Handoff == HeadHandoff::Lookahead>(
            *reinterpret_cast<HeadProjection*>(&s + 1),out_map,bh % HEADS);
#ifdef HUTTER_B200_HEAD_HALF
    if constexpr (Handoff == HeadHandoff::Half || Handoff == HeadHandoff::LocalFirst)
        head_half_projection_begin<Handoff == HeadHandoff::LocalFirst>(
            *reinterpret_cast<HeadHalfProjection*>(&s + 1),out_map,bh % HEADS);
#endif
#endif
    if (!Persistent && threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(addr(&s.tmem)), "n"(tmem_columns) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    attention_worker_join<Persistent>();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned warp_row = (warp % 4) * 32 + (warp / 4) * 16;
    const unsigned tmem = Persistent ? persistent_tmem : s.tmem, row_addr = tmem + (warp_row << 16);
    const int row0 = qbase + warp_row + lane / 4, col = 2 * (lane % 4);
    constexpr int strips = kv_rows / 8;
    constexpr float log2_e = 1.4426950408889634f, ln_2 = 0.6931471805599453f;
    float maximum[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    if constexpr (KeyRange::partial) keys.seed_empty_rows(row0, maximum);
#ifdef HUTTER_B200_MATMUL_GAPS
    B200MatmulGap gap{};
    const int sampled = tiles/2-1;
    auto gap_mark = [&](int field) {
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(gap.ticks[field]) :: "memory");
    };
#endif
    if (threadIdx.x == 0) wait(&s.q_ready,0);
    for (int tile = first_tile; tile < tiles; ++tile) {
#ifdef HUTTER_B200_PAIRED_KEYS
        if constexpr (PairedKeys) {
            if (tile >= paired_key_prefix && tile+1 < tiles) {
                process_key_pair(s, maps, head_base, qbase, tile, tiles, tmem, row_addr, row0, col, maximum, sum);
                ++tile;
                continue;
            }
        }
#endif
        const int slot = tile & 1;
        if (threadIdx.x == 0) {
#ifdef HUTTER_B200_MATMUL_GAPS
            if constexpr (MatmulGap) if (tile == sampled+1) gap_mark(4);
#endif
            wait(s.kv_ready+slot,((tile-first_tile)/2)&1);
#ifdef HUTTER_B200_MATMUL_GAPS
            if constexpr (MatmulGap) {
                if (tile == sampled) {
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gap.ticks[6]) :: "memory");
                    gap_mark(0);
                }
                if (tile == sampled+1) {
                    gap_mark(5);
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gap.ticks[7]) :: "memory");
                }
            }
#endif
#ifdef HUTTER_B200_ATTN_LAYOUTS
            if constexpr (TransposeScores) score_keys_by_queries(tmem+128,s.k[slot],s.q,&s.mma_done);
            else
#endif
                product<false,false>(tmem,0,s.q,s.k[slot],false,&s.mma_done);
        }
        wait(&s.mma_done,0);
#ifdef HUTTER_B200_MATMUL_GAPS
        if constexpr (MatmulGap) if (tile == sampled && threadIdx.x == 0) gap_mark(1);
#endif
        LaneScores scores[strips];
#ifdef HUTTER_B200_ATTN_LAYOUTS
        if constexpr (TransposeScores) exchange_key_major_scores(tmem+128,reinterpret_cast<float*>(&s+1),scores);
        else
#endif
        {
            #pragma unroll
            for (int k = 0; k < strips; k += WideTmem ? 2 : 1) {
                if constexpr (WideTmem) read_two_lane_scores(row_addr+8*k,scores[k],scores[k+1]);
                else read_lane_scores(row_addr+8*k,scores[k]);
            }
            wait_ld();
        }
        if constexpr (VisibleTiles) {
            // All rows can see every K tile before qbase. Only the final one
            // or two tiles intersect the diagonal, including partial query tiles.
            if (tile >= qbase / kv_rows) {
                #pragma unroll
                for (int k = 0; k < strips; ++k) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                            if (tile*kv_rows+8*k+col+j > row0+8*r) scores[k].x[2*r+j] = -INFINITY;
                    }
                }
            }
        }
        float alpha[2], partial[2] = {};
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (BucketSoftmax) {
                static_assert(VisibleTiles && WideTmem && OverlapRescale && !KeyRange::partial);
                // Keep a power-of-two denominator scale until a score crosses it. The
                // largest row weight then stays between 1/256 and 1, even with
                // large common logit offsets or a whole masked tile after tile zero.
                float hi[4];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const auto& a = scores[2*n].x;
                    const auto& b = scores[2*n+1].x;
                    hi[n] = fmaxf(fmaxf(a[2*r],a[2*r+1]),fmaxf(b[2*r],b[2*r+1]));
                }
                float top = fmaxf(fmaxf(hi[0],hi[1]),fmaxf(hi[2],hi[3]));
                top = fmaxf(top,__shfl_xor_sync(0xffffffffu,top,2,4));
                top = fmaxf(top,__shfl_xor_sync(0xffffffffu,top,1,4));
                const float next = fmaxf(maximum[r], 8.f*ceilf(top*(SM_SCALE*log2_e/8.f)));
                const float change = maximum[r]-next;
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(alpha[r]) : "f"(change));
                maximum[r] = next;
            } else {
                float next = maximum[r];
                #pragma unroll
                for (int k = 0; k < strips; ++k) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto& val = scores[k].x[2*r+j];
                        if constexpr (VisibleTiles) val *= SM_SCALE;
                        else val = tile*kv_rows+8*k+col+j <= row0+8*r ? val*SM_SCALE : -INFINITY;
                        next = fmaxf(next,val);
                    }
                }
                next = fmaxf(next,__shfl_xor_sync(0xffffffffu,next,2,4));
                next = fmaxf(next,__shfl_xor_sync(0xffffffffu,next,1,4));
                alpha[r] = maximum[r] == -INFINITY ? 0.f : expf(maximum[r]-next);
                maximum[r] = next;
            }
        }
        auto write_probabilities = [&](int k) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (BucketSoftmax) {
                        const float delta = fmaf(scores[k+i].x[j],SM_SCALE*log2_e,-maximum[j/2]);
                        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(scores[k+i].x[j]) : "f"(delta));
                    } else {
                        const float delta = scores[k+i].x[j]-maximum[j/2];
                        // The intrinsic is approximate and can flush subnormal probabilities to zero.
                        scores[k+i].x[j] = ShortExp ? __expf(delta) : expf(delta);
                    }
                }
                if constexpr (!WideTmem) write_lane_weights<NativePack>(row_addr+4*(k+i),scores[k+i]);
            }
            if constexpr (WideTmem) write_two_lane_weights(row_addr+4*k,scores[k],scores[k+1]);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int j = 2*r;
                partial[r] += (scores[k].x[j] + scores[k].x[j+1]) + (scores[k+1].x[j] + scores[k+1].x[j+1]);
            }
        };
        const bool rescale = tile != first_tile && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f);
#if defined(HUTTER_B200_HANDOFF_REFILL) && defined(HUTTER_B200_MATMUL_GAPS)
        if constexpr (MatmulGap) if (threadIdx.x == 0) {
            gap.ticks[8] += unsigned(rescale);
            gap.ticks[9] = tiles-first_tile-1;
        }
#endif
        if (rescale) {
            #pragma unroll
            for (int k = 0; k < strips; k += 2) {
                LaneScores o[2];
                read_lane_scores(row_addr+64+8*k,o[0]);
                read_lane_scores(row_addr+64+8*(k+1),o[1]);
                // P uses columns 0..31; the old output occupies columns 64..127.
                // Publish this pair of P strips while its output reads are outstanding.
                if constexpr (OverlapRescale) {
                    if (!SlicePV || k == 0) write_probabilities(k);
                }
                wait_ld();
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) o[i].x[j] *= alpha[j/2];
                    write_lane_scores(row_addr+64+8*(k+i),o[i]);
                }
            }
        }
        if constexpr (SlicePV) {
            static_assert(OverlapRescale && kv_rows == 64 && HEAD_DIM == 64);
            if (!rescale) write_probabilities(0);
            // All rows have their new maxima, and every old output column has
            // been rescaled before the first barrier. Later P fragments are
            // disjoint and can be packed while the preceding PV MMA executes.
            #pragma unroll
            for (int k = 0; k < strips; k += 2) {
                if (k != 0) write_probabilities(k);
                asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
                attention_worker_join<Persistent>();
                if (threadIdx.x == 0) {
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    const int key = 8*k;
                    product<true,true,false,16>(tmem+64,tmem+key/2,s.p,s.v[slot]+key*HEAD_DIM,
                                                tile!=0 || key!=0,&s.mma_done);
                }
            }
            if (threadIdx.x == 0)
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                             :: "r"(addr(&s.mma_done)) : "memory");
        } else {
            if (!OverlapRescale || !rescale) {
                #pragma unroll
                for (int k = 0; k < strips; k += 2) write_probabilities(k);
            }
            asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
            attention_worker_join<Persistent>();
            if (threadIdx.x == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#ifdef HUTTER_B200_MATMUL_GAPS
                if constexpr (MatmulGap) if (tile == sampled) gap_mark(2);
#endif
                product<true,true>(tmem+64,tmem,s.p,s.v[slot],tile!=first_tile,&s.mma_done);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = partial[r];
            m += __shfl_xor_sync(0xffffffffu,m,2,4);
            m += __shfl_xor_sync(0xffffffffu,m,1,4);
            sum[r] = sum[r]*alpha[r]+m;
        }
        wait(&s.mma_done,1);
#ifdef HUTTER_B200_MATMUL_GAPS
        if constexpr (MatmulGap) if (tile == sampled && threadIdx.x == 0) gap_mark(3);
#endif
        if (threadIdx.x == 0 && tile+2 < tiles) load_kv(s,maps,head_base,tile+2);
        attention_worker_join<Persistent>();
    }
#ifdef HUTTER_B200_MATMUL_GAPS
    if constexpr (MatmulGap) if (threadIdx.x == 0)
        reinterpret_cast<B200MatmulGap*>(trace)[logical_block] = gap;
#endif
    if constexpr (KeyRange::partial) {
        keys.finish(p, tape, s, bh, qbase, row0-qbase, col, tmem, row_addr, maximum, sum);
        return 0;
    }
#ifdef HUTTER_B200_HEAD_HALF
    // The last PV retired. Its V storage can accept the next output weights
    // while all eight warps normalize and publish the final context.
    if constexpr (Handoff == HeadHandoff::Half || Handoff == HeadHandoff::LocalFirst)
        head_half_weights_resume<Handoff == HeadHandoff::LocalFirst>(
            s,*reinterpret_cast<HeadHalfProjection*>(&s + 1),out_map,bh % HEADS);
#endif
    const float inv[2] = {1.f/sum[0],1.f/sum[1]};
    #pragma unroll
    for (int k = 0; k < strips; ++k) {
        LaneScores out;
        read_lane_scores(row_addr+64+8*k,out);
        wait_ld();
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int qpos = row0+8*r;
            if (qpos < p.seq) {
                auto* dst = p.attn + ((bh / HEADS * p.seq + qpos) * WIDTH + bh % HEADS * HEAD_DIM);
                const auto packed = pack_bf16x2(out.x[2*r]*inv[r],out.x[2*r+1]*inv[r]);
                stcg_u32(dst+8*k+col,packed);
#ifdef HUTTER_B200_HEAD_HANDOFF
                if constexpr (Handoff != HeadHandoff::None)
                    *reinterpret_cast<uint32_t*>(s.q + swizzle_64(qpos-qbase,8*k+col)) = packed;
#endif
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) if (col == 0 && row0+8*r < p.seq) {
        const float lse = BucketSoftmax ? fmaf(maximum[r],ln_2,logf(sum[r])) : maximum[r]+logf(sum[r]);
        stcg_f32(tape.lse+head_base+row0+8*r,lse);
    }
#ifdef HUTTER_B200_GLOBAL_HANDOFF
    if constexpr (Persistent && PublishContext) {
        // Four warps own each 64-row half. Publish that half independently,
        // after every writer has bridged its ordinary stores to the TMA proxy.
        const int half = (warp % 4) / 2;
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (half) asm volatile("bar.sync 3, 128;" ::: "memory");
        else      asm volatile("bar.sync 2, 128;" ::: "memory");
        if (threadIdx.x == unsigned(half * 64)) {
            const int tile = ((bh / HEADS) * p.seq + qbase)/64 + half;
            if constexpr (Trace) {
                unsigned long long stamp;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(stamp) :: "memory");
                trace[5*tile + bh % HEADS] = stamp;
            }
            unsigned prior;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(prior) : "l"(counters + tile) : "memory");
            if constexpr (Claim) if (prior == HEADS-1) atomicOr(&s.tmem,1u << half);
#ifdef HUTTER_B200_GLOBAL_QUEUE
            if constexpr (Queue) if (prior == HEADS-1)
                publish_queue_tile<Trace>(counters,p.batch*p.seq/64,tile,trace);
#endif
        }
    }
#endif
#ifdef HUTTER_B200_HEAD_HALF
    if constexpr (Handoff == HeadHandoff::Half || Handoff == HeadHandoff::LocalFirst)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    attention_worker_join<Persistent>();
#ifdef HUTTER_B200_HEAD_HANDOFF
    if constexpr (Handoff != HeadHandoff::None) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const int rank = bh % HEADS, first = (bh / HEADS)*p.seq + qbase;
        if constexpr (Handoff == HeadHandoff::Bulk || Handoff == HeadHandoff::Lookahead)
            head_project<Handoff == HeadHandoff::Lookahead>(p,s,*reinterpret_cast<HeadProjection*>(&s + 1),
                                                            out_map,rank,first,tmem);
#ifdef HUTTER_B200_HEAD_HALF
        if constexpr (Handoff == HeadHandoff::Half || Handoff == HeadHandoff::LocalFirst)
            head_half_project<Handoff == HeadHandoff::LocalFirst>(p,s,*reinterpret_cast<HeadHalfProjection*>(&s + 1),
                                                                  out_map,rank,first,tmem);
#endif
    }
#endif
    if constexpr (Persistent) {
        if (threadIdx.x == 0) {
            uint64_t* bars[] = {&s.q_ready, s.kv_ready, s.kv_ready+1, &s.mma_done};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(addr(bars[i])) : "memory");
        }
        // All workers must read the winner bits before the next job reuses them.
        const unsigned elected = Claim ? s.tmem : 0u;
        attention_worker_join<true>();
        return elected;
    } else {
        release_tmem<tmem_columns>(tmem);
        return 0;
    }
}

#ifdef HUTTER_B200_HEAD_HANDOFF
template<bool Lookahead>
__global__ __launch_bounds__(256) void b200_four_head_handoff(H100Visit p, H100VisitTape tape,
            const __grid_constant__ Maps maps, const __grid_constant__ CUtensorMap out_map) {
    run_four_lanes_per_row<true,true,true,true,true,false,false,
        Lookahead ? HeadHandoff::Lookahead : HeadHandoff::Bulk>(p,tape,maps,&out_map);
}

#ifdef HUTTER_B200_HEAD_HALF
template<bool LocalFirst>
__global__ __launch_bounds__(256) void b200_four_head_half(H100Visit p, H100VisitTape tape,
            const __grid_constant__ Maps maps, const __grid_constant__ CUtensorMap out_map) {
    run_four_lanes_per_row<true,true,true,true,true,false,false,
        LocalFirst ? HeadHandoff::LocalFirst : HeadHandoff::Half>(p,tape,maps,&out_map);
}
#endif

cudaLaunchConfig_t head_cluster_config(int blocks, cudaStream_t stream, cudaLaunchAttribute& cluster,
                                       size_t scratch_bytes) {
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim = {HEADS,1,1};
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = scratch_bytes;
    config.stream = stream;
    config.attrs = &cluster;
    config.numAttrs = 1;
    return config;
}
#endif

__global__ __launch_bounds__(256) void b200_four_lanes_per_row(H100Visit p, H100VisitTape tape,
                                                              const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<false,false>(p,tape,maps);
}

#ifdef HUTTER_B200_ATTENTION_REDESIGN
template<bool VisibleTiles, bool ShortExp>
__global__ __launch_bounds__(256) void b200_four_lanes_redesign(H100Visit p, H100VisitTape tape,
                                                               const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<VisibleTiles,ShortExp>(p,tape,maps);
}
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
template<bool WideTmem>
__global__ __launch_bounds__(256) void b200_four_lanes_packed(H100Visit p, H100VisitTape tape,
                                                             const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<true,true,true,WideTmem>(p,tape,maps);
}
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
__global__ __launch_bounds__(256) void b200_four_lanes_overlap(H100Visit p, H100VisitTape tape,
                                                              const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<true,true,true,true,true>(p,tape,maps);
}
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
template<bool Trace>
__global__ __launch_bounds__(256) void prefix_causal_attention(H100Visit p, H100VisitTape tape,
        const __grid_constant__ Maps maps, int sequences, B200PrefixPart part, unsigned long long* timestamps) {
    static_assert(b200_prefix::tokens == q_rows);
    // In the native long-query-first grid the selected prefixes are consecutive
    // jobs at the beginning of the final query group.
    const int gap = (p.seq/q_rows-1)*p.batch*HEADS;
    const int id = blockIdx.x, job = part == B200PrefixPart::Prefix ? gap+id :
                                     (id < gap ? id : id+sequences*HEADS);
    b200_prefix::stamp<Trace>(timestamps,0);
    run_four_lanes_per_row<true,true,true,true,true>(p,tape,maps,nullptr,job);
    b200_prefix::stamp<Trace>(timestamps,1);
}
#endif
#ifdef HUTTER_B200_QUEUE_GAP
__global__ __launch_bounds__(256) void b200_reference_attention_timed(H100Visit p, H100VisitTape tape,
                                    const __grid_constant__ Maps maps, unsigned long long* times) {
    unsigned long long start = 0;
    if (threadIdx.x == 0) start = b200_reference_time();
    run_four_lanes_per_row<true,true,true,true,true>(p,tape,maps);
    if (threadIdx.x == 0) {
        times[2 * blockIdx.x] = start;
        times[2 * blockIdx.x + 1] = b200_reference_time();
    }
}
#endif
#ifdef HUTTER_B200_MLP_SLICES
__global__ __launch_bounds__(256) void b200_four_lanes_pv_slices(H100Visit p, H100VisitTape tape,
                                                                const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<true,true,true,true,true,false,true>(p,tape,maps);
}
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
__global__ __launch_bounds__(256) void b200_four_lanes_paired_keys(H100Visit p, H100VisitTape tape,
                                                                   const __grid_constant__ Maps maps) {
    run_four_lanes_per_row<true,true,true,true,true,true>(p,tape,maps);
}
#endif
} // namespace

#ifdef HUTTER_B200_HEAD_HANDOFF
namespace {
using HeadKernel = decltype(&b200_four_head_handoff<false>);

cudaError_t configure_head_kernels(HeadKernel first, HeadKernel second, size_t scratch_bytes) {
    const HeadKernel kernels[]{first,second};
    for (auto kernel : kernels) {
        auto err = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,scratch_bytes);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t launch_head_kernel(HeadKernel kernel, cuuint32_t channels, size_t scratch_bytes,
                               const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    CUtensorMap out_map{};
    if (!p.x || !p.mid || !p.out_w || !p.out_b || p.seq % q_rows || !prepare_maps(p,tape,maps) ||
        encode_head_weight(out_map,p.out_w,channels) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    cudaLaunchAttribute cluster{};
    auto config = head_cluster_config(p.batch * HEADS * (p.seq/q_rows),stream,cluster,scratch_bytes);
    return cudaLaunchKernelEx(&config,kernel,p,tape,maps,out_map);
}

cudaError_t head_kernel_resources(HeadKernel kernel, size_t scratch_bytes,
                                  cudaFuncAttributes* attr, int* max_clusters) {
    auto status = cudaFuncGetAttributes(attr,kernel);
    if (status != cudaSuccess) return status;
    cudaLaunchAttribute cluster{};
    auto config = head_cluster_config(16 * HEADS * (1024/q_rows),nullptr,cluster,scratch_bytes);
    return cudaOccupancyMaxActiveClusters(max_clusters,kernel,&config);
}
} // namespace

cudaError_t configure_b200_head_handoff() {
    return configure_head_kernels(b200_four_head_handoff<false>,b200_four_head_handoff<true>,head_handoff_bytes);
}
cudaError_t launch_b200_head_handoff(const H100Visit& p, const H100VisitTape& tape,
                                     cudaStream_t stream, bool lookahead) {
    return launch_head_kernel(lookahead ? b200_four_head_handoff<true> : b200_four_head_handoff<false>,
                              HEAD_DIM,head_handoff_bytes,p,tape,stream);
}
cudaError_t b200_head_handoff_resources(bool lookahead, cudaFuncAttributes* attr, int* max_clusters) {
    return head_kernel_resources(lookahead ? b200_four_head_handoff<true> : b200_four_head_handoff<false>,
                                 head_handoff_bytes,attr,max_clusters);
}
#ifdef HUTTER_B200_HEAD_HALF
cudaError_t configure_b200_head_half() {
    const auto status = cudaFuncSetAttribute(b200_four_lanes_overlap,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             head_half_bytes);
    if (status != cudaSuccess) return status;
    return configure_head_kernels(b200_four_head_half<false>,b200_four_head_half<true>,head_half_bytes);
}
cudaError_t launch_b200_head_cluster_control(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (p.seq % q_rows || !prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    cudaLaunchAttribute cluster{};
    auto config = head_cluster_config(p.batch * HEADS * (p.seq/q_rows),stream,cluster,head_half_bytes);
    return cudaLaunchKernelEx(&config,b200_four_lanes_overlap,p,tape,maps);
}
cudaError_t launch_b200_head_half(const H100Visit& p, const H100VisitTape& tape,
                                  cudaStream_t stream, bool local_first) {
    return launch_head_kernel(local_first ? b200_four_head_half<true> : b200_four_head_half<false>,
                              head_half_cols,head_half_bytes,p,tape,stream);
}
cudaError_t b200_head_half_resources(bool local_first, cudaFuncAttributes* attr, int* max_clusters) {
    return head_kernel_resources(local_first ? b200_four_head_half<true> : b200_four_head_half<false>,
                                 head_half_bytes,attr,max_clusters);
}
#endif
#endif

cudaError_t configure_b200_attention_lanes() {
    const decltype(&b200_four_lanes_per_row) kernels[] = {b200_four_lanes_per_row,
#ifdef HUTTER_B200_ATTENTION_REDESIGN
        b200_four_lanes_redesign<true,false>, b200_four_lanes_redesign<false,true>, b200_four_lanes_redesign<true,true>,
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
        b200_four_lanes_packed<false>, b200_four_lanes_packed<true>,
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
        b200_four_lanes_overlap,
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
        b200_four_lanes_paired_keys,
#endif
    };
    for (auto kernel : kernels) {
        const auto err = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_attention_lanes(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    b200_four_lanes_per_row<<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

#ifdef HUTTER_B200_QUEUE_GAP
cudaError_t configure_b200_gap_reference() {
    const auto rc = cudaFuncSetAttribute(b200_reference_attention_timed,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
    return rc == cudaSuccess ? configure_b200_gap_reference_projection() : rc;
}

cudaError_t b200_gap_reference_attention(const H100Visit& p, const H100VisitTape& tape,
                                         unsigned long long* times, cudaStream_t stream) {
    Maps maps{};
    if (!times || !prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1)/q_rows);
    b200_reference_attention_timed<<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps,times);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_ATTENTION_REDESIGN
cudaError_t launch_b200_attention_lanes(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                        bool visible_tiles, bool short_exp) {
    if (!visible_tiles && !short_exp) return launch_b200_attention_lanes(p,tape,stream);
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    if (!short_exp) b200_four_lanes_redesign<true,false><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    else if (!visible_tiles) b200_four_lanes_redesign<false,true><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    else b200_four_lanes_redesign<true,true><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_ATTENTION_HEADROOM
cudaError_t launch_b200_attention_headroom(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                                           bool wide_tmem) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    if (wide_tmem) b200_four_lanes_packed<true><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    else b200_four_lanes_packed<false><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_MLP_SLICES
cudaError_t configure_b200_attention_pv_slices() {
    return cudaFuncSetAttribute(b200_four_lanes_pv_slices,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
}
cudaError_t launch_b200_attention_pv_slices(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    b200_four_lanes_pv_slices<<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_OVERLAP_WORK
#ifdef HUTTER_B200_PREFIX_VISITS
cudaError_t configure_b200_prefix_attention() {
    auto rc = b200_prefix::configure(prefix_causal_attention<false>,shared_bytes<true>,false);
    return rc == cudaSuccess ? b200_prefix::configure(prefix_causal_attention<true>,shared_bytes<true>,false) : rc;
}
cudaError_t launch_b200_prefix_attention(const H100Visit& p, const H100VisitTape& tape, int sequences,
                                        B200PrefixPart part, cudaStream_t stream, unsigned long long* timestamps) {
    Maps maps{};
    if (!b200_prefix::valid(p,sequences) || !prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = b200_prefix::count(p.batch*HEADS*(p.seq/q_rows),sequences*HEADS,part);
    if (timestamps) prefix_causal_attention<true><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps,sequences,part,timestamps);
    else prefix_causal_attention<false><<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps,sequences,part,nullptr);
    return cudaGetLastError();
}
#endif

cudaError_t launch_b200_attention_overlap(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    b200_four_lanes_overlap<<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t b200_attention_overlap_resources(bool overlap, cudaFuncAttributes* attr, int* blocks_per_sm) {
    const auto kernel = overlap ? b200_four_lanes_overlap : b200_four_lanes_packed<true>;
    const auto status = cudaFuncGetAttributes(attr,kernel);
    return status == cudaSuccess
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm,kernel,256,shared_bytes<true>) : status;
}
#endif

#ifdef HUTTER_B200_PAIRED_KEYS
cudaError_t launch_b200_attention_paired_keys(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq+q_rows-1)/q_rows);
    b200_four_lanes_paired_keys<<<grid,256,shared_bytes<true>,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t b200_attention_paired_keys_resources(cudaFuncAttributes* attr, int* blocks_per_sm) {
    const auto status = cudaFuncGetAttributes(attr,b200_four_lanes_paired_keys);
    return status == cudaSuccess
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm,b200_four_lanes_paired_keys,256,shared_bytes<true>) : status;
}
#endif

#ifdef HUTTER_B200_GLOBAL_HANDOFF
#include "b200_global_handoff.cuh"
#include "b200_global_all_workers.cuh"
#ifdef HUTTER_B200_LAST_HEAD
#include "b200_last_head.cuh"
#endif
#ifdef HUTTER_B200_GLOBAL_QUEUE
#include "b200_global_queue.cuh"
#ifdef HUTTER_B200_COMPACT_QUEUE
#include "b200_compact_queue.cuh"
#endif
#endif
#endif

#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_attention.cuh"
#endif

#ifdef HUTTER_B200_HANDOFF_REFILL
#include "b200_handoff_attention.cuh"
namespace {
template<bool Probe, bool TransposeScores = false, bool ReserveScoreLayout = TransposeScores>
__global__ __launch_bounds__(256) void b200_bucket_attention(H100Visit p, H100VisitTape tape,
                                      const __grid_constant__ Maps maps, B200MatmulGap* records) {
    run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,
                           false,false,false,false,true,Probe,FullKeyRange,true,TransposeScores,ReserveScoreLayout>(
        p,tape,maps,nullptr,blockIdx.x,0,nullptr,reinterpret_cast<unsigned long long*>(records));
}
}
#ifdef HUTTER_B200_ATTN_LAYOUTS
cudaError_t configure_b200_attention_layout_test() {
    for (const auto kernel : {b200_bucket_attention<false,true>,b200_bucket_attention<true,true>,
                              b200_bucket_attention<false,false,true>}) {
        const auto status = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,score_layout_bytes);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
cudaError_t launch_b200_attention_layout_control(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch*HEADS*((p.seq+q_rows-1)/q_rows);
    b200_bucket_attention<false,false,true><<<blocks,256,score_layout_bytes,stream>>>(p,tape,maps,nullptr);
    return cudaGetLastError();
}
cudaError_t launch_b200_attention_layout_test(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                             B200MatmulGap* records) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch*HEADS*((p.seq+q_rows-1)/q_rows);
    if (records) b200_bucket_attention<true,true><<<blocks,256,score_layout_bytes,stream>>>(p,tape,maps,records);
    else b200_bucket_attention<false,true><<<blocks,256,score_layout_bytes,stream>>>(p,tape,maps,records);
    return cudaGetLastError();
}
#endif
cudaError_t configure_b200_handoff_attention() {
    for (const auto k : {b200_bucket_attention<false>,b200_bucket_attention<true>}) {
        const auto status = cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
cudaError_t launch_b200_handoff_attention(const H100Visit& p,const H100VisitTape& tape,cudaStream_t stream,
                                          B200MatmulGap* records) {
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch*HEADS*((p.seq+q_rows-1)/q_rows);
    if (records) b200_bucket_attention<true><<<blocks,256,shared_bytes<true>,stream>>>(p,tape,maps,records);
    else b200_bucket_attention<false><<<blocks,256,shared_bytes<true>,stream>>>(p,tape,maps,records);
    return cudaGetLastError();
}
cudaError_t b200_handoff_attention_resources(cudaFuncAttributes* attr,int* blocks_per_sm) {
    const auto status = cudaFuncGetAttributes(attr,b200_bucket_attention<false>);
    return status == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,b200_bucket_attention<false>,256,shared_bytes<true>) : status;
}
#endif
