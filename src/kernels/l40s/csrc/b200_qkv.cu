#include "b200_qkv.cuh"
#include "gemm_stages.cuh"

namespace {
using namespace hutter_l40s;
using Bf = __nv_bfloat16;

constexpr int tile_rows = 128, tile_cols = 128, k_panel = 64;
constexpr int panels = 3 * WIDTH / tile_cols;
constexpr int tmem_cols = 2 * tile_cols;
static_assert(WIDTH == 256 && HEAD_DIM == 64);
static_assert(tile_rows == b200_qkv_phase::rows_per_block && panels == b200_qkv_phase::panels);

using Weight = Bf[WIDTH / k_panel][tile_cols][k_panel];
struct alignas(1024) Shared {
    Bf x[WIDTH / k_panel][tile_rows][k_panel];
    Weight first_weight;
    union {
        Bf normalized[tile_rows * WIDTH];
        Weight second_weight;
    };
    uint64_t weight_ready[2], mma_done[2];
    uint32_t tmem;
    // Uses the existing trailing alignment padding. Only the phase probe accesses it.
    unsigned long long phase_cycles[b200_qkv_phase::record_size];
    unsigned long long epi[b200_qkv_epi::panels][b200_qkv_epi::record_size];
};
static_assert(sizeof(Shared) == sizeof(Weight) * 3 + 1024);
constexpr int shared_bytes = sizeof(Shared) + alignof(Shared) - 1;

__device__ __forceinline__ void init_bar(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void wait_bar(uint64_t* bar, int phase) {
    asm volatile("{ .reg .pred ready; again: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;"
                 " @!ready bra.uni again; } tcgen05.fence::after_thread_sync;"
                 :: "r"(smem_u32(bar)), "r"(phase) : "memory");
}

__device__ __forceinline__ Weight& weights(Shared& s, int panel) {
    return (panel & 1) ? s.second_weight : s.first_weight;
}

__device__ __forceinline__ void fetch(Shared& s, const CUtensorMap* map, int panel) {
    const uint32_t bar = smem_u32(&s.weight_ready[panel & 1]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(unsigned(sizeof(Weight))) : "memory");
    auto& w = weights(s, panel);
    #pragma unroll
    for (int part = 0; part < WIDTH / k_panel; ++part)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1, {%2, %3}], [%4];"
                     :: "r"(smem_u32(&w[part][0][0])), "l"(map), "r"(part * k_panel),
                        "r"(panel * tile_cols), "r"(bar) : "memory");
}

// SM100 K-major descriptor with a 128-byte swizzle and 1024-byte-aligned panel.
__device__ __forceinline__ uint64_t descriptor(const Bf* p) {
    return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) | (smem_u32(p) >> 4);
}

__device__ __forceinline__ void project(Shared& s, uint32_t tmem, int panel) {
    const int slot = panel & 1;
    wait_bar(&s.weight_ready[slot], (panel / 2) & 1);
    auto& w = weights(s, panel);
    constexpr unsigned idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((tile_cols / 8) << 17) | ((tile_rows / 16) << 24);
    #pragma unroll
    for (int part = 0; part < WIDTH / k_panel; ++part) {
        #pragma unroll
        for (int k = 0; k < k_panel; k += 16) {
            const unsigned accumulate = part != 0 || k != 0;
            asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                         :: "r"(tmem + slot * tile_cols), "l"(descriptor(&s.x[part][0][k])),
                            "l"(descriptor(&w[part][0][k])), "r"(idesc), "r"(accumulate), "r"(0u) : "memory");
        }
    }
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(smem_u32(&s.mma_done[slot])) : "memory");
}

__device__ __forceinline__ void read16(uint32_t ptr, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                   "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(ptr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template<bool Rotate>
__device__ __forceinline__ void write_panel(const H100Visit& p, uint32_t tmem, int first, int panel) {
    const int r = threadIdx.x % tile_rows;
    const int row = first + r;
    const int batch = row / p.seq, pos = row % p.seq;
    const int first_col = panel * tile_cols, kind = first_col / WIDTH;
    const uint32_t row_addr = tmem + (panel & 1) * tile_cols + ((r & ~31) << 16);
    Bf* dst = kind == 0 ? p.q : (kind == 1 ? p.k : p.v);
    #pragma unroll
    for (int offset = 0; offset < tile_cols; offset += 32) {
        const int col = offset + (threadIdx.x / tile_rows) * 16;
        const int head = ((first_col + col) % WIDTH) / HEAD_DIM, dim = col % HEAD_DIM;
        float v[16];
        read16(row_addr + col, v);
        if (row < p.batch * p.seq) {
            auto* target = dst + ((batch * HEADS + head) * p.seq + pos) * HEAD_DIM + dim;
            #pragma unroll
            for (int chunk = 0; chunk < 16; chunk += 8) {
                uint32_t packed[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = chunk + 2 * j;
                    const float2 b = load_readonly_f32_pair(p.qkv_b + first_col + col + c);
                    packed[j] = pack_bf16x2(v[c] + round_bf16_to_f32(b.x),
                                            v[c+1] + round_bf16_to_f32(b.y));
                    if constexpr (Rotate) {
                        const int trig = pos * (HEAD_DIM / 2) + (dim + c) / 2;
                        packed[j] = rotate_bf16_pair<false>(packed[j], __ldg(p.rope_cos + trig),
                                                            __ldg(p.rope_sin + trig));
                    }
                }
                stcg_u4(target + chunk, make_uint4(packed[0], packed[1], packed[2], packed[3]));
            }
        }
    }
}

struct RopeCache {
    // Each lane owns two rows and the same two frequency pairs in each
    // 16-channel group, across every Q and K head in this block.
    uint2 pairs[HEAD_DIM / 16][2];
};

template<int FixedSeq = 0>
__device__ __forceinline__ void load_rope_cache(const H100Visit& p, int first, RopeCache& cache) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_row = first + (warp % 4) * 32 + (warp / 4) * 16 + lane / 4;
    const int group_lane = lane % 4;
    // store_mma_bf16_sector exchanges words before calling its transform.
    const int frequency = (group_lane & 2) + 4 * (group_lane & 1);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = first_row + 8 * h;
        if (row >= p.batch * p.seq) continue;
        const int seq = FixedSeq ? FixedSeq : p.seq;
        const int base = (row % seq) * (HEAD_DIM / 2) + frequency;
        #pragma unroll
        for (int group = 0; group < HEAD_DIM / 16; ++group) {
            const float2 cs = load_readonly_f32_pair(p.rope_cos + base + 8 * group);
            const float2 sn = load_readonly_f32_pair(p.rope_sin + base + 8 * group);
            cache.pairs[group][h] = make_uint2(pack_bf16x2(cs.x, sn.x), pack_bf16x2(cs.y, sn.y));
        }
    }
}

__device__ __forceinline__ uint32_t rotate_cached_pair(uint32_t pair, uint32_t coefficient) {
    const float e = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair)));
    const float o = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(pair >> 16)));
    const float cs = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coefficient)));
    const float sn = bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coefficient >> 16)));
    return pack_bf16x2(round_bf16_to_f32(e * cs) - round_bf16_to_f32(o * sn),
                       round_bf16_to_f32(e * sn) + round_bf16_to_f32(o * cs));
}

// The probe stages four normal 8-byte-per-lane stores for one chunk so
// preparation and store issue can be clocked separately. Other chunks retain
// their interleaved compute/store schedule. No global store drain is inserted.
__device__ __forceinline__ unsigned long long ep_clock() {
    unsigned long long tick;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tick) :: "memory");
    return tick;
}

template<bool Rotate>
__device__ __forceinline__ void probe_chunk(const H100Visit& p, uint32_t tile, int offset, int first_row,
                                            int first_col, Bf* dst, const RopeCache& cache,
                                            unsigned long long* record) {
    const int lane = threadIdx.x % 32, quad = lane % 4;
    float v[16];
    const auto t1 = ep_clock();
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                   "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(tile + offset) : "memory");
    const auto t2 = ep_clock();
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    const auto t3 = ep_clock();
    uint2 words[4];
    Bf* destination[4];
    const int subcol = (quad & 2) * 2 + (quad & 1) * 8;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int col = first_col + offset + c * 16, pair = col + 2 * quad;
        const float2 bl = load_readonly_f32_pair(p.qkv_b + pair);
        const float2 bh = load_readonly_f32_pair(p.qkv_b + pair + 8);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = first_row + 8*h, reg = c*8 + 2*h, entry = c*2 + h;
            const uint32_t lo = pack_bf16x2(v[reg] + round_bf16_to_f32(bl.x), v[reg+1] + round_bf16_to_f32(bl.y));
            const uint32_t hi = pack_bf16x2(v[reg+4] + round_bf16_to_f32(bh.x), v[reg+5] + round_bf16_to_f32(bh.y));
            const bool odd = quad & 1;
            const uint32_t peer = __shfl_xor_sync(0xfu << (lane & 28), odd ? lo : hi, 1, 4);
            uint2 value = make_uint2(odd ? peer : lo, odd ? hi : peer);
            if constexpr (Rotate) {
                const uint2 k = cache.pairs[(offset / 16 + c) % (HEAD_DIM / 16)][h];
                value = make_uint2(rotate_cached_pair(value.x,k.x),rotate_cached_pair(value.y,k.y));
            }
            words[entry] = value;
            destination[entry] = dst + (((row/p.seq)*HEADS + (col%WIDTH)/HEAD_DIM)*p.seq + row%p.seq)*HEAD_DIM
                                   + col%HEAD_DIM + subcol;
        }
    }
    // Make the sample clock depend on the completed words. Include this
    // small checksum in preparation. Stores are allowed to complete later.
    uint32_t token = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) token ^= words[j].x ^ words[j].y;
    unsigned long long t4;
    asm volatile("{ .reg .pred valid; setp.ne.u32 valid, %1, 0xf21a3b81; mov.u64 %0, 0;"
                 " @valid mov.u64 %0, %%clock64; }" : "=l"(t4) : "r"(token) : "memory");
    if (!t4) t4 = ep_clock();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};"
                     :: "l"(destination[j]), "r"(words[j].x), "r"(words[j].y) : "memory");
    }
    const auto t5 = ep_clock();
    if (lane == 0) {
        record[1] = t1; record[2] = t2; record[3] = t3; record[4] = t4; record[5] = t5;
    }
}

template<bool Rotate, bool CachedRope = false, bool SampleWarp = false, int FixedSeq = 0, bool TraceRead = false,
         bool ReleaseQ = false>
__device__ __forceinline__ void write_panel_coalesced(const H100Visit& p, uint32_t tmem,
                                                      int first, int panel, const RopeCache& cache,
                                                      unsigned long long* record = nullptr,
                                                      int first_head_row = 0) {
    // Each warp owns 16 TMEM rows. An x4 load returns four consecutive
    // eight-column fragments. Within each fragment, four lanes cover a row:
    // r0:r1 hold its adjacent channel pair, r2:r3 the pair eight rows below.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tmem_row = (warp % 4) * 32 + (warp / 4) * 16;
    const int first_row = first + tmem_row + lane / 4;
    const int first_col = panel * tile_cols;
    const uint32_t tile = tmem + (panel & 1) * tile_cols + (tmem_row << 16);
    Bf* dst = first_col < WIDTH ? p.q : (first_col < 2 * WIDTH ? p.k : p.v);
    auto write_chunk = [&](int offset) {
        if constexpr (SampleWarp) {
            if (offset == int((blockIdx.x / 8) % 4) * 32) {
                probe_chunk<Rotate>(p, tile, offset, first_row, first_col, dst, cache, record);
                return;
            }
        }
        float v[16];
        asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                     : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                       "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                       "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(tile + offset) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if constexpr (TraceRead) {
            if (offset == tile_cols - 32 && lane == 0) record[warp] = ep_clock();
        }
        if constexpr (ReleaseQ) {
            if (offset == tile_cols - 32) {
                // All four TMEM fragments have reached registers. The eight
                // worker warps signal the issuer and continue with their stores.
                asm volatile("tcgen05.fence::before_thread_sync; bar.arrive 2, 288;" ::: "memory");
            }
        }
        #pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int col = first_col + offset + chunk * 16;
            const int pair_col = col + 2 * (lane % 4);
            const float2 lo_bias = load_readonly_f32_pair(p.qkv_b + pair_col);
            const float2 hi_bias = load_readonly_f32_pair(p.qkv_b + pair_col + 8);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = first_row + 8 * h;
                if (row >= p.batch * p.seq) continue;
                const int reg = chunk * 8 + 2 * h;
                const uint32_t lo = pack_bf16x2(v[reg] + round_bf16_to_f32(lo_bias.x),
                                                v[reg+1] + round_bf16_to_f32(lo_bias.y));
                const uint32_t hi = pack_bf16x2(v[reg+4] + round_bf16_to_f32(hi_bias.x),
                                                v[reg+5] + round_bf16_to_f32(hi_bias.y));
                const int head = col % WIDTH / HEAD_DIM, dim = col % HEAD_DIM;
                int target_row;
                if constexpr (FixedSeq) {
                    target_row = first_head_row + tmem_row + lane / 4 + 8 * h + head * FixedSeq;
                } else {
                    target_row = ((row / p.seq) * HEADS + head) * p.seq + row % p.seq;
                }
                auto* target = dst + target_row * HEAD_DIM + dim;
                if constexpr (Rotate && CachedRope) {
                    const uint2 coeff = cache.pairs[((offset / 16) + chunk) % (HEAD_DIM / 16)][h];
                    store_mma_bf16_sector(target, lane % 4, lo, hi, [&](uint2 words, int) {
                        return make_uint2(rotate_cached_pair(words.x, coeff.x),
                                          rotate_cached_pair(words.y, coeff.y));
                    });
                } else if constexpr (Rotate) {
                    const int trig = (row % p.seq) * (HEAD_DIM / 2) + dim / 2;
                    store_mma_rope_sector<false>(target, lane % 4, lo, hi, p.rope_cos + trig, p.rope_sin + trig);
                } else {
                    store_mma_bf16_sector(target, lane % 4, lo, hi);
                }
            }
        }
    };
    if constexpr (Rotate && CachedRope) {
        // Constant indices let the compiler keep the 16 coefficient words in registers.
        #pragma unroll
        for (int offset = 0; offset < tile_cols; offset += 32) write_chunk(offset);
    } else {
        for (int offset = 0; offset < tile_cols; offset += 32) write_chunk(offset);
    }
}

__device__ __forceinline__ void stamp(Shared& s, int index) {
    unsigned long long cycle;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(cycle) :: "memory");
    s.phase_cycles[index] = cycle;
}

template<bool Overlap, bool Coalesced = false, bool Phases = false, bool CachedRope = false, bool Epi = false>
__global__ __launch_bounds__(256) void b200_qkv_projection(
        H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap map,
        unsigned long long* timestamps) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    auto& s = *reinterpret_cast<Shared*>((reinterpret_cast<uintptr_t>(dynamic) + 1023) & ~uintptr_t(1023));
    if (threadIdx.x == 0) {
        if constexpr (Phases) stamp(s, 0);
        init_bar(&s.weight_ready[0]); init_bar(&s.weight_ready[1]);
        init_bar(&s.mma_done[0]); init_bar(&s.mma_done[1]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fetch(s, &map, 0);
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(smem_u32(&s.tmem)), "n"(tmem_cols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    const int first = blockIdx.x * tile_rows;
    stage_layernorm_fwd<true,true,true,false,tile_rows,8>(p.x, p.ln1_w, p.ln1_b, tape.ln1,
        tape.mean1, tape.rstd1, p.batch * p.seq, true, first, s.normalized);
    __syncthreads();
    if constexpr (Phases) if (threadIdx.x == 0) stamp(s, 1);
    RopeCache rope;
    if constexpr (CachedRope) load_rope_cache(p, first, rope);
    for (int i = threadIdx.x; i < tile_rows * WIDTH / 8; i += 256) {
        const int row = i / (WIDTH / 8), col = (i % (WIDTH / 8)) * 8;
        *reinterpret_cast<uint4*>(&s.x[col / k_panel][row][swizzle_64(row, col % k_panel) & 63]) =
            *reinterpret_cast<const uint4*>(s.normalized + swizzle_256(row, col));
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint32_t tmem = s.tmem;
    if (threadIdx.x == 0) {
        if constexpr (Phases) stamp(s, 2);
        fetch(s, &map, 1);
        project(s, tmem, 0);
        if constexpr (Phases) stamp(s, 3);
    }
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        wait_bar(&s.mma_done[panel & 1], (panel / 2) & 1);
        const int phase = b200_qkv_phase::panel_begin + panel * b200_qkv_phase::panel_stride;
        if (threadIdx.x == 0) {
            if constexpr (Phases) stamp(s, phase);
            // MMA completion releases its weight slot independently of the TMEM reader.
            if (panel + 2 < panels) fetch(s, &map, panel + 2);
            if constexpr (Overlap) {
                if (panel + 1 < panels) project(s, tmem, panel + 1);
            }
            if constexpr (Phases) stamp(s, phase + 1);
        }
        if constexpr (Epi) {
            const bool sample = threadIdx.x / 32 == blockIdx.x % 8;
            auto* rec = s.epi[panel];
            if (sample) {
                const auto begin = ep_clock();
                if (threadIdx.x % 32 == 0) rec[0] = begin;
                if (panel * tile_cols < 2 * WIDTH) write_panel_coalesced<true,true,true>(p,tmem,first,panel,rope,rec);
                else write_panel_coalesced<false,true,true>(p,tmem,first,panel,rope,rec);
                const auto done = ep_clock();
                if (threadIdx.x % 32 == 0) rec[6] = done;
            } else {
                if (panel * tile_cols < 2 * WIDTH) write_panel_coalesced<true,true>(p,tmem,first,panel,rope);
                else write_panel_coalesced<false>(p,tmem,first,panel,rope);
            }
        } else if constexpr (Coalesced) {
            if (panel * tile_cols < 2 * WIDTH) write_panel_coalesced<true,CachedRope>(p, tmem, first, panel, rope);
            else write_panel_coalesced<false>(p, tmem, first, panel, rope);
        } else {
            if (panel * tile_cols < 2 * WIDTH) write_panel<true>(p, tmem, first, panel);
            else write_panel<false>(p, tmem, first, panel);
        }
        // All warps have consumed this TMEM slot before a later MMA reuses it.
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        if constexpr (Epi) {
            if (threadIdx.x == (blockIdx.x % 8) * 32) {
                const auto end = ep_clock(), a = ep_clock(), b = ep_clock();
                s.epi[panel][7] = end; s.epi[panel][8] = a; s.epi[panel][9] = b;
            }
        }
        if constexpr (Phases) if (threadIdx.x == 0) stamp(s, phase + 2);
        if constexpr (!Overlap) {
            if (threadIdx.x == 0 && panel + 1 < panels) project(s, tmem, panel + 1);
        }
    }
    if constexpr (Epi) {
        // Publish the last post-barrier sample before copying it out. This
        // extra synchronization is outside every reported interval.
        __syncthreads();
        constexpr int n = panels * b200_qkv_epi::record_size;
        if (threadIdx.x < n)
            timestamps[blockIdx.x * n + threadIdx.x] =
                s.epi[threadIdx.x / b200_qkv_epi::record_size][threadIdx.x % b200_qkv_epi::record_size];
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(tmem_cols) : "memory");
        if constexpr (Phases) {
            // The last existing CTA barrier publishes stamps [0, record_size-2).
            // Lane zero owns the remaining two. No synchronization is added.
            constexpr int end = b200_qkv_phase::after_dealloc;
            auto* out = timestamps + blockIdx.x * b200_qkv_phase::record_size;
            if (threadIdx.x == 0) {
                stamp(s, end);
                out[end-1] = s.phase_cycles[end-1];
                out[end] = s.phase_cycles[end];
            }
            if (threadIdx.x < end-1) out[threadIdx.x] = s.phase_cycles[threadIdx.x];
        }
    }
}
} // namespace

cudaError_t configure_b200_qkv() {
    auto rc = cudaFuncSetAttribute(b200_qkv_projection<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   shared_bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncSetAttribute(b200_qkv_projection<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncSetAttribute(b200_qkv_projection<true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncSetAttribute(b200_qkv_projection<true,true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncSetAttribute(b200_qkv_projection<true,true,false,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncSetAttribute(b200_qkv_projection<true,true,true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(b200_qkv_projection<true,true,false,true,true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                shared_bytes);
}

template<bool CachedRope = false, bool Epi = false>
static cudaError_t launch_projection(const H100Visit& p, const H100VisitTape& tape,
                                     bool overlap, bool coalesced, cudaStream_t stream,
                                     unsigned long long* timestamps = nullptr) {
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
    const int blocks = (p.batch * p.seq + tile_rows - 1) / tile_rows;
    if constexpr (Epi) {
        b200_qkv_projection<true,true,false,true,true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, timestamps);
    } else if constexpr (CachedRope) {
        if (timestamps) b200_qkv_projection<true,true,true,true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, timestamps);
        else b200_qkv_projection<true,true,false,true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, nullptr);
    } else if (timestamps) b200_qkv_projection<true,true,true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, timestamps);
    else if (coalesced) b200_qkv_projection<true,true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, nullptr);
    else if (overlap) b200_qkv_projection<true><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, nullptr);
    else b200_qkv_projection<false><<<blocks, 256, shared_bytes, stream>>>(p, tape, map, nullptr);
    return cudaGetLastError();
}

cudaError_t launch_b200_qkv(const H100Visit& p, const H100VisitTape& tape, bool overlap, cudaStream_t stream) {
    if (overlap) return launch_projection<true>(p, tape, true, true, stream);
    return launch_projection(p, tape, false, false, stream);
}

cudaError_t launch_b200_qkv_uncached_rope(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_projection(p, tape, true, true, stream);
}

cudaError_t launch_b200_qkv_row_owned_overlap(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_projection(p, tape, true, false, stream);
}

cudaError_t launch_b200_qkv_phases(const H100Visit& p, const H100VisitTape& tape,
                                   unsigned long long* timestamps, cudaStream_t stream) {
    if (!timestamps) return cudaErrorInvalidValue;
    return launch_projection(p, tape, true, true, stream, timestamps);
}

cudaError_t launch_b200_qkv_cached_rope_phases(const H100Visit& p, const H100VisitTape& tape,
                                               unsigned long long* timestamps, cudaStream_t stream) {
    if (!timestamps) return cudaErrorInvalidValue;
    return launch_projection<true>(p, tape, true, true, stream, timestamps);
}

cudaError_t launch_b200_qkv_epilogue_probe(const H100Visit& p, const H100VisitTape& tape,
                                            unsigned long long* samples, cudaStream_t stream) {
    if (!samples || (p.batch * p.seq) % tile_rows) return cudaErrorInvalidValue;
    return launch_projection<true,true>(p, tape, true, true, stream, samples);
}

#ifdef HUTTER_B200_QKV_PAIR
#include "b200_qkv_pair.cu"
#endif

#ifdef HUTTER_B200_QKV_RESIDENCY
#include "b200_qkv_resident.cu"
#endif
