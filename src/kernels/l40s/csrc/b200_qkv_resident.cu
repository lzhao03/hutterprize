// Included by b200_qkv.cu. Both occupancy settings launch this same kernel:
// two independent CTAs own alternate 128-channel panels of a token tile.
namespace {
constexpr int resident_parts = WIDTH / k_panel;
constexpr int resident_panels = panels / 2;
namespace qi = b200_qkv_issue;
using IssueTick = unsigned long long;
struct IssueTrace {
    // Each watched completion has its own generation, so a late poll cannot
    // accidentally read a previous or following use of the recycled slots.
    uint64_t first_weights[3], final_products[3];
    IssueTick ticks[qi::words];
};
__device__ __forceinline__ IssueTick issue_ns() {
    IssueTick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
// Lower and upper bracket the first observed completion. A zero lower bound
// means the barrier was already complete on the observer's first query.
__device__ __forceinline__ void watch_panel_events(IssueTrace& trace) {
    const int event = threadIdx.x - 256;
    if (event < 6) {
        const int visit = event >> 1;
        const auto* bar = event & 1 ? &trace.final_products[visit] : &trace.first_weights[visit];
        IssueTick lower = 0, upper;
        unsigned ready;
        do {
            const IssueTick before = ep_clock();
            asm volatile("{ .reg .pred p; .reg .u64 stamp; mbarrier.test_wait.parity.shared::cta.b64 p, [%2], 0;"
                         " mov.u64 stamp, 0; @p mov.u64 stamp, %%clock64;"
                         " mov.u64 %0, stamp; selp.b32 %1, 1, 0, p; }"
                         : "=l"(upper), "=r"(ready) : "r"(smem_u32(bar)) : "memory");
            if (!ready) lower = before;
        } while (!ready);
        auto* record = trace.ticks + qi::HeaderWords + visit * qi::PanelWords;
        const int index = event & 1 ? qi::MmaLower : qi::WeightLower;
        record[index] = lower;
        record[index+1] = upper;
    }
}
static_assert(resident_parts == 4 && resident_panels == 3);

struct alignas(1024) ResidentShared {
    Bf x[resident_parts][tile_rows][k_panel];
    Bf weight[2][tile_cols][k_panel];
    uint64_t ready[2];
    uint64_t consumed[2][resident_parts];
    uint32_t tmem;
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    uint64_t peer_rows_ready;
#endif
};
constexpr int compact_smem = sizeof(ResidentShared) + alignof(ResidentShared) - 1;
constexpr int padded_smem = 210 * 1024;
static_assert(compact_smem < 110 * 1024);

template<int Probe = 0>
__device__ __forceinline__ uint64_t* weight_bar(ResidentShared& s, int ticket, IssueTrace* trace) {
    if constexpr (Probe == 1)
        if (ticket % resident_parts == 0) return &trace->first_weights[ticket / resident_parts];
    return &s.ready[ticket & 1];
}
template<int Probe = 0>
__device__ __forceinline__ uint64_t* product_bar(ResidentShared& s, int visit, int part, IssueTrace* trace) {
    if constexpr (Probe == 1)
        if (part == resident_parts - 1) return &trace->final_products[visit];
    return &s.consumed[visit & 1][part];
}
template<int Probe = 0>
__device__ __forceinline__ void resident_fetch(ResidentShared& s, const CUtensorMap* map,
                                               int split, int ticket, IssueTrace* trace = nullptr) {
    const int slot = ticket % 2, part = ticket % resident_parts;
    const int panel = 2 * (ticket / resident_parts) + split;
    const unsigned ready = smem_u32(weight_bar<Probe>(s, ticket, trace));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(ready), "r"(unsigned(sizeof(s.weight[0]))) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(s.weight[slot])), "l"(map), "r"(part * k_panel),
                    "r"(panel * tile_cols), "r"(ready) : "memory");
}

template<int Probe = 0, bool StampIssue = false>
__device__ __forceinline__ void resident_project(ResidentShared& s, const CUtensorMap* map,
                                                 uint32_t tmem, int split, int visit, IssueTrace* trace = nullptr,
                                                 IssueTick* issue_stamp = nullptr) {
    constexpr unsigned idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((tile_cols / 8) << 17) | ((tile_rows / 16) << 24);
    const unsigned accum = tmem + (visit & 1) * tile_cols;
    IssueTick* rec = nullptr;
    if constexpr (Probe) rec = trace->ticks + qi::HeaderWords + visit * qi::PanelWords;
    #pragma unroll
    for (int part = 0; part < resident_parts; ++part) {
        const int ticket = visit * resident_parts + part, slot = part & 1;
        if constexpr (Probe) if (part == 0) rec[qi::WeightEnter] = ep_clock();
        int phase = (ticket / 2) & 1;
        if constexpr (Probe == 1) {
            if (part == 0) phase = 0;
            if (part == 2) phase = visit & 1;
        }
        wait_bar(weight_bar<Probe>(s, ticket, trace), phase);
        if constexpr (Probe) if (part == 0) rec[qi::WeightSeen] = ep_clock();
        #pragma unroll
        for (int k = 0; k < k_panel; k += 16) {
            if constexpr (Probe || StampIssue) {
                if (part == 0 && k == 0) {
                    IssueTick before, after;
                    // Keep both clock instructions inside the same volatile
                    // block: descriptor construction is outside this bracket.
                    asm volatile("{ .reg .pred acc; .reg .u64 t0,t1; setp.ne.u32 acc, %5, 0;"
                                 " mov.u64 t0, %%clock64;"
                                 " tcgen05.mma.cta_group::1.kind::f16 [%2], %3, %4, %6, {%7,%7,%7,%7}, acc;"
                                 " mov.u64 t1, %%clock64; mov.u64 %0,t0; mov.u64 %1,t1; }"
                                 : "=l"(before), "=l"(after)
                                 : "r"(accum), "l"(descriptor(&s.x[part][0][k])),
                                   "l"(descriptor(&s.weight[slot][0][k])), "r"(0u),
                                   "r"(idesc), "r"(0u) : "memory");
                    if constexpr (Probe) {
                        rec[qi::FirstIssueBefore] = before;
                        rec[qi::FirstIssueAfter] = after;
                    }
                    if constexpr (StampIssue) {
                        issue_stamp[0] = before;
                        issue_stamp[1] = after;
                    }
                    continue;
                }
            }
            asm volatile("{ .reg .pred acc; setp.ne.u32 acc, %4, 0; "
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, acc; }"
                         :: "r"(accum), "l"(descriptor(&s.x[part][0][k])),
                            "l"(descriptor(&s.weight[slot][0][k])), "r"(idesc),
                            "r"(unsigned(part != 0 || k != 0)), "r"(0u) : "memory");
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(smem_u32(product_bar<Probe>(s, visit, part, trace))) : "memory");
        if constexpr (Probe) if (part == resident_parts - 1) rec[qi::LastCommit] = ep_clock();
        // While this slice computes, refill the previous slice's slot only
        // after its MMA has finished reading it. The first two slots were primed.
        if (ticket > 0 && ticket + 1 < resident_panels * resident_parts) {
            const int previous = ticket - 1, previous_visit = previous / resident_parts;
            const int previous_part = previous % resident_parts;
            wait_bar(product_bar<Probe>(s, previous_visit, previous_part, trace),
                     Probe == 1 && previous_part == resident_parts - 1 ? 0 : previous_visit / 2);
            resident_fetch<Probe>(s, map, split, ticket + 1, trace);
        }
    }
}

#ifdef HUTTER_B200_ATTENTION_HEADROOM
// Each CTA owns half the rows and needs both halves for its own channel panels.
// Send the four contiguous K-major slices to the same row offsets in its peer.
__device__ __forceinline__ void send_normalized_rows(ResidentShared& s, int split) {
    constexpr int half_rows = tile_rows / 2;
    constexpr unsigned slice_bytes = half_rows * k_panel * sizeof(Bf);
    const int peer = split ^ 1;
    unsigned peer_bar;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_bar) : "r"(smem_u32(&s.peer_rows_ready)), "r"(peer));
    #pragma unroll
    for (int part = 0; part < resident_parts; ++part) {
        const unsigned src = smem_u32(&s.x[part][split * half_rows][0]);
        unsigned dst;
        asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(src), "r"(peer));
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "n"(slice_bytes), "r"(peer_bar) : "memory");
    }
}
#endif

#ifdef HUTTER_B200_QKV_ISSUER
template<bool Early, bool Stamp, int FixedSeq>
__device__ __forceinline__ void dedicated_qkv(const H100Visit& p, ResidentShared& s, const CUtensorMap* map,
                                              uint32_t tmem, int split, int first, int first_head_row,
                                              const RopeCache& rope, IssueTick* sample) {
    constexpr int last_part = resident_parts - 1;
    const int thread = threadIdx.x;
    if (thread >= 256) {
        if (thread == 256) {
            resident_project(s, map, tmem, split, 0);
            wait_bar(&s.consumed[0][last_part], 0);
            resident_project(s, map, tmem, split, 1);
            wait_bar(&s.consumed[1][last_part], 0);
        }
        // Each of the 8 consumer warps arrives once. The ninth warp waits
        // for the last arrival before writing V to Q's accumulator slot.
        asm volatile("bar.sync 2, 288; tcgen05.fence::after_thread_sync;" ::: "memory");
        if (thread == 256)
            resident_project<0,Stamp>(s, map, tmem, split, 2, nullptr, sample + 16);
    } else {
        wait_bar(&s.consumed[0][last_part], 0);
        const uint32_t qv_base = tmem - split * tile_cols;
        write_panel_coalesced<true,true,false,FixedSeq,Stamp,Early>(
            p, qv_base, first, split, rope, sample, first_head_row);
        if constexpr (Stamp) if (thread % 32 == 0) sample[8 + thread / 32] = ep_clock();
        if constexpr (!Early)
            asm volatile("tcgen05.fence::before_thread_sync; bar.arrive 2, 288;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");
        wait_bar(&s.consumed[1][last_part], 0);
        write_panel_coalesced<true,true,false,FixedSeq>(
            p, qv_base + tile_cols, first, 2 + split, rope, nullptr, first_head_row);
        asm volatile("tcgen05.fence::before_thread_sync; bar.sync 1, 256;" ::: "memory");
        wait_bar(&s.consumed[0][last_part], 1);
        write_panel_coalesced<false,false,false,FixedSeq>(
            p, qv_base, first, 4 + split, rope, nullptr, first_head_row);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (thread < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(tmem_cols) : "memory");
}
#endif

template <bool PrefetchRow, int FixedSeq = 0, bool SharedLn = false, int Probe = 0, int Issuer = 0, bool Stamp = false>
__global__ __launch_bounds__((Probe == 1 || Issuer ? 288 : 256), 2) void b200_qkv_resident_projection(
        H100Visit p, H100VisitTape tape, const __grid_constant__ CUtensorMap map, IssueTick* records) {
    extern __shared__ __align__(128) uint8_t dynamic[];
    auto& s = *reinterpret_cast<ResidentShared*>((reinterpret_cast<uintptr_t>(dynamic) + 1023) & ~uintptr_t(1023));
    const int split = blockIdx.x & 1, first = (blockIdx.x / 2) * tile_rows;
    __shared__ IssueTrace trace;
    auto* rec = trace.ticks;
    if constexpr (Stamp) if (threadIdx.x == 0) {
        rec[18] = ep_clock();
        rec[19] = issue_ns();
    }
    if constexpr (Probe) {
        if (threadIdx.x == 0) {
            rec[qi::Entry] = ep_clock();
            rec[qi::NsBegin] = issue_ns();
        }
    }
    if constexpr (Probe == 1) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) { init_bar(trace.first_weights+i); init_bar(trace.final_products+i); }
        }
    }
    if (threadIdx.x == 0) {
#ifdef HUTTER_B200_ATTENTION_HEADROOM
        if constexpr (SharedLn) {
            init_bar(&s.peer_rows_ready);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1; fence.mbarrier_init.release.cluster;"
                         :: "r"(smem_u32(&s.peer_rows_ready)), "n"(sizeof(s.x) / 2) : "memory");
        }
#endif
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            init_bar(&s.ready[i]);
            #pragma unroll
            for (int j = 0; j < resident_parts; ++j) init_bar(&s.consumed[i][j]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        resident_fetch<Probe>(s, &map, split, 0, &trace);
        resident_fetch<Probe>(s, &map, split, 1, &trace);
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(smem_u32(&s.tmem)), "n"(tmem_cols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    RopeCache rope;
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if constexpr (SharedLn) {
        constexpr int half_rows = tile_rows / 2;
        static_assert(half_rows % 8 == 0);
        const int row_offset = split * half_rows;
        if constexpr (Probe) if (threadIdx.x == 0) rec[qi::NormBegin] = ep_clock();
        if ((Probe != 1 && !Issuer) || threadIdx.x < 256)
            stage_layernorm_fwd<true,true,true,false,half_rows,8,false,true,PrefetchRow,tile_rows>(
            p.x, p.ln1_w, p.ln1_b, tape.ln1, tape.mean1, tape.rstd1, p.batch*p.seq, true,
            first + row_offset, &s.x[0][row_offset][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if constexpr (Probe) if (threadIdx.x == 0) rec[qi::LocalNormEnd] = ep_clock();
        auto cluster = cooperative_groups::this_cluster();
        cluster.sync();
        if (threadIdx.x == 0) {
            send_normalized_rows(s, split);
            if constexpr (Probe) rec[qi::DsmIssued] = ep_clock();
        }
        if ((Probe != 1 && !Issuer) || threadIdx.x < 256) load_rope_cache<FixedSeq>(p, first, rope);
        if (threadIdx.x == 0) {
            wait_bar(&s.peer_rows_ready, 0);
            if constexpr (Probe) rec[qi::PeerSeen] = ep_clock();
        }
        // Both transfers must finish before either CTA can release shared memory.
        cluster.sync();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if constexpr (Probe) if (threadIdx.x == 0) rec[qi::NormReady] = ep_clock();
    } else
#endif
    {
        stage_layernorm_fwd<true,true,true,false,tile_rows,8,false,true,PrefetchRow>(
            p.x, p.ln1_w, p.ln1_b, tape.ln1, tape.mean1, tape.rstd1, p.batch * p.seq,
            split == 0, first, &s.x[0][0][0]);
        load_rope_cache<FixedSeq>(p, first, rope);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
    if constexpr (Probe == 1) {
        if (threadIdx.x >= 256) {
            watch_panel_events(trace);
            // Workers measure their exit before this final, untimed copy rendezvous.
            asm volatile("bar.sync 3, 288;" ::: "memory");
            return;
        }
    }
    const uint32_t tmem = s.tmem;
    int first_head_row = 0;
    if constexpr (FixedSeq) {
        // Every 128-token tile fits in one sequence. All visits and fragments
        // share this offset into [batch, head, position] for head zero.
        static_assert(FixedSeq % tile_rows == 0);
        const unsigned first_token = first;
        first_head_row = (first_token / FixedSeq) * HEADS * FixedSeq + first_token % FixedSeq;
    }
#ifdef HUTTER_B200_QKV_ISSUER
    if constexpr (Issuer) {
        static_assert(SharedLn && FixedSeq && !Probe && (Issuer == 1 || Issuer == 2));
        dedicated_qkv<Issuer == 2,Stamp,FixedSeq>(p, s, &map, tmem, split, first, first_head_row, rope, rec);
        if constexpr (Stamp) {
            if (!threadIdx.x) {
                rec[20] = ep_clock();
                rec[21] = issue_ns();
            }
            __syncthreads();
            if (threadIdx.x < b200_qkv_issuer_words)
                records[blockIdx.x * b200_qkv_issuer_words + threadIdx.x] = rec[threadIdx.x];
        }
        return;
    }
#endif
    if (threadIdx.x == 0) resident_project<Probe>(s, &map, tmem, split, 0, &trace);
    #pragma unroll 1
    for (int visit = 0; visit < resident_panels; ++visit) {
        auto* row = rec + qi::HeaderWords + visit * qi::PanelWords;
        wait_bar(product_bar<Probe>(s, visit, resident_parts - 1, &trace), Probe == 1 ? 0 : visit / 2);
        if constexpr (Probe) if (threadIdx.x == 0) row[qi::DoneSeen] = ep_clock();
        if (visit + 1 < resident_panels && threadIdx.x == 0)
            resident_project<Probe>(s, &map, tmem, split, visit + 1, &trace);
        // The common writer adds (panel & 1) * tile_cols to its base. The
        // resident kernel alternates its accumulator slots by visit instead.
        const int panel = visit * 2 + split;
        const uint32_t base = tmem + ((visit & 1) - split) * tile_cols;
        IssueTick* reads = Probe ? row + qi::ReadDone0 : nullptr;
        if (visit < 2) write_panel_coalesced<true,true,false,FixedSeq,(Probe != 0)>(p, base, first, panel, rope, reads, first_head_row);
        else write_panel_coalesced<false,false,false,FixedSeq,(Probe != 0)>(p, base, first, panel, rope, reads, first_head_row);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        if constexpr (Probe) if (!(threadIdx.x % 32)) row[qi::Finish0 + threadIdx.x / 32] = ep_clock();
        if constexpr (Probe == 1) asm volatile("bar.sync 1, 256;" ::: "memory");
        else __syncthreads();
        if constexpr (Probe) if (!threadIdx.x) row[qi::BarrierRelease] = ep_clock();
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(tmem_cols) : "memory");
    if constexpr (Probe) {
        if (threadIdx.x == 0) {
            rec[qi::Exit] = ep_clock();
            rec[qi::ClockPair] = ep_clock();
            rec[qi::NsEnd] = issue_ns();
        }
        if constexpr (Probe == 1) asm volatile("bar.sync 3, 288;" ::: "memory");
        else __syncthreads();
        if (threadIdx.x < qi::words) {
            const int i = threadIdx.x;
            const bool observer_field = i >= qi::HeaderWords && (i-qi::HeaderWords) % qi::PanelWords < 4;
            records[blockIdx.x * qi::words + i] = Probe == 2 && observer_field ? 0 : rec[i];
        }
    }
}

template <bool PrefetchRow, int FixedSeq = 0, bool SharedLn = false, int Probe = 0, int Issuer = 0, bool Stamp = false>
cudaError_t configure_resident_projection() {
    const auto rc = cudaFuncSetAttribute(b200_qkv_resident_projection<PrefetchRow, FixedSeq, SharedLn, Probe, Issuer, Stamp>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, padded_smem);
    if (rc != cudaSuccess) return rc;
    return cudaFuncSetAttribute(b200_qkv_resident_projection<PrefetchRow, FixedSeq, SharedLn, Probe, Issuer, Stamp>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
}

template <bool PrefetchRow, int FixedSeq = 0, bool SharedLn = false, int Probe = 0, int Issuer = 0, bool Stamp = false>
cudaError_t launch_resident_projection(const H100Visit& p, const H100VisitTape& tape,
                                       bool allow_two, cudaStream_t stream, IssueTick* records = nullptr) {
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
    const int blocks = 2 * ((p.batch * p.seq + tile_rows - 1) / tile_rows);
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if constexpr (SharedLn) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(Probe == 1 || Issuer ? 288 : 256);
        config.dynamicSmemBytes = compact_smem;
        config.stream = stream;
        config.attrs = &attr;
        config.numAttrs = 1;
        return cudaLaunchKernelEx(&config, b200_qkv_resident_projection<PrefetchRow, FixedSeq, SharedLn, Probe, Issuer, Stamp>, p, tape, map, records);
    }
#endif
    b200_qkv_resident_projection<PrefetchRow, FixedSeq, SharedLn, Probe, Issuer, Stamp><<<blocks, 256, allow_two ? compact_smem : padded_smem, stream>>>(p, tape, map, records);
    return cudaGetLastError();
}
} // namespace

cudaError_t configure_b200_qkv_resident() {
    return configure_resident_projection<false>();
}

cudaError_t launch_b200_qkv_resident(const H100Visit& p, const H100VisitTape& tape,
                                     bool allow_two, cudaStream_t stream) {
    return launch_resident_projection<false>(p, tape, allow_two, stream);
}

#ifdef HUTTER_B200_QKV_PREFETCH
cudaError_t configure_b200_qkv_prefetch() {
    return configure_resident_projection<true>();
}

cudaError_t launch_b200_qkv_prefetch(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_resident_projection<true>(p, tape, true, stream);
}
#ifdef HUTTER_B200_ATTENTION_REDESIGN
cudaError_t configure_b200_qkv_hoisted() {
    const auto rc = configure_b200_qkv_prefetch();
    if (rc != cudaSuccess) return rc;
    return configure_resident_projection<true, 1024>();
}

cudaError_t launch_b200_qkv_hoisted(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.seq == 1024) return launch_resident_projection<true, 1024>(p, tape, true, stream);
    return launch_b200_qkv_prefetch(p, tape, stream);
}
#ifdef HUTTER_B200_ATTENTION_HEADROOM
cudaError_t configure_b200_qkv_shared_ln() {
    const auto rc = configure_b200_qkv_hoisted();
    return rc == cudaSuccess ? configure_resident_projection<true, 1024, true>() : rc;
}

cudaError_t launch_b200_qkv_shared_ln(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.seq == 1024) return launch_resident_projection<true, 1024, true>(p, tape, true, stream);
    return launch_b200_qkv_hoisted(p, tape, stream);
}
#ifdef HUTTER_B200_QKV_ISSUER
cudaError_t configure_b200_qkv_issuer() {
    auto rc = configure_resident_projection<true,1024,true,0,1>();
    if (rc == cudaSuccess) rc = configure_resident_projection<true,1024,true,0,2>();
    if (rc == cudaSuccess) rc = configure_resident_projection<true,1024,true,0,1,true>();
    if (rc == cudaSuccess) rc = configure_resident_projection<true,1024,true,0,2,true>();
    return rc;
}
cudaError_t launch_b200_qkv_issuer(const H100Visit& p, const H100VisitTape& tape, bool early, cudaStream_t stream) {
    if (p.seq != 1024) return cudaErrorInvalidValue;
    if (early) return launch_resident_projection<true,1024,true,0,2>(p,tape,true,stream);
    return launch_resident_projection<true,1024,true,0,1>(p,tape,true,stream);
}
cudaError_t launch_b200_qkv_issuer_probe(const H100Visit& p, const H100VisitTape& tape, bool early,
                                         IssueTick* records, cudaStream_t stream) {
    if (p.seq != 1024 || !records) return cudaErrorInvalidValue;
    if (early) return launch_resident_projection<true,1024,true,0,2,true>(p,tape,true,stream,records);
    return launch_resident_projection<true,1024,true,0,1,true>(p,tape,true,stream,records);
}
cudaError_t b200_qkv_issuer_resources(int arm, cudaFuncAttributes* attr, int* blocks_per_sm) {
    auto kernel = b200_qkv_resident_projection<true,1024,true>;
    if (arm == 1) kernel = b200_qkv_resident_projection<true,1024,true,0,1>;
    else if (arm == 2) kernel = b200_qkv_resident_projection<true,1024,true,0,2>;
    else if (arm != 0) return cudaErrorInvalidValue;
    const auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm,kernel,
                                      arm ? 288 : 256,compact_smem) : rc;
}
#endif
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
cudaError_t configure_b200_qkv_issue_probe() {
    const auto rc = configure_resident_projection<true,1024,true,1>();
    return rc == cudaSuccess ? configure_resident_projection<true,1024,true,2>() : rc;
}
cudaError_t launch_b200_qkv_issue_probe(const H100Visit& p, const H100VisitTape& tape,
                                        IssueTick* records, cudaStream_t stream, bool observer) {
    if (p.seq != 1024 || !records) return cudaErrorInvalidValue;
    if (observer) return launch_resident_projection<true,1024,true,1>(p,tape,true,stream,records);
    return launch_resident_projection<true,1024,true,2>(p,tape,true,stream,records);
}
cudaError_t b200_qkv_issue_resources(int mode, cudaFuncAttributes* attr, int* blocks_per_sm) {
    auto kernel = b200_qkv_resident_projection<true,1024,true,0>;
    if (mode == 1) kernel = b200_qkv_resident_projection<true,1024,true,1>;
    else if (mode == 2) kernel = b200_qkv_resident_projection<true,1024,true,2>;
    else if (mode != 0) return cudaErrorInvalidValue;
    const auto rc = cudaFuncGetAttributes(attr,kernel);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm,kernel,
                                     mode == 1 ? 288 : 256,compact_smem) : rc;
}
#endif
#endif
#endif
#endif
