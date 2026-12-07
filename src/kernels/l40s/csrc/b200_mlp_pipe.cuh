// Included by b200_mlp.cu to share the tensor-map, barrier and descriptor helpers.
namespace {
namespace mlp_pipe {
constexpr int rows = 64, hidden_panel = 128, slice = 32, workers = 256, threads = workers + 32;
constexpr int panels = MLP_DIM / hidden_panel, up_parts = WIDTH / slice, down_parts = hidden_panel / slice;
static_assert(WIDTH == 256 && MLP_DIM == 1024);

struct alignas(1024) State {
    Bf x[WIDTH/64][rows][64];
    Bf up_weight[2][hidden_panel][slice], down_weight[2][WIDTH][slice];
    Bf activated[down_parts][rows*slice];
    uint64_t up_ready[2], down_ready[2], up_done[panels*up_parts], down_done[panels*down_parts];
    uint32_t tmem;
};
constexpr int bytes = sizeof(State) + alignof(State) - 1;
static_assert(bytes <= 110 * 1024);

__device__ __forceinline__ uint64_t interval_clock() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
    return t;
}

template<bool Timed>
__device__ __forceinline__ void weight_wait(const uint64_t* bar, int phase, uint64_t* cycles) {
    uint64_t start;
    if constexpr (Timed) start = interval_clock();
    wait_bar(bar, phase);
    if constexpr (Timed) *cycles += interval_clock() - start;
}

template<bool Up, class S>
__device__ __forceinline__ void fetch(S& s, const WeightMaps& maps, int ticket) {
    constexpr int parts = Up ? up_parts : down_parts;
    const int panel = ticket / parts, part = ticket % parts, slot = ticket & 1;
    const uint32_t bar = smem(Up ? &s.up_ready[slot] : &s.down_ready[slot]);
    constexpr unsigned count = (Up ? hidden_panel : WIDTH) * slice * sizeof(Bf);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "n"(count) : "memory");
    if constexpr (Up)
        copy(&s.up_weight[slot][0][0], &maps.up, part*slice, panel*hidden_panel, bar);
    else
        copy(&s.down_weight[slot][0][0], &maps.down, panel*hidden_panel + part*slice, 0, bar);
}

// M=64 layout F occupies 16 of every 32 TMEM datapaths. The down accumulator
// occupies the low halves across 256 columns. Two independent up accumulators
// occupy the high halves, 128 columns each.
template<bool Up, bool SeparateLoader = false, bool Timed = false, bool SinglePart = false, bool Gap = false,
         bool Handoff16 = false, class S>
__device__ __forceinline__ void project(S& s, const WeightMaps& maps, int panel, uint32_t tmem,
                                        uint64_t* wait_cycles = nullptr, int selected_part = 0, unsigned long long* issue_stamp = nullptr,
                                        const uint64_t* second_half_ready = nullptr, uint64_t* publication_wait = nullptr) {
    static_assert(!Handoff16 || (!Up && SinglePart && SeparateLoader));
    constexpr int parts = Up ? up_parts : down_parts, cols = Up ? hidden_panel : WIDTH;
    constexpr uint32_t idesc = (1u<<4) | (1u<<7) | (1u<<10) | ((cols/8)<<17) | ((rows/16)<<24);
    const uint32_t dest = Up ? tmem + (16u<<16) + (panel & 1)*hidden_panel : tmem;
    auto* ready = Up ? s.up_ready : s.down_ready;
    auto* done = Up ? s.up_done : s.down_done;
    #pragma unroll
    for (int i = 0; i < (SinglePart ? 1 : parts); ++i) {
        const int part = SinglePart ? selected_part : i;
        const int ticket = panel*parts + part, slot = ticket & 1;
        weight_wait<Timed>(&ready[slot], (ticket/2) & 1, wait_cycles);
        if constexpr (Gap) *issue_stamp = interval_clock();
        #pragma unroll
        for (int k = 0; k < slice; k += 16) {
            if constexpr (Handoff16) {
                if (k == 16) weight_wait<Gap>(second_half_ready, 0, publication_wait);
            }
            uint64_t a, b;
            if constexpr (Up) {
                const int input_k = part*slice + k;
                a = descriptor<128>(&s.x[input_k/64][0][input_k%64]);
                b = descriptor<64>(&s.up_weight[slot][0][k]);
            } else {
                a = descriptor<64>(&s.activated[part][k]);
                b = descriptor<64>(&s.down_weight[slot][0][k]);
            }
            const bool acc = part != 0 || k != 0 || (!Up && panel != 0);
            asm volatile("{ .reg .pred accumulate; setp.ne.u32 accumulate, %4, 0;"
                         " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, accumulate; }"
                         :: "r"(dest), "l"(a), "l"(b), "r"(idesc), "r"(unsigned(acc)), "r"(0u) : "memory");
        }
        commit(&done[ticket]);
        if constexpr (!SeparateLoader) {
            if (ticket > 0 && ticket + 1 < panels*parts) {
                wait_bar(&done[ticket-1], 0);
                fetch<Up>(s, maps, ticket+1);
            }
        }
    }
}

__device__ __forceinline__ void read_fragment(uint32_t address, float (&v)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]),
                   "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
                   "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]) : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void publish_activation(uint64_t* ready) {
    asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!(threadIdx.x & 31))
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem(ready)) : "memory");
}

template<int Stripe = -1, bool ContiguousHalf = false, bool Handoff16 = false, class S>
__device__ __forceinline__ void activate_slice(S& s, const H100Visit& p, const H100VisitTape& tape,
                                               int first, int panel, uint32_t tmem, int part, uint64_t* ready = nullptr) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int row_base = (Stripe < 0 ? (warp%4)*16 : ContiguousHalf ? Stripe*64 + (warp%4)*16
                                                                     : (warp%4)*32 + Stripe*16) + lane/4;
    const uint32_t up = Stripe < 0 ? (16u<<16) : WIDTH + (Stripe*16u<<16);
    const uint32_t addr = tmem + up + ((warp%4)*32<<16) + (panel&1)*hidden_panel + part*slice;
    float v[16];
    read_fragment(addr, v);
    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int col_group = part*slice + chunk*16;
        const int c = col_group + 2*(lane%4);
        const float2 lo_bias = chained_mlp_bias_pair<true,true>(p.up_b + panel*hidden_panel + c);
        const float2 hi_bias = chained_mlp_bias_pair<true,true>(p.up_b + panel*hidden_panel + c + 8);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row_base + 8*h, j = chunk*8 + 2*h;
            const float z0 = round_bf16_to_f32(v[j] + lo_bias.x);
            const float z1 = round_bf16_to_f32(v[j+1] + lo_bias.y);
            const float z2 = round_bf16_to_f32(v[j+4] + hi_bias.x);
            const float z3 = round_bf16_to_f32(v[j+5] + hi_bias.y);
            if (first+r < p.batch*p.seq)
                store_mma_bf16_sector(tape.pre + (first+r)*MLP_DIM + panel*hidden_panel + col_group,
                                      lane%4, pack_bf16x2(z0,z1), pack_bf16x2(z2,z3));
            auto* tile = s.activated[c/slice];
            *reinterpret_cast<uint32_t*>(tile + swizzle_32(r,c%slice)) =
                pack_bf16x2(gelu_exact(z0),gelu_exact(z1));
            *reinterpret_cast<uint32_t*>(tile + swizzle_32(r,c%slice+8)) =
                pack_bf16x2(gelu_exact(z2),gelu_exact(z3));
        }
        if constexpr (Handoff16) publish_activation(ready + chunk);
    }
}

template<class S>
__device__ __forceinline__ void activate(S& s, const H100Visit& p, const H100VisitTape& tape,
                                         int first, int panel, uint32_t tmem) {
    const int first_part = (threadIdx.x/128)*2;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        activate_slice(s,p,tape,first,panel,tmem,first_part+i);
}

template<int Stripe = -1, bool SplitDown = false>
__device__ __forceinline__ void output(const H100Visit& p, int first, uint32_t tmem) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int col_half = (warp/4)*(WIDTH/2);
    const int row_base = first + (Stripe < 0 ? (warp%4)*16 : SplitDown ? Stripe*64+(warp%4)*16
                                                                       : (warp%4)*32+Stripe*16) + lane/4;
    const uint32_t addr = tmem + (((warp%4)*32 + (Stripe < 0 ? 0 : Stripe*16))<<16) + col_half;
    #pragma unroll
    for (int offset = 0; offset < WIDTH/2; offset += 32) {
        float v[16];
        read_fragment(addr+offset, v);
        #pragma unroll
        for (int pair = 0; pair < 8; pair += 2) {
            const int c = col_half + offset + 2*(lane%4) + 8*(pair/2);
            const float2 bias = chained_mlp_bias_pair<true,true>(p.down_b + c);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = row_base + 8*h, j = 2*(pair+h);
                if (r < p.batch*p.seq) {
                    const int i = r*WIDTH+c;
                    store_residual_sum(p.y+i, load_residual_pair(p.mid+i),
                                       round_bf16_to_f32(v[j]+bias.x), round_bf16_to_f32(v[j+1]+bias.y));
                }
            }
        }
    }
}

#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
#include "b200_mlp_residual_prefetch.cuh"
#endif

__global__ __launch_bounds__(threads,2) void fused(H100Visit p, H100VisitTape tape,
                                                   const __grid_constant__ WeightMaps maps) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<State*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    const int first = blockIdx.x*rows;
    if (threadIdx.x < panels*up_parts) init_bar(&s.up_done[threadIdx.x]);
    if (threadIdx.x < panels*down_parts) init_bar(&s.down_done[threadIdx.x]);
    if (threadIdx.x == workers) {
        init_bar(&s.up_ready[0]); init_bar(&s.up_ready[1]);
        init_bar(&s.down_ready[0]); init_bar(&s.down_ready[1]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fetch<true>(s,maps,0); fetch<true>(s,maps,1);
        fetch<false>(s,maps,0); fetch<false>(s,maps,1);
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     " tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem(&s.tmem)) : "memory");
    if (threadIdx.x < workers) {
        stage_layernorm_fwd<true,true,true,false,rows,8,false,true,true,rows>(
            p.mid,p.ln2_w,p.ln2_b,tape.ln2,tape.mean2,tape.rstd2,p.batch*p.seq,true,first,&s.x[0][0][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = s.tmem;
    if (threadIdx.x == workers) project<true>(s,maps,0,tmem);
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        if (threadIdx.x == workers && panel+1 < panels)
            project<true>(s,maps,panel+1,tmem);
        if (threadIdx.x < workers) {
            wait_bar(&s.up_done[(panel+1)*up_parts-1],0);
            if (panel) wait_bar(&s.down_done[panel*down_parts-1],0);
            activate(s,p,tape,first,panel,tmem);
            asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (threadIdx.x == workers) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            project<false>(s,maps,panel,tmem);
        }
    }
    if (threadIdx.x < workers) {
        wait_bar(&s.down_done[panels*down_parts-1],0);
        output(p,first,tmem);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;"
                     :: "r"(tmem) : "memory");
}
#ifdef HUTTER_B200_MLP_LOADER
constexpr int loader_threads = threads + 32;

template<int GroupSlices, int Slots, int TileRows = rows> struct alignas(1024) LoaderState {
    // The rolling loader publishes one weight slice at a time and retires
    // GroupSlices together after their last MMA.
    static constexpr bool rolling = Slots == 0;
    static_assert(!rolling || GroupSlices == 1 || GroupSlices == 2);
    static constexpr int retire_slices = GroupSlices;
    static constexpr int up_groups = panels*up_parts/GroupSlices;
    static constexpr int up_slices = rolling ? 3 : GroupSlices*Slots;
    static constexpr int ready_slots = rolling ? up_slices : Slots;
    static constexpr int up_loads = rolling ? panels*up_parts : up_groups;
    static constexpr int tile_rows = TileRows;
    Bf x[WIDTH/64][TileRows][64];
    Bf up_weight[up_slices][hidden_panel][slice], down_weight[2][WIDTH][slice];
    Bf activated[down_parts][TileRows*slice];
    uint64_t up_ready[ready_slots], down_ready[2], up_done[up_groups], down_done[panels*down_parts];
    uint32_t tmem;
};

#include "b200_mlp_group.cuh"

// Done barriers are single-use. A loader may service either projection while
// the other one's oldest in-use slot still has outstanding readers.
__device__ __forceinline__ bool retired(const uint64_t* barrier) {
    uint32_t ready;
    asm volatile("{ .reg .pred ok; mbarrier.test_wait.parity.shared::cta.b64 ok,[%1],0; "
                 "selp.u32 %0,1,0,ok; }" : "=r"(ready) : "r"(smem(barrier)) : "memory");
    return ready;
}

template<int GroupSlices, int Slots, int TileRows>
__device__ __forceinline__ void refill_weights(LoaderState<GroupSlices,Slots,TileRows>& s, const WeightMaps& maps) {
    using S = LoaderState<GroupSlices,Slots,TileRows>;
    int up = S::ready_slots, down = 2;
    while (up < S::up_loads || down < panels*down_parts) {
        const int prior = up-S::ready_slots;
        const int done_group = S::rolling ? prior/GroupSlices : prior;
        if (up < S::up_loads && retired(&s.up_done[done_group])) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            load_up_group<GroupSlices,Slots>(s,maps,up++);
        }
        if (down < panels*down_parts && retired(&s.down_done[down-2])) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            fetch<false>(s,maps,down++);
        }
    }
}

#ifdef HUTTER_B200_MLP_SLICES
#include "b200_mlp_slices.cuh"
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
#include "b200_mlp_weight_rows.cuh"
#endif
#ifdef HUTTER_B200_MLP_DUAL128
#include "b200_mlp_dual128.cuh"
#endif
#ifdef HUTTER_B200_MLP_WARP16
#include "b200_mlp_warp16_workers.cuh"
#endif
#ifdef HUTTER_B200_MLP_WARP_SWEEP
#include "b200_mlp_sweep_io.cuh"
#include "b200_mlp_sweep_workers.cuh"
#endif

template<int GroupSlices, int Slots, bool Timed = false, class Record = void, int SliceMode = 0,
         int PrefetchPairs = 0, int AlternateWorkers = 0, bool Handoff16 = false>
__device__ __forceinline__ void loader_body(const H100Visit& p, const H100VisitTape& tape,
                                            const WeightMaps& maps, Record* record = nullptr, uint64_t* published = nullptr,
                                            int first = blockIdx.x*rows) {
    static_assert(!AlternateWorkers || (SliceMode == 1 && !Timed && PrefetchPairs == 4));
    static_assert(!Handoff16 || (SliceMode == 1 && GroupSlices == 1 && Slots == 0 && !AlternateWorkers));
    constexpr bool sweep = AlternateWorkers > 0 && AlternateWorkers <= 10;
    constexpr int issuer_thread = AlternateWorkers ? AlternateWorkers*32 : workers;
    constexpr int loader_thread = issuer_thread + 32;
    constexpr int tile_rows = SliceMode >= 3 ? 128 : rows;
    constexpr int columns = tile_rows == 128 ? 512 : 256;
    using S = LoaderState<GroupSlices,Slots,tile_rows>;
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<S*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    uint64_t start = 0, setup = 0, up_elapsed = 0, down_elapsed = 0, up_wait = 0, down_wait = 0;
    uint64_t join_elapsed = 0, tail_start = 0, wu = 0, wd = 0, wa = 0, wj = 0;
    if constexpr (Timed) if (threadIdx.x == workers) start = interval_clock();
#ifdef HUTTER_B200_MLP_SLICES
    if constexpr (SliceMode) {
        if (threadIdx.x < panels*down_parts*(SliceMode >= 5 || Handoff16 ? 2 : 1))
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(smem(published + threadIdx.x)) : "memory");
    }
#endif
    if (threadIdx.x < S::up_groups) init_bar(&s.up_done[threadIdx.x]);
    if (threadIdx.x < panels*down_parts) init_bar(&s.down_done[threadIdx.x]);
    if (threadIdx.x == loader_thread) {
        #pragma unroll
        for (int i=0; i<S::ready_slots; ++i) init_bar(&s.up_ready[i]);
        init_bar(&s.down_ready[0]); init_bar(&s.down_ready[1]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        #pragma unroll
        for (int i=0; i<S::ready_slots; ++i) load_up_group<GroupSlices,Slots>(s,maps,i);
        fetch<false>(s,maps,0); fetch<false>(s,maps,1);
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     " tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem(&s.tmem)), "n"(columns) : "memory");
    if (threadIdx.x < (sweep ? issuer_thread : workers)) {
#ifdef HUTTER_B200_MLP_WARP_SWEEP
        if constexpr (sweep) sweep_normalize<AlternateWorkers>(s,p,tape,first);
        else
#endif
            stage_layernorm_fwd<true,true,true,false,tile_rows,8,false,true,true,tile_rows,(SliceMode >= 5)>(
                p.mid,p.ln2_w,p.ln2_b,tape.ln2,tape.mean2,tape.rstd2,p.batch*p.seq,true,first,&s.x[0][0][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tmem = s.tmem;
    if (threadIdx.x >= loader_thread) {
        if (threadIdx.x == loader_thread) refill_weights<GroupSlices,Slots>(s,maps);
#ifdef HUTTER_B200_MLP_SLICES
    } else if constexpr (SliceMode) {
        static_assert((GroupSlices == 2 || (GroupSlices == 1 && SliceMode == 1)) && Slots == 0 && !Timed);
        if (threadIdx.x == issuer_thread) {
#ifdef HUTTER_B200_MLP_HALF_READY
            if constexpr (SliceMode >= 5) issue_half_slices<SliceMode==6>(s,tmem,published,record);
            else
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
            if constexpr (tile_rows == 128) issue_weight_rows<SliceMode==3>(s,maps,tmem,published);
            else
#endif
#ifdef HUTTER_B200_MATMUL_GAPS
            if constexpr (std::is_same<Record,B200MatmulGap>::value)
                issue_slices<SliceMode,true,Handoff16>(s,maps,tmem,published,record->ticks);
            else
#endif
            issue_slices<SliceMode,false,Handoff16>(s,maps,tmem,published);
        }
        if (threadIdx.x < issuer_thread) {
#ifdef HUTTER_B200_MLP_WARP_SWEEP
            if constexpr (sweep) sweep_publish_slices<AlternateWorkers>(s,p,tape,first,tmem,published);
            else
#endif
#ifdef HUTTER_B200_MLP_WARP16
            if constexpr (AlternateWorkers==14) warp16_publish_slices(s,p,tape,first,tmem,published);
            else
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
            if constexpr (SliceMode >= 5) publish_half_slices(s,p,tape,first,tmem,published,record);
            else
#endif
            publish_slices<Handoff16>(s,p,tape,first,tmem,published);
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
            if constexpr (PrefetchPairs) {
                static_assert(SliceMode == 1 && tile_rows == 64);
#ifdef HUTTER_B200_MLP_WARP_SWEEP
                if constexpr (sweep) sweep_output<AlternateWorkers>(p,first,tmem,&s.down_done[panels*down_parts-1]);
                else
#endif
                if (threadIdx.x < workers)
                    output_prefetched<PrefetchPairs>(p,first,tmem,&s.down_done[panels*down_parts-1]);
            } else
#endif
            {
                wait_bar(&s.down_done[panels*down_parts-1],0);
                if constexpr (tile_rows == 128) {
                    output<0,SliceMode!=4>(p,first,tmem);
                    output<1,SliceMode!=4>(p,first,tmem);
                } else output(p,first,tmem);
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
#endif
    } else {
        if (threadIdx.x == workers) {
            uint64_t before;
            if constexpr (Timed) { before = interval_clock(); setup = before - start; }
            project_up_groups<GroupSlices,Slots,Timed>(s,0,tmem,&up_wait);
            if constexpr (Timed) up_elapsed += interval_clock() - before;
        }
        #pragma unroll 1
        for (int panel=0; panel<panels; ++panel) {
            if (threadIdx.x == workers && panel+1 < panels) {
                uint64_t before;
                if constexpr (Timed) before = interval_clock();
                project_up_groups<GroupSlices,Slots,Timed>(s,panel+1,tmem,&up_wait);
                if constexpr (Timed) up_elapsed += interval_clock() - before;
            }
            if (threadIdx.x < workers) {
                uint64_t before, after_up;
                if constexpr (Timed) if (threadIdx.x < 32) before = interval_clock();
                wait_bar(&s.up_done[(panel+1)*(up_parts/GroupSlices)-1],0);
                if constexpr (Timed) if (threadIdx.x < 32) { after_up = interval_clock(); wu += after_up - before; }
                if (panel) wait_bar(&s.down_done[panel*down_parts-1],0);
                if constexpr (Timed) if (threadIdx.x < 32) {
                    before = interval_clock();
                    if (panel) wd += before - after_up;
                }
                activate(s,p,tape,first,panel,tmem);
                asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
                if constexpr (Timed) if (threadIdx.x < 32) wa += interval_clock() - before;
            }
            // The loader remains independent while the eight workers publish
            // their activated fragment to the ninth (matrix-issuing) warp.
            uint64_t before_join;
            if constexpr (Timed) if (threadIdx.x == workers || threadIdx.x < 32) before_join = interval_clock();
            asm volatile("bar.sync 1, %0;" :: "n"(threads) : "memory");
            if (threadIdx.x == workers) {
                uint64_t before;
                if constexpr (Timed) { before = interval_clock(); join_elapsed += before - before_join; }
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                project<false,true,Timed>(s,maps,panel,tmem,&down_wait);
                if constexpr (Timed) { tail_start = interval_clock(); down_elapsed += tail_start - before; }
            }
            if constexpr (Timed) if (threadIdx.x < 32) wj += interval_clock() - before_join;
        }
        if (threadIdx.x < workers) {
            wait_bar(&s.down_done[panels*down_parts-1],0);
            output(p,first,tmem);
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
    }
    __syncthreads();
    if constexpr (Timed) {
        if (threadIdx.x == workers) {
            const uint64_t end = interval_clock();
            unsigned sm;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
            record->setup = setup;
            record->up_wait = up_wait;     record->up_issue = up_elapsed - up_wait;
            record->down_wait = down_wait; record->down_issue = down_elapsed - down_wait;
            record->publication = join_elapsed; record->tail = end - tail_start; record->total = end - start;
            record->sm = sm; record->block = blockIdx.x;
        }
        if (threadIdx.x == 0) {
            record->worker_up = wu; record->worker_down = wd;
            record->worker_activate = wa; record->worker_publication = wj;
        }
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem), "n"(columns) : "memory");
}

template<int GroupSlices, int Slots, int SliceMode = 0>
__global__ __launch_bounds__(loader_threads,(SliceMode >= 3 ? 1 : 2)) void loader_fused(H100Visit p, H100VisitTape tape,
                                                                const __grid_constant__ WeightMaps maps) {
    if constexpr (SliceMode) {
        __shared__ uint64_t published[panels*down_parts*(SliceMode >= 5 ? 2 : 1)];
        constexpr int tile_rows = SliceMode >= 3 ? 128 : rows;
        // Negative modes retain the incumbent slice schedule and set only its output lookahead.
        constexpr int mode = SliceMode < 0 ? 1 : SliceMode;
        constexpr int ahead = SliceMode < 0 ? -SliceMode : 0;
        loader_body<GroupSlices,Slots,false,void,mode,ahead>(p,tape,maps,nullptr,published,blockIdx.x*tile_rows);
    } else {
        loader_body<GroupSlices,Slots>(p,tape,maps);
    }
}

#ifdef HUTTER_B200_PREFIX_VISITS
template<bool Trace>
__global__ __launch_bounds__(loader_threads,2) void prefix_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps,
        int sequences, B200PrefixPart part, unsigned long long* timestamps) {
    __shared__ uint64_t published[panels*down_parts];
    b200_prefix::stamp<Trace>(timestamps,0);
    loader_body<2,0,false,void,1>(p,tape,maps,nullptr,published,b200_prefix::first_row<rows>(p.seq,sequences,part));
    b200_prefix::stamp<Trace>(timestamps,1);
}
#endif

#ifdef HUTTER_B200_MLP_TRACE
__global__ __launch_bounds__(loader_threads,2) void traced_rolling(H100Visit p, H100VisitTape tape,
    const __grid_constant__ WeightMaps maps, B200MlpIssuerTrace* trace, int sample_block) {
    // Uniform across each CTA, including every warp that uses the named group barrier.
    if (int(blockIdx.x) == sample_block) loader_body<2,0,true>(p,tape,maps,trace);
    else loader_body<2,0>(p,tape,maps);
}
#endif

template<class Func> cudaError_t with_loader(B200MlpLoaderSchedule schedule, Func f) {
    using S = B200MlpLoaderSchedule;
    constexpr auto panel = std::integral_constant<int,0>{};
    switch (schedule) {
        case S::Loader: return f(std::integral_constant<int,1>{}, std::integral_constant<int,2>{},panel);
        case S::Grouped: return f(std::integral_constant<int,4>{}, std::integral_constant<int,1>{},panel);
        case S::GroupedTwo: return f(std::integral_constant<int,4>{}, std::integral_constant<int,2>{},panel);
        case S::Compact: return f(std::integral_constant<int,2>{}, std::integral_constant<int,1>{},panel);
        case S::Rolling: return f(std::integral_constant<int,2>{}, std::integral_constant<int,0>{},panel);
#ifdef HUTTER_B200_MLP_SLICES
#ifdef HUTTER_B200_MLP_HALF_READY
        case S::SlicesOneBlock:
#endif
        case S::Slices: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,1>{});
        case S::SlicesInterleaved: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,2>{});
#endif
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
        case S::SlicesPrefetch2: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,-2>{});
        case S::SlicesPrefetch4: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,-4>{});
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
        case S::Rows128SplitDown: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,3>{});
        case S::Rows128: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,4>{});
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
        case S::Rows128HalfGated: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,5>{});
        case S::Rows128HalfEarly: return f(std::integral_constant<int,2>{},std::integral_constant<int,0>{},std::integral_constant<int,6>{});
#endif
    }
    return cudaErrorInvalidValue;
}
template<int G, int S, int M=0> constexpr int loader_bytes =
    sizeof(LoaderState<G,S,(M>=3 ? 128 : rows)>) + alignof(LoaderState<G,S,(M>=3 ? 128 : rows)>)-1;
template<int G, int S, int M> int loader_launch_bytes(B200MlpLoaderSchedule schedule) {
#ifdef HUTTER_B200_MLP_HALF_READY
    if (schedule == B200MlpLoaderSchedule::SlicesOneBlock) return 144*1024;
#endif
    return loader_bytes<G,S,M>;
}
cudaError_t loader_maps(const H100Visit& p, const H100VisitTape& tape, WeightMaps& maps) {
    if (p.batch <= 0 || p.seq <= 0 || !p.mid || !p.ln2_w || !p.ln2_b || !p.up_w || !p.up_b ||
        !p.down_w || !p.down_b || !p.y || !tape.ln2 || !tape.mean2 || !tape.rstd2 || !tape.pre)
        return cudaErrorInvalidValue;
    if (encode(maps.up,p.up_w,WIDTH,MLP_DIM,slice,hidden_panel,CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        encode(maps.down,p.down_w,MLP_DIM,WIDTH,slice,WIDTH,CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}
#endif
} // namespace mlp_pipe
} // namespace

cudaError_t configure_b200_mlp_pipe() {
    const auto rc = cudaFuncSetAttribute(mlp_pipe::fused,cudaFuncAttributeMaxDynamicSharedMemorySize,mlp_pipe::bytes);
    return rc == cudaSuccess ? cudaFuncSetAttribute(mlp_pipe::fused,cudaFuncAttributePreferredSharedMemoryCarveout,
                                                    cudaSharedmemCarveoutMaxShared) : rc;
}

cudaError_t launch_b200_mlp_pipe(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0 || !p.mid || !p.ln2_w || !p.ln2_b || !p.up_w || !p.up_b ||
        !p.down_w || !p.down_b || !p.y || !tape.ln2 || !tape.mean2 || !tape.rstd2 || !tape.pre)
        return cudaErrorInvalidValue;
    WeightMaps maps{};
    if (encode(maps.up,p.up_w,WIDTH,MLP_DIM,mlp_pipe::slice,mlp_pipe::hidden_panel,
               CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS ||
        encode(maps.down,p.down_w,MLP_DIM,WIDTH,mlp_pipe::slice,WIDTH,CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const int blocks = (p.batch*p.seq+mlp_pipe::rows-1)/mlp_pipe::rows;
    mlp_pipe::fused<<<blocks,mlp_pipe::threads,mlp_pipe::bytes,stream>>>(p,tape,maps);
    return cudaGetLastError();
}

cudaError_t b200_mlp_pipe_resources(cudaFuncAttributes* attr, int* blocks_per_sm) {
    const auto rc = cudaFuncGetAttributes(attr,mlp_pipe::fused);
    return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks_per_sm,mlp_pipe::fused,mlp_pipe::threads,mlp_pipe::bytes) : rc;
}

#ifdef HUTTER_B200_MLP_LOADER
cudaError_t configure_b200_mlp_loader(B200MlpLoaderSchedule schedule) {
    using namespace mlp_pipe;
#ifdef HUTTER_B200_MLP_DUAL128
    if (is_dual128(schedule)) {
        auto kernel = schedule==B200MlpLoaderSchedule::Rows128Dual ? dual128_mlp<true> : dual128_mlp<false>;
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,dual_bytes);
        return rc == cudaSuccess ? cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,
                                                       cudaSharedmemCarveoutMaxShared) : rc;
    }
#endif
    return with_loader(schedule, [](auto g, auto s, auto m) {
        constexpr int G=decltype(g)::value, S=decltype(s)::value, M=decltype(m)::value;
        int max_bytes = loader_bytes<G,S,M>;
#ifdef HUTTER_B200_MLP_HALF_READY
        // The capped and uncapped launches share this very same compiled kernel.
        if constexpr (M==1) max_bytes=144*1024;
#endif
        const auto rc = cudaFuncSetAttribute(loader_fused<G,S,M>, cudaFuncAttributeMaxDynamicSharedMemorySize,max_bytes);
        return rc == cudaSuccess ? cudaFuncSetAttribute(loader_fused<G,S,M>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                       cudaSharedmemCarveoutMaxShared) : rc;
    });
}

cudaError_t launch_b200_mlp_loader(const H100Visit& p, const H100VisitTape& tape,
                                   B200MlpLoaderSchedule schedule, cudaStream_t stream) {
    using namespace mlp_pipe;
    WeightMaps maps{};
    const auto status = loader_maps(p,tape,maps);
    if (status != cudaSuccess) return status;
#ifdef HUTTER_B200_MLP_DUAL128
    if (is_dual128(schedule)) {
        const int blocks = (p.batch*p.seq+127)/128;
        if (schedule==B200MlpLoaderSchedule::Rows128Dual)
            dual128_mlp<true><<<blocks,dual_threads,dual_bytes,stream>>>(p,tape,maps);
        else dual128_mlp<false><<<blocks,dual_threads,dual_bytes,stream>>>(p,tape,maps);
        return cudaGetLastError();
    }
#endif
    return with_loader(schedule,[&](auto g, auto s, auto m) {
        constexpr int G=decltype(g)::value, S=decltype(s)::value, M=decltype(m)::value;
        constexpr int tile_rows = M >= 3 ? 128 : rows;
        const int blocks = (p.batch*p.seq+tile_rows-1)/tile_rows;
        const int bytes=loader_launch_bytes<G,S,M>(schedule);
        loader_fused<G,S,M><<<blocks,loader_threads,bytes,stream>>>(p,tape,maps);
        return cudaGetLastError();
    });
}

cudaError_t b200_mlp_loader_resources(B200MlpLoaderSchedule schedule, cudaFuncAttributes* attr,
                                      int* blocks_per_sm, int* block_threads, int* dynamic_bytes) {
    using namespace mlp_pipe;
#ifdef HUTTER_B200_MLP_DUAL128
    if (is_dual128(schedule)) {
        auto kernel = schedule==B200MlpLoaderSchedule::Rows128Dual ? dual128_mlp<true> : dual128_mlp<false>;
        *block_threads=dual_threads;
        *dynamic_bytes=dual_bytes;
        auto rc = cudaFuncGetAttributes(attr,kernel);
        return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            blocks_per_sm,kernel,dual_threads,dual_bytes) : rc;
    }
#endif
    return with_loader(schedule,[&](auto g, auto s, auto m) {
        constexpr int G=decltype(g)::value, S=decltype(s)::value, M=decltype(m)::value;
        *block_threads=loader_threads;
        *dynamic_bytes=loader_launch_bytes<G,S,M>(schedule);
        const auto rc = cudaFuncGetAttributes(attr,loader_fused<G,S,M>);
        return rc == cudaSuccess ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            blocks_per_sm,loader_fused<G,S,M>,loader_threads,*dynamic_bytes) : rc;
    });
}
#ifdef HUTTER_B200_MLP_TRACE
#include "b200_mlp_issuer_trace.cuh"
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
#include "b200_mlp_half_trace_launch.cuh"
#endif
#endif

#ifdef HUTTER_B200_PREFIX_VISITS
cudaError_t configure_b200_prefix_mlp() {
    using namespace mlp_pipe;
    auto rc = b200_prefix::configure(prefix_mlp<false>,loader_bytes<2,0>,true);
    return rc == cudaSuccess ? b200_prefix::configure(prefix_mlp<true>,loader_bytes<2,0>,true) : rc;
}
cudaError_t launch_b200_prefix_mlp(const H100Visit& p, const H100VisitTape& tape, int sequences,
                                   B200PrefixPart part, cudaStream_t stream, unsigned long long* timestamps) {
    using namespace mlp_pipe;
    if (!b200_prefix::valid(p,sequences)) return cudaErrorInvalidValue;
    WeightMaps maps{};
    const auto rc = loader_maps(p,tape,maps);
    if (rc != cudaSuccess) return rc;
    const int grid = b200_prefix::count(p.batch*p.seq/rows,sequences*(b200_prefix::tokens/rows),part);
    constexpr int bytes = loader_bytes<2,0>;
    if (timestamps) prefix_mlp<true><<<grid,loader_threads,bytes,stream>>>(p,tape,maps,sequences,part,timestamps);
    else prefix_mlp<false><<<grid,loader_threads,bytes,stream>>>(p,tape,maps,sequences,part,nullptr);
    return cudaGetLastError();
}
#endif

#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_mlp.cuh"
#ifdef HUTTER_B200_HANDOFF_REFILL
#include "b200_mlp_early_refill.cuh"
#endif
#ifdef HUTTER_B200_MLP_HANDOFF16
#include "b200_mlp_handoff16.cuh"
#endif
#ifdef HUTTER_B200_MLP_WARP16
#include "b200_mlp_warp16.cuh"
#endif
#ifdef HUTTER_B200_MLP_WARP_SWEEP
#include "b200_mlp_warp_sweep.cuh"
#endif
#endif
