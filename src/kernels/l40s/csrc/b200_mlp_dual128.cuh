// Included inside mlp_pipe. Even and odd hidden panels have independent weight
// loaders, GELU workers and up accumulators. A single issuer owns the down sum.
struct alignas(1024) DualLane {
    Bf up_weight[2][hidden_panel][slice];
    Bf down_weight[1][WIDTH][slice];
    Bf activated[down_parts][128*slice];
    uint64_t up_ready[2], down_ready[1];
};

struct alignas(1024) DualState {
    Bf x[WIDTH/64][128][64];
    DualLane lane[2];
    uint64_t norm_done, up_complete[panels], up_consumed[panels*up_parts];
    uint64_t published[panels*down_parts], down_complete[panels*down_parts];
    uint32_t tmem;
};

constexpr int dual_threads = workers + 3*32;
constexpr int dual_bytes = sizeof(DualState) + alignof(DualState) - 1;
static_assert(dual_bytes <= 227*1024);

#include "b200_mlp_dual_weights.cuh"
#include "b200_mlp_dual_workers.cuh"

template<bool Up>
__device__ __forceinline__ bool dual_ready(DualState& s, int stream, int local) {
    constexpr int parts = Up ? up_parts : down_parts;
    if (local == (panels/2)*parts) return false;
    const int ticket = dual_weight_ticket<Up>(stream,local);
    auto& lane = s.lane[stream];
    if constexpr (Up) {
        // Before reusing one of the two up accumulators, all four worker
        // warps must have read the last fragment for the previous panel.
        if (local >= parts && local%parts == 0 &&
            !retired(&s.published[(ticket/parts-1)*down_parts-1])) return false;
        return phase_ready(&lane.up_ready[local%2], (local/2)&1);
    } else {
        return retired(&s.published[ticket]) && phase_ready(&lane.down_ready[0], local&1);
    }
}

template<bool Up>
__device__ __forceinline__ void dual_issue(DualState& s, int stream, int local, bool accumulated) {
    constexpr int parts = Up ? up_parts : down_parts;
    const int ticket = dual_weight_ticket<Up>(stream,local);
    const int part = local%parts;
    auto& lane = s.lane[stream];
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    #pragma unroll
    for (int k=0; k<slice; k+=16) {
        if constexpr (Up) {
            const int xk = part*slice+k;
            mma<hidden_panel>(s.tmem+WIDTH+stream*hidden_panel, descriptor<128>(&s.x[xk/64][0][xk%64]),
                              descriptor<64>(&lane.up_weight[local%2][0][k]), xk!=0);
        } else {
            mma<WIDTH>(s.tmem, descriptor<64>(&lane.activated[part][k]),
                       descriptor<64>(&lane.down_weight[0][0][k]), accumulated || k!=0);
        }
    }
    if constexpr (Up) {
        commit(&s.up_consumed[ticket]);
        if (part==parts-1) commit(&s.up_complete[ticket/parts]);
    } else commit(&s.down_complete[ticket]);
}

template<bool ChooseReady>
__device__ __forceinline__ void dual_schedule(DualState& s) {
    wait_bar(&s.norm_done,0);
    if constexpr (ChooseReady) {
        int up[2]{}, down[2]{};
        int preferred = 0;
        while (down[0]+down[1] < panels*down_parts) {
            #pragma unroll
            for (int turn=0; turn<2; ++turn) {
                const int stream = preferred ^ turn;
                if (dual_ready<false>(s,stream,down[stream])) {
                    dual_issue<false>(s,stream,down[stream],down[0]+down[1]!=0);
                    ++down[stream];
                } else if (dual_ready<true>(s,stream,up[stream])) {
                    dual_issue<true>(s,stream,up[stream],false);
                    ++up[stream];
                } else continue;
                preferred = stream^1;
                break;
            }
        }
    } else {
        for (int pair=0; pair<panels/2; ++pair) {
            // Same loads, workers, barriers and matmuls as the ready scheduler.
            // Alternate the independent K32 up tiles, then consume the pair in
            // model order so the fixed control preserves the reference down sum.
            for (int part=0; part<up_parts; ++part) {
                const int local = pair*up_parts+part;
                for (int stream=0; stream<2; ++stream) {
                    while (!dual_ready<true>(s,stream,local)) {}
                    dual_issue<true>(s,stream,local,false);
                }
            }
            for (int stream=0; stream<2; ++stream)
                for (int part=0; part<down_parts; ++part) {
                    const int local = pair*down_parts+part;
                    while (!dual_ready<false>(s,stream,local)) {}
                    dual_issue<false>(s,stream,local,pair!=0 || stream!=0 || part!=0);
                }
        }
    }
}

template<bool ChooseReady>
__global__ __launch_bounds__(dual_threads,1) void dual128_mlp(
        H100Visit p, H100VisitTape tape, const __grid_constant__ WeightMaps maps) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<DualState*>((reinterpret_cast<uintptr_t>(raw)+1023) & ~uintptr_t(1023));
    const int tid = threadIdx.x;
    if (tid==0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" :: "r"(smem(&s.norm_done)) : "memory");
    if (tid<panels) init_bar(&s.up_complete[tid]);
    if (tid<panels*up_parts) init_bar(&s.up_consumed[tid]);
    if (tid<panels*down_parts) {
        init_bar(&s.down_complete[tid]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 4;" :: "r"(smem(&s.published[tid])) : "memory");
    }
    if (tid<4) init_bar(&s.lane[tid/2].up_ready[tid%2]);
    if (tid<2) init_bar(&s.lane[tid].down_ready[0]);
    if (tid<32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" :: "r"(smem(&s.tmem)) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const int first = blockIdx.x*128;
    if (tid<workers) {
        stage_layernorm_fwd<true,true,true,false,128,8,false,true,true,128>(
            p.mid,p.ln2_w,p.ln2_b,tape.ln2,tape.mean2,tape.rstd2,p.batch*p.seq,true,first,&s.x[0][0][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (tid%32==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem(&s.norm_done)) : "memory");
        dual_publish(s,p,tape,first,s.tmem,tid/128);
        wait_bar(&s.down_complete[(panels-1)*down_parts-1],0);
        wait_bar(&s.down_complete[panels*down_parts-1],0);
        output<0,false>(p,first,s.tmem);
        output<1,false>(p,first,s.tmem);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    } else if (tid==workers) dual_schedule<ChooseReady>(s);
    else if (tid==workers+32 || tid==workers+64) dual_weight_loader(s,maps,(tid-workers-32)/32);
    __syncthreads();
    if (tid<32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;"
                     :: "r"(s.tmem) : "memory");
}

inline bool is_dual128(B200MlpLoaderSchedule schedule) {
    return schedule==B200MlpLoaderSchedule::Rows128Dual || schedule==B200MlpLoaderSchedule::Rows128DualFixed;
}
