// Included inside mlp_pipe. The 128-row up panels occupy columns 256..511.
// Down owns columns 0..255, either as one M128 accumulator or as two
// M64 accumulators packed into the low and high 16 lanes of each 32-lane band.
template<bool SplitDown, class S>
__device__ __forceinline__ void issue_weight_rows(S& s, const WeightMaps& maps, uint32_t tmem,
                                                 uint64_t* published) {
    constexpr int down_rows = SplitDown ? 64 : 128;
    constexpr uint32_t idesc = (1u<<4) | (1u<<7) | (1u<<10) | ((WIDTH/8)<<17) | ((down_rows/16)<<24);
    project_up_groups<2,0>(s,0,tmem);
    #pragma unroll 1
    for (int panel=0; panel<panels; ++panel) {
        if (panel+1 < panels) project_up_groups<2,0>(s,panel+1,tmem);
        #pragma unroll
        for (int part=0; part<down_parts; ++part) {
            const int ticket = panel*down_parts+part, slot = ticket%2;
            wait_bar(&published[ticket],0);
            wait_bar(&s.down_ready[slot],(ticket/2)&1);
            #pragma unroll
            for (int k=0; k<slice; k+=16) {
                const auto b = descriptor<64>(&s.down_weight[slot][0][k]);
                #pragma unroll
                for (int half=0; half<(SplitDown ? 2 : 1); ++half) {
                    const auto a = descriptor<64>(&s.activated[part][half*64*slice+k]);
                    const uint32_t dst = tmem + (half*16u<<16);
                    asm volatile("{ .reg .pred acc; setp.ne.u32 acc,%4,0; "
                                 "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},acc; }"
                                 :: "r"(dst), "l"(a), "l"(b), "r"(idesc),
                                    "r"(unsigned(ticket!=0 || k!=0)), "r"(0u) : "memory");
                }
            }
            commit(&s.down_done[ticket]);
        }
    }
}

#ifdef HUTTER_B200_MLP_HALF_READY
template<int Half, class S, class Record>
__device__ __forceinline__ void publish_row_half(S& s, const H100Visit& p, const H100VisitTape& tape,
                                                 int first, int panel, uint32_t tmem, int part,
                                                 uint64_t* published, Record* record) {
    const int ticket = panel*down_parts+part;
    activate_slice<Half,true>(s,p,tape,first,panel,tmem,part);
    asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!(threadIdx.x & 31))
        b200_half_trace::arrive<Half>(published+2*ticket+Half,record,ticket,(threadIdx.x/32)%4);
}

template<class S, class Record>
__device__ __forceinline__ void publish_half_slices(S& s, const H100Visit& p, const H100VisitTape& tape,
                                                    int first, uint32_t tmem, uint64_t* published, Record* record) {
    const int first_part = (threadIdx.x/128)*2;
    #pragma unroll 1
    for (int panel=0; panel<panels; ++panel) {
        wait_bar(&s.up_done[(panel+1)*(up_parts/2)-1],0);
        #pragma unroll
        for (int i=0; i<2; ++i) {
            const int part=first_part+i;
            if (panel) wait_bar(&s.down_done[(panel-1)*down_parts+part],0);
            publish_row_half<0>(s,p,tape,first,panel,tmem,part,published,record);
            publish_row_half<1>(s,p,tape,first,panel,tmem,part,published,record);
        }
    }
}

template<int Half, class S, class Record>
__device__ __forceinline__ void issue_row_half(S& s, uint32_t tmem, int ticket, int part, Record* record) {
    constexpr uint32_t idesc=(1u<<4)|(1u<<7)|(1u<<10)|((WIDTH/8)<<17)|(4u<<24);
    const uint32_t dst=tmem+(Half*16u<<16);
    #pragma unroll
    for (int k=0; k<slice; k+=16) {
        const auto a=descriptor<64>(&s.activated[part][Half*64*slice+k]);
        const auto b=descriptor<64>(&s.down_weight[ticket%2][0][k]);
        const uint64_t before=k==0 ? b200_half_trace::begin(record,ticket) : 0;
        asm volatile("{ .reg .pred acc; setp.ne.u32 acc,%4,0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},acc; }"
                     :: "r"(dst),"l"(a),"l"(b),"r"(idesc),"r"(unsigned(ticket!=0 || k!=0)),"r"(0u) : "memory");
        if (k==0) b200_half_trace::issued<Half>(record,ticket,before);
    }
}

template<bool Early, class S, class Record>
__device__ __forceinline__ void issue_half_slices(S& s, uint32_t tmem, uint64_t* published, Record* record) {
    project_up_groups<2,0>(s,0,tmem);
    #pragma unroll 1
    for (int panel=0; panel<panels; ++panel) {
        if (panel+1 < panels) project_up_groups<2,0>(s,panel+1,tmem);
        #pragma unroll
        for (int part=0; part<down_parts; ++part) {
            const int ticket=panel*down_parts+part;
            wait_bar(&published[2*ticket],0);
            wait_bar(&s.down_ready[ticket%2],(ticket/2)&1);
            if constexpr (!Early) wait_bar(&published[2*ticket+1],0);
            issue_row_half<0>(s,tmem,ticket,part,record);
            if constexpr (Early) wait_bar(&published[2*ticket+1],0);
            issue_row_half<1>(s,tmem,ticket,part,record);
            // The weight and activation slots can be reused only after both halves consume them.
            commit(&s.down_done[ticket]);
        }
    }
}
#endif
