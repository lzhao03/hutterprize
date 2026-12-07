// Included inside mlp_pipe. Four warps own the 64 rows of each K32 activation tile.
template<bool Handoff16 = false, class S>
__device__ __forceinline__ void publish_slices(S& s, const H100Visit& p, const H100VisitTape& tape,
                                              int first, uint32_t tmem, uint64_t* published) {
    const int first_part = (threadIdx.x/128)*2;
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        wait_bar(&s.up_done[(panel+1)*(up_parts/S::retire_slices)-1],0);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int part = first_part+i, ticket = panel*down_parts+part;
            // Only this physical K32 is about to be overwritten.
            if (panel) wait_bar(&s.down_done[ticket-down_parts],0);
            if constexpr (S::tile_rows == 128) {
                // The same four warps publish both row stripes of this K32 slice.
                activate_slice<0>(s,p,tape,first,panel,tmem,part);
                activate_slice<1>(s,p,tape,first,panel,tmem,part);
            } else if constexpr (Handoff16) {
                activate_slice<-1,false,true>(s,p,tape,first,panel,tmem,part,published + 2*ticket);
            } else activate_slice(s,p,tape,first,panel,tmem,part);
            if constexpr (!Handoff16) publish_activation(published + ticket);
        }
    }
}

__device__ __forceinline__ bool phase_ready(const uint64_t* bar, int phase) {
    uint32_t ready;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p,[%1],%2;"
                 "selp.u32 %0,1,0,p; }" : "=r"(ready) : "r"(smem(bar)), "r"(phase) : "memory");
    return ready;
}

template<bool Handoff16 = false, class S>
__device__ __forceinline__ void issue_down_slice(S& s, const WeightMaps& maps, uint32_t tmem,
                                                uint64_t* published, int panel, int part) {
    auto* ready = published + (panel*down_parts+part)*(Handoff16 ? 2 : 1);
    wait_bar(ready,0);
    project<false,true,false,true,false,Handoff16>(s,maps,panel,tmem,nullptr,part,nullptr,ready+1);
}

template<int SliceMode, bool Gap = false, bool Handoff16 = false, class S>
__device__ __forceinline__ void issue_slices(S& s, const WeightMaps& maps, uint32_t tmem,
                                           uint64_t* published, unsigned long long* record = nullptr) {
    constexpr int retire_slices = S::retire_slices;
    static_assert(SliceMode == 1 || retire_slices == 2);
    static_assert(!Handoff16 || SliceMode == 1);
    project_up_groups<retire_slices,0>(s,0,tmem);
    constexpr int groups = up_parts/retire_slices;
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        if constexpr (Gap) if (panel == 3) {
            // Same order as mode 1. Sample one up panel and its following four down slices.
            static_assert(SliceMode == 1);
            unsigned long long ticks[10]{};
            uint64_t up_wait = 0, down_wait = 0, publication = 0;
            ticks[9] = interval_clock();
            project_up_groups<retire_slices,0,true,false,true>(s,panel+1,tmem,&up_wait,0,ticks);
            #pragma unroll
            for (int part = 0; part < down_parts; ++part) {
                auto* ready = published + (panel*down_parts+part)*(Handoff16 ? 2 : 1);
                const auto begin = interval_clock();
                wait_bar(ready,0);
                const auto elapsed = interval_clock()-begin;
                publication += elapsed;
                unsigned long long stamp;
                project<false,true,true,true,true,Handoff16>(s,maps,panel,tmem,&down_wait,part,&stamp,ready+1,&publication);
                if (part == 0) { ticks[2] = stamp; ticks[7] = elapsed; ticks[8] = down_wait; }
                if (part == down_parts-1) ticks[3] = stamp;
            }
            ticks[4] = up_wait; ticks[5] = down_wait; ticks[6] = publication;
            #pragma unroll
            for (int f = 0; f < 10; ++f) record[f] = ticks[f];
            continue;
        }
        int part = 0;
        if constexpr (SliceMode == 1) {
            if (panel+1 < panels) project_up_groups<retire_slices,0>(s,panel+1,tmem);
        } else if (panel+1 < panels) {
            int group = 0;
            while (part < down_parts && group < groups) {
                const int down = panel*down_parts+part;
                if (retired(&published[down]) && phase_ready(&s.down_ready[down%2],(down/2)&1)) {
                    issue_down_slice(s,maps,tmem,published,panel,part++);
                    continue;
                }
                const int up = (panel+1)*up_parts+2*group;
                if (phase_ready(&s.up_ready[up%3],(up/3)&1)
                    && phase_ready(&s.up_ready[(up+1)%3],((up+1)/3)&1)) {
                    project_up_groups<2,0,false,true>(s,panel+1,tmem,nullptr,group++);
                }
            }
            for (; group < groups; ++group)
                project_up_groups<2,0,false,true>(s,panel+1,tmem,nullptr,group);
        }
        for (; part < down_parts; ++part)
            issue_down_slice<Handoff16>(s,maps,tmem,published,panel,part);
        // All publications have now been acquired. Every producer has
        // finished reading this up accumulator before panel+2 can overwrite it.
    }
}
