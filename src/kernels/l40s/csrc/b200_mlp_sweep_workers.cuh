// The warps sharing a TMEM row band divide its four K32 slices round-robin.
// Each slice needs one publication from each of the four bands.
template<int WorkerWarps, class S>
__device__ __forceinline__ void sweep_publish_slices(
        S& s, const H100Visit& p, const H100VisitTape& tape, int first,
        uint32_t tmem, uint64_t* published) {
    static_assert(WorkerWarps >= 4 && WorkerWarps <= 10);
    static_assert(S::tile_rows == 64 && S::retire_slices == 1 && down_parts == 4);
    const int warp = threadIdx.x / 32;
    const int band = warp % 4;
    const int workers_in_band = WorkerWarps / 4 + (band < WorkerWarps % 4);
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        wait_bar(&s.up_done[(panel + 1) * up_parts - 1], 0);
        #pragma unroll 1
        for (int part = warp / 4; part < down_parts; part += workers_in_band) {
            const int ticket = panel * down_parts + part;
            if (panel) wait_bar(&s.down_done[ticket - down_parts], 0);
            activate_slice(s, p, tape, first, panel, tmem, part);
            asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if ((threadIdx.x & 31) == 0)
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(smem(&published[ticket])) : "memory");
        }
    }
}
