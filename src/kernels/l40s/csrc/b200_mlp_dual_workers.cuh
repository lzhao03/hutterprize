// Four warps own the activation slices for either the even or the odd panels.
// Each stream has its own TMEM up accumulator and shared GELU tiles.
template<class S>
__device__ __forceinline__ void dual_publish(S& s, const H100Visit& p, const H100VisitTape& tape,
                                              int first, uint32_t tmem, int stream) {
    #pragma unroll 1
    for (int panel = stream; panel < panels; panel += 2) {
        wait_bar(&s.up_complete[panel], 0);
        #pragma unroll
        for (int part = 0; part < down_parts; ++part) {
            const int ticket = panel * down_parts + part;
            if (panel >= 2) wait_bar(&s.down_complete[ticket - 2 * down_parts], 0);
            activate_slice<0>(s.lane[stream], p, tape, first, panel, tmem, part);
            activate_slice<1>(s.lane[stream], p, tape, first, panel, tmem, part);
            asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if ((threadIdx.x & 31) == 0) {
                // All four warps arrive on every part in order. The last
                // publication also releases the up accumulator for panel+2.
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                             :: "r"(smem(&s.published[ticket])) : "memory");
            }
        }
    }
}
