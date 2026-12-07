// Included inside mlp_pipe. Warp w can read TMEM row band w % 4.
// Four different bands must publish before a K32 slice can feed the down MMA.
template<class S>
__device__ __forceinline__ void warp16_publish_slice(
        S& s, const H100Visit& p, const H100VisitTape& tape, int first,
        int panel, uint32_t tmem, int part, uint64_t* published) {
    const int ticket = panel * down_parts + part;
    if (panel) wait_bar(&s.down_done[ticket - down_parts], 0);
    activate_slice(s, p, tape, first, panel, tmem, part);
    asm volatile("tcgen05.fence::before_thread_sync; fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                     :: "r"(smem(&published[ticket])) : "memory");
}

template<class S>
__device__ __forceinline__ void warp16_publish_slices(
        S& s, const H100Visit& p, const H100VisitTape& tape, int first,
        uint32_t tmem, uint64_t* published) {
    static_assert(S::tile_rows == 64 && down_parts == 4 && S::retire_slices == 1);
    const int warp = threadIdx.x / 32;
    #pragma unroll 1
    for (int panel = 0; panel < panels; ++panel) {
        wait_bar(&s.up_done[(panel + 1) * up_parts - 1], 0);
        warp16_publish_slice(s, p, tape, first, panel, tmem, warp / 4, published);
        // Warps 12 and 13 already supply bands 0 and 1 for slice 3. Reuse
        // warps 10 and 11 to finish that slice without delaying slices 0 and 1.
        if (warp == 10 || warp == 11)
            warp16_publish_slice(s, p, tape, first, panel, tmem, 3, published);
    }
}
