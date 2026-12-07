// Included in mlp_pipe for the 64-token block-size sweep.
template<int WorkerWarps, class S>
__device__ __forceinline__ void sweep_normalize(S& s, const H100Visit& p,
                                               const H100VisitTape& tape, int first) {
    static_assert(S::tile_rows == 64 && WorkerWarps >= 4);
    constexpr int norm_warps = WorkerWarps < 8 ? WorkerWarps : 8;
    if (threadIdx.x / 32 < norm_warps)
        stage_layernorm_fwd<true,true,true,false,64,norm_warps,false,true,true,64>(
            p.mid,p.ln2_w,p.ln2_b,tape.ln2,tape.mean2,tape.rstd2,p.batch*p.seq,true,first,&s.x[0][0][0]);
}

template<int WorkerWarps>
__device__ __forceinline__ void sweep_output(const H100Visit& p, int first, uint32_t tmem,
                                            const uint64_t* down_done) {
    const int warp = threadIdx.x / 32;
    if (warp < 8) output_prefetched<4>(p,first,tmem,down_done,warp);
    if constexpr (WorkerWarps < 8) {
        // A missing upper-half writer is covered by the warp that owns the
        // same TMEM row band and has already written the lower 128 columns.
        if (warp < 4 && warp + 4 >= WorkerWarps)
            output_prefetched<4>(p,first,tmem,down_done,warp+4);
    }
}
