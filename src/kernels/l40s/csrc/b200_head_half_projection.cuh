// Each cluster owns 128 tokens by 256 output channels. Its four CTAs
// partition both dimensions, so each only gathers half of each peer head.
constexpr int head_half_rows = q_rows / 2, head_half_cols = WIDTH / 2;
struct alignas(1024) HeadHalfProjection {
    Bf first_weight[head_half_cols * HEAD_DIM];
    uint64_t ready[2], done[HEADS];
};
static_assert(head_half_rows == 64 && head_half_cols == 128);
static_assert(sizeof(HeadHalfProjection) == sizeof(HeadProjection));
static_assert(sizeof(Shared<true>::v) == sizeof(HeadHalfProjection::first_weight));
static_assert(sizeof(Shared<true>::k[0]) == head_half_rows * HEAD_DIM * sizeof(Bf));

template<bool LocalFirst>
__device__ __forceinline__ int half_panel_head(int rank, int step) {
    return LocalFirst ? (rank + step) & (HEADS - 1) : step;
}

template<bool LocalFirst>
__device__ __forceinline__ void head_half_weight(Bf* dest, HeadHalfProjection& out,
                                                   const CUtensorMap* map, int rank, int step) {
    auto* ready = out.ready + (step & 1);
    expect(ready, sizeof(out.first_weight));
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(addr(dest)), "l"(map), "r"(half_panel_head<LocalFirst>(rank,step) * HEAD_DIM),
                    "r"((rank % 2) * head_half_cols), "r"(addr(ready)) : "memory");
}

template<bool LocalFirst>
__device__ __forceinline__ void head_half_projection_begin(HeadHalfProjection& out,
                                                            const CUtensorMap* map, int rank) {
    if (threadIdx.x == 0) {
        init(out.ready); init(out.ready + 1);
        #pragma unroll
        for (int i = 0; i < HEADS; ++i) init(out.done + i);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        head_half_weight<LocalFirst>(out.first_weight,out,map,rank,0);
    }
}

template<bool LocalFirst>
__device__ __forceinline__ void head_half_weights_resume(Shared<true>& s, HeadHalfProjection& out,
                                                         const CUtensorMap* map, int rank) {
    // The last PV has retired. Overlap the second weight transfer into its
    // former V buffer with the attention workers formatting the context.
    if (threadIdx.x == 0)
        head_half_weight<LocalFirst>(reinterpret_cast<Bf*>(&s.v),out,map,rank,1);
}

__device__ __forceinline__ void head_half_mma(unsigned tmem, const Bf* a, const Bf* b,
                                              bool accumulate, uint64_t* done) {
    constexpr unsigned idesc = (1u<<4) | (1u<<7) | (1u<<10) |
                               ((head_half_cols/8)<<17) | ((head_half_rows/16)<<24);
    #pragma unroll
    for (int k = 0; k < HEAD_DIM; k += 16)
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; "
                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
                     :: "r"(tmem), "l"(desc(a+k)), "l"(desc(b+k)), "r"(idesc),
                        "r"(unsigned(k != 0 || accumulate)), "r"(0u) : "memory");
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(addr(done)) : "memory");
}

template<bool LocalFirst>
__device__ __forceinline__ void head_half_project(const H100Visit& p, Shared<true>& s,
                                                  HeadHalfProjection& out, const CUtensorMap* map,
                                                  int rank, int first, unsigned tmem) {
    // Publish our context. LocalFirst can issue its first MMA without
    // touching peer shared memory, before waiting for the other heads.
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    const Bf* context = s.q + (rank / 2) * head_half_rows * HEAD_DIM;
    #pragma unroll
    for (int step = 0; step < HEADS; ++step) {
        const int head = half_panel_head<LocalFirst>(rank,step);
        const int slot = step & 1;
        auto* weight = slot ? reinterpret_cast<Bf*>(&s.v) : out.first_weight;
        if (step == (LocalFirst ? 1 : 0))
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (step >= 2) {
            wait(out.done + step - 2,0);
            if (threadIdx.x == 0) head_half_weight<LocalFirst>(weight,out,map,rank,step);
        }
        if (rank != head) {
            gather_head<head_half_rows>(s.k[slot],context,head);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
        // All remote reads are over at this point on the last iteration.
        // Allow peers to finish the last MMA and epilogue during this join.
        if (step == HEADS - 1)
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        if (threadIdx.x == 0) {
            wait(out.ready + slot,step / 2);
            head_half_mma(tmem,rank == head ? context : s.k[slot],weight,step != 0,out.done + step);
        }
    }
    head_output<true,true>(p,out,rank,first,tmem);
    asm volatile("tcgen05.fence::before_thread_sync; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    // The cluster arrival precedes head_output. It protects peer scratch,
    // while this local join protects TMEM from deallocation by warp 0 until
    // every epilogue warp has retired its final tcgen05.ld.
    __syncthreads();
}
