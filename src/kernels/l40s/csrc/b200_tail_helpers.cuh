#include "b200_tail_helpers_api.cuh"
#include <cooperative_groups.h>

namespace {
namespace tail_helpers {
constexpr int threads = 256;
constexpr int half_keys = 8;
static_assert(q_rows == 128 && kv_rows == 64 && HEAD_DIM == 64);

__device__ __forceinline__ unsigned long long wall_time() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

struct PartialState {
    float numerator[q_rows][HEAD_DIM], maximum[q_rows], sum[q_rows];
};
static_assert(sizeof(PartialState) <= sizeof(Shared<true>));

template<bool Trace, bool Listed>
struct HalfKeys {
    static constexpr bool partial = true;
    int first, end;
    bool helper;
    unsigned long long* times;

    __device__ __forceinline__ void seed_empty_rows(int row0, float (&maximum)[2]) const {
        if constexpr (Listed) {
            // The first 64 queries cannot see any keys in the suffix [64,128).
            // A finite seed makes exp(-inf - seed) zero for this empty half.
            #pragma unroll
            for (int r = 0; r < 2; ++r)
                if (row0+8*r < first*kv_rows) maximum[r] = 0.f;
        }
    }

    __device__ __forceinline__ void finish(const H100Visit& p, const H100VisitTape& tape,
            Shared<true>& s, int bh, int qbase, int row, int col, unsigned tmem, unsigned row_addr,
            const float (&maximum)[2], const float (&sum)[2]) const {
        const auto cluster = cooperative_groups::this_cluster();
        // The final PV and all TMA loads have finished. The helper's operand
        // buffers can hold its FP32 softmax state until the owner reads it.
        auto& local = *reinterpret_cast<PartialState*>(&s);
        if (helper) {
            if (col == 0) {
                local.maximum[row] = maximum[0]; local.maximum[row+8] = maximum[1];
                local.sum[row] = sum[0]; local.sum[row+8] = sum[1];
            }
            #pragma unroll
            for (int k = 0; k < HEAD_DIM/8; k += 2) {
                LaneScores out[2];
                read_two_lane_scores(row_addr+64+8*k,out[0],out[1]);
                wait_ld();
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                        *reinterpret_cast<float2*>(&local.numerator[row+8*r][8*(k+i)+col]) =
                            make_float2(out[i].x[2*r],out[i].x[2*r+1]);
                }
            }
        }
        if constexpr (Trace) {
            __syncthreads();
            if (threadIdx.x == 0) times[helper ? 3 : 1] = wall_time();
        }
        cluster.sync();
        if (!helper) {
            if constexpr (Trace) if (threadIdx.x == 0) times[5] = wall_time();
            const auto* other = cluster.map_shared_rank(&local, 1);
            float a[2], b[2], inv[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int pos = row+8*r;
                const float peer_max = other->maximum[pos];
                const float peer_sum = other->sum[pos];
                const bool empty = Listed && peer_sum == 0.f;
                const float top = empty ? maximum[r] : fmaxf(maximum[r],peer_max);
                a[r] = expf(maximum[r]-top);
                b[r] = empty ? 0.f : expf(peer_max-top);
                const float z = sum[r]*a[r] + peer_sum*b[r];
                inv[r] = 1.f/z;
                if (col == 0) stcg_f32(tape.lse+bh*p.seq+qbase+pos,top+logf(z));
            }
            #pragma unroll
            for (int k = 0; k < HEAD_DIM/8; k += 2) {
                LaneScores out[2];
                read_two_lane_scores(row_addr+64+8*k,out[0],out[1]);
                wait_ld();
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int channel = 8*(k+i)+col;
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int pos = row+8*r;
                        const auto peer = *reinterpret_cast<const float2*>(&other->numerator[pos][channel]);
                        const float x = (out[i].x[2*r]*a[r] + peer.x*b[r])*inv[r];
                        const float y = (out[i].x[2*r+1]*a[r] + peer.y*b[r])*inv[r];
                        auto* dst = p.attn + ((bh/HEADS*p.seq + qbase+pos)*WIDTH + bh%HEADS*HEAD_DIM);
                        stcg_u32(dst+channel,pack_bf16x2(x,y));
                    }
                }
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        cluster.sync(); // Keep the helper's DSM alive until the owner finishes all remote reads.
        release_tmem<128>(tmem);
        if constexpr (Trace) if (!helper && threadIdx.x == 0) times[4] = wall_time();
    }
};

template<bool Split, bool Trace, bool Listed>
__global__ __launch_bounds__(threads) void attention(H100Visit p, H100VisitTape tape,
        const __grid_constant__ Maps maps, int offset, const int* logical_jobs, unsigned long long* trace) {
    const int ordinal = (Split ? blockIdx.x/2 : blockIdx.x) + offset;
    const int job = Listed ? logical_jobs[ordinal] : ordinal;
    unsigned long long* times = nullptr;
    if constexpr (Trace) times = trace + 6*job;
    if constexpr (Split) {
        const bool helper = cooperative_groups::this_cluster().block_rank() == 1;
        if constexpr (Trace) if (threadIdx.x == 0) times[helper ? 2 : 0] = wall_time();
        // A query group covers 128 rows, exactly twice a K/V tile. In native
        // long-query-first order, the two equal parts range from 8 to 1 tiles.
        const int length = Listed ? p.seq/q_rows - job/(p.batch*HEADS) : half_keys;
        const int first = helper ? length : 0;
        // Each half begins with an independent max, denominator and numerator.
        // No inter-CTA synchronization is needed before both halves finish.
        const HalfKeys<Trace,Listed> keys{first, first+length, helper, times};
        run_four_lanes_per_row<true,true,true,true,true>(p,tape,maps,nullptr,job,0,nullptr,nullptr,keys);
    } else {
        if constexpr (Trace) if (threadIdx.x == 0) times[0] = wall_time();
        run_four_lanes_per_row<true,true,true,true,true>(p,tape,maps,nullptr,job);
        if constexpr (Trace) if (threadIdx.x == 0) times[4] = wall_time();
    }
}
template<bool Listed>
cudaError_t launch(const H100Visit& p, const H100VisitTape& tape, int selected, bool selected_grid,
                   bool split, const int* logical_jobs, unsigned long long* trace, cudaStream_t stream) {
    if (p.batch != 32 || p.seq != 2*half_keys*kv_rows || (Listed && !logical_jobs))
        return cudaErrorInvalidValue;
    const int jobs = p.batch*HEADS*(p.seq/q_rows);
    if (selected < 0 || selected > (Listed ? jobs : p.batch*HEADS)) return cudaErrorInvalidValue;
    const int count = selected_grid ? selected : jobs-selected;
    if (count == 0) return cudaSuccess;
    Maps maps{};
    if (!prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    split = selected_grid && split;
    const auto kernel = split
        ? (trace ? attention<true,true,Listed> : attention<true,false,Listed>)
        : (trace ? attention<false,true,Listed> : attention<false,false,Listed>);
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(count*(split ? 2 : 1));
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = shared_bytes<true>;
    config.stream = stream;
    cudaLaunchAttribute attr{};
    if (split) {
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2,1,1};
        config.attrs = &attr;
        config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config,kernel,p,tape,maps,selected_grid ? 0 : selected,logical_jobs,trace);
}
} // namespace tail_helpers
} // namespace

cudaError_t configure_b200_tail_helpers() {
    using namespace tail_helpers;
    for (const auto k : {attention<true,true,false>, attention<true,false,false>,
                         attention<false,true,false>, attention<false,false,false>,
                         attention<true,true,true>, attention<true,false,true>,
                         attention<false,true,true>, attention<false,false,true>}) {
        const auto rc = cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t launch_b200_tail_helpers(const H100Visit& p, const H100VisitTape& tape, int selected,
                                    bool selected_grid, bool split, unsigned long long* trace, cudaStream_t stream) {
    return tail_helpers::launch<false>(p,tape,selected,selected_grid,split,nullptr,trace,stream);
}

cudaError_t launch_b200_tail_helpers_list(const H100Visit& p, const H100VisitTape& tape, int selected,
                                         bool selected_grid, bool split, const int* logical_jobs,
                                         unsigned long long* trace, cudaStream_t stream) {
    return tail_helpers::launch<true>(p,tape,selected,selected_grid,split,logical_jobs,trace,stream);
}
