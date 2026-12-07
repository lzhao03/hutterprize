// Included at file scope after the native causal attention device body.
#include "b200_qkv_ready_api.cuh"
#define HUTTER_QKV_ROW_OWNER_BODY_ONLY
#include "b200_qkv_row_owner.cu"
#undef HUTTER_QKV_ROW_OWNER_BODY_ONLY

bool b200_qkv_ready_weight_map(const H100Visit&, CUtensorMap&);

namespace {
namespace qkv_ready {
constexpr int sequences = 32, qkv_per_seq = 16, queries_per_seq = 8;
constexpr int producers = sequences*qkv_per_seq, workers = qkv_ready_owner::owner_threads;
constexpr int scratch_bytes = qkv_ready_owner::owner_smem;
static_assert(HEADS == 4 && queries_per_seq*HEADS == 32 && shared_bytes<true> <= scratch_bytes);

// One bit per QKV tile; the acq_rel RMWs form a transitive chain across all
// publishers for this sequence, including out-of-order tile completion.
__device__ __forceinline__ void publish(int tile, unsigned* done, unsigned* ready) {
    const unsigned sequence = tile/qkv_per_seq, bit = 1u << (tile%qkv_per_seq);
    unsigned before;
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0,[%1],%2;" : "=r"(before)
                 : "l"(done+sequence), "r"(bit) : "memory");
    const int first = (__ffs(~before)-1)/2;
    const int limit = (__ffs(~(before|bit))-1)/2;
    if (limit > first) {
        // 4 bits (one per head) per newly complete 128-token causal prefix.
        const unsigned mask = (~0u << (first*HEADS)) & (~0u >> (32-limit*HEADS));
        asm volatile("atom.acq_rel.gpu.global.or.b32 _,[%0],%1;"
                     :: "l"(ready+sequence), "r"(mask) : "memory");
    }
}

// One warp scans the 32 sequence masks in parallel. Contention can lose a
// claim, in which case it immediately searches again. It never spins waiting
// for a producer. A publisher remains a worker until its ready work is drained.
__device__ __forceinline__ int claim(unsigned* cursor, unsigned* ready) {
    const int lane = threadIdx.x % 32;
    const int sequence = (blockIdx.x + lane) % sequences;
    while (true) {
        unsigned bits;
        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(bits) : "l"(ready+sequence) : "memory");
        const unsigned candidates = __ballot_sync(0xffffffffu,bits != 0);
        if (!candidates) {
            int next = lane == 0 ? int(atomicAdd(cursor,1u)) : 0;
            next = __shfl_sync(0xffffffffu,next,0);
            return next < producers ? next : -1;
        }
        const int leader = __ffs(candidates)-1;
        int job = -1;
        if (lane == leader) {
            const int index = 31-__clz(bits);
            const unsigned mask = 1u << index;
            unsigned old;
            asm volatile("atom.acq_rel.gpu.global.and.b32 %0,[%1],%2;" : "=r"(old)
                         : "l"(ready+sequence), "r"(~mask) : "memory");
            if (old & mask) {
                const int group = index/HEADS, head = index%HEADS;
                job = producers + (queries_per_seq-1-group)*sequences*HEADS + sequence*HEADS + head;
            }
        }
        job = __shfl_sync(0xffffffffu,job,leader);
        if (job >= 0) return job;
    }
}

__device__ __forceinline__ unsigned long long timestamp() {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
    return v;
}

template<bool Trace>
__global__ __launch_bounds__(workers,2) void fused(H100Visit p, H100VisitTape tape,
        const __grid_constant__ CUtensorMap weights, const __grid_constant__ Maps attention,
        unsigned* scratch, unsigned long long* trace) {
    __shared__ unsigned allocation;
    __shared__ int picked;
    if (threadIdx.x < 32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;"
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(addr(&allocation)) : "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tmem = allocation;
    unsigned* done = scratch+1;
    unsigned* ready = done+sequences;
    while (true) {
        if (threadIdx.x < 32) {
            const int next = claim(scratch,ready);
            if (threadIdx.x == 0) picked = next;
        }
        __syncthreads();
        const int job = picked;
        if (job < 0) break;
        if constexpr (Trace) if (threadIdx.x == 0) trace[2*job] = timestamp();
        if (job < producers) {
            qkv_ready_owner::row_owner_body<false,false,true>(p,tape,weights,job*64,tmem);
            // Bridge generic Q/K/V output stores to TMA's async proxy on each
            // writing thread, then carry their visibility through the publisher.
            asm volatile("fence.proxy.async.global;" ::: "memory");
            __syncthreads();
            if (threadIdx.x == 0) {
                if constexpr (Trace) trace[2*job+1] = timestamp();
                publish(job,done,ready);
            }
        } else {
            if (threadIdx.x == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
            if (threadIdx.x < 256)
                run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,true,
                                       false,false,false,false>(p,tape,attention,nullptr,job-producers,tmem);
            if constexpr (Trace) if (threadIdx.x == 0) trace[2*job+1] = timestamp();
        }
        // All nine warps have finished with the aliased scratch and picked.
        __syncthreads();
    }
    if (threadIdx.x < 32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,256;"
                     :: "r"(tmem) : "memory");
}
} // namespace qkv_ready
} // namespace

int b200_qkv_ready_scratch_words(int batch) { return 1+2*batch; }

cudaError_t configure_b200_qkv_ready() {
    using namespace qkv_ready;
    for (auto kernel : {fused<false>,fused<true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,scratch_bytes);
        if (rc != cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

cudaError_t b200_qkv_ready_resources(bool traced, int* grid, int* threads, int* smem,
                                     int* registers, int* occupancy) {
    using namespace qkv_ready;
    const auto kernel = traced ? fused<true> : fused<false>;
    int device = 0, sms = 0;
    cudaFuncAttributes attr{};
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    rc = cudaFuncGetAttributes(&attr,kernel);
    if (rc != cudaSuccess) return rc;
    *grid = 2*sms; *threads = workers; *smem = scratch_bytes; *registers = attr.numRegs;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(occupancy,kernel,workers,scratch_bytes);
}

cudaError_t launch_b200_qkv_ready(const H100Visit& p, const H100VisitTape& tape, unsigned* scratch,
                                  unsigned long long* trace, cudaStream_t stream) {
    using namespace qkv_ready;
    if (p.batch != sequences || p.seq != 1024 || !scratch) return cudaErrorInvalidValue;
    Maps attention{};
    CUtensorMap weights{};
    if (!b200_qkv_ready_weight_map(p,weights) || !prepare_maps(p,tape,attention)) return cudaErrorInvalidValue;
    int device, sms;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if (rc != cudaSuccess) return rc;
    if (trace) fused<true><<<2*sms,workers,scratch_bytes,stream>>>(p,tape,weights,attention,scratch,trace);
    else fused<false><<<2*sms,workers,scratch_bytes,stream>>>(p,tape,weights,attention,scratch,nullptr);
    return cudaGetLastError();
}
