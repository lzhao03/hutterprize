#include "h100_kv_multicast_probe.cuh"
#include "flash_attn_stages.cuh"

#include <stdexcept>
#include <string>

namespace {
using namespace hutter_l40s;

constexpr int shared_bytes = 44032;
constexpr unsigned transaction_bytes = 2 * 64 * 64 * sizeof(__nv_bfloat16);

struct KvArguments {
    const __nv_bfloat16 *q, *k, *v, *dO;
    const float *lse, *delta;
    __nv_bfloat16 *dk, *dv;
    int batch, seq;
};

template <bool Multicast, bool PairSync>
struct TmaQueryTransfer {
    static_assert(!Multicast || PairSync);
    const CUtensorMap *q_map, *do_map;
    uint32_t barrier;

    __device__ int first_tile(int bh_count, int /*tile_count*/) const {
        // Each cluster gets one (batch, head) and two neighboring key tiles.
        const int cluster = blockIdx.x / 2;
        const int kv = 2 * (cluster / bh_count) + blockIdx.x % 2;
        return kv * bh_count + cluster % bh_count;
    }

    __device__ void load(int batch, int head, int kv, int query, int tile_count,
                         __nv_bfloat16* q_tile, __nv_bfloat16* do_tile) const {
        const int rank = kv & 1;
        const bool shared_query = PairSync && query > (kv & ~1) && ((kv & ~1) + 1 < tile_count);
        const int bh = batch * HEADS + head;
        const int row = query * 64;
        // Each recipient declares its own expected byte count before the leader issues.
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(barrier), "r"(transaction_bytes) : "memory");
        }
        if constexpr (PairSync) {
            if (shared_query) cooperative_groups::this_cluster().sync();
        }
        if (threadIdx.x == 0) {
            const uint32_t q_dest = smem_u32(q_tile), do_dest = smem_u32(do_tile);
            if (Multicast && shared_query) {
                if (rank == 0) {
                    constexpr uint16_t recipients = 3;
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                        "[%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(q_dest), "l"(q_map), "r"(0), "r"(row), "r"(bh), "r"(barrier), "h"(recipients)
                        : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                        "[%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                        :: "r"(do_dest), "l"(do_map), "r"(0), "r"(head), "r"(row), "r"(batch),
                           "r"(barrier), "h"(recipients) : "memory");
                }
            } else {
                asm volatile(
                    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {%2, %3, %4}], [%5];"
                    :: "r"(q_dest), "l"(q_map), "r"(0), "r"(row), "r"(bh), "r"(barrier) : "memory");
                asm volatile(
                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                    "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                    :: "r"(do_dest), "l"(do_map), "r"(0), "r"(head), "r"(row), "r"(batch),
                       "r"(barrier) : "memory");
            }
        }
        // Each block advances its own phase, including the lower key's private diagonal.
        const unsigned phase = (query - kv) & 1;
        asm volatile(
            "{ .reg .pred done; wait_tile: "
            "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1; "
            "@!done bra.uni wait_tile; }"
            :: "r"(barrier), "r"(phase) : "memory");
    }
};

template <bool Multicast, bool PairSync = Multicast>
__global__ __launch_bounds__(128) void hopper_kv_tma(
    KvArguments args, const __grid_constant__ CUtensorMap q_map, const __grid_constant__ CUtensorMap do_map
) {
    extern __shared__ __align__(128) uint8_t storage[];
    // A 1024-byte-aligned row base gives TMA's 128B swizzle the same zero
    // XOR phase as swizzle_64(). The production stage puts K at smem+16.
    const uintptr_t k_base = (reinterpret_cast<uintptr_t>(storage) + 16 + 1023) & ~uintptr_t(1023);
    auto* smem = reinterpret_cast<uint8_t*>(k_base - 16);
    const uint32_t barrier = smem_u32(smem);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (PairSync) cooperative_groups::this_cluster().sync();
    else __syncthreads();
    TmaQueryTransfer<Multicast, PairSync> transfer{&q_map, &do_map, barrier};
    stage_flash_attn_bwd<false, false, false, true>(
        args.q, args.k, args.v, args.dO, args.lse, args.delta, nullptr, args.dk, args.dv,
        args.batch, args.seq, smem, nullptr, nullptr, nullptr, transfer);
    if constexpr (PairSync) cooperative_groups::this_cluster().sync();
}

__global__ __launch_bounds__(128) void hopper_kv_legacy(KvArguments args) {
    extern __shared__ __align__(128) uint8_t storage[];
    stage_flash_attn_bwd<false, false, true, true>(
        args.q, args.k, args.v, args.dO, args.lse, args.delta, nullptr, args.dk, args.dv,
        args.batch, args.seq, storage, nullptr, nullptr, nullptr);
}

template <size_t Rank>
void encode_map(CUtensorMap& map, const __nv_bfloat16* ptr, const cuuint64_t (&dims)[Rank],
                const cuuint64_t (&strides)[Rank - 1], const cuuint32_t (&box)[Rank]) {
    cuuint32_t steps[Rank];
    for (auto& step : steps) step = 1;
    const CUresult status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, Rank, const_cast<__nv_bfloat16*>(ptr),
        dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* detail = nullptr;
        cuGetErrorString(status, &detail);
        throw std::runtime_error(std::string("cuTensorMapEncodeTiled: ") + (detail ? detail : "unknown error"));
    }
}
}  // namespace

void prepare_kv_probe(KvProbe& p) {
    if (p.batch < 1 || p.seq < 1 || p.seq > hutter_l40s::MAX_CONTEXT)
        throw std::invalid_argument("Expected positive batch and context from 1 to 1024");
    const cuuint64_t t = p.seq, b = p.batch;
    constexpr cuuint64_t h = hutter_l40s::HEADS;
    const cuuint64_t q_dims[] = {64, t, b*h}, q_strides[] = {128, 128*t};
    const cuuint32_t q_box[] = {64, 64, 1};
    const cuuint64_t do_dims[] = {64, h, t, b}, do_strides[] = {128, 128*h, 128*h*t};
    const cuuint32_t do_box[] = {64, 1, 64, 1};
    encode_map(p.q_map, p.q, q_dims, q_strides, q_box);
    encode_map(p.do_map, p.dO, do_dims, do_strides, do_box);
    int device, sms, occupancy;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, hopper_kv_legacy, 128, shared_bytes) != cudaSuccess ||
        occupancy < 1) throw std::runtime_error("Cannot determine H100 K/V launch occupancy");
    p.legacy_grid = sms * occupancy;
}

cudaError_t launch_kv_probe(const KvProbe& p, int mode, __nv_bfloat16* dk, __nv_bfloat16* dv,
                            cudaStream_t stream) {
    const KvArguments args{p.q,p.k,p.v,p.dO,p.lse,p.delta,dk,dv,p.batch,p.seq};
    if (mode == 2) {
        hopper_kv_legacy<<<p.legacy_grid, 128, shared_bytes, stream>>>(args);
        return cudaGetLastError();
    }
    if (mode != 0 && mode != 1 && mode != 3) return cudaErrorInvalidValue;
    const int pairs = (p.seq + 127) / 128;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = 2;
    attribute.val.clusterDim.y = 1;
    attribute.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(2 * pairs * p.batch * hutter_l40s::HEADS);
    config.blockDim = dim3(128);
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    if (mode == 3) {
        return cudaLaunchKernelEx(&config, hopper_kv_tma<false, true>, args, p.q_map, p.do_map);
    }
    return mode == 1 ? cudaLaunchKernelEx(&config, hopper_kv_tma<true>, args, p.q_map, p.do_map) :
                       cudaLaunchKernelEx(&config, hopper_kv_tma<false>, args, p.q_map, p.do_map);
}
