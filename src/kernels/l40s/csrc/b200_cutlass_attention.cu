#include "h100_visit_reference.cuh"

#include "cute/tensor.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "device/fmha.hpp"
#include "collective/fmha_fusion.hpp"
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"
#include "collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
#include "kernel/fmha_tile_scheduler.hpp"
#include "kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp"

namespace hutter_blackwell_public {
using namespace cute;
using namespace cutlass::fmha::collective;
using namespace cutlass::fmha::kernel;
using Element = cutlass::bfloat16_t;

// The example's head coordinate (query group, KV head) has one group per head here.
using HeadBatch = tuple<tuple<int, int>, int>;
using ShapeQKDH = tuple<int, int, int, HeadBatch>;
using StrideQ = tuple<int, _1, HeadBatch>;
using StrideKV = tuple<int, _1, tuple<tuple<_0, int>, int>>;
using StrideLSE = tuple<_1, HeadBatch>;
using Mainloop = Sm100FmhaFwdMainloopTmaWarpspecialized<Element, float, float,
    Shape<_256, _128, _64>, StrideQ, StrideKV, StrideKV, CausalMask>;
using Epilogue = Sm100FmhaFwdEpilogueTmaWarpspecialized<Element, float,
    Mainloop::TileShapePV, StrideQ, StrideLSE>;
using Kernel = Sm100FmhaFwdKernelTmaWarpspecialized<ShapeQKDH, Mainloop, Epilogue, PersistentTileScheduler>;
using Operation = cutlass::fmha::device::FMHA<Kernel>;
}  // namespace hutter_blackwell_public

cudaError_t launch_b200_public_attention(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    using namespace hutter_blackwell_public;
    constexpr int heads = 4, dim = 64;
    if (p.batch <= 0 || p.seq <= 0 || !tape.lse) return cudaErrorInvalidValue;
    cutlass::KernelHardwareInfo hardware{};
    cudaError_t rc = cudaGetDevice(&hardware.device_id);
    if (rc != cudaSuccess) return rc;
    rc = cudaDeviceGetAttribute(&hardware.sm_count, cudaDevAttrMultiProcessorCount, hardware.device_id);
    if (rc != cudaSuccess) return rc;
    const int head_stride = dim * p.seq, batch_stride = heads * head_stride;
    const ShapeQKDH problem{p.seq, p.seq, dim, {{1, heads}, p.batch}};
    const StrideQ q_stride{dim, _1{}, {{head_stride, head_stride}, batch_stride}};
    const StrideKV kv_stride{dim, _1{}, {{_0{}, head_stride}, batch_stride}};
    const StrideQ o_stride{heads * dim, _1{}, {{dim, dim}, batch_stride}};
    const StrideLSE lse_stride{_1{}, {{p.seq, p.seq}, heads * p.seq}};
    Operation::Arguments args{
        problem,
        {{reinterpret_cast<const Element*>(p.q), q_stride,
          reinterpret_cast<const Element*>(p.k), kv_stride,
          reinterpret_cast<const Element*>(p.v), kv_stride}},
        {reinterpret_cast<Element*>(p.attn), o_stride, tape.lse, lse_stride},
        hardware};
    // CUTLASS 3.9.2 example 77 otherwise discards its LSE argument.
    args.mainloop.training_lse = tape.lse;
    Operation op;
    if (op.can_implement(args) != cutlass::Status::kSuccess || op.get_workspace_size(args) != 0)
        return cudaErrorNotSupported;
    const auto status = op.run(args, nullptr, stream);
    return status == cutlass::Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}

cudaError_t b200_public_attention_resources(cudaFuncAttributes* attr, int* shared_bytes) {
    using hutter_blackwell_public::Kernel;
    *shared_bytes = Kernel::SharedStorageSize;
    return cudaFuncGetAttributes(attr, cutlass::device_kernel<Kernel>);
}
