#pragma once

#include "h100_visit_reference.cuh"
#ifdef HUTTER_B200_MLP_HALF_READY
#include "b200_mlp_half_trace.cuh"
#endif

cudaError_t configure_b200_mlp();
enum class B200MlpSchedule {
    Serial, UpOverlap, UpDownOverlap, UpDownPrefetch, TmemActivation, WideUpOverlap, WideTmemActivation,
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
    WideTmemIdentity, WideTmemNoPre, WideTmemIdentityNoPre, WideTmemGeluLut, WideTmemDirectLn,
#endif
#ifdef HUTTER_B200_MLP_PIPE
    WideSplitWeights,
#endif
};
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
cudaError_t init_b200_mlp_gelu_lut(cudaStream_t stream);
#endif

cudaError_t b200_mlp_resources(B200MlpSchedule schedule, cudaFuncAttributes* attr);
cudaError_t launch_b200_mlp(const H100Visit& p, const H100VisitTape& tape,
                           B200MlpSchedule schedule, cudaStream_t stream);

inline cudaError_t b200_mlp_resources(bool overlap, cudaFuncAttributes* attr) {
    return b200_mlp_resources(overlap ? B200MlpSchedule::UpOverlap : B200MlpSchedule::Serial, attr);
}
inline cudaError_t launch_b200_mlp(const H100Visit& p, const H100VisitTape& tape,
                                   bool overlap, cudaStream_t stream) {
    return launch_b200_mlp(p, tape, overlap ? B200MlpSchedule::UpOverlap : B200MlpSchedule::Serial, stream);
}

#ifdef HUTTER_B200_MLP_PIPE
cudaError_t configure_b200_mlp_pipe();
cudaError_t launch_b200_mlp_pipe(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
cudaError_t b200_mlp_pipe_resources(cudaFuncAttributes* attr, int* blocks_per_sm);
#endif

#ifdef HUTTER_B200_MLP_LOADER
enum class B200MlpLoaderSchedule {
    Loader, Grouped, GroupedTwo, Compact, Rolling,
#ifdef HUTTER_B200_MLP_SLICES
    Slices, SlicesInterleaved,
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
    Rows128SplitDown, Rows128,
#endif
#ifdef HUTTER_B200_MLP_DUAL128
    Rows128DualFixed, Rows128Dual,
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
    SlicesOneBlock, Rows128HalfGated, Rows128HalfEarly,
#endif
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
    SlicesPrefetch2, SlicesPrefetch4,
#endif
};
cudaError_t configure_b200_mlp_loader(B200MlpLoaderSchedule schedule);
cudaError_t launch_b200_mlp_loader(const H100Visit& p, const H100VisitTape& tape,
                                   B200MlpLoaderSchedule schedule, cudaStream_t stream);
cudaError_t b200_mlp_loader_resources(B200MlpLoaderSchedule schedule, cudaFuncAttributes* attr,
                                      int* blocks_per_sm, int* threads, int* dynamic_bytes);
#endif

#ifdef HUTTER_B200_MLP_TRACE
struct B200MlpIssuerTrace {
    uint64_t setup, up_wait, up_issue, down_wait, down_issue, publication, tail, total;
    uint64_t worker_up, worker_down, worker_activate, worker_publication;
    unsigned sm, block;
};
cudaError_t configure_b200_mlp_trace();
cudaError_t launch_b200_mlp_trace(const H100Visit& p, const H100VisitTape& tape,
                                  B200MlpIssuerTrace* trace, int sample_block, cudaStream_t stream);
#endif
