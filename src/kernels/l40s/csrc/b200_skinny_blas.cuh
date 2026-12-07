#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace skinny_blas {

inline void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt status " + std::to_string(static_cast<int>(status)));
}

inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Handles {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cudaEvent_t start{}, stop{};
    void* workspace{};

    Handles() = default;
    Handles(const Handles&) = delete;
    Handles& operator=(const Handles&) = delete;
    ~Handles() {
        if (stop) cudaEventDestroy(stop);
        if (start) cudaEventDestroy(start);
        if (workspace) cudaFree(workspace);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
        if (lt) cublasLtDestroy(lt);
    }
};

struct Candidate {
    int rank{}, id{}, tile_id{}, stages_id{}, split_k{};
    size_t workspace_bytes{};
    std::vector<float> samples_us;
    float median_us{};
};

struct Result {
    int m, n, k;
    std::vector<Candidate> candidates;
    size_t best{};
    int returned{};
};

inline int config(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t key) {
    int32_t value = -1;
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo,key,&value,sizeof(value),&written) != CUBLAS_STATUS_SUCCESS
        || written != sizeof(value)) return -1;
    return value;
}

constexpr int blas_windows = 17;
constexpr int blas_repeats = 4;

// x[m,k], w[n,k], y[m,n] are all contiguous, row-major BF16.
template<class Verify>
Result measure(int m, int n, int k, const __nv_bfloat16* x, const __nv_bfloat16* w,
               __nv_bfloat16* y, cudaStream_t stream, Verify verify) {
    constexpr size_t workspace_bytes = 32u << 20;
    constexpr int requested = 5;
    Handles h;
    check_blas(cublasLtCreate(&h.lt));
    check_blas(cublasLtMatmulDescCreate(&h.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    // Views in column-major notation: y^T[n,m] = w[n,k] * x^T[k,m].
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_blas(cublasLtMatmulDescSetAttribute(h.op,CUBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose)));
    check_blas(cublasLtMatrixLayoutCreate(&h.w,CUDA_R_16BF,k,n,k));
    check_blas(cublasLtMatrixLayoutCreate(&h.x,CUDA_R_16BF,k,m,k));
    check_blas(cublasLtMatrixLayoutCreate(&h.y,CUDA_R_16BF,n,m,n));
    check_blas(cublasLtMatmulPreferenceCreate(&h.pref));
    check_blas(cublasLtMatmulPreferenceSetAttribute(h.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &workspace_bytes,sizeof(workspace_bytes)));
    check_cuda(cudaMalloc(&h.workspace,workspace_bytes));
    check_cuda(cudaEventCreate(&h.start));
    check_cuda(cudaEventCreate(&h.stop));
    std::array<cublasLtMatmulHeuristicResult_t,requested> heuristics{};
    Result result{m,n,k,{}};
    check_blas(cublasLtMatmulAlgoGetHeuristic(h.lt,h.op,h.w,h.x,h.y,h.y,h.pref,requested,
                                              heuristics.data(),&result.returned));
    const float alpha = 1.f, beta = 0.f;
    const auto launch = [&](int rank) {
        return cublasLtMatmul(h.lt,h.op,&alpha,w,h.w,x,h.x,&beta,y,h.y,y,h.y,
                             &heuristics[rank].algo,h.workspace,workspace_bytes,stream);
    };
    for (int rank = 0; rank < result.returned; ++rank) {
        const auto& trial = heuristics[rank];
        if (trial.state != CUBLAS_STATUS_SUCCESS) continue;
        // Poison y before each correctness check to catch incomplete writes.
        check_cuda(cudaMemsetAsync(y,0xff,size_t(m)*n*sizeof(*y),stream));
        const auto status = launch(rank);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) continue;
        check_blas(status);
        check_cuda(cudaStreamSynchronize(stream));
        if (!verify()) throw std::runtime_error("cuBLASLt output mismatch at heuristic rank " + std::to_string(rank));
        result.candidates.push_back({rank,config(trial.algo,CUBLASLT_ALGO_CONFIG_ID),
            config(trial.algo,CUBLASLT_ALGO_CONFIG_TILE_ID),config(trial.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID),
            config(trial.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM),trial.workspaceSize,{}});
    }
    const int count = static_cast<int>(result.candidates.size());
    if (!count) throw std::runtime_error("No supported cuBLASLt heuristic for requested GEMM");
    for (int round = 0; round < 5; ++round)
        for (const auto& trial : result.candidates) check_blas(launch(trial.rank));
    check_cuda(cudaStreamSynchronize(stream));
    // Rotate candidate order; repeated calls within each window use the same working set.
    for (int round = 0; round < blas_windows; ++round) {
        for (int i = 0; i < count; ++i) {
            auto& trial = result.candidates[(i+round)%count];
            check_cuda(cudaEventRecord(h.start,stream));
            for (int j = 0; j < blas_repeats; ++j) check_blas(launch(trial.rank));
            check_cuda(cudaEventRecord(h.stop,stream));
            check_cuda(cudaEventSynchronize(h.stop));
            float elapsed_ms = 0;
            check_cuda(cudaEventElapsedTime(&elapsed_ms,h.start,h.stop));
            trial.samples_us.push_back(1000.f*elapsed_ms/blas_repeats);
        }
    }
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        auto times = result.candidates[i].samples_us;
        std::sort(times.begin(),times.end());
        result.candidates[i].median_us = times[times.size()/2];
        if (result.candidates[i].median_us < result.candidates[result.best].median_us) result.best = i;
    }
    check_blas(launch(result.candidates[result.best].rank));
    check_cuda(cudaStreamSynchronize(stream));
    return result;
}

inline void print_json(std::ostream& os, const Result& result) {
    const auto& winner = result.candidates.at(result.best);
    os << "{\"m\":" << result.m << ",\"n\":" << result.n << ",\"k\":" << result.k
       << ",\"returned\":" << result.returned << ",\"windows\":" << blas_windows
       << ",\"repeats_per_window\":" << blas_repeats << ",\"workspace_limit_bytes\":" << (32u<<20)
       << ",\"best_rank\":" << winner.rank << ",\"best_median_us\":" << winner.median_us
       << ",\"candidates\":[";
    for (size_t i = 0; i < result.candidates.size(); ++i) {
        const auto& trial = result.candidates[i];
        os << (i ? "," : "") << "{\"rank\":" << trial.rank << ",\"id\":" << trial.id
           << ",\"tile_id\":" << trial.tile_id << ",\"stages_id\":" << trial.stages_id
           << ",\"split_k\":" << trial.split_k << ",\"workspace_bytes\":" << trial.workspace_bytes
           << ",\"median_us\":" << trial.median_us << ",\"samples_us\":[";
        for (size_t j = 0; j < trial.samples_us.size(); ++j)
            os << (j ? "," : "") << trial.samples_us[j];
        os << "]}";
    }
    os << "]}";
}

}  // namespace skinny_blas
