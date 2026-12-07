#define HUTTER_ORIGINAL_VISIT_ONLY
#define main unused_whole_visit_benchmark
#include "h100_visit_bench.cu"
#undef main
#include "h100_visit_compare.cuh"
#include "b200_mlp.cuh"
#include "gemm_stages.cuh"
#include <cublas_v2.h>

namespace {
enum MlpArm { Staged, Blas, Serial, Overlap, DownOverlap, DownPrefetch, TmemActivation,
              WideOverlap, WideTmemActivation, ArmCount };
constexpr std::array<const char*, ArmCount> labels{
    "staged", "cublas", "serial", "overlap", "down_overlap", "down_prefetch", "tmem_activation",
    "wide_overlap", "wide_tmem_activation"};
enum class Suite { Original, Iterate, Wide };
using visit_check::Stats;
using visit_check::Tensor;
using MlpTensors = std::array<Tensor, 5>;
using MlpStats = std::array<Stats, 5>;

MlpTensors mlp_tensors(const H100Visit& p, const H100VisitTape& t) {
    return {{{"ln2", t.ln2, elements, true}, {"mean2", t.mean2, rows, false},
             {"rstd2", t.rstd2, rows, false}, {"pre", t.pre, rows * expanded, true},
             {"output", p.y, elements, false}}};
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

__global__ void standalone_ln(H100Visit p, H100VisitTape t) {
    hutter_l40s::stage_layernorm_fwd<false, true, true>(
        p.mid, p.ln2_w, p.ln2_b, t.ln2, t.mean2, t.rstd2, rows, true);
}

__global__ void standalone_activation(const float* linear, const float* bias, Bf* saved, Bf* activation) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * expanded; i += blockDim.x * gridDim.x) {
        Bf z = __float2bfloat16(linear[i] + hutter_l40s::round_bf16_to_f32(bias[i % expanded]));
        saved[i] = z;
        activation[i] = __float2bfloat16(hutter_l40s::gelu_exact(__bfloat162float(z)));
    }
}

__global__ void standalone_residual(const float* linear, H100Visit p) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += blockDim.x * gridDim.x) {
        float b = hutter_l40s::round_bf16_to_f32(p.down_b[i % width]);
        p.y[i] = p.mid[i] + hutter_l40s::round_bf16_to_f32(linear[i] + b);
    }
}

struct BlasMlp {
    cublasHandle_t handle{};
    float* linear;
    Bf* activation;
    explicit BlasMlp(Storage& storage, cudaStream_t stream)
        : linear(storage.alloc<float>(rows * expanded)), activation(storage.alloc<Bf>(rows * expanded)) {
        check_blas(cublasCreate(&handle));
        check_blas(cublasSetStream(handle, stream));
        constexpr size_t workspace_size = 32u << 20;
        check_blas(cublasSetWorkspace(handle, storage.alloc<unsigned char>(workspace_size), workspace_size));
    }
    ~BlasMlp() { cublasDestroy(handle); }

    void project(const Bf* weights, const Bf* input, int k, int n) const {
        const float alpha = 1.f, beta = 0.f;
        // Row-major input [rows,k] times transposed row-major weights [n,k].
        check_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha,
            weights, CUDA_R_16BF, k, input, CUDA_R_16BF, k, &beta, linear, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    void run(const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) const {
        standalone_ln<<<512, hutter_l40s::BLOCK_THREADS, 0, stream>>>(p, t);
        check(cudaGetLastError());
        project(p.up_w, t.ln2, width, expanded);
        standalone_activation<<<1024,256,0,stream>>>(linear, p.up_b, t.pre, activation);
        check(cudaGetLastError());
        project(p.down_w, activation, expanded, width);
        standalone_residual<<<1024,256,0,stream>>>(linear, p);
        check(cudaGetLastError());
    }
};

B200MlpSchedule schedule(MlpArm arm) {
    switch (arm) {
        case Serial: return B200MlpSchedule::Serial;
        case Overlap: return B200MlpSchedule::UpOverlap;
        case DownOverlap: return B200MlpSchedule::UpDownOverlap;
        case DownPrefetch: return B200MlpSchedule::UpDownPrefetch;
        case TmemActivation: return B200MlpSchedule::TmemActivation;
        case WideOverlap: return B200MlpSchedule::WideUpOverlap;
        case WideTmemActivation: return B200MlpSchedule::WideTmemActivation;
        default: throw std::logic_error("Expected a native B200 schedule");
    }
}

void launch_arm(MlpArm arm, const H100Visit& p, const H100VisitTape& t, const BlasMlp& blas, cudaStream_t stream) {
    if (arm == Staged) check(launch_h100_reference_mlp(p, t, stream));
    else if (arm == Blas) blas.run(p, t, stream);
    else check(launch_b200_mlp(p, t, schedule(arm), stream));
}

using Graphs = std::array<std::array<Graph, inputs>, ArmCount>;

void capture_graphs(Graphs& graphs, const Workload& w, const BlasMlp& blas,
                    const std::vector<MlpArm>& arms, cudaStream_t stream) {
    // Resolve library initialization and algorithm selection before graph capture.
    if (std::find(arms.begin(), arms.end(), Blas) != arms.end()) {
        blas.run(w.cases.front(), w.tape, stream);
        check(cudaStreamSynchronize(stream));
    }
    for (auto arm : arms) for (int input = 0; input < inputs; ++input) {
        auto& graph = graphs[arm][input];
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_arm(arm, w.cases[input], w.tape, blas, stream);
        check(cudaStreamEndCapture(stream, &graph.graph));
        check(cudaGraphGetNodes(graph.graph, nullptr, &graph.nodes));
        if (arm != Blas && graph.nodes != 1) throw std::runtime_error("Expected one fused MLP kernel");
        check(cudaGraphInstantiate(&graph.exec, graph.graph, 0));
    }
}

struct Comparison {
    std::string name;
    MlpArm reference, candidate;
    bool exact;
};
using Results = std::vector<MlpStats>;

Results verify(Workload& w, const Graphs& graphs, const std::vector<Comparison>& comparisons,
               cudaStream_t stream) {
    const auto layout = mlp_tensors(w.cases[0], w.tape);
    std::array<void*, 5> reference{};
    for (size_t j = 0; j < layout.size(); ++j)
        reference[j] = w.storage.alloc<unsigned char>(layout[j].bytes());
    Results result(comparisons.size());
    const size_t bytes = result.size() * sizeof(MlpStats);
    auto* stats = w.storage.alloc<Stats>(comparisons.size() * layout.size());
    check(cudaMemsetAsync(stats, 0, bytes, stream));
    for (int input = 0; input < inputs; ++input) {
        const auto& p = w.cases[input];
        const auto tensors = mlp_tensors(p, w.tape);
        auto launch_clean = [&](MlpArm arm) {
            for (const auto& t : tensors) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), stream));
            check(cudaGraphLaunch(graphs[arm][input].exec, stream));
        };
        for (size_t which = 0; which < comparisons.size(); ++which) {
            launch_clean(comparisons[which].reference);
            for (size_t j = 0; j < tensors.size(); ++j)
                check(cudaMemcpyAsync(reference[j], tensors[j].ptr, tensors[j].bytes(),
                                      cudaMemcpyDeviceToDevice, stream));
            launch_clean(comparisons[which].candidate);
            for (size_t j = 0; j < tensors.size(); ++j) {
                const auto& t = tensors[j];
                const void* ref = reference[j];
                Stats* dst = stats + which * tensors.size() + j;
                const float* residual = (t.ptr == p.y) ? p.mid : nullptr;
                if (t.bf16) visit_check::compare<<<256,128,0,stream>>>(
                    static_cast<const Bf*>(ref), static_cast<const Bf*>(t.ptr), t.size, residual, dst);
                else visit_check::compare<<<256,128,0,stream>>>(
                    static_cast<const float*>(ref), static_cast<const float*>(t.ptr), t.size, residual, dst);
                check(cudaGetLastError());
            }
        }
    }
    check(cudaMemcpyAsync(result.data(), stats, bytes, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return result;
}

using Times = std::array<std::vector<double>, ArmCount>;

Times time_graphs(const Graphs& graphs, const std::vector<MlpArm>& arms, cudaStream_t stream) {
    auto window = [&](int arm) {
        for (const auto& g : graphs[arm]) check(cudaGraphLaunch(g.exec, stream));
    };
    const int n = static_cast<int>(arms.size());
    constexpr int rounds = 32;
    for (int i = 0; i < rounds; ++i) window(arms[i % n]);
    check(cudaStreamSynchronize(stream));
    cudaEvent_t start{}, end{};
    check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    Times times;
    for (int rep = 0; rep < rounds; ++rep) for (int pass = 0; pass < n; ++pass) {
        const auto arm = arms[(rep + ((rep / n) % 2 ? n - pass : pass)) % n];
        check(cudaEventRecord(start, stream));
        window(arm);
        check(cudaEventRecord(end, stream)); check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        times[arm].push_back(ms / inputs);
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(end));
    return times;
}

bool print_checks(const Results& results, const std::vector<Comparison>& comparisons, const MlpTensors& layout) {
    bool passed = true;
    for (size_t which = 0; which < comparisons.size(); ++which) {
        std::cout << (which ? ",\"" : "\"") << comparisons[which].name << "\":{";
        for (size_t j = 0; j < layout.size(); ++j) {
            const auto& s = results[which][j];
            const double rel = std::sqrt(s.err2 / std::max(1.e-30, s.ref2));
            const double update = std::sqrt(s.err2 / std::max(1.e-30, s.update2));
            const bool output = std::string(layout[j].name) == "output";
            const bool exact = comparisons[which].exact || j < 3;
            passed &= !s.nonfinite && (exact ? s.mismatched == 0 : rel < .001 && (!output || update < .002));
            float max_abs;
            std::memcpy(&max_abs, &s.max_abs_bits, sizeof(max_abs));
            std::cout << (j ? ",\"" : "\"") << layout[j].name << "\":{\"rel_l2\":" << rel
                      << ",\"different\":" << s.mismatched << ",\"nonfinite\":" << s.nonfinite
                      << ",\"max_abs\":" << max_abs;
            if (output) std::cout << ",\"update_rel_l2\":" << update;
            std::cout << '}';
        }
        std::cout << '}';
    }
    return passed;
}

int run_b200(int profile, Suite suite = Suite::Original) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 10 || prop.minor != 0 || !std::strstr(prop.name, "B200"))
        throw std::runtime_error("B200 required");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Workload w;
    BlasMlp blas(w.storage, stream);
    check(configure_h100_reference());
    check(configure_b200_mlp());
    // Reproduce the original benchmark's actual inputs to LN2 on all four cases.
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) p.mid = w.storage.alloc<float>(elements);
        check(launch_h100_reference_qkv(p, w.tape, stream));
        check(launch_h100_reference_attention(p, w.tape, stream));
        check(launch_h100_reference_out(p, w.tape, stream));
    }
    check(cudaStreamSynchronize(stream));
    if (profile >= 0) {
        launch_arm(MlpArm(profile), w.cases.front(), w.tape, blas, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        launch_arm(MlpArm(profile), w.cases.front(), w.tape, blas, stream);
        check(cudaStreamSynchronize(stream)); check(cudaProfilerStop());
    } else {
        std::vector<MlpArm> timed{Staged, Blas, Serial, Overlap};
        if (suite == Suite::Iterate) timed = {Overlap, DownOverlap, DownPrefetch, TmemActivation};
        if (suite == Suite::Wide) timed = {Overlap, TmemActivation, WideOverlap, WideTmemActivation};
        auto checked = timed;
        std::vector<Comparison> comparisons{
            {"cublas_vs_staged", Staged, Blas, false}, {"serial_vs_staged", Staged, Serial, false},
            {"overlap_vs_staged", Staged, Overlap, false}, {"overlap_vs_serial", Serial, Overlap, true}
        };
        if (suite != Suite::Original) {
            checked.insert(checked.begin(), Staged);
            comparisons = {{"overlap_vs_staged", Staged, Overlap, true}};
            for (auto arm : timed) {
                if (arm != Overlap) comparisons.push_back({std::string(labels[arm]) + "_vs_overlap", Overlap, arm, true});
            }
        }
        Graphs graphs;
        capture_graphs(graphs, w, blas, checked, stream);
        const auto stats = verify(w, graphs, comparisons, stream);
        const auto times = time_graphs(graphs, timed, stream);
        std::cout << std::setprecision(10) << "RESULT {\"device\":\"" << prop.name
                  << "\",\"sms\":" << prop.multiProcessorCount << ",\"batch\":" << batch
                  << ",\"sequence\":" << seq << ",\"width\":" << width << ",\"expanded\":" << expanded
                  << ",\"inputs\":" << inputs << ",\"timing\":{";
        for (auto arm : timed) {
            std::cout << (arm == timed.front() ? "\"" : ",\"") << labels[arm] << "\":";
            print_samples(times[arm]);
        }
        std::cout << "},\"graph_nodes\":{";
        for (auto arm : timed)
            std::cout << (arm == timed.front() ? "\"" : ",\"") << labels[arm] << "\":" << graphs[arm][0].nodes;
        std::cout << "},\"resources\":{";
        bool first_resource = true;
        for (auto arm : timed) {
            if (arm < Serial) continue;
            cudaFuncAttributes attr{};
            check(b200_mlp_resources(schedule(arm), &attr));
            std::cout << (first_resource ? "\"" : ",\"") << labels[arm] << "\":{\"registers\":" << attr.numRegs
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                      << ",\"max_dynamic_shared_bytes\":" << attr.maxDynamicSharedSizeBytes << '}';
            first_resource = false;
        }
        std::cout << "},\"checks\":{";
        const bool passed = print_checks(stats, comparisons, mlp_tensors(w.cases[0], w.tape));
        std::cout << "},\"outputs_pass\":" << (passed ? "true" : "false") << "}\n";
    }
    check(cudaStreamDestroy(stream));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) return run_b200(-1);
        if (argc == 2 && std::string(argv[1]) == "--iterate") return run_b200(-1, Suite::Iterate);
        if (argc == 2 && std::string(argv[1]) == "--wide") return run_b200(-1, Suite::Wide);
        if (argc == 3 && std::string(argv[1]) == "--profile")
            for (int i = 0; i < ArmCount; ++i) if (std::string(argv[2]) == labels[i]) return run_b200(i);
        throw std::runtime_error("Usage: b200_mlp_bench [--iterate | --wide | --profile <arm>]");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
