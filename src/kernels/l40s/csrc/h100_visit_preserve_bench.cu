// Keep the input distribution, seeds, RoPE tables and training workspace identical
// to the earlier H100 visit experiment.
#define main legacy_visit_benchmark_main
#include "h100_visit_bench.cu"
#undef main
#include "h100_visit_preserved.cuh"
#include "h100_visit_cache.cuh"
#include "h100_visit_out_mlp.cuh"
#include "h100_visit_compare.cuh"

namespace preserve {
enum Arm { Base, AttnOut, Cache, OutMlp, Count };
constexpr const char* labels[] = {"production", "preserve_attn", "grouped_cache", "preserve_mlp"};
constexpr int node_counts[] = {4, 3, 6, 3};

void launch(const H100Visit& p, const H100VisitTape& t, int arm, cudaStream_t stream) {
    switch (arm) {
    case Base: check(launch_h100_reference(p, t, stream)); break;
    case AttnOut: check(launch_h100_visit_attention_handoff(p, t, stream)); break;
    case Cache: check(launch_h100_visit_cache(p, t, stream)); break;
    case OutMlp:
        check(launch_h100_reference_qkv(p, t, stream));
        check(launch_h100_reference_attention(p, t, stream));
        check(launch_h100_preserved_out_mlp(p, t, stream));
        break;
    }
}

using visit_check::compare;
using visit_check::ntensors;
using visit_check::Stats;
using visit_check::tensors;

using Results = std::array<std::array<Stats, ntensors>, Count>;

Results verify(Workload& w, cudaStream_t stream) {
    const auto first = tensors(w.cases[0], w.tape);
    std::array<void*, ntensors> snapshots{};
    for (size_t i = 0; i < ntensors; ++i)
        snapshots[i] = w.storage.alloc<unsigned char>(first[i].bytes());
    auto* stats = w.storage.alloc<Stats>(Count * ntensors);
    check(cudaMemsetAsync(stats, 0, Count * ntensors * sizeof(Stats), stream));
    for (const auto& p : w.cases) {
        const auto ts = tensors(p, w.tape);
        for (const auto& t : ts) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), stream));
        launch(p, w.tape, Base, stream);
        for (size_t i = 0; i < ntensors; ++i)
            check(cudaMemcpyAsync(snapshots[i], ts[i].ptr, ts[i].bytes(), cudaMemcpyDeviceToDevice, stream));
        for (int arm = 1; arm < Count; ++arm) {
            for (const auto& t : ts) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), stream));
            launch(p, w.tape, arm, stream);
            for (size_t i = 0; i < ntensors; ++i) {
                const auto& t = ts[i];
                auto* out = stats + arm * ntensors + i;
                const float* residual = t.ptr == p.y ? p.x : nullptr;
                if (t.bf16) compare<<<128,128,0,stream>>>(static_cast<const Bf*>(snapshots[i]),
                    static_cast<const Bf*>(t.ptr), t.size, residual, out);
                else compare<<<128,128,0,stream>>>(static_cast<const float*>(snapshots[i]),
                    static_cast<const float*>(t.ptr), t.size, residual, out);
                check(cudaGetLastError());
            }
        }
    }
    Results results{};
    check(cudaMemcpyAsync(results.data(), stats, sizeof(results), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return results;
}

struct VisitGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    size_t nodes = 0;
    void create(const H100Visit& p, const H100VisitTape& t, int arm, cudaStream_t stream) {
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        launch(p,t,arm,stream);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphGetNodes(graph,nullptr,&nodes));
        if (nodes != size_t(node_counts[arm])) throw std::runtime_error("Unexpected kernel count");
        check(cudaGraphInstantiate(&exec,graph,0));
    }
    ~VisitGraph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

using Samples = std::array<std::vector<double>, Count>;
Samples measure(Workload& w, cudaStream_t s) {
    std::array<std::array<VisitGraph,inputs>,Count> graphs;
    for (int a=0; a<Count; ++a) for (int i=0; i<inputs; ++i) {
        graphs[a][i].create(w.cases[i],w.tape,a,s);
        check(cudaGraphLaunch(graphs[a][i].exec,s));
    }
    check(cudaStreamSynchronize(s));
    Samples samples;
    std::array<int,Count> order{Base,AttnOut,Cache,OutMlp};
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    do {
        for (const int arm : order) {
            check(cudaEventRecord(begin,s));
            for (auto& graph : graphs[arm]) check(cudaGraphLaunch(graph.exec,s));
            check(cudaEventRecord(end,s)); check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms,begin,end));
            samples[arm].push_back(ms/inputs);
        }
    } while (std::next_permutation(order.begin(),order.end()));
    check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    return samples;
}

int execute(int profile) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (prop.major != 9 || !std::strstr(prop.name,"H100")) throw std::runtime_error("H100 required");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(configure_h100_reference()); check(configure_h100_preserved_out_mlp());
    Workload w;
    if (profile >= 0) {
        for (const auto& p : w.cases) launch(p,w.tape,profile,stream);
        check(cudaStreamSynchronize(stream)); check(cudaProfilerStart());
        launch(w.cases[0],w.tape,profile,stream);
        check(cudaStreamSynchronize(stream)); check(cudaProfilerStop());
        check(cudaStreamDestroy(stream)); return 0;
    }
    const auto result = verify(w,stream);
    const auto times = measure(w,stream);
    check(cudaStreamDestroy(stream));
    bool all_pass = true;
    std::cout << std::setprecision(9) << "RESULT {\"gpu\":\"" << prop.name << "\",\"batch\":" << batch
              << ",\"sequence\":" << seq << ",\"width\":" << width << ",\"mlp_width\":" << expanded
              << ",\"inputs\":" << inputs << ",\"ordering_permutations\":" << times[0].size()
              << ",\"arms\":{";
    const auto ts = tensors(w.cases[0],w.tape);
    for (int a=0; a<Count; ++a) {
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":{\"graph_nodes\":" << node_counts[a]
                  << ",\"timing\":";
        print_samples(times[a]);
        if (a != Base) {
            bool pass = true, exact = true;
            std::cout << ",\"tensors\":{";
            for (size_t i=0; i<ntensors; ++i) {
                const auto& x = result[a][i];
                const double rel = std::sqrt(x.err2/std::max(x.ref2,1.e-30));
                const double update_rel = std::sqrt(x.err2/std::max(x.update2,1.e-30));
                float max_abs;
                std::memcpy(&max_abs,&x.max_abs_bits,sizeof(max_abs));
                const bool is_output = ts[i].ptr == w.cases[0].y;
                pass &= !x.nonfinite && rel < 0.001 && (!is_output || update_rel < 0.002);
                exact &= !x.nonfinite && !x.mismatched;
                std::cout << (i ? ",\"" : "\"") << ts[i].name << "\":{\"elements\":" << size_t(ts[i].size)*inputs
                          << ",\"bitwise_different\":" << x.mismatched << ",\"nonfinite\":" << x.nonfinite
                          << ",\"relative_l2\":" << rel << ",\"max_abs\":" << max_abs;
                if (is_output) std::cout << ",\"update_relative_l2\":" << update_rel;
                std::cout << "}";
            }
            // Chunking uses the exact same operators and accumulation order.
            if (a==Cache) pass &= exact;
            std::cout << "},\"all_tensors_bitwise_equal\":" << (exact ? "true" : "false")
                      << ",\"outputs_pass\":" << (pass ? "true" : "false");
            all_pass &= pass;
        }
        std::cout << "}";
    }
    std::cout << "},\"outputs_pass\":" << (all_pass ? "true" : "false") << "}\n";
    return all_pass ? 0 : 2;
}
}
int main(int argc,char** argv) {
    try {
        if (argc==1) return preserve::execute(-1);
        if (argc==3 && std::string(argv[1])=="--profile")
            for (int i=0;i<preserve::Count;++i) if (std::string(argv[2])==preserve::labels[i])
                return preserve::execute(i);
        throw std::runtime_error("Expected --profile production|preserve_attn|grouped_cache|preserve_mlp");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
