#define HUTTER_ORIGINAL_VISIT_ONLY
#define main original_baseline_benchmark_main
#include "h100_visit_bench.cu"
#undef main
#include "h100_visit_compare.cuh"
#include "h100_original_async_visit.cuh"

namespace {
using visit_check::compare;
using visit_check::ntensors;
using visit_check::Stats;
using visit_check::tensors;

struct CapturedVisit {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    void capture(const H100Visit& p, const H100VisitTape& tape, H100AsyncSchedule config, cudaStream_t stream) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        check(launch_h100_async_visit(p, tape, config, stream));
        check(cudaStreamEndCapture(stream, &graph));
        size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        if (count != 4) throw std::runtime_error("Expected four graph nodes");
        check(cudaGraphInstantiate(&exec, graph, 0));
    }
    ~CapturedVisit() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};

using TensorStats = std::array<Stats, ntensors>;

TensorStats verify_schedule(Workload& w, H100AsyncSchedule schedule, cudaStream_t s) {
    const auto first = tensors(w.cases.front(), w.tape);
    std::array<void*, ntensors> refs{};
    for (size_t i = 0; i < ntensors; ++i) refs[i] = w.storage.alloc<unsigned char>(first[i].bytes());
    auto* stats = w.storage.alloc<Stats>(ntensors);
    check(cudaMemsetAsync(stats, 0, ntensors * sizeof(Stats), s));
    for (const auto& p : w.cases) {
        const auto ts = tensors(p, w.tape);
        for (const auto& t : ts) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), s));
        check(launch_h100_reference(p, w.tape, s));
        for (size_t i = 0; i < ntensors; ++i)
            check(cudaMemcpyAsync(refs[i], ts[i].ptr, ts[i].bytes(), cudaMemcpyDeviceToDevice, s));
        CapturedVisit graph;
        graph.capture(p, w.tape, schedule, s);
        for (int replay = 0; replay < 2; ++replay) {
            for (const auto& t : ts) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), s));
            if (replay) check(cudaGraphLaunch(graph.exec, s));
            else check(launch_h100_async_visit(p, w.tape, schedule, s));
            for (size_t i = 0; i < ntensors; ++i) {
                const auto& t = ts[i];
                const auto* residual = (t.ptr == p.y) ? p.x : nullptr;
                if (t.bf16) compare<<<128,128,0,s>>>(static_cast<const Bf*>(refs[i]),
                    static_cast<const Bf*>(t.ptr), t.size, residual, stats+i);
                else compare<<<128,128,0,s>>>(static_cast<const float*>(refs[i]),
                    static_cast<const float*>(t.ptr), t.size, residual, stats+i);
                check(cudaGetLastError());
            }
        }
    }
    TensorStats result{};
    check(cudaMemcpyAsync(result.data(), stats, sizeof(result), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    return result;
}

using Timings = std::array<std::vector<double>, 2>;

Timings measure_schedule(Workload& w, H100AsyncSchedule config, cudaStream_t s) {
    std::array<std::array<CapturedVisit, inputs>,2> graphs;
    for (int arm = 0; arm < 2; ++arm) for (int i = 0; i < inputs; ++i)
        graphs[arm][i].capture(w.cases[i], w.tape, arm ? config : H100AsyncSchedule{}, s);
    auto window = [&](int arm) {
        for (const auto& g : graphs[arm]) check(cudaGraphLaunch(g.exec, s));
    };
    for (int w = 0; w < 32; ++w) window(w % 2);
    check(cudaStreamSynchronize(s));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    Timings times;
    for (int w = 0; w < 32; ++w) for (int pass = 0; pass < 2; ++pass) {
        int arm = (w + pass) % 2;
        check(cudaEventRecord(start, s));
        window(arm);
        check(cudaEventRecord(end, s)); check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        times[arm].push_back(ms / inputs);
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(end));
    return times;
}

bool write_correctness(const Workload& w, const TensorStats& stats) {
    const auto ts = tensors(w.cases[0], w.tape);
    bool pass = true;
    for (size_t i = 0; i < ntensors; ++i) {
        const auto& g = stats[i];
        const double rel = std::sqrt(g.err2/std::max(1.e-30, g.ref2));
        const double update = std::sqrt(g.err2/std::max(1.e-30, g.update2));
        const bool output = ts[i].ptr == w.cases[0].y;
        pass &= !g.nonfinite && rel < 0.001 && (!output || update < 0.002);
        float max_abs;
        std::memcpy(&max_abs, &g.max_abs_bits, sizeof(max_abs));
        std::cout << (i ? ",\"" : "\"") << ts[i].name << "\":{\"rel_l2\":" << rel
                  << ",\"different\":" << g.mismatched << ",\"nonfinite\":" << g.nonfinite
                  << ",\"max_abs\":" << max_abs;
        if (output) std::cout << ",\"update_rel_l2\":" << update;
        std::cout << '}';
    }
    return pass;
}

void write_resources(H100AsyncSchedule config) {
    const int fields[] = {config.qkv, config.attention, config.output, config.mlp};
    const char* labels[] = {"qkv", "attention", "output", "mlp"};
    bool first = true;
    for (int stage = 0; stage < 4; ++stage) {
        const int depth = fields[stage];
        if (!depth) continue;
        cudaFuncAttributes attr{};
        if (stage == 0 || stage == 2) check(h100_original_proj_resources(stage == 2, depth, &attr));
        else if (stage == 1) check(h100_original_attn_resources(depth, &attr));
        else check(h100_original_mlp_resources(depth, &attr));
        std::cout << (first ? "\"" : ",\"") << labels[stage] << "\":{\"registers\":" << attr.numRegs
                  << ",\"local_bytes_per_thread\":" << attr.localSizeBytes << '}';
        first = false;
    }
}

int run_async(const std::string& id, bool profile) {
    if (id.size() != 4 || id[0] < '0' || id[0] > '1' || id[1] < '0' || id[1] > '3' ||
        id[2] < '0' || id[2] > '2' || id[3] < '0' || id[3] > '4')
        throw std::runtime_error("Invalid qkv/attention/output/mlp configuration");
    H100AsyncSchedule config{id[0]-'0',id[1]-'0',id[2]-'0',id[3]-'0'};
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name, "H100")) throw std::runtime_error("H100 required");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(configure_h100_reference());
    if (config.qkv || config.output) check(configure_h100_original_proj(w.cases[0]));
    if (config.attention) check(configure_h100_original_attn());
    if (config.mlp) check(configure_h100_original_mlp());
    if (profile) {
        for (const auto& p : w.cases) check(launch_h100_async_visit(p, w.tape, config, s));
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        check(launch_h100_async_visit(w.cases[0], w.tape, config, s));
        check(cudaStreamSynchronize(s)); check(cudaProfilerStop());
    } else {
        const auto stats = verify_schedule(w, config, s);
        const auto times = measure_schedule(w, config, s);
        std::cout << std::setprecision(10) << "RESULT {\"config\":\"" << id
                  << "\",\"reference\":";
        print_samples(times[0]); std::cout << ",\"candidate\":";
        print_samples(times[1]); std::cout << ",\"tensors\":{";
        bool pass = write_correctness(w, stats);
        std::cout << "},\"resources\":{";
        write_resources(config);
        std::cout << "},\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    }
    check(cudaStreamDestroy(s));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) return run_async(argv[1], false);
        if (argc == 3 && std::string(argv[1]) == "--profile") return run_async(argv[2], true);
        throw std::runtime_error("Expected [--profile] four-digit configuration");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
