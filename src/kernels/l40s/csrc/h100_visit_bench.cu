#include "h100_visit_kernels.cuh"
#include "h100_visit_reference.cuh"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bf = __nv_bfloat16;
#ifdef HUTTER_B200_MLP_BATCH_SWEEP
constexpr int batch = 32;
#else
constexpr int batch = 16;
#endif
constexpr int seq = 1024, width = 256, expanded = 1024;
constexpr int rows = batch * seq, elements = rows * width, inputs = 4;
enum Mode { Control, Fused, Production, Hopper, modes };
constexpr std::array<const char*, modes> names{"control", "fused", "production", "hopper"};

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

struct Storage {
    std::vector<void*> allocations;
    template<class T> T* alloc(size_t count) {
        T* ptr = nullptr;
        check(cudaMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        return ptr;
    }
    template<class T> T* copy(const std::vector<T>& h) {
        T* ptr = alloc<T>(h.size());
        check(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    ~Storage() { for (auto* p : allocations) cudaFree(p); }
};

// Stateless host-side input generation. Weight variance is 1/fan_in.
float uniform(uint32_t i, uint32_t seed) {
    uint32_t x = i + seed * 0x9e3779b9u;
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return static_cast<float>(x >> 8) * 0x1p-23f - 1.0f;
}

float* make_vector(Storage& mem, int count, unsigned seed, float scale, float shift = 0) {
    std::vector<float> data(count);
    for (int i = 0; i < count; ++i) data[i] = shift + scale * uniform(i, seed);
    return mem.copy(data);
}

Bf* make_weight(Storage& mem, int out, int in, unsigned seed) {
    std::vector<Bf> data(out * in);
    const float scale = std::sqrt(3.0f / in);
    for (size_t i = 0; i < data.size(); ++i) data[i] = __float2bfloat16(scale * uniform(i, seed));
    return mem.copy(data);
}

struct Workload {
    Storage storage;
    std::array<H100Visit, inputs> cases{};
    H100VisitTape tape{};
#ifndef HUTTER_ORIGINAL_VISIT_ONLY
    H100VisitWeightMaps maps{};
#endif
    Workload() {
        auto& v = cases[0];
        v.batch = batch; v.seq = seq;
        v.ln1_w = make_vector(storage, width, 11, .05f, 1);
        v.ln1_b = make_vector(storage, width, 12, .03f);
        v.ln2_w = make_vector(storage, width, 13, .05f, 1);
        v.ln2_b = make_vector(storage, width, 14, .03f);
        v.qkv_w = make_weight(storage, width * 3, width, 21);
        v.out_w = make_weight(storage, width, width, 22);
        v.up_w = make_weight(storage, expanded, width, 23);
        v.down_w = make_weight(storage, width, expanded, 24);
        v.qkv_b = make_vector(storage, width * 3, 31, .04f);
        v.out_b = make_vector(storage, width, 32, .04f);
        v.up_b = make_vector(storage, expanded, 33, .04f);
        v.down_b = make_vector(storage, width, 34, .04f);
        std::vector<float> cs(seq * 32), sn(seq * 32);
        for (int t = 0; t < seq; ++t) for (int d = 0; d < 32; ++d) {
            const double phase = t * std::pow(10000.0, -double(d) / 32);
            cs[t * 32 + d] = std::cos(phase);
            sn[t * 32 + d] = std::sin(phase);
        }
        v.rope_cos = storage.copy(cs); v.rope_sin = storage.copy(sn);
        v.q = storage.alloc<Bf>(elements); v.k = storage.alloc<Bf>(elements);
        v.v = storage.alloc<Bf>(elements); v.attn = storage.alloc<Bf>(elements);
        v.mid = storage.alloc<float>(elements);
        tape.ln1 = storage.alloc<Bf>(elements); tape.ln2 = storage.alloc<Bf>(elements);
        tape.pre = storage.alloc<Bf>(rows * expanded);
        tape.mean1 = storage.alloc<float>(rows); tape.rstd1 = storage.alloc<float>(rows);
        tape.mean2 = storage.alloc<float>(rows); tape.rstd2 = storage.alloc<float>(rows);
        tape.lse = storage.alloc<float>(rows * 4);
        for (int i = 0; i < inputs; ++i) {
            cases[i] = v;
            cases[i].x = make_vector(storage, elements, 101 + i, std::sqrt(3.0f));
            cases[i].y = storage.alloc<float>(elements);
        }
#ifndef HUTTER_ORIGINAL_VISIT_ONLY
        check(prepare_h100_visit_weight_maps(v, maps));
#endif
    }

    void run(int input, int mode, cudaStream_t stream) const {
        auto v = cases[input];
        if (mode == Production) { check(launch_h100_reference(v, tape, stream)); return; }
#ifdef HUTTER_ORIGINAL_VISIT_ONLY
        throw std::runtime_error("Only the production path is built");
#else
        if (mode == Fused || mode == Hopper) {
            // Any attempted global handoff through the ordinary scratch tensors must fail.
            v.q = v.k = v.v = v.attn = nullptr;
            v.mid = nullptr;
        }
        if (mode == Hopper) check(launch_h100_visit_hopper(v, maps, stream));
        else check(launch_h100_visit(v, mode == Fused, stream));
#endif
    }
};

std::vector<float> read_output(const float* data) {
    std::vector<float> h(elements);
    check(cudaMemcpy(h.data(), data, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

struct Errors {
    uint64_t count = 0, different = 0, nonfinite = 0;
    double sq_error = 0, sq_ref = 0, sq_update = 0, max_abs = 0, max_row_rel_update = 0;

    void add(const std::vector<float>& ref, const std::vector<float>& candidate,
             const std::vector<float>& x) {
        for (int r = 0; r < rows; ++r) {
            double row_diff = 0, row_update = 0;
            for (int c = 0; c < width; ++c) {
                const int i = r * width + c;
                ++count;
                if (!std::isfinite(ref[i]) || !std::isfinite(candidate[i])) { ++nonfinite; continue; }
                different += std::memcmp(&ref[i], &candidate[i], sizeof(float)) != 0;
                const double diff = double(ref[i]) - candidate[i], update = double(ref[i]) - x[i];
                row_diff += diff * diff;
                row_update += update * update;
                sq_ref += double(ref[i]) * ref[i];
                max_abs = std::max(max_abs, std::abs(diff));
            }
            sq_error += row_diff; sq_update += row_update;
            max_row_rel_update = std::max(max_row_rel_update, std::sqrt(row_diff / std::max(1e-30, row_update)));
        }
    }

    double relative() const { return std::sqrt(sq_error / std::max(sq_ref, 1e-30)); }
    double update_relative() const { return std::sqrt(sq_error / std::max(sq_update, 1e-30)); }
    void print() const {
        std::cout << "{\"elements\":" << count << ",\"bitwise_different\":" << different
                  << ",\"nonfinite_pairs\":" << nonfinite << ",\"max_abs\":" << max_abs
                  << ",\"relative_l2\":" << relative() << ",\"update_relative_l2\":" << update_relative()
                  << ",\"max_row_update_relative_l2\":" << max_row_rel_update << '}';
    }
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    size_t nodes{};
    void capture(const Workload& w, int input, int mode, cudaStream_t stream) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        w.run(input, mode, stream);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphGetNodes(graph, nullptr, &nodes));
        const size_t expected = (mode == Fused || mode == Hopper) ? 1 : 4;
        if (nodes != expected) throw std::runtime_error("Unexpected graph node count");
        check(cudaGraphInstantiate(&exec, graph, 0));
    }
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
}

void print_samples(const std::vector<double>& v) {
    std::cout << "{\"mean_ms\":" << mean(v) << ",\"median_ms\":" << median(v) << ",\"samples_ms\":[";
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << "]}";
}

#ifdef HUTTER_ORIGINAL_VISIT_ONLY
struct OutputFingerprint {
    uint64_t hash = 14695981039346656037ULL;
    size_t finite = 0;
    double sq_norm = 0;
};

OutputFingerprint fingerprint(const std::vector<float>& output) {
    OutputFingerprint result;
    for (float value : output) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (unsigned shift = 0; shift < 32; shift += 8) {
            result.hash ^= (bits >> shift) & 255u;
            result.hash *= 1099511628211ULL;
        }
        if (std::isfinite(value)) {
            ++result.finite;
            result.sq_norm += double(value) * value;
        }
    }
    return result;
}

int go(int profile_mode) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Workload w;
    check(configure_h100_reference());
    if (profile_mode >= 0) {
        for (int i = 0; i < inputs; ++i) w.run(i, profile_mode, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        w.run(0, profile_mode, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(stream));
        return 0;
    }

    std::array<Graph, inputs> graphs;
    for (int i = 0; i < inputs; ++i) {
        graphs[i].capture(w, i, Production, stream);
        check(cudaMemsetAsync(w.cases[i].y, 0xff, elements * sizeof(float), stream));
    }
    auto launch_window = [&] {
        for (const auto& graph : graphs) check(cudaGraphLaunch(graph.exec, stream));
    };
    constexpr int warmup_windows = 64, windows = 96;
    for (int i = 0; i < warmup_windows; ++i) launch_window();
    check(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int i = 0; i < windows; ++i) {
        check(cudaEventRecord(start, stream));
        launch_window();
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(double(ms) / inputs);
    }
    check(cudaEventDestroy(stop)); check(cudaEventDestroy(start));

    std::array<OutputFingerprint, inputs> outputs;
    bool valid = true;
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const auto timed = read_output(p.y);
        outputs[i] = fingerprint(timed);
        check(cudaMemsetAsync(p.y, 0xff, elements * sizeof(float), stream));
        check(cudaGraphLaunch(graphs[i].exec, stream));
        check(cudaStreamSynchronize(stream));
        const auto replayed = read_output(p.y);
        valid &= outputs[i].finite == elements && outputs[i].sq_norm > 0
              && std::memcmp(timed.data(), replayed.data(), elements * sizeof(float)) == 0;
    }
    check(cudaStreamDestroy(stream));
    std::cout << std::setprecision(12) << "RESULT {\"device\":\"" << prop.name << "\",\"sm_count\":"
              << prop.multiProcessorCount << ",\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"mlp_width\":" << expanded << ",\"inputs_per_window\":"
              << inputs << ",\"warmup_windows\":" << warmup_windows << ",\"windows\":" << windows
              << ",\"graph_nodes\":" << graphs[0].nodes << ",\"timings\":";
    print_samples(times);
    std::cout << ",\"outputs_pass\":" << (valid ? "true" : "false") << ",\"outputs\":[";
    for (int i = 0; i < inputs; ++i) {
        const auto& o = outputs[i];
        std::cout << (i ? "," : "") << "{\"fnv1a64\":\"" << std::hex << o.hash << std::dec
                  << "\",\"elements\":" << elements << ",\"finite\":" << o.finite
                  << ",\"l2\":" << std::sqrt(o.sq_norm) << "}";
    }
    std::cout << "]}\n";
    return valid ? 0 : 2;
}
#else
int go(int profile_mode) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 9 || !std::strstr(prop.name, "H100")) throw std::runtime_error("H100 required");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Workload w;
    check(configure_h100_visit());
    check(configure_h100_reference());
    if (profile_mode >= 0) {
        for (int i = 0; i < inputs; ++i) w.run(i, profile_mode, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        w.run(0, profile_mode, stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
        std::cout << "PROFILE " << names[profile_mode] << "\n";
        check(cudaStreamDestroy(stream));
        return 0;
    }

    Errors matched, production, hopper_control, hopper_production;
    std::array<std::vector<float>, inputs> hopper_expected;
    for (int i = 0; i < inputs; ++i) {
        const auto& v = w.cases[i];
        auto x = read_output(v.x);
        auto result = [&](int mode) {
            check(cudaMemsetAsync(v.y, 0xff, elements * sizeof(float), stream));
            w.run(i, mode, stream);
            check(cudaStreamSynchronize(stream));
            return read_output(v.y);
        };
        const auto control = result(Control), fused = result(Fused), ref = result(Production);
        hopper_expected[i] = result(Hopper);
        matched.add(control, fused, x);
        production.add(ref, fused, x);
        hopper_control.add(control, hopper_expected[i], x);
        hopper_production.add(ref, hopper_expected[i], x);
    }
    auto matches_control = [](const Errors& e) {
        return !e.nonfinite && e.sq_update > 0 && e.update_relative() < .01 && e.max_row_rel_update < .04;
    };
    auto matches_production = [](const Errors& e) {
        return !e.nonfinite && e.sq_update > 0 && e.relative() < .01 && e.update_relative() < .02
               && e.max_row_rel_update < .075;
    };

    std::array<std::array<Graph, inputs>, modes> graphs;
    for (int mode = 0; mode < modes; ++mode) for (int i = 0; i < inputs; ++i) {
        graphs[mode][i].capture(w, i, mode, stream);
        check(cudaGraphLaunch(graphs[mode][i].exec, stream));
    }
    check(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    std::array<int, modes> order{Control, Fused, Production, Hopper};
    std::array<std::vector<double>, modes> samples;
    do {
        for (int mode : order) {
            check(cudaEventRecord(start, stream));
            for (auto& graph : graphs[mode]) check(cudaGraphLaunch(graph.exec, stream));
            check(cudaEventRecord(stop, stream));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            samples[mode].push_back(double(ms) / inputs);
        }
    } while (std::next_permutation(order.begin(), order.end()));
    check(cudaEventDestroy(stop)); check(cudaEventDestroy(start));
    // Reuse the exact captured descriptors and buffers. Rotate input order and
    // poison destinations before replay to catch stale or incompletely written tiles.
    constexpr int repeat_rounds = 3;
    int replay_mismatches = 0;
    for (int round = 0; round < repeat_rounds; ++round) {
        for (int i = 0; i < inputs; ++i) {
            const int id = (round + i) % inputs;
            check(cudaMemsetAsync(w.cases[id].y, 0xff, elements * sizeof(float), stream));
            check(cudaGraphLaunch(graphs[Hopper][id].exec, stream));
        }
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < inputs; ++i) {
            const auto actual = read_output(w.cases[i].y);
            replay_mismatches += std::memcmp(actual.data(), hopper_expected[i].data(),
                                              elements * sizeof(float)) != 0;
        }
    }
    const bool outputs_pass = matches_control(matched) && matches_production(production)
        && matches_control(hopper_control) && matches_production(hopper_production) && !replay_mismatches;
    std::cout << std::setprecision(9) << "RESULT {\"device\":\"" << prop.name << "\",\"sm_count\":"
              << prop.multiProcessorCount << ",\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"heads\":4,\"head_dim\":64,\"width\":256,\"mlp_width\":1024,\"inputs_per_window\":"
              << inputs << ",\"windows_per_mode\":" << samples[0].size() << ",\"outputs_pass\":"
              << (outputs_pass ? "true" : "false") << ",\"fused_vs_control\":";
    matched.print();
    std::cout << ",\"fused_vs_production\":"; production.print();
    std::cout << ",\"hopper_vs_control\":"; hopper_control.print();
    std::cout << ",\"hopper_vs_production\":"; hopper_production.print();
    std::cout << ",\"hopper_repeatability\":{\"full_batch_replays\":" << repeat_rounds * inputs
              << ",\"bitwise_mismatching_replays\":" << replay_mismatches << '}';
    std::cout << ",\"timings\":{";
    for (int m = 0; m < modes; ++m) {
        std::cout << (m ? ",\"" : "\"") << names[m] << "\":";
        print_samples(samples[m]);
    }
    std::cout << "},\"graph_nodes\":{";
    for (int m = 0; m < modes; ++m)
        std::cout << (m ? ",\"" : "\"") << names[m] << "\":" << graphs[m][0].nodes;
    std::cout << "}}\n";
    check(cudaStreamDestroy(stream));
    return outputs_pass ? 0 : 2;
}
#endif
}

int main(int argc, char** argv) {
    try {
        if (argc == 1) return go(-1);
        if (argc == 3 && std::string(argv[1]) == "--profile")
            for (int m = 0; m < modes; ++m) if (argv[2] == std::string(names[m])) return go(m);
        throw std::runtime_error("Usage: h100_visit_bench [--profile control|fused|production|hopper]");
    } catch (const std::exception& e) {
        std::cerr << "H100 visit benchmark: " << e.what() << '\n';
        return 1;
    }
}
