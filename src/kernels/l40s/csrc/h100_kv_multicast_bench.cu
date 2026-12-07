#include "h100_kv_multicast_probe.cuh"
#include "flash_attn_stages.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using BF = __nv_bfloat16;
constexpr int heads = 4, dim = 64, visits = 6, rounds = 24, repeats = 6;
constexpr std::array<const char*, 4> mode_names{
    "independent_tma", "multicast_tma", "cp_async", "independent_tma_cluster_sync"};
constexpr int modes = mode_names.size();

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&ptr, sizeof(T) * n)); }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__device__ float sample(uint32_t i, uint32_t key) {
    uint32_t x = i + key * 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (int(x & 511u) - 256) / 256.0f;
}

__global__ void init_inputs(BF* q, BF* k, BF* v, BF* dO, int n, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        q[i] = __float2bfloat16_rn(sample(i, seed));
        k[i] = __float2bfloat16_rn(sample(i, seed + 1));
        v[i] = __float2bfloat16_rn(sample(i, seed + 2));
        dO[i] = __float2bfloat16_rn(sample(i, seed + 3));
    }
}

// Generate the saved tensors with our real attention forward. Setup is outside timed graphs.
__global__ void attention_forward(const BF* q, const BF* k, const BF* v, BF* o, float* lse, int B, int T) {
    extern __shared__ __align__(16) unsigned char smem[];
    hutter_l40s::stage_flash_attn_fwd<true, true>(q, k, v, o, lse, B, T, smem);
}

__global__ void row_delta(const BF* o, const BF* dO, float* delta, int batch, int seq) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= batch * heads * seq) return;
    int h = row / seq % heads, b = row / (seq * heads), t = row % seq;
    int offset = ((b * seq + t) * heads + h) * dim;
    float sum = 0;
    for (int d = 0; d < dim; ++d) sum += __bfloat162float(o[offset + d]) * __bfloat162float(dO[offset + d]);
    delta[row] = sum;
}

struct Inputs {
    int batch, seq, elements;
    DeviceBuffer<BF> q, k, v, dO;
    DeviceBuffer<float> lse, delta;
    std::vector<KvProbe> handles;

    Inputs(int B, int T, int count, cudaStream_t stream)
        : batch(B), seq(T), elements(B * heads * T * dim),
          q(elements * count), k(elements * count), v(elements * count), dO(elements * count),
          lse(elements / dim * count), delta(elements / dim * count), handles(count) {
        DeviceBuffer<BF> attention_output(elements);
        for (int i = 0; i < count; ++i) {
            int off = i * elements;
            init_inputs<<<(elements + 255) / 256, 256, 0, stream>>>(
                q.ptr + off, k.ptr + off, v.ptr + off, dO.ptr + off, elements, 42 + i * 4);
            int tiles = batch * heads * ((T + 63) / 64);
            attention_forward<<<tiles, 128, 44032, stream>>>(
                q.ptr + off, k.ptr + off, v.ptr + off, attention_output.ptr, lse.ptr + off / dim, B, T);
            int rows = elements / dim;
            row_delta<<<(rows + 255) / 256, 256, 0, stream>>>(
                attention_output.ptr, dO.ptr + off, delta.ptr + off / dim, B, T);
            check(cudaGetLastError());
            KvProbe& p = handles[i];
            p.q = q.ptr + off;
            p.k = k.ptr + off;
            p.v = v.ptr + off;
            p.dO = dO.ptr + off;
            p.lse = lse.ptr + off / dim;
            p.delta = delta.ptr + off / dim;
            p.batch = B;
            p.seq = T;
            prepare_kv_probe(p);
        }
        check(cudaStreamSynchronize(stream));
    }
};

struct Outputs {
    DeviceBuffer<BF> dk, dv;
    explicit Outputs(int elements) : dk(elements), dv(elements) {}
    void poison(int elements, cudaStream_t stream) {
        // BF16 0xffff is NaN, including any lane an incomplete writer misses.
        check(cudaMemsetAsync(dk.ptr, 0xff, elements * sizeof(BF), stream));
        check(cudaMemsetAsync(dv.ptr, 0xff, elements * sizeof(BF), stream));
    }
};

__global__ void compare_bits(const BF* ak, const BF* av, const BF* bk, const BF* bv, int n, unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t x = __bfloat16_as_ushort(ak[i]), y = __bfloat16_as_ushort(av[i]);
    if (x != __bfloat16_as_ushort(bk[i]) || (x & 0x7f80) == 0x7f80) atomicAdd(errors, 1u);
    if (y != __bfloat16_as_ushort(bv[i]) || (y & 0x7f80) == 0x7f80) atomicAdd(errors + 1, 1u);
}

void run(const KvProbe& p, int mode, Outputs& out, cudaStream_t stream) {
    check(launch_kv_probe(p, mode, out.dk.ptr, out.dv.ptr, stream));
}

void check_modes(const Inputs& in, Outputs& out, cudaStream_t stream) {
    Outputs original(in.elements);
    DeviceBuffer<unsigned> errors(2);
    check(cudaMemsetAsync(errors.ptr, 0, 2 * sizeof(unsigned), stream));
    for (const KvProbe& p : in.handles) {
        const bool first = &p == in.handles.data();
        if (first) std::fprintf(stderr, "Checking B%d T%d cp.async reference\n", in.batch, in.seq);
        original.poison(in.elements, stream);
        run(p, 2, original, stream);
        if (first) check(cudaStreamSynchronize(stream));
        for (int mode : {0, 1, 3}) {
            if (first) std::fprintf(stderr, "Checking B%d T%d %s\n", in.batch, in.seq, mode_names[mode]);
            out.poison(in.elements, stream);
            run(p, mode, out, stream);
            compare_bits<<<(in.elements + 255) / 256, 256, 0, stream>>>(
                original.dk.ptr, original.dv.ptr, out.dk.ptr, out.dv.ptr, in.elements, errors.ptr);
            check(cudaGetLastError());
            if (first) check(cudaStreamSynchronize(stream));
        }
    }
    unsigned counts[2];
    check(cudaMemcpyAsync(counts, errors.ptr, sizeof(counts), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (counts[0] || counts[1]) throw std::runtime_error("dK/dV mismatch or nonfinite output against cp.async: " +
        std::to_string(counts[0]) + "/" + std::to_string(counts[1]));
}

template <class T>
std::vector<T> download(const T* device, int count) {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), device, sizeof(T) * count, cudaMemcpyDeviceToHost));
    return host;
}

float as_float(uint16_t bf) {
    uint32_t u = uint32_t(bf) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return as_float(uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16));
}

struct Errors { double dk, dv; };

// Independently calculate both gradients from saved normalization and output-gradient rows.
Errors check_host(const Inputs& in, const Outputs& out) {
    int B = in.batch, T = in.seq, n = in.elements;
    auto bf = [=](const BF* p) { return download(reinterpret_cast<const uint16_t*>(p), n); };
    auto q = bf(in.q.ptr), k = bf(in.k.ptr), v = bf(in.v.ptr), dO = bf(in.dO.ptr);
    auto lse = download(in.lse.ptr, n / dim), delta = download(in.delta.ptr, n / dim);
    auto dk = bf(out.dk.ptr), dv = bf(out.dv.ptr);
    double err_k = 0, err_v = 0, norm_k = 0, norm_v = 0;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < heads; ++h) {
            int first_row = (b * heads + h) * T;
            for (int ki = 0; ki < T; ++ki) {
                int k_row = (first_row + ki) * dim;
                double gk[dim] = {}, gv[dim] = {};
                for (int qi = ki; qi < T; ++qi) {
                    int q_row = (first_row + qi) * dim, o_row = ((b * T + qi) * heads + h) * dim;
                    double dot = 0, dprob = 0;
                    for (int d = 0; d < dim; ++d) {
                        dot += as_float(q[q_row + d]) * as_float(k[k_row + d]);
                        dprob += as_float(dO[o_row + d]) * as_float(v[k_row + d]);
                    }
                    double prob = std::exp(dot * 0.125 - lse[first_row + qi]);
                    float prob_bf = round_bf16(float(prob));
                    float ds_bf = round_bf16(float(prob * (dprob - delta[first_row + qi])));
                    for (int d = 0; d < dim; ++d) {
                        gk[d] += ds_bf * as_float(q[q_row + d]);
                        gv[d] += prob_bf * as_float(dO[o_row + d]);
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    double ref_k = round_bf16(float(gk[d] * 0.125));
                    double ref_v = round_bf16(float(gv[d]));
                    err_k += std::pow(as_float(dk[k_row+d]) - ref_k, 2);
                    err_v += std::pow(as_float(dv[k_row+d]) - ref_v, 2);
                    norm_k += ref_k * ref_k;
                    norm_v += ref_v * ref_v;
                }
            }
        }
    }
    Errors errors{std::sqrt(err_k / norm_k), std::sqrt(err_v / norm_v)};
    if (!(errors.dk < 0.005 && errors.dv < 0.005)) throw std::runtime_error("Independent CPU gradient check failed: " +
        std::to_string(errors.dk) + "/" + std::to_string(errors.dv));
    return errors;
}

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    void capture(const Inputs& in, Outputs& out, int mode, int passes, cudaStream_t stream) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < passes; ++i) run(in.handles[i], mode, out, stream);
        check(cudaStreamEndCapture(stream, &graph));
        size_t nodes = 0;
        check(cudaGraphGetNodes(graph, nullptr, &nodes));
        if (nodes != size_t(passes)) throw std::runtime_error("Unexpected CUDA graph node count");
        check(cudaGraphInstantiate(&exec, graph, 0));
    }
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

using Samples = std::array<std::vector<double>, modes>;

Samples measure(const Inputs& in, Outputs& out, int passes, cudaStream_t stream) {
    std::array<Graph, modes> graphs;
    for (int m = 0; m < modes; ++m) graphs[m].capture(in, out, m, passes, stream);
    for (int warm = 0; warm < 12; ++warm)
        for (auto& graph : graphs) check(cudaGraphLaunch(graph.exec, stream));
    check(cudaStreamSynchronize(stream));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    Samples samples;
    // Run all 24 permutations once so every arm occupies each position six times.
    std::array<int, modes> order = {0, 1, 2, 3};
    for (int round = 0; round < rounds; ++round) {
        for (int mode : order) {
            check(cudaEventRecord(start, stream));
            for (int j = 0; j < repeats; ++j) check(cudaGraphLaunch(graphs[mode].exec, stream));
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            samples[mode].push_back(double(ms) / repeats);
        }
        std::next_permutation(order.begin(), order.end());
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return samples;
}

void print_samples(const Samples& samples) {
    std::cout << "{";
    for (int mode = 0; mode < modes; ++mode) {
        if (mode) std::cout << ",";
        const auto& xs = samples[mode];
        auto sorted = xs;
        std::sort(sorted.begin(), sorted.end());
        double med = (sorted[sorted.size()/2 - 1] + sorted[sorted.size()/2]) / 2;
        std::cout << "\"" << mode_names[mode] << "\":{\"mean_ms\":"
                  << std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size() << ",\"median_ms\":"
                  << med << ",\"samples_ms\":[";
        for (size_t i = 0; i < xs.size(); ++i) std::cout << (i ? "," : "") << xs[i];
        std::cout << "]}";
    }
    std::cout << "}";
}

int bench() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 9 || prop.minor != 0 || !std::strstr(prop.name, "H100"))
        throw std::runtime_error("This benchmark requires an H100");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::array<int, 2> small_lengths{80, 144};
    std::array<Errors, 2> cpu_errors;
    for (size_t i = 0; i < small_lengths.size(); ++i) {
        Inputs small(2, small_lengths[i], 1, stream);
        Outputs out(small.elements);
        check_modes(small, out, stream);
        cpu_errors[i] = check_host(small, out);
    }
    Inputs full(16, 1024, visits, stream);
    Outputs out(full.elements);
    check_modes(full, out, stream);
    std::fprintf(stderr, "Timing one visit, then six distinct visits\n");
    auto single = measure(full, out, 1, stream);
    auto six = measure(full, out, visits, stream);
    check(cudaStreamDestroy(stream));
    std::cout << std::setprecision(9) << "RESULT {\"device\":\"" << prop.name << "\",\"sm_count\":"
              << prop.multiProcessorCount << ",\"batch\":16,\"sequence\":1024,\"heads\":4,\"head_dim\":64"
              << ",\"cluster_blocks\":2,\"windows_per_mode\":" << rounds << ",\"replays_per_window\":" << repeats
              << ",\"six_distinct_inputs\":true,\"all_dk_dv_bitwise_equal_to_cp_async\":true,\"cpu_reference\":[";
    for (size_t i = 0; i < small_lengths.size(); ++i) {
        std::cout << (i ? "," : "") << "{\"sequence\":" << small_lengths[i]
                  << ",\"dk_relative_l2\":" << cpu_errors[i].dk << ",\"dv_relative_l2\":" << cpu_errors[i].dv << "}";
    }
    std::cout << "],\"one_visit\":";
    print_samples(single);
    std::cout << ",\"six_visits\":";
    print_samples(six);
    std::cout << "}" << std::endl;
    return 0;
}
} // namespace

int main() {
    try {
        return bench();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "H100 K/V benchmark: %s\n", e.what());
        return 1;
    }
}
