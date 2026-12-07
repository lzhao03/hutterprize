#include "b200_skinny_test.cuh"
#include "b200_skinny_blas.cuh"
#include "common.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Bf = __nv_bfloat16;
constexpr int rows = 32 * 1024, width = 256, hidden = 1024;
constexpr int rounds = 32, repeats = 4;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS reference failed: " + std::to_string(status));
}
template<class T> struct Buffer {
    T* data;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
};

__device__ uint32_t mix(uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
// Dyadic BF16 inputs keep these K<=1024 dot products exactly representable in FP32.
template<class T> __global__ void fill(T* dst, int count, unsigned seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = (int(mix(i ^ seed) % 31) - 15) / 32.f;
}
__global__ void expected(const float* dot, const float* bias, Bf* pure, Bf* pre, Bf* act, int n, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    pure[i] = __float2bfloat16_rn(dot[i]);
    if (bias) {
        const Bf z = __float2bfloat16_rn(dot[i] + hutter_l40s::round_bf16_to_f32(bias[i % n]));
        pre[i] = z;
        act[i] = __float2bfloat16_rn(hutter_l40s::gelu_exact(__bfloat162float(z)));
    }
}
__global__ void compare(const Bf* a, const Bf* b, int count, unsigned* wrong) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool mismatch = i < count && __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
    const auto mask = __ballot_sync(0xffffffffu, mismatch);
    if ((threadIdx.x % 32 == 0) && mask) atomicAdd(wrong, __popc(mask));
}
int blocks(int n) { return (n + 255) / 256; }
unsigned mismatches(const Bf* a, const Bf* b, int count, unsigned* scratch, cudaStream_t stream) {
    check(cudaMemsetAsync(scratch, 0, sizeof(unsigned), stream));
    compare<<<blocks(count),256,0,stream>>>(a, b, count, scratch);
    unsigned result;
    check(cudaMemcpyAsync(&result, scratch, sizeof(result), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return result;
}
void reference(cublasHandle_t handle, const Bf* x, const Bf* w, float* out, int n, int k) {
    const float alpha = 1, beta = 0;
    // Column-major view of transposed output: W times X^T, with physical row-major W[N,K].
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha,
                       w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_32F, n,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct UpGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~UpGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
};
using Timings = std::array<std::vector<double>,2>;
Timings measure_up(const std::array<UpGraph,2>& graphs, cudaStream_t stream) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int i = 0; i < 16; ++i) check(cudaGraphLaunch(graphs[i % 2].exec, stream));
    check(cudaStreamSynchronize(stream));
    Timings times;
    for (int r = 0; r < rounds; ++r) for (int j = 0; j < 2; ++j) {
        const int arm = (r + j) % 2;
        check(cudaEventRecord(start, stream));
        for (int rep = 0; rep < repeats; ++rep) check(cudaGraphLaunch(graphs[arm].exec, stream));
        check(cudaEventRecord(stop, stream));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        times[arm].push_back(ms * 1000.0 / repeats);
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    return times;
}
void timing_json(std::vector<double> v) {
    std::cout << "{\"samples_us\":[";
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::sort(v.begin(), v.end());
    std::cout << "],\"median_us\":" << (v[rounds/2-1] + v[rounds/2])/2 << '}';
}

int run() {
    cudaStream_t stream;
    cublasHandle_t handle;
    check(cudaStreamCreate(&stream));
    check(cublasCreate(&handle));
    check(cublasSetStream(handle, stream));
    const int up_count = rows * hidden, down_count = rows * width;
    Buffer<Bf> x(down_count), w(width*hidden), down_x(up_count), down_w(width*hidden);
    Buffer<float> bias(hidden), dot(up_count);
    Buffer<Bf> pure(up_count), pure_ref(up_count), pre(up_count), act(up_count), pre_ref(up_count), act_ref(up_count);
    Buffer<unsigned> scratch(1);
    fill<<<blocks(down_count),256,0,stream>>>(x.data, down_count, 103u);
    fill<<<blocks(width*hidden),256,0,stream>>>(w.data, width*hidden, 211u);
    fill<<<blocks(hidden),256,0,stream>>>(bias.data, hidden, 329u);
    fill<<<blocks(up_count),256,0,stream>>>(down_x.data, up_count, 443u);
    fill<<<blocks(width*hidden),256,0,stream>>>(down_w.data, width*hidden, 557u);
    reference(handle, x.data, w.data, dot.data, hidden, width);
    expected<<<blocks(up_count),256,0,stream>>>(dot.data,bias.data,pure_ref.data,pre_ref.data,act_ref.data,hidden,up_count);
    check(cudaStreamSynchronize(stream));
    const auto up_lt = skinny_blas::measure(rows,hidden,width,x.data,w.data,pure.data,stream,[&]() {
        return mismatches(pure.data,pure_ref.data,up_count,scratch.data,stream) == 0;
    });
    check(configure_skinny_up());
    std::array<UpGraph,2> graphs;
    std::array<unsigned,2> pre_wrong{}, act_wrong{};
    for (int arm = 0; arm < 2; ++arm) {
        auto& g = graphs[arm];
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        check(launch_skinny_up(arm != 0,x.data,w.data,bias.data,pre.data,act.data,rows,stream));
        check(cudaStreamEndCapture(stream,&g.graph));
        check(cudaGraphInstantiate(&g.exec,g.graph,0));
        check(cudaMemsetAsync(pre.data,0xff,up_count*sizeof(Bf),stream));
        check(cudaMemsetAsync(act.data,0xff,up_count*sizeof(Bf),stream));
        check(cudaGraphLaunch(g.exec,stream));
        pre_wrong[arm] = mismatches(pre.data,pre_ref.data,up_count,scratch.data,stream);
        act_wrong[arm] = mismatches(act.data,act_ref.data,up_count,scratch.data,stream);
    }
    const auto first = measure_up(graphs,stream);
    const auto confirmation = measure_up(graphs,stream);
    reference(handle, down_x.data, down_w.data, dot.data, width, hidden);
    expected<<<blocks(down_count),256,0,stream>>>(dot.data,nullptr,pure_ref.data,nullptr,nullptr,width,down_count);
    check(cudaStreamSynchronize(stream));
    const auto down_lt = skinny_blas::measure(rows,width,hidden,down_x.data,down_w.data,pure.data,stream,[&]() {
        return mismatches(pure.data,pure_ref.data,down_count,scratch.data,stream) == 0;
    });
    int blas_version;
    check(cublasGetVersion(handle,&blas_version));
    std::cout << "RESULT {\"batch\":32,\"sequence\":1024,\"rows\":" << rows
              << ",\"cublas_version\":" << blas_version << ",\"real_up\":{";
    for (int arm = 0; arm < 2; ++arm) {
        std::cout << (arm ? ",\"transposed_128x64\":{" : "\"original_64x128\":{")
                  << "\"pre_mismatches\":" << pre_wrong[arm] << ",\"gelu_mismatches\":" << act_wrong[arm]
                  << ",\"timing\":";
        timing_json(first[arm]);
        std::cout << ",\"confirmation\":";
        timing_json(confirmation[arm]);
        std::cout << '}';
    }
    std::cout << "},\"cublaslt_up\":";
    skinny_blas::print_json(std::cout,up_lt);
    std::cout << ",\"cublaslt_down\":";
    skinny_blas::print_json(std::cout,down_lt);
    const bool pass = pre_wrong[0] == 0 && pre_wrong[1] == 0 && act_wrong[0] == 0 && act_wrong[1] == 0;
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cublasDestroy(handle));
    check(cudaStreamDestroy(stream));
    return pass ? 0 : 2;
}
}
int main() {
    try { return run(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
