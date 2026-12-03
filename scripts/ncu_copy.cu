#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void traffic_probe(const unsigned *src, unsigned *dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

int main() {
    constexpr unsigned n = 1u << 25; // 128 MiB per buffer, larger than L4 L2.
    unsigned *src, *dst, got;
    check(cudaMalloc(&src, n * sizeof(unsigned)));
    check(cudaMalloc(&dst, n * sizeof(unsigned)));
    check(cudaMemset(src, 0x42, n * sizeof(unsigned)));
    check(cudaMemset(dst, 0, n * sizeof(unsigned)));
    traffic_probe<<<n / 256, 256>>>(src, dst, n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(&got, dst + n - 1, sizeof(got), cudaMemcpyDeviceToHost));
    check(cudaFree(dst));
    check(cudaFree(src));
    if (got != 0x42424242u) return 2;
    std::puts("copy kernel completed; final word verified");
}
