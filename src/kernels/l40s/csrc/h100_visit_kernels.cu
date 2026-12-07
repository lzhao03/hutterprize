#include "h100_visit_kernels.cuh"
#include "h100_visit_wgmma.cuh"

#include <cooperative_groups.h>
#include <mma.h>
#include <math_constants.h>

namespace cg = cooperative_groups;
namespace wm = nvcuda::wmma;

namespace {
using BF = __nv_bfloat16;
constexpr int rows = 64, width = 256, head_dim = 64, heads = 4, expansion = 1024;
constexpr int threads = 256, warps = threads / 32;
constexpr int tile_elements = rows * width;
constexpr int head_elements = rows * head_dim;
constexpr int half_rows = rows / 2;

struct alignas(32) WarpScratch { float tile[warps][16 * 16]; };
struct alignas(32) AttnTile {
    BF k[head_elements], v[head_elements], probabilities[head_elements];
    float scores[head_elements];
};
struct alignas(32) Attention {
    BF q[tile_elements];
    float o[tile_elements], maximum[heads][rows], denominator[heads][rows];
    union { BF norm[tile_elements]; AttnTile tile; };
};
struct alignas(32) Mlp {
    BF norm[half_rows * width], gelu[half_rows * expansion];
};
struct alignas(32) PostAttention {
    // The first array aliases Attention::q after attention has completed.
    BF attn[tile_elements];
    float mid[tile_elements];
    Mlp mlp;
};
struct alignas(32) ClusterAttention {
    Attention a;
    BF owned_k[tile_elements], owned_v[tile_elements];
};
struct alignas(32) Fused {
    WarpScratch product;
    union { ClusterAttention front; PostAttention post; };
};
static_assert(sizeof(Fused) <= 227 * 1024);

struct alignas(32) NativePost {
    union { BF attn[tile_elements]; BF activation[rows * expansion]; };
    float mid[tile_elements];
};
struct NativeFused {
    h100_wg::Pipeline product;
    union { ClusterAttention front; NativePost post; };
};
// A SW128 TMA destination starts at phase zero on a 1024-byte boundary.
constexpr size_t native_smem_bytes = sizeof(NativeFused) + alignof(NativeFused) - 1;
static_assert(alignof(NativeFused) >= 1024 && native_smem_bytes <= 227 * 1024);
struct alignas(32) Prepare {
    WarpScratch product;
    BF norm[tile_elements];
};
struct alignas(32) MlpStage { WarpScratch product; Mlp mlp; };

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float sum_warp(float x) {
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) x += __shfl_xor_sync(0xffffffff, x, delta);
    return x;
}

template<int R>
__device__ void normalize(const float* x, const float* w, const float* b, BF* result) {
    const int lane = threadIdx.x % 32;
    for (int r = threadIdx.x / 32; r < R; r += warps) {
        float features[8], sum = 0.f, squares = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            features[i] = x[r * width + 8 * lane + i];
            sum += features[i];
        }
        const float mean = sum_warp(sum) / width;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d = features[i] - mean;
            squares += d * d;
        }
        const float inv = rsqrtf(sum_warp(squares) / width + 1.e-5f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = lane * 8 + i;
            result[r * width + c] = __float2bfloat16_rn((features[i] - mean) * inv * w[c] + b[c]);
        }
    }
    __syncthreads();
}

// Accumulate a dense output tile on Tensor Cores. The warp writes its FP32
// fragment to its private shared tile to apply bias and the selected epilogue.
template<int R, int K, int N, class Store>
__device__ void linear(const BF* input, const BF* weight, const float* bias,
                       WarpScratch& scratch, Store store) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int t = warp; t < (R / 16) * (N / 16); t += warps) {
        const int r = (t / (N / 16)) * 16, c = (t % (N / 16)) * 16;
        wm::fragment<wm::accumulator,16,16,16,float> out;
        wm::fill_fragment(out, 0.f);
        #pragma unroll 1
        for (int k = 0; k < K; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,BF,wm::row_major> a;
            wm::fragment<wm::matrix_b,16,16,16,BF,wm::col_major> b;
            wm::load_matrix_sync(a, input + r * K + k, K);
            wm::load_matrix_sync(b, weight + c * K + k, K);
            wm::mma_sync(out, a, b, out);
        }
        wm::store_matrix_sync(scratch.tile[warp], out, 16, wm::mem_row_major);
        __syncwarp();
        for (int pair = lane; pair < 128; pair += 32) {
            const int i = 2 * pair, col = c + i % 16;
            const float even = bf(scratch.tile[warp][i] + bf(bias[col]));
            const float odd = bf(scratch.tile[warp][i + 1] + bf(bias[col + 1]));
            store(r + i / 16, col, even, odd);
        }
        __syncwarp();
    }
    __syncthreads();
}

template<int R, int K, int N, class Store>
__device__ void project(const BF* input, const BF* weight, const float* bias, WarpScratch& scratch,
                        const CUtensorMap*, int first_weight_row, Store store) {
    linear<R,K,N>(input, weight + first_weight_row * K, bias, scratch, store);
}

template<int R, int K, int N, class Store>
__device__ void project(const BF* input, const BF*, const float* bias, h100_wg::Pipeline& pipeline,
                        const CUtensorMap* map, int first_weight_row, Store store) {
    h100_wg::linear<R,K,N>(input, map, first_weight_row, bias, pipeline, store);
}

template<bool Rotary, class Scratch>
__device__ void qkv_projection(const H100Visit& p, int position, int projection,
                               const BF* norm, BF* dst, Scratch& tmp, const CUtensorMap* map = nullptr) {
    project<rows,width,width>(norm, p.qkv_w, p.qkv_b + projection * width, tmp,
        map, projection * width, [&](int r, int c, float even, float odd) {
            if constexpr (Rotary) {
                const int i = (position + r) * 32 + (c % head_dim) / 2;
                const float cs = bf(p.rope_cos[i]), sn = bf(p.rope_sin[i]);
                const float e = bf(even * cs) - bf(odd * sn);
                odd = bf(even * sn) + bf(odd * cs);
                even = e;
            }
            *reinterpret_cast<__nv_bfloat162*>(dst + r * width + c) = __floats2bfloat162_rn(even, odd);
        });
}

__device__ void init_attention(Attention& a) {
    for (int i = threadIdx.x; i < tile_elements; i += threads) a.o[i] = 0.f;
    for (int i = threadIdx.x; i < heads * rows; i += threads) {
        a.maximum[i / rows][i % rows] = -CUDART_INF_F;
        a.denominator[i / rows][i % rows] = 0.f;
    }
    __syncthreads();
}

__device__ __forceinline__ unsigned cluster_address(const BF* local, unsigned rank) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(local));
    unsigned mapped;
    asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(addr), "r"(rank));
    return mapped;
}

__device__ __forceinline__ uint4 read_cluster_vector(unsigned addr) {
    uint4 x;
    asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(addr) : "memory");
    return x;
}

// Per head and key panel, compute QK^T, online softmax, then P @ V. The
// staged and clustered kernels use exactly the same softmax order and rounding.
template<bool Remote>
__device__ void attend_to_panel(Attention& a, int h, int q_tile, int k_tile,
                                const BF* key, const BF* value, unsigned rank = 0) {
    unsigned key_addr = 0, value_addr = 0;
    if constexpr (Remote) {
        key_addr = cluster_address(key, rank);
        value_addr = cluster_address(value, rank);
    }
    AttnTile& t = a.tile;
    for (int vec = threadIdx.x; vec < head_elements / 8; vec += threads) {
        const int i = vec * 8, src = (i / head_dim) * width + h * head_dim + i % head_dim;
        uint4 k, v;
        if constexpr (Remote) {
            k = read_cluster_vector(key_addr + src * sizeof(BF));
            v = read_cluster_vector(value_addr + src * sizeof(BF));
        } else {
            k = *reinterpret_cast<const uint4*>(key + src);
            v = *reinterpret_cast<const uint4*>(value + src);
        }
        reinterpret_cast<uint4*>(t.k)[vec] = k;
        reinterpret_cast<uint4*>(t.v)[vec] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int f = warp; f < 16; f += warps) {
        const int r = (f / 4) * 16, c = (f % 4) * 16;
        wm::fragment<wm::accumulator,16,16,16,float> scores;
        wm::fill_fragment(scores, 0.f);
        #pragma unroll
        for (int k = 0; k < head_dim; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,BF,wm::row_major> q;
            wm::fragment<wm::matrix_b,16,16,16,BF,wm::col_major> key_frag;
            wm::load_matrix_sync(q, a.q + r * width + h * head_dim + k, width);
            wm::load_matrix_sync(key_frag, t.k + c * head_dim + k, head_dim);
            wm::mma_sync(scores, q, key_frag, scores);
        }
        wm::store_matrix_sync(t.scores + r * rows + c, scores, rows, wm::mem_row_major);
    }
    __syncthreads();
    for (int r = warp; r < rows; r += warps) {
        float s0 = t.scores[r * rows + lane] * 0.125f;
        float s1 = t.scores[r * rows + lane + 32] * 0.125f;
        if (k_tile == q_tile && lane > r) s0 = -CUDART_INF_F;
        if (k_tile == q_tile && lane + 32 > r) s1 = -CUDART_INF_F;
        const float prev = a.maximum[h][r];
        float m = fmaxf(prev, fmaxf(s0, s1));
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff,m,delta));
        const float alpha = expf(prev - m);
        const float p0 = expf(s0 - m), p1 = expf(s1 - m);
        t.probabilities[r * rows + lane] = __float2bfloat16_rn(p0);
        t.probabilities[r * rows + lane + 32] = __float2bfloat16_rn(p1);
        const float total = sum_warp(p0 + p1);
        if (lane == 0) {
            a.maximum[h][r] = m;
            a.denominator[h][r] = a.denominator[h][r] * alpha + total;
        }
        a.o[r * width + h * head_dim + lane] *= alpha;
        a.o[r * width + h * head_dim + lane + 32] *= alpha;
    }
    __syncthreads();
    for (int f = warp; f < 16; f += warps) {
        const int r = (f / 4) * 16, c = (f % 4) * 16;
        float* result = a.o + r * width + h * head_dim + c;
        wm::fragment<wm::accumulator,16,16,16,float> acc;
        wm::load_matrix_sync(acc, result, width, wm::mem_row_major);
        #pragma unroll
        for (int k = 0; k < rows; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,BF,wm::row_major> p;
            wm::fragment<wm::matrix_b,16,16,16,BF,wm::row_major> v;
            wm::load_matrix_sync(p, t.probabilities + r * rows + k, rows);
            wm::load_matrix_sync(v, t.v + k * head_dim + c, head_dim);
            wm::mma_sync(acc, p, v, acc);
        }
        wm::store_matrix_sync(result, acc, width, wm::mem_row_major);
    }
    __syncthreads();
}

__device__ void finish_attention(Attention& a, BF* dst) {
    for (int i = threadIdx.x; i < tile_elements; i += threads) {
        dst[i] = __float2bfloat16_rn(a.o[i] / a.denominator[(i % width) / head_dim][i / width]);
    }
    __syncthreads();
}

template<class Scratch>
__device__ void output_projection(const H100Visit& p, const BF* attn, const float* residual,
                                  float* mid, Scratch& scratch, const CUtensorMap* map = nullptr) {
    project<rows,width,width>(attn, p.out_w, p.out_b, scratch, map, 0, [&](int r, int c, float a, float b) {
        const int i = r * width + c;
        mid[i] = residual[i] + a;
        mid[i + 1] = residual[i + 1] + b;
    });
}

__device__ __forceinline__ BF gelu(float x) {
    return __float2bfloat16_rn(0.5f * x * (1.f + erff(x * 0.7071067811865475f)));
}

__device__ void finish_mlp(const H100Visit& p, const float* mid, float* y, Mlp& m, WarpScratch& tmp) {
    for (int first = 0; first < rows; first += half_rows) {
        const float* residual = mid + first * width;
        normalize<half_rows>(residual, p.ln2_w, p.ln2_b, m.norm);
        linear<half_rows,width,expansion>(m.norm, p.up_w, p.up_b, tmp, [&](int r, int c, float a, float b) {
            m.gelu[r * expansion + c] = gelu(a);
            m.gelu[r * expansion + c + 1] = gelu(b);
        });
        linear<half_rows,expansion,width>(m.gelu, p.down_w, p.down_b, tmp, [&](int r, int c, float a, float b) {
            const int i = r * width + c;
            y[first * width + i] = residual[i] + a;
            y[first * width + i + 1] = residual[i + 1] + b;
        });
    }
}

// The full 64-row MLP uses 128 KiB for GELU and 64 KiB for the residual. Keep
// the low half of that residual in registers while the up projection uses its
// shared-memory slot for the normalized rows; restore it for the final add.
__device__ void finish_native_mlp(const H100Visit& p, const H100VisitWeightMaps& maps,
                                  NativePost& post, float* y, h100_wg::Pipeline& pipeline) {
    constexpr int saved_per_thread = tile_elements / (2 * threads);
    float saved[saved_per_thread];
    #pragma unroll
    for (int i = 0; i < saved_per_thread; ++i)
        saved[i] = post.mid[i * threads + threadIdx.x];
    normalize<rows>(post.mid, p.ln2_w, p.ln2_b, post.activation);
    auto* normalized = reinterpret_cast<BF*>(post.mid);
    for (int i = threadIdx.x; i < tile_elements / 8; i += threads)
        reinterpret_cast<uint4*>(normalized)[i] = reinterpret_cast<const uint4*>(post.activation)[i];
    __syncthreads();
    h100_wg::linear<rows,width,expansion>(normalized, &maps.up, 0, p.up_b, pipeline,
        [&](int r, int c, float even, float odd) {
            post.activation[r * expansion + c] = gelu(even);
            post.activation[r * expansion + c + 1] = gelu(odd);
        });
    #pragma unroll
    for (int i = 0; i < saved_per_thread; ++i)
        post.mid[i * threads + threadIdx.x] = saved[i];
    __syncthreads();
    h100_wg::linear<rows,expansion,width>(post.activation, &maps.down, 0, p.down_b, pipeline,
        [&](int r, int c, float even, float odd) {
            const int i = r * width + c;
            y[i] = post.mid[i] + even;
            y[i + 1] = post.mid[i + 1] + odd;
        });
}

__global__ void visit_qkv(H100Visit p) {
    extern __shared__ __align__(32) char mem[];
    Prepare& s = *reinterpret_cast<Prepare*>(mem);
    const int start = blockIdx.x * rows, pos = start % p.seq, off = start * width;
    normalize<rows>(p.x + off, p.ln1_w, p.ln1_b, s.norm);
    qkv_projection<true>(p, pos, 0, s.norm, p.q + off, s.product);
    qkv_projection<true>(p, pos, 1, s.norm, p.k + off, s.product);
    qkv_projection<false>(p, pos, 2, s.norm, p.v + off, s.product);
}

__global__ void visit_attention(H100Visit p) {
    extern __shared__ __align__(32) char mem[];
    Attention& a = *reinterpret_cast<Attention*>(mem);
    const int start = blockIdx.x * rows, tile = (start % p.seq) / rows;
    const int off = start * width, seq_base = (start - tile * rows) * width;
    for (int i = threadIdx.x; i < tile_elements / 8; i += threads) {
        reinterpret_cast<uint4*>(a.q)[i] = reinterpret_cast<const uint4*>(p.q + off)[i];
    }
    init_attention(a);
    for (int k = 0; k <= tile; ++k) {
        const int src = seq_base + k * tile_elements;
        for (int h = 0; h < heads; ++h) attend_to_panel<false>(a, h, tile, k, p.k + src, p.v + src);
    }
    finish_attention(a, p.attn + off);
}

__global__ void visit_output(H100Visit p) {
    extern __shared__ __align__(32) char mem[];
    const int off = blockIdx.x * tile_elements;
    output_projection(p, p.attn + off, p.x + off, p.mid + off, *reinterpret_cast<WarpScratch*>(mem));
}

__global__ void visit_mlp(H100Visit p) {
    extern __shared__ __align__(32) char mem[];
    MlpStage& s = *reinterpret_cast<MlpStage*>(mem);
    const int off = blockIdx.x * tile_elements;
    finish_mlp(p, p.mid + off, p.y + off, s.mlp, s.product);
}

// Eight adjacent query blocks share a cluster. Each rank projects one K/V
// tile per round. Cross-rank readers fetch from DSM; the two barriers protect
// publication and retirement. The remaining visit stays private to the CTA.
template<class Shared>
__device__ void clustered_attention(const H100Visit& p, Shared& s, const CUtensorMap* map) {
    const auto cluster = cg::this_cluster();
    const int group_size = cluster.num_blocks(), rank = cluster.block_rank();
    const int start = blockIdx.x * rows, pos = start % p.seq;
    const int tile = pos / rows, off = start * width, seq_base = (start - pos) * width;
    normalize<rows>(p.x + off, p.ln1_w, p.ln1_b, s.front.a.norm);
    qkv_projection<true>(p, pos, 0, s.front.a.norm, s.front.a.q, s.product, map);
    init_attention(s.front.a);
    for (int first = 0; first <= tile; first += group_size) {
        const int producer_tile = first + rank, src = seq_base + producer_tile * tile_elements;
        if (first || producer_tile != tile)
            normalize<rows>(p.x + src, p.ln1_w, p.ln1_b, s.front.a.norm);
        qkv_projection<true>(p, producer_tile * rows, 1, s.front.a.norm, s.front.owned_k, s.product, map);
        qkv_projection<false>(p, producer_tile * rows, 2, s.front.a.norm, s.front.owned_v, s.product, map);
        cluster.sync();
        for (int owner = 0; owner < group_size && first + owner <= tile; ++owner) {
            for (int h = 0; h < heads; ++h)
                attend_to_panel<true>(s.front.a, h, tile, first + owner, s.front.owned_k, s.front.owned_v, owner);
        }
        cluster.sync();
    }
    finish_attention(s.front.a, s.front.a.q);
}

__global__ void visit_fused(H100Visit p) {
    extern __shared__ __align__(32) char mem[];
    Fused& s = *reinterpret_cast<Fused*>(mem);
    const int off = blockIdx.x * tile_elements;
    clustered_attention(p, s, nullptr);
    output_projection(p, s.post.attn, p.x + off, s.post.mid, s.product);
    finish_mlp(p, s.post.mid, p.y + off, s.post.mlp, s.product);
}

__global__ __launch_bounds__(threads, 1) void visit_hopper_native(
    H100Visit p, const __grid_constant__ H100VisitWeightMaps maps) {
    extern __shared__ __align__(128) char wg_mem[];
    constexpr uintptr_t mask = alignof(NativeFused) - 1;
    const uintptr_t base = (reinterpret_cast<uintptr_t>(wg_mem) + mask) & ~mask;
    NativeFused& s = *reinterpret_cast<NativeFused*>(base);
    const int off = blockIdx.x * tile_elements;
    clustered_attention(p, s, &maps.qkv);
    output_projection(p, s.post.attn, p.x + off, s.post.mid, s.product, &maps.out);
    finish_native_mlp(p, maps, s.post, p.y + off, s.product);
}

void cluster_config(int tiles, int blocks, size_t smem, cudaStream_t stream,
                    cudaLaunchConfig_t& config, cudaLaunchAttribute& attr) {
    int group = 8;
    while (tiles % group) group /= 2;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<unsigned>(group), 1, 1};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
}
}  // namespace

cudaError_t configure_h100_visit() {
    auto status = cudaFuncSetAttribute(visit_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Fused));
    if (status != cudaSuccess) return status;
    status = cudaFuncSetAttribute(visit_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Attention));
    if (status != cudaSuccess) return status;
    status = cudaFuncSetAttribute(visit_hopper_native, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  native_smem_bytes);
    if (status != cudaSuccess) return status;
    return cudaFuncSetAttribute(visit_mlp, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(MlpStage));
}

cudaError_t launch_h100_visit(const H100Visit& p, bool fused, cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0 || p.seq % rows || p.seq > 1024) return cudaErrorInvalidValue;
    const int tiles = p.seq / rows, blocks = tiles * p.batch;
    if (fused) {
        cudaLaunchAttribute attr{};
        cudaLaunchConfig_t config{};
        cluster_config(tiles, blocks, sizeof(Fused), stream, config, attr);
        return cudaLaunchKernelEx(&config, visit_fused, p);
    }
    visit_qkv<<<blocks,threads,sizeof(Prepare),stream>>>(p);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    visit_attention<<<blocks,threads,sizeof(Attention),stream>>>(p);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    visit_output<<<blocks,threads,sizeof(WarpScratch),stream>>>(p);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    visit_mlp<<<blocks,threads,sizeof(MlpStage),stream>>>(p);
    return cudaGetLastError();
}

cudaError_t prepare_h100_visit_weight_maps(const H100Visit& p, H100VisitWeightMaps& maps) {
    if (h100_wg::encode_weight(&maps.qkv, p.qkv_w, width, 3 * width) != CUDA_SUCCESS ||
        h100_wg::encode_weight(&maps.out, p.out_w, width, width) != CUDA_SUCCESS ||
        h100_wg::encode_weight(&maps.up, p.up_w, width, expansion) != CUDA_SUCCESS ||
        h100_wg::encode_weight(&maps.down, p.down_w, expansion, width) != CUDA_SUCCESS) {
        return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

cudaError_t launch_h100_visit_hopper(const H100Visit& p, const H100VisitWeightMaps& maps,
                                     cudaStream_t stream) {
    if (p.batch <= 0 || p.seq <= 0 || p.seq % rows || p.seq > 1024) return cudaErrorInvalidValue;
    const int tiles = p.seq / rows;
    cudaLaunchAttribute attr{};
    cudaLaunchConfig_t config{};
    cluster_config(tiles, p.batch * tiles, native_smem_bytes, stream, config, attr);
    return cudaLaunchKernelEx(&config, visit_hopper_native, p, maps);
}
