#pragma once

// Included after the common H100Visit benchmark fixture.
namespace visit_check {
struct Tensor {
    const char* name;
    void* ptr;
    int size;
    bool bf16;
    size_t bytes() const { return size_t(size) * (bf16 ? sizeof(Bf) : sizeof(float)); }
};

constexpr size_t ntensors = 14;
using Tensors = std::array<Tensor, ntensors>;

Tensors tensors(const H100Visit& p, const H100VisitTape& t) {
    return {{{"q",p.q,elements,true}, {"k",p.k,elements,true}, {"v",p.v,elements,true},
             {"attn",p.attn,elements,true}, {"mid",p.mid,elements,false}, {"output",p.y,elements,false},
             {"ln1",t.ln1,elements,true}, {"ln2",t.ln2,elements,true}, {"pre",t.pre,rows*expanded,true},
             {"mean1",t.mean1,rows,false}, {"rstd1",t.rstd1,rows,false}, {"mean2",t.mean2,rows,false},
             {"rstd2",t.rstd2,rows,false}, {"lse",t.lse,rows*4,false}}};
}

// Keep CPU transfers and host overhead out of validation; sums cover every
// element. For output, also measure the error relative to its residual update.
struct Stats {
    unsigned long long mismatched, nonfinite;
    double err2, ref2, update2;
    unsigned max_abs_bits;
};

template<class T> __global__ void compare(const T* ref, const T* candidate, int count,
                                           const float* residual, Stats* dst) {
    unsigned different = 0, bad = 0;
    double err2 = 0, ref2 = 0, update2 = 0;
    float largest = 0;
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        const float a = static_cast<float>(ref[i]), b = static_cast<float>(candidate[i]);
        if (!isfinite(a) || !isfinite(b)) { ++bad; continue; }
        different += __float_as_uint(a) != __float_as_uint(b);
        const double diff = double(b) - a;
        err2 += diff * diff;
        ref2 += double(a) * a;
        if (residual) {
            const double u = double(a) - residual[i];
            update2 += u * u;
        }
        largest = fmaxf(largest, fabsf(b-a));
    }
    for (int d = 16; d; d >>= 1) {
        different += __shfl_down_sync(0xffffffffu, different, d);
        bad += __shfl_down_sync(0xffffffffu, bad, d);
        err2 += __shfl_down_sync(0xffffffffu, err2, d);
        ref2 += __shfl_down_sync(0xffffffffu, ref2, d);
        update2 += __shfl_down_sync(0xffffffffu, update2, d);
        largest = fmaxf(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    if (!(threadIdx.x % 32)) {
        atomicAdd(&dst->mismatched, static_cast<unsigned long long>(different));
        atomicAdd(&dst->nonfinite, static_cast<unsigned long long>(bad));
        atomicAdd(&dst->err2, err2); atomicAdd(&dst->ref2, ref2); atomicAdd(&dst->update2, update2);
        atomicMax(&dst->max_abs_bits, __float_as_uint(largest));
    }
}

}  // namespace visit_check
