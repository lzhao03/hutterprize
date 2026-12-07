namespace {
struct alignas(1024) CorrectionShared {
    Shared<true> kv;
    float alpha[q_rows];
    uint64_t alpha_ready[4];
};
constexpr size_t correction_bytes = sizeof(CorrectionShared) + alignof(CorrectionShared) - 1;

__device__ __forceinline__ void correction_weights(CorrectionShared& s, unsigned row, int j,
                                                   int qpos, float& maximum, float& sum) {
    float scores[kv_rows];
    read_scores(row, scores);
    float next = maximum;
    #pragma unroll
    for (int c = 0; c < kv_rows; ++c) {
        scores[c] = j * kv_rows + c <= qpos ? scores[c] * SM_SCALE : -INFINITY;
        next = fmaxf(next, scores[c]);
    }
    const float alpha = maximum == -INFINITY ? 0.f : expf(maximum - next);
    if (j) {
        s.alpha[threadIdx.x] = alpha;
        __syncwarp();
        if (!(threadIdx.x & 31))
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
                         :: "r"(addr(&s.alpha_ready[threadIdx.x >> 5])) : "memory");
    }
    // Match the BF16 weights and the FP32 summation tree of the original kernel.
    float sums[4] = {};
    #pragma unroll
    for (int c = 0; c < kv_rows; c += 16) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) scores[c+i] = expf(scores[c+i] - next);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = c + 2*k;
            sums[k] += (scores[i] + scores[i+1]) + (scores[i+8] + scores[i+9]);
        }
        #pragma unroll
        for (int i = c; i < c+16; i += 8)
            store4(row + i/2, make_uint4(pack_bf16x2(scores[i],scores[i+1]),pack_bf16x2(scores[i+2],scores[i+3]),
                                         pack_bf16x2(scores[i+4],scores[i+5]),pack_bf16x2(scores[i+6],scores[i+7])));
    }
    sum = sum * alpha + ((sums[0]+sums[2]) + (sums[1]+sums[3]));
    maximum = next;
    asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void correct_output(CorrectionShared& s, unsigned row, unsigned local, int j) {
    // No previous output exists on j=0. The first alpha handoff is tile 1, phase 0.
    wait(&s.alpha_ready[local >> 5], (j - 1) & 1);
    const float alpha = s.alpha[local];
    if (__any_sync(0xffffffffu, alpha != 1.f)) {
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += 16) {
            float out[16];
            read16(row + 64 + c, out);
            wait_ld();
            #pragma unroll
            for (int i = 0; i < 16; i += 4)
                store4(row + 64 + c + i, make_uint4(__float_as_uint(out[i]*alpha),__float_as_uint(out[i+1]*alpha),
                    __float_as_uint(out[i+2]*alpha),__float_as_uint(out[i+3]*alpha)));
        }
        asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
    }
}

__global__ __launch_bounds__(256,2) void b200_separate_correction(H100Visit p, H100VisitTape tape,
                                                                 const __grid_constant__ Maps maps) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<CorrectionShared*>((reinterpret_cast<uintptr_t>(storage) + 1023) & ~uintptr_t(1023));
    auto& kv = s.kv;
    const int bh = blockIdx.x % (p.batch * HEADS), base = bh * p.seq;
    const int qbase = ((p.seq + q_rows - 1) / q_rows - 1 - int(blockIdx.x) / (p.batch * HEADS)) * q_rows;
    const unsigned local = threadIdx.x & 127u;
    const int qpos = qbase + int(local);
    const int tiles = (min(qbase + q_rows,p.seq) + kv_rows - 1) / kv_rows;
    if (threadIdx.x == 0) {
        init(&kv.q_ready); init(&kv.kv_ready[0]); init(&kv.kv_ready[1]); init(&kv.mma_done);
        #pragma unroll
        for (int w = 0; w < 4; ++w) init(&s.alpha_ready[w]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&kv.q_ready, q_rows * HEAD_DIM * sizeof(Bf));
        copy(kv.q, &maps.q, base + qbase, &kv.q_ready);
        load_kv(kv,maps,base,0);
        if (tiles > 1) load_kv(kv,maps,base,1);
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                     :: "r"(addr(&kv.tmem)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    const unsigned row = kv.tmem + ((local & ~31u) << 16);
    float maximum = -INFINITY, sum = 0.f;
    if (threadIdx.x == 0) wait(&kv.q_ready, 0);
    for (int j = 0; j < tiles; ++j) {
        const int slot = j & 1;
        if (threadIdx.x == 0) {
            wait(&kv.kv_ready[slot], (j / 2) & 1);
            product<false,false>(kv.tmem, 0, kv.q, kv.k[slot], false, &kv.mma_done);
        }
        if (threadIdx.x < 128) {
            wait(&kv.mma_done, 0);
            correction_weights(s, row, j, qpos, maximum, sum);
        } else if (j) {
            correct_output(s, row, local, j);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            product<true,true>(kv.tmem + 64, kv.tmem, kv.p, kv.v[slot], j != 0, &kv.mma_done);
        }
        wait(&kv.mma_done, 1);
        if (threadIdx.x == 0 && j+2 < tiles) load_kv(kv,maps,base,j+2);
        __syncthreads();
    }
    if (threadIdx.x < 128) {
        const float inv = 1.f / sum;
        auto* dst = p.attn + ((bh / HEADS * p.seq + qpos) * WIDTH + bh % HEADS * HEAD_DIM);
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += 16) {
            float out[16];
            read16(row + 64 + c, out);
            wait_ld();
            if (qpos < p.seq) {
                #pragma unroll
                for (int k = 0; k < 16; k += 8)
                    stcg_u4(dst+c+k, make_uint4(pack_bf16x2(out[k]*inv,out[k+1]*inv),
                        pack_bf16x2(out[k+2]*inv,out[k+3]*inv),pack_bf16x2(out[k+4]*inv,out[k+5]*inv),
                        pack_bf16x2(out[k+6]*inv,out[k+7]*inv)));
            }
        }
        if (qpos < p.seq) stcg_f32(tape.lse + base + qpos, maximum + logf(sum));
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    release_tmem<128>(kv.tmem);
}
} // namespace

cudaError_t configure_b200_attention_correction() {
    return cudaFuncSetAttribute(b200_separate_correction, cudaFuncAttributeMaxDynamicSharedMemorySize, correction_bytes);
}

cudaError_t launch_b200_attention_correction(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int blocks = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    b200_separate_correction<<<blocks,256,correction_bytes,stream>>>(p,tape,maps);
    return cudaGetLastError();
}
