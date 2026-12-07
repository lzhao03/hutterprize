// One 128-row query tile. Two warpgroups own disjoint 32-column halves of
// each score row and share the original 128-column S/P and O allocation.
namespace {
struct alignas(1024) CompactQueryShared {
    Shared<true> kv;
    float maxima[2][q_rows];
    float later_terms[2][4][q_rows];
};
constexpr int compact_query_bytes = sizeof(CompactQueryShared) + alignof(CompactQueryShared) - 1;

__global__ __launch_bounds__(256) void b200_query_compact(H100Visit p, H100VisitTape tape,
                                                          const __grid_constant__ Maps maps) {
    extern __shared__ __align__(128) unsigned char storage[];
    auto& s = *reinterpret_cast<CompactQueryShared*>((reinterpret_cast<uintptr_t>(storage) + 1023) & ~uintptr_t(1023));
    const int group = threadIdx.x / q_rows, row = threadIdx.x % q_rows;
    const int bh = blockIdx.x % (p.batch * HEADS), base = bh * p.seq;
    const int qbase = (((p.seq + q_rows - 1) / q_rows) - 1 - int(blockIdx.x) / (p.batch * HEADS)) * q_rows;
    const int qpos = qbase + row, tiles = (min(qbase + q_rows, p.seq) + kv_rows - 1) / kv_rows;
    if (threadIdx.x == 0) {
        init(&s.kv.q_ready); init(&s.kv.kv_ready[0]); init(&s.kv.kv_ready[1]); init(&s.kv.mma_done);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect(&s.kv.q_ready, q_rows * HEAD_DIM * sizeof(Bf));
        copy(s.kv.q, &maps.q, base + qbase, &s.kv.q_ready);
        load_kv(s.kv, maps, base, 0);
        if (tiles > 1) load_kv(s.kv, maps, base, 1);
    }
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 128;"
                     :: "r"(addr(&s.kv.tmem)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    __syncthreads();
    const unsigned tmem = s.kv.tmem, row_addr = tmem + ((row & ~31u) << 16);
    const int first_col = group * 32;
    float maximum = -INFINITY, sum = 0.f;
    if (threadIdx.x == 0) wait(&s.kv.q_ready, 0);
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot = tile & 1;
        if (threadIdx.x == 0) {
            wait(&s.kv.kv_ready[slot], (tile / 2) & 1);
            product<false,false>(tmem, 0, s.kv.q, s.kv.k[slot], false, &s.kv.mma_done);
        }
        wait(&s.kv.mma_done, 0);
        float scores[32];
        read16(row_addr + first_col, scores);
        read16(row_addr + first_col + 16, scores + 16);
        wait_ld();
        float local_max = maximum;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            scores[c] = tile * kv_rows + first_col + c <= qpos ? scores[c] * SM_SCALE : -INFINITY;
            local_max = fmaxf(scores[c], local_max);
        }
        s.maxima[group][row] = local_max;
        // P from both groups overwrites the low score columns after this handoff.
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const float next = fmaxf(local_max, s.maxima[group ^ 1][row]);
        const float alpha = maximum == -INFINITY ? 0.f : expf(maximum - next);
        if (tile && __any_sync(0xffffffffu, alpha != 1.f)) {
            #pragma unroll
            for (int c = 0; c < 32; c += 16) {
                float out[16];
                read16(row_addr + 64 + first_col + c, out);
                wait_ld();
                #pragma unroll
                for (int i = 0; i < 16; i += 4)
                    store4(row_addr + 64 + first_col + c + i, make_uint4(__float_as_uint(out[i]*alpha),
                        __float_as_uint(out[i+1]*alpha), __float_as_uint(out[i+2]*alpha),
                        __float_as_uint(out[i+3]*alpha)));
            }
        }
        float partial[4] = {};
        #pragma unroll
        for (int c = 0; c < 32; c += 16) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) scores[c+i] = expf(scores[c+i] - next);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = c + 2*j;
                const float term = (scores[i] + scores[i+1]) + (scores[i+8] + scores[i+9]);
                if (group == 0) partial[j] += term;
                else s.later_terms[c/16][j][row] = term;
            }
            #pragma unroll
            for (int i = c; i < c+16; i += 8)
                store4(row_addr + (first_col + i)/2, make_uint4(pack_bf16x2(scores[i], scores[i+1]),
                    pack_bf16x2(scores[i+2], scores[i+3]), pack_bf16x2(scores[i+4], scores[i+5]),
                    pack_bf16x2(scores[i+6], scores[i+7])));
        }
        asm volatile("tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            product<true,true>(tmem + 64, tmem, s.kv.p, s.kv.v[slot], tile != 0, &s.kv.mma_done);
        }
        // The packed P is ready for PV. Merge the four denominator chains
        // during its execution, appending the high-half terms in reference order.
        if (group == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                partial[j] += s.later_terms[0][j][row];
                partial[j] += s.later_terms[1][j][row];
            }
            sum = sum * alpha + ((partial[0]+partial[2]) + (partial[1]+partial[3]));
        }
        maximum = next;
        wait(&s.kv.mma_done, 1);
        if (threadIdx.x == 0 && tile + 2 < tiles) load_kv(s.kv, maps, base, tile + 2);
        __syncthreads();
    }
    if (group == 0) {
        const float inv = 1.f / sum;
        auto* dst = p.attn + ((bh / HEADS * p.seq + qpos) * WIDTH + bh % HEADS * HEAD_DIM);
        #pragma unroll
        for (int c = 0; c < HEAD_DIM; c += 16) {
            float out[16];
            read16(row_addr + 64 + c, out);
            wait_ld();
            if (qpos < p.seq) {
                #pragma unroll
                for (int j = 0; j < 16; j += 8)
                    stcg_u4(dst+c+j, make_uint4(pack_bf16x2(out[j]*inv,out[j+1]*inv),
                        pack_bf16x2(out[j+2]*inv,out[j+3]*inv), pack_bf16x2(out[j+4]*inv,out[j+5]*inv),
                        pack_bf16x2(out[j+6]*inv,out[j+7]*inv)));
            }
        }
        if (qpos < p.seq) stcg_f32(tape.lse + base + qpos, maximum + logf(sum));
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    release_tmem<128>(tmem);
}
} // namespace

cudaError_t configure_b200_attention_compact() {
    return cudaFuncSetAttribute(b200_query_compact, cudaFuncAttributeMaxDynamicSharedMemorySize, compact_query_bytes);
}

cudaError_t launch_b200_attention_compact(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    Maps maps{};
    if (!prepare_maps(p, tape, maps)) return cudaErrorInvalidValue;
    const int grid = p.batch * HEADS * ((p.seq + q_rows - 1) / q_rows);
    b200_query_compact<<<grid,256,compact_query_bytes,stream>>>(p,tape,maps);
    return cudaGetLastError();
}
