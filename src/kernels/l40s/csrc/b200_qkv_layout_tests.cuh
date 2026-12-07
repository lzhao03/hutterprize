// Included by the QKV row-owner TU. Both candidates retain the incumbent's
// 64-token ownership, 2 weight slots, 256 TMEM columns and Q/K/V schedule.
namespace {
template<int Panel, bool Transposed>
__device__ __forceinline__ void project_split_qkv(OwnerShared& s, const CUtensorMap& map, uint32_t base) {
    constexpr int m = Transposed ? 128 : 64, n = Transposed ? 64 : 128;
    constexpr uint32_t shape = (1u<<4) | (1u<<7) | (1u<<10) | ((n/8)<<17) | ((m/16)<<24);
    // Q and K each own 128 TMEM columns in either orientation. The M64 atom
    // uses complementary 16-row bands for the two channel halves, so even a
    // transposed V can reuse the Q allocation while K's epilogue is active.
    const uint32_t dest = base + (Panel&1)*128u;
    #pragma unroll
    for (int part=0; part<slices; ++part) {
        const int ticket = Panel*slices + part, slot = ticket&1;
        owner_wait(&s.ready[slot], (ticket/2)&1);
        #pragma unroll
        for (int k=0; k<depth; k+=16) {
            const uint64_t x = owner_desc(&s.x[part][0][k]);
            #pragma unroll
            for (int half=0; half<2; ++half) {
                const uint64_t w = owner_desc(&s.w[slot][128*half][k]);
                asm volatile("{ .reg .pred add; setp.ne.u32 add,%4,0; "
                             "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},add; }"
                             :: "r"(dest + (Transposed ? half*64u : (half*16u<<16))),
                                "l"(Transposed ? w : x), "l"(Transposed ? x : w),
                                "r"(shape), "r"(unsigned(part || k)), "r"(0u) : "memory");
            }
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(smem_u32(&s.done[Panel][part])) : "memory");
        if (ticket > 0 && ticket+1 < 3*slices) {
            const int prev = ticket-1;
            owner_wait(&s.done[prev/slices][prev%slices],0);
            fetch_weights(s,&map,ticket+1);
        }
    }
}

struct TransposedRope { uint32_t coeff[32]; };
__device__ __forceinline__ void preload_transposed_rope(const H100Visit& p, int first, TransposedRope& rope) {
    const int warp = threadIdx.x/32;
    const int channel = (warp%4)*32 + threadIdx.x%32;
    const int pos = first%1024 + (warp/4)*32;
    #pragma unroll
    for (int i=0; i<32; ++i) {
        const int idx = (pos+i)*(HEAD_DIM/2) + (channel%HEAD_DIM)/2;
        rope.coeff[i] = pack_bf16x2(__ldg(p.rope_cos+idx), __ldg(p.rope_sin+idx));
    }
}

template<int Panel>
__device__ __forceinline__ void write_transposed_qkv(const H100Visit& p, uint32_t base,
                                                     int first, const TransposedRope& rope) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int band = warp%4, token0 = (warp/4)*32;
    const int first_row = (first/1024)*HEADS*1024 + first%1024 + token0;
    auto* dst = Panel==0 ? p.q : (Panel==1 ? p.k : p.v);
    #pragma unroll
    for (int half=0; half<2; ++half) {
        const int channel = half*128 + band*32 + lane;
        const float bias = round_bf16_to_f32(__ldg(p.qkv_b + Panel*WIDTH + channel));
        auto* out = dst + (first_row + (channel/HEAD_DIM)*1024)*HEAD_DIM + channel%HEAD_DIM;
        const unsigned tile = base + (Panel&1)*128 + half*64 + (band*32u<<16) + token0;
        #pragma unroll
        for (int i=0; i<32; i+=8) {
            float v[8];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8]; "
                         "tcgen05.wait::ld.sync.aligned;"
                         : "=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),
                           "=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]) : "r"(tile+i) : "memory");
            if constexpr (Panel==0) {
                if (half==1 && i==24)
                    asm volatile("tcgen05.fence::before_thread_sync; bar.arrive 2, 288;" ::: "memory");
            }
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float z = round_bf16_to_f32(v[j]+bias);
                if constexpr (Panel<2) {
                    const float other = __shfl_xor_sync(0xffffffffu,z,1);
                    const uint32_t coeff = rope.coeff[i+j];
                    const float a = round_bf16_to_f32(z*bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coeff))));
                    const float b = round_bf16_to_f32(other*bf16_to_f32(u16_to_bf16(static_cast<uint16_t>(coeff>>16))));
                    z = (lane&1) ? b+a : a-b;
                }
                stcg_bf16(out+(i+j)*HEAD_DIM, f32_to_bf16(z));
            }
        }
    }
}

template<bool Transposed, bool VTransposed = Transposed>
__global__ __launch_bounds__(owner_threads,2) void layout_qkv(H100Visit p, H100VisitTape tape,
                                                               const __grid_constant__ CUtensorMap map) {
    extern __shared__ __align__(128) uint8_t raw[];
    auto& s = *reinterpret_cast<OwnerShared*>((reinterpret_cast<uintptr_t>(raw)+1023)&~uintptr_t(1023));
    const int first = blockIdx.x*rows;
    if (threadIdx.x==256) {
        owner_init(s.ready); owner_init(s.ready+1);
        #pragma unroll
        for (int q=0; q<3; ++q)
            #pragma unroll
            for (int part=0; part<slices; ++part) owner_init(&s.done[q][part]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        fetch_weights(s,&map,0); fetch_weights(s,&map,1);
    }
    if (threadIdx.x<32)
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],%1; "
                     "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                     :: "r"(smem_u32(&s.tmem)), "n"(cols) : "memory");
    if (threadIdx.x<256) {
        stage_layernorm_fwd<true,true,true,false,rows,8,false,true,true,rows>(
            p.x,p.ln1_w,p.ln1_b,tape.ln1,tape.mean1,tape.rstd1,p.batch*p.seq,true,first,&s.x[0][0][0]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tmem = s.tmem;
    if (threadIdx.x>=256) {
        if (threadIdx.x==256) {
            project_split_qkv<0,Transposed>(s,map,tmem);
            owner_wait(&s.done[0][slices-1],0);
            project_split_qkv<1,Transposed>(s,map,tmem);
            owner_wait(&s.done[1][slices-1],0);
        }
        asm volatile("bar.sync 2, 288; tcgen05.fence::after_thread_sync;" ::: "memory");
        if (threadIdx.x==256) project_split_qkv<2,VTransposed>(s,map,tmem);
    } else {
        OwnerRope normal;
        TransposedRope swapped;
        if constexpr (Transposed) preload_transposed_rope(p,first,swapped);
        else preload_owner_rope(p,first,normal);
        owner_wait(&s.done[0][slices-1],0);
        if constexpr (Transposed) write_transposed_qkv<0>(p,tmem,first,swapped);
        else write_owner<0,true>(p,tmem,first,normal);
        asm volatile("bar.sync 1, 256;" ::: "memory");
        owner_wait(&s.done[1][slices-1],0);
        if constexpr (Transposed) write_transposed_qkv<1>(p,tmem,first,swapped);
        else write_owner<1,true>(p,tmem,first,normal);
        asm volatile("tcgen05.fence::before_thread_sync; bar.sync 1, 256;" ::: "memory");
        owner_wait(&s.done[2][slices-1],0);
        if constexpr (VTransposed) write_transposed_qkv<2>(p,tmem,first,swapped);
        else write_owner<2,true>(p,tmem,first,normal);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x<32)
        asm volatile("tcgen05.fence::after_thread_sync; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,%1;"
                     :: "r"(tmem), "n"(cols) : "memory");
}
}

cudaError_t configure_b200_qkv_layout_tests() {
    for (auto kernel : {layout_qkv<false>, layout_qkv<true>, layout_qkv<false,true>}) {
        auto rc = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,owner_smem);
        if (rc!=cudaSuccess) return rc;
        rc = cudaFuncSetAttribute(kernel,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
        if (rc!=cudaSuccess) return rc;
    }
    return cudaSuccess;
}
namespace {
template<bool Transposed, bool VTransposed = Transposed>
cudaError_t launch_layout(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    if (p.batch<=0 || p.seq!=1024 || !p.x || !p.qkv_w || !p.qkv_b || !p.ln1_w || !p.ln1_b ||
        !p.rope_cos || !p.rope_sin || !p.q || !p.k || !p.v || !tape.ln1 || !tape.mean1 || !tape.rstd1)
        return cudaErrorInvalidValue;
    CUtensorMap map{};
    if (!owner_weight_map(p,map)) return cudaErrorInvalidValue;
    const int blocks = p.batch*p.seq/rows;
    layout_qkv<Transposed,VTransposed><<<blocks,owner_threads,owner_smem,stream>>>(p,tape,map);
    return cudaGetLastError();
}
}
cudaError_t launch_b200_qkv_layout_test(const H100Visit& p, const H100VisitTape& tape, bool transposed,
                                        cudaStream_t stream) {
    return transposed ? launch_layout<true>(p,tape,stream) : launch_layout<false>(p,tape,stream);
}
cudaError_t launch_b200_qkv_v_layout_test(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream) {
    return launch_layout<false,true>(p,tape,stream);
}
