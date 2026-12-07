// Included inside mlp_pipe. The two output rows per lane alternate for each
// pair of columns. The register queue spans all four 32-column TMEM fragments.
template<int Ahead>
__device__ __forceinline__ void output_prefetched(const H100Visit& p, int first, uint32_t tmem,
                                                  const uint64_t* down_done, int warp = threadIdx.x/32) {
    static_assert(Ahead == 2 || Ahead == 4);
    const int lane = threadIdx.x%32;
    const int row_base = first + (warp%4)*16 + lane/4;
    const int col_half = (warp/4)*(WIDTH/2);
    constexpr int pairs_per_fragment = 8, total_pairs = (WIDTH/2)/32*pairs_per_fragment;
    const int tokens = p.batch*p.seq;
    const auto row = [&](int pair) { return row_base + 8*(pair%2); };
    const auto col = [&](int pair) {
        return col_half + 32*(pair/pairs_per_fragment) + 2*(lane%4) + 8*((pair%pairs_per_fragment)/2);
    };
    const auto load_pair = [&](int pair) {
        const int r = row(pair);
        return r < tokens ? load_residual_pair(p.mid + r*WIDTH + col(pair)) : make_float2(0.f,0.f);
    };
    float2 residual[Ahead];
    #pragma unroll
    for (int pair=0; pair<Ahead; ++pair) residual[pair] = load_pair(pair);
    wait_bar(down_done,0);

    const uint32_t addr = tmem + ((warp%4)*32<<16) + col_half;
    #pragma unroll
    for (int start=0; start<total_pairs; start+=pairs_per_fragment) {
        float v[16];
        read_fragment(addr+32*(start/pairs_per_fragment),v);
        #pragma unroll
        for (int local=0; local<pairs_per_fragment; local+=2) {
            const int c = col(start+local);
            const float2 bias = chained_mlp_bias_pair<true,true>(p.down_b+c);
            #pragma unroll
            for (int h=0; h<2; ++h) {
                const int pair = start+local+h, slot = pair%Ahead;
                const float2 x = residual[slot];
                if (pair+Ahead < total_pairs) residual[slot] = load_pair(pair+Ahead);
                const int r = row(pair), j = 2*(local+h);
                if (r < tokens)
                    store_residual_sum(p.y+r*WIDTH+c, x, round_bf16_to_f32(v[j]+bias.x),
                                       round_bf16_to_f32(v[j+1]+bias.y));
            }
        }
    }
}
