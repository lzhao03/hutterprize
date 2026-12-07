// Included inside mlp_pipe by the separate-loader MLP.
template<int GroupSlices, int Slots, class State>
__device__ __forceinline__ void load_up_group(State& s, const WeightMaps& maps, int ticket) {
    static_assert(up_parts % GroupSlices == 0);
    // The rolling schedule publishes individual slices in a three-slot ring,
    // while the MMA issuer retires GroupSlices together.
    static_assert(Slots > 0 || GroupSlices == 1 || GroupSlices == 2);
    constexpr int load_slices = Slots ? GroupSlices : 1;
    constexpr int load_slots = Slots ? Slots : 3;
    constexpr int loads_per_panel = up_parts / load_slices;
    const int slot = ticket % load_slots;
    const int panel = ticket / loads_per_panel;
    const int first_part = (ticket % loads_per_panel) * load_slices;
    const auto bar = smem(&s.up_ready[slot]);
    constexpr unsigned bytes = load_slices * hidden_panel * slice * sizeof(Bf);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "n"(bytes) : "memory");
    #pragma unroll
    for (int i = 0; i < load_slices; ++i)
        copy(&s.up_weight[slot * load_slices + i][0][0], &maps.up,
             (first_part + i) * slice, panel * hidden_panel, bar);
}

template<int GroupSlices, int Slots, bool Timed = false, bool SingleGroup = false, bool Gap = false, class State>
__device__ __forceinline__ void project_up_groups(State& s, int panel, uint32_t tmem, uint64_t* wait_cycles = nullptr,
                                                  int selected_group = 0, unsigned long long* stamps = nullptr) {
    constexpr int groups_per_panel = up_parts / GroupSlices;
    constexpr int load_slots = Slots ? Slots : 3;
    constexpr uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10)
                             | ((hidden_panel / 8) << 17) | ((State::tile_rows / 16) << 24);
    const uint32_t dest = tmem + (State::tile_rows == 128 ? WIDTH : (16u << 16)) + (panel & 1) * hidden_panel;
    #pragma unroll
    for (int q = 0; q < (SingleGroup ? 1 : groups_per_panel); ++q) {
        const int g = SingleGroup ? selected_group : q;
        const int group = panel * groups_per_panel + g, slot = group % load_slots;
        if constexpr (Slots != 0) weight_wait<Timed>(&s.up_ready[slot], (group / load_slots) & 1, wait_cycles);
        #pragma unroll
        for (int i = 0; i < GroupSlices; ++i) {
            const int ticket = group * GroupSlices + i;
            const int weight_slot = Slots ? slot * GroupSlices + i : ticket % load_slots;
            if constexpr (Slots == 0)
                weight_wait<Timed>(&s.up_ready[weight_slot], (ticket / load_slots) & 1, wait_cycles);
            if constexpr (Gap) {
                if (g == 0 && i == 0) stamps[0] = interval_clock();
                if (g == groups_per_panel-1 && i == GroupSlices-1) stamps[1] = interval_clock();
            }
            #pragma unroll
            for (int k = 0; k < slice; k += 16) {
                const int input_k = (g * GroupSlices + i) * slice + k;
                const auto a = descriptor<128>(&s.x[input_k / 64][0][input_k % 64]);
                const auto b = descriptor<64>(&s.up_weight[weight_slot][0][k]);
                asm volatile("{ .reg .pred accumulate; setp.ne.u32 accumulate, %4, 0; "
                             "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, "
                             "{%5,%5,%5,%5}, accumulate; }"
                             :: "r"(dest), "l"(a), "l"(b), "r"(idesc),
                                "r"(unsigned(input_k != 0)), "r"(0u) : "memory");
            }
        }
        // The loader may overwrite these slices only after this group's last MMA.
        commit(&s.up_done[group]);
    }
}
