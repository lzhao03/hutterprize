// Each loader owns the weight slots for its alternating hidden panels.
template<bool Up>
__device__ __forceinline__ int dual_weight_ticket(int stream, int local) {
    constexpr int parts = Up ? up_parts : down_parts;
    return (stream + 2 * (local / parts)) * parts + local % parts;
}

template<bool Up, class State>
__device__ __forceinline__ bool dual_try_load_weight(State& s, const WeightMaps& maps,
                                                    int stream, int local) {
    constexpr int parts = Up ? up_parts : down_parts;
    constexpr int slots = Up ? 2 : 1;
    constexpr int bytes = (Up ? hidden_panel : WIDTH) * slice * sizeof(Bf);
    if (local >= (panels / 2) * parts) return false;
    if (local >= slots) {
        const int previous = dual_weight_ticket<Up>(stream, local - slots);
        const uint64_t* consumed = Up ? &s.up_consumed[previous] : &s.down_complete[previous];
        if (!retired(consumed)) return false;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }
    auto& lane = s.lane[stream];
    const int panel = stream + 2 * (local / parts), part = local % parts, slot = local % slots;
    const uint32_t ready = smem(Up ? &lane.up_ready[slot] : &lane.down_ready[slot]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(ready), "n"(bytes) : "memory");
    if constexpr (Up)
        copy(&lane.up_weight[slot][0][0], &maps.up, part * slice, panel * hidden_panel, ready);
    else
        copy(&lane.down_weight[slot][0][0], &maps.down, panel * hidden_panel + part * slice, 0, ready);
    return true;
}

template<class State>
__device__ __forceinline__ void dual_weight_loader(State& s, const WeightMaps& maps, int stream) {
    static_assert(panels % 2 == 0);
    int up = 0, down = 0;
    while (up < (panels / 2) * up_parts || down < (panels / 2) * down_parts) {
        if (dual_try_load_weight<true>(s, maps, stream, up)) ++up;
        if (dual_try_load_weight<false>(s, maps, stream, down)) ++down;
    }
}
