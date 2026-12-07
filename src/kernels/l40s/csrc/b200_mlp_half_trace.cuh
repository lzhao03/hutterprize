#pragma once

#include <type_traits>

struct B200MlpHalfInterval {
    uint64_t before, after;
};

struct B200MlpHalfTrace {
    B200MlpHalfInterval arrival[2][4], issue[2];
    int ticket;
};

cudaError_t configure_b200_mlp_half_trace();
cudaError_t launch_b200_mlp_half_trace(const H100Visit& p, const H100VisitTape& tape, bool early,
                                       B200MlpHalfTrace* records, int rotation, cudaStream_t stream);

namespace b200_half_trace {
__device__ __forceinline__ uint64_t stamp() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(value) :: "memory");
    return value;
}

template<class Record>
__device__ __forceinline__ uint64_t begin(Record* record, int ticket) {
    if constexpr (!std::is_void_v<Record>) {
        if (ticket == record->ticket) return stamp();
    }
    return 0;
}

// Every call is made by a contributing warp leader. Each slot has one writer.
template<int Half, class Record>
__device__ __forceinline__ void arrive(uint64_t* barrier, Record* record, int ticket, int producer) {
    const unsigned addr = unsigned(__cvta_generic_to_shared(barrier));
    const uint64_t before = begin(record,ticket);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
    if constexpr (!std::is_void_v<Record>) {
        if (before) record->arrival[Half][producer] = {before,stamp()};
    }
}

template<int Half, class Record>
__device__ __forceinline__ void issued(Record* record, int ticket, uint64_t before) {
    if constexpr (!std::is_void_v<Record>) {
        if (before) record->issue[Half] = {before,stamp()};
    }
}
} // namespace b200_half_trace
