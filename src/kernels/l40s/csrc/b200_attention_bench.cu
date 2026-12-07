#define HUTTER_ORIGINAL_VISIT_ONLY
#define main unused_whole_visit_benchmark
#include "h100_visit_bench.cu"
#undef main
#include "h100_visit_compare.cuh"
#include "b200_attention.cuh"
#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_api.cuh"
#endif
#ifdef HUTTER_B200_HANDOFF_REFILL
#include "b200_handoff_attention.cuh"
#endif
#ifdef B200_TAIL_HELPER_BENCH
#include "b200_tail_helpers_api.cuh"
#endif
#ifdef HUTTER_B200_ATTENTION_DONATION
#include "b200_attention_donation_api.cuh"
#endif
#ifdef HUTTER_B200_QKV_READY_ATTENTION
#include "b200_qkv_ready_api.cuh"
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_prefix_route.cuh"
#endif
#ifdef HUTTER_B200_LAST_HEAD
#include "b200_last_head_api.cuh"
#endif
#ifdef HUTTER_B200_COMPACT_QUEUE
#include "b200_compact_queue_api.cuh"
#endif
#ifdef HUTTER_B200_QUEUE_GAP
#include "b200_gap_reference.cuh"
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
#include "b200_mlp.cuh"
#include "common.cuh"
#endif
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
#include <fstream>
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
#include <cublas_v2.h>
#endif
#ifdef HUTTER_B200_QKV_REWRITE
#include "b200_qkv.cuh"
#endif
#ifdef HUTTER_B200_ROW_OWNER
#include "b200_qkv_row_owner.cuh"
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
#include "b200_out_row_owner.cuh"
#endif

#ifdef HUTTER_B200_PUBLIC_ATTENTION
cudaError_t launch_b200_public_attention(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t b200_public_attention_resources(cudaFuncAttributes*, int* shared_bytes);
#endif

namespace {
constexpr int heads = 4, head_dim = 64, lse_size = rows * heads;
enum Arm { Staged, Shared, Tmem,
#ifdef HUTTER_B200_PUBLIC_ATTENTION
           Public,
#endif
           ArmCount };
constexpr std::array<const char*, ArmCount> labels{"staged", "shared", "tmem"
#ifdef HUTTER_B200_PUBLIC_ATTENTION
    , "cutlass"
#endif
};

void launch(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    if (arm == Staged) check(launch_h100_reference_attention(p, t, s));
#ifdef HUTTER_B200_PUBLIC_ATTENTION
    else if (arm == Public) check(launch_b200_public_attention(p, t, s));
#endif
    else check(launch_b200_attention(p, t, arm == Tmem, s));
}

void launch_sublayer(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    check(launch_h100_reference_qkv(p, t, s));
    launch(arm, p, t, s);
    check(launch_h100_reference_out(p, t, s));
}

void allocate_qkv(Storage& mem, H100Visit& p) {
    p.q = mem.alloc<Bf>(elements); p.k = mem.alloc<Bf>(elements); p.v = mem.alloc<Bf>(elements);
}

#ifdef HUTTER_B200_QKV_REWRITE
enum QkvArm { ReferenceQkv, SerialQkv, OverlapQkv, CoalescedQkv, PhasesQkv, CachedRopeQkv, CachedRopePhasesQkv,
              EpilogueQkv, PairQkv, ResidentOneQkv, ResidentTwoQkv, ResidentPrefetchQkv,
              OutBaseline, OutPrefetch2, OutPrefetch4, ClcControl, ClcSteal, QkControl, QkLookahead, QkPingpong, QkPadded,
              Softmax128, SplitKv128, QueryTilingControl, QueryTilingSoftmax, QueryTilingSplit, GroupsFixed, GroupsReady,
              QueryCompact, QueryCorrection, QueryLanes, GroupsReadyCapped,
#ifdef HUTTER_B200_ATTENTION_REDESIGN
              LanesVisible, LanesExp, LanesSoftmax, LanesAddress, LanesExact, LanesExpAddress, LanesCombined,
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
              LanesPacked, LanesPackedWide, LanesSharedLn, LanesSharedLnPacked, LanesSharedLnPackedWide,
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
              OverlapAttentionWork,
#endif
#ifdef HUTTER_B200_ROW_OWNER
              DedicatedIssuerQkv, RowOwnerQkv,
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
              RowOwnerOut,
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
              PairedKeys,
#endif
#ifdef HUTTER_B200_EARLY_KEYS
              LateKeys, EarlyKeys,
#endif
              QkvArmCount };
constexpr std::array<const char*, QkvArmCount> qkv_names{"reference", "serial", "overlap", "coalesced", "instrumented",
    "cached_rope", "cached_rope_instrumented", "epilogue_instrumented", "pair_256", "resident_one", "resident_two", "resident_prefetch",
    "out_baseline", "out_prefetch2", "out_prefetch4", "clc_control", "clc_steal", "qk_control", "qk_lookahead", "qk_pingpong", "qk_padded",
    "softmax_128", "split_kv_128", "query_tiling_control", "query_tiling_softmax", "query_tiling_split",
    "groups_fixed", "groups_ready", "query_compact", "query_correction", "query_lanes", "groups_ready_capped",
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    "lanes_visible", "lanes_exp", "lanes_softmax", "lanes_address", "lanes_exact", "lanes_exp_address", "lanes_combined",
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    "lanes_packed", "lanes_packed_wide", "lanes_shared_ln", "lanes_shared_ln_packed", "lanes_shared_ln_packed_wide",
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
    "attention_overlap",
#endif
#ifdef HUTTER_B200_ROW_OWNER
    "dedicated_issuer", "row_owner",
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
    "out_row_owner",
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
    "paired_keys",
#endif
#ifdef HUTTER_B200_EARLY_KEYS
    "late_keys", "early_keys",
#endif
};
#ifdef HUTTER_B200_ATTENTION_HEADROOM
bool shared_ln(int arm) { return arm >= LanesSharedLn && arm <= LanesSharedLnPackedWide; }
#endif
#ifdef HUTTER_B200_ATTENTION_REDESIGN
bool hoist_address(int arm) { return arm >= LanesAddress && arm <= LanesCombined; }
bool visible_tiles(int arm) {
    return arm == LanesVisible || arm == LanesSoftmax || arm == LanesExact || arm == LanesCombined;
}
bool short_exp(int arm) {
    return arm == LanesExp || arm == LanesSoftmax || arm == LanesExpAddress || arm == LanesCombined;
}
#endif
#ifdef HUTTER_B200_ATTN_128
constexpr std::array<int, 3> attention_128_arms{QkControl, Softmax128, SplitKv128};
int attention_128_variant(int arm) {
    if (arm == QkControl) return 0;
    if (arm == Softmax128) return 1;
    if (arm == SplitKv128) return 2;
    throw std::runtime_error("Invalid 128-column attention arm");
}
#endif
constexpr size_t graph_capacity = std::max<size_t>(ArmCount, qkv_names.size());
#ifdef HUTTER_B200_ROW_OWNER
bool uses_attention_variant(int arm) {
#ifdef HUTTER_B200_PAIRED_KEYS
    if (arm == PairedKeys) return true;
#endif
#ifdef HUTTER_B200_EARLY_KEYS
    if (arm == EarlyKeys || arm == LateKeys) return true;
#endif
    return false;
}
bool uses_row_output(int arm) {
#ifdef HUTTER_B200_OUT_ROW_OWNER
    return arm == RowOwnerOut || uses_attention_variant(arm);
#else
    return false;
#endif
}
bool uses_row_qkv(int arm) {
    return arm == RowOwnerQkv || uses_row_output(arm);
}
#endif
#else
constexpr size_t graph_capacity = ArmCount;
#endif
using Graphs = std::array<std::array<Graph, inputs>, graph_capacity>;
template<class Operation>
void capture(Graphs& graphs, const Workload& w, const std::vector<int>& arms, Operation op,
             size_t expected_nodes, cudaStream_t s) {
    // Resolve library initialization before entering stream capture.
    for (int arm : arms) op(arm, w.cases[0], w.tape, s);
    check(cudaStreamSynchronize(s));
    for (int arm : arms) for (int i = 0; i < inputs; ++i) {
        auto& g = graphs[arm][i];
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        op(arm, w.cases[i], w.tape, s);
        check(cudaStreamEndCapture(s, &g.graph));
        check(cudaGraphGetNodes(g.graph, nullptr, &g.nodes));
        if (g.nodes != expected_nodes) throw std::runtime_error("Unexpected attention graph node count");
        check(cudaGraphInstantiate(&g.exec, g.graph, 0));
    }
}

using Times = std::array<std::vector<double>, graph_capacity>;
Times measure(const Graphs& g, const std::vector<int>& arms, cudaStream_t s, int first_input = 0) {
    auto window = [&](int arm) {
        for (int i = first_input; i < inputs; ++i) check(cudaGraphLaunch(g[arm][i].exec, s));
    };
    const int n = static_cast<int>(arms.size());
    const int rounds = n == 3 ? 36 : 32;
    for (int i = 0; i < rounds; ++i) window(arms[i % n]);
    check(cudaStreamSynchronize(s));
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    Times times;
    for (int r = 0; r < rounds; ++r) for (int j = 0; j < n; ++j) {
        const int arm = arms[(r + ((r / n) % 2 ? n - j : j)) % n];
        check(cudaEventRecord(start, s)); window(arm); check(cudaEventRecord(stop, s));
        check(cudaEventSynchronize(stop));
        float elapsed_ms;
        check(cudaEventElapsedTime(&elapsed_ms, start, stop));
        times[arm].push_back(double(elapsed_ms) / (inputs-first_input));
    }
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop));
    return times;
}

#ifdef HUTTER_B200_ATTENTION_HEADROOM
#include "b200_projection_ceiling.cuh"
#endif

struct Expected { Bf* out; float* lse; };
using visit_check::Stats;
using PairStats = std::array<Stats, 2>;
using Checks = std::array<PairStats, ArmCount>;

void poison(const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    check(cudaMemsetAsync(p.attn, 0xff, elements * sizeof(Bf), s));
    check(cudaMemsetAsync(t.lse, 0xff, lse_size * sizeof(float), s));
}

void compare(const H100Visit& p, const H100VisitTape& t, const Expected& ref, Stats* st, cudaStream_t s) {
    visit_check::compare<<<256,128,0,s>>>(ref.out, p.attn, elements, nullptr, st);
    visit_check::compare<<<64,128,0,s>>>(ref.lse, t.lse, lse_size, nullptr, st+1);
    check(cudaGetLastError());
}

// Constant head-specific scores give known natural LSE. An abrupt sign change
// in V at a different key for every head/channel gives a known causal prefix mean.
__global__ void uniform_scores(H100Visit p, Expected expected) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += blockDim.x * gridDim.x) {
        const int d = i % head_dim, key = (i / head_dim) % seq, bh = i / (seq * head_dim);
        const float dot = 1.f + .25f * (bh % heads);
        p.q[i] = __float2bfloat16(d == 0 ? dot : 0.f);
        p.k[i] = __float2bfloat16(d == 0 ? 1.f : 0.f);
        const int cutoff = 1 + (bh * 97 + d * 31) % (seq - 1);
        p.v[i] = __float2bfloat16(key < cutoff ? 1.f : -1.f);
        const int n = key + 1;
        const float prefix_mean = float(2 * min(n, cutoff) - n) / n;
        expected.out[((bh / heads * seq + key) * heads + bh % heads) * head_dim + d]
            = __float2bfloat16(prefix_mean);
        if (!d) expected.lse[bh * seq + key] = logf(float(n)) + .125f * dot;
    }
}

struct Accuracy { Checks fixture, analytic; PairStats handoff; };
Accuracy verify(Workload& w, const Graphs& graphs, cudaStream_t s) {
    Expected ref{w.storage.alloc<Bf>(elements), w.storage.alloc<float>(lse_size)};
    Expected shared{w.storage.alloc<Bf>(elements), w.storage.alloc<float>(lse_size)};
    auto* stats = w.storage.alloc<Stats>((ArmCount + 1) * 2);
    auto reset = [&]() { check(cudaMemsetAsync(stats, 0, (ArmCount + 1) * sizeof(PairStats), s)); };
    auto save = [&](Expected dst, const H100Visit& p) {
        check(cudaMemcpyAsync(dst.out, p.attn, elements*sizeof(Bf), cudaMemcpyDeviceToDevice, s));
        check(cudaMemcpyAsync(dst.lse, w.tape.lse, lse_size*sizeof(float), cudaMemcpyDeviceToDevice, s));
    };
    auto collect = [&](Checks& result) {
        check(cudaMemcpyAsync(result.data(), stats, sizeof(result), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
    };
    Accuracy accuracy{};
    reset();
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        poison(p, w.tape, s);
        launch(Staged, p, w.tape, s);
        save(ref, p);
        for (int arm = 0; arm < ArmCount; ++arm) {
            poison(p, w.tape, s);
            check(cudaGraphLaunch(graphs[arm][i].exec, s));
            compare(p, w.tape, ref, stats + 2*arm, s);
            if (arm == Shared) save(shared, p);
            if (arm == Tmem) compare(p, w.tape, shared, stats + 2*ArmCount, s);
        }
    }
    check(cudaMemcpyAsync(accuracy.handoff.data(), stats + 2*ArmCount, sizeof(PairStats),
                          cudaMemcpyDeviceToHost, s));
    collect(accuracy.fixture);
    reset();
    auto p = w.cases[0];
    allocate_qkv(w.storage, p);
    uniform_scores<<<512,256,0,s>>>(p, ref);
    check(cudaGetLastError());
    for (int arm = 0; arm < ArmCount; ++arm) {
        poison(p, w.tape, s);
        launch(arm, p, w.tape, s);
        compare(p, w.tape, ref, stats + 2*arm, s);
    }
    collect(accuracy.analytic);
    return accuracy;
}

bool print_check(const Checks& checks, bool analytic) {
    bool all_pass = true;
    for (int arm = 0; arm < ArmCount; ++arm) {
        std::cout << (arm ? ",\"" : "\"") << labels[arm] << "\":{";
        for (int i = 0; i < 2; ++i) {
            const auto& st = checks[arm][i];
            float max_abs;
            std::memcpy(&max_abs, &st.max_abs_bits, sizeof(max_abs));
            const double rel = std::sqrt(st.err2/std::max(1.e-30, st.ref2));
            bool pass = st.nonfinite == 0;
            if (analytic) pass &= max_abs <= (i ? 1.e-4 : .004);
            else if (arm == Staged) pass &= st.mismatched == 0;
            else if (i) pass &= rel < 1.e-5 && max_abs < 1.e-4;
#ifdef HUTTER_B200_PUBLIC_ATTENTION
            // Different tile sizes can round the unnormalized BF16 probabilities differently.
            else if (arm == Public) pass &= rel < .008;
#endif
            else pass &= rel < .001;
            std::cout << (i ? ",\"lse\":" : "\"output\":") << "{\"rel_l2\":" << rel
                      << ",\"max_abs\":" << max_abs << ",\"nonfinite\":" << st.nonfinite
                      << ",\"different\":" << st.mismatched << ",\"pass\":" << (pass ? "true" : "false") << '}';
            all_pass &= pass;
        }
        std::cout << '}';
    }
    return all_pass;
}

void measure_sublayer(Workload& w, int arm, cudaStream_t s) {
    std::vector<int> arms{Staged};
    if (arm != Staged) arms.push_back(arm);
    Graphs graphs;
    capture(graphs, w, arms, launch_sublayer, 3, s);
    auto* ref = w.storage.alloc<float>(elements);
    auto* stats = w.storage.alloc<Stats>(1);
    check(cudaMemsetAsync(stats, 0, sizeof(Stats), s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        auto replay = [&](int which) {
            poison(p, w.tape, s);
            check(cudaMemsetAsync(p.mid, 0xff, elements*sizeof(float), s));
            check(cudaGraphLaunch(graphs[which][i].exec, s));
        };
        replay(Staged);
        check(cudaMemcpyAsync(ref, p.mid, elements*sizeof(float), cudaMemcpyDeviceToDevice, s));
        replay(arm);
        visit_check::compare<<<256,128,0,s>>>(ref, p.mid, elements, p.x, stats);
        check(cudaGetLastError());
    }
    Stats h{};
    check(cudaMemcpyAsync(&h, stats, sizeof(h), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    const double relative = std::sqrt(h.err2 / std::max(1.e-30, h.ref2));
    const double update = std::sqrt(h.err2 / std::max(1.e-30, h.update2));
    float max_abs; std::memcpy(&max_abs, &h.max_abs_bits, sizeof(max_abs));
    const bool pass = !h.nonfinite && h.update2 > 0 && relative < .008 && update < .008;
    const auto samples = measure(graphs, arms, s);
    std::cout << std::setprecision(10) << "RESULT {\"selected_arm\":\"" << labels[arm] << "\",\"inputs\":"
              << inputs << ",\"timing\":{";
    for (int a : arms) {
        std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":";
        print_samples(samples[a]);
    }
    std::cout << "},\"graph_nodes\":{";
    for (int a : arms)
        std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":" << graphs[a][0].nodes;
    std::cout << "},\"checks\":{\"output_rel_l2\":" << relative << ",\"update_rel_l2\":" << update
              << ",\"max_abs\":" << max_abs << ",\"different\":" << h.mismatched
              << ",\"nonfinite\":" << h.nonfinite << "},\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}

#ifdef HUTTER_B200_QKV_REWRITE
void project_qkv(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
#ifdef HUTTER_B200_ROW_OWNER
    if (arm == DedicatedIssuerQkv || uses_row_qkv(arm)) {
        if (arm == DedicatedIssuerQkv) check(launch_b200_qkv_issuer(p, t, true, s));
        else check(launch_b200_qkv_row_owner(p, t, s));
        return;
    }
#endif
    if (arm == ReferenceQkv) check(launch_h100_reference_qkv(p, t, s));
    else if (arm == OverlapQkv) check(launch_b200_qkv_row_owned_overlap(p, t, s));
    else if (arm == CoalescedQkv) check(launch_b200_qkv_uncached_rope(p, t, s));
#ifdef HUTTER_B200_QKV_PAIR
    else if (arm == PairQkv) check(launch_b200_qkv_pair(p, t, s));
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
    else if (arm == ResidentOneQkv || arm == ResidentTwoQkv)
        check(launch_b200_qkv_resident(p, t, arm == ResidentTwoQkv, s));
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    else if (shared_ln(arm)) check(launch_b200_qkv_shared_ln(p, t, s));
    else if (arm == LanesPacked || arm == LanesPackedWide) check(launch_b200_qkv_hoisted(p, t, s));
#endif
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    else if (hoist_address(arm)) check(launch_b200_qkv_hoisted(p, t, s));
#endif
    else if (arm == ResidentPrefetchQkv || arm >= OutBaseline) check(launch_b200_qkv_prefetch(p, t, s));
#endif
    else check(launch_b200_qkv(p, t, arm == CachedRopeQkv, s));
}

void project_out(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
#ifdef HUTTER_B200_OUT_ROW_OWNER
    if (uses_row_output(arm)) {
        check(launch_b200_out_row_owner(p, s));
        return;
    }
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
    if (arm >= OutPrefetch2) {
        check(launch_b200_out_residual_prefetch(p, arm == OutPrefetch2 ? 2 : 4, s));
        return;
    }
#endif
    check(launch_h100_reference_out(p, t, s));
}

void attend(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
#ifdef HUTTER_B200_EARLY_KEYS
    if (arm == EarlyKeys || arm == LateKeys) {
        check(launch_b200_attention_split_keys(p, t, s, nullptr, arm == EarlyKeys));
        return;
    }
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
    if (arm == PairedKeys) {
        check(launch_b200_attention_paired_keys(p, t, s));
        return;
    }
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
    if (arm == OverlapAttentionWork
#ifdef HUTTER_B200_ROW_OWNER
        || arm == DedicatedIssuerQkv || uses_row_qkv(arm)
#endif
    ) {
        check(launch_b200_attention_overlap(p, t, s));
        return;
    }
#endif
#ifdef HUTTER_B200_ATTN_128
    if (arm == Softmax128 || arm == SplitKv128) {
        check(launch_b200_attention_128(p, t, s, attention_128_variant(arm)));
        return;
    }
#ifdef HUTTER_B200_QUERY_TILING
    if (arm >= QueryTilingControl && arm <= QueryTilingSplit) {
        check(launch_b200_attention_query(p, t, s, arm - QueryTilingControl));
        return;
    }
#ifdef HUTTER_B200_QUERY_GROUPS
    if (arm == GroupsFixed || arm == GroupsReady) {
        check(launch_b200_attention_groups(p, t, s, arm - GroupsFixed));
        return;
    }
#ifdef HUTTER_B200_QUERY_COMPACT
    if (arm == QueryCompact || arm == QueryCorrection) {
        check(arm == QueryCompact ? launch_b200_attention_compact(p, t, s) : launch_b200_attention_correction(p, t, s));
        return;
    }
#ifdef HUTTER_B200_QUERY_LANES
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if (arm >= LanesPacked && arm <= LanesSharedLnPackedWide) {
        if (arm == LanesSharedLn) check(launch_b200_attention_lanes(p, t, s, true, true));
        else check(launch_b200_attention_headroom(p, t, s, arm == LanesPackedWide || arm == LanesSharedLnPackedWide));
        return;
    }
#endif
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    if (arm >= LanesVisible && arm <= LanesCombined) {
        check(launch_b200_attention_lanes(p, t, s, visible_tiles(arm), short_exp(arm)));
        return;
    }
#endif
    if (arm == QueryLanes) {
        check(launch_b200_attention_lanes(p, t, s));
        return;
    }
    if (arm == GroupsReadyCapped) {
        check(launch_b200_attention_groups(p, t, s, 2));
        return;
    }
#endif
#endif
#endif
#endif
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
    if (arm == QkPadded) {
        check(launch_b200_attention_qk_padded(p, t, s));
        return;
    }
    if (arm == QkLookahead) {
        check(launch_b200_attention_qk_lookahead(p, t, s));
        return;
    }
    if (arm == QkPingpong) {
        check(launch_b200_attention_qk_pingpong(p, t, s));
        return;
    }
#endif
#ifdef HUTTER_B200_ATTN_CLC
    if (arm == ClcSteal) {
        check(launch_b200_attention_clc(p, t, s));
        return;
    }
#endif
    launch(Tmem, p, t, s);
}

void qkv_sublayer(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    project_qkv(arm, p, t, s);
    attend(arm, p, t, s);
    project_out(arm, p, t, s);
}

constexpr size_t sublayer_tensor_count = 9;
using SublayerTensors = std::array<visit_check::Tensor, sublayer_tensor_count>;
SublayerTensors sublayer_tensors(const H100Visit& p, const H100VisitTape& t) {
    return {{{"q",p.q,elements,true}, {"k",p.k,elements,true}, {"v",p.v,elements,true},
             {"ln1",t.ln1,elements,true}, {"mean1",t.mean1,rows,false}, {"rstd1",t.rstd1,rows,false},
             {"attn",p.attn,elements,true}, {"lse",t.lse,lse_size,false}, {"mid",p.mid,elements,false}}};
}

struct SublayerCheck : Stats {
    double worst_relative_l2{}, worst_update_relative_l2{};

    void observe(const Stats& sample) {
        mismatched += sample.mismatched;
        nonfinite += sample.nonfinite;
        err2 += sample.err2;
        ref2 += sample.ref2;
        update2 += sample.update2;
        max_abs_bits = std::max(max_abs_bits, sample.max_abs_bits);
        worst_relative_l2 = std::max(worst_relative_l2, std::sqrt(sample.err2 / std::max(1.e-30, sample.ref2)));
        worst_update_relative_l2 = std::max(worst_update_relative_l2,
                                            std::sqrt(sample.err2 / std::max(1.e-30, sample.update2)));
    }
};

using SublayerStats = std::array<std::array<SublayerCheck, sublayer_tensor_count>, qkv_names.size()>;
template<class Arms, class Operation>
SublayerStats check_qkv(Workload& w, const Graphs& graphs, const Arms& candidates,
                        Operation candidate_sublayer, cudaStream_t s, int reference_arm = ReferenceQkv) {
    const auto first = sublayer_tensors(w.cases[0], w.tape);
    std::array<void*, sublayer_tensor_count> refs;
    for (size_t j = 0; j < refs.size(); ++j) refs[j] = w.storage.alloc<unsigned char>(first[j].bytes());
    constexpr size_t modes = 2, samples_per_arm = modes * inputs;
    std::vector<Stats> samples(candidates.size() * samples_per_arm * first.size());
    auto* stats = w.storage.alloc<Stats>(samples.size());
    check(cudaMemsetAsync(stats, 0, samples.size() * sizeof(Stats), s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const auto tensors = sublayer_tensors(p, w.tape);
        const auto clear = [&] {
            for (const auto& t : tensors) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), s));
        };
        clear();
        qkv_sublayer(reference_arm, p, w.tape, s);
        for (size_t j = 0; j < tensors.size(); ++j)
            check(cudaMemcpyAsync(refs[j], tensors[j].ptr, tensors[j].bytes(), cudaMemcpyDeviceToDevice, s));
        for (size_t a = 0; a < candidates.size(); ++a) for (bool replay : {false, true}) {
            const int arm = candidates[a];
            const size_t sample = a * samples_per_arm + i * modes + replay;
            clear();
            if (replay) check(cudaGraphLaunch(graphs[arm][i].exec, s));
            else candidate_sublayer(arm, p, w.tape, s);
            for (size_t j = 0; j < tensors.size(); ++j) {
                const auto& t = tensors[j];
                const auto* residual = t.ptr == p.mid ? p.x : nullptr;
                auto* result = stats + sample * tensors.size() + j;
                if (t.bf16) visit_check::compare<<<256,128,0,s>>>(static_cast<const Bf*>(refs[j]),
                    static_cast<const Bf*>(t.ptr), t.size, residual, result);
                else visit_check::compare<<<256,128,0,s>>>(static_cast<const float*>(refs[j]),
                    static_cast<const float*>(t.ptr), t.size, residual, result);
                check(cudaGetLastError());
            }
        }
    }
    check(cudaMemcpyAsync(samples.data(), stats, samples.size() * sizeof(Stats), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    SublayerStats host{};
    for (size_t sample = 0; sample < candidates.size() * samples_per_arm; ++sample) {
        auto& arm = host[candidates[sample / samples_per_arm]];
        for (size_t j = 0; j < first.size(); ++j) arm[j].observe(samples[sample * first.size() + j]);
    }
    return host;
}

float max_sublayer_error(const Stats& stats) {
    float error;
    std::memcpy(&error, &stats.max_abs_bits, sizeof(error));
    return error;
}

// Use the native attention fixture's BF16 and FP32 budgets. For the residual
// also normalize by the reference projection, which can be much smaller than x.
bool sublayer_pass(const SublayerCheck& check, const visit_check::Tensor& tensor, bool residual) {
    const float max_abs = max_sublayer_error(check);
    if (check.nonfinite || !std::isfinite(max_abs)) return false;
    if (residual) return check.worst_relative_l2 < .001 && check.worst_update_relative_l2 < .001;
    if (tensor.bf16) return check.worst_relative_l2 < .001;
    // A row's mean can be zero even for ordinary unit-scale inputs.
    if (std::strcmp(tensor.name, "mean1") == 0) return max_abs < 1.e-5;
    return check.worst_relative_l2 < 1.e-5 && max_abs < 1.e-4;
}

bool print_sublayer_check(const SublayerCheck& check, const visit_check::Tensor& tensor, bool residual) {
    const bool pass = sublayer_pass(check, tensor, residual);
    const float max_abs = max_sublayer_error(check);
    std::cout << "{\"different\":" << check.mismatched << ",\"nonfinite\":" << check.nonfinite
              << ",\"max_abs\":";
    if (std::isfinite(max_abs)) std::cout << max_abs;
    else std::cout << "null";
    std::cout << ",\"relative_l2\":" << std::sqrt(check.err2 / std::max(1.e-30, check.ref2))
              << ",\"worst_relative_l2\":" << check.worst_relative_l2;
    if (residual) std::cout << ",\"worst_update_relative_l2\":" << check.worst_update_relative_l2;
    std::cout << ",\"pass\":" << (pass ? "true" : "false") << '}';
    return pass;
}

Stats check_rope_partial_tile(Workload& w, int arm, cudaStream_t s) {
    auto ref = w.cases[0];
    ref.batch = 3;
    ref.seq = 67;
    const int count = ref.batch * ref.seq * width;
    auto candidate = ref;
    candidate.q = w.storage.alloc<Bf>(3 * count);
    candidate.k = candidate.q + count;
    candidate.v = candidate.k + count;
    auto candidate_tape = w.tape;
    const int tail_rows = ref.batch * ref.seq;
    bool check_ln = arm == ResidentPrefetchQkv;
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    check_ln |= hoist_address(arm);
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    check_ln |= shared_ln(arm);
#endif
    if (check_ln) {
        // Give lookahead exactly 201 input rows. The last CTA has 55 invalid rows.
        auto* x = w.storage.alloc<float>(count);
        check(cudaMemcpyAsync(x, ref.x, count * sizeof(float), cudaMemcpyDeviceToDevice, s));
        candidate.x = x;
        candidate_tape.ln1 = w.storage.alloc<Bf>(count);
        candidate_tape.mean1 = w.storage.alloc<float>(tail_rows);
        candidate_tape.rstd1 = w.storage.alloc<float>(tail_rows);
        check(cudaMemsetAsync(candidate_tape.ln1, 0xff, count * sizeof(Bf), s));
        for (auto* ptr : {candidate_tape.mean1, candidate_tape.rstd1})
            check(cudaMemsetAsync(ptr, 0xff, tail_rows * sizeof(float), s));
    }
    for (auto* ptr : {ref.q, ref.k, ref.v, candidate.q, candidate.k, candidate.v})
        check(cudaMemsetAsync(ptr, 0xff, count * sizeof(Bf), s));
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if (shared_ln(arm)) project_qkv(LanesCombined, ref, w.tape, s);
    else
#endif
    check(launch_b200_qkv_uncached_rope(ref, w.tape, s));
    project_qkv(arm, candidate, candidate_tape, s);
    auto* stats = w.storage.alloc<Stats>(1);
    check(cudaMemsetAsync(stats, 0, sizeof(Stats), s));
    const std::array<Bf*,3> expected{ref.q, ref.k, ref.v};
    for (int i = 0; i < 3; ++i)
        visit_check::compare<<<64,128,0,s>>>(expected[i], candidate.q + i * count, count, nullptr, stats);
    if (check_ln) {
        visit_check::compare<<<64,128,0,s>>>(w.tape.ln1, candidate_tape.ln1, count, nullptr, stats);
        visit_check::compare<<<4,128,0,s>>>(w.tape.mean1, candidate_tape.mean1, tail_rows, nullptr, stats);
        visit_check::compare<<<4,128,0,s>>>(w.tape.rstd1, candidate_tape.rstd1, tail_rows, nullptr, stats);
    }
    check(cudaGetLastError());
    Stats result{};
    check(cudaMemcpyAsync(&result, stats, sizeof(result), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    return result;
}

#ifdef HUTTER_B200_RESIDUAL_PREFETCH
Stats check_output_partial_tile(Workload& w, int arm, cudaStream_t s) {
    constexpr int tail_rows = 201, count = tail_rows * width;
    // Pad the reference to an even row count: it schedules two equal row groups.
    auto ref = w.cases[0];
    ref.batch = 1;
    ref.seq = tail_rows + 1;
    auto p = ref;
    p.batch = 3;
    p.seq = 67;
    auto* x = w.storage.alloc<float>(count);
    p.x = x;
    p.attn = w.storage.alloc<Bf>(count);
    p.mid = w.storage.alloc<float>(count);
    check(cudaMemcpyAsync(x, ref.x, count * sizeof(float), cudaMemcpyDeviceToDevice, s));
    check(cudaMemcpyAsync(p.attn, ref.attn, count * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
    check(cudaMemsetAsync(p.mid, 0xff, count * sizeof(float), s));
    check(launch_h100_reference_out(ref, w.tape, s));
    project_out(arm, p, w.tape, s);
    auto* stats = w.storage.alloc<Stats>(1);
    check(cudaMemsetAsync(stats, 0, sizeof(Stats), s));
    visit_check::compare<<<64,128,0,s>>>(ref.mid, p.mid, count, p.x, stats);
    check(cudaGetLastError());
    Stats result{};
    check(cudaMemcpyAsync(&result, stats, sizeof(result), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    return result;
}
#endif

#ifdef HUTTER_B200_ATTN_CLC
bool check_clc_coverage(Workload& w, cudaStream_t s) {
    constexpr int tiles = batch * heads * ((seq + 127) / 128);
    std::array<unsigned, 3 + tiles> host{};
    auto* counts = w.storage.alloc<unsigned>(host.size());
    bool pass = true;
    std::cout << ",\"stealing\":{\"logical_tiles\":" << tiles << ",\"launches\":[";
    for (int i = 0; i < inputs; ++i) {
        check(cudaMemsetAsync(counts, 0, sizeof(host), s));
        check(launch_b200_attention_clc(w.cases[i], w.tape, s, counts));
        check(cudaMemcpyAsync(host.data(), counts, sizeof(host), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        const auto missing = std::count(host.begin() + 3, host.end(), 0u);
        const auto duplicates = std::count_if(host.begin() + 3, host.end(), [](unsigned n) { return n > 1; });
        pass &= host[0] > 0 && host[0] + host[1] == tiles && host[2] == tiles && !missing && !duplicates;
        std::cout << (i ? "," : "") << "{\"physical_ctas\":" << host[0] << ",\"successful_steals\":" << host[1]
                  << ",\"completed_tiles\":" << host[2] << ",\"missing_tiles\":" << missing
                  << ",\"duplicate_tiles\":" << duplicates << '}';
    }
    std::cout << "]}";
    return pass;
}

#endif

#ifdef HUTTER_B200_QK_LOOKAHEAD
bool check_rescale_counts(Workload& w, cudaStream_t s) {
    std::array<unsigned, 3> host{};
    auto* counts = w.storage.alloc<unsigned>(host.size());
    check(cudaMemsetAsync(counts, 0, sizeof(host), s));
    check(launch_b200_attention_rescale_counts(w.cases[0], w.tape, s, counts));
    check(cudaMemcpyAsync(host.data(), counts, sizeof(host), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    unsigned expected = 0;
    for (int first = 0; first < seq; first += 128) {
        const int kv_tiles = (std::min(first + 128, seq) + 63) / 64;
        expected += batch * heads * 4 * (kv_tiles - 1);
    }
    std::cout << ",\"rescale\":{\"eligible_warp_visits\":" << host[0]
              << ",\"triggered_warp_visits\":" << host[1] << ",\"changed_rows\":" << host[2] << '}';
    return host[0] == expected && host[1] <= host[0] && host[2] >= host[1] && host[2] <= 32 * host[1];
}
#endif

#if defined(HUTTER_B200_ATTN_CLC) || defined(HUTTER_B200_QK_LOOKAHEAD) || defined(HUTTER_B200_ATTN_128)
#ifdef HUTTER_B200_ATTENTION_REDESIGN
// Same output and LSE error limits as the independent attention fixture.
// Check the residual update directly so a large residual cannot hide an error.
bool within_exp_tolerance(const Stats& g, bool lse, bool residual = false) {
    float max_abs;
    std::memcpy(&max_abs, &g.max_abs_bits, sizeof(max_abs));
    const double relative = std::sqrt(g.err2 / std::max(1.e-30, residual ? g.update2 : g.ref2));
    return !g.nonfinite && (lse ? relative < 1.e-5 && max_abs < 1.e-4 : relative < .001);
}
#endif
bool check_attention_tail(Workload& w, int arm, int sequence, cudaStream_t s, int reference_arm = -1) {
    auto p = w.cases[0];
    p.batch = 3;
    p.seq = sequence;
    const int count = p.batch * p.seq * width, n_lse = p.batch * p.seq * heads;
    auto reference = p;
    auto ref_tape = w.tape;
    reference.attn = w.storage.alloc<Bf>(count);
    ref_tape.lse = w.storage.alloc<float>(n_lse);
    if (reference_arm >= 0) attend(reference_arm, reference, ref_tape, s);
    else launch(Tmem, reference, ref_tape, s);
    check(cudaMemsetAsync(p.attn, 0xff, count * sizeof(Bf), s));
    check(cudaMemsetAsync(w.tape.lse, 0xff, n_lse * sizeof(float), s));
    attend(arm, p, w.tape, s);
    auto* stats = w.storage.alloc<Stats>(2);
    check(cudaMemsetAsync(stats, 0, sizeof(PairStats), s));
    visit_check::compare<<<64,128,0,s>>>(reference.attn, p.attn, count, nullptr, stats);
    visit_check::compare<<<4,128,0,s>>>(ref_tape.lse, w.tape.lse, n_lse, nullptr, stats + 1);
    check(cudaGetLastError());
    PairStats h{};
    check(cudaMemcpyAsync(h.data(), stats, sizeof(h), cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    SublayerCheck output{}, lse{};
    output.observe(h[0]);
    lse.observe(h[1]);
    const bool pass = sublayer_pass(output, {"attn", p.attn, count, true}, false)
                   && sublayer_pass(lse, {"lse", w.tape.lse, n_lse, false}, false);
    std::cout << "{\"arm\":\"" << qkv_names[arm] << "\",\"batch\":" << p.batch << ",\"sequence\":" << p.seq
              << ",\"attn_different\":" << h[0].mismatched << ",\"lse_different\":" << h[1].mismatched
              << ",\"attn_rel_l2\":" << output.worst_relative_l2 << ",\"lse_rel_l2\":" << lse.worst_relative_l2
              << ",\"nonfinite\":" << h[0].nonfinite + h[1].nonfinite << ",\"pass\":" << (pass ? "true" : "false") << '}';
    return pass;
}
#endif

#ifdef HUTTER_B200_ATTN_128
bool measure_attention_phases(Workload& w, const std::vector<int>& arms, cudaStream_t s) {
    constexpr int words = 3;
    const int rounds = static_cast<int>(arms.size());
    std::array<int, graph_capacity> blocks{};
    std::array<uint64_t*, graph_capacity> device{};
    std::array<Expected, inputs> reference;
    auto* stats = w.storage.alloc<Stats>(arms.size() * 2);
    check(cudaMemsetAsync(stats, 0, arms.size() * sizeof(PairStats), s));
    for (int arm : arms) {
        const int rows_per_block = arm >= QueryTilingControl ? 256 : 128;
        blocks[arm] = batch * heads * ((seq + rows_per_block - 1) / rows_per_block);
        const int count = rounds * inputs * blocks[arm] * words;
        device[arm] = w.storage.alloc<uint64_t>(count);
        check(cudaMemsetAsync(device[arm], 0, count * sizeof(uint64_t), s));
#ifdef HUTTER_B200_QUERY_TILING
        if (arm >= QueryTilingControl) check(configure_b200_attention_query_probe(arm - QueryTilingControl));
        else
#endif
            check(configure_b200_attention_128(attention_128_variant(arm), true));
    }
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        launch(Tmem, p, w.tape, s);
        reference[i] = {w.storage.alloc<Bf>(elements), w.storage.alloc<float>(lse_size)};
        check(cudaMemcpyAsync(reference[i].out, p.attn, elements * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
        check(cudaMemcpyAsync(reference[i].lse, w.tape.lse, lse_size * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }
    for (int round = 0; round < rounds; ++round) for (int i = 0; i < inputs; ++i) {
        for (int j = 0; j < rounds; ++j) {
            const int index = (round + i + j) % rounds;
            const int arm = arms[index];
            const auto& p = w.cases[i];
            if (round == 0) poison(p, w.tape, s);
            auto* dst = device[arm] + (round * inputs + i) * blocks[arm] * words;
#ifdef HUTTER_B200_QUERY_TILING
            if (arm >= QueryTilingControl)
                check(launch_b200_attention_query_probe(p, w.tape, s, arm - QueryTilingControl, dst));
            else
#endif
                check(launch_b200_attention_128(p, w.tape, s, attention_128_variant(arm), dst));
            if (round == 0) compare(p, w.tape, reference[i], stats + 2 * index, s);
        }
    }
    int visits_per_input = 0;
    for (int q = 0; q < seq; q += 128)
        visits_per_input += batch * heads * ((std::min(q + 128, seq) + 63) / 64);
    std::vector<PairStats> checks(arms.size());
    check(cudaMemcpyAsync(checks.data(), stats, checks.size() * sizeof(PairStats), cudaMemcpyDeviceToHost, s));
    bool pass = true;
    std::cout << ",\"attention_phases\":{";
    for (int index = 0; index < rounds; ++index) {
        const int arm = arms[index], slots = rounds * inputs * blocks[arm];
        const int rows_per_block = arm >= QueryTilingControl ? 256 : 128;
        std::vector<uint64_t> host(slots * words);
        check(cudaMemcpyAsync(host.data(), device[arm], host.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        std::array<uint64_t, words> total{};
        for (int i = 0; i < slots; ++i) {
            const int group = (blocks[arm] - 1 - (i % blocks[arm])) / (batch * heads);
            const int first = group * rows_per_block;
            int expected_visits = (std::min(first + 128, seq) + 63) / 64;
            if (rows_per_block == 256 && first + 128 < seq)
                expected_visits += (std::min(first + 256, seq) + 63) / 64;
            pass &= host[i * words + 2] == expected_visits;
            for (int col = 0; col < words; ++col) total[col] += host[i * words + col];
        }
        const auto& pair = checks[index];
        const bool exact = !pair[0].nonfinite && !pair[0].mismatched && !pair[1].nonfinite && !pair[1].mismatched;
        pass &= exact && total[0] && total[1] && total[2] == uint64_t(visits_per_input * rounds * inputs);
        const double visits = double(std::max<uint64_t>(total[2], 1));
        std::cout << (index ? ",\"" : "\"") << qkv_names[arm] << "\":{"
                  << "\"k_wait_mean_cycles\":" << total[0] / visits
                  << ",\"qk_done_to_pv_issue_mean_cycles\":" << total[1] / visits
                  << ",\"kv_visits\":" << total[2] << ",\"rounds\":" << rounds << ",\"inputs\":" << inputs
                  << ",\"bitwise_equal\":" << (exact ? "true" : "false") << '}';
    }
    std::cout << '}';
    return pass;
}
#endif

void measure_qkv_rewrite(Workload& w, int selected, cudaStream_t s, int balance_control) {
    check(configure_b200_qkv());
    int control = SerialQkv;
    if (selected == CoalescedQkv) control = OverlapQkv;
    if (selected == CachedRopeQkv) control = CoalescedQkv;
#ifdef HUTTER_B200_QKV_PAIR
    if (selected == PairQkv) {
        check(configure_b200_qkv_pair());
        control = CachedRopeQkv;
    }
#endif
    std::vector<int> candidates{control, selected};
#ifdef HUTTER_B200_QKV_RESIDENCY
    if (selected == ResidentTwoQkv) {
        check(configure_b200_qkv_resident());
        candidates = {CachedRopeQkv, ResidentOneQkv, ResidentTwoQkv};
    }
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
    if (selected == ResidentPrefetchQkv) {
        check(configure_b200_qkv_resident());
        check(configure_b200_qkv_prefetch());
        candidates = {ResidentTwoQkv, ResidentPrefetchQkv};
    }
#endif
    const bool test_output = selected == OutPrefetch4;
    const bool test_clc = selected == ClcSteal;
    const bool test_lookahead = selected == QkLookahead || selected == QkPingpong || selected == QkPadded;
    const bool test_128 = selected == SplitKv128;
    const bool test_query = selected >= QueryTilingControl && selected <= QueryTilingSplit;
    const bool test_groups = selected == GroupsReady;
    const bool test_balance = selected == QueryCompact;
    const bool test_lanes = selected == QueryLanes;
    int reference_arm = ReferenceQkv;
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    const bool test_headroom = selected == LanesSharedLnPackedWide;
    if (test_headroom) {
        check(configure_b200_qkv_hoisted());
        check(configure_b200_qkv_shared_ln());
        check(configure_b200_attention_lanes());
        candidates = {LanesCombined, LanesPacked, LanesPackedWide, LanesSharedLn, LanesSharedLnPacked, LanesSharedLnPackedWide};
        reference_arm = LanesCombined;
    }
#else
    constexpr bool test_headroom = false;
#endif
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    const bool test_redesign = selected == LanesCombined;
    if (test_redesign) {
        check(configure_b200_qkv_prefetch());
        check(configure_b200_qkv_hoisted());
        check(configure_b200_attention_lanes());
        candidates = {QueryLanes, LanesVisible, LanesExp, LanesSoftmax, LanesAddress, LanesExact,
                      LanesExpAddress, LanesCombined};
    }
#else
    constexpr bool test_redesign = false;
#endif
    const bool test_attention = test_lookahead || test_clc || test_128 || test_query || test_groups
                             || test_balance || test_lanes || test_redesign || test_headroom;
#ifdef HUTTER_B200_ATTN_128
    if (test_128 || test_query) {
        check(configure_b200_qkv_prefetch());
        candidates.assign(attention_128_arms.begin(), attention_128_arms.end());
#ifdef HUTTER_B200_QUERY_TILING
        if (test_query) {
            const int base = selected - QueryTilingControl;
            check(configure_b200_attention_query(base));
            candidates = {attention_128_arms[base], selected};
        }
#endif
        for (int arm : candidates) if (arm == Softmax128 || arm == SplitKv128)
            check(configure_b200_attention_128(attention_128_variant(arm), false));
    }
#endif
#ifdef HUTTER_B200_QUERY_GROUPS
    if (test_groups || test_balance || test_lanes) {
        check(configure_b200_qkv_prefetch());
        candidates = {QkControl, GroupsFixed, GroupsReady};
#ifdef HUTTER_B200_QUERY_COMPACT
        if (test_balance) {
            candidates = {balance_control, QueryCompact, QueryCorrection};
        }
#ifdef HUTTER_B200_QUERY_LANES
        if (test_lanes) {
            candidates = {balance_control, QueryLanes, GroupsReadyCapped};
            check(configure_b200_attention_lanes());
            check(configure_b200_attention_groups(2));
        }
#endif
        for (int arm : candidates) {
            if (arm == QueryCompact) check(configure_b200_attention_compact());
            if (arm == QueryCorrection) check(configure_b200_attention_correction());
        }
#endif
        for (int arm : candidates) if (arm == GroupsFixed || arm == GroupsReady)
            check(configure_b200_attention_groups(arm - GroupsFixed));
    }
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
    if (test_lookahead) {
        check(configure_b200_qkv_prefetch());
        check(selected == QkLookahead ? configure_b200_attention_qk_lookahead() : configure_b200_attention_qk_pingpong());
        if (selected == QkPadded) {
            check(configure_b200_attention_qk_padded());
            candidates = {QkControl, QkPadded, QkPingpong};
        } else candidates = {QkControl, selected};
    }
#endif
#ifdef HUTTER_B200_ATTN_CLC
    if (test_clc) {
        check(configure_b200_qkv_prefetch());
        check(configure_b200_attention_clc());
        candidates = {ClcControl, ClcSteal};
    }
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
    if (test_output) {
        check(configure_b200_qkv_prefetch());
        candidates = {OutBaseline, OutPrefetch2, OutPrefetch4};
    }
#endif
    std::vector<int> arms = candidates;
    const bool stage_first = selected == PairQkv || selected == ResidentTwoQkv || selected == ResidentPrefetchQkv
                             || test_output || test_attention;
    if (!stage_first) arms.insert(arms.begin(), ReferenceQkv);
    auto stage_arms = arms;
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    if (test_redesign) stage_arms = {QueryLanes, LanesVisible, LanesExp, LanesSoftmax};
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if (test_headroom) stage_arms = {LanesCombined, LanesPacked, LanesPackedWide};
#endif
    Graphs full, stage;
    capture(full, w, arms, qkv_sublayer, 3, s);
    if (test_output) {
        // Full graphs share their intermediates, so preserve each fixture's
        // actual attention output separately for the isolated output graphs.
        auto fixtures = w.cases;
        for (auto& p : fixtures) {
            p.attn = w.storage.alloc<Bf>(elements);
            launch(Tmem, p, w.tape, s);
        }
        capture(stage, w, arms, [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
            project_out(arm, fixtures[&p - w.cases.data()], t, stream);
        }, 1, s);
    } else if (test_attention) {
        capture(stage, w, stage_arms, attend, 1, s);
    } else {
        capture(stage, w, arms, project_qkv, 1, s);
    }
    const auto checks = check_qkv(w, full, candidates, qkv_sublayer, s, reference_arm);
    Times stage_times;
    if (stage_first) stage_times = measure(stage, stage_arms, s);
    const auto full_times = measure(full, arms, s);
    if (!stage_first) stage_times = measure(stage, arms, s);
    std::cout << std::setprecision(10) << "RESULT {\"inputs\":" << inputs
              << ",\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"validation_modes\":[\"direct\",\"graph\"],";
    const auto print_timings = [&](const char* name, const Times& times, const std::vector<int>& timed) {
        std::cout << '\"' << name << "\":{";
        for (int a : timed) {
            std::cout << (a == timed.front() ? "\"" : ",\"") << qkv_names[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << "},";
    };
    print_timings("timing", full_times, arms);
    print_timings(test_attention ? "attention_timing" : test_output ? "out_timing" : "qkv_timing", stage_times, stage_arms);
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    if (test_redesign || test_headroom) {
        std::vector<int> qkv_arms{QueryLanes, LanesAddress};
#ifdef HUTTER_B200_ATTENTION_HEADROOM
        if (test_headroom) qkv_arms = {LanesCombined, LanesSharedLn};
#endif
        Graphs qkv;
        capture(qkv, w, qkv_arms, project_qkv, 1, s);
        print_timings("qkv_timing", measure(qkv, qkv_arms, s), qkv_arms);
        std::cout << "\"validation_reference\":\"" << qkv_names[reference_arm] << "\",";
    }
#endif
    if (test_output || test_attention) {
        int device, sms;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        std::cout << "\"sm_count\":" << sms << ',';
    }
    std::cout << "\"graph_nodes\":{";
    for (int a : arms) std::cout << (a == arms.front() ? "\"" : ",\"") << qkv_names[a] << "\":" << full[a][0].nodes;
    std::cout << "},\"checks\":{";
    bool pass = true;
    const auto tensors = sublayer_tensors(w.cases[0], w.tape);
    for (int a : candidates) {
        std::cout << (a == candidates.front() ? "\"" : ",\"") << qkv_names[a] << "\":{";
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& t = tensors[j];
            const auto& g = checks[a][j];
            float max_abs;
            std::memcpy(&max_abs, &g.max_abs_bits, sizeof(max_abs));
            const double rel = std::sqrt(g.err2 / std::max(1.e-30, g.ref2));
            const bool exact = !g.mismatched && !g.nonfinite;
            std::cout << (j ? ",\"" : "\"") << t.name << "\":{\"different\":" << g.mismatched
                      << ",\"nonfinite\":" << g.nonfinite << ",\"max_abs\":" << max_abs
                      << ",\"rel_l2\":" << rel << ",\"bitwise_equal\":" << (exact ? "true" : "false");
            if (t.ptr == w.cases[0].mid)
                std::cout << ",\"update_rel_l2\":" << std::sqrt(g.err2 / std::max(1.e-30, g.update2));
            bool tensor_pass = exact;
#ifdef HUTTER_B200_ATTENTION_REDESIGN
            if (test_redesign && short_exp(a) && (t.ptr == w.cases[0].attn || t.ptr == w.tape.lse || t.ptr == w.cases[0].mid))
                tensor_pass = within_exp_tolerance(g, t.ptr == w.tape.lse, t.ptr == w.cases[0].mid);
#endif
            std::cout << ",\"pass\":" << (tensor_pass ? "true" : "false") << '}';
            pass &= tensor_pass;
        }
        std::cout << '}';
    }
    std::cout << '}';
#ifdef HUTTER_B200_ATTN_CLC
    if (test_clc) {
        pass &= check_clc_coverage(w, s);
        std::cout << ",\"partial_tile\":";
        pass &= check_attention_tail(w, ClcSteal, 143, s);
    }
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
    if (test_lookahead) {
        pass &= check_rescale_counts(w, s);
    }
#endif
#ifdef HUTTER_B200_ATTN_128
    if (test_128 || test_query) pass &= measure_attention_phases(w, candidates, s);
#endif
#if defined(HUTTER_B200_QK_LOOKAHEAD) || defined(HUTTER_B200_ATTN_128)
    if (test_lookahead || test_128 || test_query || test_groups || test_balance || test_lanes || test_redesign || test_headroom) {
        std::cout << ",\"attention_tail_cases\":[";
        std::vector<int> sequences{63, 64, 65, 128, 143, 257};
        if (test_groups || test_balance || test_lanes || test_redesign || test_headroom) sequences.insert(sequences.end(), {511, 769});
        bool first = true;
        for (int arm : stage_arms) if (arm != QkControl)
            for (int length : sequences) {
                if (!first) std::cout << ',';
                first = false;
                pass &= check_attention_tail(w, arm, length, s, test_headroom ? reference_arm : -1);
            }
        std::cout << ']';
    }
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
    if (test_output) {
        std::cout << ",\"partial_tile\":{\"batch\":3,\"sequence\":67";
        for (int a : {OutPrefetch2, OutPrefetch4}) {
            const auto tail = check_output_partial_tile(w, a, s);
            std::cout << ",\"" << qkv_names[a] << "\":{\"different\":" << tail.mismatched
                      << ",\"nonfinite\":" << tail.nonfinite << '}';
            pass &= !tail.mismatched && !tail.nonfinite;
        }
        std::cout << '}';
    }
#endif
    if (selected == CachedRopeQkv || selected == PairQkv || selected == ResidentTwoQkv || selected == ResidentPrefetchQkv) {
        const auto tail = check_rope_partial_tile(w, selected, s);
        std::cout << ",\"partial_tile\":{\"batch\":3,\"sequence\":67,\"different\":" << tail.mismatched
                  << ",\"nonfinite\":" << tail.nonfinite << '}';
        pass &= !tail.mismatched && !tail.nonfinite;
    }
#ifdef HUTTER_B200_ATTENTION_REDESIGN
    if (test_redesign || test_headroom) {
        int qkv_tail_arm = LanesAddress;
#ifdef HUTTER_B200_ATTENTION_HEADROOM
        if (test_headroom) qkv_tail_arm = LanesSharedLn;
#endif
        const auto tail = check_rope_partial_tile(w, qkv_tail_arm, s);
        std::cout << ",\"qkv_partial_tile\":{\"batch\":3,\"sequence\":67,\"different\":" << tail.mismatched
                  << ",\"nonfinite\":" << tail.nonfinite << '}';
        pass &= !tail.mismatched && !tail.nonfinite;
    }
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
    if (test_headroom) print_projection_ceiling(w, s);
#endif
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}

// One native 32-column chunk is sampled per 128-column panel. All 32 combinations
// of warp and chunk index occur equally often on the benchmark's 128-block grid.
struct EpilogueSamples {
    static constexpr std::array<const char*, 8> labels{
        "tmem_load_issue", "tmem_load_wait", "bias_conversion_rope_shuffle_address",
        "store_issue", "fence_and_block_wait", "sampled_chunk", "panel", "clock_pair"};
    std::array<std::vector<double>, labels.size()> samples;

    void add(const unsigned long long* t) {
        if (!t[0] || !std::is_sorted(t, t + 8) || t[5] == t[1] || t[7] == t[0]
                || !t[8] || t[9] < t[8])
            throw std::runtime_error("Incomplete or nonmonotonic QKV epilogue timestamps");
        for (int j = 0; j < 4; ++j) samples[j].push_back(double(t[j+2] - t[j+1]));
        samples[4].push_back(double(t[7] - t[6]));
        samples[5].push_back(double(t[5] - t[1]));
        samples[6].push_back(double(t[7] - t[0]));
        samples[7].push_back(double(t[9] - t[8]));
    }

    void print() {
        const double chunk = mean(samples[5]), panel = mean(samples[6]), barrier = mean(samples[4]);
        std::cout << "{\"panel_samples\":" << samples[6].size()
                  << ",\"reconstructed_over_panel\":" << (4 * chunk + barrier) / panel;
        for (size_t j = 0; j < labels.size(); ++j) {
            auto& distribution = samples[j];
            const double avg = mean(distribution);
            std::sort(distribution.begin(), distribution.end());
            const size_t last = distribution.size() - 1;
            std::cout << ",\"" << labels[j] << "\":{\"mean_cycles\":" << avg
                      << ",\"p10_cycles\":" << distribution[last/10]
                      << ",\"p90_cycles\":" << distribution[last*9/10];
            if (j < 4) std::cout << ",\"sampled_chunk_pct\":" << 100 * avg / chunk
                                 << ",\"four_chunks_over_panel_pct\":" << 400 * avg / panel;
            if (j == 4) std::cout << ",\"panel_pct\":" << 100 * avg / panel;
            std::cout << '}';
        }
        std::cout << '}';
    }
};

void measure_qkv_phases(Workload& w, int instrumented, cudaStream_t s) {
    namespace ph = b200_qkv_phase;
    namespace epi = b200_qkv_epi;
    using Stamp = unsigned long long;
    constexpr int blocks = (rows + ph::rows_per_block - 1) / ph::rows_per_block;
    const bool detailed = instrumented == EpilogueQkv;
    const int per_input = blocks * (detailed ? epi::panels * epi::record_size : ph::record_size);
    constexpr int profile_rounds = 4;
    auto* stamps = w.storage.alloc<Stamp>(inputs * per_input);
    const bool cached = detailed || instrumented == CachedRopePhasesQkv;
    const std::array<int, 2> candidates{cached ? CachedRopeQkv : CoalescedQkv, instrumented};
    const std::vector<int> arms(candidates.begin(), candidates.end());
    const auto probe = detailed ? launch_b200_qkv_epilogue_probe
                                : cached ? launch_b200_qkv_cached_rope_phases : launch_b200_qkv_phases;
    auto project = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
        if (arm == instrumented) {
            // capture() and check_qkv() pass references into the same fixture array.
            const auto input = &p - w.cases.data();
            check(probe(p, t, stamps + input * per_input, stream));
        } else {
            project_qkv(arm, p, t, stream);
        }
    };
    auto sublayer = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
        project(arm, p, t, stream);
        launch(Tmem, p, t, stream);
        check(launch_h100_reference_out(p, t, stream));
    };
    check(configure_b200_qkv());
    Graphs qkv, full;
    capture(qkv, w, arms, project, 1, s);
    capture(full, w, arms, sublayer, 3, s);
    const auto checks = check_qkv(w, full, candidates, sublayer, s);
    const auto times = measure(qkv, arms, s);
    const auto full_times = detailed ? measure(full, arms, s) : Times{};
    Times core_times;
    if (detailed) {
        Graphs core;
        capture(core, w, {Tmem}, launch, 1, s);
        core_times = measure(core, {Tmem}, s);
    }

    const std::array<const char*,8> names{"startup_and_layernorm", cached ? "shared_repack_and_rope_cache" : "shared_repack", "first_issue",
        "current_mma_wait", "next_issue", "qk_rope_epilogue_and_barrier",
        "v_epilogue_and_barrier", "dealloc"};
    std::array<std::vector<double>, names.size()> cycles, shares;
    std::array<Stamp, ph::panels> panel_epilogue_cycles{};
    std::array<EpilogueSamples, 3> epilogue;  // All panels, Q/K, and V.
    std::vector<double> totals;
    std::vector<Stamp> host(inputs * per_input);
    for (int round = 0; round < profile_rounds; ++round) {
        check(cudaMemsetAsync(stamps, 0, host.size() * sizeof(Stamp), s));
        for (const auto& g : qkv[instrumented]) check(cudaGraphLaunch(g.exec, s));
        check(cudaMemcpyAsync(host.data(), stamps, host.size() * sizeof(Stamp), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        if (detailed) {
            static_assert(epi::panels == 6 && epi::record_size == 10);
            for (size_t i = 0; i < host.size(); i += epi::record_size) {
                const size_t panel = (i / epi::record_size) % epi::panels;
                epilogue[0].add(host.data() + i);
                epilogue[panel < 4 ? 1 : 2].add(host.data() + i);
            }
            continue;
        }
        for (size_t i = 0; i < host.size(); i += ph::record_size) {
            const auto* t = host.data() + i;
            if (!t[0] || !std::is_sorted(t, t + ph::record_size) || t[ph::after_dealloc] == t[0])
                throw std::runtime_error("Incomplete or nonmonotonic QKV phase timestamps");
            const auto total = t[ph::after_dealloc] - t[0];
            std::array<Stamp,names.size()> elapsed{t[1]-t[0], t[2]-t[1], t[3]-t[2]};
            for (int panel = 0; panel < ph::panels; ++panel) {
                const int ready = ph::panel_begin + panel * ph::panel_stride;
                elapsed[3] += t[ready] - t[ready-1];
                elapsed[4] += t[ready+1] - t[ready];
                const auto epilogue = t[ready+2] - t[ready+1];
                elapsed[panel < 4 ? 5 : 6] += epilogue;
                panel_epilogue_cycles[panel] += epilogue;
            }
            elapsed[7] = t[ph::after_dealloc] - t[ph::after_dealloc-1];
            totals.push_back(double(total));
            for (size_t j = 0; j < names.size(); ++j) {
                cycles[j].push_back(double(elapsed[j]));
                shares[j].push_back(100.0 * elapsed[j] / total);
            }
        }
    }
    std::cout << std::setprecision(10) << "RESULT {\"inputs\":" << inputs
              << ",\"blocks_per_input\":" << blocks << ",\"profile_rounds\":" << profile_rounds
              << ",\"cta_samples\":" << blocks * inputs * profile_rounds;
    if (!detailed) std::cout << ",\"mean_cta_cycles\":" << mean(totals);
    std::cout << ",\"timing\":{";
    for (int arm : arms) {
        std::cout << (arm == arms.front() ? "\"" : ",\"") << qkv_names[arm] << "\":";
        print_samples(times[arm]);
    }
    if (detailed) {
        std::cout << "},\"sublayer_timing\":{";
        for (int arm : arms) {
            std::cout << (arm == arms.front() ? "\"" : ",\"") << qkv_names[arm] << "\":";
            print_samples(full_times[arm]);
        }
        std::cout << "},\"attention_core_timing\":";
        print_samples(core_times[Tmem]);
        std::cout << ",\"epilogue\":{\"all\":";
        epilogue[0].print();
        std::cout << ",\"qk\":"; epilogue[1].print();
        std::cout << ",\"v\":"; epilogue[2].print();
        std::cout << '}';
    } else {
        std::cout << "},\"phases\":{";
        for (size_t j = 0; j < names.size(); ++j) {
            auto& pct = shares[j];
            std::sort(pct.begin(), pct.end());
            std::cout << (j ? ",\"" : "\"") << names[j] << "\":{\"mean_cycles\":" << mean(cycles[j])
                      << ",\"mean_share_pct\":" << mean(pct) << ",\"p10_share_pct\":" << pct[(pct.size()-1)/10]
                      << ",\"p90_share_pct\":" << pct[(pct.size()-1)*9/10] << '}';
        }
        std::cout << "},\"panel_epilogue_mean_cycles\":[";
        for (int panel = 0; panel < ph::panels; ++panel)
            std::cout << (panel ? "," : "") << double(panel_epilogue_cycles[panel]) / totals.size();
        std::cout << ']';
    }
    bool exact = true;
    std::cout << ",\"checks\":{";
    for (int arm : arms) {
        std::cout << (arm == arms.front() ? "\"" : ",\"") << qkv_names[arm] << "\":{";
        const auto tensors = sublayer_tensors(w.cases[0], w.tape);
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& v = checks[arm][j];
            exact &= !v.mismatched && !v.nonfinite;
            std::cout << (j ? ",\"" : "\"") << tensors[j].name << "\":{\"different\":" << v.mismatched
                      << ",\"nonfinite\":" << v.nonfinite << '}';
        }
        std::cout << '}';
    }
    std::cout << "},\"outputs_pass\":" << (exact ? "true" : "false") << "}\n";
}
#endif

#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
#include "b200_qkv_issue_bench.cuh"
#endif
#ifdef HUTTER_B200_QKV_ISSUER
#include "b200_qkv_issuer_bench.cuh"
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
#include "b200_overlap_work_bench.cuh"
#endif
#ifdef HUTTER_B200_ROW_OWNER
#include "b200_row_owner_bench.cuh"
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
#include "b200_block_diagnose.cuh"
#endif
#ifdef HUTTER_B200_MLP_PIPE
#include "b200_mlp_pipe_bench.cuh"
#endif
#ifdef HUTTER_B200_MLP_BATCH_SWEEP
#include "b200_mlp_batch_bench.cuh"
#endif
#ifdef HUTTER_B200_MATMUL_GAPS
#include "b200_matmul_gap_bench.cuh"
#endif
#ifdef HUTTER_B200_HANDOFF_REFILL
#include "b200_handoff_refill_bench.cuh"
#endif
#ifdef B200_TAIL_HELPER_BENCH
#include "b200_tail_helper_bench.cuh"
#endif
#ifdef HUTTER_B200_ATTENTION_DONATION
#include "b200_qkv_donation_trace.cuh"
#include "b200_donation_bench.cuh"
#endif
#ifdef HUTTER_B200_QKV_READY_ATTENTION
#include "b200_qkv_ready_groups.cuh"
#include "b200_qkv_ready_bench.cuh"
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
#include "b200_two_visit_schedule.cuh"
#include "b200_two_visit_bench.cuh"
#endif
#ifdef HUTTER_B200_MLP_TRACE
#include "b200_mlp_trace_bench.cuh"
#endif
#ifdef HUTTER_B200_HEAD_HANDOFF
#include "b200_head_handoff_bench.cuh"
#endif
#ifdef HUTTER_B200_QUEUE_GAP
#include "b200_queue_gap_bench.cuh"
#endif
#ifdef HUTTER_B200_LAST_HEAD
#include "b200_last_head_bench.cuh"
#endif
#ifdef HUTTER_B200_COMPACT_QUEUE
#include "b200_compact_queue_bench.cuh"
#endif

int run_attention(int selected, bool sublayer = false, bool profile = false, bool qkv_rewrite = false,
                  int balance_control = -1, const char* issue_trace_path = nullptr, bool issuer_bench = false) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 10 || prop.minor != 0 || !std::strstr(prop.name, "B200"))
        throw std::runtime_error("Expected B200");
    int memory_clock_khz, memory_bus_bits;
    check(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, 0));
    check(cudaDeviceGetAttribute(&memory_bus_bits, cudaDevAttrGlobalMemoryBusWidth, 0));
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(configure_h100_reference()); check(configure_b200_attention());
    if (!(qkv_rewrite && profile)) {
        for (int i = 0; i < inputs; ++i) {
            if (i) allocate_qkv(w.storage, w.cases[i]);
            check(launch_h100_reference_qkv(w.cases[i], w.tape, s));
        }
        check(cudaStreamSynchronize(s));
    }
#ifdef HUTTER_B200_QKV_REWRITE
    if (qkv_rewrite && !profile) {
#ifdef HUTTER_B200_ROW_OWNER
        if (uses_row_qkv(selected)) measure_row_owner(w, s, selected);
        else
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
        if (selected == OverlapAttentionWork) measure_overlap_work(w, s);
        else
#endif
#ifdef HUTTER_B200_QKV_ISSUER
        if (issuer_bench) measure_qkv_issuer(w, s);
        else
#endif
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
        if (issue_trace_path) measure_qkv_issue_interval(w, issue_trace_path, s);
        else
#endif
        if (selected == PhasesQkv || selected == CachedRopePhasesQkv || selected == EpilogueQkv)
            measure_qkv_phases(w, selected, s);
        else measure_qkv_rewrite(w, selected, s, balance_control);
        check(cudaStreamDestroy(s));
        return 0;
    }
#endif
    if (profile) {
        auto op = sublayer ? launch_sublayer : launch;
#ifdef HUTTER_B200_QKV_REWRITE
        if (qkv_rewrite) {
            check(configure_b200_qkv());
#ifdef HUTTER_B200_ROW_OWNER
            if (selected == DedicatedIssuerQkv || uses_row_qkv(selected)) {
                if (selected == DedicatedIssuerQkv) check(configure_b200_qkv_issuer());
                else check(configure_b200_qkv_row_owner());
                check(configure_b200_attention_lanes());
            }
#ifdef HUTTER_B200_EARLY_KEYS
            if (selected == EarlyKeys || selected == LateKeys) check(configure_b200_attention_split_keys());
#endif
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
            if (uses_row_output(selected)) check(configure_b200_out_row_owner());
#endif
#ifdef HUTTER_B200_QKV_PAIR
            if (selected == PairQkv) check(configure_b200_qkv_pair());
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
            if (selected == ResidentOneQkv || selected == ResidentTwoQkv) check(configure_b200_qkv_resident());
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
            if (selected == ResidentPrefetchQkv || selected >= OutBaseline) check(configure_b200_qkv_prefetch());
#ifdef HUTTER_B200_ATTENTION_REDESIGN
            if (hoist_address(selected)) check(configure_b200_qkv_hoisted());
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
            if (shared_ln(selected)) check(configure_b200_qkv_shared_ln());
            if (selected == LanesPacked || selected == LanesPackedWide) check(configure_b200_qkv_hoisted());
#endif
#endif
#ifdef HUTTER_B200_ATTN_CLC
            if (selected == ClcSteal) check(configure_b200_attention_clc());
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
            if (selected == QkPadded) check(configure_b200_attention_qk_padded());
            if (selected == QkLookahead) check(configure_b200_attention_qk_lookahead());
            if (selected == QkPingpong) check(configure_b200_attention_qk_pingpong());
#endif
#ifdef HUTTER_B200_ATTN_128
            if (selected == Softmax128 || selected == SplitKv128)
                check(configure_b200_attention_128(attention_128_variant(selected), false));
#ifdef HUTTER_B200_QUERY_TILING
            if (selected >= QueryTilingControl && selected <= QueryTilingSplit)
                check(configure_b200_attention_query(selected - QueryTilingControl));
#ifdef HUTTER_B200_QUERY_GROUPS
            if (selected == GroupsFixed || selected == GroupsReady)
                check(configure_b200_attention_groups(selected - GroupsFixed));
#ifdef HUTTER_B200_QUERY_COMPACT
            if (selected == QueryCompact) check(configure_b200_attention_compact());
            if (selected == QueryCorrection) check(configure_b200_attention_correction());
#ifdef HUTTER_B200_QUERY_LANES
            if (selected == QueryLanes) check(configure_b200_attention_lanes());
#ifdef HUTTER_B200_ATTENTION_REDESIGN
            if (selected >= LanesVisible && selected <= LanesCombined) check(configure_b200_attention_lanes());
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
            if (selected >= LanesPacked && selected <= LanesSharedLnPackedWide) check(configure_b200_attention_lanes());
#endif
            if (selected == GroupsReadyCapped) check(configure_b200_attention_groups(2));
#endif
#endif
#endif
#endif
#endif
            op = sublayer ? qkv_sublayer : project_qkv;
        }
#endif
        if (qkv_rewrite && sublayer) {
            // Match the graph benchmark's rotation of four distinct X/Q/K/V
            // buffers. Warm weights and the shared tape before profiling case 0.
            for (int i = 1; i < inputs; ++i) allocate_qkv(w.storage, w.cases[i]);
            for (int round = 0; round < 3; ++round)
                for (const auto& p : w.cases) op(selected, p, w.tape, s);
        } else {
            op(selected, w.cases[0], w.tape, s);
        }
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart()); op(selected, w.cases[0], w.tape, s);
        check(cudaStreamSynchronize(s)); check(cudaProfilerStop());
    } else if (sublayer) {
        measure_sublayer(w, selected, s);
    } else {
        std::vector<int> arms(ArmCount); std::iota(arms.begin(), arms.end(), 0);
        Graphs graphs;
        capture(graphs, w, arms, launch, 1, s);
        const auto checks = verify(w, graphs, s);
        const auto times = measure(graphs, arms, s);
        std::cout << std::setprecision(10) << "RESULT {\"device\":\"" << prop.name
                  << "\",\"sms\":" << prop.multiProcessorCount << ",\"batch\":" << batch
                  << ",\"memory_clock_khz\":" << memory_clock_khz << ",\"memory_bus_bits\":" << memory_bus_bits
                  << ",\"sequence\":" << seq << ",\"heads\":" << heads << ",\"head_dim\":" << head_dim
                  << ",\"inputs\":" << inputs << ",\"timing\":{";
        for (int arm = 0; arm < ArmCount; ++arm) {
            std::cout << (arm ? ",\"" : "\"") << labels[arm] << "\":";
            print_samples(times[arm]);
        }
        std::cout << "},\"graph_nodes\":{";
        for (int arm = 0; arm < ArmCount; ++arm)
            std::cout << (arm ? ",\"" : "\"") << labels[arm] << "\":" << graphs[arm][0].nodes;
        std::cout << "},\"resources\":{";
        for (int arm = Shared; arm < ArmCount; ++arm) {
            cudaFuncAttributes attr{};
            int shared_bytes = -1;
#ifdef HUTTER_B200_PUBLIC_ATTENTION
            if (arm == Public) check(b200_public_attention_resources(&attr, &shared_bytes));
            else
#endif
            check(b200_attention_resources(arm == Tmem, &attr));
            std::cout << (arm == Shared ? "\"" : ",\"") << labels[arm] << "\":{\"registers\":" << attr.numRegs
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                      << ",\"max_dynamic_shared_bytes\":" << attr.maxDynamicSharedSizeBytes;
            if (shared_bytes >= 0) std::cout << ",\"launch_dynamic_shared_bytes\":" << shared_bytes;
            std::cout << '}';
        }
        std::cout << "},\"checks\":{\"four_qkv_inputs\":{";
        const bool fixture = print_check(checks.fixture, false);
        std::cout << "},\"analytic_causal\":{";
        const bool oracle = print_check(checks.analytic, true);
        const auto& a = checks.handoff;
        const bool exact = !a[0].mismatched && !a[1].mismatched && !a[0].nonfinite && !a[1].nonfinite;
        std::cout << "},\"tmem_vs_shared\":{\"output_different\":" << a[0].mismatched
                  << ",\"lse_different\":" << a[1].mismatched << ",\"bitwise_equal\":"
                  << (exact ? "true" : "false") << "}},\"outputs_pass\":"
                  << (fixture && oracle && exact ? "true" : "false") << "}\n";
    }
    check(cudaStreamDestroy(s));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
#ifdef HUTTER_B200_HANDOFF_REFILL
#ifdef HUTTER_B200_ATTN_LAYOUTS
        if (argc == 2 && std::string(argv[1]) == "--attn-layouts")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::AttentionLayouts);
        if (argc == 2 && std::string(argv[1]) == "--profile-attn-layouts")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::AttentionLayoutsProfile);
#endif
#ifdef HUTTER_B200_MLP_HANDOFF16
        if (argc == 2 && std::string(argv[1]) == "--mlp-handoff16")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpSchedule);
        if (argc == 2 && std::string(argv[1]) == "--profile-mlp-handoff16")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpScheduleProfile);
#endif
#ifdef HUTTER_B200_MLP_DUAL128
        if (argc == 2 && std::string(argv[1]) == "--mlp-dual128")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::Dual128);
        if (argc == 2 && std::string(argv[1]) == "--profile-mlp-dual128")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::Dual128Profile);
#endif
#ifdef HUTTER_B200_MLP_WARP_SWEEP
        if (argc == 2 && std::string(argv[1]) == "--mlp-warp-sweep")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpSchedule);
        if (argc == 2 && std::string(argv[1]) == "--profile-mlp-warp-sweep")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpScheduleProfile);
#endif
#ifdef HUTTER_B200_MLP_WARP16
        if (argc == 2 && std::string(argv[1]) == "--mlp-warp16")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpSchedule);
        if (argc == 2 && std::string(argv[1]) == "--profile-mlp-warp16")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::WarpScheduleProfile);
#endif
        if (argc == 2 && std::string(argv[1]) == "--handoff-refill") return handoff_refill_bench::run();
        if (argc == 2 && std::string(argv[1]) == "--profile-handoff-winner")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::Profile);
        if (argc == 2 && std::string(argv[1]) == "--time-handoff-winner")
            return handoff_refill_bench::run(handoff_refill_bench::WinnerMode::Time);
#endif
#ifdef B200_TAIL_HELPER_BENCH
        if (argc == 2 && std::string(argv[1]) == "--tail-helpers") return tail_helper_bench::run();
        if (argc == 2 && std::string(argv[1]) == "--tail-finishers") return tail_helper_bench::run(true);
#endif
#ifdef HUTTER_B200_PREFIX_VISITS
        if (argc == 2 && std::string(argv[1]) == "--two-visit-prefix")
            return two_visit_bench::run();
#endif
#ifdef HUTTER_B200_COMPACT_QUEUE
        if (argc == 2 && std::string(argv[1]) == "--compact-queue")
            return compact_queue_bench::run();
        if (argc == 3 && std::string(argv[1]) == "--profile-compact-queue")
            return compact_queue_bench::run(argv[2]);
#endif
#ifdef HUTTER_B200_LAST_HEAD
        if (argc == 2 && std::string(argv[1]) == "--last-head")
            return last_head_bench::run();
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
        if (argc == 2 && std::string(argv[1]) == "--last-head-control")
            return last_head_bench::run({},true);
#endif
        if (argc == 3 && std::string(argv[1]) == "--profile-last-head")
            return last_head_bench::run(argv[2]);
#endif
#ifdef HUTTER_B200_QUEUE_GAP
        if (argc == 2 && std::string(argv[1]) == "--queue-gap")
            return queue_gap_bench::run();
        if (argc == 3 && std::string(argv[1]) == "--profile-queue-gap")
            return queue_gap_bench::run(argv[2]);
#endif
#ifdef HUTTER_B200_HEAD_HANDOFF
        using HeadSuite = head_handoff_bench::Suite;
        if (argc == 2 && std::string(argv[1]) == "--head-handoff")
            return head_handoff_bench::run(HeadSuite::Handoff);
        if (argc == 3 && std::string(argv[1]) == "--profile-head-handoff")
            return head_handoff_bench::run(HeadSuite::Handoff, argv[2]);
#ifdef HUTTER_B200_GLOBAL_HANDOFF
        if (argc == 2 && std::string(argv[1]) == "--global-handoff")
            return head_handoff_bench::run(HeadSuite::Global);
        if (argc == 3 && std::string(argv[1]) == "--profile-global-handoff")
            return head_handoff_bench::run(HeadSuite::Global, argv[2]);
#ifdef HUTTER_B200_GLOBAL_QUEUE
        if (argc == 2 && std::string(argv[1]) == "--global-queue")
            return head_handoff_bench::run(HeadSuite::Queue);
        if (argc == 3 && std::string(argv[1]) == "--profile-global-queue")
            return head_handoff_bench::run(HeadSuite::Queue, argv[2]);
#ifdef HUTTER_B200_QUEUE_RESIDENCY
        if (argc == 2 && std::string(argv[1]) == "--queue-residency")
            return head_handoff_bench::run(HeadSuite::QueueResidency);
        if (argc == 3 && std::string(argv[1]) == "--profile-queue-residency")
            return head_handoff_bench::run(HeadSuite::QueueResidency, argv[2]);
#endif
#endif
#endif
#ifdef HUTTER_B200_HEAD_HALF
        if (argc == 2 && std::string(argv[1]) == "--head-half")
            return head_handoff_bench::run(HeadSuite::Half);
        if (argc == 3 && std::string(argv[1]) == "--profile-head-half")
            return head_handoff_bench::run(HeadSuite::Half, argv[2]);
#endif
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--qkv-head-lookahead")
            return head_handoff_bench::run(HeadSuite::QkvLookahead, {}, argc == 3 ? argv[2] : "baseline");
        if (argc == 3 && std::string(argv[1]) == "--profile-qkv-head-lookahead")
            return head_handoff_bench::run(HeadSuite::QkvLookahead, argv[2]);
#endif
#ifdef HUTTER_B200_MLP_PIPE
#ifdef HUTTER_B200_MLP_LOADER
#ifdef HUTTER_B200_MATMUL_GAPS
        if (argc == 2 && std::string(argv[1]) == "--matmul-gaps") return matmul_gap_bench::run();
#endif
#ifdef HUTTER_B200_MLP_TRACE
        if (argc == 2 && std::string(argv[1]) == "--mlp-issuer-trace") return mlp_trace_bench::run();
#endif
#ifdef HUTTER_B200_MLP_SLICES
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
#ifdef HUTTER_B200_MLP_BATCH_SWEEP
#ifdef HUTTER_B200_ATTENTION_DONATION
        if (argc == 2 && std::string(argv[1]) == "--attention-donation") return donation_bench::run();
#endif
#ifdef HUTTER_B200_QKV_READY_ATTENTION
        if (argc == 2 && std::string(argv[1]) == "--qkv-ready-attention") return qkv_ready_bench::run();
#endif
        if (argc == 2 && std::string(argv[1]) == "--mlp-batch-sweep") return mlp_batch_bench::batch_sweep();
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
        if (argc == 2 && std::string(argv[1]) == "--mlp-batch32-rows") return mlp_batch_bench::batch32_rows();
#endif
#endif
        if (argc == 2 && std::string(argv[1]) == "--mlp-residual-prefetch")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::ResidualPrefetch);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-residual-prefetch")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::ResidualPrefetch, argv[2]);
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
        if (argc == 2 && std::string(argv[1]) == "--mlp-half-ready")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::HalfReady);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-half-ready")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::HalfReady, argv[2]);
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
        if (argc == 2 && std::string(argv[1]) == "--mlp-weight-rows")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::WeightRows);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-weight-rows")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::WeightRows, argv[2]);
#endif
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--attention-pv-slices") {
            auto selected_mlp = mlp_pipe_bench::Rolling;
            const std::string name = argc == 3 ? argv[2] : "baseline";
            if (name == "slices") selected_mlp = mlp_pipe_bench::Slices;
            else if (name == "interleaved") selected_mlp = mlp_pipe_bench::SlicesInterleaved;
            else if (name != "baseline") throw std::runtime_error("Unknown MLP for attention comparison: " + name);
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::PvSlices, selected_mlp);
        }
        if (argc == 3 && std::string(argv[1]) == "--profile-pv-slices")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::PvSlices, argv[2]);
        if (argc == 2 && std::string(argv[1]) == "--mlp-slices")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::Slices);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-slices")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::Slices, argv[2]);
#endif
        if (argc == 2 && std::string(argv[1]) == "--mlp-loader")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::Loader);
        if (argc == 2 && std::string(argv[1]) == "--mlp-loader-compact")
            return mlp_pipe_bench::run(-1, mlp_pipe_bench::Suite::Compact);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-loader")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::Loader, argv[2]);
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-loader-compact")
            return mlp_pipe_bench::profile_loader(mlp_pipe_bench::Suite::Compact, argv[2]);
#endif
        if (argc == 2 && std::string(argv[1]) == "--mlp-pipe") return mlp_pipe_bench::run();
        if (argc == 3 && std::string(argv[1]) == "--profile-mlp-pipe") {
            if (std::string(argv[2]) == "baseline") return mlp_pipe_bench::run(mlp_pipe_bench::Baseline);
            if (std::string(argv[2]) == "candidate") return mlp_pipe_bench::run(mlp_pipe_bench::Candidate);
            if (std::string(argv[2]) == "split_weights") return mlp_pipe_bench::run(mlp_pipe_bench::SplitWeights);
            throw std::runtime_error("Expected baseline, candidate, or split_weights for --profile-mlp-pipe");
        }
#endif
#ifdef HUTTER_B200_BLOCK_DIAGNOSE
        if (argc == 2 && std::string(argv[1]) == "--block-diagnose") return block_diagnose::run(false);
        if (argc == 2 && std::string(argv[1]) == "--profile-block-diagnose") return block_diagnose::run(true);
#endif
        if (argc == 1) return run_attention(-1);
#ifdef HUTTER_B200_EARLY_KEYS
        if (argc == 2 && std::string(argv[1]) == "--early-keys")
            return run_attention(EarlyKeys, false, false, true);
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
        if (argc == 2 && std::string(argv[1]) == "--paired-keys")
            return run_attention(PairedKeys, false, false, true);
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
        if (argc == 2 && std::string(argv[1]) == "--out-row-owner")
            return run_attention(RowOwnerOut, false, false, true);
#endif
#ifdef HUTTER_B200_ROW_OWNER
        if (argc == 2 && std::string(argv[1]) == "--row-owner")
            return run_attention(RowOwnerQkv, false, false, true);
#endif
#ifdef HUTTER_B200_SOFTMAX_CONFIRM
        if (argc == 2 && std::string(argv[1]) == "--overlap-softmax-confirm")
            return run_attention(OverlapAttentionWork, false, false, true);
#elif defined(HUTTER_B200_OVERLAP_WORK)
        if (argc == 2 && std::string(argv[1]) == "--overlap-work")
            return run_attention(OverlapAttentionWork, false, false, true);
#endif
#ifdef HUTTER_B200_QKV_ISSUER
        if (argc == 2 && std::string(argv[1]) == "--qkv-issuer")
            return run_attention(LanesSharedLnPackedWide, false, false, true, -1, nullptr, true);
#endif
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--qkv-issue-interval")
            return run_attention(LanesSharedLnPackedWide, false, false, true, -1,
                                 argc == 3 ? argv[2] : "qkv-issue-intervals.bin");
#endif
#ifdef HUTTER_B200_QKV_REWRITE
#ifdef HUTTER_B200_ATTN_128
        if (argc == 2 && std::string(argv[1]) == "--attention-128")
            return run_attention(SplitKv128, false, false, true);
#ifdef HUTTER_B200_QUERY_TILING
        if (argc == 2 && std::string(argv[1]) == "--query-tiling-control")
            return run_attention(QueryTilingControl, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--query-tiling-softmax")
            return run_attention(QueryTilingSoftmax, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--query-tiling-split")
            return run_attention(QueryTilingSplit, false, false, true);
#ifdef HUTTER_B200_QUERY_GROUPS
        if (argc == 2 && std::string(argv[1]) == "--query-groups")
            return run_attention(GroupsReady, false, false, true);
#ifdef HUTTER_B200_QUERY_COMPACT
        if (argc == 2 && std::string(argv[1]) == "--query-balance-control")
            return run_attention(QueryCompact, false, false, true, QkControl);
        if (argc == 2 && std::string(argv[1]) == "--query-balance-fixed")
            return run_attention(QueryCompact, false, false, true, GroupsFixed);
        if (argc == 2 && std::string(argv[1]) == "--query-balance-ready")
            return run_attention(QueryCompact, false, false, true, GroupsReady);
#ifdef HUTTER_B200_QUERY_LANES
#ifdef HUTTER_B200_ATTENTION_HEADROOM
        if (argc == 2 && std::string(argv[1]) == "--attention-headroom")
            return run_attention(LanesSharedLnPackedWide, false, false, true);
#endif
#ifdef HUTTER_B200_ATTENTION_REDESIGN
        if (argc == 2 && std::string(argv[1]) == "--attention-redesign")
            return run_attention(LanesCombined, false, false, true);
#endif
        if (argc == 2) {
            constexpr std::array<const char*, 5> names{"control", "fixed", "ready", "compact", "correction"};
            constexpr std::array<int, 5> controls{QkControl, GroupsFixed, GroupsReady, QueryCompact, QueryCorrection};
            for (size_t i = 0; i < names.size(); ++i)
                if (argv[1] == std::string("--query-lanes-") + names[i])
                    return run_attention(QueryLanes, false, false, true, controls[i]);
        }
#endif
#endif
#endif
#endif
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
        if (argc == 2 && std::string(argv[1]) == "--qk-lookahead")
            return run_attention(QkLookahead, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qk-pingpong")
            return run_attention(QkPingpong, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qk-allocation")
            return run_attention(QkPadded, false, false, true);
#endif
#ifdef HUTTER_B200_ATTN_CLC
        if (argc == 2 && std::string(argv[1]) == "--attention-clc")
            return run_attention(ClcSteal, false, false, true);
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
        if (argc == 2 && std::string(argv[1]) == "--out-prefetch")
            return run_attention(OutPrefetch4, false, false, true);
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
        if (argc == 2 && std::string(argv[1]) == "--qkv-prefetch")
            return run_attention(ResidentPrefetchQkv, false, false, true);
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
        if (argc == 2 && std::string(argv[1]) == "--qkv-residency")
            return run_attention(ResidentTwoQkv, false, false, true);
#endif
#ifdef HUTTER_B200_QKV_PAIR
        if (argc == 2 && std::string(argv[1]) == "--qkv-pair")
            return run_attention(PairQkv, false, false, true);
#endif
        if (argc == 2 && std::string(argv[1]) == "--qkv-rewrite")
            return run_attention(OverlapQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qkv-layout")
            return run_attention(CoalescedQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qkv-rope")
            return run_attention(CachedRopeQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qkv-phases")
            return run_attention(PhasesQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qkv-rope-phases")
            return run_attention(CachedRopePhasesQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--qkv-epilogue")
            return run_attention(EpilogueQkv, false, false, true);
        if (argc == 2 && std::string(argv[1]) == "--profile-cached-sublayer")
            return run_attention(CachedRopeQkv, true, true, true);
#endif
        if (argc == 3) {
            const std::string mode(argv[1]);
#ifdef HUTTER_B200_QKV_REWRITE
            if (mode == "--profile-qkv-sublayer") {
#ifdef HUTTER_B200_OUT_ROW_OWNER
                if (qkv_names[RowOwnerOut] == std::string(argv[2])) return run_attention(RowOwnerOut, true, true, true);
#endif
#ifdef HUTTER_B200_ROW_OWNER
                for (int arm : {DedicatedIssuerQkv, RowOwnerQkv})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#ifdef HUTTER_B200_ATTN_128
                for (int arm : attention_128_arms)
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#ifdef HUTTER_B200_QUERY_TILING
                for (int arm = QueryTilingControl; arm <= QueryTilingSplit; ++arm)
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#ifdef HUTTER_B200_QUERY_GROUPS
                for (int arm : {GroupsFixed, GroupsReady})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#ifdef HUTTER_B200_QUERY_COMPACT
                for (int arm : {QueryCompact, QueryCorrection})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#ifdef HUTTER_B200_QUERY_LANES
                for (int arm : {QueryLanes, GroupsReadyCapped})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#ifdef HUTTER_B200_ATTENTION_REDESIGN
                for (int arm = LanesVisible; arm <= LanesCombined; ++arm)
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
                for (int arm = LanesPacked; arm <= LanesSharedLnPackedWide; ++arm)
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#endif
#endif
#endif
#endif
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
                for (int arm : {QkControl, QkLookahead, QkPingpong, QkPadded})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#ifdef HUTTER_B200_ATTN_CLC
                for (int arm : {ClcControl, ClcSteal})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
                for (int arm : {OutBaseline, OutPrefetch2, OutPrefetch4})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
                if (qkv_names[CachedRopeQkv] == std::string(argv[2])) return run_attention(CachedRopeQkv, true, true, true);
#ifdef HUTTER_B200_QKV_PAIR
                if (qkv_names[PairQkv] == std::string(argv[2])) return run_attention(PairQkv, true, true, true);
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
                for (int arm : {ResidentOneQkv, ResidentTwoQkv})
                    if (qkv_names[arm] == std::string(argv[2])) return run_attention(arm, true, true, true);
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
                if (qkv_names[ResidentPrefetchQkv] == std::string(argv[2])) return run_attention(ResidentPrefetchQkv, true, true, true);
#endif
            }
            if (mode == "--profile-qkv") {
#ifdef HUTTER_B200_QKV_PAIR
                if (argv[2] == std::string(qkv_names[PairQkv])) return run_attention(PairQkv, false, true, true);
#endif
                for (int i : {ReferenceQkv, SerialQkv, OverlapQkv, CoalescedQkv, CachedRopeQkv})
                    if (argv[2] == std::string(qkv_names[i])) return run_attention(i, false, true, true);
            }
#endif
            for (int i = 0; i < ArmCount; ++i) if (std::string(argv[2]) == labels[i]) {
                if (mode == "--profile") return run_attention(i, false, true);
                if (mode == "--sublayer") return run_attention(i, true, false);
                if (mode == "--profile-sublayer") return run_attention(i, true, true);
            }
        }
        throw std::runtime_error("Usage: b200_attention_bench [--profile|--sublayer|--profile-sublayer <arm>]"
#ifdef HUTTER_B200_QKV_REWRITE
                                 " or --qkv-rewrite|--qkv-layout|--qkv-rope|--qkv-phases|--qkv-rope-phases|--qkv-epilogue"
                                 " or --profile-qkv reference|serial|overlap|coalesced|cached_rope or --profile-cached-sublayer"
#ifdef HUTTER_B200_ROW_OWNER
                                 " or --row-owner or --profile-qkv-sublayer dedicated_issuer|row_owner"
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
                                 " or --paired-keys"
#endif
#ifdef HUTTER_B200_EARLY_KEYS
                                 " or --early-keys"
#endif
#ifdef HUTTER_B200_QKV_PAIR
                                 " or --qkv-pair or --profile-qkv pair_256"
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
                                 " or --qkv-residency or --profile-qkv-sublayer cached_rope|resident_one|resident_two"
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
                                 " or --qkv-prefetch or --profile-qkv-sublayer resident_prefetch"
#endif
#ifdef HUTTER_B200_RESIDUAL_PREFETCH
                                 " or --out-prefetch or --profile-qkv-sublayer out_baseline|out_prefetch2|out_prefetch4"
#endif
#ifdef HUTTER_B200_ATTN_CLC
                                 " or --attention-clc or --profile-qkv-sublayer clc_control|clc_steal"
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
                                 " or --qk-lookahead|--qk-pingpong|--qk-allocation or --profile-qkv-sublayer qk_control|qk_lookahead|qk_pingpong|qk_padded"
#endif
#ifdef HUTTER_B200_ATTN_128
                                 " or --attention-128 or --profile-qkv-sublayer qk_control|softmax_128|split_kv_128"
#ifdef HUTTER_B200_QUERY_TILING
                                 " or --query-tiling-{control,softmax,split}"
#ifdef HUTTER_B200_QUERY_GROUPS
                                 " or --query-groups or --profile-qkv-sublayer groups_fixed|groups_ready"
#ifdef HUTTER_B200_QUERY_COMPACT
                                 " or --query-balance-{control,fixed,ready} or --profile-qkv-sublayer query_compact|query_correction"
#ifdef HUTTER_B200_QUERY_LANES
                                 " or --query-lanes-{control,fixed,ready,compact,correction} or --profile-qkv-sublayer query_lanes|groups_ready_capped"
#endif
#endif
#endif
#endif
#endif
#endif
                                 );
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
