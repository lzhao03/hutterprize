#pragma once

#include "h100_visit_reference.cuh"

cudaError_t configure_b200_qkv();
cudaError_t launch_b200_qkv(const H100Visit& p, const H100VisitTape& tape,
                            bool overlap, cudaStream_t stream);
cudaError_t launch_b200_qkv_row_owned_overlap(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
cudaError_t launch_b200_qkv_uncached_rope(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
#ifdef HUTTER_B200_QKV_PAIR
cudaError_t configure_b200_qkv_pair();
cudaError_t launch_b200_qkv_pair(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
#endif
#ifdef HUTTER_B200_QKV_RESIDENCY
cudaError_t configure_b200_qkv_resident();
cudaError_t launch_b200_qkv_resident(const H100Visit& p, const H100VisitTape& tape,
                                     bool allow_two, cudaStream_t stream);
#endif
#ifdef HUTTER_B200_QKV_PREFETCH
cudaError_t configure_b200_qkv_prefetch();
cudaError_t launch_b200_qkv_prefetch(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
#ifdef HUTTER_B200_ATTENTION_REDESIGN
cudaError_t configure_b200_qkv_hoisted();
cudaError_t launch_b200_qkv_hoisted(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
#ifdef HUTTER_B200_ATTENTION_HEADROOM
cudaError_t configure_b200_qkv_shared_ln();
cudaError_t launch_b200_qkv_shared_ln(const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream);
#ifdef HUTTER_B200_QKV_ISSUER
constexpr int b200_qkv_issuer_words = 22;
cudaError_t configure_b200_qkv_issuer();
cudaError_t launch_b200_qkv_issuer(const H100Visit&, const H100VisitTape&, bool early, cudaStream_t stream);
cudaError_t launch_b200_qkv_issuer_probe(const H100Visit&, const H100VisitTape&, bool early,
                                         unsigned long long* records, cudaStream_t stream);
cudaError_t b200_qkv_issuer_resources(int arm, cudaFuncAttributes* attributes, int* blocks_per_sm);
#endif
#endif
#endif
#endif

namespace b200_qkv_issue {
enum Header { Entry, NsBegin, NormBegin, LocalNormEnd, DsmIssued, PeerSeen, NormReady, Exit, NsEnd, ClockPair, HeaderWords };
enum Panel { WeightLower, WeightUpper, MmaLower, MmaUpper, WeightEnter, WeightSeen, FirstIssueBefore, FirstIssueAfter,
             LastCommit, DoneSeen, BarrierRelease, ReadDone0, Finish0 = ReadDone0 + 8, PanelWords = Finish0 + 8 };
constexpr int words = HeaderWords + 3 * PanelWords;
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
constexpr const char* names[words] = {
    "entry", "ns_begin", "norm_begin", "local_norm_end", "dsm_issued", "peer_seen", "norm_ready", "exit", "ns_end", "clock_pair",
    "q_weight_lower", "q_weight_upper", "q_mma_lower", "q_mma_upper", "q_weight_enter", "q_weight_seen",
    "q_first_issue_before", "q_first_issue_after", "q_last_commit", "q_done_seen", "q_barrier_release", "q_read_done0",
    "q_read_done1", "q_read_done2", "q_read_done3", "q_read_done4", "q_read_done5", "q_read_done6",
    "q_read_done7", "q_finish0", "q_finish1", "q_finish2", "q_finish3", "q_finish4",
    "q_finish5", "q_finish6", "q_finish7",
    "k_weight_lower", "k_weight_upper", "k_mma_lower", "k_mma_upper", "k_weight_enter", "k_weight_seen",
    "k_first_issue_before", "k_first_issue_after", "k_last_commit", "k_done_seen", "k_barrier_release", "k_read_done0",
    "k_read_done1", "k_read_done2", "k_read_done3", "k_read_done4", "k_read_done5", "k_read_done6",
    "k_read_done7", "k_finish0", "k_finish1", "k_finish2", "k_finish3", "k_finish4",
    "k_finish5", "k_finish6", "k_finish7",
    "v_weight_lower", "v_weight_upper", "v_mma_lower", "v_mma_upper", "v_weight_enter", "v_weight_seen",
    "v_first_issue_before", "v_first_issue_after", "v_last_commit", "v_done_seen", "v_barrier_release", "v_read_done0",
    "v_read_done1", "v_read_done2", "v_read_done3", "v_read_done4", "v_read_done5", "v_read_done6",
    "v_read_done7", "v_finish0", "v_finish1", "v_finish2", "v_finish3", "v_finish4",
    "v_finish5", "v_finish6", "v_finish7",
};
#endif
}
#ifdef HUTTER_B200_QKV_ISSUE_INTERVAL
cudaError_t configure_b200_qkv_issue_probe();
cudaError_t launch_b200_qkv_issue_probe(const H100Visit&, const H100VisitTape&, unsigned long long* records,
                                        cudaStream_t stream, bool observer = true);
cudaError_t b200_qkv_issue_resources(int mode, cudaFuncAttributes* attributes, int* blocks_per_sm);
#endif

namespace b200_qkv_phase {
constexpr int rows_per_block = 128, panels = 6;
// Absolute thread-zero clock64() samples for each CTA. The prefix is entry,
// LayerNorm ready, repack ready, first MMA issued. Each panel records its MMA
// ready, the next issue completed, and the current epilogue barrier completed.
constexpr int panel_begin = 4, panel_stride = 3;
constexpr int after_dealloc = panel_begin + panels * panel_stride;
constexpr int record_size = after_dealloc + 1;
}
cudaError_t launch_b200_qkv_phases(const H100Visit& p, const H100VisitTape& tape,
                                   unsigned long long* timestamps, cudaStream_t stream);
cudaError_t launch_b200_qkv_cached_rope_phases(const H100Visit& p, const H100VisitTape& tape,
                                               unsigned long long* timestamps, cudaStream_t stream);

namespace b200_qkv_epi {
constexpr int panels = b200_qkv_phase::panels, record_size = 10;
// One warp and one 32-column chunk per CTA, selected by block index.
// Relative layout: panel start, chunk start, TMEM issue end, wait end,
// packed words ready, store issue end, full panel work end, post-CTA barrier,
// then two consecutive clock reads for timer calibration.
}
cudaError_t launch_b200_qkv_epilogue_probe(const H100Visit& p, const H100VisitTape& tape,
                                            unsigned long long* samples, cudaStream_t stream);
