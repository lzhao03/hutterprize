#pragma once

#include "h100_visit_reference.cuh"
#include <cstdint>

cudaError_t configure_b200_attention();
cudaError_t launch_b200_attention(const H100Visit&, const H100VisitTape&, bool tmem_probability, cudaStream_t);
cudaError_t b200_attention_resources(bool tmem_probability, cudaFuncAttributes*);
#ifdef HUTTER_B200_ATTN_128
cudaError_t configure_b200_attention_128(int variant, bool instrument);
// Optional [block][K wait cycles, QK observed done to PV issue cycles, K/V visits].
cudaError_t launch_b200_attention_128(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                      int variant, uint64_t* cycles = nullptr);
#ifdef HUTTER_B200_QUERY_TILING
cudaError_t configure_b200_attention_query(int base_variant);
cudaError_t launch_b200_attention_query(const H100Visit&, const H100VisitTape&, cudaStream_t, int base_variant);
cudaError_t configure_b200_attention_query_probe(int base_variant);
cudaError_t launch_b200_attention_query_probe(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                              int base_variant, uint64_t* cycles);
#ifdef HUTTER_B200_QUERY_GROUPS
cudaError_t configure_b200_attention_groups(int design);
cudaError_t launch_b200_attention_groups(const H100Visit&, const H100VisitTape&, cudaStream_t, int design);
#ifdef HUTTER_B200_QUERY_COMPACT
cudaError_t configure_b200_attention_compact();
cudaError_t launch_b200_attention_compact(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t configure_b200_attention_correction();
cudaError_t launch_b200_attention_correction(const H100Visit&, const H100VisitTape&, cudaStream_t);
#ifdef HUTTER_B200_QUERY_LANES
cudaError_t configure_b200_attention_lanes();
cudaError_t launch_b200_attention_lanes(const H100Visit&, const H100VisitTape&, cudaStream_t);
#ifdef HUTTER_B200_ATTENTION_REDESIGN
cudaError_t launch_b200_attention_lanes(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                        bool visible_tiles, bool short_exp);
#endif
#ifdef HUTTER_B200_ATTENTION_HEADROOM
cudaError_t launch_b200_attention_headroom(const H100Visit&, const H100VisitTape&, cudaStream_t, bool wide_tmem);
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
cudaError_t launch_b200_attention_paired_keys(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t b200_attention_paired_keys_resources(cudaFuncAttributes*, int* blocks_per_sm);
#endif
#ifdef HUTTER_B200_EARLY_KEYS
cudaError_t configure_b200_attention_split_keys();
// Four globaltimer (ns) stamps per cluster: seed release, suffix first QK issue,
// prefix last PV completion, suffix last PV completion.
cudaError_t launch_b200_attention_split_keys(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                             unsigned long long* trace = nullptr, bool early = true);
cudaError_t b200_attention_split_keys_resources(cudaFuncAttributes*, int* blocks_per_sm);
#endif
#ifdef HUTTER_B200_OVERLAP_WORK
cudaError_t launch_b200_attention_overlap(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t b200_attention_overlap_resources(bool overlap, cudaFuncAttributes*, int* blocks_per_sm);
#endif
#ifdef HUTTER_B200_MLP_SLICES
cudaError_t configure_b200_attention_pv_slices();
cudaError_t launch_b200_attention_pv_slices(const H100Visit&, const H100VisitTape&, cudaStream_t);
#endif
#ifdef HUTTER_B200_HEAD_HANDOFF
cudaError_t configure_b200_head_handoff();
cudaError_t launch_b200_head_handoff(const H100Visit&, const H100VisitTape&, cudaStream_t, bool lookahead);
cudaError_t b200_head_handoff_resources(bool lookahead, cudaFuncAttributes*, int* max_clusters);
#ifdef HUTTER_B200_HEAD_HALF
cudaError_t configure_b200_head_half();
cudaError_t launch_b200_head_cluster_control(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t launch_b200_head_half(const H100Visit&, const H100VisitTape&, cudaStream_t, bool local_first);
cudaError_t b200_head_half_resources(bool local_first, cudaFuncAttributes*, int* max_clusters);
#endif
#endif
#endif
#endif
#endif
#endif
#endif
#ifdef HUTTER_B200_QK_LOOKAHEAD
cudaError_t configure_b200_attention_qk_padded();
cudaError_t launch_b200_attention_qk_padded(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t configure_b200_attention_qk_lookahead();
cudaError_t launch_b200_attention_qk_lookahead(const H100Visit&, const H100VisitTape&, cudaStream_t);
cudaError_t configure_b200_attention_qk_pingpong();
cudaError_t launch_b200_attention_qk_pingpong(const H100Visit&, const H100VisitTape&, cudaStream_t);
// Zeroed counters: warp-visits after the first tile, warp-visits that rescale O, valid rows with alpha != 1.
cudaError_t launch_b200_attention_rescale_counts(const H100Visit&, const H100VisitTape&, cudaStream_t, unsigned* counts);
#endif
#ifdef HUTTER_B200_ATTN_CLC
cudaError_t configure_b200_attention_clc();
// Optional zeroed device buffer: physical CTAs, stolen tiles, completed tiles, then one count per tile.
cudaError_t launch_b200_attention_clc(const H100Visit&, const H100VisitTape&, cudaStream_t, unsigned* counts = nullptr);
#endif

#ifdef HUTTER_B200_GLOBAL_HANDOFF
cudaError_t configure_b200_global_handoff();
cudaError_t launch_b200_global_handoff(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                       bool tile_ready, unsigned* counters, unsigned long long* trace = nullptr);
cudaError_t b200_global_handoff_resources(int* producers, int* consumers, int* shared_bytes);
cudaError_t configure_b200_global_all();
cudaError_t launch_b200_global_all(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                   bool tile_ready, unsigned* counters, unsigned long long* trace = nullptr);
cudaError_t b200_global_all_resources(int* workers, int* shared_bytes);
#ifdef HUTTER_B200_GLOBAL_QUEUE
int b200_global_queue_scratch_words(int tiles);
cudaError_t configure_b200_global_queue();
cudaError_t launch_b200_global_queue(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                     int policy, unsigned* scratch, unsigned long long* trace = nullptr);
cudaError_t b200_global_queue_resources(int policy, bool trace, int* grid, int* blocks_per_sm,
                                       cudaFuncAttributes* attr);
cudaError_t b200_static_independent_resources(bool trace, int* capacity_per_sm, int* grid_blocks,
                                             int* registers_per_thread);
cudaError_t launch_b200_static_independent(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                         unsigned* counters, unsigned long long* trace = nullptr);
#ifdef HUTTER_B200_QUEUE_RESIDENCY
cudaError_t configure_b200_queue_residency();
cudaError_t b200_queue_residency_resources(bool cooperative, int* blocks_per_sm, cudaFuncAttributes*);
cudaError_t b200_queue_dynamic_smem_budget(size_t* one_block, size_t* two_blocks, int* per_sm, int* reserved_per_block);
cudaError_t launch_b200_queue_residency(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                       int blocks, bool cooperative, unsigned* scratch,
                                       unsigned long long* trace = nullptr);
#ifdef HUTTER_B200_QUEUE_GAP
cudaError_t configure_b200_queue_gap();
cudaError_t b200_queue_gap_resources(int* blocks_per_sm, cudaFuncAttributes*);
// All times are %globaltimer ns. Tasks are the 2*tiles attention jobs, then tiles projections.
// Four words per job: previous body end (dispatch start), body start, body end, CTA ID.
// Six words per worker: entry, first dispatch start, final dispatch start, negative
// dispatch return, post-TMEM-deallocation, SM ID. Readiness has the existing 7*tiles layout.
cudaError_t launch_b200_queue_gap(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                  int blocks, unsigned* scratch, unsigned long long* task_trace,
                                  unsigned long long* worker_trace, unsigned long long* readiness_trace);
cudaError_t launch_b200_queue_gap_stage(const H100Visit&, const H100VisitTape&, cudaStream_t,
                                        int blocks, unsigned* scratch, bool projection);
#endif
#endif
#endif
#endif
