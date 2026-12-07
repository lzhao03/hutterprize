#pragma once
#include "h100_visit_reference.cuh"

enum class CompactQueuePolicy { BatchGate, IndexedReady, ReadyQueue, RetireEmpty };

int b200_compact_queue_workers(CompactQueuePolicy policy,int tiles);
int b200_compact_queue_scratch_words(int tiles);
// [5*tiles] head and projection stamps, [2*tiles] publishing/consuming CTA+1,
// [4*jobs] SM, CTA+1, attention start/end, [4*workers] entry SM/time and exit SM/time.
int b200_compact_queue_trace_words(CompactQueuePolicy policy,int tiles);
cudaError_t configure_b200_compact_queue();
cudaError_t b200_compact_queue_resources(CompactQueuePolicy policy,bool traced,cudaFuncAttributes* attr,int* blocks);
cudaError_t launch_b200_compact_queue(const H100Visit&,const H100VisitTape&,cudaStream_t,CompactQueuePolicy,
                                     unsigned* scratch,unsigned long long* trace=nullptr);
