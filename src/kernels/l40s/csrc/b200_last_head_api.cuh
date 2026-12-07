#pragma once
#include "h100_visit_reference.cuh"

cudaError_t configure_b200_last_head();
cudaError_t b200_last_head_resources(cudaFuncAttributes* attr,int* blocks,bool traced=false);
// One counter per 64-token output tile. Optional trace has 5 words per tile
// (four head publications and first projection fetch), then 5 words per CTA
// (entry SM and time, exit SM and time, attention completion time).
cudaError_t launch_b200_last_head(const H100Visit&,const H100VisitTape&,cudaStream_t,unsigned* counters,
                                 unsigned long long* trace=nullptr,bool project=true);
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
cudaError_t configure_b200_last_head_projection();
cudaError_t b200_last_head_projection_resources(cudaFuncAttributes*,int*);
cudaError_t launch_b200_last_head_projection(const H100Visit&,cudaStream_t,bool paired=false);
#endif
