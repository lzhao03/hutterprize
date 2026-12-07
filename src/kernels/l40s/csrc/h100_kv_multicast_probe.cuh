#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

struct KvProbe {
    CUtensorMap q_map, do_map;
    const __nv_bfloat16 *q, *k, *v, *dO;
    const float *lse, *delta;
    int batch, seq;
    int legacy_grid;
};

// Encode tensor descriptors once, outside the timed graph or event range.
void prepare_kv_probe(KvProbe& probe);

// 0: independent TMA, 1: two-block TMA multicast, 2: original cp.async.
// 3: independent TMA with the same cluster synchronization as mode 1.
// Both outputs are BF16 [batch, head, token, 64], before inverse RoPE.
cudaError_t launch_kv_probe(const KvProbe& probe, int mode, __nv_bfloat16* dk,
                            __nv_bfloat16* dv, cudaStream_t stream);
