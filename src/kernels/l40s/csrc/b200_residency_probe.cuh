// Called only by the separately instrumented queue, with TMEM still allocated.
__device__ __forceinline__ void b200_trace_resident(unsigned long long* trace, int tiles, bool entering) {
    unsigned sm;
    unsigned long long time;
    asm volatile("mov.u32 %0, %%smid; mov.u64 %1, %%globaltimer;"
                 : "=r"(sm), "=l"(time) :: "memory");
    auto* record = trace + 7 * tiles + 4 * blockIdx.x + (entering ? 0 : 2);
    record[0] = sm;
    record[1] = time;
}
