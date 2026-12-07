namespace {
__global__ __launch_bounds__(256) void b200_attention_gap(H100Visit p, H100VisitTape tape,
                                      const __grid_constant__ Maps maps, B200MatmulGap* records) {
    run_four_lanes_per_row<true,true,true,true,true,false,false,HeadHandoff::None,
                           false,false,false,false,true,true>(
        p,tape,maps,nullptr,blockIdx.x,0,nullptr,reinterpret_cast<unsigned long long*>(records));
}
}
cudaError_t configure_b200_attention_gap() {
    return cudaFuncSetAttribute(b200_attention_gap,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes<true>);
}
cudaError_t launch_b200_attention_gap(const H100Visit& p, const H100VisitTape& tape,
                                      B200MatmulGap* records, cudaStream_t stream) {
    Maps maps{};
    if (!records || !prepare_maps(p,tape,maps)) return cudaErrorInvalidValue;
    b200_attention_gap<<<p.batch*HEADS*(p.seq/q_rows),256,shared_bytes<true>,stream>>>(p,tape,maps,records);
    return cudaGetLastError();
}
