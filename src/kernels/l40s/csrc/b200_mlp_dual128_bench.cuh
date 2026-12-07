// All arms run the same QKV, attention and output projection; only the MLP changes.
namespace dual128_bench {
enum Arm { Prefetch64, Refill64, Rows128, DualFixed, DualReady };
const std::vector<int> arms{Prefetch64,Refill64,Rows128,DualFixed,DualReady};
constexpr mlp_pipe_bench::Names labels{"prefetch4","early_refill64","rows128","dual128_fixed","dual128_ready"};

B200MlpLoaderSchedule schedule(int arm) {
    switch (arm) {
        case Prefetch64: return B200MlpLoaderSchedule::SlicesPrefetch4;
        case Rows128: return B200MlpLoaderSchedule::Rows128;
        case DualFixed: return B200MlpLoaderSchedule::Rows128DualFixed;
        case DualReady: return B200MlpLoaderSchedule::Rows128Dual;
        default: throw std::runtime_error("Unexpected loader arm");
    }
}

void isolated(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    if (arm==Refill64) check(launch_b200_refill_mlp(p,t,s));
    else check(launch_b200_mlp_loader(p,t,schedule(arm),s));
}

void full_visit(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    project_qkv(RowOwnerOut,p,t,s);
    check(launch_b200_handoff_attention(p,t,s));
    project_out(RowOwnerOut,p,t,s);
    isolated(arm,p,t,s);
}

int run(Workload& w, cudaStream_t s, int sms, bool profile) {
    check(configure_b200_mlp_loader(schedule(Rows128)));
    check(configure_b200_mlp_loader(schedule(DualFixed)));
    check(configure_b200_mlp_loader(schedule(DualReady)));
    if (profile) {
        const std::array<int,4> profiled{Refill64,Rows128,DualFixed,DualReady};
        full_visit(Prefetch64,w.cases[0],w.tape,s);
        for (int warm=0;warm<4;++warm)
            for (int arm : profiled) isolated(arm,w.cases[0],w.tape,s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        for (int arm : profiled) isolated(arm,w.cases[0],w.tape,s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStop());
        return 0;
    }
    Graphs visits, stages;
    capture(visits,w,arms,full_visit,4,s);
    capture(stages,w,arms,isolated,1,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << sms << ",\"graph_nodes\":{\"full\":" << visits[0][0].nodes
              << ",\"mlp\":" << stages[0][0].nodes << "},\"resources\":{";
    for (int arm : arms) {
        cudaFuncAttributes attr{};
        int blocks_per_sm=0, threads=0, shared=0;
        if (arm==Refill64) check(b200_refill_mlp_resources(&attr,&blocks_per_sm,&threads,&shared));
        else check(b200_mlp_loader_resources(schedule(arm),&attr,&blocks_per_sm,&threads,&shared));
        const int tile_rows=(arm==Prefetch64 || arm==Refill64) ? 64 : 128;
        std::cout << (arm==arms.front() ? "\"" : ",\"") << labels[arm] << "\":{\"tile_rows\":" << tile_rows
                  << ",\"grid_blocks\":" << rows/tile_rows << ",\"registers_per_thread\":" << attr.numRegs << ",\"threads_per_block\":" << threads
                  << ",\"launch_dynamic_shared_bytes\":" << shared << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                  << ",\"occupancy_api_blocks_per_sm\":" << blocks_per_sm << '}';
    }
    std::cout << '}';
    auto time = [&](const char* field,const Graphs& graphs) {
        const auto results=measure(graphs,arms,s);
        std::cout << ",\"" << field << "\":{";
        for (int arm : arms) {
            std::cout << (arm==arms.front() ? "\"" : ",\"") << labels[arm] << "\":";
            print_samples(results[arm]);
        }
        std::cout << '}';
    };
    time("timing",visits);
    time("mlp_timing",stages);
    time("confirmation_timing",visits);
    time("confirmation_mlp_timing",stages);
    auto reference=[](int,H100Visit p,H100VisitTape t,cudaStream_t stream) {
        mlp_batch_bench::reference_halves(p,t,stream,[](const H100Visit& half,const H100VisitTape& tape,cudaStream_t st) {
            full_visit(Prefetch64,half,tape,st);
        });
    };
    std::cout << ",\"validation_reference\":\"two_independent_batch16_handoff_attention_prefetch4_visits\"";
    const bool pass=mlp_pipe_bench::verify_mlp_outputs(w,visits,s,arms,labels,reference,true);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    return pass ? 0 : 2;
}
}  // namespace dual128_bench
