// All arms use the same 64-token tile, shared weights, and four-launch visit.
namespace warp_schedule_bench {
#ifdef HUTTER_B200_MLP_WARP_SWEEP
#include "b200_mlp_warp_sweep_bench.cuh"
#elif defined(HUTTER_B200_MLP_HANDOFF16)
enum Arm { Incumbent, Handoff16 };
const std::vector<int> arms{Incumbent,Handoff16};
constexpr mlp_pipe_bench::Names labels{"early_refill64","handoff16"};

void configure_candidates() { check(configure_b200_handoff16_mlp()); }

void candidate(int, const H100Visit& p, const H100VisitTape& t, cudaStream_t s, B200MatmulGap* records) {
    check(launch_b200_handoff16_mlp(p,t,s,records));
}

void candidate_resources(int, cudaFuncAttributes* attr, int* residency, int* threads, int* shared) {
    check(b200_handoff16_mlp_resources(attr,residency,threads,shared));
}
#else
enum Arm { Incumbent, Relaxed, Cap64 };
const std::vector<int> arms{Incumbent,Relaxed,Cap64};
constexpr mlp_pipe_bench::Names labels{"early_refill64","warp16_relaxed","warp16_cap64"};

void configure_candidates() {
    check(configure_b200_warp16_mlp(false)); check(configure_b200_warp16_mlp(true));
}

void candidate(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s, B200MatmulGap* records) {
    check(launch_b200_warp16_mlp(p,t,arm==Cap64,s,records));
}

void candidate_resources(int arm, cudaFuncAttributes* attr, int* residency, int* threads, int* shared) {
    check(b200_warp16_resources(arm==Cap64,attr,residency,threads,shared));
}
#endif

void isolated(int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t s) {
    if (arm==Incumbent) check(launch_b200_refill_mlp(p,t,s));
    else candidate(arm,p,t,s,nullptr);
}

void full_visit(int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t s) {
    project_qkv(RowOwnerOut,p,t,s);
    check(launch_b200_handoff_attention(p,t,s));
    project_out(RowOwnerOut,p,t,s);
    isolated(arm,p,t,s);
}

void intervals(Workload& w,cudaStream_t s) {
    constexpr int blocks=rows/64;
    // The preceding verification is complete and isolated MLPs do not read Q.
    // Reuse its storage for the 40 KiB timing buffer.
    static_assert(elements*sizeof(Bf)>=blocks*sizeof(B200MatmulGap));
    auto* records=reinterpret_cast<B200MatmulGap*>(w.cases[0].q);
    std::vector<B200MatmulGap> host(blocks);
    std::cout << ",\"mlp_up_panel4_down_panel3_cycles\":{";
    for (int arm : arms) {
        std::vector<const char*> fields{"gelu_publication_wait_sum_4","up_weight_wait_sum_8",
                                        "down_weight_wait_sum_4","up_panel_entry_to_last_down_issue"};
#ifdef HUTTER_B200_MLP_HANDOFF16
        if (arm==Handoff16) fields[0]="gelu_publication_wait_sum_8";
        fields[3]="up_panel_entry_to_last_down_k32_issue";
        fields.insert(fields.end(), {"up_panel_entry_to_first_down_issue","last_up_k32_issue_to_first_down_issue",
                                     "first_gelu_publication_wait","first_down_weight_wait"});
#endif
        matmul_gap_bench::Samples samples(fields.size());
        for (const auto& p : w.cases) {
            check(cudaMemsetAsync(records,0,blocks*sizeof(B200MatmulGap),s));
            if (arm==Incumbent) check(launch_b200_refill_mlp(p,w.tape,s,records));
            else candidate(arm,p,w.tape,s,records);
            check(cudaMemcpyAsync(host.data(),records,blocks*sizeof(B200MatmulGap),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            for (const auto& rec : host) {
                const auto* v=rec.ticks;
                if (!v[9] || v[9]>v[0] || !std::is_sorted(v,v+4) || v[7]>v[6] || v[8]>v[5])
                    throw std::runtime_error("Invalid MLP gap record");
                samples[0].push_back(v[6]); samples[1].push_back(v[4]);
                samples[2].push_back(v[5]); samples[3].push_back(v[3]-v[9]);
#ifdef HUTTER_B200_MLP_HANDOFF16
                samples[4].push_back(v[2]-v[9]); samples[5].push_back(v[2]-v[1]);
                samples[6].push_back(v[7]); samples[7].push_back(v[8]);
#endif
            }
        }
        std::cout << (arm==Incumbent ? "\"" : ",\"") << labels[arm] << "\":";
        matmul_gap_bench::quantiles(samples,fields);
    }
    std::cout << '}';
}

int run(Workload& w,cudaStream_t s,int sms,bool profile) {
    configure_candidates();
    // Seed every fixture with the winning attention output for isolated timing.
    for (const auto& p : w.cases) full_visit(Incumbent,p,w.tape,s);
    if (profile) {
        for (int warm=0;warm<4;++warm)
            for (int arm : arms) isolated(arm,w.cases[0],w.tape,s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        for (int arm : arms) isolated(arm,w.cases[0],w.tape,s);
        check(cudaStreamSynchronize(s)); check(cudaProfilerStop());
        return 0;
    }
    check(cudaStreamSynchronize(s));
    Graphs visits,stages;
    capture(visits,w,arms,full_visit,4,s); capture(stages,w,arms,isolated,1,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << sms << ",\"graph_nodes\":{\"full\":" << visits[0][0].nodes
              << ",\"mlp\":" << stages[0][0].nodes << "},\"resources\":{";
    for (int arm : arms) {
        cudaFuncAttributes attr{};
        int residency,threads,shared;
        if (arm==Incumbent) check(b200_refill_mlp_resources(&attr,&residency,&threads,&shared));
        else candidate_resources(arm,&attr,&residency,&threads,&shared);
        std::cout << (arm==Incumbent ? "\"" : ",\"") << labels[arm] << "\":{\"tile_rows\":64,\"grid_blocks\":" << rows/64
                  << ",\"registers_per_thread\":" << attr.numRegs << ",\"threads_per_block\":" << threads
                  << ",\"launch_dynamic_shared_bytes\":" << shared << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                  << ",\"occupancy_api_blocks_per_sm\":" << residency << '}';
    }
    std::cout << '}';
    auto time=[&](const char* key,const Graphs& graphs) {
        const auto results=measure(graphs,arms,s);
        std::cout << ",\"" << key << "\":{";
        for (int arm : arms) {
            std::cout << (arm==Incumbent ? "\"" : ",\"") << labels[arm] << "\":";
            print_samples(results[arm]);
        }
        std::cout << '}';
    };
    time("timing",visits); time("mlp_timing",stages);
    time("confirmation_timing",visits); time("confirmation_mlp_timing",stages);
    auto reference=[](int,H100Visit p,H100VisitTape t,cudaStream_t stream) {
        mlp_batch_bench::reference_halves(p,t,stream,[](const H100Visit& half,const H100VisitTape& tape,cudaStream_t st) {
            visit(Handoff,half,tape,st);
        });
    };
    std::cout << ",\"validation_reference\":\"two_independent_batch16_handoff_attention_prefetch4_visits\"";
    const bool pass=mlp_pipe_bench::verify_mlp_outputs(w,visits,s,arms,labels,reference,true);
    if (pass) intervals(w,s);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    return pass ? 0 : 2;
}
}  // namespace warp_schedule_bench
