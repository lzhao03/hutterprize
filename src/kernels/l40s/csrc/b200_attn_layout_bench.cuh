// Layouts are compared on the same batch-32 inputs, native bucketed softmax and early-refill MLP.
namespace layout_bench {
enum Arm { Original, QkvSplit, QkvTransposed, VTransposed, ScoreLayout, ScoreCapacity };
const std::vector<int> arms{Original,QkvSplit,QkvTransposed,VTransposed,ScoreLayout};
const std::vector<int> qkv_arms{Original,QkvSplit,QkvTransposed,VTransposed};
const std::vector<int> traced_scores{Original,ScoreLayout};
const std::vector<int> score_arms{Original,ScoreLayout,ScoreCapacity};
constexpr mlp_pipe_bench::Names labels{"native","qkv_split","qkv_transposed","qkv_v_transposed","attention_layout","attention_capacity"};

void qkv(int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t s) {
    if (arm==QkvSplit || arm==QkvTransposed) check(launch_b200_qkv_layout_test(p,t,arm==QkvTransposed,s));
    else if (arm==VTransposed) check(launch_b200_qkv_v_layout_test(p,t,s));
    else project_qkv(RowOwnerOut,p,t,s);
}
void scores(int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t s,B200MatmulGap* gaps=nullptr) {
    if (arm==ScoreLayout) check(launch_b200_attention_layout_test(p,t,s,gaps));
    else if (arm==ScoreCapacity) check(launch_b200_attention_layout_control(p,t,s));
    else check(launch_b200_handoff_attention(p,t,s,gaps));
}
void sublayer(int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t s,B200MatmulGap* gaps=nullptr) {
    qkv(arm,p,t,s);
    scores(arm,p,t,s,gaps);
    project_out(RowOwnerOut,p,t,s);
}
void timed(const char* key,const Graphs& graphs,const std::vector<int>& selected,cudaStream_t s) {
    const auto times=measure(graphs,selected,s);
    std::cout << ",\"" << key << "\":{";
    for (int arm : selected) {
        std::cout << (arm==selected.front() ? "\"" : ",\"") << labels[arm] << "\":";
        print_samples(times[arm]);
    }
    std::cout << '}';
}
int run(Workload& w,cudaStream_t s,int sms,bool profile) {
    check(configure_b200_qkv_layout_tests());
    check(configure_b200_attention_layout_test());
    const auto seed_attention=[&]() {
        for (const auto& p : w.cases) qkv(Original,p,w.tape,s);
        check(cudaStreamSynchronize(s));
    };
    seed_attention();
    if (profile) {
        // Separate fixtures keep both attention kernels on the native Q/K/V even if a QKV arm differs.
        const auto stages=[&]() {
            for (int arm : qkv_arms) qkv(arm,w.cases[0],w.tape,s);
            for (int arm : score_arms) scores(arm,w.cases[1],w.tape,s);
        };
        for (int i=0;i<4;++i) stages();
        check(cudaStreamSynchronize(s)); check(cudaProfilerStart());
        stages();
        check(cudaStreamSynchronize(s)); check(cudaProfilerStop());
        return 0;
    }
    Graphs visits,subs,qkvs,attn,traces;
    capture(visits,w,arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        sublayer(a,p,t,st); check(launch_b200_refill_mlp(p,t,st));
    },4,s);
    capture(subs,w,arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        sublayer(a,p,t,st);
    },3,s);
    capture(qkvs,w,qkv_arms,qkv,1,s);
    seed_attention();
    capture(attn,w,score_arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        scores(a,p,t,st);
    },1,s);
    auto* ag=w.storage.alloc<B200MatmulGap>(batch*heads*(seq/128));
    auto* mg=w.storage.alloc<B200MatmulGap>(rows/64);
    capture(traces,w,traced_scores,[&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        sublayer(a,p,t,st,ag); check(launch_b200_refill_mlp(p,t,st,mg));
    },4,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << sms
              << ",\"graph_nodes\":{\"full\":4,\"sublayer\":3,\"qkv\":1,\"attention\":1}";
    timed("timing",visits,arms,s);
    timed("sublayer_timing",subs,arms,s);
    timed("qkv_timing",qkvs,qkv_arms,s);
    seed_attention();
    timed("attention_timing",attn,score_arms,s);
    timed("confirmation_timing",visits,arms,s);
    timed("confirmation_sublayer_timing",subs,arms,s);
    timed("confirmation_qkv_timing",qkvs,qkv_arms,s);
    seed_attention();
    timed("confirmation_attention_timing",attn,score_arms,s);

    const auto reference=[](int,H100Visit p,H100VisitTape t,cudaStream_t st) {
        mlp_batch_bench::reference_halves(p,t,st,[](const H100Visit& half,const H100VisitTape& tape,cudaStream_t stream) {
            visit(Handoff,half,tape,stream);
        });
    };
    std::cout << ",\"validation_reference\":\"two_independent_batch16_handoff_attention_prefetch4_visits\"";
    bool pass=mlp_pipe_bench::verify_mlp_outputs(w,visits,s,arms,labels,reference,true);
    std::cout << ",\"matmul_gaps\":{\"inputs\":" << inputs;
    pass &= mlp_pipe_bench::verify_mlp_outputs(w,traces,s,traced_scores,labels,reference,true);
    for (int arm : traced_scores) {
        std::cout << ",\"" << labels[arm] << "\":{\"inputs\":" << inputs;
        matmul_gap_bench::print_intervals(traces,arm,ag,mg,s);
        std::cout << '}';
    }
    std::cout << '}';
    pass &= analytic(w,attn,s,score_arms,labels);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    return pass ? 0 : 2;
}
} // namespace layout_bench
