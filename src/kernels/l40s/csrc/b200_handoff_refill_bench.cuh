// Four unchanged launch boundaries. Native/attention-only/MLP-only/both differ only in the named stages.
namespace handoff_refill_bench {
enum Arm { Native, Handoff, Refill, Both };
const std::vector<int> full_arms{Native, Handoff, Refill, Both};
const std::vector<int> attention_arms{Native, Handoff}, mlp_arms{Native, Refill};
constexpr mlp_pipe_bench::Names names{"native", "handoff", "refill", "both"};

void attention(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s, B200MatmulGap* gaps = nullptr) {
    if (arm & Handoff) check(launch_b200_handoff_attention(p,t,s,gaps));
    else if (gaps) check(launch_b200_attention_gap(p,t,gaps,s));
    else attend(RowOwnerOut,p,t,s);
}
void mlp(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s, B200MatmulGap* gaps = nullptr) {
    if (arm & Refill) check(launch_b200_refill_mlp(p,t,s,gaps));
    else if (gaps) check(launch_b200_mlp_gap(p,t,gaps,s));
    else mlp_pipe_bench::mlp(mlp_pipe_bench::ResidualPrefetch4,p,t,s);
}
void visit(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s,
           B200MatmulGap* ag = nullptr, B200MatmulGap* mg = nullptr) {
    project_qkv(RowOwnerOut,p,t,s);
    attention(arm,p,t,s,ag);
    project_out(RowOwnerOut,p,t,s);
    mlp(arm,p,t,s,mg);
}

bool accuracy(int arm, const SublayerCheck& c, const visit_check::Tensor& tensor, bool residual) {
    const std::string name(tensor.name);
    bool ok = !c.nonfinite;
    const float maximum = max_sublayer_error(c);
    if (!(arm & Handoff) || name=="q" || name=="k" || name=="v" ||
        name=="ln1" || name=="mean1" || name=="rstd1") ok &= !c.mismatched;
    else if (name=="lse") ok &= c.worst_relative_l2 < 1.e-5 && maximum < 1.e-4;
    else if (name=="mean2" || name=="rstd2") ok &= maximum < .001f && c.worst_relative_l2 < .005;
    else {
        // A different exponent origin changes which BF16 probabilities are multiplied by V.
        ok &= c.worst_relative_l2 < .005 && maximum < .04f;
        if (residual) ok &= c.worst_update_relative_l2 < .005;
    }
    std::cout << "{\"different\":" << c.mismatched << ",\"nonfinite\":" << c.nonfinite
              << ",\"max_abs\":" << maximum << ",\"worst_relative_l2\":" << c.worst_relative_l2;
    if (residual) std::cout << ",\"worst_update_relative_l2\":" << c.worst_update_relative_l2;
    std::cout << ",\"pass\":" << (ok ? "true" : "false") << '}';
    return ok;
}

// Two constant logits separated by a causal boundary give a closed-form reference.
// Heads cross positive/negative ln(256) boundaries or change between +/-80.
__global__ void stepped_logits(H100Visit p, Expected expected) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<elements; i+=blockDim.x*gridDim.x) {
        const int d=i%head_dim, bh=i/(seq*head_dim), row=(i/head_dim)%seq;
        const int head=bh%heads, cut=129+(bh*67)%(seq-257);
        constexpr float low[]{5.5f,-5.5625f,-80.f,80.f}, high[]{5.5625f,-5.5f,80.f,-80.f};
        p.q[i]=__float2bfloat16(d==0 ? 8.f : 0.f);
        p.k[i]=__float2bfloat16(d==0 ? (row<cut ? low[head] : high[head]) : 0.f);
        const float sign = d%2 ? -1.f : 1.f;
        p.v[i]=__float2bfloat16(row<cut ? sign : -sign);
        const int a = min(row+1,cut), b = row+1-a;
        const double origin=b ? fmax(low[head],high[head]) : low[head];
        const double mass_a=a*exp(double(low[head])-origin);
        const double mass_b=b ? b*exp(double(high[head])-origin) : 0.;
        expected.out[((bh/heads*seq+row)*heads+head)*head_dim+d] =
            __float2bfloat16(static_cast<float>(sign*(mass_a-mass_b)/(mass_a+mass_b)));
        if (!d) expected.lse[bh*seq+row]=static_cast<float>(origin+log(mass_a+mass_b));
    }
}

bool analytic(Workload& w,const Graphs& graphs,cudaStream_t s,
              const std::vector<int>& arms=attention_arms,const mlp_pipe_bench::Names& labels=names) {
    const auto p = w.cases[0];
    Expected ref{w.storage.alloc<Bf>(elements),w.storage.alloc<float>(lse_size)};
    auto* stats=w.storage.alloc<Stats>(2);
    stepped_logits<<<512,256,0,s>>>(p,ref);
    check(cudaGetLastError());
    std::cout << ",\"analytic_stepped_logits\":{";
    bool pass=true;
    for (int arm : arms) {
        check(cudaMemsetAsync(stats,0,2*sizeof(Stats),s)); poison(p,w.tape,s);
        check(cudaGraphLaunch(graphs[arm][0].exec,s));
        compare(p,w.tape,ref,stats,s);
        PairStats host{};
        check(cudaMemcpyAsync(host.data(),stats,sizeof(host),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        const bool ok=!host[0].nonfinite && !host[1].nonfinite &&
            max_sublayer_error(host[0])<=.008f && max_sublayer_error(host[1])<=1.e-4f;
        std::cout << (arm==arms.front() ? "\"" : ",\"") << labels[arm] << "\":{\"attention_max_abs\":" << max_sublayer_error(host[0])
                  << ",\"lse_max_abs\":" << max_sublayer_error(host[1]) << ",\"pass\":" << (ok ? "true" : "false") << '}';
        pass &= ok;
    }
    std::cout << '}';
    return pass;
}

void print_resources() {
    std::cout << ",\"resources\":{";
    for (int a : full_arms) {
        cudaFuncAttributes attr{};
        int residency=0, threads=256, shared=0;
        if (a==Native || a==Handoff) {
            if (a==Native) check(b200_attention_overlap_resources(true,&attr,&residency));
            else check(b200_handoff_attention_resources(&attr,&residency));
        } else if (a==Refill) {
            check(b200_mlp_loader_resources(B200MlpLoaderSchedule::SlicesPrefetch4,&attr,&residency,&threads,&shared));
        } else check(b200_refill_mlp_resources(&attr,&residency,&threads,&shared));
        const char* const labels[]{"native_attention","handoff_attention","native_mlp","refill_mlp"};
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":{\"registers_per_thread\":" << attr.numRegs
                  << ",\"threads_per_block\":" << threads << ",\"occupancy_api_blocks_per_sm\":" << residency;
        if (shared) std::cout << ",\"launch_dynamic_shared_bytes\":" << shared;
        std::cout << '}';
    }
    std::cout << '}';
}

enum class WinnerMode { Compare, Profile, Time, Dual128, Dual128Profile, WarpSchedule, WarpScheduleProfile,
                        AttentionLayouts, AttentionLayoutsProfile };

#ifdef HUTTER_B200_ATTN_LAYOUTS
#include "b200_attn_layout_bench.cuh"
#endif

#ifdef HUTTER_B200_MLP_DUAL128
#include "b200_mlp_dual128_bench.cuh"
#endif
#if defined(HUTTER_B200_MLP_WARP16) || defined(HUTTER_B200_MLP_WARP_SWEEP) || defined(HUTTER_B200_MLP_HANDOFF16)
#include "b200_mlp_warp16_bench.cuh"
#endif

int winner_diagnostic(WinnerMode mode, Workload& w, cudaStream_t s) {
    enum Stage { Qkv, Attn, Output, Full = Both, Mlp };
    const std::vector<int> stages{Qkv,Attn,Output,Mlp,Full};
    constexpr mlp_pipe_bench::Names labels{"qkv","attention","output_projection","full","mlp"};
    Graphs graphs;
    auto dispatch = [](int stage,const H100Visit& p,const H100VisitTape& t,cudaStream_t stream) {
        switch (stage) {
            case Qkv: project_qkv(RowOwnerOut,p,t,stream); break;
            case Attn: attention(Both,p,t,stream); break;
            case Output: project_out(RowOwnerOut,p,t,stream); break;
            case Mlp: mlp(Both,p,t,stream); break;
            case Full: visit(Both,p,t,stream); break;
        }
    };
    capture(graphs,w,{Full},dispatch,4,s);
    // Warm complete visits and populate the per-fixture inputs to isolated stages.
    for (int round=0;round<8;++round)
        for (const auto& graph : graphs[Full]) check(cudaGraphLaunch(graph.exec,s));
    check(cudaStreamSynchronize(s));
    if (mode==WinnerMode::Profile) {
        check(cudaProfilerStart());
        check(cudaGraphLaunch(graphs[Full][0].exec,s));
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStop());
        return 0;
    }
    capture(graphs,w,{Qkv,Attn,Output,Mlp},dispatch,1,s);
    const auto times=measure(graphs,stages,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"timing\":{";
    for (int stage : stages) {
        std::cout << (stage==stages.front() ? "\"" : ",\"") << labels[stage] << "\":";
        print_samples(times[stage]);
    }
    std::cout << '}';
    const bool pass=mlp_pipe_bench::verify_mlp_outputs(w,graphs,s,{Full},labels,mlp_batch_bench::reference,
                                                      true,nullptr,accuracy);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    return pass ? 0 : 2;
}

int run(WinnerMode mode = WinnerMode::Compare) {
    static_assert(batch==32 && seq==1024 && inputs==4);
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s{};
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(configure_b200_attention_lanes()); check(configure_b200_handoff_attention());
    check(configure_b200_qkv_row_owner()); check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::SlicesPrefetch4)); check(configure_b200_refill_mlp());
    check(configure_b200_mlp_gap()); check(configure_b200_attention_gap());
    for (int i=0;i<inputs;++i) {
        auto& p=w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn=w.storage.alloc<Bf>(elements);
            p.mid=w.storage.alloc<float>(elements);
        }
        qkv_sublayer(RowOwnerOut,p,w.tape,s);
    }
#ifdef HUTTER_B200_ATTN_LAYOUTS
    if (mode==WinnerMode::AttentionLayouts || mode==WinnerMode::AttentionLayoutsProfile) {
        const int status = layout_bench::run(w,s,prop.multiProcessorCount,mode==WinnerMode::AttentionLayoutsProfile);
        check(cudaStreamDestroy(s));
        return status;
    }
#endif
#ifdef HUTTER_B200_MLP_DUAL128
    if (mode==WinnerMode::Dual128 || mode==WinnerMode::Dual128Profile) {
        const int status=dual128_bench::run(w,s,prop.multiProcessorCount,mode==WinnerMode::Dual128Profile);
        check(cudaStreamDestroy(s));
        return status;
    }
#endif
#if defined(HUTTER_B200_MLP_WARP16) || defined(HUTTER_B200_MLP_WARP_SWEEP) || defined(HUTTER_B200_MLP_HANDOFF16)
    if (mode==WinnerMode::WarpSchedule || mode==WinnerMode::WarpScheduleProfile) {
        const int status=warp_schedule_bench::run(w,s,prop.multiProcessorCount,mode==WinnerMode::WarpScheduleProfile);
        check(cudaStreamDestroy(s));
        return status;
    }
#endif
    if (mode!=WinnerMode::Compare) {
        const int status=winner_diagnostic(mode,w,s);
        check(cudaStreamDestroy(s));
        return status;
    }
    auto* ag=w.storage.alloc<B200MatmulGap>(batch*heads*(seq/128));
    auto* mg=w.storage.alloc<B200MatmulGap>(rows/64);
    Graphs visits, at, mt, traces;
    capture(visits,w,full_arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) { visit(a,p,t,st); },4,s);
    capture(at,w,attention_arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) { attention(a,p,t,st); },1,s);
    capture(mt,w,mlp_arms,[](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) { mlp(a,p,t,st); },1,s);
    const std::vector<int> trace_arms{Native,Both};
    capture(traces,w,trace_arms,[&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        visit(a,p,t,st,ag,mg);
    },4,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq << ",\"width\":" << width
              << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount
              << ",\"graph_nodes\":{\"visit\":" << visits[0][0].nodes << ",\"attention\":" << at[0][0].nodes
              << ",\"mlp\":" << mt[0][0].nodes << "},\"validation_reference\":\"two_independent_batch16_original_slice_visits\"";
    print_resources();
    auto time=[&](const char* field,const Graphs& graphs,const std::vector<int>& arms) {
        const auto times=measure(graphs,arms,s);
        std::cout << ",\"" << field << "\":{";
        for (int a : arms) {
            std::cout << (a==arms.front() ? "\"" : ",\"") << names[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    time("timing",visits,full_arms); time("attention_timing",at,attention_arms); time("mlp_timing",mt,mlp_arms);
    time("confirmation_timing",visits,full_arms);
    time("confirmation_attention_timing",at,attention_arms); time("confirmation_mlp_timing",mt,mlp_arms);
    time("traced_visit_timing",traces,trace_arms);
    bool pass=mlp_pipe_bench::verify_mlp_outputs(w,visits,s,full_arms,names,mlp_batch_bench::reference,true,nullptr,accuracy);
    std::cout << ",\"matmul_gaps\":{\"inputs\":" << inputs;
    pass &= mlp_pipe_bench::verify_mlp_outputs(w,traces,s,trace_arms,names,mlp_batch_bench::reference,true,nullptr,accuracy);
    for (int a : trace_arms) {
        std::cout << ",\"" << names[a] << "\":{\"inputs\":" << inputs;
        matmul_gap_bench::print_intervals(traces,a,ag,mg,s);
        std::cout << '}';
    }
    std::cout << '}';
    pass &= analytic(w,at,s);
    std::cout << ",\"outputs_pass\":" << (pass ? "true":"false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 2;
}
}  // namespace handoff_refill_bench
