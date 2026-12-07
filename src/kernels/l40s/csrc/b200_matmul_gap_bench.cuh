// Trace one mid-loop transition per native tile on four independent inputs.
// CTA-level quantiles avoid conflating warp samples with elapsed time.
namespace matmul_gap_bench {
using Samples = std::vector<std::vector<double>>;
void quantiles(const Samples& samples,const std::vector<const char*>& fields) {
    std::cout << '{';
    for (size_t i=0;i<fields.size();++i) {
        auto values=samples[i];
        std::sort(values.begin(),values.end());
        auto q=[&](double fraction) {
            const double x=fraction*(values.size()-1);
            const size_t lo=static_cast<size_t>(x), hi=std::min(lo+1,values.size()-1);
            return values[lo]+(x-lo)*(values[hi]-values[lo]);
        };
        std::cout << (i?",\"":"\"") << fields[i] << "\":{\"n\":" << values.size()
                  << ",\"p10\":" << q(.1) << ",\"p50\":" << q(.5) << ",\"p90\":" << q(.9) << '}';
    }
    std::cout << '}';
}

void print_intervals(const Graphs& full, int arm, B200MatmulGap* ag, B200MatmulGap* mg, cudaStream_t s) {
    constexpr int ac=batch*heads*(seq/128), mc=rows/64;
    const std::vector<const char*> af{"qk_issue_to_completion_observed","qk_completion_observed_to_pv_issue",
        "pv_issue_to_completion_observed","pv_completion_observed_to_next_kv_wait","next_kv_wait",
        "pv_issue_to_next_qk_issue","qk_issue_to_next_qk_issue","qk_issue_to_next_qk_issue_ns"};
    const std::vector<const char*> mf{"up_first_issue_to_last_issue_per_k32","up_last_issue_to_down_first_issue",
        "down_first_issue_to_last_issue_per_k32","up_weight_wait_sum_8","down_weight_wait_sum_4",
        "gelu_publication_wait_sum_4","first_gelu_publication_wait","first_down_weight_wait",
        "up_panel_entry_to_first_issue","up_panel_entry_to_last_down_issue"};
    Samples all(af.size()),longest(af.size()),mlp_rows(mf.size());
    std::vector<B200MatmulGap> ha(ac),hm(mc);
#ifdef HUTTER_B200_HANDOFF_REFILL
    unsigned long long rescales = 0, eligible = 0;
#endif
    for (int f=0;f<inputs;++f) {
        check(cudaMemsetAsync(ag,0,ac*sizeof(*ag),s)); check(cudaMemsetAsync(mg,0,mc*sizeof(*mg),s));
        check(cudaGraphLaunch(full[arm][f].exec,s));
        check(cudaMemcpyAsync(ha.data(),ag,ac*sizeof(*ag),cudaMemcpyDeviceToHost,s));
        check(cudaMemcpyAsync(hm.data(),mg,mc*sizeof(*mg),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        for (int i=0;i<ac;++i) {
            const auto* v=ha[i].ticks;
            if (!v[0] || !std::is_sorted(v,v+6) || v[7]<=v[6]) throw std::runtime_error("bad attention gap record");
#ifdef HUTTER_B200_HANDOFF_REFILL
            const int visits = 2 * (seq/128 - i/(batch*heads));
            if (v[9] != static_cast<unsigned>(visits-1) || v[8] > v[9])
                throw std::runtime_error("bad attention rescale count");
            rescales += v[8]; eligible += v[9];
#endif
            const unsigned long long durations[]{v[1]-v[0],v[2]-v[1],v[3]-v[2],v[4]-v[3],
                                                 v[5]-v[4],v[5]-v[2],v[5]-v[0],v[7]-v[6]};
            for (size_t k=0;k<af.size();++k) {
                all[k].push_back(durations[k]);
                if (i<batch*heads) longest[k].push_back(durations[k]);
            }
        }
        for (const auto& row: hm) {
            const auto* v=row.ticks;
            if (!v[9] || v[9]>v[0] || !std::is_sorted(v,v+4) || v[7]>v[6] || v[8]>v[5])
                throw std::runtime_error("bad MLP gap record");
            const double values[]{(v[1]-v[0])/7.,double(v[2]-v[1]),(v[3]-v[2])/3.,double(v[4]),double(v[5]),
                                  double(v[6]),double(v[7]),double(v[8]),double(v[0]-v[9]),double(v[3]-v[9])};
            for (size_t k=0;k<mf.size();++k) mlp_rows[k].push_back(values[k]);
        }
    }
    std::cout << ",\"attention_middle_tile_cycles\":"; quantiles(all,af);
    std::cout << ",\"attention_longest_query_middle_tile_cycles\":"; quantiles(longest,af);
    std::cout << ",\"mlp_up_panel4_down_panel3_cycles\":"; quantiles(mlp_rows,mf);
#ifdef HUTTER_B200_HANDOFF_REFILL
    std::cout << ",\"issuer_warp_rescale_count\":" << rescales << ",\"issuer_warp_eligible_tiles\":" << eligible;
#endif
}

int run() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::SlicesPrefetch4));
    check(configure_b200_mlp_gap());
    check(configure_b200_attention_gap());
    constexpr int ac=batch*heads*(seq/128), mc=rows/64;
    static_assert(batch==32);
    auto* ag=w.storage.alloc<B200MatmulGap>(ac);
    auto* mg=w.storage.alloc<B200MatmulGap>(mc);
    for (int i=0;i<inputs;++i) {
        auto& p=w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn=w.storage.alloc<Bf>(elements);
            p.mid=w.storage.alloc<float>(elements);
        }
        qkv_sublayer(RowOwnerOut,p,w.tape,s);
    }
    const std::vector<int> arms{0,1};
    mlp_pipe_bench::Names names{"native","trace"};
    auto att=[&](int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        if (arm) check(launch_b200_attention_gap(p,t,ag,st));
        else attend(RowOwnerOut,p,t,st);
    };
    auto mlp=[&](int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        if (arm) check(launch_b200_mlp_gap(p,t,mg,st));
        else mlp_pipe_bench::mlp(mlp_pipe_bench::ResidualPrefetch4,p,t,st);
    };
    Graphs as,ms,full;
    capture(as,w,arms,att,1,s); capture(ms,w,arms,mlp,1,s);
    capture(full,w,arms,[&](int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        project_qkv(RowOwnerOut,p,t,st); att(arm,p,t,st);
        project_out(RowOwnerOut,p,t,st); mlp(arm,p,t,st);
    },4,s);
    const auto at=measure(as,arms,s), mt=measure(ms,arms,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount << ",\"timing\":{";
    for (int arm:arms) {
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{\"attention\":";
        print_samples(at[arm]); std::cout << ",\"mlp\":"; print_samples(mt[arm]); std::cout << '}';
    }
    std::cout << '}';
    const bool outputs=mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,names,mlp_batch_bench::reference,true);
    print_intervals(full,1,ag,mg,s);
    std::cout << ",\"outputs_pass\":" << (outputs?"true":"false") << "}\n";
    check(cudaStreamDestroy(s));
    return outputs?0:2;
}
} // namespace matmul_gap_bench
