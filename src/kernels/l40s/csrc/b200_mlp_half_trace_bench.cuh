// Included in mlp_pipe_bench. All paired clocks in one sample come from a single CTA.
bool report_half_trace(Workload& w, cudaStream_t s) {
    check(configure_b200_mlp_half_trace());
    constexpr int blocks = rows/128, samples = 4*inputs, records_per_arm = samples*blocks;
    static_assert(rows==16384 && inputs==4);
    auto* device = w.storage.alloc<B200MlpHalfTrace>(2*records_per_arm);

    // Measure the perturbation on warm, isolated MLP graphs using the same four inputs.
    Graphs calibration;
    const std::vector<int> trace_arms{0,1,2,3};
    capture(calibration,w,trace_arms,[&](int arm,const H100Visit& p,const H100VisitTape& tape,cudaStream_t st) {
        const bool early = arm&1;
        if (arm >= 2) {
            check(launch_b200_mlp_half_trace(p,tape,early,device,0,st));
        } else {
            const auto schedule=early ? B200MlpLoaderSchedule::Rows128HalfEarly
                                      : B200MlpLoaderSchedule::Rows128HalfGated;
            check(launch_b200_mlp_loader(p,tape,schedule,st));
        }
    },1,s);
    auto times = measure(calibration,trace_arms,s);
    check(cudaMemsetAsync(device,0,2*records_per_arm*sizeof(*device),s));
    for (int i=0; i<samples; ++i) {
        const int rotation=(i*7)%32;
        for (int turn=0; turn<2; ++turn) {
            const int early=(i+turn)%2;
            check(launch_b200_mlp_half_trace(w.cases[i%inputs],w.tape,early,
                                            device+early*records_per_arm+i*blocks,rotation,s));
        }
    }
    std::vector<B200MlpHalfTrace> records(2*records_per_arm);
    check(cudaMemcpyAsync(records.data(),device,records.size()*sizeof(*device),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    auto distribution=[](std::vector<int64_t>& v) {
        if (v.empty()) { std::cout << "null"; return; }
        std::sort(v.begin(),v.end());
        const size_t last=v.size()-1;
        std::cout << "{\"p10\":" << v[last/10] << ",\"p50\":" << v[last/2]
                  << ",\"p90\":" << v[9*last/10] << '}';
    };
    auto median=[](std::vector<double>& v) { std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    std::cout << ",\"half_trace\":{\"records_per_arm\":" << records_per_arm
              << ",\"sampled_tickets_per_cta_per_launch\":1,\"launches_per_arm\":" << samples
              << ",\"units\":\"SM clock cycles\",\"arms\":{";
    bool passed=true;
    for (int arm=0; arm<2; ++arm) {
        int before=0, after=0, invalid=0;
        std::array<int,4> slice_counts{}, slice_early{};
        std::vector<int64_t> publication_gap, first_ready_to_issue, first_issue_to_second_ready,
                             second_ready_to_issue, overlap_lower, overlap_upper, publication_window, issue_window;
        const auto valid=[](B200MlpHalfInterval t) { return t.before && t.before<=t.after; };
        const auto midpoint=[](B200MlpHalfInterval t) { return int64_t(t.before+(t.after-t.before)/2); };
        for (int i=0; i<records_per_arm; ++i) {
            const auto& r=records[arm*records_per_arm+i];
            B200MlpHalfInterval ready[2]{};
            bool ok=r.ticket==((i%blocks)+(i/blocks)*7)%32;
            for (int h=0; h<2; ++h) {
                for (const auto& arrival:r.arrival[h]) {
                    ok &= valid(arrival);
                    ready[h].before=std::max(ready[h].before,arrival.before);
                    ready[h].after=std::max(ready[h].after,arrival.after);
                }
                ok &= valid(r.issue[h]) && r.issue[h].after>=ready[h].before;
            }
            ok &= r.issue[0].after<=r.issue[1].before;
            if (!arm) ok &= r.issue[0].after>=ready[1].before;
            if (!ok) { ++invalid; continue; }
            const int64_t lead_low=int64_t(ready[1].before)-int64_t(r.issue[0].after);
            const int64_t lead_high=int64_t(ready[1].after)-int64_t(r.issue[0].before);
            before+=lead_low>0;
            after+=lead_high<0;
            ++slice_counts[r.ticket%4];
            slice_early[r.ticket%4]+=lead_low>0;
            overlap_lower.push_back(lead_low);
            overlap_upper.push_back(lead_high);
            publication_gap.push_back(midpoint(ready[1])-midpoint(ready[0]));
            first_ready_to_issue.push_back(midpoint(r.issue[0])-midpoint(ready[0]));
            first_issue_to_second_ready.push_back(midpoint(ready[1])-midpoint(r.issue[0]));
            second_ready_to_issue.push_back(midpoint(r.issue[1])-midpoint(ready[1]));
            for (int h=0;h<2;++h) {
                publication_window.push_back(int64_t(ready[h].after-ready[h].before));
                issue_window.push_back(int64_t(r.issue[h].after-r.issue[h].before));
            }
        }
        std::cout << (arm ? ",\"early\":{" : "\"gated\":{")
                  << "\"invalid_records\":" << invalid
                  << ",\"ordinary_mlp_us\":" << median(times[arm])*1000
                  << ",\"instrumented_mlp_us\":" << median(times[arm+2])*1000
                  << ",\"first_issue_definitely_before_second_ready\":" << before
                  << ",\"first_issue_definitely_after_second_ready\":" << after
                  << ",\"order_uncertain\":" << records_per_arm-invalid-before-after;
        auto field=[&](const char* key,std::vector<int64_t>& values) {
            std::cout << ",\"" << key << "\":"; distribution(values);
        };
        field("ready1_minus_ready0_midpoint",publication_gap);
        field("issue0_minus_ready0_midpoint",first_ready_to_issue);
        field("ready1_minus_issue0_midpoint",first_issue_to_second_ready);
        field("ready1_minus_issue0_lower_bound",overlap_lower);
        field("ready1_minus_issue0_upper_bound",overlap_upper);
        field("issue1_minus_ready1_midpoint",second_ready_to_issue);
        field("publication_bracket_width",publication_window);
        field("issue_bracket_width",issue_window);
        std::cout << ",\"by_k32_slice\":[";
        for (int part=0;part<4;++part)
            std::cout << (part ? ",{" : "{") << "\"slice\":" << part << ",\"samples\":" << slice_counts[part]
                      << ",\"definitely_early\":" << slice_early[part] << '}';
        std::cout << "]}";
        passed &= invalid==0;
    }
    std::cout << "},\"trace_valid\":" << (passed ? "true" : "false") << '}';
    return passed;
}
