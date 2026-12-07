// Included in the attention benchmark's anonymous namespace.
namespace last_head_bench {
enum Arm { Baseline, Wide, Compact, PublishOnly, SplitCompact, SplitCompactPaired };
using Stamp = unsigned long long;
constexpr int tiles = rows / 64, jobs = (rows / 128) * heads;
const mlp_pipe_bench::Names names{"baseline", "wide_direct", "compact_direct", "compact_publish_only",
                                  "split_compact", "split_compact_paired"};

bool print_residency(const Stamp* records, int stride, int end_word, int count = jobs) {
    // End events sort before starts with the same timestamp. SM IDs can be sparse.
    std::vector<std::array<Stamp,3>> events;
    for (int b = 0; b < count; ++b) {
        const auto* r = records + b * stride;
        if (!r[1] || r[0] != r[2] || r[end_word] < r[1] || r[end_word] > r[3]) {
            std::cout << "{\"invalid_job\":" << b << '}';
            return false;
        }
        if (r[1] == r[end_word]) continue;
        events.push_back({r[0],r[1],1});
        events.push_back({r[0],r[end_word],0});
    }
    std::sort(events.begin(),events.end());
    Stamp active_ns = 0, block_ns = 0, three_ns = 0;
    int sms = 0, triple_sms = 0, peak = 0;
    for (size_t i = 0; i < events.size();) {
        const auto sm = events[i][0];
        auto prior = events[i][1];
        int live = 0, sm_peak = 0;
        while (i < events.size() && events[i][0] == sm) {
            const auto e = events[i++];
            const auto ns = e[1] - prior;
            if (live) active_ns += ns;
            if (live >= 3) three_ns += ns;
            block_ns += ns * live;
            live += e[2] ? 1 : -1;
            sm_peak = std::max(sm_peak,live);
            prior = e[1];
        }
        ++sms;
        if (sm_peak >= 3) ++triple_sms;
        peak = std::max(peak,sm_peak);
    }
    std::cout << "{\"observed_sms\":" << sms << ",\"sms_with_three\":" << triple_sms
              << ",\"peak_blocks_per_sm\":" << peak << ",\"blocks_per_active_sm\":"
              << (active_ns ? double(block_ns)/active_ns : 0.)
              << ",\"pct_active_sm_time_with_three\":" << (active_ns ? 100.*three_ns/active_ns : 0.) << '}';
    return active_ns != 0;
}

bool trace_compact(Workload& w, unsigned* counters, cudaStream_t s) {
    constexpr int stride = 5;
    std::vector<Stamp> host(5*tiles + stride*jobs);
    auto* trace = w.storage.alloc<Stamp>(host.size());
    bool pass = true;
    std::cout << ",\"trace_by_fixture\":[";
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        project_qkv(RowOwnerOut,p,w.tape,s);
        check(cudaMemsetAsync(trace,0,host.size()*sizeof(Stamp),s));
        check(launch_b200_last_head(p,w.tape,s,counters,trace));
        check(cudaMemcpyAsync(host.data(),trace,host.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        Stamp latest_head = 0, lag_sum = 0;
        int invalid = 0, early = 0;
        for (int tile = 0; tile < tiles; ++tile) {
            const auto* times = host.data() + 5*tile;
            const auto latest = *std::max_element(times,times+heads);
            latest_head = std::max(latest_head,latest);
            if (std::find(times,times+heads,0ull) != times+heads || times[heads] < latest) ++invalid;
            else lag_sum += times[heads] - latest;
        }
        for (int tile = 0; tile < tiles; ++tile)
            early += host[5*tile + heads] && host[5*tile + heads] < latest_head;
        std::cout << (i ? ",{" : "{") << "\"invalid_publications\":" << invalid
                  << ",\"projection_tiles_started_before_last_head\":" << early
                  << ",\"mean_last_head_to_projection_ns\":" << double(lag_sum)/tiles
                  << ",\"block_residency\":";
        const auto* records = host.data() + 5*tiles;
        pass &= print_residency(records,stride,3);
        std::cout << ",\"attention_residency\":";
        pass &= print_residency(records,stride,4);
        std::cout << '}';
        pass &= invalid == 0;
    }
    std::cout << ']';
    return pass;
}

void print_times(const char* key, const Times& times, const std::vector<int>& arms) {
    std::cout << ",\"" << key << "\":{";
    for (int a : arms) {
        std::cout << (a == arms.front() ? "\"" : ",\"") << names[a] << "\":";
        print_samples(times[a]);
    }
    std::cout << '}';
}

int run(const std::string& profile = {}, bool controls = false) {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device,0));
    if (!std::strstr(device.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_global_all());
    check(configure_b200_last_head());
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
    if (controls) check(configure_b200_last_head_projection());
#endif
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        project_qkv(RowOwnerOut,p,w.tape,s);
    }
    auto* counters = w.storage.alloc<unsigned>(tiles+1);
    std::vector<int> arms{Baseline,Wide,Compact,PublishOnly};
    const std::vector<int> attention_arms{Baseline,PublishOnly};
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
    if (controls) arms = {Baseline,PublishOnly,SplitCompact,SplitCompactPaired,Compact};
#endif
    auto attention = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
        if (a == Baseline) attend(RowOwnerOut,p,t,stream);
        else check(launch_b200_last_head(p,t,stream,counters,nullptr,false));
    };
    auto projection = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
        if (a == SplitCompact || a == SplitCompactPaired) {
            check(launch_b200_last_head_projection(p,stream,a == SplitCompactPaired));
            return;
        }
#endif
        project_out(RowOwnerOut,p,t,stream);
    };
    auto pair = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
        if (a == Compact) check(launch_b200_last_head(p,t,stream,counters));
        else if (a == Wide) check(launch_b200_static_independent(p,t,stream,counters));
        else {
            attention(a,p,t,stream);
            projection(a,p,t,stream);
        }
    };
    if (!profile.empty()) {
        const auto found = std::find_if(arms.begin(),arms.end(),[&](int a) { return profile == names[a]; });
        if (found == arms.end()) throw std::runtime_error("Unknown last-head profile arm: " + profile);
        auto sampled = [&](const H100Visit& p) {
            if (*found == PublishOnly) attention(*found,p,w.tape,s);
            else pair(*found,p,w.tape,s);
        };
        for (int warm = 0; warm < 4; ++warm)
            for (const auto& p : w.cases) sampled(p);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        sampled(w.cases[0]);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(s));
        return 0;
    }
    auto visit = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t stream) {
        project_qkv(RowOwnerOut,p,t,stream);
        pair(a,p,t,stream);
        mlp_pipe_bench::mlp(mlp_pipe_bench::Slices,p,t,stream);
    };
    Graphs full, pairs, isolated;
    for (int a : arms) {
        const int nodes = a == Wide ? 1 : (a == Baseline || a == Compact) ? 2 : 3;
        capture(pairs,w,{a},pair,nodes,s);
        capture(full,w,{a},visit,nodes+2,s);
    }
    for (int a : attention_arms) capture(isolated,w,{a},attention,a == Baseline ? 1 : 2,s);
    const auto first = measure(full,arms,s);
    const auto pair_times = measure(pairs,arms,s);
    const auto attention_times = measure(isolated,attention_arms,s);
    const auto confirmation = measure(full,arms,s);
    const auto confirm_pair = measure(pairs,arms,s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << device.multiProcessorCount;
    print_times("timing",first,arms);
    print_times("confirmation_timing",confirmation,arms);
    print_times("pair_timing",pair_times,arms);
    print_times("confirmation_pair_timing",confirm_pair,arms);
    print_times("isolated_attention_timing",attention_times,attention_arms);
#ifdef HUTTER_B200_LAST_HEAD_CONTROL
    if (controls) {
        Graphs projections;
        const std::vector<int> projection_arms{Baseline,SplitCompact,SplitCompactPaired};
        capture(projections,w,projection_arms,projection,1,s);
        print_times("isolated_projection_timing",measure(projections,projection_arms,s),projection_arms);
    }
#endif
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,names,visit,true);
    if (!controls) {
        pass &= head_handoff_bench::stress_projection(w,pairs,names,{Compact},s);
        std::cout << ",\"resources\":{";
        for (bool traced : {false,true}) {
            cudaFuncAttributes attr{};
            int blocks = 0;
            check(b200_last_head_resources(&attr,&blocks,traced));
            std::cout << (traced ? ",\"trace\":{" : "\"timed\":{") << "\"predicted_blocks_per_sm\":" << blocks
                      << ",\"registers_per_thread\":" << attr.numRegs << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes << '}';
        }
        std::cout << '}';
        pass &= trace_compact(w,counters,s);
    }
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 1;
}
} // namespace last_head_bench
