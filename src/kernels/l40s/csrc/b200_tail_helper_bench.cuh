// Included after the batch-32 visit, timer, and accuracy helpers.
namespace tail_helper_bench {
enum Arm { Native, Control16, Split16, Control128, Split128 };
constexpr int caps[]{0, 16, 16, 128, 128};
constexpr int jobs = batch * heads * (seq / 128);
static_assert(batch == 32 && seq == 1024 && heads == 4);
const std::vector<int> arms{Native,Control16,Split16,Control128,Split128};
constexpr mlp_pipe_bench::Names names{"native","control16","split16","control128","split128"};
using Stamp = unsigned long long;
bool is_split(int arm) { return arm == Split16 || arm == Split128; }

struct Selection {
    mlp_pipe_bench::Names labels = names;
    std::array<int,5> counts{0,16,16,128,128};
    std::array<const int*,5> lists{};
    std::array<int,jobs> rank{};
    std::vector<int> ranked;

    Selection() { std::iota(rank.begin(),rank.end(),0); }

    void fit(Storage& storage, const std::array<std::vector<Stamp>,5>& calibration) {
        std::array<Stamp,jobs> lag{};
        std::array<Stamp,5> ends{};
        for (int r=0; r<5; ++r) for (int j=0; j<jobs; ++j) {
            const auto* v=&calibration[r][6*j];
            if (!v[0] || v[4]<v[0]) throw std::runtime_error("Incomplete native calibration trace");
            ends[r]=std::max(ends[r],v[4]);
        }
        for (int j=0; j<jobs; ++j) {
            std::array<Stamp,5> trial{};
            for (int r=0; r<5; ++r) trial[r]=ends[r]-calibration[r][6*j+4];
            std::sort(trial.begin(),trial.end());
            lag[j]=trial[2];
        }
        ranked.resize(jobs);
        std::iota(ranked.begin(),ranked.end(),0);
        std::stable_sort(ranked.begin(),ranked.end(),[&](int l,int r) { return lag[l]<lag[r]; });
        for (int k=0; k<jobs; ++k) rank[ranked[k]]=k;
        labels[Control128]="control64"; labels[Split128]="split64";
        counts[Control128]=counts[Split128]=64;
        for (int a : {Control16,Control128}) {
            std::vector<int> permutation(jobs);
            std::iota(permutation.begin(),permutation.end(),0);
            std::stable_partition(permutation.begin(),permutation.end(),[&](int j) { return rank[j]<counts[a]; });
            lists[a]=lists[a+1]=storage.copy(permutation);
        }
    }
};

struct Branch {
    cudaStream_t side{};
    cudaEvent_t fork{}, done{};

    Branch() {
        check(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    }
    Branch(const Branch&) = delete;
    ~Branch() { cudaEventDestroy(done); cudaEventDestroy(fork); cudaStreamDestroy(side); }

    void attention(int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t s,
                   const Selection& selection, Stamp* stamps = nullptr) const {
        if (a == Native) {
            if (stamps) check(launch_b200_tail_helpers(p,t,0,false,false,stamps,s));
            else attend(RowOwnerOut,p,t,s);
            return;
        }
        check(cudaEventRecord(fork,s));
        check(cudaStreamWaitEvent(side,fork,0));
        // The selected long jobs can start immediately. The independent bulk grid
        // preserves the native attention geometry for all remaining jobs.
        auto launch = [&](bool selected, cudaStream_t stream) {
            if (selection.lists[a]) check(launch_b200_tail_helpers_list(p,t,selection.counts[a],selected,
                                is_split(a),selection.lists[a],stamps,stream));
            else check(launch_b200_tail_helpers(p,t,caps[a],selected,is_split(a),stamps,stream));
        };
        launch(true,side);
        check(cudaEventRecord(done,side));
        launch(false,s);
        check(cudaStreamWaitEvent(s,done,0));
    }
};

bool print_accuracy(int a, const SublayerCheck& c, const visit_check::Tensor& tensor, bool residual) {
    const std::string name(tensor.name);
    bool pass = c.nonfinite == 0;
    if (!is_split(a) || name == "q" || name == "k" || name == "v" ||
        name == "ln1" || name == "mean1" || name == "rstd1") {
        pass &= c.mismatched == 0;
    } else if (name == "lse") {
        pass &= c.worst_relative_l2 < 1.e-5 && max_sublayer_error(c) < 1.e-4;
    } else if (name == "mean2" || name == "rstd2") {
        pass &= max_sublayer_error(c) < .001f && c.worst_relative_l2 < .005;
    } else {
        // Independently normalized halves round BF16 probabilities differently.
        pass &= c.worst_relative_l2 < .005 && max_sublayer_error(c) < .04f;
        if (residual) pass &= c.worst_update_relative_l2 < .005;
    }
    std::cout << "{\"different\":" << c.mismatched << ",\"nonfinite\":" << c.nonfinite
              << ",\"max_abs\":" << max_sublayer_error(c) << ",\"worst_relative_l2\":" << c.worst_relative_l2;
    if (residual) std::cout << ",\"worst_update_relative_l2\":" << c.worst_update_relative_l2;
    std::cout << ",\"pass\":" << (pass ? "true" : "false") << '}';
    return pass;
}

__global__ void gather_selected_heads(const Bf* tensor, Bf* packed, int count, const int* list) {
    for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < count*128*head_dim; i += blockDim.x*gridDim.x) {
        const int index=i/(128*head_dim), job=list ? list[index] : index;
        const int bh=job%(batch*heads), q=seq-128*(1+job/(batch*heads))+(i/head_dim)%128;
        packed[i] = tensor[((bh/heads*seq+q)*heads+bh%heads)*head_dim + i%head_dim];
    }
}

bool check_attention(Workload& w, const Graphs& att, cudaStream_t s, const Selection& selection) {
    constexpr int max_cap = caps[Split128], per_tile = 128*head_dim;
    auto* ref = w.storage.alloc<Bf>(max_cap*per_tile);
    auto* candidate = w.storage.alloc<Bf>(max_cap*per_tile);
    auto* stats = w.storage.alloc<Stats>(1);
    bool pass = true;
    std::cout << ",\"selected_attention\":{";
    for (int a : {Split16,Split128}) {
        SublayerCheck check_rows{};
        for (int i = 0; i < inputs; ++i) {
            auto& p = w.cases[i];
            check(cudaGraphLaunch(att[Native][i].exec,s));
            gather_selected_heads<<<256,128,0,s>>>(p.attn,ref,selection.counts[a],selection.lists[a]);
            check(cudaGraphLaunch(att[a][i].exec,s));
            gather_selected_heads<<<256,128,0,s>>>(p.attn,candidate,selection.counts[a],selection.lists[a]);
            check(cudaGetLastError());
            check(cudaMemsetAsync(stats,0,sizeof(Stats),s));
            visit_check::compare<<<256,128,0,s>>>(ref,candidate,selection.counts[a]*per_tile,nullptr,stats);
            Stats h{};
            check(cudaGetLastError());
            check(cudaMemcpyAsync(&h,stats,sizeof(h),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            check_rows.observe(h);
        }
        const bool ok = !check_rows.nonfinite && check_rows.worst_relative_l2 < .008 &&
                        max_sublayer_error(check_rows) < .02f;
        std::cout << (a==Split16 ? "\"" : ",\"") << selection.labels[a] << "\":{\"worst_relative_l2\":"
                  << check_rows.worst_relative_l2 << ",\"max_abs\":" << max_sublayer_error(check_rows)
                  << ",\"nonfinite\":" << check_rows.nonfinite << ",\"pass\":" << (ok ? "true" : "false") << '}';
        pass &= ok;
    }
    // Closed-form causal answer checks the split boundary and mask independently
    // of agreement with the native kernel. Run after all timed random fixtures.
    const auto p = w.cases[0];
    Expected analytic{w.storage.alloc<Bf>(elements), w.storage.alloc<float>(lse_size)};
    uniform_scores<<<512,256,0,s>>>(p,analytic);
    check(cudaGetLastError());
    auto* pair = w.storage.alloc<Stats>(2);
    std::cout << "},\"analytic\":{";
    for (int a : arms) {
        check(cudaMemsetAsync(pair,0,2*sizeof(Stats),s));
        poison(p,w.tape,s);
        check(cudaGraphLaunch(att[a][0].exec,s));
        compare(p,w.tape,analytic,pair,s);
        PairStats h{};
        check(cudaMemcpyAsync(h.data(),pair,sizeof(h),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        const bool ok = !h[0].nonfinite && !h[1].nonfinite && max_sublayer_error(h[0]) <= .004f &&
                        max_sublayer_error(h[1]) <= 1.e-4f;
        std::cout << (a ? ",\"" : "\"") << selection.labels[a] << "\":{\"attn_max_abs\":" << max_sublayer_error(h[0])
                  << ",\"lse_max_abs\":" << max_sublayer_error(h[1]) << ",\"pass\":" << (ok ? "true" : "false") << '}';
        pass &= ok;
    }
    std::cout << '}';
    return pass;
}

bool print_trace(int a, const std::vector<Stamp>& raw, const Selection& selection) {
    Stamp first = ~Stamp{0}, last = 0;
    int bad = 0;
    for (int j=0; j<jobs; ++j) {
        const auto* v = &raw[6*j];
        const bool split = is_split(a) && selection.rank[j] < selection.counts[a];
        const bool valid = v[0] && v[4]>=v[0] && (split ?
            v[1]>=v[0] && v[2] && v[3]>=v[2] && v[5]>=std::max(v[1],v[3]) && v[4]>=v[5] :
            !v[1] && !v[2] && !v[3] && !v[5]);
        if (!valid) { ++bad; continue; }
        first = std::min(first,split ? std::min(v[0],v[2]) : v[0]);
        last = std::max(last,v[4]);
    }
    std::cout << "{\"invalid_records\":" << bad;
    if (bad) { std::cout << '}'; return false; }
    std::cout << ",\"grid_span_ns\":" << last-first;
    std::array<int,jobs> finish_order{};
    std::iota(finish_order.begin(),finish_order.end(),0);
    std::stable_sort(finish_order.begin(),finish_order.end(),[&](int l,int r) { return raw[6*l+4]>raw[6*r+4]; });
    if (!selection.ranked.empty()) {
        std::cout << ",\"latest_job\":" << finish_order.front() << ",\"latest_end_by_query_base_ns\":[";
        for (int q=0; q<seq/128; ++q) {
            const int begin=(seq/128-1-q)*batch*heads;
            Stamp end=0;
            for (int j=begin; j<begin+batch*heads; ++j) end=std::max(end,raw[6*j+4]);
            std::cout << (q ? "," : "") << end-first;
        }
        std::cout << ']';
    }
    for (int n : {16,selection.counts[Control128]}) {
        std::vector<Stamp> durations,merge,wait;
        Stamp selected_last=0, others_last=0;
        int top_coverage=0;
        for (int j=0; j<jobs; ++j) {
            const auto* v = &raw[6*j];
            top_coverage += j<n && selection.rank[finish_order[j]]<n;
            if (selection.rank[j] >= n) { others_last=std::max(others_last,v[4]); continue; }
            const bool split = is_split(a) && selection.rank[j]<selection.counts[a];
            durations.push_back(v[4]-(split ? std::min(v[0],v[2]) : v[0]));
            selected_last=std::max(selected_last,v[4]);
            if (split) { merge.push_back(v[4]-v[5]); wait.push_back(v[5]-v[1]); }
        }
        auto mid = [](std::vector<Stamp>& data) -> double {
            std::sort(data.begin(),data.end());
            return (data[(data.size()-1)/2]+data[data.size()/2])*.5;
        };
        std::cout << ",\"first" << n << "\":{\"selected_median_ns\":" << mid(durations)
                  << ",\"selected_max_ns\":" << durations.back() << ",\"selected_end_ns\":" << selected_last-first
                  << ",\"remaining_end_ns\":" << others_last-first;
        if (!selection.ranked.empty()) std::cout << ",\"covered_latest_n\":" << top_coverage
            << ",\"includes_last_finish\":" << (selected_last==last ? "true" : "false");
        if (!merge.empty()) std::cout << ",\"merge_median_ns\":" << mid(merge)
                                      << ",\"owner_wait_median_ns\":" << mid(wait);
        std::cout << '}';
    }
    std::cout << '}';
    return true;
}

int run(bool finishers = false) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    Branch branch;
    Selection selection;
    cudaStream_t s{};
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::SlicesPrefetch4));
    check(configure_b200_tail_helpers());
    for (int i=0; i<inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn=w.storage.alloc<Bf>(elements); p.mid=w.storage.alloc<float>(elements);
        }
        project_qkv(RowOwnerOut,p,w.tape,s);
    }
    Graphs full,att,traced;
    auto* stamps = w.storage.alloc<Stamp>(6*jobs);
    std::vector<Stamp> raw(6*jobs);
    if (finishers) {
        // Warm the traced native kernel and select once, before capturing any candidate.
        auto trace_native = [&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
            branch.attention(a,p,t,st,selection,stamps);
        };
        Graphs calibration_graph;
        capture(calibration_graph,w,{Native},trace_native,1,s);
        std::array<std::vector<Stamp>,5> calibration;
        for (auto& trial : calibration) {
            trial.resize(raw.size());
            check(cudaMemsetAsync(stamps,0,raw.size()*sizeof(Stamp),s));
            check(cudaGraphLaunch(calibration_graph[Native][0].exec,s));
            check(cudaMemcpyAsync(trial.data(),stamps,raw.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
        }
        selection.fit(w.storage,calibration);
    }
    auto attention = [&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        branch.attention(a,p,t,st,selection);
    };
    auto visit = [&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        project_qkv(RowOwnerOut,p,t,st);
        branch.attention(a,p,t,st,selection);
        project_out(RowOwnerOut,p,t,st);
        mlp_pipe_bench::mlp(mlp_pipe_bench::ResidualPrefetch4,p,t,st);
    };
    for (int a : arms) {
        const auto n = a == Native ? 1 : 2;
        capture(att,w,{a},attention,n,s);
        capture(full,w,{a},visit,n+3,s);
        capture(traced,w,{a},[&](int arm,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
            branch.attention(arm,p,t,st,selection,stamps);
        },n,s);
    }
    const int first = finishers ? 1 : 0;
    const auto f1=measure(full,arms,s,first), a1=measure(att,arms,s,first);
    const auto f2=measure(full,arms,s,first), a2=measure(att,arms,s,first);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount
              << ",\"validation_reference\":\"two_independent_batch16_original_slice_visits\",\"graph_nodes\":{";
    for (int a : arms) std::cout << (a ? ",\"" : "\"") << selection.labels[a] << "\":{\"attention\":" << att[a][0].nodes
                                 << ",\"full\":" << full[a][0].nodes << '}';
    std::cout << '}';
    if (finishers) {
        std::cout << ",\"calibration\":{\"fixture\":0,\"samples\":5,\"criterion\":\"smallest_median_ns_before_final_tile_end\","
                     "\"timed_fixtures\":[1,2,3],\"ranked_first64\":[";
        for (int i=0; i<64; ++i) std::cout << (i ? "," : "") << selection.ranked[i];
        std::cout << "]}";
    }
    auto print_times = [&](const char* name,const Times& times) {
        std::cout << ",\"" << name << "\":{";
        for (int a : arms) {
            std::cout << (a ? ",\"" : "\"") << selection.labels[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    print_times("timing",f1); print_times("attention_timing",a1);
    print_times("confirmation_timing",f2); print_times("confirmation_attention_timing",a2);
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,selection.labels,mlp_batch_bench::reference,true,nullptr,print_accuracy);
    std::cout << ",\"trace\":{";
    for (int a : arms) {
        std::cout << (a ? ",\"" : "\"") << selection.labels[a] << "\":[";
        for (int i=0; i<inputs; ++i) {
            check(cudaMemsetAsync(stamps,0,raw.size()*sizeof(Stamp),s));
            check(cudaGraphLaunch(traced[a][i].exec,s));
            check(cudaMemcpyAsync(raw.data(),stamps,raw.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            if (i) std::cout << ',';
            pass &= print_trace(a,raw,selection);
        }
        std::cout << ']';
    }
    std::cout << '}';
    pass &= check_attention(w,att,s,selection);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 2;
}
}  // namespace tail_helper_bench
