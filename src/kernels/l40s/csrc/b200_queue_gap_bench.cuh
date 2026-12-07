// Included inside the forward benchmark's anonymous namespace.
namespace queue_gap_bench {
using Stamp = unsigned long long;
constexpr int blocks = 296, tiles = rows / 64, jobs = tiles * 2;
enum Arm { Baseline, Ordinary, Stages, BaselineTrace, OrdinaryTrace };
const mlp_pipe_bench::Names labels{"baseline", "ordinary_296", "queued_stages", "baseline_trace", "ordinary_trace"};

template<size_t N>
std::vector<Stamp> read_trace(const Stamp* ptr, cudaStream_t stream) {
    std::vector<Stamp> host(N);
    check(cudaMemcpyAsync(host.data(), ptr, N * sizeof(Stamp), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return host;
}

void print_distribution(std::vector<Stamp> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    if (!n) throw std::runtime_error("Empty queue trace sample");
    std::cout << "{\"count\":" << n << ",\"mean_ns\":" << std::accumulate(values.begin(), values.end(), 0.) / n
              << ",\"median_ns\":" << (values[n / 2] + values[(n - 1) / 2]) / 2.
              << ",\"p90_ns\":" << values[(9*n - 1) / 10] << ",\"max_ns\":" << values.back() << '}';
}

void print_trace(const std::vector<Stamp>& tasks, const std::vector<Stamp>& workers,
                 const std::vector<Stamp>& ready, const std::vector<Stamp>& ref_attention,
                 const std::vector<Stamp>& ref_projection) {
    enum Component { Startup, ClaimAndDispatch, AttentionBody, ProjectionBody, RetirementClaim, Exit, Components };
    const std::array<const char*, Components> names{
        "startup", "successful_claim_dispatch", "attention_body", "projection_body", "terminal_claim", "exit"};
    using Parts = std::array<Stamp, Components>;
    std::array<Parts, blocks> per_worker{};
    std::array<std::vector<Stamp>, seq/128 + 1> ref_body, body;
    std::vector<Stamp> claims, retirements, ready_lag, arrivals, finishes;
    std::vector<std::array<Stamp,4>> resident(blocks);
    std::array<Stamp,2> first{~0ull,~0ull}, last{}, ref_first{~0ull,~0ull}, ref_last{};
    size_t last_worker = 0;
    Stamp earliest = ~0ull, latest = 0;
    int projected_before_last_head = 0;
    Stamp last_head = 0;
    for (int j = 0; j < tiles; ++j)
        last_head = std::max(last_head, *std::max_element(&ready[5*j], &ready[5*j]+heads));
    for (int j = 0; j < tiles; ++j) {
        const Stamp* r = &ready[5*j];
        const Stamp published = *std::max_element(r,r+heads);
        if (std::find(r,r+heads,0ull) != r+heads || r[heads] < published)
            throw std::runtime_error("Missing or out-of-order tile readiness stamps");
        ready_lag.push_back(r[heads]-published);
        projected_before_last_head += r[heads] < last_head;
    }
    for (int b = 0; b < blocks; ++b) {
        const Stamp* w = &workers[6*b];
        if (!w[0] || !std::is_sorted(w,w+5)) throw std::runtime_error("Incomplete worker trace");
        earliest = std::min(earliest,w[0]);
        if (w[4] > latest) { latest = w[4]; last_worker = b; }
        per_worker[b][Startup] = w[1]-w[0];
        per_worker[b][RetirementClaim] = w[3]-w[2];
        per_worker[b][Exit] = w[4]-w[3];
        retirements.push_back(w[3]-w[2]);
        arrivals.push_back(w[0]);
        finishes.push_back(w[4]);
        resident[b] = {w[5],w[0],w[5],w[4]};
    }
    for (int id = 0; id < jobs+tiles; ++id) {
        const auto* t = &tasks[4*id];
        const bool projection = id >= jobs;
        const auto* ref = projection ? &ref_projection[2*(id-jobs)] : &ref_attention[id*2];
        if (!t[0] || !std::is_sorted(t,t+3) || t[3] >= blocks || !ref[0] || ref[1] < ref[0])
            throw std::runtime_error("Missing/reversed queue or standalone task stamps");
        // Jobs are dispatched in descending causal length. Index zero is reserved for Wo.
        const int group = projection ? 0 : seq/128 - id/(batch*heads);
        body[group].push_back(t[2]-t[1]);
        ref_body[group].push_back(ref[1]-ref[0]);
        first[projection] = std::min(first[projection],t[1]);
        last[projection] = std::max(last[projection],t[2]);
        ref_first[projection] = std::min(ref_first[projection],ref[0]);
        ref_last[projection] = std::max(ref_last[projection],ref[1]);
        claims.push_back(t[1]-t[0]);
        per_worker[t[3]][ClaimAndDispatch] += t[1]-t[0];
        per_worker[t[3]][projection ? ProjectionBody : AttentionBody] += t[2]-t[1];
    }
    std::cout << "{\"worker_envelope_ns\":" << latest-earliest << ",\"occupancy\":";
    if (!head_handoff_bench::print_queue_residency_report(resident[0].data(),blocks))
        throw std::runtime_error("Invalid queue trace residency");
    std::cout << ",\"successful_claim_dispatch\":";
    print_distribution(claims);
    std::cout << ",\"terminal_claim\":";
    print_distribution(retirements);
    std::cout << ",\"latest_head_publish_to_projection_read\":";
    print_distribution(ready_lag);
    std::cout << ",\"projections_started_before_last_head\":" << projected_before_last_head
              << ",\"first_to_last_worker_entry_ns\":" << *std::max_element(arrivals.begin(),arrivals.end())-earliest
              << ",\"first_to_last_worker_exit_ns\":" << latest-*std::min_element(finishes.begin(),finishes.end())
              << ",\"earliest_job_start_to_latest_end_ns\":{";
    for (int i = 0; i < 2; ++i)
        std::cout << (i ? ",\"projection\":{" : "\"attention\":{")
                  << "\"mixed\":" << last[i]-first[i] << ",\"separate\":" << ref_last[i]-ref_first[i] << '}';
    std::cout << "},\"mixed_first_projection_minus_last_attention_end_ns\":"
              << static_cast<long long>(first[1])-static_cast<long long>(last[0])
              << ",\"separate_first_projection_minus_last_attention_end_ns\":"
              << static_cast<long long>(ref_first[1])-static_cast<long long>(ref_last[0])
              << ",\"task_body_by_visible_key_tiles\":{";
    for (size_t group = 0; group < body.size(); ++group) {
        std::cout << (group ? ",\"" + std::to_string(2*group) + "\"" : "\"projection\"") << ":{\"mixed\":";
        print_distribution(body[group]);
        std::cout << ",\"separate\":";
        print_distribution(ref_body[group]);
        std::cout << '}';
    }
    std::cout << "},\"summed_block_ns\":{";
    Parts totals{};
    for (const auto& parts : per_worker)
        for (int j = 0; j < Components; ++j) totals[j] += parts[j];
    Stamp covered = 0;
    for (int b = 0; b < blocks; ++b) covered += workers[6*b+4]-workers[6*b];
    auto print_parts = [&](const Parts& parts, Stamp envelope) {
        for (int j = 0; j < Components; ++j)
            std::cout << (j ? ",\"" : "\"") << names[j] << "\":" << parts[j];
        std::cout << ",\"other_between_stamps\":" << static_cast<long long>(envelope) -
                     static_cast<long long>(std::accumulate(parts.begin(),parts.end(),0ull));
    };
    print_parts(totals,covered);
    const Stamp* closing = &workers[6*last_worker];
    std::cout << "},\"last_worker\":{\"id\":" << last_worker
              << ",\"entry_after_first_worker_ns\":" << closing[0]-earliest << ",\"durations_ns\":{";
    print_parts(per_worker[last_worker],closing[4]-closing[0]);
    std::cout << "}}}";
}

int run(const std::string& profile = {}) {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device,0));
    if (!std::strstr(device.name,"B200") || device.multiProcessorCount != blocks/2)
        throw std::runtime_error("Queue gap benchmark expects a 148-SM B200");
    Workload w;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_queue_residency());
    check(configure_b200_queue_gap());
    check(configure_b200_gap_reference());
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        project_qkv(RowOwnerOut,p,w.tape,stream);
    }
    auto* scratch = w.storage.alloc<unsigned>(b200_global_queue_scratch_words(tiles));
    constexpr int task_words = 4*(jobs+tiles), worker_words = 6*blocks, ready_words = 7*tiles;
    auto* tasks = w.storage.alloc<Stamp>(task_words);
    auto* workers = w.storage.alloc<Stamp>(worker_words);
    auto* ready = w.storage.alloc<Stamp>(ready_words);
    auto* reference = w.storage.alloc<Stamp>(2*(jobs+tiles));
    const std::vector<int> clean{Baseline,Ordinary,Stages}, all{Baseline,Ordinary,Stages,BaselineTrace,OrdinaryTrace};
    auto stage = [&](int arm, bool projection, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        if (arm == Stages) check(launch_b200_queue_gap_stage(p,t,st,blocks,scratch,projection));
        else if (projection) project_out(RowOwnerOut,p,t,st);
        else attend(RowOwnerOut,p,t,st);
    };
    auto pair = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        if (arm == Ordinary) check(launch_b200_queue_residency(p,t,st,blocks,false,scratch));
        else if (arm == OrdinaryTrace) check(launch_b200_queue_gap(p,t,st,blocks,scratch,tasks,workers,ready));
        else if (arm == BaselineTrace) {
            check(b200_gap_reference_attention(p,t,reference,st));
            check(b200_gap_reference_projection(p,reference+2*jobs,st));
        } else {
            stage(arm,false,p,t,st);
            stage(arm,true,p,t,st);
        }
    };
    if (!profile.empty()) {
        const auto found = std::find_if(clean.begin(),clean.end(),[&](int arm) { return profile == labels[arm]; });
        if (found == clean.end()) throw std::runtime_error("Unknown queue gap profile arm: " + profile);
        for (int warm = 0; warm < 4; ++warm)
            for (const auto& p : w.cases) pair(*found,p,w.tape,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        pair(*found,w.cases[0],w.tape,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(stream));
        return 0;
    }
    auto visit = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        project_qkv(RowOwnerOut,p,t,st);
        pair(arm,p,t,st);
        mlp_pipe_bench::mlp(mlp_pipe_bench::Slices,p,t,st);
    };
    Graphs full, pairs, isolated_attention, isolated_projection;
    for (int a : all) {
        const size_t nodes = a == Stages ? 4 : 2;
        capture(full,w,{a},visit,nodes+2,stream);
        capture(pairs,w,{a},pair,nodes,stream);
    }
    for (int a : {Baseline,Stages}) {
        auto only = [&](bool projection, Graphs& graphs) {
            capture(graphs,w,{a},[&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
                stage(arm,projection,p,t,st);
            }, a == Stages ? 2 : 1, stream);
        };
        only(false,isolated_attention);
        only(true,isolated_projection);
    }
    const auto full_time = measure(full,clean,stream);
    const auto pair_time = measure(pairs,all,stream);
    const auto attention_time = measure(isolated_attention,{Baseline,Stages},stream);
    const auto projection_time = measure(isolated_projection,{Baseline,Stages},stream);
    const auto confirm = measure(full,clean,stream);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"fixture_count\":" << inputs << ",\"blocks\":" << blocks;
    auto times = [&](const char* key, const Times& samples, const std::vector<int>& selected) {
        std::cout << ",\"" << key << "\":{";
        for (int a : selected) {
            std::cout << (a == selected.front() ? "\"" : ",\"") << labels[a] << "\":";
            print_samples(samples[a]);
        }
        std::cout << '}';
    };
    times("timing",full_time,clean);
    times("confirmation_timing",confirm,clean);
    times("pair_timing",pair_time,all);
    times("isolated_attention_timing",attention_time,{Baseline,Stages});
    times("isolated_projection_timing",projection_time,{Baseline,Stages});
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w,full,stream,all,labels,visit,true);
    pass &= head_handoff_bench::stress_projection(w,pairs,labels,{Ordinary,Stages},stream);
    std::cout << ",\"resources\":{";
    for (bool traced : {false,true}) {
        int capacity = 0;
        cudaFuncAttributes attr{};
        if (traced) check(b200_queue_gap_resources(&capacity,&attr));
        else check(b200_queue_residency_resources(false,&capacity,&attr));
        std::cout << (traced ? ",\"trace\":{" : "\"timed\":{") << "\"blocks_per_sm\":" << capacity
                  << ",\"registers_per_thread\":" << attr.numRegs << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                  << ",\"local_bytes_per_thread\":" << attr.localSizeBytes << '}';
    }
    std::cout << "},\"trace_by_fixture\":[";
    for (int i = 0; i < inputs; ++i) {
        check(cudaMemsetAsync(tasks,0,task_words*sizeof(Stamp),stream));
        check(cudaMemsetAsync(workers,0,worker_words*sizeof(Stamp),stream));
        check(cudaMemsetAsync(ready,0,ready_words*sizeof(Stamp),stream));
        check(cudaMemsetAsync(reference,0,2*(jobs+tiles)*sizeof(Stamp),stream));
        // Give each trace the predecessor and intermediate state of a full forward visit.
        project_qkv(RowOwnerOut,w.cases[i],w.tape,stream);
        pair(BaselineTrace,w.cases[i],w.tape,stream);
        project_qkv(RowOwnerOut,w.cases[i],w.tape,stream);
        pair(OrdinaryTrace,w.cases[i],w.tape,stream);
        if (i) std::cout << ',';
        print_trace(read_trace<task_words>(tasks,stream),read_trace<worker_words>(workers,stream),
                    read_trace<ready_words>(ready,stream),read_trace<2*jobs>(reference,stream),
                    read_trace<2*tiles>(reference+2*jobs,stream));
    }
    std::cout << "],\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(stream));
    return pass ? 0 : 1;
}
} // namespace queue_gap_bench
