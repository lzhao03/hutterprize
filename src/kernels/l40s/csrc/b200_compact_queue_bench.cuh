// Included in the attention benchmark's anonymous namespace.
namespace compact_queue_bench {
enum Arm { Baseline, Direct, BatchGate, Ready, Retire, Indexed };
const std::vector<int> policies{BatchGate,Ready,Retire,Indexed};
constexpr mlp_pipe_bench::Names names{"baseline","compact_direct","batch_gate","ready_queue","retire_empty","indexed_ready"};
using Stamp = unsigned long long;
constexpr int tiles = rows/64, jobs = rows/128*heads;

CompactQueuePolicy policy(int arm) {
    return arm == BatchGate ? CompactQueuePolicy::BatchGate :
        arm == Ready ? CompactQueuePolicy::ReadyQueue :
        arm == Retire ? CompactQueuePolicy::RetireEmpty : CompactQueuePolicy::IndexedReady;
}

bool print_trace(const std::vector<Stamp>& data, int workers, bool gated) {
    const auto* owners = data.data()+5*tiles;
    const auto* attention = owners+2*tiles;
    const auto* resident = attention+4*jobs;
    std::vector<Stamp> intervals(4*jobs), lags;
    int invalid = 0, early = 0, other_block = 0, other_sm = 0;
    Stamp first_attention = ~Stamp{0}, last_attention = 0, last_head = 0;
    Stamp first_projection = ~Stamp{0}, last_projection = 0, last_worker = 0;
    for (int w = 0; w < workers; ++w) last_worker = std::max(last_worker,resident[4*w+3]);
    for (int job = 0; job < jobs; ++job) {
        const auto* a = attention + 4*job;
        const auto owner = a[1];
        intervals[4*job] = intervals[4*job+2] = a[0];
        intervals[4*job+1] = a[2];
        intervals[4*job+3] = a[3];
        first_attention = std::min(first_attention,a[2]);
        last_attention = std::max(last_attention,a[3]);
        if (!owner || owner > unsigned(workers)) { ++invalid; continue; }
        const auto* w = resident+4*(owner-1);
        if (a[0] != w[0] || a[2] < w[1] || a[3] > w[3] || a[2] > a[3]) ++invalid;
    }
    for (int tile = 0; tile < tiles; ++tile) {
        const auto* t = data.data()+5*tile;
        last_head = std::max(last_head,*std::max_element(t,t+heads));
        first_projection = std::min(first_projection,t[heads]);
        last_projection = std::max(last_projection,t[heads]);
    }
    for (int tile = 0; tile < tiles; ++tile) {
        const auto* t = data.data()+5*tile;
        const auto latest = *std::max_element(t,t+heads);
        const auto producer = owners[2*tile], consumer = owners[2*tile+1];
        if (!producer || producer > unsigned(workers) || !consumer || consumer > unsigned(workers) ||
            std::find(t,t+heads,0ull) != t+heads || t[heads] < latest) { ++invalid; continue; }
        const int sequence = tile/(seq/64), q = (tile%(seq/64))/2;
        const int group_job = ((seq/128-1-q)*batch + sequence)*heads;
        bool elected_head_ran_here = false;
        for (int h = 0; h < heads; ++h) {
            const Stamp* a = attention+4*(group_job+h);
            elected_head_ran_here |= a[1] == producer;
            invalid += t[h] < a[2] || t[h] > a[3];
        }
        const auto* destination = resident+4*(consumer-1);
        invalid += !elected_head_ran_here || t[heads] < destination[1] || t[heads] > destination[3];
        lags.push_back(t[heads]-latest);
        early += t[heads] < last_head;
        other_block += producer != consumer;
        other_sm += resident[4*(producer-1)] != destination[0];
    }
    if (gated && early) ++invalid;
    std::sort(lags.begin(),lags.end());
    std::cout << "{\"invalid_records\":" << invalid << ",\"worker_ctas\":" << workers
              << ",\"projections_on_other_cta\":" << other_block << ",\"projections_on_other_sm\":" << other_sm
              << ",\"projections_before_last_head\":" << early
              << ",\"first_projection_minus_last_head_ns\":" << static_cast<long long>(first_projection)-static_cast<long long>(last_head)
              << ",\"attention_body_span_ns\":" << last_attention-first_attention
              << ",\"projection_first_fetch_spread_ns\":" << last_projection-first_projection
              << ",\"latest_projection_first_fetch_to_last_worker_exit_ns\":" << last_worker-last_projection
              << ",\"mean_latest_head_to_projection_ns\":"
              << (lags.empty() ? 0. : std::accumulate(lags.begin(),lags.end(),0.)/lags.size())
              << ",\"p90_latest_head_to_projection_ns\":" << (lags.empty() ? 0ull : lags[(9*lags.size()-1)/10])
              << ",\"attention_residency\":";
    bool valid = last_head_bench::print_residency(intervals.data(),4,3,jobs);
    std::cout << ",\"block_residency\":";
    valid &= last_head_bench::print_residency(resident,4,3,workers);
    std::cout << '}';
    return valid && !invalid;
}

bool trace_queue(Workload& w,unsigned* scratch,cudaStream_t stream) {
    bool pass = true;
    std::cout << ",\"trace_by_arm\":{";
    for (int arm : policies) {
        const auto schedule = policy(arm);
        const int workers = b200_compact_queue_workers(schedule,tiles);
        std::vector<Stamp> host(b200_compact_queue_trace_words(schedule,tiles));
        auto* trace = w.storage.alloc<Stamp>(host.size());
        std::cout << (arm == BatchGate ? "\"" : ",\"") << names[arm] << "\":[";
        for (int i = 0; i < inputs; ++i) {
            const auto& p = w.cases[i];
            project_qkv(RowOwnerOut,p,w.tape,stream);
            check(cudaMemsetAsync(trace,0,host.size()*sizeof(Stamp),stream));
            check(launch_b200_compact_queue(p,w.tape,stream,schedule,scratch,trace));
            check(cudaMemcpyAsync(host.data(),trace,host.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if (i) std::cout << ',';
            pass &= print_trace(host,workers,arm == BatchGate);
        }
        std::cout << ']';
    }
    std::cout << '}';
    return pass;
}

int run(const std::string& profile = {}) {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device,0));
    if (!std::strstr(device.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_last_head());
    check(configure_b200_compact_queue());
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage,p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        project_qkv(RowOwnerOut,p,w.tape,stream);
    }
    auto* scratch = w.storage.alloc<unsigned>(b200_compact_queue_scratch_words(tiles));
    const std::vector<int> arms{Baseline,Direct,BatchGate,Ready,Retire,Indexed};
    auto pair = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        if (a == Baseline) {
            attend(RowOwnerOut,p,t,s);
            project_out(RowOwnerOut,p,t,s);
        } else if (a == Direct) check(launch_b200_last_head(p,t,s,scratch));
        else check(launch_b200_compact_queue(p,t,s,policy(a),scratch));
    };
    if (!profile.empty()) {
        const auto arm = std::find_if(arms.begin(),arms.end(),[&](int a){ return names[a] == profile; });
        if (arm == arms.end()) throw std::runtime_error("Unknown compact-queue profile arm: " + profile);
        for (int i = 0; i < 4; ++i)
            for (const auto& p : w.cases) pair(*arm,p,w.tape,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        pair(*arm,w.cases[0],w.tape,stream);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(stream));
        return 0;
    }
    auto visit = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        project_qkv(RowOwnerOut,p,t,s);
        pair(a,p,t,s);
        mlp_pipe_bench::mlp(mlp_pipe_bench::Slices,p,t,s);
    };
    Graphs full, pairs;
    for (int a : arms) {
        capture(pairs,w,{a},pair,2,stream);
        capture(full,w,{a},visit,4,stream);
    }
    auto print_times = [&](const char* key, const Times& times) {
        std::cout << ",\"" << key << "\":{";
        for (int a : arms) {
            std::cout << (a == arms.front() ? "\"" : ",\"") << names[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << device.multiProcessorCount;
    print_times("timing",measure(full,arms,stream));
    print_times("pair_timing",measure(pairs,arms,stream));
    print_times("confirmation_timing",measure(full,arms,stream));
    print_times("confirmation_pair_timing",measure(pairs,arms,stream));
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w,full,stream,arms,names,visit,true);
    pass &= head_handoff_bench::stress_projection(w,pairs,names,policies,stream);
    std::cout << ",\"resources\":{";
    for (int arm : policies) {
        std::cout << (arm == BatchGate ? "\"" : ",\"") << names[arm] << "\":{";
        for (bool traced : {false,true}) {
            cudaFuncAttributes attr{};
            int blocks = 0;
            check(b200_compact_queue_resources(policy(arm),traced,&attr,&blocks));
            std::cout << (traced ? ",\"trace\":{" : "\"timed\":{")
                      << "\"predicted_blocks_per_sm\":" << blocks << ",\"registers_per_thread\":" << attr.numRegs
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes << '}';
        }
        std::cout << '}';
    }
    std::cout << '}';
    pass &= trace_queue(w,scratch,stream);
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(stream));
    return pass ? 0 : 1;
}
} // namespace compact_queue_bench
