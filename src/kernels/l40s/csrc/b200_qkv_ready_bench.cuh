// Included after the batch-32 visit harness.
namespace qkv_ready_bench {
enum Arm { Native, Groups8, TileReady };
const std::vector<int> arms{Native,Groups8,TileReady};
constexpr mlp_pipe_bench::Names labels{"native","groups8","tile_ready"};
using Stamp = unsigned long long;
constexpr int qkv_tiles = rows/64, attention_tiles = batch*heads*(seq/128);
constexpr int trace_words = 2*(qkv_tiles+attention_tiles);

// Stamps are taken around each tile body on a separate, instrumented launch.
// The sum of times with both types live excludes gaps in either stage.
bool print_trace(const std::vector<Stamp>& trace) {
    struct Change { Stamp time; int qkv, attention; };
    std::vector<Change> changes;
    changes.reserve(trace_words);
    int invalid = 0, dependency_violations = 0;
    Stamp last_qkv = 0, first_attention = ~Stamp{0};
    for (int i=0; i<qkv_tiles+attention_tiles; ++i) {
        const Stamp start = trace[2*i], end = trace[2*i+1];
        if (!start || !end || end < start) { ++invalid; continue; }
        if (i < qkv_tiles) {
            last_qkv = std::max(last_qkv,end);
            changes.push_back({start,1,0});
            changes.push_back({end,-1,0});
        } else {
            const int job = i-qkv_tiles;
            const int sequence = job%(batch*heads)/heads;
            const int qgroup = seq/128-1-job/(batch*heads);
            const int first_tile = sequence*(seq/64);
            // Every K/V position through the end of this query tile is needed.
            for (int k=0; k<2*(qgroup+1); ++k)
                if (trace[2*(first_tile+k)+1] > start) { ++dependency_violations; break; }
            first_attention = std::min(first_attention,start);
            changes.push_back({start,0,1});
            changes.push_back({end,0,-1});
        }
    }
    std::sort(changes.begin(),changes.end(),[](const Change& a, const Change& b) {
        return a.time < b.time;
    });
    Stamp overlap = 0, previous = 0;
    int live_qkv = 0, live_attention = 0;
    for (const auto& change : changes) {
        if (live_qkv > 0 && live_attention > 0) overlap += change.time-previous;
        live_qkv += change.qkv;
        live_attention += change.attention;
        previous = change.time;
    }
    int started_early = 0, finished_early = 0;
    for (int i=qkv_tiles; i<qkv_tiles+attention_tiles; ++i) {
        started_early += trace[2*i] && trace[2*i] < last_qkv;
        finished_early += trace[2*i+1] && trace[2*i+1] < last_qkv;
    }
    const bool valid = !invalid && !dependency_violations && !live_qkv && !live_attention;
    std::cout << "{\"valid\":" << (valid ? "true" : "false") << ",\"invalid_tiles\":" << invalid
              << ",\"causal_dependency_violations\":" << dependency_violations
              << ",\"attention_started_before_last_qkv\":" << started_early
              << ",\"attention_finished_before_last_qkv\":" << finished_early
              << ",\"overlapping_tile_body_ns\":" << overlap
              << ",\"first_attention_minus_last_qkv_ns\":";
    if (first_attention == ~Stamp{0} || !last_qkv) std::cout << "null";
    else std::cout << static_cast<long long>(first_attention)-static_cast<long long>(last_qkv);
    std::cout << '}';
    return valid;
}

int run() {
    static_assert(batch == 32 && seq == 1024 && heads == 4);
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    qkv_ready_groups::Context groups;
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::SlicesPrefetch4));
    check(configure_b200_qkv_ready());
    for (int i=1; i<inputs; ++i) {
        auto& p = w.cases[i];
        allocate_qkv(w.storage,p);
        p.attn = w.storage.alloc<Bf>(elements);
        p.mid = w.storage.alloc<float>(elements);
    }
    const int scratch_words = b200_qkv_ready_scratch_words(batch);
    auto* scratch = w.storage.alloc<unsigned>(scratch_words);
    auto ready = [&](const H100Visit& p, const H100VisitTape& t, cudaStream_t st, Stamp* trace) {
        check(cudaMemsetAsync(scratch,0,scratch_words*sizeof(unsigned),st));
        check(launch_b200_qkv_ready(p,t,scratch,trace,st));
    };
    auto pair = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        if (a == TileReady) ready(p,t,st,nullptr);
        else if (a == Groups8) groups.pair(p,t,st);
        else {
            project_qkv(RowOwnerOut,p,t,st);
            attend(RowOwnerOut,p,t,st);
        }
    };
    auto visit = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        pair(a,p,t,st);
        project_out(RowOwnerOut,p,t,st);
        mlp_pipe_bench::mlp(mlp_pipe_bench::ResidualPrefetch4,p,t,st);
    };
    Graphs pairs, full;
    for (int a : arms) {
        std::cerr << "Warmup and capture " << labels[a] << std::endl;
        const size_t pair_nodes = a == Groups8 ? 8 : 2;
        capture(pairs,w,{a},pair,pair_nodes,s);
        capture(full,w,{a},visit,pair_nodes+2,s);
    }
    std::cerr << "Timing captured visits and QKV-attention pairs" << std::endl;
    const auto first = measure(full,arms,s);
    const auto isolated = measure(pairs,arms,s);
    const auto confirm = measure(full,arms,s);
    const auto confirm_pair = measure(pairs,arms,s);
    std::cerr << "Checking outputs, backward tape and tile-readiness trace" << std::endl;
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount
              << ",\"validation_reference\":\"two_independent_batch16_original_slice_visits\""
              << ",\"qkv_tiles\":" << qkv_tiles << ",\"attention_tiles\":" << attention_tiles
              << ",\"graph_nodes\":{";
    for (int a : arms) {
        size_t pair_roots=0, full_roots=0;
        check(cudaGraphGetRootNodes(pairs[a][0].graph,nullptr,&pair_roots));
        check(cudaGraphGetRootNodes(full[a][0].graph,nullptr,&full_roots));
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":{\"pair\":" << pairs[a][0].nodes
                  << ",\"pair_roots\":" << pair_roots << ",\"full\":" << full[a][0].nodes
                  << ",\"full_roots\":" << full_roots << '}';
    }
    std::cout << '}';
    auto print_times = [&](const char* field, const Times& times) {
        std::cout << ",\"" << field << "\":{";
        for (int a : arms) {
            std::cout << (a ? ",\"" : "\"") << labels[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    print_times("timing",first);
    print_times("pair_timing",isolated);
    print_times("confirmation_timing",confirm);
    print_times("confirmation_pair_timing",confirm_pair);
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,labels,mlp_batch_bench::reference,true);
    std::cout << ",\"tile_ready_resources\":{";
    for (bool traced : {false,true}) {
        int grid=0, threads=0, shared=0, regs=0, occupancy=0;
        check(b200_qkv_ready_resources(traced,&grid,&threads,&shared,&regs,&occupancy));
        std::cout << (traced ? ",\"traced\":{" : "\"timed\":{")
                  << "\"grid_blocks\":" << grid << ",\"threads_per_block\":" << threads
                  << ",\"dynamic_shared_bytes\":" << shared << ",\"registers_per_thread\":" << regs
                  << ",\"occupancy_api_blocks_per_sm\":" << occupancy << '}';
    }
    std::cout << "},\"tile_ready_trace\":[";
    auto* device_trace = w.storage.alloc<Stamp>(trace_words);
    std::vector<Stamp> host_trace(trace_words);
    for (int i=0; i<inputs; ++i) {
        check(cudaMemsetAsync(device_trace,0,trace_words*sizeof(Stamp),s));
        ready(w.cases[i],w.tape,s,device_trace);
        check(cudaMemcpyAsync(host_trace.data(),device_trace,trace_words*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        if (i) std::cout << ',';
        pass &= print_trace(host_trace);
    }
    std::cout << "],\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 2;
}
}  // namespace qkv_ready_bench
