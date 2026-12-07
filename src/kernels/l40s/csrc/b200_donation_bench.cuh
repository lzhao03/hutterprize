namespace donation_bench {
enum Arm { Native, Gated, Donate4, Donate16 };
const std::vector<int> arms{Native, Gated, Donate4, Donate16};
constexpr mlp_pipe_bench::Names labels{"native", "gated16", "donate4", "donate16"};
constexpr int caps[]{0,0,4,16};
constexpr int claim_count = batch*heads, qtiles = rows/64, jobs = batch*heads*(seq/128);
static_assert(batch == 32 && seq == 1024 && heads == 4);
using Stamp = unsigned long long;

struct Schedule {
    std::array<cudaStream_t,2> producers{};
    std::array<cudaEvent_t,2> qkv_done{}, helper_done{};
    cudaEvent_t fork{}, clean{};

    Schedule() {
        check(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&clean,cudaEventDisableTiming));
        for (int g=0; g<2; ++g) {
            check(cudaStreamCreateWithFlags(&producers[g],cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&qkv_done[g],cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&helper_done[g],cudaEventDisableTiming));
        }
    }
    Schedule(const Schedule&) = delete;
    ~Schedule() {
        for (int g=0; g<2; ++g) {
            cudaEventDestroy(helper_done[g]); cudaEventDestroy(qkv_done[g]); cudaStreamDestroy(producers[g]);
        }
        cudaEventDestroy(clean); cudaEventDestroy(fork);
    }

    void pair(int arm, const H100Visit& p, const H100VisitTape& t, unsigned* claims, cudaStream_t s,
              Stamp* qtrace=nullptr, Stamp* atrace=nullptr) const {
        if (arm == Native) {
            project_qkv(RowOwnerOut,p,t,s);
            attend(RowOwnerOut,p,t,s);
            return;
        }
        const int cap = caps[arm];
        check(cudaEventRecord(fork,s));
        for (auto producer : producers) check(cudaStreamWaitEvent(producer,fork,0));
        // Independent reset node. Both half-batch QKV kernels are graph roots.
        if (cap) {
            check(cudaMemsetAsync(claims,0,claim_count*sizeof(unsigned),s));
            check(cudaEventRecord(clean,s));
        }
        for (int g=0; g<2; ++g) {
            const int row = g*rows/2, elem = row*width;
            auto half = p;
            auto tape = t;
            half.batch = batch/2; half.x += elem; half.q += elem; half.k += elem; half.v += elem;
            tape.ln1 += elem; tape.mean1 += row; tape.rstd1 += row;
            if (qtrace) check(launch_b200_native_qkv_donation_trace(half,tape,producers[g],qtrace+3*g*(qtiles/2)));
            else project_qkv(RowOwnerOut,half,tape,producers[g]);
            check(cudaEventRecord(qkv_done[g],producers[g]));
        }
        if (cap) {
            for (int g=0; g<2; ++g) {
                check(cudaStreamWaitEvent(producers[g],clean,0));
                check(launch_b200_attention_donation(p,t,cap,g,claims,atrace,producers[g]));
                check(cudaEventRecord(helper_done[g],producers[g]));
            }
        }
        // At the QKV join the bulk grid is free to race for any unclaimed job.
        for (auto event : qkv_done) check(cudaStreamWaitEvent(s,event,0));
        if (cap) {
            check(launch_b200_attention_donation(p,t,cap,-1,claims,atrace,s));
            for (auto event : helper_done) check(cudaStreamWaitEvent(s,event,0));
        } else attend(RowOwnerOut,p,t,s);
    }
};

bool print_donation_trace(const std::vector<Stamp>& q, const std::vector<Stamp>& att,
                          const std::vector<unsigned>& claims, int cap) {
    int invalid = 0, bad_dependencies = 0, helpers = 0;
    std::array<Stamp,2> group_end{};
    Stamp bulk_start = ~Stamp{0};
    for (int i=0; i<qtiles; ++i) {
        const Stamp start=q[3*i], end=q[3*i+1];
        invalid += !start || end < start;
        auto& last = group_end[i/(qtiles/2)];
        last = std::max(last,end);
    }
    const Stamp all_qkv = std::max(group_end[0],group_end[1]);
    for (int j=0; j<jobs; ++j) {
        const auto start=att[2*j], end=att[2*j+1];
        invalid += !start || end < start;
        // Only the longest query group has mapped claim words. Within each half,
        // the helper enumerates the first head of every sequence before head 1.
        const bool candidate = j < claim_count && (j%heads)*16 + (j/heads)%16 < cap;
        const unsigned owner = j < claim_count ? claims[j] : 0;
        invalid += candidate ? (owner != 1 && owner != 2) : owner != 0;
        if (owner == 2) {
            ++helpers;
            bad_dependencies += start < group_end[j/(claim_count/2)];
        } else {
            bulk_start = std::min(bulk_start,start);
            bad_dependencies += start < all_qkv;
        }
    }
    int start_before_qkv=0, finish_before_qkv=0, start_before_bulk=0, finish_before_bulk=0;
    for (int j=0; j<claim_count; ++j) if (claims[j] == 2) {
        start_before_qkv += att[2*j] < all_qkv;
        finish_before_qkv += att[2*j+1] < all_qkv;
        start_before_bulk += att[2*j] < bulk_start;
        finish_before_bulk += att[2*j+1] < bulk_start;
    }
    std::cout << "{\"helper_wins\":" << helpers << ",\"bulk_candidate_wins\":" << 2*cap-helpers
              << ",\"helper_starts_before_last_qkv\":" << start_before_qkv
              << ",\"helper_finishes_before_last_qkv\":" << finish_before_qkv
              << ",\"helper_starts_before_bulk\":" << start_before_bulk
              << ",\"helper_finishes_before_bulk\":" << finish_before_bulk
              << ",\"qkv_group_finish_gap_ns\":" << all_qkv-std::min(group_end[0],group_end[1])
              << ",\"invalid_records\":" << invalid << ",\"dependency_violations\":" << bad_dependencies << '}';
    return !invalid && !bad_dependencies;
}

int run() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    Schedule schedule;
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::SlicesPrefetch4));
    check(configure_b200_attention_donation());
    for (int i=1; i<inputs; ++i) {
        auto& p=w.cases[i]; allocate_qkv(w.storage,p);
        p.attn=w.storage.alloc<Bf>(elements); p.mid=w.storage.alloc<float>(elements);
    }
    auto* claims=w.storage.alloc<unsigned>(claim_count);
    auto pair=[&](int a, const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        schedule.pair(a,p,t,claims,st);
    };
    auto visit=[&](int a, const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        pair(a,p,t,st); project_out(RowOwnerOut,p,t,st);
        mlp_pipe_bench::mlp(mlp_pipe_bench::ResidualPrefetch4,p,t,st);
    };
    Graphs pairs, full;
    for (int a : arms) {
        std::cerr << "Warming up and capturing " << labels[a] << std::endl;
        const size_t n= a==Native ? 2 : a==Gated ? 3 : 6;
        capture(pairs,w,{a},pair,n,s);
        capture(full,w,{a},visit,n+2,s);
    }
    const auto first=measure(full,arms,s), first_pair=measure(pairs,arms,s);
    const auto repeat=measure(full,arms,s), repeat_pair=measure(pairs,arms,s);
    std::cerr << "Checking outputs, tape and donation trace" << std::endl;
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount
              << ",\"validation_reference\":\"two_independent_batch16_original_slice_visits\",\"graph_nodes\":{";
    for (int a : arms) {
        size_t roots=0;
        check(cudaGraphGetRootNodes(pairs[a][0].graph,nullptr,&roots));
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":{\"pair\":" << pairs[a][0].nodes
                  << ",\"pair_roots\":" << roots << ",\"full\":" << full[a][0].nodes << '}';
    }
    std::cout << '}';
    auto print_times=[&](const char* name,const Times& times) {
        std::cout << ",\"" << name << "\":{";
        for (int a : arms) {
            std::cout << (a ? ",\"" : "\"") << labels[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    print_times("timing",first); print_times("pair_timing",first_pair);
    print_times("confirmation_timing",repeat); print_times("confirmation_pair_timing",repeat_pair);
    bool pass=mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,labels,mlp_batch_bench::reference,true);
    std::cout << ",\"stress\":{\"inputs\":" << inputs;
    pass &= mlp_pipe_bench::verify_mlp_outputs(w,full,s,arms,labels,mlp_batch_bench::reference,true);
    std::cout << "},\"resources\":{";
    for (bool helper : {false,true}) {
        int threads,shared,regs,active;
        check(b200_attention_donation_resources(helper,false,&threads,&shared,&regs,&active));
        std::cout << (helper ? ",\"helper\":{" : "\"bulk\":{") << "\"threads_per_block\":" << threads
                  << ",\"dynamic_shared_bytes\":" << shared << ",\"registers_per_thread\":" << regs
                  << ",\"occupancy_api_blocks_per_sm\":" << active << '}';
    }
    std::cout << "},\"native_qkv_trace\":";
    pass &= qkv_donation_trace::run(w,s,prop.multiProcessorCount);
    std::vector<Stamp> q(3*qtiles), att(2*jobs);
    std::vector<unsigned> ownership(claim_count);
    auto* qdev=w.storage.alloc<Stamp>(q.size());
    auto* adev=w.storage.alloc<Stamp>(att.size());
    Graphs traced;
    auto trace_pair=[&](int a,const H100Visit& p,const H100VisitTape& t,cudaStream_t st) {
        schedule.pair(a,p,t,claims,st,qdev,adev);
    };
    std::cout << ",\"donation_trace\":{";
    for (int a : {Donate4,Donate16}) {
        capture(traced,w,{a},trace_pair,6,s);
        std::cout << (a==Donate4 ? "\"" : ",\"") << labels[a] << "\":[";
        for (int i=0; i<inputs; ++i) {
            check(cudaMemsetAsync(qdev,0,q.size()*sizeof(Stamp),s));
            check(cudaMemsetAsync(adev,0,att.size()*sizeof(Stamp),s));
            check(cudaGraphLaunch(traced[a][i].exec,s));
            check(cudaMemcpyAsync(q.data(),qdev,q.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
            check(cudaMemcpyAsync(att.data(),adev,att.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
            check(cudaMemcpyAsync(ownership.data(),claims,ownership.size()*sizeof(unsigned),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            if (i) std::cout << ',';
            pass &= print_donation_trace(q,att,ownership,caps[a]);
        }
        std::cout << ']';
    }
    std::cout << "},\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 2;
}
}  // namespace donation_bench
