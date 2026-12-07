// Included in the attention benchmark's anonymous namespace.
namespace two_visit_bench {
using Policy = two_visit_schedule::Policy;
struct Arm { const char* name; Policy policy; int sequences; };
constexpr std::array<Arm,9> designs{{
    {"native",Policy::Native,0},
    {"serial_2",Policy::Serial,2},{"gated_2",Policy::Gated,2},{"early_2",Policy::Early,2},
    {"serial_4",Policy::Serial,4},{"gated_4",Policy::Gated,4},{"early_4",Policy::Early,4},
    {"early_qkv_2",Policy::EarlyQkv,2},{"early_qkv_4",Policy::EarlyQkv,4},
}};
static_assert(designs.size() <= graph_capacity);

H100VisitTape allocate_tape(Storage& mem) {
    return {mem.alloc<Bf>(elements), mem.alloc<Bf>(elements), mem.alloc<Bf>(rows*expanded),
            mem.alloc<float>(rows), mem.alloc<float>(rows), mem.alloc<float>(rows), mem.alloc<float>(rows),
            mem.alloc<float>(lse_size)};
}

void allocate_intermediates(Storage& mem, H100Visit& p) {
    allocate_qkv(mem,p);
    p.attn = mem.alloc<Bf>(elements);
    p.mid = mem.alloc<float>(elements);
}

struct Visit {
    H100Visit p;
    H100VisitTape t;
};
using Pair = std::array<Visit,2>;
using Fixtures = std::array<Pair,inputs>;

Fixtures make_fixtures(Workload& w) {
    auto& mem = w.storage;
    H100Visit weights = w.cases[0];  // Shared RoPE tables, independent weights for visit two.
    weights.ln1_w = make_vector(mem,width,211,.05f,1); weights.ln1_b = make_vector(mem,width,212,.03f);
    weights.ln2_w = make_vector(mem,width,213,.05f,1); weights.ln2_b = make_vector(mem,width,214,.03f);
    weights.qkv_w = make_weight(mem,3*width,width,221); weights.out_w = make_weight(mem,width,width,222);
    weights.up_w = make_weight(mem,expanded,width,223); weights.down_w = make_weight(mem,width,expanded,224);
    weights.qkv_b = make_vector(mem,3*width,231,.04f); weights.out_b = make_vector(mem,width,232,.04f);
    weights.up_b = make_vector(mem,expanded,233,.04f); weights.down_b = make_vector(mem,width,234,.04f);
    Fixtures cases{};
    for (int i=0;i<inputs;++i) {
        auto& first = cases[i][0];
        first.p = w.cases[i];
        if (i) allocate_intermediates(mem,first.p);
        first.t = i ? allocate_tape(mem) : w.tape;
        auto& second = cases[i][1];
        second.p = weights;
        second.p.x = first.p.y;
        second.p.y = mem.alloc<float>(elements);
        allocate_intermediates(mem,second.p);
        second.t = allocate_tape(mem);
    }
    return cases;
}

bool verify(Storage& mem,const Fixtures& fixtures,const Graphs& graphs,cudaStream_t stream) {
    const int tensors = visit_check::ntensors;
    std::vector<Stats> host(inputs*designs.size()*2*tensors);
    const size_t host_bytes = host.size()*sizeof(Stats);
    auto* dev = mem.alloc<Stats>(host.size());
    check(cudaMemsetAsync(dev,0,host_bytes,stream));
    std::vector<void*> saved(2*tensors);
    auto sample_index = [&](size_t input,size_t arm,int visit,int tensor) {
        return ((input*designs.size()+arm)*2+visit)*tensors+tensor;
    };
    std::array<const float*,2> reference_mid{}, reference_output{};
    for (int v=0;v<2;++v) {
        const auto layout = visit_check::tensors(fixtures[0][v].p, fixtures[0][v].t);
        for (int j=0;j<tensors;++j) {
            saved[v*tensors+j] = mem.alloc<unsigned char>(layout[j].bytes());
            if (layout[j].ptr == fixtures[0][v].p.mid) reference_mid[v] = static_cast<const float*>(saved[v*tensors+j]);
            if (layout[j].ptr == fixtures[0][v].p.y) reference_output[v] = static_cast<const float*>(saved[v*tensors+j]);
        }
    }
    for (int i=0;i<inputs;++i) {
        const auto& pair = fixtures[i];
        const std::array<visit_check::Tensors,2> layouts{visit_check::tensors(pair[0].p,pair[0].t),
                                                        visit_check::tensors(pair[1].p,pair[1].t)};
        auto poison = [&] {
            for (const auto& layout : layouts) for (const auto& t : layout)
                check(cudaMemsetAsync(t.ptr,0xff,t.bytes(),stream));
        };
        poison();
        for (const auto& v : pair) {
            qkv_sublayer(RowOwnerOut,v.p,v.t,stream);
            mlp_pipe_bench::mlp(mlp_pipe_bench::Slices,v.p,v.t,stream);
        }
        for (int v=0;v<2;++v) for (int j=0;j<tensors;++j) {
            const auto& t = layouts[v][j];
            check(cudaMemcpyAsync(saved[v*tensors+j],t.ptr,t.bytes(),cudaMemcpyDeviceToDevice,stream));
        }
        for (size_t a=0;a<designs.size();++a) {
            poison();
            check(cudaGraphLaunch(graphs[a][i].exec,stream));
            for (int v=0;v<2;++v) for (int j=0;j<tensors;++j) {
                const auto& t = layouts[v][j];
                const float* residual = nullptr;
                if (t.ptr == pair[v].p.y) residual = reference_mid[v];
                if (t.ptr == pair[v].p.mid) residual = v ? reference_output[0] : pair[0].p.x;
                const auto offset = sample_index(i,a,v,j);
                block_diagnose::compare_tensor(t,saved[v*tensors+j],residual,dev+offset,stream);
            }
        }
    }
    check(cudaMemcpyAsync(host.data(),dev,host_bytes,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    bool passed = true;
    std::cout << ",\"checks\":{";
    for (size_t a=0;a<designs.size();++a) {
        bool arm_pass = true, exact = true;
        std::cout << (a ? ",\"" : "\"") << designs[a].name << "\":{";
        for (int v=0;v<2;++v) {
            const auto& visit = fixtures[0][v];
            const auto layout = visit_check::tensors(visit.p,visit.t);
            std::cout << (v ? ",\"visit_2\":{" : "\"visit_1\":{");
            for (int j=0;j<tensors;++j) {
                const auto& t = layout[j];
                SublayerCheck c{};
                for (int i=0;i<inputs;++i) c.observe(host[sample_index(i,a,v,j)]);
                exact &= c.mismatched == 0 && c.nonfinite == 0;
                std::cout << (j ? ",\"" : "\"") << t.name << "\":";
                arm_pass &= print_sublayer_check(c,t,t.ptr == visit.p.y || t.ptr == visit.p.mid);
            }
            std::cout << "}";
        }
        std::cout << ",\"bitwise_equal\":" << (exact ? "true":"false") << ",\"all_pass\":" << (arm_pass ? "true":"false") << '}';
        passed &= arm_pass;
    }
    std::cout << '}';
    return passed;
}

int run() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    const auto fixtures = make_fixtures(w);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    check(configure_b200_prefix_routes());
    two_visit_schedule::Context ctx;
    Graphs graphs;
    std::vector<int> arms;
    for (size_t a=0;a<designs.size();++a) {
        arms.push_back(a);
        for (int i=0;i<inputs;++i) {
            const auto& pair = fixtures[i];
            const auto& d = designs[a];
            two_visit_schedule::capture(graphs[a][i],d.policy,d.sequences,pair[0].p,pair[0].t,
                                        pair[1].p,pair[1].t,ctx,s);
        }
    }
    auto print_times = [&](const char* name,const Times& times) {
        std::cout << ",\"" << name << "\":{";
        for (size_t a=0;a<designs.size();++a) {
            std::cout << (a ? ",\"" : "\"") << designs[a].name << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"visits\":2,\"prefix_tokens\":128"
              << ",\"independent_visit_weights\":true,\"graph_nodes\":{";
    for (size_t a=0;a<designs.size();++a)
        std::cout << (a ? ",\"" : "\"") << designs[a].name << "\":" << graphs[a][0].nodes;
    std::cout << '}';
    print_times("timing",measure(graphs,arms,s));
    std::reverse(arms.begin(),arms.end());
    print_times("confirmation_timing",measure(graphs,arms,s));
    bool passed = verify(w.storage,fixtures,graphs,s);
    std::cout << ",\"trace_by_arm\":{";
    bool first_trace = true;
    for (const auto& d : designs) {
        if (d.policy == Policy::Native || d.policy == Policy::Serial) continue;
        std::cout << (first_trace ? "\"" : ",\"") << d.name << "\":[";
        first_trace = false;
        for (int i=0;i<inputs;++i) {
            const auto& pair = fixtures[i];
            if (i) std::cout << ',';
            passed &= two_visit_schedule::print_trace(d.policy,d.sequences,pair[0].p,pair[0].t,
                                                     pair[1].p,pair[1].t,ctx,s);
        }
        std::cout << ']';
    }
    std::cout << "},\"outputs_pass\":" << (passed ? "true":"false") << "}\n";
    check(cudaStreamDestroy(s));
    return passed ? 0 : 1;
}
} // namespace two_visit_bench
