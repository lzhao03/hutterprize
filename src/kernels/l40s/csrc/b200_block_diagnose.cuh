// Included after the B200 attention benchmark's graph and comparison helpers.
namespace block_diagnose {
enum Stage { Full, AttentionSublayer, Qkv, Core, Out, Mlp, Identity, NoPre, IdentityNoPre,
             Lut, FullLut, DirectLn, FullDirectLn, GemmUp, GemmDown, Count };
constexpr std::array<const char*, Count> labels{"full_block", "attention_sublayer", "qkv", "attention",
    "out", "mlp", "identity", "no_pre", "identity_no_pre", "gelu_lut", "full_gelu_lut",
    "direct_ln", "full_direct_ln", "gemm_up", "gemm_down"};
using Schedule = B200MlpSchedule;
constexpr std::array<Schedule, 5> schedules{Schedule::WideTmemActivation, Schedule::WideTmemIdentity,
    Schedule::WideTmemNoPre, Schedule::WideTmemIdentityNoPre, Schedule::WideTmemGeluLut};

void full_block(const H100Visit& p, const H100VisitTape& t, cudaStream_t s, Schedule schedule) {
    qkv_sublayer(RowOwnerOut, p, t, s);
    check(launch_b200_mlp(p, t, schedule, s));
}

__global__ void activate_for_gemm(const Bf* pre, Bf* out, int size) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        out[i] = __float2bfloat16(hutter_l40s::gelu_exact(__bfloat162float(pre[i])));
}

__global__ void count_written(const unsigned short* pre, int size, unsigned* modified) {
    unsigned count = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        count += pre[i] != 0xffffu;
    if (count) atomicAdd(modified, count);
}

void blas_check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS block diagnostic error " + std::to_string(rc));
}

struct Gemms {
    cublasHandle_t handle{};
    std::array<std::array<Bf*, inputs>, 2> x{}, y{};

    Gemms(Workload& w, cudaStream_t s) {
        blas_check(cublasCreate(&handle));
        blas_check(cublasSetStream(handle, s));
        constexpr size_t bytes = 32u << 20;
        blas_check(cublasSetWorkspace(handle, w.storage.alloc<unsigned char>(bytes), bytes));
        for (int i = 0; i < inputs; ++i) {
            full_block(w.cases[i], w.tape, s, schedules[0]);
            for (int j : {0, 1}) {
                x[j][i] = w.storage.alloc<Bf>(rows * (j ? expanded : width));
                y[j][i] = w.storage.alloc<Bf>(rows * (j ? width : expanded));
            }
            check(cudaMemcpyAsync(x[0][i], w.tape.ln2, elements*sizeof(Bf), cudaMemcpyDeviceToDevice, s));
            activate_for_gemm<<<512,256,0,s>>>(w.tape.pre, x[1][i], rows*expanded);
            check(cudaGetLastError());
        }
    }
    ~Gemms() { cublasDestroy(handle); }

    void multiply(int j, const H100Visit& p, int i) const {
        const int k = j ? expanded : width, n = j ? width : expanded;
        const float one = 1.f, zero = 0.f;
        blas_check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k,
            &one, j ? p.down_w : p.up_w, CUDA_R_16BF, k, x[j][i], CUDA_R_16BF, k,
            &zero, y[j][i], CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    bool verify(const Workload& w) const {
        for (int j : {0, 1}) for (int i = 0; i < inputs; ++i) {
            const int k = j ? expanded : width, n = j ? width : expanded;
            const int row = rows/2 + i, col = n - 1 - i;
            std::vector<Bf> in(k), wt(k);
            Bf actual;
            const auto* weights = j ? w.cases[i].down_w : w.cases[i].up_w;
            check(cudaMemcpy(in.data(), x[j][i] + row*k, k*sizeof(Bf), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(wt.data(), weights + col*k, k*sizeof(Bf), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&actual, y[j][i] + row*n+col, sizeof(Bf), cudaMemcpyDeviceToHost));
            double ref = 0, abs_sum = 0;
            for (int c = 0; c < k; ++c) {
                const double term = double(__bfloat162float(in[c])) * __bfloat162float(wt[c]);
                ref += term; abs_sum += std::abs(term);
            }
            if (!(abs_sum > 0 && std::abs(ref - __bfloat162float(actual)) <= std::abs(ref)/256 + abs_sum*2.e-5))
                return false;
        }
        return true;
    }
};

void compare_tensor(const visit_check::Tensor& t, const void* ref, const float* residual, Stats* dst, cudaStream_t s) {
    if (t.bf16) visit_check::compare<<<256,128,0,s>>>(static_cast<const Bf*>(ref),
        static_cast<const Bf*>(t.ptr),t.size,residual,dst);
    else visit_check::compare<<<256,128,0,s>>>(static_cast<const float*>(ref),
        static_cast<const float*>(t.ptr),t.size,residual,dst);
    check(cudaGetLastError());
}

bool verify_block(Workload& w, const Graphs& graphs, cudaStream_t s, bool& baseline_pass) {
    constexpr auto n = visit_check::ntensors;
    const auto layout = visit_check::tensors(w.cases.front(), w.tape);
    std::array<void*,n> refs{};
    const float* ref_mid = nullptr;
    for (size_t j = 0; j < n; ++j) {
        refs[j] = w.storage.alloc<unsigned char>(layout[j].bytes());
        if (layout[j].ptr == w.cases.front().mid) ref_mid = static_cast<const float*>(refs[j]);
    }
    using Sample = std::array<Stats,n>;
    // Production direct and graph against the fixed reference, then each exact candidate vs production.
    std::array<std::array<Sample,4>,inputs> host{};
    auto* dev = w.storage.alloc<Stats>(sizeof(host)/sizeof(Stats));
    check(cudaMemsetAsync(dev,0,sizeof(host),s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const auto tensors = visit_check::tensors(p,w.tape);
        auto clear = [&] { for (const auto& t : tensors) check(cudaMemsetAsync(t.ptr,0xff,t.bytes(),s)); };
        auto save = [&] { for (size_t j = 0; j < n; ++j) check(cudaMemcpyAsync(refs[j],tensors[j].ptr,
            tensors[j].bytes(),cudaMemcpyDeviceToDevice,s)); };
        clear();
        qkv_sublayer(DedicatedIssuerQkv,p,w.tape,s);
        check(launch_h100_reference_mlp(p,w.tape,s));
        save();
        for (int mode = 0; mode < 4; ++mode) {
            if (mode == 2) {
                clear(); check(cudaGraphLaunch(graphs[Full][i].exec,s)); save();
            }
            clear();
            if (mode == 0) full_block(p,w.tape,s,schedules[0]);
            else check(cudaGraphLaunch(graphs[mode == 1 ? Full : mode == 2 ? FullLut : FullDirectLn][i].exec,s));
            for (size_t j = 0; j < n; ++j) {
                const auto& t = tensors[j];
                const float* residual = t.ptr == p.y ? ref_mid : t.ptr == p.mid ? p.x : nullptr;
                compare_tensor(t,refs[j],residual,dev + (i*4+mode)*n + j,s);
            }
        }
    }
    check(cudaMemcpyAsync(host.data(),dev,sizeof(host),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    bool pass = true;
    std::cout << ",\"checks\":{";
    for (int arm : {0,1,2}) {
        bool arm_pass = true;
        std::cout << (arm == 0 ? "\"full_block\":{" : arm == 1 ? ",\"lut_vs_production\":{" : ",\"direct_ln_vs_production\":{");
        for (size_t j = 0; j < n; ++j) {
            SublayerCheck c{};
            for (const auto& sample : host) {
                if (arm == 0) { c.observe(sample[0][j]); c.observe(sample[1][j]); }
                else c.observe(sample[arm+1][j]);
            }
            const auto& t = layout[j];
            std::cout << (j ? ",\"" : "\"") << t.name << "\":";
            if (arm == 0) arm_pass &= print_sublayer_check(c,t,t.ptr == w.cases[0].y || t.ptr == w.cases[0].mid);
            else {
                const bool exact = !c.mismatched && !c.nonfinite;
                std::cout << "{\"different\":" << c.mismatched << ",\"nonfinite\":" << c.nonfinite
                          << ",\"pass\":" << (exact ? "true" : "false") << '}';
                arm_pass &= exact;
            }
        }
        std::cout << ",\"all_pass\":" << (arm_pass ? "true" : "false") << '}';
        if (arm == 0) baseline_pass = arm_pass;
        pass &= arm_pass;
    }
    std::cout << '}';
    return pass;
}

// The identity diagnostics intentionally change the activation. Check that removing
// the tape preserves each activation's output and leaves every poisoned tape word intact.
bool verify_ablations(Workload& w, const Graphs& graphs, cudaStream_t s) {
    std::array<std::array<Stats,3>,inputs> compared{};
    auto* dev = w.storage.alloc<Stats>(sizeof(compared)/sizeof(Stats));
    unsigned modified = 0;
    auto* writes = w.storage.alloc<unsigned>(1);
    auto* gelu_y = w.storage.alloc<float>(elements);
    auto* identity_y = w.storage.alloc<float>(elements);
    check(cudaMemsetAsync(dev,0,sizeof(compared),s));
    check(cudaMemsetAsync(writes,0,sizeof(modified),s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const visit_check::Tensor out{"output",p.y,elements,false};
        auto isolated = [&](int a) {
            check(cudaMemsetAsync(p.y,0xff,elements*sizeof(float),s));
            check(cudaGraphLaunch(graphs[a][i].exec,s));
        };
        isolated(Mlp);
        check(cudaMemcpyAsync(gelu_y,p.y,out.bytes(),cudaMemcpyDeviceToDevice,s));
        isolated(Identity);
        check(cudaMemcpyAsync(identity_y,p.y,out.bytes(),cudaMemcpyDeviceToDevice,s));
        compare_tensor(out,gelu_y,p.mid,dev+i*3,s);
        for (int a : {NoPre, IdentityNoPre}) {
            check(cudaMemsetAsync(w.tape.pre,0xff,rows*expanded*sizeof(Bf),s));
            isolated(a);
            compare_tensor(out,a == NoPre ? gelu_y : identity_y,p.mid,dev+i*3+(a == NoPre ? 1 : 2),s);
            count_written<<<256,128,0,s>>>(reinterpret_cast<const unsigned short*>(w.tape.pre),rows*expanded,writes);
            check(cudaGetLastError());
        }
    }
    check(cudaMemcpyAsync(compared.data(),dev,sizeof(compared),cudaMemcpyDeviceToHost,s));
    check(cudaMemcpyAsync(&modified,writes,sizeof(modified),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    bool pass = !modified;
    for (const auto& c : compared) pass &= c[0].mismatched && !c[0].nonfinite &&
        !c[1].mismatched && !c[1].nonfinite && !c[2].mismatched && !c[2].nonfinite;
    std::cout << ",\"ablation_checks\":{\"fixture_count\":" << inputs << ",\"unexpected_pre_writes\":" << modified
              << ",\"identity_differs_and_no_pre_preserves_each_output\":" << (pass ? "true" : "false") << '}';
    return pass;
}

int run(bool profile) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    if (!std::strstr(prop.name,"B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp());
    check(init_b200_mlp_gelu_lut(stream));
    for (int i = 1; i < inputs; ++i) {
        auto& p = w.cases[i];
        allocate_qkv(w.storage,p);
        p.attn = w.storage.alloc<Bf>(elements);
        p.mid = w.storage.alloc<float>(elements);
    }
    if (profile) {
        for (const auto& p : w.cases) full_block(p,w.tape,stream,schedules[0]);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStart());
        full_block(w.cases.front(),w.tape,stream,schedules[0]);
        check(cudaStreamSynchronize(stream));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(stream));
        return 0;
    }

    // All consumer inputs persist independently for each fixture. The diagnostic
    // MLPs write only final output and tape; the two dense controls have private I/O.
    Gemms gemms(w,stream);
    const auto work = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        switch (a) {
        case Full: full_block(p,t,s,schedules[0]); break;
        case AttentionSublayer: qkv_sublayer(RowOwnerOut,p,t,s); break;
        case Qkv: project_qkv(RowOwnerOut,p,t,s); break;
        case Core: attend(RowOwnerOut,p,t,s); break;
        case Out: project_out(RowOwnerOut,p,t,s); break;
        case FullLut: full_block(p,t,s,Schedule::WideTmemGeluLut); break;
        case DirectLn: check(launch_b200_mlp(p,t,Schedule::WideTmemDirectLn,s)); break;
        case FullDirectLn: full_block(p,t,s,Schedule::WideTmemDirectLn); break;
        case GemmUp: case GemmDown: gemms.multiply(a == GemmDown,p,int(&p-w.cases.data())); break;
        default: check(launch_b200_mlp(p,t,schedules.at(a-Mlp),s)); break;
        }
    };
    static_assert(Count <= graph_capacity);
    Graphs graphs;
    const std::vector<int> components{Qkv,Core,Out,Mlp};
    const std::vector<int> experiments{Mlp,Identity,NoPre,IdentityNoPre,Lut,DirectLn};
    const std::vector<int> visits{Full,FullLut,FullDirectLn};
    capture(graphs,w,visits,work,4,stream);
    capture(graphs,w,{AttentionSublayer},work,3,stream);
    capture(graphs,w,{Qkv,Core,Out,Mlp,Identity,NoPre,IdentityNoPre,Lut,DirectLn},work,1,stream);
    for (int a : {GemmUp,GemmDown}) {
        work(a,w.cases[0],w.tape,stream);
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < inputs; ++i) {
            auto& g = graphs[a][i];
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
            work(a,w.cases[i],w.tape,stream);
            check(cudaStreamEndCapture(stream,&g.graph));
            check(cudaGraphGetNodes(g.graph,nullptr,&g.nodes));
            if (!g.nodes) throw std::runtime_error("Empty GEMM graph");
            check(cudaGraphInstantiate(&g.exec,g.graph,0));
        }
    }

    const auto full_times = measure(graphs,visits,stream);
    const auto layer_times = measure(graphs,{AttentionSublayer},stream);
    const auto stage_times = measure(graphs,components,stream);
    const auto variant_times = measure(graphs,experiments,stream);
    const auto gemm_times = measure(graphs,{GemmUp,GemmDown},stream);
    const auto confirm = measure(graphs,visits,stream);

    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << prop.multiProcessorCount << ",\"validation_reference\":\"dedicated_issuer_attention_plus_staged_mlp\""
              << ",\"gemm_dtype\":\"BF16 inputs and contiguous output, FP32 accumulation\""
              << ",\"gemm_input\":\"normalized MLP input and BF16 GELU(pre) from the full block\""
              << ",\"timing\":{";
    for (int a = 0; a < Count; ++a) {
        const auto& suite = !full_times[a].empty() ? full_times : !layer_times[a].empty() ? layer_times :
            !stage_times[a].empty() ? stage_times : !variant_times[a].empty() ? variant_times : gemm_times;
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":";
        print_samples(suite[a]);
    }
    const auto print_suite = [&](const char* name,const std::vector<int>& arms,const Times& times) {
        std::cout << "},\"" << name << "\":{";
        for (int a : arms) {
            std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":";
            print_samples(times[a]);
        }
    };
    print_suite("mlp_comparison",experiments,variant_times);
    print_suite("confirmation_timing",visits,confirm);
    std::cout << "},\"graph_nodes\":{";
    for (int a = 0; a < Count; ++a)
        std::cout << (a ? ",\"" : "\"") << labels[a] << "\":" << graphs[a][0].nodes;
    std::cout << '}';
    bool baseline_pass = false;
    bool pass = verify_block(w,graphs,stream,baseline_pass);
    pass &= verify_ablations(w,graphs,stream);
    const bool gemms_pass = gemms.verify(w);
    std::cout << ",\"baseline_pass\":" << (baseline_pass ? "true" : "false")
              << ",\"gemm_dot_products_pass\":" << (gemms_pass ? "true" : "false")
              << ",\"outputs_pass\":" << (pass && gemms_pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(stream));
    return 0;
}
}  // namespace block_diagnose
