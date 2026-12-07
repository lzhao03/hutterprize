// Included in the attention benchmark's anonymous namespace.
namespace mlp_trace_bench {
int run() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name, "B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Rolling));
    check(configure_b200_mlp_trace());
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage, p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        qkv_sublayer(RowOwnerOut, p, w.tape, stream);
    }

    constexpr int blocks = rows / 64;
    static_assert(blocks == 256 && inputs == 4);
    auto* device = w.storage.alloc<B200MlpIssuerTrace>(blocks);
    const std::vector<int> arms{mlp_pipe_bench::Rolling, mlp_pipe_bench::Candidate};
    auto mlp = [&](int arm, const H100Visit& p, const H100VisitTape& tape, cudaStream_t s) {
        if (arm == arms.front())
            check(launch_b200_mlp_loader(p, tape, B200MlpLoaderSchedule::Rolling, s));
        else {
            const int fixture = static_cast<int>(&p - w.cases.data());
            check(launch_b200_mlp_trace(p, tape, device, 7 + 73 * fixture, s));
        }
    };
    Graphs mlps, full;
    capture(mlps, w, arms, mlp, 1, stream);
    const auto times = measure(mlps, arms, stream);
    capture(full, w, arms, [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        qkv_sublayer(RowOwnerOut, p, t, s);
        mlp(arm, p, t, s);
    }, 4, stream);

    check(cudaMemsetAsync(device, 0xff, blocks * sizeof(*device), stream));
    // Each launch observes one CTA. A permutation samples every block position
    // once, rotating fixtures so the trace covers four independent inputs.
    for (int i = 0; i < blocks; ++i) {
        const auto& p = w.cases[i % inputs];
        check(launch_b200_mlp_trace(p, w.tape, device + i, (83*i + 19) % blocks, stream));
    }
    std::vector<B200MlpIssuerTrace> records(blocks);
    check(cudaMemcpyAsync(records.data(), device, blocks*sizeof(*device), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << prop.multiProcessorCount << ",\"timing\":{\"rolling\":";
    print_samples(times[arms.front()]);
    std::cout << ",\"traced\":";
    print_samples(times[arms.back()]);
    std::cout << "},\"trace_fields\":[\"fixture\",\"block\",\"sm\",\"setup\",\"up_wait\",\"up_issue\","
                 "\"down_wait\",\"down_issue\",\"publication\",\"tail\",\"total\",\"worker_up\","
                 "\"worker_down\",\"worker_activate\",\"worker_publication\"],\"trace_cycles\":[";
    bool valid = true;
    for (int i = 0; i < blocks; ++i) {
        const auto& r = records[i];
        valid &= r.block == unsigned((83*i + 19) % blocks) && r.sm != 0xffffffffu
              && r.total > 0 && r.total < (1ull << 40) && r.up_issue > 0 && r.down_issue > 0
              && r.worker_activate > 0 && r.worker_activate < r.total;
        std::cout << (i ? ",[" : "[") << i%inputs << ',' << r.block << ',' << r.sm << ',' << r.setup
                  << ',' << r.up_wait << ',' << r.up_issue << ',' << r.down_wait << ',' << r.down_issue
                  << ',' << r.publication << ',' << r.tail << ',' << r.total << ',' << r.worker_up
                  << ',' << r.worker_down << ',' << r.worker_activate << ',' << r.worker_publication << ']';
    }
    std::cout << "],\"trace_valid\":" << (valid ? "true" : "false");
    auto names = mlp_pipe_bench::names;
    names[arms.front()] = "rolling";
    names[arms.back()] = "traced";
    const bool outputs = mlp_pipe_bench::verify_mlp_outputs(w, full, stream, arms, names);
    std::cout << ",\"outputs_pass\":" << (outputs ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(stream));
    return valid && outputs ? 0 : 1;
}
} // namespace mlp_trace_bench
