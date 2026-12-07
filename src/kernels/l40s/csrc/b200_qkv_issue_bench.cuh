// Included by the source-only B200 QKV issue interval benchmark.
void measure_qkv_issue_interval(Workload& w, const char* raw_path, cudaStream_t stream) {
    namespace probe = b200_qkv_issue;
    constexpr int blocks = 2 * ((rows + 127) / 128);
    constexpr int rounds = 4;
    constexpr size_t words_per_input = size_t(blocks) * probe::words;
    using Word = unsigned long long;
    static_assert(sizeof(Word) == 8);

    check(configure_b200_qkv_shared_ln());
    check(configure_b200_qkv_issue_probe());
    check(configure_b200_attention_lanes());
    auto* device_records = w.storage.alloc<Word>(inputs * words_per_input);
    check(cudaMemsetAsync(device_records, 0, inputs * words_per_input * sizeof(Word), stream));
    const std::vector<int> arms{0, 1, 2};
    const auto project = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        if (arm == 0) check(launch_b200_qkv_shared_ln(p, t, s));
        else {
            const size_t input = &p - w.cases.data();
            check(launch_b200_qkv_issue_probe(p, t, device_records + input * words_per_input, s, arm == 2));
        }
    };
    const auto sublayer = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        project(arm, p, t, s);
        attend(LanesSharedLnPackedWide, p, t, s);
        project_out(LanesSharedLnPackedWide, p, t, s);
    };
    Graphs qkv, full;
    capture(qkv, w, arms, project, 1, stream);
    capture(full, w, arms, sublayer, 3, stream);
    const auto checks = check_qkv(w, full, arms, sublayer, stream, LanesSharedLnPackedWide);
    const auto times = measure(qkv, arms, stream);

    std::ofstream raw(raw_path, std::ios::binary | std::ios::trunc);
    if (!raw) throw std::runtime_error("Failed to open QKV trace output");
    std::vector<Word> host_records(inputs * words_per_input);
    const size_t bytes = host_records.size() * sizeof(Word);
    for (int round = 0; round < rounds; ++round) for (int arm : {1, 2}) {
        check(cudaMemsetAsync(device_records, 0, bytes, stream));
        for (const auto& graph : qkv[arm]) check(cudaGraphLaunch(graph.exec, stream));
        check(cudaMemcpyAsync(host_records.data(), device_records, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        raw.write(reinterpret_cast<const char*>(host_records.data()), bytes);
    }
    raw.close();
    if (!raw) throw std::runtime_error("Failed to write QKV trace");

    const std::array<const char*,3> names{"shared_ln", "light", "observer"};
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"inputs\":" << inputs << ",\"timing\":{";
    for (int arm : arms) {
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":";
        print_samples(times[arm]);
    }
    std::cout << "},\"resources\":{";
    for (int arm : arms) {
        cudaFuncAttributes attr{};
        int blocks_per_sm{};
        const int mode = arm == 0 ? 0 : (arm == 1 ? 2 : 1);
        check(b200_qkv_issue_resources(mode, &attr, &blocks_per_sm));
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{\"regs_per_thread\":" << attr.numRegs
                  << ",\"static_shared_bytes\":" << attr.sharedSizeBytes << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                  << ",\"blocks_per_sm_limit\":" << blocks_per_sm << '}';
    }
    std::cout << "},\"trace\":{\"rounds\":" << rounds << ",\"inputs\":" << inputs
              << ",\"ctas\":" << blocks << ",\"words\":" << probe::words
              << ",\"modes\":[\"light\",\"observer\"],\"layout\":\"round,mode,input,CTA,word\",\"dtype\":\"uint64_le\",\"names\":[";
    for (int i = 0; i < probe::words; ++i) std::cout << (i ? ",\"" : "\"") << probe::names[i] << '"';
    std::cout << "]},\"validation_modes\":[\"direct\",\"graph\"],\"checks\":{";
    const auto tensors = sublayer_tensors(w.cases[0], w.tape);
    bool pass = true;
    for (int arm : arms) {
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{";
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& g = checks[arm][j];
            pass &= !g.mismatched && !g.nonfinite;
            std::cout << (j ? ",\"" : "\"") << tensors[j].name << "\":{\"different\":" << g.mismatched
                      << ",\"nonfinite\":" << g.nonfinite << '}';
        }
        std::cout << '}';
    }
    std::cout << "},\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}
