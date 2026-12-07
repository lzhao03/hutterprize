// Positive times after the last output mean that V waited for all the Q writers.
void print_issuer_handoff(const unsigned long long* records, size_t count) {
    int overlaps = 0, issue_before_read = 0;
    std::vector<double> after_read, after_finish, issue_bracket;
    for (size_t i = 0; i < count; ++i) {
        const auto* t = records + i * b200_qkv_issuer_words;
        if (!(t[18] > 0 && t[20] > t[18] && t[21] > t[19] && t[16] > t[18] && t[17] >= t[16]))
            throw std::runtime_error("Missing or unordered issuer probe clocks");
        for (int warp = 0; warp < 8; ++warp)
            if (t[warp] == 0 || t[8+warp] < t[warp])
                throw std::runtime_error("Missing or unordered Q consumer clocks");
        const auto read = *std::max_element(t, t + 8);
        const auto finish = *std::max_element(t + 8, t + 16);
        const double us_per_cycle = double(t[21] - t[19]) / (t[20] - t[18]) / 1000;
        after_read.push_back((static_cast<long long>(t[16]) - static_cast<long long>(read)) * us_per_cycle);
        after_finish.push_back((static_cast<long long>(t[16]) - static_cast<long long>(finish)) * us_per_cycle);
        issue_bracket.push_back((t[17] - t[16]) * us_per_cycle);
        overlaps += t[17] < finish;
        issue_before_read += t[17] < read;
    }
    std::cout << "{\"ctas\":" << count << ",\"v_issued_before_last_q_finish\":" << overlaps
              << ",\"v_issued_before_last_q_read\":" << issue_before_read
              << ",\"median_last_q_read_to_v_issue_before_us\":" << median(after_read)
              << ",\"median_last_q_finish_to_v_issue_before_us\":" << median(after_finish)
              << ",\"median_v_issue_bracket_us\":" << median(issue_bracket) << '}';
}

// Compare the QKV schedules with identical downstream attention and output projection.
void measure_qkv_issuer(Workload& w, cudaStream_t stream) {
    const std::array<const char*, 3> names{"shared_ln", "dedicated_after_stores", "dedicated_after_reads"};
    const std::vector<int> arms{0, 1, 2};
    check(configure_b200_qkv_shared_ln());
    check(configure_b200_qkv_issuer());
    check(configure_b200_attention_lanes());
    const auto project = [](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        if (arm == 0) check(launch_b200_qkv_shared_ln(p, t, s));
        else check(launch_b200_qkv_issuer(p, t, arm == 2, s));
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
    const auto full_times = measure(full, arms, stream);
    const auto qkv_times = measure(qkv, arms, stream);

    // Capture the overlap separately so clock reads cannot alter either timing arm.
    constexpr int blocks = 2 * ((rows + 127) / 128);
    constexpr size_t arm_records = size_t(inputs) * blocks;
    constexpr size_t arm_words = arm_records * b200_qkv_issuer_words;
    auto* trace = w.storage.alloc<unsigned long long>(2 * arm_words);
    check(cudaMemsetAsync(trace, 0, 2 * arm_words * sizeof(*trace), stream));
    const std::vector<int> traced{1, 2};
    const auto trace_sublayer = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        const size_t i = &p - w.cases.data();
        auto* buffer = trace + (arm - 1) * arm_words + i * blocks * b200_qkv_issuer_words;
        check(launch_b200_qkv_issuer_probe(p, t, arm == 2, buffer, s));
        attend(LanesSharedLnPackedWide, p, t, s);
        project_out(LanesSharedLnPackedWide, p, t, s);
    };
    Graphs traced_full;
    capture(traced_full, w, traced, trace_sublayer, 3, stream);
    const auto trace_checks = check_qkv(w, traced_full, traced, trace_sublayer, stream, LanesSharedLnPackedWide);
    std::vector<unsigned long long> host_trace(2 * arm_words);
    check(cudaMemcpyAsync(host_trace.data(), trace, host_trace.size() * sizeof(*trace), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));

    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << heads * head_dim << ",\"inputs\":" << inputs << ',';
    const auto print_timings = [&](const char* key, const Times& times) {
        std::cout << '"' << key << "\":{";
        for (int arm : arms) {
            std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":";
            print_samples(times[arm]);
        }
        std::cout << "},";
    };
    print_timings("timing", full_times);
    print_timings("qkv_timing", qkv_times);
    std::cout << "\"resources\":{";
    for (int arm : arms) {
        cudaFuncAttributes attr{};
        int blocks_per_sm{};
        check(b200_qkv_issuer_resources(arm, &attr, &blocks_per_sm));
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{\"regs_per_thread\":" << attr.numRegs
                  << ",\"static_shared_bytes\":" << attr.sharedSizeBytes << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                  << ",\"blocks_per_sm_limit\":" << blocks_per_sm << ",\"qkv_graph_nodes\":" << qkv[arm][0].nodes
                  << ",\"sublayer_graph_nodes\":" << full[arm][0].nodes << '}';
    }
    std::cout << "},\"handoff\":{";
    for (int arm : traced) {
        std::cout << (arm == traced.front() ? "\"" : ",\"") << names[arm] << "\":";
        print_issuer_handoff(host_trace.data() + (arm - 1) * arm_words, arm_records);
    }
    std::cout << "},\"validation_reference\":\"" << qkv_names[LanesSharedLnPackedWide]
              << "\",\"validation_modes\":[\"direct\",\"graph\"],\"checks\":{";
    const auto tensors = sublayer_tensors(w.cases[0], w.tape);
    bool pass = true;
    for (int arm : arms) {
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{";
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& stats = checks[arm][j];
            const auto& probe = trace_checks[arm][j];
            pass &= !stats.mismatched && !stats.nonfinite && !probe.mismatched && !probe.nonfinite;
            std::cout << (j ? ",\"" : "\"") << tensors[j].name << "\":{\"different\":" << stats.mismatched
                      << ",\"nonfinite\":" << stats.nonfinite;
            if (arm) std::cout << ",\"probe_different\":" << probe.mismatched << ",\"probe_nonfinite\":" << probe.nonfinite;
            std::cout << '}';
        }
        std::cout << '}';
    }
    std::cout << "},\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}
