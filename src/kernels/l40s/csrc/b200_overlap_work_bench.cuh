// Three independent factors in the winning dedicated-issuer attention sublayer.
void measure_overlap_work(Workload& w, cudaStream_t stream) {
    enum Factor { StreamRows = 1, IndependentWorkers = 2, OverlapSoftmax = 4 };
    constexpr std::array<const char*,8> names{
        "baseline", "stream_rows", "independent_workers", "stream_rows_independent_workers",
        "overlap_softmax", "stream_rows_overlap_softmax", "independent_workers_overlap_softmax", "all_three"};
    static_assert(graph_capacity >= names.size());
    const std::vector<int> attention_arms{0,4};
#ifdef HUTTER_B200_SOFTMAX_CONFIRM
    const std::vector<int> all{0,4}, qkv_arms{0};
#else
    const std::vector<int> all{0,1,2,3,4,5,6,7}, qkv_arms{0,1,2,3};
#endif
    for (int i = 0; i < inputs; ++i) for (int j = 0; j < i; ++j) {
        const auto& a = w.cases[i];
        const auto& b = w.cases[j];
        if (a.q == b.q || a.k == b.k || a.v == b.v) throw std::runtime_error("Aliased Q/K/V timing fixtures");
    }

    check(configure_b200_qkv_shared_ln());
#ifdef HUTTER_B200_SOFTMAX_CONFIRM
    check(configure_b200_qkv_issuer());
    const auto qkv = [](int, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        check(launch_b200_qkv_issuer(p, t, true, s));
    };
#else
    check(configure_b200_qkv_overlap());
    const auto qkv = [](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        check(launch_b200_qkv_overlap(p, t, arm & StreamRows, arm & IndependentWorkers, s));
    };
#endif
    check(configure_b200_attention_lanes());
    const auto attention = [](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        attend(arm & OverlapSoftmax ? OverlapAttentionWork : LanesSharedLnPackedWide, p, t, s);
    };
    const auto sublayer = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
        qkv(arm, p, t, s);
        attention(arm, p, t, s);
        project_out(LanesSharedLnPackedWide, p, t, s);
    };

    Graphs full, project, core;
    capture(full, w, all, sublayer, 3, stream);
    capture(project, w, qkv_arms, qkv, 1, stream);
    capture(core, w, attention_arms, attention, 1, stream);
    const auto checks = check_qkv(w, full, all, sublayer, stream, LanesSharedLnPackedWide);
    const auto tensors = sublayer_tensors(w.cases[0], w.tape);
    const auto valid = [&](int arm) {
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& t = tensors[j];
            if (!sublayer_pass(checks[arm][j], t, t.ptr == w.cases[0].mid)) return false;
        }
        return true;
    };
    const auto full_times = measure(full, all, stream);
    const auto qkv_times = measure(project, qkv_arms, stream);
    // Supply each attention-only graph with its matching baseline Q/K/V fixture.
    for (const auto& p : w.cases) qkv(0, p, w.tape, stream);
    const auto attention_times = measure(core, attention_arms, stream);
    int best = -1;
    for (int arm : all)
        if (arm && valid(arm) && (best < 0 || median(full_times[arm]) < median(full_times[best]))) best = arm;
    const std::vector<int> confirm = best >= 0 ? std::vector<int>{0,best} : std::vector<int>{};
    Times confirmation;
    if (!confirm.empty()) confirmation = measure(full, confirm, stream);

    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs << ",\"timing_windows_per_arm\":32";
    const auto print_times = [&](const char* key, const std::vector<int>& arms, const Times& times) {
        std::cout << ",\"" << key << "\":{";
        for (int arm : arms) {
            std::cout << (arm == arms.front() ? "\"" : ",\"") << names[arm] << "\":";
            print_samples(times[arm]);
        }
        std::cout << '}';
    };
    print_times("timing", all, full_times);
    print_times("qkv_timing", qkv_arms, qkv_times);
    print_times("attention_timing", attention_arms, attention_times);
    print_times("confirmation_timing", confirm, confirmation);
    std::cout << ",\"confirmation_candidate\":";
    if (best >= 0) std::cout << '"' << names[best] << '"';
    else std::cout << "null";

    const auto print_resources = [&](const char* stage, const std::vector<int>& arms, bool is_qkv) {
        std::cout << ",\"" << stage << "\":{";
        for (int arm : arms) {
            cudaFuncAttributes attr{};
            int blocks{};
            if (is_qkv) {
#ifdef HUTTER_B200_SOFTMAX_CONFIRM
                check(b200_qkv_issuer_resources(2, &attr, &blocks));
#else
                check(b200_qkv_overlap_resources(arm & StreamRows, arm & IndependentWorkers, &attr, &blocks));
#endif
            } else check(b200_attention_overlap_resources(arm & OverlapSoftmax, &attr, &blocks));
            std::cout << (arm == arms.front() ? "\"" : ",\"") << names[arm] << "\":{\"regs_per_thread\":" << attr.numRegs
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                      << ",\"blocks_per_sm_limit\":" << blocks << '}';
        }
        std::cout << '}';
    };
    print_resources("qkv_resources", qkv_arms, true);
    print_resources("attention_resources", attention_arms, false);
    bool pass = true;
    std::cout << ",\"validation_modes\":[\"direct\",\"graph\"],\"validation_reference\":\""
              << qkv_names[LanesSharedLnPackedWide] << "\",\"checks\":{";
    for (int arm : all) {
        std::cout << (arm ? ",\"" : "\"") << names[arm] << "\":{";
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& t = tensors[j];
            std::cout << (j ? ",\"" : "\"") << t.name << "\":";
            pass &= print_sublayer_check(checks[arm][j], t, t.ptr == w.cases[0].mid);
        }
        std::cout << '}';
    }
    std::cout << "},\"attention_tail_cases\":[";
    for (int length : {63,65,143,257}) {
        if (length != 63) std::cout << ',';
        pass &= check_attention_tail(w, OverlapAttentionWork, length, stream, LanesSharedLnPackedWide);
    }
    std::cout << "],\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}
