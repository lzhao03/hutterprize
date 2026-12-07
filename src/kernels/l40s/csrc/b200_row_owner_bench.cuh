#ifdef HUTTER_B200_EARLY_KEYS
void print_early_key_overlap(Workload& w, const std::array<H100Visit, inputs>& cases, cudaStream_t stream) {
    // One separate, untimed pass over each fixture. The two CTAs use %globaltimer
    // so their timestamps can be compared even if the cluster spans two SMs.
    const int groups = (cases[0].seq + 127) / 128;
    const int batch_heads = cases[0].batch * heads;
    const int clusters = groups * batch_heads;
    using Record = std::array<unsigned long long, 4>;
    std::vector<Record> stamps(inputs * clusters);
    auto* device = w.storage.alloc<unsigned long long>(stamps.size() * 4);
    check(cudaMemsetAsync(device, 0, stamps.size() * sizeof(Record), stream));
    for (int i = 0; i < inputs; ++i)
        check(launch_b200_attention_split_keys(cases[i], w.tape, stream, device + i * clusters * 4));
    check(cudaMemcpyAsync(stamps.data(), device, stamps.size() * sizeof(Record), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));

    int invalid = 0, eligible = 0, overlapping = 0;
    std::cout << ",\"overlap_probe\":{\"fixtures\":" << inputs << ",\"by_key_tiles\":[";
    for (int group = 0; group < groups; ++group) {
        const int tiles = (std::min((group + 1) * 128, cases[0].seq) + 63) / 64;
        const int left = tiles / 2, release = (3 * left + 3) / 4;
        std::vector<double> overlap, handoff;
        int observed = 0;
        for (int i = 0; i < inputs; ++i) for (int bh = 0; bh < batch_heads; ++bh) {
            const auto& [publish, start, prefix_end, suffix_end] =
                stamps[i * clusters + (groups - 1 - group) * batch_heads + bh];
            if (!publish || !prefix_end || start < publish || suffix_end < start ||
                (left > release && prefix_end < publish)) {
                ++invalid;
                continue;
            }
            const auto end = std::min(prefix_end, suffix_end);
            observed += start < end;
            overlap.push_back(start < end ? (end - start) * .001 : 0.);
            handoff.push_back((start - publish) * .001);
        }
        if (left > release) {
            eligible += inputs * batch_heads;
            overlapping += observed;
        }
        std::cout << (group ? "," : "") << "{\"key_tiles\":" << tiles << ",\"prefix_tiles\":" << left
                  << ",\"release_after\":" << release << ",\"valid_records\":" << overlap.size()
                  << ",\"overlapping\":" << observed;
        if (!overlap.empty())
            std::cout << ",\"median_overlap_us\":" << median(overlap) << ",\"median_handoff_us\":" << median(handoff);
        std::cout << '}';
    }
    std::cout << "],\"eligible_clusters\":" << eligible << ",\"eligible_overlapping\":" << overlapping
              << ",\"invalid_records\":" << invalid << '}';
}
#endif

// Compare one stage change at a time in the same three-launch sublayer.
void measure_row_owner(Workload& w, cudaStream_t stream, int selected) {
    const bool attention = uses_attention_variant(selected);
    const bool output = !attention && selected != RowOwnerQkv;
    int incumbent = output ? RowOwnerQkv : DedicatedIssuerQkv;
#ifdef HUTTER_B200_OUT_ROW_OWNER
    if (attention) incumbent = RowOwnerOut;
#endif
    constexpr int reference = DedicatedIssuerQkv;
    std::vector<int> arms{incumbent, selected};
#ifdef HUTTER_B200_EARLY_KEYS
    if (selected == EarlyKeys) {
        arms = {incumbent, LateKeys, EarlyKeys};
        check(configure_b200_attention_split_keys());
    }
#endif
    check(configure_b200_qkv_shared_ln());
    check(configure_b200_qkv_issuer());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_row_owner());
#ifdef HUTTER_B200_OUT_ROW_OWNER
    if (output || attention) check(configure_b200_out_row_owner());
#endif
    auto stage_cases = w.cases;
    // Full graphs rewrite intermediates. Preserve each isolated stage's inputs.
    if (attention) {
        for (auto& p : stage_cases) {
            allocate_qkv(w.storage, p);
            project_qkv(incumbent, p, w.tape, stream);
        }
    } else if (output) {
        for (auto& p : stage_cases) {
            p.attn = w.storage.alloc<Bf>(elements);
            project_qkv(incumbent, p, w.tape, stream);
            attend(incumbent, p, w.tape, stream);
        }
    }
    const auto isolated_stage = [&](int arm, const H100Visit& p, const H100VisitTape& tape, cudaStream_t s) {
        if (attention) attend(arm, stage_cases[&p - w.cases.data()], tape, s);
        else if (output) project_out(arm, stage_cases[&p - w.cases.data()], tape, s);
        else project_qkv(arm, p, tape, s);
    };
    Graphs full, stage;
    capture(full, w, arms, qkv_sublayer, 3, stream);
    capture(stage, w, arms, isolated_stage, 1, stream);
    const auto checks = check_qkv(w, full, arms, qkv_sublayer, stream, reference);
    const auto full_times = measure(full, arms, stream);
    const auto stage_times = measure(stage, arms, stream);
    const auto confirmation = measure(full, arms, stream);

    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"inputs\":" << inputs;
    const auto print_times = [&](const char* key, const Times& times) {
        std::cout << ",\"" << key << "\":{";
        for (int arm : arms) {
            std::cout << (arm == incumbent ? "\"" : ",\"") << qkv_names[arm] << "\":";
            print_samples(times[arm]);
        }
        std::cout << '}';
    };
    print_times("timing", full_times);
    print_times(attention ? "attention_timing" : output ? "out_timing" : "qkv_timing", stage_times);
    print_times("confirmation_timing", confirmation);
    std::cout << (attention ? ",\"attention_resources\":{" : output ? ",\"out_resources\":{" : ",\"qkv_resources\":{");
    for (int arm : arms) {
        cudaFuncAttributes attr{};
        int blocks{};
        std::cout << (arm == incumbent ? "\"" : ",\"") << qkv_names[arm] << "\":{";
        if (!output || arm == selected) {
#ifdef HUTTER_B200_EARLY_KEYS
            if (arm == EarlyKeys || arm == LateKeys) check(b200_attention_split_keys_resources(&attr, &blocks));
            else
#endif
#ifdef HUTTER_B200_PAIRED_KEYS
            if (arm == PairedKeys) check(b200_attention_paired_keys_resources(&attr, &blocks));
            else
#endif
#if defined(HUTTER_B200_PAIRED_KEYS) || defined(HUTTER_B200_EARLY_KEYS)
            if (attention) check(b200_attention_overlap_resources(true, &attr, &blocks));
            else
#endif
#ifdef HUTTER_B200_OUT_ROW_OWNER
            if (output) check(b200_out_row_owner_resources(&attr, &blocks));
            else
#endif
            if (arm == DedicatedIssuerQkv) check(b200_qkv_issuer_resources(2, &attr, &blocks));
            else check(b200_qkv_row_owner_resources(&attr, &blocks));
            std::cout << "\"regs_per_thread\":" << attr.numRegs << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes << ",\"blocks_per_sm_limit\":" << blocks << ',';
        }
        std::cout << (attention ? "\"attention_graph_nodes\":" : output ? "\"out_graph_nodes\":" : "\"qkv_graph_nodes\":")
                  << stage[arm][0].nodes
                  << ",\"sublayer_graph_nodes\":" << full[arm][0].nodes << '}';
    }
    std::cout << "},\"validation_modes\":[\"direct\",\"graph\"],\"validation_reference\":\""
              << qkv_names[reference] << "\",\"checks\":{";
    const auto tensors = sublayer_tensors(w.cases[0], w.tape);
    bool pass = true;
    for (int arm : arms) {
        std::cout << (arm == incumbent ? "\"" : ",\"") << qkv_names[arm] << "\":{";
        for (size_t j = 0; j < tensors.size(); ++j) {
            const auto& t = tensors[j];
            std::cout << (j ? ",\"" : "\"") << t.name << "\":";
            pass &= print_sublayer_check(checks[arm][j], t, t.ptr == w.cases[0].mid);
        }
        std::cout << '}';
    }
    std::cout << '}';
#if defined(HUTTER_B200_PAIRED_KEYS) || defined(HUTTER_B200_EARLY_KEYS)
    if (attention) {
        std::cout << ",\"attention_tail_cases\":[";
        std::vector<int> lengths{255,257,321,383,385,449};
#ifdef HUTTER_B200_EARLY_KEYS
        if (selected == EarlyKeys) lengths = {1,65,255,257,321,383,385,449,769};
#endif
        for (int length : lengths) {
            if (length != lengths.front()) std::cout << ',';
            pass &= check_attention_tail(w, selected, length, stream, incumbent);
        }
        std::cout << ']';
    }
#endif
#ifdef HUTTER_B200_EARLY_KEYS
    if (selected == EarlyKeys) print_early_key_overlap(w, stage_cases, stream);
#endif
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
}
