// Included after the MLP suite, inside the forward benchmark's anonymous namespace.
namespace head_handoff_bench {
enum class Suite { Handoff, Half, Global, Queue, QueueResidency, QkvLookahead };
constexpr int baseline = 0, candidate = 1, lookahead = 2, old_fused = 3, cluster_control = 4;
constexpr int batch_all = 5, tile_all = 6, static_independent = 7;
#ifdef HUTTER_B200_QUEUE_RESIDENCY
enum ResidencyArm { coop_148 = 1, coop_296, ordinary_148, ordinary_296 };
#include "b200_residency_report.cuh"

bool cooperative_arm(int arm) {
    return arm == coop_148 || arm == coop_296;
}

int residency_grid(int arm) {
    return arm == coop_148 || arm == ordinary_148 ? 148 : 296;
}

cudaError_t probe_residency(int arm, const H100Visit& p, const H100VisitTape& tape, cudaStream_t stream,
                            unsigned* scratch, unsigned long long* trace = nullptr) {
    check(cudaGetLastError());
    const auto status = launch_b200_queue_residency(p, tape, stream, residency_grid(arm),
                                                    cooperative_arm(arm), scratch, trace);
    if (status == cudaSuccess) check(cudaStreamSynchronize(stream));
    else (void)cudaGetLastError();  // A rejected cooperative grid leaves no kernel to synchronize.
    return status;
}

void print_admission(cudaError_t status) {
    std::cout << "\"admitted\":" << (status == cudaSuccess ? "true" : "false")
              << ",\"error_code\":" << int(status) << ",\"error_name\":\"" << cudaGetErrorName(status)
              << "\",\"description\":\"" << cudaGetErrorString(status) << '"';
}

bool report_residency(Workload& w, const std::vector<int>& arms, const mlp_pipe_bench::Names& names,
                      unsigned* scratch, cudaStream_t s) {
    const size_t base = 7 * batch * seq / 64;
    auto* trace = w.storage.alloc<unsigned long long>(base + 4 * 296);
    std::cout << ",\"residency_trace\":{";
    bool pass = true;
    for (size_t j = 1; j < arms.size(); ++j) {
        const int arm = arms[j], grid = residency_grid(arm);
        check(cudaMemsetAsync(trace, 0, (base + 4 * grid) * sizeof(*trace), s));
        const auto status = probe_residency(arm, w.cases[0], w.tape, s, scratch, trace);
        std::cout << (j == 1 ? "\"" : ",\"") << names[arm] << "\":{";
        print_admission(status);
        if (status == cudaSuccess) {
            std::vector<unsigned long long> intervals(4 * grid);
            check(cudaMemcpy(intervals.data(), trace + base, intervals.size() * sizeof(*trace), cudaMemcpyDeviceToHost));
            std::cout << ",\"observed\":";
            pass &= print_queue_residency_report(intervals.data(), grid);
        }
        std::cout << '}';
    }
    std::cout << '}';
    return pass;
}
#endif

mlp_pipe_bench::Names arm_names(Suite suite) {
    mlp_pipe_bench::Names names{};
    names[baseline] = "baseline";
#ifdef HUTTER_B200_QUEUE_RESIDENCY
    if (suite == Suite::QueueResidency) {
        names[coop_148] = "coop_148";
        names[coop_296] = "coop_296";
        names[ordinary_148] = "ordinary_148";
        names[ordinary_296] = "ordinary_296";
        return names;
    }
#endif
    if (suite == Suite::Global || suite == Suite::Queue) {
        names[candidate] = suite == Suite::Queue ? "ready_first" : "batch";
        names[lookahead] = suite == Suite::Queue ? "alternate" : "tile";
        names[batch_all] = "batch_all";
        names[tile_all] = "tile_all";
        names[static_independent] = "static_independent";
    } else if (suite == Suite::Half) {
        names[old_fused] = "old_fused";
        names[cluster_control] = "cluster_control";
        names[candidate] = "half";
        names[lookahead] = "local_first";
    } else {
        names[candidate] = suite == Suite::Handoff ? "fused" : "early";
        names[lookahead] = suite == Suite::Handoff ? "lookahead" : "loader";
    }
    return names;
}

#if defined(HUTTER_B200_HEAD_HALF) || defined(HUTTER_B200_GLOBAL_HANDOFF)
bool stress_projection(Workload& w, const Graphs& stages, const mlp_pipe_bench::Names& names,
                       const std::vector<int>& arms, cudaStream_t s) {
    constexpr int repeats = 8;
    std::vector<Stats> host(inputs * repeats * arms.size());
    auto* dev = w.storage.alloc<Stats>(host.size());
    auto* reference = w.storage.alloc<float>(elements);
    const size_t bytes = host.size() * sizeof(Stats);
    check(cudaMemsetAsync(dev, 0, bytes, s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const visit_check::Tensor mid{"mid", p.mid, elements, false};
        project_qkv(RowOwnerOut, p, w.tape, s);
        attend(RowOwnerOut, p, w.tape, s);
        project_out(RowOwnerOut, p, w.tape, s);
        check(cudaMemcpyAsync(reference, p.mid, mid.bytes(), cudaMemcpyDeviceToDevice, s));
        for (int r = 0; r < repeats; ++r) {
            for (size_t a = 0; a < arms.size(); ++a) {
                check(cudaMemsetAsync(p.mid, 0xff, mid.bytes(), s));
                check(cudaGraphLaunch(stages[arms[a]][i].exec, s));
                auto* sample = dev + (i * repeats + r) * arms.size() + a;
                block_diagnose::compare_tensor(mid, reference, p.x, sample, s);
            }
        }
    }
    check(cudaMemcpyAsync(host.data(), dev, bytes, cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    bool pass = true;
    std::cout << ",\"stress_repeats_per_input\":" << repeats << ",\"stress_checks\":{";
    const visit_check::Tensor mid{"mid", w.cases[0].mid, elements, false};
    for (size_t a = 0; a < arms.size(); ++a) {
        SublayerCheck check{};
        for (size_t j = a; j < host.size(); j += arms.size()) check.observe(host[j]);
        std::cout << (a ? ",\"" : "\"") << names[arms[a]] << "\":";
        pass &= print_sublayer_check(check, mid, true);
    }
    std::cout << '}';
    return pass;
}
#endif

#ifdef HUTTER_B200_GLOBAL_HANDOFF
void global_pair(Suite suite, int arm, const H100Visit& p, const H100VisitTape& tape, cudaStream_t s,
                 unsigned* scratch, unsigned long long* trace = nullptr) {
    if (arm == batch_all || arm == tile_all)
        check(launch_b200_global_all(p, tape, s, arm == tile_all, scratch, trace));
#ifdef HUTTER_B200_GLOBAL_QUEUE
    else if (arm == static_independent)
        check(launch_b200_static_independent(p, tape, s, scratch, trace));
    else if (suite == Suite::Queue)
        check(launch_b200_global_queue(p, tape, s, int(arm == lookahead), scratch, trace));
#endif
    else
        check(launch_b200_global_handoff(p, tape, s, arm == lookahead, scratch, trace));
}

bool check_global_release_order(Workload& w, unsigned* scratch, const mlp_pipe_bench::Names& names,
                                Suite suite, const std::vector<int>& arms, cudaStream_t s) {
    using Trace = std::array<unsigned long long, heads + 1>;
    const int tiles = batch * seq / 64;
    std::vector<Trace> host(tiles);
    const size_t base_words = tiles * (heads + 1);
    const size_t trace_words = base_words + (suite == Suite::Queue ? 2 * tiles : 0);
    auto* trace = w.storage.alloc<unsigned long long>(trace_words);
    std::cout << ",\"release_trace\":{";
    bool pass = true;
    for (int arm : arms) {
        std::cout << (arm == arms.front() ? "\"" : ",\"") << names[arm] << "\":[";
        const bool queued = suite == Suite::Queue && (arm == candidate || arm == lookahead);
        int trace_grid = 0;
#ifdef HUTTER_B200_GLOBAL_QUEUE
        if (queued) {
            int capacity = 0;
            cudaFuncAttributes attr{};
            check(b200_global_queue_resources(int(arm == lookahead), true, &trace_grid, &capacity, &attr));
            if (trace_grid < 1) throw std::runtime_error("Empty queue trace grid");
        }
#endif
        for (int i = 0; i < inputs; ++i) {
            check(cudaMemsetAsync(trace, 0, trace_words * sizeof(*trace), s));
            global_pair(suite, arm, w.cases[i], w.tape, s, scratch, trace);
            check(cudaMemcpyAsync(host.data(), trace, tiles * sizeof(Trace), cudaMemcpyDeviceToHost, s));
            std::vector<std::array<unsigned long long, 2>> workers(queued ? tiles : 0);
            if (queued)
                check(cudaMemcpyAsync(workers.data(), trace + base_words, tiles * sizeof(workers.front()),
                                      cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
            std::vector<unsigned long long> ready(tiles);
            unsigned long long first_start = host.front()[heads];
            int incomplete = 0, too_early = 0;
            for (int tile = 0; tile < tiles; ++tile) {
                const auto& t = host[tile];
                ready[tile] = *std::max_element(t.begin(), t.begin() + heads);
                first_start = std::min(first_start, t[heads]);
                incomplete += std::find(t.begin(), t.end(), 0ull) != t.end();
                too_early += t[heads] < ready[tile];
            }
            const auto last_ready = *std::max_element(ready.begin(), ready.end());
            const int early = std::count_if(host.begin(), host.end(),
                                            [&](const Trace& t) { return t[heads] < last_ready; });
            const int ready_at_start = std::count_if(ready.begin(), ready.end(),
                                        [&](unsigned long long time) { return time <= first_start; });
            int invalid_workers = 0, different_workers = 0;
            std::vector<int> projections_per_worker(trace_grid, 0);
            for (const auto& pair : workers) {
                invalid_workers += !pair[0] || !pair[1] ||
                                   std::max(pair[0], pair[1]) > static_cast<unsigned>(trace_grid);
                different_workers += pair[0] != pair[1];
                if (pair[1] && pair[1] <= static_cast<unsigned>(trace_grid))
                    ++projections_per_worker[pair[1] - 1];
            }
            const bool batch_gate = arm == batch_all || (suite == Suite::Global && arm == candidate);
            const bool ordered = !incomplete && !too_early && !invalid_workers && (!batch_gate || !early);
            std::cout << (i ? ",{" : "{") << "\"tiles\":" << tiles
                      << ",\"projections_before_last_ready\":" << early
                      << ",\"tiles_ready_at_first_projection\":" << ready_at_start
                      << ",\"first_projection_minus_last_ready_ns\":"
                      << static_cast<long long>(first_start) - static_cast<long long>(last_ready)
                      << ",\"missing_tiles\":" << incomplete << ",\"own_tile_violations\":" << too_early;
            if (queued) {
                std::cout << ",\"cross_worker_projections\":" << different_workers
                          << ",\"invalid_worker_ids\":" << invalid_workers
                          << ",\"workers_doing_projection\":"
                          << std::count_if(projections_per_worker.begin(), projections_per_worker.end(),
                                           [](int count) { return count != 0; })
                          << ",\"max_projections_per_worker\":"
                          << *std::max_element(projections_per_worker.begin(), projections_per_worker.end());
            }
            std::cout << ",\"pass\":" << (ordered ? "true" : "false") << '}';
            pass &= ordered;
        }
        std::cout << ']';
    }
    std::cout << '}';
    return pass;
}
#endif

#ifdef HUTTER_B200_GLOBAL_QUEUE
void print_queue_resources(const mlp_pipe_bench::Names& names) {
    std::cout << ",\"queue_resources\":{";
    for (int arm : {static_independent, candidate, lookahead}) {
        std::cout << (arm == static_independent ? "\"" : ",\"") << names[arm] << "\":{";
        for (bool traced : {false, true}) {
            int grid = 0, capacity = 0, registers = 0;
            cudaFuncAttributes attr{};
            if (arm == static_independent)
                check(b200_static_independent_resources(traced, &capacity, &grid, &registers));
            else {
                check(b200_global_queue_resources(int(arm == lookahead), traced, &grid, &capacity, &attr));
                registers = attr.numRegs;
            }
            std::cout << (traced ? ",\"trace\":{" : "\"timed\":{")
                      << "\"grid_blocks\":" << grid << ",\"capacity_blocks_per_sm\":" << capacity
                      << ",\"registers_per_thread\":" << registers;
            if (arm != static_independent)
                std::cout << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                          << ",\"static_shared_bytes\":" << attr.sharedSizeBytes;
            std::cout << '}';
        }
        std::cout << '}';
    }
    std::cout << '}';
}
#endif

int run(Suite suite, const std::string& profile = {}, const std::string& attention = "baseline") {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name, "B200")) throw std::runtime_error("Expected B200");
    Workload w;
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(configure_h100_reference());
    check(configure_b200_attention_lanes());
    check(configure_b200_qkv_issuer());
    check(configure_b200_qkv_row_owner());
    check(configure_b200_out_row_owner());
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    if (attention != "baseline" && attention != "fused" && attention != "lookahead")
        throw std::runtime_error("Unknown fixed attention schedule: " + attention);
    const bool compare_pair = suite != Suite::QkvLookahead;
    const bool residency = suite == Suite::QueueResidency;
    const bool global = suite == Suite::Global || suite == Suite::Queue || residency;
    if (suite == Suite::Half || suite == Suite::Handoff || attention != "baseline")
        check(configure_b200_head_handoff());
#ifdef HUTTER_B200_HEAD_HALF
    if (suite == Suite::Half) check(configure_b200_head_half());
#endif
#ifdef HUTTER_B200_GLOBAL_HANDOFF
    unsigned* scratch = nullptr;
    if (global) {
        int words = batch * seq / 64 + 1;
        if (suite == Suite::Global) check(configure_b200_global_handoff());
        check(configure_b200_global_all());
#ifdef HUTTER_B200_GLOBAL_QUEUE
        if (suite == Suite::Queue || residency) {
            check(configure_b200_global_queue());
            words = b200_global_queue_scratch_words(batch * seq / 64);
        }
#endif
#ifdef HUTTER_B200_QUEUE_RESIDENCY
        if (residency) check(configure_b200_queue_residency());
#endif
        scratch = w.storage.alloc<unsigned>(words);
    }
#endif
    if (suite == Suite::QkvLookahead) check(configure_b200_qkv_lookahead_owner());

    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage, p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        project_qkv(RowOwnerOut, p, w.tape, s);
    }
    std::vector<int> arms{baseline, candidate, lookahead};
    if (suite == Suite::Half) arms = {baseline, cluster_control, old_fused, candidate, lookahead};
    if (suite == Suite::Global) arms = {baseline, candidate, lookahead, batch_all, tile_all};
    if (suite == Suite::Queue) arms = {baseline, batch_all, tile_all, static_independent, candidate, lookahead};
    const auto names = arm_names(suite);
#ifdef HUTTER_B200_QUEUE_RESIDENCY
    std::vector<std::pair<int,cudaError_t>> admissions;
    if (residency) {
        if (prop.multiProcessorCount != 148) throw std::runtime_error("Queue residency test expects a 148-SM B200");
        check(cudaStreamSynchronize(s));
        arms = {baseline};
        for (int arm : {coop_148, coop_296, ordinary_148, ordinary_296}) {
            if (!profile.empty()) {
                arms.push_back(arm);  // The caller profiles arms already admitted and validated.
                continue;
            }
            if (!cooperative_arm(arm) && std::find(arms.begin(), arms.end(), coop_296) != arms.end()) break;
            const auto status = probe_residency(arm, w.cases[0], w.tape, s, scratch);
            admissions.emplace_back(arm, status);
            std::cerr << "Launch probe " << names[arm] << " " << cudaGetErrorName(status) << std::endl;
            if (status == cudaSuccess) arms.push_back(arm);
        }
    }
#endif
    auto stage = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        if (compare_pair) {
            if (a == baseline) {
                attend(RowOwnerOut, p, t, st);
                project_out(RowOwnerOut, p, t, st);
#ifdef HUTTER_B200_GLOBAL_HANDOFF
            } else if (global) {
#ifdef HUTTER_B200_QUEUE_RESIDENCY
                if (residency) {
                    check(launch_b200_queue_residency(p, t, st, residency_grid(a), cooperative_arm(a), scratch));
                    return;
                }
#endif
                global_pair(suite, a, p, t, st, scratch);
#endif
#ifdef HUTTER_B200_HEAD_HALF
            } else if (a == cluster_control) {
                check(launch_b200_head_cluster_control(p, t, st));
                project_out(RowOwnerOut, p, t, st);
            } else if (suite == Suite::Half && a != old_fused) {
                check(launch_b200_head_half(p, t, st, a == lookahead));
#endif
            } else {
                check(launch_b200_head_handoff(p, t, st, a == lookahead || a == old_fused));
            }
        } else if (a == baseline) {
            project_qkv(RowOwnerOut, p, t, st);
        } else {
            check(launch_b200_qkv_lookahead_owner(p, t, a == lookahead, st));
        }
    };
    if (!profile.empty()) {
        const auto found = std::find_if(arms.begin(), arms.end(), [&](int a) { return profile == names[a]; });
        if (found == arms.end()) throw std::runtime_error("Unknown profile arm: " + profile);
        for (int warm = 0; warm < 4; ++warm)
            for (const auto& p : w.cases) stage(*found, p, w.tape, s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        stage(*found, w.cases[0], w.tape, s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(s));
        return 0;
    }
    auto visit = [&](int a, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
        if (compare_pair) project_qkv(RowOwnerOut, p, t, st);
        stage(a, p, t, st);
        if (suite == Suite::QkvLookahead) {
            if (attention == "baseline") {
                attend(RowOwnerOut, p, t, st);
                project_out(RowOwnerOut, p, t, st);
            } else {
                check(launch_b200_head_handoff(p, t, st, attention == "lookahead"));
            }
        }
        mlp_pipe_bench::mlp(mlp_pipe_bench::Slices, p, t, st);
    };
    Graphs full, stages;
    for (int a : arms) {
        std::cerr << "Checking forward progress for " << names[a] << std::endl;
        visit(a, w.cases[0], w.tape, s);
        check(cudaStreamSynchronize(s));
        const bool split_pair = a == baseline || (!residency && a == cluster_control);
        const bool fused = compare_pair ? !split_pair : attention != "baseline";
        size_t setup_nodes = 0;
#ifdef HUTTER_B200_QUEUE_RESIDENCY
        if (residency && !split_pair && !cooperative_arm(a)) setup_nodes = 1;  // Stream-ordered queue reset.
#endif
        capture(full, w, {a}, visit, (fused ? 3 : 4) + setup_nodes, s);
        capture(stages, w, {a}, stage, (compare_pair && split_pair ? 2 : 1) + setup_nodes, s);
    }
    const auto full_times = measure(full, arms, s);
    const auto stage_times = measure(stages, arms, s);
    const auto confirm = measure(full, arms, s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << prop.multiProcessorCount << ",\"selected_mlp\":\"slices\""
              << ",\"selected_attention\":\"" << (compare_pair ? "varied" : attention) << '"'
              << ",\"validation_reference\":\"direct_baseline_qkv_plus_"
              << (compare_pair ? "baseline" : attention) << "_attention_plus_32_channel_gelu\""
              << ",\"graph_nodes\":{";
    const char* stage_name = compare_pair ? "pair" : "qkv";
    for (int a : arms) {
        std::cout << (a == baseline ? "\"" : ",\"") << names[a] << "\":{\"full\":" << full[a][0].nodes
                  << ",\"" << stage_name << "\":" << stages[a][0].nodes << '}';
    }
    std::cout << '}';
#ifdef HUTTER_B200_QUEUE_RESIDENCY
    if (residency) {
        std::cout << ",\"admissions\":{";
        for (size_t j = 0; j < admissions.size(); ++j) {
            const auto [arm,status] = admissions[j];
            std::cout << (j ? ",\"" : "\"") << names[arm] << "\":{\"requested_blocks\":" << residency_grid(arm) << ',';
            print_admission(status);
            std::cout << '}';
        }
        std::cout << "},\"grid_resources\":{";
        for (bool coop : {true, false}) {
            int capacity = 0;
            cudaFuncAttributes attr{};
            check(b200_queue_residency_resources(coop, &capacity, &attr));
            std::cout << (coop ? "\"cooperative\":{" : ",\"ordinary\":{")
                      << "\"predicted_blocks_per_sm\":" << capacity << ",\"registers_per_thread\":" << attr.numRegs
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes << '}';
        }
        std::cout << '}';
    }
#endif
#ifdef HUTTER_B200_GLOBAL_HANDOFF
    if (suite == Suite::Global) {
        int producers = 0, consumers = 0, shared = 0, all_workers = 0, all_shared = 0;
        check(b200_global_handoff_resources(&producers, &consumers, &shared));
        check(b200_global_all_resources(&all_workers, &all_shared));
        std::cout << ",\"workers\":{\"producer_blocks\":" << producers
                  << ",\"consumer_blocks\":" << consumers << ",\"shared_bytes_per_block\":" << shared
                  << ",\"all_worker_blocks\":" << all_workers << ",\"all_worker_shared_bytes_per_block\":"
                  << all_shared << '}';
    }
#endif
#ifdef HUTTER_B200_GLOBAL_QUEUE
    if (suite == Suite::Queue) print_queue_resources(names);
#endif
    if (compare_pair && !global) {
        std::cout << ",\"cluster_resources\":{";
        bool first_arm = true;
        for (int a : arms) {
            if (a == baseline || a == cluster_control) continue;
            cudaFuncAttributes attr{};
            int max_clusters = 0;
            auto resources = b200_head_handoff_resources;
#ifdef HUTTER_B200_HEAD_HALF
            if (suite == Suite::Half && a != old_fused) resources = b200_head_half_resources;
#endif
            check(resources(a == lookahead || a == old_fused, &attr, &max_clusters));
            std::cout << (first_arm ? "\"" : ",\"") << names[a]
                      << "\":{\"registers_per_thread\":" << attr.numRegs
                      << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                      << ",\"max_dynamic_shared_bytes\":" << attr.maxDynamicSharedSizeBytes
                      << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                      << ",\"max_active_clusters_device\":" << max_clusters << '}';
            first_arm = false;
        }
        std::cout << '}';
    }
    auto timings = [&](const char* key, const Times& times) {
        std::cout << ",\"" << key << "\":{";
        for (int a : arms) {
            std::cout << (a == baseline ? "\"" : ",\"") << names[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    timings("timing", full_times);
    timings(compare_pair ? "pair_timing" : "qkv_timing", stage_times);
    timings("confirmation_timing", confirm);
    bool pass = mlp_pipe_bench::verify_mlp_outputs(w, full, s, arms, names, visit, true);
#if defined(HUTTER_B200_HEAD_HALF) || defined(HUTTER_B200_GLOBAL_HANDOFF)
    const std::vector<int> checked = global ? std::vector<int>(arms.begin() + 1, arms.end())
                                            : std::vector<int>{candidate, lookahead};
    if ((suite == Suite::Half || global) && !checked.empty()) pass &= stress_projection(w, stages, names, checked, s);
#endif
#ifdef HUTTER_B200_GLOBAL_HANDOFF
    if (global && !residency) pass &= check_global_release_order(w, scratch, names, suite, checked, s);
#endif
#ifdef HUTTER_B200_QUEUE_RESIDENCY
    if (residency) {
        pass &= report_residency(w, arms, names, scratch, s);
        const auto ran = [&](int a) { return std::find(arms.begin(), arms.end(), a) != arms.end(); };
        pass &= ran(coop_148) && (ran(coop_296) || (ran(ordinary_148) && ran(ordinary_296)));
        size_t one = 0, two = 0;
        int per_sm = 0, reserved = 0;
        const auto budget = b200_queue_dynamic_smem_budget(&one, &two, &per_sm, &reserved);
        std::cout << ",\"cooperative_smem_budget\":{\"query_error\":" << int(budget);
        if (budget == cudaSuccess)
            std::cout << ",\"one_block_dynamic_bytes\":" << one << ",\"two_blocks_dynamic_bytes\":" << two
                      << ",\"per_sm_bytes\":" << per_sm << ",\"reserved_per_block_bytes\":" << reserved;
        else (void)cudaGetLastError();
        std::cout << '}';
    }
#endif
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return pass ? 0 : 1;
}
} // namespace head_handoff_bench
