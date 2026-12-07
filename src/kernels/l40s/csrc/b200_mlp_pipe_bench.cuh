// Included after block_diagnose, in the attention benchmark's anonymous namespace.
namespace mlp_pipe_bench {
enum Arm { Baseline, Candidate, Lut, SplitWeights,
#ifdef HUTTER_B200_MLP_LOADER
           Loader, Grouped, GroupedTwo, Compact, Rolling,
#endif
#ifdef HUTTER_B200_MLP_SLICES
           Slices, SlicesInterleaved, PvStreamed,
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
           Rows128SplitDown, Rows128,
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
           Cap64, HalfGated, HalfReady,
#endif
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
           ResidualPrefetch2, ResidualPrefetch4,
#endif
           Count };
using Names = std::array<const char*, Count>;
constexpr Names names{"baseline", "candidate", "lut", "split_weights"
#ifdef HUTTER_B200_MLP_LOADER
                      , "loader", "grouped", "grouped_two", "compact", "rolling"
#endif
#ifdef HUTTER_B200_MLP_SLICES
                      , "slices", "interleaved", "streamed"
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
                      , "rows128_split_down", "rows128"
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
                      , "cap64", "half_gated", "half_ready"
#endif
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
                      , "prefetch2", "prefetch4"
#endif
};
static_assert(Count <= graph_capacity);
enum class Suite { Pipe, Loader, Compact, Slices, PvSlices, WeightRows, HalfReady, ResidualPrefetch };

std::vector<int> suite_arms(Suite suite) {
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
    if (suite == Suite::ResidualPrefetch) return {Slices, ResidualPrefetch2, ResidualPrefetch4};
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
    if (suite == Suite::HalfReady) return {Slices, Cap64, Rows128SplitDown, HalfGated, HalfReady};
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
    if (suite == Suite::WeightRows) return {Slices, Rows128SplitDown, Rows128};
#endif
#ifdef HUTTER_B200_MLP_SLICES
    if (suite == Suite::Slices) return {Rolling, Slices, SlicesInterleaved};
    if (suite == Suite::PvSlices) return {Rolling, PvStreamed};
#endif
#ifdef HUTTER_B200_MLP_LOADER
    if (suite == Suite::Loader) return {Candidate, Loader, Grouped, GroupedTwo};
    if (suite == Suite::Compact) return {Loader, Compact, Rolling};
#endif
    return {Baseline, Candidate, Lut, SplitWeights};
}

#ifdef HUTTER_B200_MLP_LOADER
B200MlpLoaderSchedule loader_schedule(int arm) {
    switch (arm) {
        case Loader: return B200MlpLoaderSchedule::Loader;
        case Grouped: return B200MlpLoaderSchedule::Grouped;
        case GroupedTwo: return B200MlpLoaderSchedule::GroupedTwo;
        case Compact: return B200MlpLoaderSchedule::Compact;
        case Rolling: return B200MlpLoaderSchedule::Rolling;
#ifdef HUTTER_B200_MLP_SLICES
        case Slices: return B200MlpLoaderSchedule::Slices;
        case SlicesInterleaved: return B200MlpLoaderSchedule::SlicesInterleaved;
#endif
#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
        case Rows128SplitDown: return B200MlpLoaderSchedule::Rows128SplitDown;
        case Rows128: return B200MlpLoaderSchedule::Rows128;
#endif
#ifdef HUTTER_B200_MLP_HALF_READY
        case Cap64: return B200MlpLoaderSchedule::SlicesOneBlock;
        case HalfGated: return B200MlpLoaderSchedule::Rows128HalfGated;
        case HalfReady: return B200MlpLoaderSchedule::Rows128HalfEarly;
#endif
#ifdef HUTTER_B200_MLP_RESIDUAL_PREFETCH
        case ResidualPrefetch2: return B200MlpLoaderSchedule::SlicesPrefetch2;
        case ResidualPrefetch4: return B200MlpLoaderSchedule::SlicesPrefetch4;
#endif
        default: throw std::runtime_error("Unknown MLP weight-loader schedule");
    }
}
#endif

void mlp(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
#ifdef HUTTER_B200_MLP_LOADER
    if (arm >= Loader) {
        check(launch_b200_mlp_loader(p, t, loader_schedule(arm), s));
        return;
    }
#endif
    if (arm == Candidate) {
        check(launch_b200_mlp_pipe(p, t, s));
        return;
    }
    auto schedule = B200MlpSchedule::WideTmemActivation;
    if (arm == Lut) schedule = B200MlpSchedule::WideTmemGeluLut;
    if (arm == SplitWeights) schedule = B200MlpSchedule::WideSplitWeights;
    check(launch_b200_mlp(p, t, schedule, s));
}

void full(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s) {
    qkv_sublayer(RowOwnerOut, p, t, s);
    mlp(arm, p, t, s);
}

template<class Reference = decltype(&full)>
bool verify_mlp_outputs(Workload& w, const Graphs& graphs, cudaStream_t s,
                        const std::vector<int>& arms, const Names& labels,
                        Reference direct = full, bool report_exact = false,
                        const int* arm_batches = nullptr,
                        bool (*print_check)(int, const SublayerCheck&, const visit_check::Tensor&, bool) = nullptr) {
    const auto layout = visit_check::tensors(w.cases[0], w.tape);
    std::vector<void*> ref(layout.size());
    const float* ref_mid = nullptr;
    for (size_t j = 0; j < ref.size(); ++j) {
        ref[j] = w.storage.alloc<unsigned char>(layout[j].bytes());
        if (layout[j].ptr == w.cases[0].mid) ref_mid = static_cast<const float*>(ref[j]);
    }
    std::vector<Stats> samples(inputs * Count * layout.size());
    const size_t bytes = samples.size() * sizeof(Stats);
    auto* dev = w.storage.alloc<Stats>(samples.size());
    check(cudaMemsetAsync(dev, 0, bytes, s));
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        const auto tensors = visit_check::tensors(p, w.tape);
        auto clear = [&] {
            for (const auto& t : tensors) check(cudaMemsetAsync(t.ptr, 0xff, t.bytes(), s));
        };
        clear();
        direct(arms.front(), p, w.tape, s);
        for (size_t j = 0; j < ref.size(); ++j)
            check(cudaMemcpyAsync(ref[j], tensors[j].ptr, tensors[j].bytes(), cudaMemcpyDeviceToDevice, s));
        for (const int a : arms) {
            clear();
            check(cudaGraphLaunch(graphs[a][i].exec, s));
            for (size_t j = 0; j < ref.size(); ++j) {
                auto t = tensors[j];
                if (arm_batches) t.size = (t.size / p.batch) * arm_batches[a];
                const float* residual = t.ptr == p.y ? ref_mid : t.ptr == p.mid ? p.x : nullptr;
                block_diagnose::compare_tensor(t, ref[j], residual, dev + (i*Count + a)*ref.size() + j, s);
            }
        }
    }
    check(cudaMemcpyAsync(samples.data(), dev, bytes, cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    bool pass = true;
    std::cout << ",\"checks\":{";
    for (const int a : arms) {
        bool arm_pass = true, exact = true;
        std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":{";
        for (size_t j = 0; j < ref.size(); ++j) {
            const auto& t = layout[j];
            SublayerCheck c{};
            for (int i = 0; i < inputs; ++i) c.observe(samples[(i*Count + a)*layout.size() + j]);
            exact &= c.mismatched == 0 && c.nonfinite == 0;
            std::cout << (j ? ",\"" : "\"") << t.name << "\":";
            const bool residual = t.ptr == w.cases[0].y || t.ptr == w.cases[0].mid;
            arm_pass &= print_check ? print_check(a, c, t, residual) : print_sublayer_check(c, t, residual);
        }
        if (report_exact) std::cout << ",\"bitwise_equal\":" << (exact ? "true" : "false");
        std::cout << ",\"all_pass\":" << (arm_pass ? "true" : "false") << '}';
        pass &= arm_pass;
    }
    std::cout << '}';
    return pass;
}

#ifdef HUTTER_B200_MLP_HALF_READY
#include "b200_mlp_half_trace_bench.cuh"
#endif

int run(int profile_arm = -1, Suite suite = Suite::Pipe, int attention_mlp = -1) {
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
    check(configure_b200_mlp());
    check(configure_b200_mlp_pipe());
    check(init_b200_mlp_gelu_lut(s));
    auto arms = suite_arms(suite);
    if (suite == Suite::PvSlices && attention_mlp != -1) arms.front() = attention_mlp;
    const int baseline = arms.front();
    Names labels = names;
    labels[baseline] = "baseline";
    const char* reference = "direct_row_owner_attention_plus_wide_tmem_activation";
#ifdef HUTTER_B200_MLP_LOADER
    if (suite != Suite::Pipe) {
        reference = suite == Suite::Compact ? "direct_row_owner_attention_plus_separate_loader"
                                           : "direct_row_owner_attention_plus_mlp_pipe";
        if (suite == Suite::Slices) reference = "direct_row_owner_attention_plus_rolling_loader";
        if (suite == Suite::PvSlices) reference = "direct_row_owner_attention_plus_selected_mlp";
        if (suite == Suite::WeightRows || suite == Suite::HalfReady || suite == Suite::ResidualPrefetch)
            reference = "direct_row_owner_attention_plus_64row_32channel_gelu";
        for (const int a : arms) {
#ifdef HUTTER_B200_MLP_SLICES
            if (a == PvStreamed) {
                check(configure_b200_attention_pv_slices());
                continue;
            }
#endif
            if (a != Candidate) check(configure_b200_mlp_loader(loader_schedule(a)));
        }
    }
#endif
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage, p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        qkv_sublayer(RowOwnerOut, p, w.tape, s);
    }
    auto isolated = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
#ifdef HUTTER_B200_MLP_SLICES
        if (suite == Suite::PvSlices) {
            if (arm == PvStreamed) check(launch_b200_attention_pv_slices(p, t, st));
            else attend(RowOwnerOut, p, t, st);
            return;
        }
#endif
        mlp(arm, p, t, st);
    };
    if (profile_arm != -1) {
        for (int warm = 0; warm < 4; ++warm)
            for (const auto& p : w.cases) isolated(profile_arm, p, w.tape, s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStart());
        isolated(profile_arm, w.cases[0], w.tape, s);
        check(cudaStreamSynchronize(s));
        check(cudaProfilerStop());
        check(cudaStreamDestroy(s));
        return 0;
    }

    auto visit = [&](int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t st) {
#ifdef HUTTER_B200_MLP_SLICES
        if (arm == PvStreamed) {
            project_qkv(RowOwnerOut, p, t, st);
            check(launch_b200_attention_pv_slices(p, t, st));
            project_out(RowOwnerOut, p, t, st);
            mlp(baseline, p, t, st);
            return;
        }
#endif
        full(arm, p, t, st);
    };
    if (suite != Suite::Pipe) {
        for (int a : arms) {
            std::cerr << "Checking forward progress for " << labels[a] << std::endl;
            visit(a, w.cases[0], w.tape, s);
            check(cudaStreamSynchronize(s));
        }
        std::cerr << "All " << arms.size() << " schedules completed their first forward pass" << std::endl;
    }
    Graphs blocks, stages;
    capture(blocks, w, arms, visit, 4, s);
    capture(stages, w, arms, isolated, 1, s);
    const auto full_times = measure(blocks, arms, s);
    const auto stage_times = measure(stages, arms, s);
    const auto confirm = measure(blocks, arms, s);
    std::cout << std::setprecision(10) << "RESULT {\"batch\":" << batch << ",\"sequence\":" << seq
              << ",\"width\":" << width << ",\"expanded\":" << expanded << ",\"inputs\":" << inputs
              << ",\"sms\":" << prop.multiProcessorCount
              << ",\"validation_reference\":\"" << reference << '"'
              << ",\"graph_nodes\":{\"full\":" << blocks[baseline][0].nodes
              << (suite == Suite::PvSlices ? ",\"attention\":" : ",\"mlp\":") << stages[baseline][0].nodes << '}';
    if (suite == Suite::PvSlices) std::cout << ",\"selected_mlp\":\"" << names[baseline] << '"';
    auto print_resources = [&](int a) {
        cudaFuncAttributes attr{};
        int active_blocks = 0, threads = 0, dynamic_bytes = 0;
#ifdef HUTTER_B200_MLP_LOADER
        if (a != Candidate) {
            check(b200_mlp_loader_resources(loader_schedule(a), &attr, &active_blocks, &threads, &dynamic_bytes));
        } else
#endif
        {
            check(b200_mlp_pipe_resources(&attr, &active_blocks));
            // The incumbent launches with its configured shared bytes and launch bound.
            threads = attr.maxThreadsPerBlock;
            dynamic_bytes = attr.maxDynamicSharedSizeBytes;
        }
        std::cout << "{\"registers_per_thread\":" << attr.numRegs << ",\"threads_per_block\":" << threads
                  << ",\"static_shared_bytes\":" << attr.sharedSizeBytes
                  << ",\"configured_dynamic_shared_bytes\":" << attr.maxDynamicSharedSizeBytes
                  << ",\"launch_dynamic_shared_bytes\":" << dynamic_bytes
                  << ",\"local_bytes_per_thread\":" << attr.localSizeBytes
                  << ",\"occupancy_api_blocks_per_sm\":" << active_blocks << '}';
    };
    if (suite != Suite::Pipe && suite != Suite::PvSlices) {
        std::cout << ",\"resources\":{";
        for (int a : arms) {
            std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":";
            print_resources(a);
        }
        std::cout << '}';
    } else if (suite == Suite::Pipe) {
        std::cout << ",\"candidate_resources\":";
        print_resources(Candidate);
    }
    auto print_suite = [&](const char* name, const Times& suite) {
        std::cout << ",\"" << name << "\":{";
        for (int a : arms) {
            std::cout << (a == arms.front() ? "\"" : ",\"") << labels[a] << "\":";
            print_samples(suite[a]);
        }
        std::cout << '}';
    };
    print_suite("timing", full_times);
    print_suite(suite == Suite::PvSlices ? "attention_timing" : "mlp_timing", stage_times);
    print_suite("confirmation_timing", confirm);
    const bool pass = verify_mlp_outputs(w, blocks, s, arms, labels, full,
                                        suite == Suite::WeightRows || suite == Suite::HalfReady || suite == Suite::ResidualPrefetch);
    bool trace_valid = true;
#ifdef HUTTER_B200_MLP_HALF_READY
    if (suite == Suite::HalfReady && pass) trace_valid = report_half_trace(w,s);
#endif
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(s));
    return trace_valid ? 0 : 2;
}
#ifdef HUTTER_B200_MLP_LOADER
int profile_loader(Suite suite, const std::string& name) {
    const auto arms = suite_arms(suite);
    for (const int arm : arms) {
        const char* label = arm == arms.front() ? "baseline" : names[arm];
        if (name == label) return mlp_pipe_bench::run(arm, suite);
    }
    throw std::runtime_error("Unknown MLP loader profile arm: " + name);
}
#endif
}  // namespace mlp_pipe_bench
