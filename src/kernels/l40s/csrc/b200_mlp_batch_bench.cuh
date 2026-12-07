// Included after the full-visit MLP benchmark and its graph timing helpers.
namespace mlp_batch_bench {
constexpr std::array<int, 2> sizes{16, 32};
static_assert(batch == 2 * sizes.front() && batch == sizes.back());

// Generate an independent reference for each half using the original B16
// schedule. All per-sequence arrays, including head-major Q/K/V and LSE, are
// contiguous across batch. Weights and position tables are shared.
template<class Visit>
void reference_halves(H100Visit p, H100VisitTape t, cudaStream_t s, Visit launch) {
    p.batch = sizes.front();
    launch(p, t, s);
    const int half_rows = p.batch * p.seq, half_elements = half_rows * width;
    p.x += half_elements;
    p.q += half_elements; p.k += half_elements; p.v += half_elements;
    p.attn += half_elements; p.mid += half_elements; p.y += half_elements;
    t.ln1 += half_elements; t.ln2 += half_elements; t.pre += half_rows * expanded;
    t.mean1 += half_rows; t.rstd1 += half_rows; t.mean2 += half_rows; t.rstd2 += half_rows;
    t.lse += half_rows * heads;
    launch(p, t, s);
}

void reference(int, H100Visit p, H100VisitTape t, cudaStream_t s) {
    reference_halves(p,t,s,[](const H100Visit& half, const H100VisitTape& tape, cudaStream_t stream) {
        mlp_pipe_bench::full(mlp_pipe_bench::Slices,half,tape,stream);
    });
}

struct Trial {
    const char* label;
    int batch_size, schedule, tile_rows;
};

int run(const std::vector<Trial>& trials) {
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
    check(configure_b200_mlp_loader(B200MlpLoaderSchedule::Slices));
    std::vector<int> arms;
    mlp_pipe_bench::Names labels{};
    std::array<int, mlp_pipe_bench::Count> batches{};
    for (const auto& trial : trials) {
        const int a = static_cast<int>(arms.size());
        arms.push_back(a);
        labels[a] = trial.label;
        batches[a] = trial.batch_size;
        check(configure_b200_mlp_loader(mlp_pipe_bench::loader_schedule(trial.schedule)));
    }
    for (int i = 0; i < inputs; ++i) {
        auto& p = w.cases[i];
        if (i) {
            allocate_qkv(w.storage, p);
            p.attn = w.storage.alloc<Bf>(elements);
            p.mid = w.storage.alloc<float>(elements);
        }
        qkv_sublayer(RowOwnerOut, p, w.tape, stream);
    }
    Graphs visits, stages;
    capture(visits, w, arms, [&](int a, H100Visit p, const H100VisitTape& t, cudaStream_t s) {
        p.batch = trials[a].batch_size;
        mlp_pipe_bench::full(trials[a].schedule, p, t, s);
    }, 4, stream);
    capture(stages, w, arms, [&](int a, H100Visit p, const H100VisitTape& t, cudaStream_t s) {
        p.batch = trials[a].batch_size;
        mlp_pipe_bench::mlp(trials[a].schedule, p, t, s);
    }, 1, stream);
    const auto full = measure(visits, arms, stream);
    const auto isolated = measure(stages, arms, stream);
    const auto confirmation = measure(visits, arms, stream);
    std::cout << std::setprecision(10) << "RESULT {";
    if (trials.front().batch_size == trials.back().batch_size)
        std::cout << "\"batch\":" << trials.front().batch_size;
    else
        std::cout << "\"batch_sizes\":[" << sizes[0] << ',' << sizes[1] << ']';
    std::cout << ",\"sequence\":" << seq << ",\"width\":" << width << ",\"expanded\":" << expanded
              << ",\"inputs\":" << inputs << ",\"sms\":" << prop.multiProcessorCount
              << ",\"validation_reference\":\"two_independent_batch16_original_slice_visits\""
              << ",\"graph_nodes\":{\"full\":" << visits[0][0].nodes << ",\"mlp\":" << stages[0][0].nodes << '}';
    std::cout << ",\"resources\":{";
    for (int a : arms) {
        const auto& trial = trials[a];
        cudaFuncAttributes attr{};
        int blocks_per_sm, threads, shared;
        check(b200_mlp_loader_resources(mlp_pipe_bench::loader_schedule(trial.schedule), &attr,
                                        &blocks_per_sm, &threads, &shared));
        std::cout << (a ? ",\"" : "\"") << trial.label << "\":{\"tile_rows\":" << trial.tile_rows
                  << ",\"grid_blocks\":" << trial.batch_size * seq / trial.tile_rows
                  << ",\"threads_per_block\":" << threads << ",\"registers_per_thread\":" << attr.numRegs
                  << ",\"launch_dynamic_shared_bytes\":" << shared
                  << ",\"occupancy_api_blocks_per_sm\":" << blocks_per_sm << '}';
    }
    std::cout << '}';
    auto print_suite = [&](const char* name, const Times& times) {
        std::cout << ",\"" << name << "\":{";
        for (int a : arms) {
            std::cout << (a ? ",\"" : "\"") << labels[a] << "\":";
            print_samples(times[a]);
        }
        std::cout << '}';
    };
    print_suite("timing", full);
    print_suite("mlp_timing", isolated);
    print_suite("confirmation_timing", confirmation);
    const bool pass = mlp_pipe_bench::verify_mlp_outputs(w, visits, stream, arms, labels, reference, true, batches.data());
    std::cout << ",\"outputs_pass\":" << (pass ? "true" : "false") << "}\n";
    check(cudaStreamDestroy(stream));
    return pass ? 0 : 2;
}

int batch_sweep() {
    return run({{"batch16", 16, mlp_pipe_bench::ResidualPrefetch4, 64},
                {"batch32", 32, mlp_pipe_bench::ResidualPrefetch4, 64}});
}

#ifdef HUTTER_B200_MLP_WEIGHT_ROWS
int batch32_rows() {
    using namespace mlp_pipe_bench;
    return mlp_batch_bench::run({{"prefetch4", 32, ResidualPrefetch4, 64}, {"slices", 32, Slices, 64},
                                 {"rows128", 32, Rows128, 128}, {"rows128_split_down", 32, Rows128SplitDown, 128}});
}
#endif
}  // namespace mlp_batch_bench
