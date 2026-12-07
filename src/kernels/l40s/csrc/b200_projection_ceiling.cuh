// Included in the headroom benchmark after the shared graph timing helpers.
void print_projection_ceiling(Workload& w, cudaStream_t stream) {
    Storage storage;
    Graphs graphs;
    cublasHandle_t handle{};
    auto blas = [](cublasStatus_t err) {
        if (err != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(err));
    };
    blas(cublasCreate(&handle));
    blas(cublasSetStream(handle, stream));
    constexpr size_t workspace_bytes = 32u << 20;
    blas(cublasSetWorkspace(handle, storage.alloc<unsigned char>(workspace_bytes), workspace_bytes));

    constexpr std::array<int,2> channels{3 * width, width};
    const std::array<const Bf*,2> weights{w.cases[0].qkv_w, w.cases[0].out_w};
    std::array<std::array<Bf*,inputs>,2> x{}, y{};
    const float one = 1.f, zero = 0.f;
    for (int i = 0; i < inputs; ++i) {
        const auto& p = w.cases[i];
        check(launch_h100_reference_qkv(p, w.tape, stream));
        check(launch_h100_reference_attention(p, w.tape, stream));
        const std::array<const Bf*,2> operands{w.tape.ln1, p.attn};
        for (int arm : {0, 1}) {
            x[arm][i] = storage.alloc<Bf>(elements);
            y[arm][i] = storage.alloc<Bf>(rows * channels[arm]);
            check(cudaMemcpyAsync(x[arm][i], operands[arm], elements * sizeof(Bf), cudaMemcpyDeviceToDevice, stream));
        }
    }
    for (int arm : {0, 1}) {
        const int n = channels[arm];
        auto multiply = [&](int i) {
            // Row-major [rows,width] times transpose of row-major [n,width].
            blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, width, &one,
                weights[arm], CUDA_R_16BF, width, x[arm][i], CUDA_R_16BF, width,
                &zero, y[arm][i], CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        };
        multiply(0);
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < inputs; ++i) {
            auto& g = graphs[arm][i];
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            multiply(i);
            check(cudaStreamEndCapture(stream, &g.graph));
            check(cudaGraphGetNodes(g.graph, nullptr, &g.nodes));
            if (!g.nodes) throw std::runtime_error("Empty cuBLAS graph");
            check(cudaGraphInstantiate(&g.exec, g.graph, 0));
        }
    }
    const auto times = measure(graphs, {0,1}, stream);
    blas(cublasDestroy(handle));

    std::cout << ",\"projection_gemm\":{\"library\":\"cuBLAS GemmEx\",\"operand_dtype\":\"bf16\","
                 "\"accumulator_dtype\":\"fp32\",\"output_dtype\":\"bf16\",\"rows\":" << rows
              << ",\"k\":" << width << ",\"includes\":\"dense matmul and contiguous output write only\"";
    for (int arm : {0, 1}) {
        const int n = channels[arm];
        for (int i = 0; i < inputs; ++i) {
            const int row = rows / 2 + i, col = n - 1 - i;
            std::array<Bf,width> input{}, weight{};
            Bf actual{};
            check(cudaMemcpy(input.data(), x[arm][i] + row * width, sizeof(input), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(weight.data(), weights[arm] + col * width, sizeof(weight), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&actual, y[arm][i] + row * n + col, sizeof(Bf), cudaMemcpyDeviceToHost));
            double dot = 0, abs_sum = 0;
            for (int k = 0; k < width; ++k) {
                const double v = double(__bfloat162float(input[k])) * __bfloat162float(weight[k]);
                dot += v; abs_sum += std::abs(v);
            }
            const double err = std::abs(dot - __bfloat162float(actual));
            if (!(abs_sum > 0 && err <= std::abs(dot) / 256 + abs_sum * 2.e-5))
                throw std::runtime_error("cuBLAS projection dot-product check failed");
        }
        std::cout << (arm ? ",\"out\":{" : ",\"qkv\":{") << "\"n\":" << n
                  << ",\"nodes\":" << graphs[arm][0].nodes << ",\"timing\":";
        print_samples(times[arm]);
        std::cout << '}';
    }
    std::cout << '}';
}
