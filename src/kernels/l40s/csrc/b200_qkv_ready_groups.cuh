// Independent native QKV -> attention branches for disjoint groups of sequences.
namespace qkv_ready_groups {
constexpr int group_size = 8, group_count = 4;

struct Context {
    std::array<cudaStream_t, group_count - 1> extra{};
    std::array<cudaEvent_t, group_count - 1> done{};
    cudaEvent_t fork{};

    Context() {
        check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        for (int i = 0; i < group_count - 1; ++i) {
            check(cudaStreamCreateWithFlags(&extra[i], cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        }
    }
    Context(const Context&) = delete;
    ~Context() {
        for (int i = 0; i < group_count - 1; ++i) {
            cudaEventDestroy(done[i]);
            cudaStreamDestroy(extra[i]);
        }
        cudaEventDestroy(fork);
    }

    void pair(const H100Visit& visit, const H100VisitTape& tape, cudaStream_t main) const {
        if (visit.batch != group_size * group_count)
            throw std::invalid_argument("Native QKV group benchmark expects batch 32");
        check(cudaEventRecord(fork, main));
        for (auto s : extra) check(cudaStreamWaitEvent(s, fork, 0));

        // Recording a fork before any kernel gives all four QKV nodes the same
        // predecessors. Each attention grid only waits on its own QKV producer.
        for (int group = 0; group < group_count; ++group) {
            const int row = group * group_size * visit.seq, element = row * width;
            H100Visit p = visit;
            H100VisitTape t = tape;
            p.batch = group_size;
            p.x += element;
            p.q += element; p.k += element; p.v += element;
            p.attn += element;
            t.ln1 += element; t.mean1 += row; t.rstd1 += row;
            t.lse += row * heads;
            auto s = group ? extra[group - 1] : main;
            project_qkv(RowOwnerOut, p, t, s);
            attend(RowOwnerOut, p, t, s);
            if (group) check(cudaEventRecord(done[group - 1], s));
        }
        for (auto event : done) check(cudaStreamWaitEvent(main, event, 0));
    }
};
}  // namespace qkv_ready_groups
