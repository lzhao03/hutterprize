// Included by the shared warp-schedule benchmark when sweeping block sizes.
enum Arm { Incumbent, Threads384, Threads320, Threads288, Threads256, Threads224, Threads192 };
const std::vector<int> arms{Incumbent,Threads384,Threads320,Threads288,Threads256,Threads224,Threads192};
constexpr mlp_pipe_bench::Names labels{"early_refill64","threads384","threads320_sweep","threads288","threads256","threads224","threads192"};
constexpr std::array<int,7> block_threads{320,384,320,288,256,224,192};

void configure_candidates() {
    for (int arm : {Threads384,Threads320,Threads288,Threads256,Threads224,Threads192})
        check(configure_b200_sweep_mlp(block_threads[arm]));
}

void candidate(int arm, const H100Visit& p, const H100VisitTape& t, cudaStream_t s, B200MatmulGap* records) {
    check(launch_b200_sweep_mlp(p,t,block_threads[arm],s,records));
}

void candidate_resources(int arm, cudaFuncAttributes* attr, int* residency, int* threads, int* shared) {
    check(b200_sweep_resources(block_threads[arm],attr,residency,threads,shared));
}
