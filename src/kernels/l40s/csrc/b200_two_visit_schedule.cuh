// Included inside the attention benchmark after the native visit helpers.
namespace two_visit_schedule {
enum class Policy { Native, Serial, Gated, Early, EarlyQkv };
enum class Stage { Qkv, Attention, Output, Mlp };
using Stamp = unsigned long long;
constexpr int max_ctas = batch*(seq/128)*heads;
constexpr int trace_words = 2*2*4*max_ctas*2;  // visits, branches, stages, CTAs, timestamps

struct Context {
    cudaStream_t bulk{};
    cudaEvent_t fork{}, prefix1_done{}, bulk1_done{}, prefix_qkv2_done{}, bulk_done{};
    Stamp* trace{};
    Context() {
        check(cudaStreamCreateWithFlags(&bulk,cudaStreamNonBlocking));
        for (auto event : {&fork,&prefix1_done,&bulk1_done,&prefix_qkv2_done,&bulk_done})
            check(cudaEventCreateWithFlags(event,cudaEventDisableTiming));
        check(cudaMalloc(&trace,trace_words*sizeof(Stamp)));
    }
    Context(const Context&) = delete;
    ~Context() {
        cudaFree(trace);
        for (auto event : {fork,prefix1_done,bulk1_done,prefix_qkv2_done,bulk_done})
            cudaEventDestroy(event);
        cudaStreamDestroy(bulk);
    }
};

void native_visit(const H100Visit& p,const H100VisitTape& t,cudaStream_t s) {
    project_qkv(RowOwnerOut,p,t,s);
    attend(RowOwnerOut,p,t,s);
    project_out(RowOwnerOut,p,t,s);
    mlp_pipe_bench::mlp(mlp_pipe_bench::Slices,p,t,s);
}

int grid_size(Stage stage,bool prefix,int sequences) {
    const int tile_rows = stage==Stage::Attention ? 128 : 64;
    const int units = stage==Stage::Attention ? heads : 1;
    const int selected = sequences*(128/tile_rows)*units;
    return prefix ? selected : batch*(seq/tile_rows)*units - selected;
}

int offset(int visit,bool prefix,Stage stage) {
    return ((visit*2 + int(!prefix))*4 + int(stage))*max_ctas*2;
}

void dependency(cudaStream_t source,cudaEvent_t event,cudaStream_t destination) {
    check(cudaEventRecord(event,source));
    check(cudaStreamWaitEvent(destination,event,0));
}

void schedule(Policy mode,int sequences,const H100Visit& first,const H100VisitTape& first_tape,
              const H100Visit& second,const H100VisitTape& second_tape,
              Context& ctx,cudaStream_t s,Stamp* trace=nullptr) {
    if (mode == Policy::Native) {
        native_visit(first,first_tape,s);
        native_visit(second,second_tape,s);
        return;
    }
    const bool serial = mode == Policy::Serial;
    cudaStream_t bulk = serial ? s : ctx.bulk;
    auto run = [&](int visit,bool prefix,Stage stage) {
        const auto& p = visit ? second : first;
        const auto& t = visit ? second_tape : first_tape;
        const auto part = prefix ? B200PrefixPart::Prefix : B200PrefixPart::Remainder;
        const auto stream = prefix ? s : bulk;
        Stamp* stamps = trace ? trace+offset(visit,prefix,stage) : nullptr;
        switch (stage) {
        case Stage::Qkv: check(launch_b200_prefix_qkv(p,t,sequences,part,stream,stamps)); break;
        case Stage::Attention: check(launch_b200_prefix_attention(p,t,sequences,part,stream,stamps)); break;
        case Stage::Output: check(launch_b200_prefix_out(p,t,sequences,part,stream,stamps)); break;
        case Stage::Mlp: check(launch_b200_prefix_mlp(p,t,sequences,part,stream,stamps)); break;
        }
    };

    if (mode == Policy::EarlyQkv) {
        run(0,true,Stage::Qkv);
        // The selected QKV already exists. Its attention now runs alongside bulk QKV.
        dependency(s,ctx.fork,bulk);
        run(0,true,Stage::Attention);
        run(0,false,Stage::Qkv);
    } else {
        project_qkv(RowOwnerOut,first,first_tape,s);
        run(0,true,Stage::Attention);
        // Make the selected query tiles run first by a DAG edge, not a stream priority hint.
        if (!serial) dependency(s,ctx.fork,bulk);
    }
    for (Stage stage : {Stage::Output,Stage::Mlp}) run(0,true,stage);
    for (Stage stage : {Stage::Attention,Stage::Output,Stage::Mlp}) run(0,false,stage);

    if (mode==Policy::Gated) {
        // Join both visit-one branches in both streams before admitting either visit-two branch.
        check(cudaEventRecord(ctx.prefix1_done,s));
        check(cudaEventRecord(ctx.bulk1_done,bulk));
        check(cudaStreamWaitEvent(s,ctx.bulk1_done,0));
        check(cudaStreamWaitEvent(bulk,ctx.prefix1_done,0));
    }

    run(1,true,Stage::Qkv);
    if (!serial) check(cudaEventRecord(ctx.prefix_qkv2_done,s));
    for (Stage stage : {Stage::Attention,Stage::Output,Stage::Mlp}) run(1,true,stage);
    run(1,false,Stage::Qkv);
    // Queries after token 127 in the selected sequences read K/V from both branches.
    if (!serial) check(cudaStreamWaitEvent(bulk,ctx.prefix_qkv2_done,0));
    for (Stage stage : {Stage::Attention,Stage::Output,Stage::Mlp}) run(1,false,stage);
    if (!serial) dependency(bulk,ctx.bulk_done,s);
}

void capture(Graph& graph,Policy mode,int sequences,const H100Visit& first,const H100VisitTape& ft,
             const H100Visit& second,const H100VisitTape& st,Context& ctx,cudaStream_t s,Stamp* trace=nullptr) {
    schedule(mode,sequences,first,ft,second,st,ctx,s,trace);
    check(cudaStreamSynchronize(s));
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    schedule(mode,sequences,first,ft,second,st,ctx,s,trace);
    check(cudaStreamEndCapture(s,&graph.graph));
    check(cudaGraphGetNodes(graph.graph,nullptr,&graph.nodes));
    const size_t expected = mode==Policy::Native ? 8 : mode==Policy::EarlyQkv ? 16 : 15;
    if (graph.nodes!=expected)
        throw std::runtime_error("Unexpected two-visit graph node count: "+std::to_string(graph.nodes)+
                                 "; expected "+std::to_string(expected));
    check(cudaGraphInstantiate(&graph.exec,graph.graph,0));
}

using Interval = std::array<Stamp,2>;
using Intervals = std::vector<Interval>;

Intervals merge_intervals(Intervals intervals) {
    std::sort(intervals.begin(),intervals.end());
    Intervals result;
    for (auto part : intervals) {
        if (result.empty() || result.back()[1]<part[0]) result.push_back(part);
        else result.back()[1]=std::max(result.back()[1],part[1]);
    }
    return result;
}

Stamp overlap_ns(const Intervals& a,const Intervals& b) {
    size_t i=0,j=0;
    Stamp sum=0;
    while (i<a.size() && j<b.size()) {
        const auto lo=std::max(a[i][0],b[j][0]), hi=std::min(a[i][1],b[j][1]);
        if (hi>lo) sum+=hi-lo;
        if (a[i][1]<b[j][1]) ++i;
        else ++j;
    }
    return sum;
}

bool print_trace(Policy mode,int sequences,const H100Visit& first,const H100VisitTape& ft,
                 const H100Visit& second,const H100VisitTape& st,Context& ctx,cudaStream_t s) {
    if (mode==Policy::Native) throw std::runtime_error("Native graph has no prefix dispatch");
    Graph traced;
    capture(traced,mode,sequences,first,ft,second,st,ctx,s,ctx.trace);
    check(cudaMemsetAsync(ctx.trace,0,trace_words*sizeof(Stamp),s));
    check(cudaGraphLaunch(traced.exec,s));
    std::vector<Stamp> host(trace_words);
    check(cudaMemcpyAsync(host.data(),ctx.trace,trace_words*sizeof(Stamp),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    Intervals bulk1, prefix2;
    std::array<Intervals,4> first_by_stage, second_by_stage;
    std::vector<std::pair<Stamp,int>> occupancy;
    bool valid=true;
    for (int visit : {0,1}) for (bool prefix : {true,false})
        for (Stage stage : {Stage::Qkv,Stage::Attention,Stage::Output,Stage::Mlp}) {
            if (!visit && stage==Stage::Qkv && mode!=Policy::EarlyQkv) continue;
            const auto* base=host.data()+offset(visit,prefix,stage);
            for (int i=0; i<grid_size(stage,prefix,sequences); ++i) {
                const Interval interval{base[2*i],base[2*i+1]};
                if (!interval[0] || interval[0]>=interval[1]) { valid=false; continue; }
                if (!visit && !prefix) {
                    bulk1.push_back(interval);
                    first_by_stage[int(stage)].push_back(interval);
                } else if (visit && prefix) {
                    prefix2.push_back(interval);
                    second_by_stage[int(stage)].push_back(interval);
                    occupancy.emplace_back(interval[0],1);
                    occupancy.emplace_back(interval[1],-1);
                }
            }
        }
    bulk1=merge_intervals(bulk1);
    prefix2=merge_intervals(prefix2);
    if (bulk1.empty() || prefix2.empty()) { std::cout<<"{\"valid\":false}"; return false; }
    const auto overlap=overlap_ns(prefix2,bulk1);
    std::sort(occupancy.begin(),occupancy.end());
    int live=0,peak=0;
    for (const auto& change : occupancy) { live+=change.second; peak=std::max(peak,live); }
    if (mode==Policy::Gated || mode==Policy::Serial) valid &= prefix2.front()[0]>=bulk1.back()[1];
    std::cout<<"{\"valid\":"<<(valid?"true":"false")
             <<",\"graph_nodes\":"<<traced.nodes<<",\"prefix_visit2_peak_ctas\":"<<peak
             <<",\"overlap_ns\":"<<overlap
             <<",\"prefix2_first_start_before_bulk1_finish_ns\":"<<static_cast<long long>(bulk1.back()[1])-static_cast<long long>(prefix2.front()[0])
             <<",\"prefix2_last_finish_before_bulk1_finish_ns\":"<<static_cast<long long>(bulk1.back()[1])-static_cast<long long>(prefix2.back()[1]);
    auto by_stage = [&](const char* label,const std::array<Intervals,4>& stages,const Intervals& other) {
        constexpr const char* names[]{"qkv","attention","output","mlp"};
        std::cout<<",\""<<label<<"\":{";
        for (int i=0;i<4;++i)
            std::cout<<(i?",\"":"\"")<<names[i]<<"\":"<<overlap_ns(merge_intervals(stages[i]),other);
        std::cout<<'}';
    };
    by_stage("overlap_by_prefix2_stage_ns",second_by_stage,bulk1);
    by_stage("overlap_by_bulk1_stage_ns",first_by_stage,prefix2);
    std::cout<<'}';
    return valid;
}
} // namespace two_visit_schedule
