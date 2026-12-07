// Native producer-only trace. CTA body stamps approximate residency. All
// reported capacity is SM-time, before accounting for attention's own costs.
namespace qkv_donation_trace {
using Stamp = unsigned long long;
constexpr int tile_count = batch*seq/64;

struct Change {
    Stamp time;
    unsigned sm;
    int delta;
};

bool summarize(const std::vector<Stamp>& records, int sms) {
    std::vector<Change> changes;
    std::vector<unsigned> sm_ids;
    Stamp first = ~Stamp{0}, last = 0, last_start = 0, longest = 0;
    std::array<Stamp,2> half_end{};
    for (int tile=0; tile<tile_count; ++tile) {
        const Stamp start = records[3*tile], end = records[3*tile+1], sm = records[3*tile+2];
        if (!start || end <= start || sm > 0xffffffffu) {
            std::cout << "{\"valid\":false,\"invalid_tile\":" << tile << "}";
            return false;
        }
        changes.push_back({start,static_cast<unsigned>(sm),1});
        changes.push_back({end,static_cast<unsigned>(sm),-1});
        sm_ids.push_back(static_cast<unsigned>(sm));
        first = std::min(first,start);
        last = std::max(last,end);
        last_start = std::max(last_start,start);
        longest = std::max(longest,end-start);
        auto& half = half_end[tile/(tile_count/2)];
        half = std::max(half,end);
    }
    std::sort(sm_ids.begin(),sm_ids.end());
    sm_ids.erase(std::unique(sm_ids.begin(),sm_ids.end()),sm_ids.end());
    if (sm_ids.size() > static_cast<size_t>(sms)) {
        std::cout << "{\"valid\":false,\"observed_sms\":" << sm_ids.size() << "}";
        return false;
    }
    std::sort(changes.begin(),changes.end(),[](const Change& a,const Change& b){ return a.time < b.time; });
    // All 8 query groups of a sequence need the complete causal prefix.
    std::vector<Stamp> prefix_ready;
    for (int sequence=0; sequence<batch; ++sequence) {
        Stamp prefix = 0;
        for (int tile=0; tile<seq/64; ++tile) {
            prefix = std::max(prefix,records[3*(sequence*(seq/64)+tile)+1]);
            if (tile%2) prefix_ready.push_back(prefix);
        }
    }
    std::sort(prefix_ready.begin(),prefix_ready.end());
    const std::array<Stamp,4> gates{first,prefix_ready.front(),std::min(half_end[0],half_end[1]),last_start};
    std::array<std::array<Stamp,3>,4> area{};
    std::array<int,3> counts{sms,0,0};
    std::vector<int> live(sm_ids.size());
    Stamp previous = first;
    int peak = 0;
    for (const auto& change : changes) {
        for (size_t i=0; i<gates.size(); ++i) {
            const Stamp begin = std::max(gates[i],previous);
            if (begin < change.time)
                for (int n=0; n<3; ++n) area[i][n] += (change.time-begin)*counts[n];
        }
        const auto index = std::lower_bound(sm_ids.begin(),sm_ids.end(),change.sm)-sm_ids.begin();
        --counts[std::min(2,live[index])];
        live[index] += change.delta;
        ++counts[std::min(2,live[index])];
        peak = std::max(peak,live[index]);
        previous = change.time;
    }
    std::cout << "{\"valid\":true,\"observed_sms\":" << sm_ids.size() << ",\"peak_live_ctas_per_sm\":" << peak
              << ",\"span_ns\":" << last-first << ",\"longest_qkv_tile_ns\":" << longest
              << ",\"span_minus_longest_qkv_tile_ns\":" << last-first-longest
              << ",\"last_qkv_start_ns\":" << last_start-first
              << ",\"half_complete_ns\":[" << half_end[0]-first << ',' << half_end[1]-first << ']'
              << ",\"causal_query_groups_ready_ns\":{\"first\":" << prefix_ready.front()-first
              << ",\"p50\":" << prefix_ready[(prefix_ready.size()-1)/2]-first
              << ",\"p90\":" << prefix_ready[9*(prefix_ready.size()-1)/10]-first
              << ",\"last\":" << prefix_ready.back()-first << '}'
              << ",\"sm_time_ns_per_device_sm\":{";
    const std::array<const char*,4> names{"whole_qkv","after_first_causal_prefix","after_first_batch16","after_last_qkv_start"};
    for (size_t i=0; i<gates.size(); ++i)
        std::cout << (i ? ",\"" : "\"") << names[i] << "\":{\"wall_ns\":" << last-gates[i]
                  << ",\"empty\":" << double(area[i][0])/sms << ",\"one_qkv_cta\":" << double(area[i][1])/sms
                  << ",\"two_or_more_qkv_ctas\":" << double(area[i][2])/sms << '}';
    std::cout << "},\"tile_records_format\":[\"smid\",\"start_from_first_ns\",\"end_from_first_ns\"],\"tile_records\":[";
    for (int tile=0; tile<tile_count; ++tile)
        std::cout << (tile ? ",[" : "[") << records[3*tile+2] << ',' << records[3*tile]-first
                  << ',' << records[3*tile+1]-first << ']';
    std::cout << "]}";
    return true;
}

bool run(Workload& w, cudaStream_t stream, int sms) {
    auto* device = w.storage.alloc<Stamp>(3*tile_count);
    std::vector<Stamp> host(3*tile_count);
    bool valid = true;
    std::cout << '[';
    for (int i=0; i<inputs; ++i) {
        check(cudaMemsetAsync(device,0,host.size()*sizeof(Stamp),stream));
        check(launch_b200_native_qkv_donation_trace(w.cases[i],w.tape,stream,device));
        check(cudaMemcpyAsync(host.data(),device,host.size()*sizeof(Stamp),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (i) std::cout << ',';
        valid &= summarize(host,sms);
    }
    std::cout << ']';
    return valid;
}
} // namespace qkv_donation_trace
