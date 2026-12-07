// A block's interval spans the queue work for which it held its TMEM allocation.
// Physical SM IDs can be sparse. An end and a start at the same timestamp do
// not establish overlap, so sort ends (0) before starts (1).
bool print_queue_residency_report(const unsigned long long* records, int grid) {
    using Event = std::array<unsigned long long, 3>;
    std::vector<Event> events;
    events.reserve(2 * grid);
    int incomplete = 0, migrated = 0, zero_length = 0;
    for (int block = 0; block < grid; ++block) {
        const auto* r = records + 4 * block;
        if (!r[1] || !r[3] || r[3] < r[1]) ++incomplete;
        else if (r[0] != r[2]) ++migrated;
        else if (r[1] == r[3]) ++zero_length;
        else {
            events.push_back({r[0], r[1], 1});
            events.push_back({r[0], r[3], 0});
        }
    }
    std::sort(events.begin(), events.end());
    unsigned long long active_sm_ns = 0, overlap_sm_ns = 0, block_ns = 0;
    int observed_sms = 0, two_block_sms = 0, peak = 0;
    for (size_t i = 0; i < events.size();) {
        const auto sm = events[i][0];
        auto previous = events[i][1];
        int live = 0, sm_peak = 0;
        while (i < events.size() && events[i][0] == sm) {
            const auto& event = events[i++];
            const auto delta = event[1] - previous;
            if (live) active_sm_ns += delta;
            if (live >= 2) overlap_sm_ns += delta;
            block_ns += delta * live;
            live += event[2] ? 1 : -1;
            sm_peak = std::max(sm_peak, live);
            previous = event[1];
        }
        ++observed_sms;
        if (sm_peak >= 2) ++two_block_sms;
        peak = std::max(peak, sm_peak);
    }
    const bool valid = incomplete == 0 && migrated == 0 && active_sm_ns > 0;
    std::cout << "{\"grid_blocks\":" << grid << ",\"observed_sms\":" << observed_sms
              << ",\"sms_with_two_blocks\":" << two_block_sms << ",\"peak_blocks_on_one_sm\":" << peak
              << ",\"time_weighted_blocks_per_active_sm\":" << (active_sm_ns ? double(block_ns)/active_sm_ns : 0)
              << ",\"overlap_pct_of_active_sm_time\":" << (active_sm_ns ? 100.0*overlap_sm_ns/active_sm_ns : 0)
              << ",\"zero_length_intervals\":" << zero_length << ",\"incomplete_intervals\":" << incomplete
              << ",\"migrated_intervals\":" << migrated << ",\"valid\":" << (valid ? "true" : "false") << '}';
    return valid;
}
