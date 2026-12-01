#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using Time = int64_t;
using Id = int64_t;
constexpr size_t window = 16;
constexpr size_t min_samples = 3;
constexpr Time max_time = std::numeric_limits<Time>::max();

enum Kind : Id { collective, skew, gap };

struct Hit {
    uint64_t op;
    Time anchor, value, limit;
    Id key, kind, layout, context, prior, step_gap, rank, root;
    Time peer_limit;
};

struct Threshold {
    Time floor, percent, mad, period_cap;
};

struct Score {
    Time baseline, margin;
    size_t learned;
    size_t count;
};

template <class It>
Time median(It first, It last) {
    std::sort(first, last);
    const auto size = last - first;
    const auto mid = first + size / 2;
    if (size % 2) return *mid;
    // Time samples are nonnegative. The widened sum fits even at INT64_MAX.
    const auto sum = static_cast<uint64_t>(*(mid - 1)) + *mid;
    return static_cast<Time>(sum >> 1);
}

Time capped_add(Time a, Time b) {
    return b > max_time - a ? max_time : a + b;
}

struct Window {
    std::array<Time, window> values{};
    size_t used = 0;
    size_t next = 0;
    Time center = 0, mad = 0;
    bool valid = false;

    void append(Time value) {
        values[next] = value;
        next = (next + 1) % window;
        used = std::min(used + 1, window);
        valid = false;
    }

    void statistics(const Window* windows, size_t count) {
        if (valid) return;
        for (size_t i = 0; i < count; ++i) {
            const auto& peer = windows[i];
            if (peer.valid && used == peer.used && next == peer.next && values == peer.values) {
                center = peer.center;
                mad = peer.mad;
                valid = true;
                return;
            }
        }
        auto ordered = values;
        center = median(ordered.begin(), ordered.begin() + used);
        for (size_t i = 0; i < used; ++i) {
            const auto v = values[i];
            ordered[i] = v > center ? v - center : center - v;
        }
        mad = median(ordered.begin(), ordered.begin() + used);
        valid = true;
    }

    Time middle() const {
        auto ordered = values;
        return median(ordered.begin(), ordered.begin() + used);
    }
};

struct Key {
    Kind kind;
    Id member, context, prior, step_gap;
    bool operator==(const Key& other) const {
        return kind == other.kind && member == other.member && context == other.context
               && prior == other.prior && step_gap == other.step_gap;
    }
};

struct KeyHash {
    size_t operator()(const Key& key) const {
        uint64_t hash = key.kind;
        for (auto value : {key.member, key.context, key.prior, key.step_gap}) {
            hash ^= static_cast<uint64_t>(value) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
};

struct Layout {
    std::vector<Id> ranks;
    Id members;
    Id owner;
    bool local;
};

struct Span {
    uint64_t op;
    Time start, end;
    Id step, layout, context;
};

struct Rank {
    Id host, coordinate, skew_coordinate;
    std::vector<Span> spans;
    std::optional<Span> frontier;
};

struct Group {
    std::vector<Hit> candidates;
    Id peer_group, owner;
    Kind kind;
    Id step = -1;
    Time peak = 0;
};

struct Cohort {
    std::unordered_map<Id, Time> peers;
    Id step = -1;
};

class Stream {
  public:
    Stream(const Id* config, size_t rank_count, const Time* policy, size_t count) :
        steps(count), smallest_floor(max_time) {
        for (size_t i = 0; i < count; ++i, policy += 4) {
            thresholds.push_back(Threshold{policy[0], policy[1], policy[2], policy[3]});
            smallest_floor = std::min(smallest_floor, policy[0]);
        }
        ranks.reserve(rank_count);
        for (size_t i = 0; i < rank_count; ++i, config += 3) {
            ranks.push_back(Rank{config[0], config[1], config[2], {}, {}});
        }
    }

    bool add_layout(const Id* members, size_t count, Id owner, Id id, bool local) {
        if (!count || owner < 0 || static_cast<size_t>(owner) >= ranks.size()) return false;
        if (std::any_of(members, members + count, [&](Id rank) {
            return rank < 0 || static_cast<size_t>(rank) >= ranks.size();
        })) return false;
        layouts.push_back(Layout{{members, members + count}, id, owner, local});
        return true;
    }

    int64_t prepare(Id next, const uint8_t* input, size_t bytes) {
        if (next <= step || bytes % sizeof(uint64_t)) return -1;
        step = next;
        touched.clear();
        rank_order.clear();
        sample_count = 0;
        size_t words = bytes / sizeof(uint64_t);
        auto take = [&]() {
            uint64_t value;
            std::memcpy(&value, input, sizeof(value));
            input += sizeof(value);
            --words;
            return value;
        };

        while (words) {
            if (words < 3) return -1;
            auto index = take();
            auto context = take();
            auto op = take();
            if (index >= layouts.size() || context > max_time) return -1;
            const auto& layout = layouts[index];
            if (layout.ranks.size() > words / 2) return -1;
            Span longest{}, latest{};
            Time earliest = max_time;
            Id longest_rank = -1, latest_rank = -1, root = -1;
            for (const auto rank : layout.ranks) {
                auto start = take();
                auto end = take();
                if (start > end || end > max_time) return -1;
                Span span{op, static_cast<Time>(start), static_cast<Time>(end),
                          next, static_cast<Id>(index), static_cast<Id>(context)};
                auto& timeline = ranks[rank].spans;
                if (timeline.empty()) rank_order.push_back(rank);
                timeline.push_back(span);
                if (longest_rank < 0 || span.end - span.start > longest.end - longest.start) {
                    longest = span;
                    longest_rank = rank;
                }
                if (layout.local) {
                    earliest = std::min(earliest, span.start);
                    if (latest_rank < 0 || span.start > latest.start) {
                        latest = span;
                        latest_rank = root = rank;
                    } else if (span.start == latest.start) {
                        root = -1;
                    }
                }
            }
            observe(collective, layout.members, layout.owner, longest, longest_rank, -1,
                    longest.start, longest.end - longest.start);
            if (layout.local) {
                observe(skew, layout.members, layout.owner, latest, latest_rank, root,
                        earliest, latest.start - earliest);
            }
        }

        for (const auto rank : rank_order) {
            auto& entry = ranks[rank];
            std::stable_sort(entry.spans.begin(), entry.spans.end(), [](const Span& a, const Span& b) {
                return a.start == b.start ? a.end < b.end : a.start < b.start;
            });
            for (const auto& span : entry.spans) {
                if (entry.frontier) {
                    const auto& prior = *entry.frontier;
                    observe(gap, rank, rank, span, rank, rank, prior.end,
                            std::max<Time>(0, span.start - prior.end), prior.context, step - prior.step);
                    if (span.end <= prior.end) continue;
                }
                entry.frontier = span;
            }
            entry.spans.clear();
        }
        build_cohorts();
        return sample_count;
    }

    bool score(size_t floor, Time interval, Score& output, const Hit*& hits) {
        if (floor >= thresholds.size() || interval <= 0) return false;
        auto& history = steps[floor];
        const auto baseline = history.used ? history.middle() : interval;
        const auto& policy = thresholds[floor];
        const auto period = std::min(baseline, policy.period_cap);
        const auto relative = period / 100 * policy.percent + (period % 100) * policy.percent / 100;
        const auto margin = std::max(relative, policy.floor);
        findings.clear();
        for (const auto id : eligible) {
            auto& group = groups[id];
            auto* phase = windows.data() + id * thresholds.size();
            auto& values = phase[floor];
            if (group.peak <= margin || values.used < min_samples) continue;
            values.statistics(phase, thresholds.size());
            const auto spread = values.mad > max_time / policy.mad ? max_time : policy.mad * values.mad;
            const auto limit = capped_add(values.center, std::max(margin, spread));
            auto peer_limit = limit;
            if (group.kind != collective) {
                peer_values.clear();
                if (group.peer_group >= 0) {
                    for (const auto& [rank, value] : cohorts[group.peer_group].peers) {
                        if (ranks[rank].host != ranks[group.owner].host) peer_values.push_back(value);
                    }
                }
                if (!peer_values.empty()) {
                    peer_limit = std::max(limit, capped_add(median(peer_values.begin(), peer_values.end()), margin));
                } else if (group.kind == gap) {
                    peer_limit = max_time;
                }
            }
            for (auto hit : group.candidates) {
                if (hit.value > limit) {
                    hit.limit = limit;
                    hit.peer_limit = peer_limit;
                    findings.push_back(hit);
                }
            }
        }
        output = Score{baseline, margin, history.used, findings.size()};
        hits = findings.data();
        return true;
    }

    bool learn(size_t floor, Time interval, const Id* excluded, size_t count) {
        if (floor >= thresholds.size() || interval <= 0) return false;
        for (size_t i = 0; i < count; ++i) {
            const Id id = excluded[i];
            if (id < 0 || static_cast<size_t>(id) >= groups.size() || groups[id].step != step) return false;
        }
        steps[floor].append(interval);
        for (size_t i = 0; i < count; ++i) groups[excluded[i]].step = -1;
        for (const auto id : touched) {
            auto& group = groups[id];
            if (group.step == step) windows[id * thresholds.size() + floor].append(group.peak);
        }
        for (size_t i = 0; i < count; ++i) groups[excluded[i]].step = step;
        return true;
    }

  private:
    void observe(Kind kind, Id members, Id owner, const Span& span, Id rank, Id root,
                 Time anchor, Time value, Id prior = 0, Id elapsed = 0) {
        ++sample_count;
        const Key key{kind, members, span.context, prior, elapsed};
        const auto [position, added] = index.try_emplace(key, groups.size());
        const Id id = position->second;
        if (added) {
            Id cohort = -1;
            const auto coordinate = kind == gap ? ranks[owner].coordinate : ranks[owner].skew_coordinate;
            if (kind != collective && coordinate >= 0) {
                const Key peer_key{kind, coordinate, span.context, prior, elapsed};
                auto [peer, new_cohort] = cohort_index.try_emplace(peer_key, cohorts.size());
                if (new_cohort) cohorts.emplace_back();
                cohort = peer->second;
            }
            groups.push_back(Group{{}, cohort, owner, kind});
            windows.resize(windows.size() + thresholds.size());
        }
        auto& group = groups[id];
        if (group.step != step) {
            group.step = step;
            group.peak = value;
            group.candidates.clear();
            touched.push_back(id);
        } else {
            group.peak = std::max(group.peak, value);
        }
        if (value > smallest_floor) {
            group.candidates.push_back(Hit{span.op, anchor, value, 0, id, kind, span.layout,
                                           span.context, prior, elapsed, rank, root, 0});
        }
    }

    void build_cohorts() {
        eligible.clear();
        bool needed = false;
        for (auto id : touched) {
            const auto& group = groups[id];
            if (group.peak <= smallest_floor) continue;
            eligible.push_back(id);
            if (group.peer_group < 0) continue;
            auto& cohort = cohorts[group.peer_group];
            if (cohort.step == step) continue;
            cohort.step = step;
            cohort.peers.clear();
            needed = true;
        }
        if (!needed) return;
        for (auto id : touched) {
            const auto& group = groups[id];
            if (group.peer_group < 0) continue;
            auto& cohort = cohorts[group.peer_group];
            if (cohort.step != step) continue;
            cohort.peers.insert_or_assign(group.owner, group.peak);
        }
    }

    std::vector<Threshold> thresholds;
    std::vector<Window> steps;
    Time smallest_floor;
    Id step = -1;
    int64_t sample_count = 0;
    std::vector<Layout> layouts;
    std::vector<Rank> ranks;
    std::vector<Id> rank_order, touched, eligible;
    std::vector<Group> groups;
    std::vector<Window> windows;
    std::vector<Cohort> cohorts;
    std::vector<Time> peer_values;
    std::vector<Hit> findings;
    std::unordered_map<Key, Id, KeyHash> index, cohort_index;
};
}  // namespace

extern "C" int ccld_scope_abi() { return 3; }

extern "C" Stream* ccld_scope_create(const Id* ranks, size_t rank_count, const Time* policy, size_t count) {
    if (!ranks || !rank_count || !policy || !count) return nullptr;
    for (size_t i = 0; i < count; ++i) {
        const auto* spec = policy + 4 * i;
        if (spec[0] <= 0 || spec[1] < 0 || spec[1] > 100 || spec[2] < 1 || spec[3] < 1) return nullptr;
    }
    try {
        return new Stream(ranks, rank_count, policy, count);
    } catch (...) {
        return nullptr;
    }
}

extern "C" void ccld_scope_destroy(Stream* stream) { delete stream; }

extern "C" int ccld_scope_layout(Stream* stream, const Id* ranks, size_t count, Id owner, Id id, int local) {
    if (!stream || !ranks) return -1;
    try {
        return stream->add_layout(ranks, count, owner, id, local) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t ccld_scope_prepare(Stream* stream, Id step, const uint8_t* input, size_t bytes) {
    if (!stream || (!input && bytes)) return -1;
    try {
        return stream->prepare(step, input, bytes);
    } catch (...) {
        return -1;
    }
}

extern "C" int ccld_scope_score(Stream* stream, size_t floor, Time interval, Score* output, const Hit** hits) {
    if (!stream || !output || !hits) return -1;
    try {
        return stream->score(floor, interval, *output, *hits) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

extern "C" int ccld_scope_learn(Stream* stream, size_t floor, Time interval, const Id* excluded, size_t count) {
    if (!stream || (!excluded && count)) return -1;
    try {
        return stream->learn(floor, interval, excluded, count) ? 0 : -1;
    } catch (...) {
        return -1;
    }
}
