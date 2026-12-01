#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {
constexpr size_t record_size = 2088;
constexpr size_t header_size = 52;
constexpr size_t group_size = 104;
constexpr size_t span_size = 24;
constexpr uint32_t complete = 4;
constexpr uint32_t magic = 0x444c4343;
constexpr uint32_t channels_per_part = 32;
constexpr uint32_t max_parts = 4;
constexpr uint32_t max_pull = 4096;
constexpr uint32_t wait_prefix = 1U << 15;

uint32_t part_position(uint32_t position, uint32_t reserved) {
    const uint32_t index = (reserved >> 8) & 0xff;
    const uint32_t total = (reserved >> 16) & 0xff;
    return position | (index << 16) | (total << 24);
}

template <typename T>
T read(const uint8_t* bytes, size_t offset) {
    T value;
    std::memcpy(&value, bytes + offset, sizeof(T));
    return value;
}

template <typename T>
void write(uint8_t* bytes, size_t offset, T value) {
    std::memcpy(bytes + offset, &value, sizeof(T));
}

struct Operation {
    uint64_t communicator;
    uint64_t ordinal;
    bool operator==(const Operation& other) const {
        return communicator == other.communicator && ordinal == other.ordinal;
    }
};

struct OperationHash {
    size_t operator()(const Operation& key) const {
        return key.communicator ^ (key.ordinal + 0x9e3779b97f4a7c15ULL +
                                   (key.communicator << 6) + (key.communicator >> 2));
    }
};

struct Group {
    uint32_t first;
    std::vector<uint32_t> records;
};

uint32_t reduction(const uint8_t* record) {
    return read<uint32_t>(record, 96) & (1U << 30) ? read<uint32_t>(record, 88) : 0;
}

bool same_profile(const uint8_t* a, const uint8_t* b) {
    return read<uint64_t>(a, 48) == read<uint64_t>(b, 48) &&
           read<uint32_t>(a, 76) == read<uint32_t>(b, 76) &&
           read<uint32_t>(a, 100) == read<uint32_t>(b, 100) &&
           reduction(a) == reduction(b) &&
           std::memcmp(a + 168, b + 168, 64) == 0;
}
}  // namespace

extern "C" int ccld_pack_spans(const uint8_t* raw, uint32_t count, uint8_t* out, size_t capacity) {
    if (!raw || !out || !count || count > max_pull) return -1;
    try {
        std::array<uint32_t, 12> kinds{};
        std::vector<Group> groups;
        std::unordered_map<Operation, size_t, OperationHash> index;
        groups.reserve(count / 3);
        index.reserve(count / 3);

        for (uint32_t i = 0; i < count; ++i) {
            const auto* record = raw + i * record_size;
            const auto kind = read<uint32_t>(record, 8);
            if (read<uint32_t>(record, 0) != magic || kind == 0 || kind >= kinds.size()) {
                return -1;
            }
            ++kinds[kind];
            if (kind != complete) continue;

            const auto version = read<uint32_t>(record, 4);
            const auto reserved = read<uint32_t>(record, 12);
            const auto channels = read<uint32_t>(record, 100);
            if (version == 2) {
                const uint32_t index = (reserved >> 8) & 0xff;
                const uint32_t total = (reserved >> 16) & 0xff;
                if ((reserved & 0xff) != complete || reserved >> 24 || total < 2 || total > max_parts ||
                    index >= total || (index + 1 < total && channels != channels_per_part)) return -2;
                if (index + 1 < total) {
                    --kinds[complete];
                    ++kinds[0]; // Additional physical fragments of a logical completion.
                }
            } else if (version != 1) {
                return -2;
            }
            if (
                read<uint64_t>(record, 32) < read<uint64_t>(record, 40) ||
                read<uint32_t>(record, 72) >= read<uint32_t>(record, 76) ||
                channels == 0 || channels > channels_per_part ||
                reduction(record) > 5 ||
                (read<uint32_t>(record, 96) & (1U << 30) && reduction(record) == 0)) {
                return -2;
            }
            const Operation key{read<uint64_t>(record, 16), read<uint64_t>(record, 24)};
            const auto existing = index.find(key);
            if (existing != index.end() && same_profile(raw + groups[existing->second].first * record_size, record)) {
                groups[existing->second].records.push_back(i);
            } else {
                index[key] = groups.size();
                groups.push_back(Group{i, {i}});
            }
        }

        const size_t size = header_size + groups.size() * group_size + (kinds[complete] + kinds[0]) * span_size;
        if (size > capacity) return -3;
        for (size_t i = 0; i < kinds.size(); ++i) write(out, i * 4, kinds[i]);
        write(out, 48, static_cast<uint32_t>(groups.size()));
        size_t offset = header_size;
        for (const auto& group : groups) {
            const auto* first = raw + group.first * record_size;
            write(out, offset, read<uint64_t>(first, 16));
            write(out, offset + 8, read<uint64_t>(first, 24));
            write(out, offset + 16, read<uint64_t>(first, 48));
            write(out, offset + 24, read<uint32_t>(first, 76));
            write(out, offset + 28, read<uint32_t>(first, 100));
            write(out, offset + 32, reduction(first));
            write(out, offset + 36, static_cast<uint32_t>(group.records.size()));
            std::memcpy(out + offset + 40, first + 168, 64);
            offset += group_size;
            for (auto index_in_batch : group.records) {
                const auto* record = raw + index_in_batch * record_size;
                write(out, offset, read<uint64_t>(record, 40));
                write(out, offset + 8, read<uint64_t>(record, 32));
                write(out, offset + 16, read<uint32_t>(record, 72));
                uint32_t position = read<uint32_t>(record, 4) == 2
                    ? part_position(index_in_batch, read<uint32_t>(record, 12)) : index_in_batch;
                const char* layout = reinterpret_cast<const char*>(record + 232);
                if (std::strncmp(layout, "ring_wait_v1", 13) == 0 ||
                    std::strncmp(layout, "tree_wait_v1", 13) == 0) position |= wait_prefix;
                write(out, offset + 20, position);
                offset += span_size;
            }
        }
        return static_cast<int>(offset);
    } catch (...) {
        return -4;
    }
}
