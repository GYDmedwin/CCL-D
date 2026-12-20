#ifndef NCCL_CCLD_PENDING_H_
#define NCCL_CCLD_PENDING_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>

struct CcldStart {
#ifdef CCLD_HOST_INPUT
  uint64_t asyncTicket = 0;
#endif
  uint64_t ns = 0, count = 0, bytes = 0;
  const char* op = nullptr;
  const char* datatype = nullptr;
  uint32_t builtinReduction = 0;
  int32_t root = -1;  // Broadcast metadata only.

  CcldStart() = default;
  CcldStart(uint64_t started, uint64_t elements, uint64_t size, const char* operation,
            const char* dtype, uint32_t reduction = 0)
      : ns(started), count(elements), bytes(size), op(operation), datatype(dtype), builtinReduction(reduction) {}
};

struct CcldEnteredSlim {
  uint64_t seq, nowNs, count, bytes;
  uint32_t op, datatype, reduction;
  int32_t root;
};
static_assert(sizeof(CcldEnteredSlim) == 48, "compact entered event size");

// Rank-local operation sequence used to correlate API entry and kernel plan.
class CcldSequence {
 public:
  explicit CcldSequence(uint64_t initial = 0) : counter(initial) {}

  uint64_t next(bool* valid = nullptr) {
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    const bool ok = seq != 0 && seq != std::numeric_limits<uint64_t>::max();
    if (valid) *valid = ok;
    return seq;
  }

  uint64_t current() const { return counter.load(std::memory_order_relaxed); }
  bool lockFree() const { return counter.is_lock_free(); }

 private:
  std::atomic<uint64_t> counter;
};

// The ring capacity remains fixed once the communicator attaches.
template <size_t Capacity = 1024>
class CcldPendingTable {
  static_assert(Capacity >= 2, "pending ring needs at least two entries");
  static constexpr uint64_t Busy = std::numeric_limits<uint64_t>::max();

  struct Entry {
    std::atomic<uint64_t> owner{0};
    CcldStart start{};
  };

 public:
  static size_t storageBytes(size_t n) { return n*sizeof(Entry); }
  explicit CcldPendingTable(size_t requested = Capacity)
      : capacity(requested >= 2 && requested <= std::numeric_limits<size_t>::max() / sizeof(Entry) ? requested : 0),
        entries(capacity ? new (std::nothrow) Entry[capacity] : nullptr) {}
  bool valid() const { return entries != nullptr; }

  bool publish(uint64_t seq, const CcldStart& start) {
    if (!entries || seq == 0 || seq == Busy) return false;
    Entry& entry = entries[seq % capacity];
    uint64_t empty = 0;
    if (!entry.owner.compare_exchange_strong(empty, Busy, std::memory_order_acq_rel)) return false;
    entry.start = start;
    entry.owner.store(seq, std::memory_order_release);
    return true;
  }

  bool take(uint64_t seq, CcldStart* start) {
    if (!entries || seq == 0 || seq == Busy || start == nullptr) return false;
    Entry& entry = entries[seq % capacity];
    uint64_t expected = seq;
    if (!entry.owner.compare_exchange_strong(expected, Busy, std::memory_order_acq_rel)) return false;
    *start = entry.start;
    entry.owner.store(0, std::memory_order_release);
    return true;
  }

  bool forget(uint64_t seq) {
    if (!entries || seq == 0 || seq == Busy) return false;
    Entry& entry = entries[seq % capacity];
    uint64_t expected = seq;
    return entry.owner.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
  }

 private:
  const size_t capacity;
  std::unique_ptr<Entry[]> entries;
};

#endif
