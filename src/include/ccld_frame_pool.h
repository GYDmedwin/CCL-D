#ifndef NCCL_CCLD_FRAME_POOL_H_
#define NCCL_CCLD_FRAME_POOL_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

// A set bit owns a free slot. Releasing the bit publishes the retired slot
// before a producer can claim it again. Segment storage is never moved.
class CcldFrameSlots {
 public:
  CcldFrameSlots(unsigned first, unsigned count)
      : first(first), count(count), wordCount((count + 63) / 64),
        freeWords(new (std::nothrow) std::atomic<uint64_t>[wordCount]) {
    if (!freeWords) return;
    for (unsigned i = 0; i < wordCount; ++i)
      freeWords[i].store(validBits(i), std::memory_order_relaxed);
  }

  const unsigned first, count;

  bool valid() const { return freeWords != nullptr; }

  bool claim(unsigned index) {
    const uint64_t bit = uint64_t{1} << (index % 64);
    auto& word = freeWords[index / 64];
    uint64_t old = word.load(std::memory_order_relaxed);
    while (old & bit) {
      if (word.compare_exchange_weak(old, old & ~bit, std::memory_order_acquire,
                                     std::memory_order_relaxed)) return true;
    }
    return false;
  }

  unsigned claimAny() {
    for (unsigned i = 0; i < wordCount; ++i) {
      auto& word = freeWords[i];
      uint64_t old = word.load(std::memory_order_relaxed);
      while (old != 0) {
        const unsigned bit = __builtin_ctzll(old);
        if (word.compare_exchange_weak(old, old & (old - 1), std::memory_order_acquire,
                                       std::memory_order_relaxed)) return i * 64 + bit;
      }
    }
    return count;
  }

  void retire(unsigned index) {
    freeWords[index / 64].fetch_or(uint64_t{1} << (index % 64), std::memory_order_release);
  }

  // The sole poller attempts this between scans. Acquire the free bits as
  // a normal claimant would. One outstanding claim vetoes the entire trim.
  bool closeIfIdle() {
    for (unsigned i=0;i<wordCount;++i) {
      uint64_t all=validBits(i);
      if (!freeWords[i].compare_exchange_strong(all,0,std::memory_order_acq_rel)) {
        for (unsigned j=0;j<i;++j) freeWords[j].store(validBits(j),std::memory_order_release);
        return false;
      }
    }
    return true;
  }
  void reopen() {
    for (unsigned i=0;i<wordCount;++i)
      freeWords[i].store(validBits(i),std::memory_order_release);
  }

  template<typename Visit>
  void forEachClaimed(Visit visit) const {
    for (unsigned i = 0; i < wordCount; ++i) {
      uint64_t occupied = ~freeWords[i].load(std::memory_order_acquire) & validBits(i);
      while (occupied != 0) {
        visit(i * 64 + __builtin_ctzll(occupied));
        occupied &= occupied - 1;
      }
    }
  }

 private:
  uint64_t validBits(unsigned word) const {
    const unsigned bits = std::min(64u, count - word * 64);
    return bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
  }

  const unsigned wordCount;
  std::unique_ptr<std::atomic<uint64_t>[]> freeWords;
};

template<typename Segment, unsigned MaxSegments>
class CcldFramePool {
 public:
  struct Claim {
    Segment* segment;
    unsigned local;
    explicit operator bool() const { return segment != nullptr; }
    unsigned slot() const { return segment->available.first + local; }
  };

  unsigned segments() const { return published.load(std::memory_order_acquire); }
  Segment& at(unsigned index) const { return *table[index]; }
  unsigned capacity(unsigned visible) const {
    if (visible == 0) return 0;
    const auto& range = at(visible - 1).available;
    return range.first + range.count;
  }
  unsigned capacity() const { return capacity(segments()); }

  // Only the initializer or the holder of the per-communicator growth lock
  // publishes. Readers acquire the bound before touching a new segment.
  bool publish(std::unique_ptr<Segment> next) {
    const unsigned index = segments();
    if (index == MaxSegments || table[index] || !next || !next->available.valid() ||
        next->available.count == 0 || next->available.first != capacity(index)) return false;
    table[index] = std::move(next);
    published.store(index + 1, std::memory_order_release);
    return true;
  }

  // Called under the segment mutex. Pointers and event ownership live to
  // communicator teardown. Only idle backing mappings may leave the pool.
  Segment* suspendTail() {
    const unsigned n=segments();
    if (n<=1 || !table[n-1]->available.closeIfIdle()) return nullptr;
    published.store(n-1,std::memory_order_release);
    return table[n-1].get();
  }
  Segment* suspended() const {
    const unsigned n=segments();
    return n<MaxSegments ? table[n].get() : nullptr;
  }
  void republish() {
    const unsigned n=segments();
    published.store(n+1,std::memory_order_release);
    // A producer with an earlier bound can only claim a newly opened bit
    // after the remapping and the new lookup bound have been published.
    table[n]->available.reopen();
  }

  Claim locate(unsigned slot, unsigned visible) const {
    while (visible != 0) {
      auto& segment = at(--visible);
      const auto& range = segment.available;
      if (slot >= range.first) return slot - range.first < range.count
          ? Claim{&segment, slot - range.first} : Claim{nullptr, 0};
    }
    return {nullptr, 0};
  }

  Claim claim(uint64_t sequence) const {
    const unsigned visible = segments();
    if (!visible) return {nullptr, 0};
    Claim preferred = locate(sequence % capacity(visible), visible);
    if (preferred.segment->available.claim(preferred.local)) return preferred;
    for (unsigned i = 0; i < visible; ++i) {
      auto& segment = at(i);
      const unsigned local = segment.available.claimAny();
      if (local != segment.available.count) return {&segment, local};
    }
    return {nullptr, 0};
  }

 private:
  std::array<std::unique_ptr<Segment>, MaxSegments> table{};
  std::atomic<unsigned> published{0};
};

#endif
