#ifndef NCCL_CCLD_FRAME_POOL_H_
#define NCCL_CCLD_FRAME_POOL_H_

#include <algorithm>
#include <atomic>
#include <cstdint>

// The communicator maps backing storage and creates completion events before
// publishing the pool. Opening a new slot range takes only a host CAS.
class CcldFramePool {
 public:
  void initialize(unsigned initial, unsigned maximum) {
    initial_ = initial;
    maximum_ = maximum;
    active_.store(initial, std::memory_order_relaxed);
  }

  bool expandable() const { return initial_ < maximum_; }
  unsigned initial() const { return initial_; }
  unsigned capacity() const { return active_.load(std::memory_order_acquire); }

  // tryClaim owns the slot only if it transitions from free to preparing.
  // Existing slots keep their addresses and indices when a range opens.
  template <typename TryClaim>
  unsigned claim(uint64_t sequence, TryClaim tryClaim) {
    unsigned visible = capacity();
    const unsigned preferred = sequence % visible;
    if (tryClaim(preferred)) return preferred;
    if (!expandable()) return maximum_;

    unsigned first = 0;
    for (;;) {
      for (unsigned index = first; index < visible; ++index) {
        if (index != preferred && tryClaim(index)) return index;
      }
      if (visible == maximum_) return maximum_;
      first = visible;
      const unsigned expanded = std::min(visible * 2, maximum_);
      if (active_.compare_exchange_strong(visible, expanded, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        visible = expanded;
      }
    }
  }

 private:
  unsigned initial_ = 0, maximum_ = 0;
  std::atomic<unsigned> active_{0};
};

#endif
