#include "ccld_frame_pool.h"

#include <array>
#include <cassert>
#include <limits>
#include <thread>
#include <vector>

int main() {
  constexpr unsigned limit = 2048;
  CcldFramePool pool;
  std::array<std::atomic<bool>, limit> busy;
  for (auto& slot : busy) slot.store(false, std::memory_order_relaxed);
  const auto tryClaim = [&busy](unsigned slot) {
    bool expected = false;
    return busy[slot].compare_exchange_strong(expected, true, std::memory_order_acq_rel);
  };

  pool.initialize(512, limit);
  for (unsigned seq = 0; seq < 512; ++seq) assert(pool.claim(seq, tryClaim) == seq);
  assert(pool.capacity() == 512);
  assert(pool.claim(512, tryClaim) == 512);
  assert(pool.capacity() == 1024);
  for (unsigned seq = 513; seq < 1024; ++seq) assert(pool.claim(seq, tryClaim) == seq);
  assert(pool.claim(1024, tryClaim) == 1024);
  assert(pool.capacity() == limit);
  for (unsigned seq = 1025; seq < limit; ++seq) assert(pool.claim(seq, tryClaim) == seq);
  assert(pool.claim(limit, tryClaim) == limit);
  busy[0].store(false, std::memory_order_release);
  // At the sequence wrap boundary the slot preferred by modulo is busy.
  assert(pool.claim(std::numeric_limits<uint64_t>::max(), tryClaim) == 0);
  assert(pool.claim(0, tryClaim) == limit);

  for (auto& slot : busy) slot.store(false, std::memory_order_relaxed);
  pool.initialize(511, 1300);
  std::array<unsigned, 1300> slots{};
  std::vector<std::thread> producers;
  for (unsigned worker = 0; worker < 5; ++worker) {
    producers.emplace_back([&, worker] {
      for (unsigned seq = worker; seq < slots.size(); seq += 5)
        slots[seq] = pool.claim(seq, tryClaim);
    });
  }
  for (auto& producer : producers) producer.join();
  std::sort(slots.begin(), slots.end());
  for (unsigned i = 0; i < slots.size(); ++i) assert(slots[i] == i);
  assert(pool.capacity() == slots.size());

  for (auto& slot : busy) slot.store(false, std::memory_order_relaxed);
  pool.initialize(8, 8);
  assert(pool.claim(7, tryClaim) == 7);
  assert(pool.claim(15, tryClaim) == 8);
  assert(pool.capacity() == 8);
}
