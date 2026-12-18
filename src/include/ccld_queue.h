#ifndef NCCL_CCLD_QUEUE_H_
#define NCCL_CCLD_QUEUE_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <limits>

struct CcldCacheAligned {
  // Both native trees are built in language modes predating aligned new.
  static void* operator new(size_t size, const std::nothrow_t&) noexcept {
    void* storage = nullptr;
    return posix_memalign(&storage, 64, size) == 0 ? storage : nullptr;
  }
  static void operator delete(void* storage) noexcept { std::free(storage); }
  static void operator delete(void* storage, const std::nothrow_t&) noexcept { std::free(storage); }
};

// Bounded MPSC queue: producers never wait for the consumer when full.
template <typename T, size_t Capacity = 0>
class CcldQueue : public CcldCacheAligned {
  static_assert(Capacity == 0 || Capacity >= 2, "queue needs at least two cells");

  struct Cell {
    std::atomic<size_t> sequence;
    size_t batchRemaining;
    T value;
  };

  static size_t roundCapacity(size_t requested) {
    if (requested < 2) return 0;
    constexpr size_t limit = std::numeric_limits<size_t>::max() / sizeof(Cell);
    size_t rounded = 2;
    while (rounded < requested) {
      if (rounded > limit / 2) return 0;
      rounded *= 2;
    }
    return rounded;
  }

  const size_t capacity, mask;
  std::unique_ptr<Cell[]> cells;
  alignas(64) std::atomic<size_t> producer{0};
  alignas(64) size_t consumer = 0;

 public:
  static size_t storageBytes(size_t n) { return roundCapacity(n)*sizeof(Cell); }
  explicit CcldQueue(size_t requested = Capacity)
      : capacity(roundCapacity(requested)), mask(capacity - 1),
        cells(capacity ? new (std::nothrow) Cell[capacity] : nullptr) {
    if (cells) {
      for (size_t i = 0; i < capacity; ++i) {
        cells[i].sequence.store(i, std::memory_order_relaxed);
      }
    }
  }

  bool valid() const { return cells != nullptr; }
  size_t slots() const { return cells ? capacity : 0; }
  size_t allocatedBytes() const { return cells ? capacity * sizeof(Cell) : 0; }
  bool lockFree() const { return producer.is_lock_free(); }

  bool push(const T& value) {
    return pushBatch(&value, 1);
  }

  bool pushBatch(const T* values, size_t count) {
    if (!cells || !values || count == 0 || count > capacity) return false;
    size_t pos = producer.load(std::memory_order_relaxed);
    for (;;) {
      size_t available = 0;
      for (; available < count; ++available) {
        const size_t index = pos + available;
        const size_t sequence = cells[index & mask].sequence.load(std::memory_order_acquire);
        const intptr_t diff = intptr_t(sequence - index);
        if (diff < 0) return false;
        if (diff > 0) break;
      }
      if (available != count) {
        pos = producer.load(std::memory_order_relaxed);
      } else if (producer.compare_exchange_weak(pos, pos + count, std::memory_order_relaxed)) {
        break;
      }
    }
    for (size_t offset = count; offset > 0; --offset) {
      // Publish the first cell last so the consumer sees the whole batch.
      Cell& cell = cells[(pos + offset - 1) & mask];
      cell.batchRemaining = count - offset + 1;
      cell.value = values[offset - 1];
      cell.sequence.store(pos + offset, std::memory_order_release);
    }
    return true;
  }

  const T* peek() const {
    if (!cells) return nullptr;
    const Cell& cell = cells[consumer & mask];
    const size_t sequence = cell.sequence.load(std::memory_order_acquire);
    return sequence == consumer + 1 ? &cell.value : nullptr;
  }

  size_t popBatch(T* values, size_t limit) {
    if (!values || !peek()) return 0;
    const size_t count = cells[consumer & mask].batchRemaining;
    if (count > limit) return 0;
    for (size_t i = 0; i < count; ++i) pop(values[i]);
    return count;
  }

  bool pop(T& value) {
    if (!cells) return false;
    Cell& cell = cells[consumer & mask];
    const size_t sequence = cell.sequence.load(std::memory_order_acquire);
    if (sequence != consumer + 1) return false;
    value = cell.value;
    cell.sequence.store(consumer + capacity, std::memory_order_release);
    ++consumer;
    return true;
  }
};

#endif
