#ifndef NCCL_CCLD_LAUNCH_FENCE_H_
#define NCCL_CCLD_LAUNCH_FENCE_H_

#include <mutex>
#include <atomic>
#include <utility>

// A successful single-stream launch publishes its stop event as the next
// RCCL ordering fence. Preserve that event after polling without pinning a
// telemetry frame. Only the probe touches spare while the workers are live.
template<class Event>
class CcldLaunchFence {
  std::mutex mutex;
  std::atomic<Event> latest{Event{}};

 public:
  void set(Event next) {
    std::lock_guard<std::mutex> lock(mutex);
    latest.store(next, std::memory_order_release);
  }

  template<class Wait>
  auto wait(Wait submit) -> decltype(submit(std::declval<Event&>())) {
    std::lock_guard<std::mutex> lock(mutex);
    Event current = latest.load(std::memory_order_relaxed);
    return submit(current);
  }

  // Called after a successful query, before releasing the frame to producers.
  // A spare is never a member of the frame pool. When it still names the
  // latest fence, 'done' cannot also be latest, so it cannot be reused here.
  void complete(Event& done, Event& spare) {
    // set(done) precedes release of eventRecorded on this slot, acquired by
    // the probe. A different value therefore came from a later set() that
    // drained old waiters under mutex. No producer can reuse done before
    // this slot retires. Only the probe can exchange it with the spare.
    if (done != latest.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(mutex);
    if (done == latest.load(std::memory_order_relaxed)) std::swap(done, spare);
  }
};

#endif
