#pragma once
// Included by the RCCL host telemetry translation unit only. No additional
// stream operations, GPU timers, shared files or callbacks into the framework.
#if defined(CCLD_HOST_INPUT)
#include <atomic>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

namespace ccld_input {
struct Sample { uint64_t begin, release, cpu, kind; };
struct ThreadState {
  Sample last;
  uint64_t generation;
  pid_t pid;
  bool nested;
};
static thread_local ThreadState local{};
static std::atomic<unsigned> observers{0};
static std::atomic<uint64_t> generation{1};
static void enable() {
  observers.fetch_add(1, std::memory_order_release);
}
static void disable() {
  if (observers.fetch_sub(1, std::memory_order_acq_rel) == 1)
    generation.fetch_add(1, std::memory_order_release);
}
static uint64_t readClock(clockid_t id) {
  timespec t{};
  if (clock_gettime(id,&t) != 0) return 0;
  return static_cast<uint64_t>(t.tv_sec)*1000000000ull+t.tv_nsec;
}
template<class F, class... A>
static hipError_t observe(uint64_t kind, F f, A... a) {
  if (!f) return hipErrorNotSupported;
  if (!observers.load(std::memory_order_acquire) || local.nested) return f(a...);
  local.nested = true;
  local.last = {};
  const auto epoch = generation.load(std::memory_order_acquire);
  const int previous = errno;
  const auto begin = readClock(CLOCK_MONOTONIC);
  errno = previous;
  const auto status = f(a...);
  const int saved = errno;
  const auto end = readClock(CLOCK_MONOTONIC);
  const auto cpu = readClock(CLOCK_THREAD_CPUTIME_ID);
  if (status == hipSuccess && begin && end >= begin && cpu) {
    local.pid = getpid();
    local.generation = epoch;
    local.last = {begin, end, cpu, kind};
  }
  local.nested = false;
  errno = saved;
  return status;
}
static Sample consume(bool wanted) {
  Sample sample = local.last;
  local.last = {};
  if (!wanted || local.nested || !sample.kind) return {};
  const int saved = errno;
  const auto cpu = readClock(CLOCK_THREAD_CPUTIME_ID);
  const bool valid = getpid()==local.pid && local.generation==generation.load(std::memory_order_acquire);
  errno = saved;
  if (!valid || cpu < sample.cpu) return {};
  sample.cpu = cpu - sample.cpu;
  return sample;
}
} // namespace ccld_input

// Resolve the next runtime implementation once per API. The asynchronous wait
// observer is separate and does not consume the host sync sample.
#define CCLD_OBSERVER extern "C" __attribute__((visibility("default")))
CCLD_OBSERVER hipError_t hipDeviceSynchronize() {
  static const auto next = reinterpret_cast<decltype(&hipDeviceSynchronize)>(dlsym(RTLD_NEXT,"hipDeviceSynchronize"));
  return ccld_input::observe(1, next);
}
CCLD_OBSERVER hipError_t hipStreamSynchronize(hipStream_t stream) {
  static const auto next = reinterpret_cast<decltype(&hipStreamSynchronize)>(dlsym(RTLD_NEXT,"hipStreamSynchronize"));
  return ccld_input::observe(2, next, stream);
}
CCLD_OBSERVER hipError_t hipEventSynchronize(hipEvent_t event) {
  static const auto next = reinterpret_cast<decltype(&hipEventSynchronize)>(dlsym(RTLD_NEXT,"hipEventSynchronize"));
  return ccld_input::observe(3, next, event);
}
#undef CCLD_OBSERVER

struct CcldQueuedEntry : CcldEnteredSlim {
  ccld_input::Sample input;
  CcldQueuedEntry() = default;
  CcldQueuedEntry(const CcldEnteredSlim& event, const ccld_input::Sample& evidence)
      : CcldEnteredSlim(event), input(evidence) {}
};
#else
using CcldQueuedEntry = CcldEnteredSlim;
#endif
