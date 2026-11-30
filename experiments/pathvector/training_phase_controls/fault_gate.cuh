#pragma once
#include <stdint.h>

// Test-only page. The observer does not map it or receive its contents.
struct PhaseGate {
  volatile uint32_t entered, released;
  uint64_t duration_ticks;
};

static __device__ __forceinline__ uint64_t phaseTime() {
#ifdef __HIPCC__
  return wall_clock64();
#else
  uint64_t now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now;
#endif
}

static __device__ __forceinline__ void phaseDelay(PhaseGate* page, bool report) {
  if (report) {
    page->entered = 1;
    __threadfence_system();
  }
  const uint64_t start = phaseTime();
  while (phaseTime() - start < page->duration_ticks) {}
  if (report) {
    page->released = 1;
    __threadfence_system();
  }
}
