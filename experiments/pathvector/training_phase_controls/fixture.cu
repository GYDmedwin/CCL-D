#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include "fault_gate.cuh"

namespace {
PhaseGate* host_page;
PhaseGate* device_page;
thread_local int next_kind;
#ifdef __HIPCC__
int clock_khz;
#endif
uint64_t bound_comm, bound_op;
int bound_local = -1;
__global__ void delayInput(PhaseGate* page) { phaseDelay(page, true); }
}

extern "C" int phaseInit() {
#ifdef __HIPCC__
  int device;
  hipError_t result = hipGetDevice(&device);
  if (result != hipSuccess) return result;
  result = hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate, device);
  if (result != hipSuccess || clock_khz <= 0) return hipErrorInvalidValue;
  result = hipHostMalloc(reinterpret_cast<void**>(&host_page), sizeof(PhaseGate), hipHostMallocMapped);
  if (result != hipSuccess) return result;
  return hipHostGetDevicePointer(reinterpret_cast<void**>(&device_page), host_page, 0);
#else
  cudaError_t result = cudaHostAlloc(&host_page, sizeof(PhaseGate), cudaHostAllocMapped);
  if (result != cudaSuccess) return result;
  return cudaHostGetDevicePointer(&device_page, host_page, 0);
#endif
}
extern "C" void phaseArm(int kind, uint64_t duration_ns) {
  host_page->entered = host_page->released = 0;
#ifdef __HIPCC__
  host_page->duration_ticks = duration_ns * clock_khz / 1000000ULL;
#else
  host_page->duration_ticks = duration_ns;
#endif
  next_kind = kind;
  bound_comm = bound_op = 0;
  bound_local = -1;
}
extern "C" int phaseDelayInput(uintptr_t stream) {
#ifdef __HIPCC__
  hipLaunchKernelGGL(delayInput, dim3(1), dim3(1), 0, reinterpret_cast<hipStream_t>(stream), device_page);
  return hipGetLastError();
#else
  delayInput<<<1,1,0,reinterpret_cast<cudaStream_t>(stream)>>>(device_page);
  return cudaGetLastError();
#endif
}
extern "C" int phaseRead() {
  if (host_page->released) return 2;
  return host_page->entered ? 1 : 0;
}
extern "C" void phaseIdentity(uint64_t* comm, uint64_t* op, int* local) {
  *comm = bound_comm; *op = bound_op; *local = bound_local;
}
extern "C" uint32_t ccldTakeTrainingControl(uint64_t comm, uint64_t op, int local, uint64_t* gate) {
  int kind = next_kind;
  if (kind) {
    next_kind = 0;
    bound_comm = comm; bound_op = op; bound_local = local;
    *gate = reinterpret_cast<uintptr_t>(device_page);
  }
  return kind;
}
