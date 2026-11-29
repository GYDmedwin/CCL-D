#ifndef NCCL_CCLD_ALLOC_H_
#define NCCL_CCLD_ALLOC_H_

#include <stddef.h>
#include <string.h>

#include <cuda_runtime.h>

// Keep ownership of the mapped host pointer and its CUDA device alias together.
struct CcldMappedAllocation {
  void* host = nullptr;
  void* device = nullptr;
  size_t bytes = 0;

  void reset() {
    host = nullptr;
    device = nullptr;
    bytes = 0;
  }

  bool empty() const { return host == nullptr && device == nullptr && bytes == 0; }
};

inline cudaError_t ccldMappedHostAlloc(CcldMappedAllocation* allocation, size_t bytes) {
  if (allocation == nullptr) return cudaErrorInvalidValue;
  allocation->reset();
  if (bytes == 0) return cudaSuccess;

  cudaError_t error = cudaHostAlloc(&allocation->host, bytes, cudaHostAllocMapped);
  if (error != cudaSuccess) {
    allocation->reset();
    return error;
  }
  error = cudaHostGetDevicePointer(&allocation->device, allocation->host, 0);
  if (error != cudaSuccess) {
    cudaFreeHost(allocation->host);
    allocation->reset();
    return error;
  }
  allocation->bytes = bytes;
  memset(allocation->host, 0, bytes);
  return cudaSuccess;
}

inline cudaError_t ccldMappedHostFree(CcldMappedAllocation* allocation) {
  if (allocation == nullptr) return cudaErrorInvalidValue;
  if (allocation->host == nullptr && allocation->device == nullptr && allocation->bytes == 0) {
    return cudaSuccess;
  }
  if (allocation->host == nullptr) {
    allocation->reset();
    return cudaErrorInvalidValue;
  }
  cudaError_t error = cudaFreeHost(allocation->host);
  if (error == cudaSuccess) allocation->reset();
  return error;
}

#endif
