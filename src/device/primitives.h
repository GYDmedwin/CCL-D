/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef NCCL_PRIMITIVES_H_
#define NCCL_PRIMITIVES_H_

#include <type_traits>
#include "reduce_kernel.h" // for reduction funcs
#include "common_kernel.h"
#include "common.h"
#include "ccld.h"

// All controls come from GPU-resident work/communicator state. Subgroup
// pointers and accumulators reside in ncclShmem so Primitives carries zero
// extra per-thread member fields across unrolled reduceCopy loops.
__device__ __forceinline__ CcldChannel* ccldOutput(ncclDevWorkColl* work, int tid, int group) {
  if (tid != 0 || ncclShmem.comm.ccldFrame == nullptr) return nullptr;
  const unsigned slot = ccldWorkSlotPlus1(work);
  if (slot == 0) return nullptr;
  unsigned g = group == 0 ? 0 : 1;
  if (g >= ncclShmem.comm.ccldGroups) return nullptr;
  unsigned char* base = reinterpret_cast<unsigned char*>(ncclShmem.comm.ccldFrame) +
      offsetof(CcldFrame, blocks) + size_t(slot - 1) * ncclShmem.comm.ccldBlockBytes +
      offsetof(CcldBlock, channel);
  CcldChannel* channels = reinterpret_cast<CcldChannel*>(base);
  return &channels[ncclShmem.channelId * ncclShmem.comm.ccldGroups + g];
}

__device__ __forceinline__ void ccldStoreSys128(CcldChannel* dst, uint64_t s, uint64_t r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1, %2};"
               :: "l"(cvta_to_global(&dst->send)), "l"(s), "l"(r) : "memory");
#else
  st_volatile_global(&dst->send, s);
  st_volatile_global(&dst->recv, r);
#endif
}

__device__ __forceinline__ void ccldCountShmem(int group, bool send, bool recv) {
  int g = group == 0 ? 0 : 1;
  CcldChannel* out = ncclShmem.ccldOut[g];
  if (out == nullptr) return;
  CcldChannel& local = ncclShmem.ccldCounts[g];
  if (send && recv) {
    ccldStoreSys128(out, ++local.send, ++local.recv);
  } else if (send) {
    st_relaxed_sys_global(&out->send, ++local.send);
  } else if (recv) {
    st_relaxed_sys_global(&out->recv, ++local.recv);
  }
}

// Wait roles accumulate in on-chip shared memory on healthy slices and only
// publish across PCIe every 1,024 spins (active stall) and once at exit.
__device__ __forceinline__ CcldWaitChannel* ccldWaitOutput(ncclDevWorkColl* work, int group) {
  const uint32_t rawCfg = ncclShmem.comm.ccldWaitBlockBytes;
  const uint32_t stride = rawCfg & CCLD_WAIT_BYTES_MASK;
  if (!ncclShmem.comm.ccldWaitFrame || group != 0) return nullptr;
  const unsigned slot = ccldWorkSlotPlus1(work);
  if (slot == 0) return nullptr;
  if ((rawCfg & (CCLD_WAIT_RING_FLAG | CCLD_WAIT_TREE_FLAG)) ? !(rawCfg & CCLD_WAIT_RING_FLAG)
                                                             : (ncclShmem.comm.ccldGroups != 1)) return nullptr;
  if ((ncclShmem.channelId + 1u) * sizeof(CcldWaitChannel) > stride) return nullptr;
  unsigned char* base = reinterpret_cast<unsigned char*>(ncclShmem.comm.ccldWaitFrame) +
      size_t(slot - 1) * stride;
  return reinterpret_cast<CcldWaitChannel*>(base) + ncclShmem.channelId;
}

__device__ __forceinline__ CcldWaitChannel* ccldTreeWaitOutput(ncclDevWorkColl* work, unsigned peerSlot) {
  const uint32_t rawCfg = ncclShmem.comm.ccldWaitBlockBytes;
  const uint32_t stride = rawCfg & CCLD_WAIT_BYTES_MASK;
  if (!ncclShmem.comm.ccldWaitFrame ||
      ncclShmem.comm.ccldGroups != CCLD_GROUPS || peerSlot >= CCLD_TREE_PEERS) return nullptr;
  const unsigned slot = ccldWorkSlotPlus1(work);
  if (slot == 0) return nullptr;
  if ((rawCfg & (CCLD_WAIT_RING_FLAG | CCLD_WAIT_TREE_FLAG)) && !(rawCfg & CCLD_WAIT_TREE_FLAG)) return nullptr;
  if ((ncclShmem.channelId + 1u) * sizeof(CcldTreeWaitChannel) > stride) return nullptr;
  auto* base = reinterpret_cast<unsigned char*>(ncclShmem.comm.ccldWaitFrame) +
      size_t(slot - 1) * stride;
  return &reinterpret_cast<CcldTreeWaitChannel*>(base)[ncclShmem.channelId].peers[peerSlot];
}

__device__ __forceinline__ void ccldSetupSubgroup(ncclDevWorkColl* work, int tid, int group, bool initRingWait) {
  if (tid != 0) return;
  int g = group == 0 ? 0 : 1;
  ncclShmem.ccldOut[g] = ccldOutput(work, 0, group);
  ncclShmem.ccldWaitOut[g] = initRingWait ? ccldWaitOutput(work, group) : nullptr;
}

__device__ __forceinline__ void ccldRingWaitAccum(int group, bool credit, uint64_t delta) {
  CcldWaitChannel& local = ncclShmem.ccldWaitCounts[group == 0 ? 0 : 1];
  if (credit) local.credit += delta;
  else local.data += delta;
}

__device__ __forceinline__ void ccldRingWaitFlush(CcldWaitChannel* out, int group, bool credit, uint64_t delta) {
  CcldWaitChannel& local = ncclShmem.ccldWaitCounts[group == 0 ? 0 : 1];
  if (credit) st_relaxed_sys_global(&out->credit, local.credit += delta);
  else st_relaxed_sys_global(&out->data, local.data += delta);
}

__device__ __forceinline__ void ccldRingWaitFlushRoleExit(int group, bool credit) {
  int g = group == 0 ? 0 : 1;
  CcldWaitChannel* out = ncclShmem.ccldWaitOut[g];
  if (!out) return;
  const CcldWaitChannel& local = ncclShmem.ccldWaitCounts[g];
  const uint64_t val = credit ? local.credit : local.data;
  if (val) st_relaxed_sys_global(credit ? &out->credit : &out->data, val);
}

__device__ __forceinline__ void ccldRingWaitFlushBothExit(int group) {
  int g = group == 0 ? 0 : 1;
  CcldWaitChannel* out = ncclShmem.ccldWaitOut[g];
  if (!out) return;
  const CcldWaitChannel& local = ncclShmem.ccldWaitCounts[g];
  if (local.data) st_relaxed_sys_global(&out->data, local.data);
  if (local.credit) st_relaxed_sys_global(&out->credit, local.credit);
}

__device__ __forceinline__ void ccldTreeWaitAccum(unsigned peerSlot, bool credit, uint64_t delta) {
  CcldWaitChannel& local = ncclShmem.ccldTreeWaitCounts[peerSlot];
  if (credit) local.credit += delta;
  else local.data += delta;
}

__device__ __forceinline__ void ccldTreeWaitFlush(unsigned peerSlot, bool credit, uint64_t delta) {
  CcldWaitChannel& local = ncclShmem.ccldTreeWaitCounts[peerSlot];
  CcldWaitChannel* out = ncclShmem.ccldTreePeerOut[peerSlot];
  if (credit) st_relaxed_sys_global(&out->credit, local.credit += delta);
  else st_relaxed_sys_global(&out->data, local.data += delta);
}

__device__ __forceinline__ void ccldTreeWaitFlushRoleExit(unsigned peerSlot, bool credit) {
  CcldWaitChannel* out = ncclShmem.ccldTreePeerOut[peerSlot];
  if (!out) return;
  const CcldWaitChannel& local = ncclShmem.ccldTreeWaitCounts[peerSlot];
  const uint64_t val = credit ? local.credit : local.data;
  if (val) st_relaxed_sys_global(credit ? &out->credit : &out->data, val);
}

// Explicitly opt-in simulation: bounded in GPU clock cycles and abort-aware.
// H3 spins once per primitive subgroup; S2 delays each send operation.
#ifdef CCLD_FAULT_INJECTION
__device__ __forceinline__ void ccldInject(uint32_t kind, uint64_t cycles, int tid, bool& hangDone, int group) {
  if (tid != 0 || kind == 0 || cycles == 0) return;
  if (kind == 1 && hangDone) return;
  if (kind == 1) hangDone = true;
  unsigned long long started = clock64();
  while (clock64() - started < cycles) {
    if (*ncclShmem.comm.abortFlag) return;
  }
  if (CcldChannel* output = ncclShmem.ccldOut[group == 0 ? 0 : 1])
    st_volatile_global(&output->executedFault, uint64_t(kind));
}
#endif

#define NCCL_SPINS_BEFORE_CHECK_ABORT 1000000

/* Protocol classes: ProtoSimple, ProtoLL, ProtoLL128
 * We use these as template args to the Primtiives class instead of integral
 * enums (e.g. NCCL_PROTO_LL) because for SIMPLE we need to carry a few extra
 * numbers. Also these types hold methods which let us compute numbers important
 * to how that protocol operates with a consistent interface so that our
 * algorithm code can operate protocol parametrically.
 */
template<int SlicePerChunk_1, int StepPerSlice_1, int Unroll_1 = COLL_UNROLL, int MultimemSrcs_1 = 0, int MultimemDsts_1 = 0>
struct ProtoSimple {
  static constexpr int Id = NCCL_PROTO_SIMPLE;
  static constexpr int SlicePerChunk = SlicePerChunk_1;
  static constexpr int StepPerSlice = StepPerSlice_1;
  static constexpr int Unroll = Unroll_1;
  static constexpr int MultimemSrcs = MultimemSrcs_1;
  static constexpr int MultimemDsts = MultimemDsts_1;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return ncclShmem.comm.buffSizes[NCCL_PROTO_SIMPLE]/NCCL_STEPS;
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return sizeof(uint64_t); // Bogus value? Nobody queries this metric for simple.
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 2;
};

struct ProtoLL {
  static constexpr int Id = NCCL_PROTO_LL;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return ncclShmem.comm.buffSizes[NCCL_PROTO_LL]/NCCL_STEPS/2; // Half is data
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return sizeof(uint64_t); // One 16-byte line has 8-bytes of data
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 1;
};

struct ProtoLL128 {
  static constexpr int Id = NCCL_PROTO_LL128;

  // Data bytes (no flags etc) in one step of the fifo queue.
  __device__ static int calcBytePerStep() {
    return (ncclShmem.comm.buffSizes[NCCL_PROTO_LL128]/NCCL_STEPS)*NCCL_LL128_DATAELEMS/NCCL_LL128_LINEELEMS;
  }
  // Granularity of data bytes transferred per thread.
  __device__ static int calcBytePerGrain() {
    return NCCL_LL128_SHMEM_ELEMS_PER_THREAD*NCCL_LL128_DATAELEMS*sizeof(uint64_t)/NCCL_LL128_LINEELEMS;
  }
  // Group width is how many consecutive group values a subchannel occupies.
  static constexpr int MaxGroupWidth = 1;
};

/* Fan (as in fan-in & fan-out) classes hold recv and send counts. The template
 * arguments are static bounds on the maximum values. Asymmetric counts are
 * independent. Symmetric is a static guarantee that nrecv==nsend, so it only
 * stores one value at runtime. This optimization save 32-bit register, but more
 * importantly uses fewer predicate registers when unrolling loops.
 */
template<int MaxRecv_, int MaxSend_>
struct FanAsymmetric {
  static constexpr int MaxRecv = MaxRecv_, MaxSend = MaxSend_;
  int nr, ns;
  FanAsymmetric() = default;
  __device__ FanAsymmetric(int nrecv, int nsend): nr(nrecv), ns(nsend) {
    // assert(nrecv <= MaxRecv && nsend <= MaxSend);
  }
  __device__ int nrecv() const { return MaxRecv ? nr : 0; }
  __device__ int nsend() const { return MaxSend ? ns : 0; }
};

template<int MaxArity>
struct FanSymmetric {
  static constexpr int MaxRecv = MaxArity, MaxSend = MaxArity;
  int n;
  FanSymmetric() = default;
  __device__ FanSymmetric(int nrecv, int nsend): n(nrecv) {
    // assert(nrecv == nsend && nrecv <= MaxArity);
  }
  __device__ int nrecv() const { return n; }
  __device__ int nsend() const { return n; }
};

// The primitives class. Specialized per protocol in the other headers.
template<typename T, typename RedOp, typename Fan, int Direct, typename Proto, int P2p, bool isNetOffload = false>
class Primitives;

// Used by LL & LL128 to implement direct members in the naive way.
template<typename RealPrimitives>
struct PrimitivesWithoutDirect {
  __device__ void directSend(intptr_t inpIx, intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->send(inpIx, eltN);
  }
  __device__ void directSendFromOutput(intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->sendFromOutput(outIx, eltN);
  }
  __device__ void directRecv(intptr_t inpIx, intptr_t outIx, int eltN) {
    static_cast<RealPrimitives*>(this)->recv(outIx, eltN, /*postOp=*/false);
  }
  __device__ void directCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    static_cast<RealPrimitives*>(this)->copySend(inpIx, outIx, eltN, postOp);
  }
  __device__ void directRecvCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    static_cast<RealPrimitives*>(this)->recvCopySend(outIx, eltN, /*postOp=*/false);
  }
  __device__ void directRecvDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    return;
  }
  __device__ void recvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp=false) {
    // Direct is only for the send part
    static_cast<RealPrimitives*>(this)->recvReduceCopySend(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN, bool postOp=false) {
    static_cast<RealPrimitives*>(this)->recvReduceSend(inpIx, eltN);
  }
  __device__ __forceinline__ void directRecvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN, bool postOp=false) {
    static_cast<RealPrimitives*>(this)->recvReduceCopySend(inpIx, outIx, eltN, postOp);
  }
};

#include "prims_simple.h"
#include "prims_ll.h"
#include "prims_ll128.h"
#endif
