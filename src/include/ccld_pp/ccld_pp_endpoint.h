#ifndef CCLD_PP_ENDPOINT_H
#define CCLD_PP_ENDPOINT_H

#include <cstdint>
#include "comm.h"

struct ncclInfo;

// Host metadata only. Neither the work FIFO nor the 2,088-byte wire layout changes.
struct CcldPpEndpoint {
  uint64_t sequence, ordinal, started, count, bytes;
  int peer;
  const char* datatype;
  bool send;
};

struct CcldPpTask {
  ncclTaskP2p task;
  CcldPpEndpoint endpoint;
};

constexpr uint64_t CcldPpSequence = uint64_t{1} << 63;
constexpr uint32_t CcldPpEndpointRecord = uint32_t{1} << 29;

#include "ccld_alltoall.h"
static inline void ccldMarkChild(const CcldExchangeScope& scope, int peer, bool send, CcldPpEndpoint& out) {
  out = {scope.serial, unsigned(peer)/32*32, scope.start, 0,
         uint64_t{1} << (2*(peer%32) + (send ? 0 : 1)), -1, nullptr, scope.variable};
}
void ccldAttachPeerWork(ncclComm*, ncclKernelPlan*, ncclDevWorkP2p*, const CcldPpEndpoint*, const CcldPpEndpoint*);
bool ccldPpEnabled(ncclComm*);
void ccldPpEnter(ncclComm*, const ncclInfo*, CcldPpEndpoint*);
void ccldPpToPlan(ncclComm*, ncclKernelPlan*, const CcldPpEndpoint&);
void ccldBindPeerWork(ncclComm*, ncclKernelPlan*, ncclDevWorkP2p*, const CcldPpEndpoint*, const CcldPpEndpoint*);
void ccldPpCommit(ncclComm*, ncclKernelPlan*, hipStream_t);
void ccldPpAbandon(ncclComm*, ncclKernelPlan*);
#endif
