#ifndef CCLD_PP_ENDPOINT_H
#define CCLD_PP_ENDPOINT_H

#include <cstdint>
#include "comm.h"

struct ncclInfo;

constexpr uint64_t CcldPpSequence = uint64_t{1} << 63;
constexpr uint32_t CcldPpEndpointRecord = uint32_t{1} << 29;

bool ccldPpEnabled(ncclComm*);
void ccldPpEnter(ncclComm*, const ncclInfo*, CcldPpEndpoint*);
void ccldPpToPlan(ncclComm*, ncclKernelPlan*, const CcldPpEndpoint&);
void ccldBindPeerWork(ncclComm*, ncclKernelPlan*, ncclDevWorkP2p*, const CcldPpEndpoint*, const CcldPpEndpoint*);
void ccldPpCommit(ncclComm*, ncclKernelPlan*, hipStream_t);
void ccldPpAbandon(ncclComm*, ncclKernelPlan*);
#endif
