#ifndef NCCL_CCLD_H_
#define NCCL_CCLD_H_

#include <stdint.h>
#include <stddef.h>

// The variable tail contains only the communicator's actual channels. A
// second subgroup is retained whenever Tree can be selected.
#define CCLD_BLOCKS 8
#define CCLD_MAX_BLOCKS 2048
#ifdef CCLD_NCCL_WIDE_CHANNELS
#define CCLD_MAX_CHANNELS 64
#else
#define CCLD_MAX_CHANNELS 32
#endif
#define CCLD_GROUPS 2

enum CcldCountMode : uint8_t {
  CcldCountLegacy = 0,
  CcldCountBuffered = 1,
  CcldCountSilent = 2,
};

struct CcldChannel {
  uint64_t send, recv;
#ifdef CCLD_FAULT_INJECTION
  // Preserve the 16-byte stride alignment of the counter pair.
  alignas(16) uint64_t executedFault;
#endif
};
static_assert(sizeof(CcldChannel) % 16 == 0, "counter pair must be aligned in every channel");
// Optional Ring-only wait counter slots, separately allocated when enabled.
struct CcldWaitChannel {
  uint64_t data, credit;
};
constexpr unsigned CCLD_TREE_PEERS = 4;
constexpr uint32_t CCLD_WAIT_RING_FLAG = 1u << 30;
constexpr uint32_t CCLD_WAIT_TREE_FLAG = 1u << 31;
constexpr uint32_t CCLD_WAIT_BYTES_MASK = 0x3fffffffu;
struct CcldTreeWaitChannel {
  // Parent first, then the three child slots in device Tree order.
  CcldWaitChannel peers[CCLD_TREE_PEERS];
};
struct CcldBlock {
  uint64_t commHash, opCount;
  struct CcldChannel channel[1];
};
struct CcldFrame {
  uint64_t kernelIndex, mode, counter, detectChannel;
  unsigned char blocks[1];
};
static_assert(offsetof(CcldFrame, blocks) == 32, "frame header must be 32 bytes");
static_assert(offsetof(CcldBlock, channel) == 16, "dynamic block header must be 16 bytes");
static inline size_t ccldBlockBytes(unsigned channels, unsigned groups) {
  return offsetof(CcldBlock, channel) + size_t(channels) * groups * sizeof(CcldChannel);
}
static inline size_t ccldFrameBytes(unsigned channels, unsigned groups, unsigned blocks) {
  return offsetof(CcldFrame, blocks) + blocks * ccldBlockBytes(channels, groups);
}
static inline CcldBlock* ccldFrameBlock(CcldFrame* frame, unsigned index, unsigned channels, unsigned groups) {
  return reinterpret_cast<CcldBlock*>(reinterpret_cast<unsigned char*>(frame) +
      offsetof(CcldFrame, blocks) + index * ccldBlockBytes(channels, groups));
}

#ifndef __CUDACC__
#include <cuda_runtime.h>
struct ncclComm;
struct ncclInfo;
struct ncclTaskColl;
struct ncclDevWorkColl;
struct ncclKernelPlan;
void ccldInit(struct ncclComm* comm);
void ccldFree(struct ncclComm* comm);
void ccldDeviceConfig(struct ncclComm* comm, CcldFrame** frame, uint32_t* blockBytes,
                      uint8_t* groups, uint8_t* countMode,
                      CcldWaitChannel** waitFrame, uint32_t* waitBlockBytes);
uint64_t ccldEnter(struct ncclComm* comm, const struct ncclInfo* info);
void ccldPlan(struct ncclComm* comm, struct ncclKernelPlan* plan);
void ccldDiscardGroupedTask(struct ncclComm* comm, uint64_t seq);
void ccldCallbackEnqueue(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
// A negative host plan slot denotes completion deferred to ncclLaunchFinish.
cudaEvent_t ccldDeferredCompletionEvent(struct ncclComm* comm, int slotPlus1);
void ccldFinishDeferredCompletion(struct ncclComm* comm, int slotPlus1, bool success, bool eventRecorded);
#endif
#endif
