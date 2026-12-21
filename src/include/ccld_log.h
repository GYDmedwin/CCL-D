#ifndef NCCL_CCLD_LOG_H_
#define NCCL_CCLD_LOG_H_

#include <stdint.h>
#include <cstring>
#include <type_traits>
#include "ccld.h"

// Keep the fixed wire stride. V2 snapshots use consecutive parts when
// the active channels do not fit in one V1 record.
constexpr unsigned CCLD_RECORD_CHANNELS = 32;
constexpr uint32_t CCLD_FRAGMENT_VERSION = 2;
constexpr uint32_t CCLD_OBSERVED_PROGRESS = 1u << 31;
constexpr uint32_t CCLD_BUILTIN_REDUCTION = 1u << 30;
enum CcldLogType : uint32_t {
  CcldLogInit = 1,
  CcldLogEntered = 2,
  CcldLogSnapshot = 3,
  CcldLogComplete = 4,
  CcldLogHeartbeat = 5,
  CcldLogDropped = 6,
  CcldLogRingWait = 7,
  CcldLogEnd = 8,
  CcldLogTreeWait = 10,
  CcldLogExchange = 15
};

struct CcldLogChannel {
  int32_t id, parent;
  uint64_t send, recv, sendChanges, recvChanges, sendDelta, recvDelta;
};

struct CcldTreeLogChannel {
  int32_t id, parent;
  int32_t children[CCLD_TREE_PEERS - 1];
  uint32_t reserved;
  uint32_t data[CCLD_TREE_PEERS], credit[CCLD_TREE_PEERS];
};

struct CcldLogEvent {
  uint32_t magic, version, type, reserved;
  uint64_t hash, seq, nowNs, startNs, count, bytes, windowNs;
  uint32_t rank, nranks, frameBytes, frameChannels, frameGroups, pollUs, mode, nChannels;
  char host[64], op[16], algorithm[16], protocol[16], datatype[16], reason[64];
  CcldLogChannel channels[CCLD_RECORD_CHANNELS];
};

static_assert(sizeof(CcldLogChannel) == 56, "binary channel layout changed");
static_assert(sizeof(CcldTreeLogChannel) == sizeof(CcldLogChannel),
              "Tree wait channels must fit the wire record");
static_assert(sizeof(CcldLogEvent) == 2088, "binary event layout changed");
static_assert(std::is_trivially_copyable<CcldLogEvent>::value,
              "binary records must be trivially copyable");

// A fence record has no channel samples. UINT32_MAX is the rootless sentinel.
inline void ccldLogCompletionOnly(CcldLogEvent& event, int32_t root, bool mixedPlan = false) {
  static constexpr char tag[] = "completion_only";
  static constexpr char mixedTag[] = "plan_completion";
  std::memcpy(event.reason, mixedPlan ? mixedTag : tag, sizeof(tag));
  event.reserved = static_cast<uint32_t>(root);
}

// Progress records do not use the initialization record's frame dimensions.
inline void ccldLogFirstProgress(CcldLogEvent& event, uint64_t monoNs) {
  event.mode |= CCLD_OBSERVED_PROGRESS;
  event.frameBytes = static_cast<uint32_t>(monoNs);
  event.frameChannels = static_cast<uint32_t>(monoNs >> 32);
}

inline void ccldLogReduction(CcldLogEvent& event, uint32_t reduction) {
  if (reduction == 0) return;
  event.mode |= CCLD_BUILTIN_REDUCTION;
  event.frameGroups = reduction;
}

#endif
