#ifndef NCCL_CCLD_GLOBAL_RANK_H_
#define NCCL_CCLD_GLOBAL_RANK_H_

#include "ccld_log.h"
#include <cstdio>

// A launcher identity is a pair. Never substitute a device ordinal, a node-
// local rank, or a Slurm task id (a task may launch several training ranks).
inline bool ccldParseRank(const char* s, uint32_t& value) {
  if (!s || !*s) return false;
  value = 0;
  for (; *s; ++s) {
    if (*s < '0' || *s > '9') return false;
    const uint32_t digit = static_cast<uint32_t>(*s - '0');
    if (value > (2147483647u - digit) / 10u) return false;
    value = 10u * value + digit;
  }
  return true;
}

// The three operation labels are unused in a zero-initialized comm_init.
// No change to the record stride, frame or per-collective path.
inline void ccldLogGlobalRank(CcldLogEvent& init, const char* rank, const char* size) {
  uint32_t r, n;
  if (init.type != CcldLogInit || !ccldParseRank(rank, r) ||
      !ccldParseRank(size, n) || n < init.nranks || r >= n) return;
  std::memcpy(init.algorithm, "rank_v1", sizeof("rank_v1"));
  std::snprintf(init.protocol, sizeof(init.protocol), "%u", static_cast<unsigned>(r));
  std::snprintf(init.datatype, sizeof(init.datatype), "%u", static_cast<unsigned>(n));
}
#endif
