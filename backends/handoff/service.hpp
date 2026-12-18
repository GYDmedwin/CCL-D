#pragma once
#include <cstddef>
#include "tracker.hpp"

extern "C" void ccldPassiveBeginWorkWait();
// Return 1 for an unambiguous successful wait, including default stream 0.
// End always closes the current scope, including on unknown stream or null output.
extern "C" int ccldPassiveEndWorkWait(size_t* stream);

namespace handoff {
Tracker& tracker();
State probe(Scope, Handle);
bool in_submission_scope();
uint64_t submission_id();
uint64_t pre_submit_id();
bool shadow_record_allowed();
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
struct RecordPolicy {
  uint64_t submission;
  bool in_scope, allow_shadow;
};
RecordPolicy record_policy();
#endif
unsigned fast_work_wait_flags();
#ifdef HANDOFF_HIP
struct PrivateCompletionCounts {
  uint64_t tracked, bypassed, failed;
};
PrivateCompletionCounts private_completion_counts();
#endif
void publish_endpoint(uint64_t comm, int member);
}
