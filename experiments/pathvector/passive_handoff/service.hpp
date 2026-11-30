#pragma once
#include "tracker.hpp"
namespace handoff {
Tracker& tracker();
State probe(Scope, Handle);
void publish_endpoint(uint64_t comm, int member);
}
