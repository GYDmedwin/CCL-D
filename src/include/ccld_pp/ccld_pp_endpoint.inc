static CcldLogEvent ccldPpRecord(CcldState* state, const CcldPpEndpoint& endpoint,
                                 CcldLogType kind, uint64_t now) {
  auto event = ccldLogBase(state, kind, endpoint.sequence, now);
  event.mode = CcldPpEndpointRecord;
  event.startNs = endpoint.started;
  event.bytes = endpoint.bytes;
  event.count = endpoint.count;
  event.frameBytes = static_cast<uint32_t>(endpoint.peer);
  event.frameChannels = static_cast<uint32_t>(endpoint.ordinal);
  event.frameGroups = static_cast<uint32_t>(endpoint.ordinal >> 32);
  ccldWireText(event.op, endpoint.send ? "Send" : "Recv");
  ccldWireText(event.datatype, endpoint.datatype);
  return event;
}

extern "C" __attribute__((weak, visibility("default"))) void ccldPassivePpEndpoint(
    uint64_t, uint64_t, int, int, uintptr_t, int);
extern "C" __attribute__((weak, visibility("default"))) void ccldPassiveDiscard(
    uint64_t, uint64_t);

static void ccldPpDrop(CcldState* state, const CcldPpEndpoint& endpoint, const char* reason) {
  if (endpoint.peer == -1) {
    auto missing = ccldExchangeFence(state, endpoint, 3, ccldNow());
    ccldWireText(missing.reason, reason);
    ccldWrite(state, missing);
    return;
  }
  auto event = ccldPpRecord(state, endpoint, CcldLogDropped, ccldNow());
  ccldWireText(event.reason, reason);
  ccldWrite(state, event);
  if (ccldPassiveDiscard)
    ccldPassiveDiscard(state->commHash, endpoint.sequence);
}

static bool ccldPpBusy(const CcldState* state) {
  return state->pp && state->pp->inFlight.load(std::memory_order_acquire) != 0;
}

static void ccldPpPoll(CcldState* state, int& currentDevice, uint64_t now, bool finishing) {
  if (!state->pp || (!finishing && !ccldPpBusy(state))) return;
  auto& pp = *state->pp;
  const bool deviceReady = ccldPpBusy(state) && ccldSelectEventDevice(state, currentDevice);
  std::unique_lock<std::mutex> lock(pp.mutex, std::defer_lock);
  if (finishing) lock.lock();
  else if (!lock.try_lock()) return;
  for (auto& batch : pp.batches) {
    if (!batch.count || (!batch.submitted && !finishing)) continue;
    // A submitted batch is immutable until this sole consumer clears count.
    // Do not let a slow HIP query block the training thread's next Send/Recv.
    auto status = hipErrorNotReady;
    if (deviceReady && batch.submitted) {
      const auto event = batch.event;
      lock.unlock();
      status = hipEventQuery(event);
      lock.lock();
    }
    if (status == hipErrorNotReady && !finishing) {
      if (batch.used && now > batch.lastSample && now-batch.lastSample >= state->dumpNs) {
        batch.lastSample = now;
        for (unsigned j = 0; j < batch.count; ++j) {
          const auto& e = batch.endpoints[j];
          if (e.peer == -1) {
            auto snap = ccldPeerReport(state, batch, e, false, now);
            if (snap.frameGroups == 5) ccldWrite(state, snap);
          }
        }
      }
      continue;
    }
    for (unsigned i = 0; i < batch.count; ++i) {
      auto& endpoint = batch.endpoints[i];
      if (status == hipSuccess) {
        if (endpoint.peer == -1) {
          ccldWrite(state, ccldPeerReport(state, batch, endpoint, true, std::max(now, ccldNow())));
          continue;
        }
        if (ccldPassiveComplete)
          ccldPassiveComplete(state->commHash, endpoint.sequence);
        ccldWrite(state, ccldPpRecord(state, endpoint, CcldLogComplete, std::max(now, ccldNow())));
      } else {
        ccldPpDrop(state, endpoint, finishing ? "p2p_completion_unobserved" : "p2p_event_query_failed");
      }
    }
    if (batch.fused) {
      // All observer references retired above. Keep the last ordering
      // event valid until the next stream has waited, even on query error.
      state->launchFence.complete(batch.event, state->spareLaunchEvent);
      batch.fused = false;
    }
    if (batch.submitted) pp.inFlight.fetch_sub(1, std::memory_order_release);
    batch.resetPeers(status != hipSuccess);
    batch.count = 0;
    batch.submitted = false;
  }
}
