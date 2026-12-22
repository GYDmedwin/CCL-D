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
  // A peer phase may defer a query, never substitute for completion.
  // Every slot gets a compulsory driver check at least every four sweeps.
  const unsigned force = pp.probeTurn++ % 4;
  for (unsigned slot=0;slot<pp.batches.size();++slot) {
    auto& batch=pp.batches[slot];
    if (!batch.count || (!batch.submitted && !finishing)) continue;
    // A submitted batch is immutable until this sole consumer clears count.
    // Do not let a slow HIP query block the training thread's next Send/Recv.
    auto status = hipErrorNotReady;
    if (deviceReady && batch.submitted) {
      // A queued or active fragment cannot certify completion. It can
      // only defer an additional driver query, never release the slot.
      // Do not defer snapshots, shutdown, pressure drains or native PP.
      if (!finishing && batch.fused && batch.used &&
          !batch.peers.empty() && slot % 4 != force &&
          now >= batch.lastSample && now - batch.lastSample < state->dumpNs &&
          pp.inFlight.load(std::memory_order_relaxed) < pp.batches.size()) {
        const auto& head = batch.peers.front();
        const auto& tail = batch.peers.back();
        const auto* cells = batch.host;
        // This range remains owned until a successful completion query.
        // Missing progress is not evidence that an operation has failed.
        bool pending = false;
        if (state->demandProbe && cells) {
          // Phase 2 is monotonic in this immutable reservation. An
          // incomplete representative part prevents certified completion.
          // Skip only the driver query. The fence still owns all parts.
          while (batch.checkedPeers < batch.peers.size()) {
            const auto& p = batch.peers[batch.checkedPeers];
            if (__atomic_load_n(&cells[p.base].phase, __ATOMIC_ACQUIRE) < 2) break;
            ++batch.checkedPeers;
          }
          pending = batch.checkedPeers < batch.peers.size();
        } else if (cells) {
          pending = __atomic_load_n(&cells[head.base].phase, __ATOMIC_ACQUIRE) < 2 ||
                    __atomic_load_n(&cells[tail.base].phase, __ATOMIC_ACQUIRE) < 2;
        }
        if (pending) {
          unsigned k = 0;
          while (k < batch.count && batch.endpoints[k].peer == -1) ++k;
          if (k == batch.count) continue;
        }
      }
      const auto event = batch.event;
      lock.unlock();
      status = hipEventQuery(event);
      lock.lock();
    }
    // Publish adjacent exchange rows together. Preserve the old per-row
    // fallback under pressure. Never combine PP records with an exchange.
    const auto emit = [&](unsigned first, bool final) {
      CcldLogEvent records[4];
      unsigned count = 0, next = first;
      while (next < batch.count && count < 4 && batch.endpoints[next].peer == -1) {
        const auto& e = batch.endpoints[next++];
        records[count] = ccldPeerReport(state, batch, e, final,
            final ? std::max(now, ccldNow()) : now);
        if (final || records[count].frameGroups == 5) ++count;
      }
      if (count == 1 || (count > 1 && (!state->logQueue ||
          !state->logQueue->pushBatch(records, count)))) {
        for (unsigned k = 0; k < count; ++k) ccldWrite(state, records[k]);
      }
      return next;
    };
    if (status == hipErrorNotReady && !finishing) {
      if (batch.used && now > batch.lastSample && now-batch.lastSample >= state->dumpNs) {
        batch.lastSample = now;
        // Keep the reservation live while copying. Snapshot from the
        // immutable plan, without serializing a subsequent launch.
        lock.unlock();
        for (unsigned j = 0; j < batch.count;) {
          if (batch.endpoints[j].peer != -1) { ++j; continue; }
          j = emit(j, false);
        }
        lock.lock();
      }
      continue;
    }
    // Only the poller retires a submitted batch. Keep count nonzero
    // during the immutable copy so a producer cannot reuse its cells.
    const bool clearPeers = status == hipSuccess && batch.submitted && batch.used;
    if (clearPeers) lock.unlock();
    for (unsigned i = 0; i < batch.count; ++i) {
      auto& endpoint = batch.endpoints[i];
      if (status == hipSuccess) {
        if (endpoint.peer == -1) {
          i = emit(i, true) - 1;
          continue;
        }
        if (ccldPassiveComplete)
          ccldPassiveComplete(state->commHash, endpoint.sequence);
        ccldWrite(state, ccldPpRecord(state, endpoint, CcldLogComplete, std::max(now, ccldNow())));
      } else {
        ccldPpDrop(state, endpoint, finishing ? "p2p_completion_unobserved" : "p2p_event_query_failed");
      }
    }
    if (clearPeers) {
      std::memset(batch.host, 0,
                  size_t(batch.used)*sizeof(CcldPeerCell));
      lock.lock();
    }
    if (batch.fused) {
      // All observer references retired above. Keep the last ordering
      // event valid until the next stream has waited, even on query error.
      state->launchFence.complete(batch.event, state->spareLaunchEvent);
      batch.fused = false;
    }
    if (batch.submitted) {
      ++pp.retiredPlans;
      pp.inFlight.fetch_sub(1, std::memory_order_release);
    }
    batch.resetPeers(status != hipSuccess);
    batch.count = 0;
    batch.submitted = false;
    pp.retire(slot);
  }
}
