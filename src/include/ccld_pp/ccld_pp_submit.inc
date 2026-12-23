extern "C" __attribute__((weak, visibility("default"))) void ccldPassivePpLaunched(
    uint64_t, uint64_t, int, int, hipEvent_t);

bool ccldPpEnabled(ncclComm* comm) {
  const auto* state = ccldState(comm);
  return state && state->pp;
}

void ccldPpEnter(ncclComm* comm, const ncclInfo* info, CcldPpEndpoint* endpoint) {
  auto* state = ccldState(comm);
  auto& pp = *state->pp;
  const int peer = info->root;
  const bool send = info->coll == ncclFuncSend;
  if (state->exchangeEnabled && currentParentP2p() != P2pInvalid) {
    endpoint->peer = -2;  // filter Gather/Scatter and self from mesh inference
    if (!ncclCudaGraphValid(comm->planner.capturingGraph) &&
        (currentParentP2p() == P2pAllToAll || currentParentP2p() == P2pAllToAllv))
      ccldExchangeChild(comm, peer, send, *endpoint);
    return;
  }
  if (!state->ppEnabled || peer < 0 || peer >= comm->nRanks || peer == comm->rank ||
      currentParentP2p() != P2pInvalid || ncclCudaGraphValid(comm->planner.capturingGraph)) return;
  {
    std::lock_guard<std::mutex> lock(pp.mutex);
    *endpoint = {CcldPpSequence | ++pp.sequence, ++pp.ordinals[peer][send ? 0 : 1],
                 ccldNow(), info->count, info->count * ncclTypeSize(info->datatype),
                 peer, ncclDatatypeToString(info->datatype), send};
  }
  ccldWrite(state, ccldPpRecord(state, *endpoint, CcldLogEntered, endpoint->started));
  if (ccldPassivePpEndpoint)
    ccldPassivePpEndpoint(state->commHash, endpoint->sequence, state->rank, state->device,
                         reinterpret_cast<uintptr_t>(info->stream), !send);
}

void ccldPpToPlan(ncclComm* comm, ncclKernelPlan* plan, const CcldPpEndpoint& endpoint) {
  if (!endpoint.sequence) return;
  auto* state = ccldState(comm);
  auto& pp = *state->pp;
  if (plan->persistent) {
    ccldPpDrop(state, endpoint, "p2p_graph_capture");
    return;
  }
  // The planner owns its reserved batch until ccldPpCommit publishes
  // submitted under pp.mutex. A mask merge changes only an existing
  // endpoint. Reservation and any count change remain serialized.
  if (plan->ccldReserved && endpoint.peer == -1) {
    auto& owned = pp.batches[plan->ccldReserved - 1];
    if (ccldMergeExchange(owned.endpoints.data(), owned.count, endpoint)) return;
  }
  std::lock_guard<std::mutex> lock(pp.mutex);
  if (!plan->ccldReserved) {
    plan->ccldReserved = pp.acquire();
    if (pp.occupied >= pp.trigger.load(std::memory_order_relaxed))
      ccldProcessWorkers().planRequest(pp);
  }
  if (!plan->ccldReserved) {
    ccldPpDrop(state, endpoint, "p2p_plan_capacity");
    return;
  }
  auto& batch = pp.batches[plan->ccldReserved - 1];
  if (ccldMergeExchange(batch.endpoints.data(), batch.count, endpoint)) return;
  if (batch.count == batch.endpoints.size()) {
    ccldPpDrop(state, endpoint, "p2p_endpoint_capacity");
    return;
  }
  batch.endpoints[batch.count++] = endpoint;
}

void ccldPpCommit(ncclComm* comm, ncclKernelPlan* plan, hipStream_t stream) {
  if (!plan->ccldReserved) return;
  auto* state = ccldState(comm);
  auto& pp = *state->pp;
  {
    std::lock_guard<std::mutex> lock(pp.mutex);
    auto& batch = pp.batches[plan->ccldReserved - 1];
    const unsigned slot=plan->ccldReserved-1;
    plan->ccldReserved = 0;
    auto status = batch.event ? hipSuccess : hipEventCreateWithFlags(&batch.event, hipEventDisableTiming);
    if (!batch.fused && status == hipSuccess) status = hipEventRecord(batch.event, stream);
    if (status != hipSuccess) {
      for (unsigned i = 0; i < batch.count; ++i)
        ccldPpDrop(state, batch.endpoints[i], "p2p_event_record_failed");
      batch.resetPeers(true);
      batch.count = 0;
      pp.retire(slot);
      return;
    }
    if (ccldPassivePpLaunched) {
      for (unsigned i = 0; i < batch.count; ++i)
        if (batch.endpoints[i].peer >= 0)
          ccldPassivePpLaunched(state->commHash, batch.endpoints[i].sequence,
                                state->rank, state->device, batch.event);
    }
    if (batch.fused) ++pp.reused;
    else ++pp.recorded;
    batch.lastSample = ccldNow();
    batch.submitted = true;
    const unsigned active = pp.inFlight.fetch_add(1, std::memory_order_release) + 1;
    // Paired with the acquire of inFlight and the generation-based wait in
    // probeLoop. An idle-to-busy transition must also wake a parked probe.
    if ((state->demandProbe && (active == 1 || active == pp.batches.size()/4)) ||
        (state->drainAt && active == state->drainAt && pp.fuse && state->clockedProbe))
      ccldProcessWorkers().wakeProbe();
  }
  // In clocked mode a wake cannot move the next due tick forward.
  if (!pp.fuse || !state->clockedProbe) ccldProcessWorkers().wakeProbe();
}

void ccldPpAbandon(ncclComm* comm, ncclKernelPlan* plan) {
  if (!plan->ccldReserved) return;
  auto* state = ccldState(comm);
  if (!state || !state->pp) {
    plan->ccldReserved = 0;
    return;
  }
  auto& pp = *state->pp;
  std::lock_guard<std::mutex> lock(pp.mutex);
  auto& batch = pp.batches[plan->ccldReserved - 1];
  const unsigned slot=plan->ccldReserved-1;
  plan->ccldReserved = 0;
  for (unsigned i = 0; i < batch.count; ++i)
    ccldPpDrop(state, batch.endpoints[i], "p2p_plan_reclaimed_without_launch");
  batch.resetPeers(true);
  batch.count = 0;
  pp.retire(slot);
}

// Each batch owns a disjoint range until its HIP completion fence retires.
// No host callbacks, allocation, or HIP API calls on the submission path.
void ccldBindPeerWork(ncclComm* comm, ncclKernelPlan* plan, ncclDevWorkP2p* work,
                      const CcldPpEndpoint* send, const CcldPpEndpoint* recv) {
  if (!plan->ccldReserved || plan->persistent) return;
  auto& pp = *ccldState(comm)->pp;
  // Like the rest of the planner, this batch has one producer until Commit.
  auto& batch = pp.batches[plan->ccldReserved - 1];
  const unsigned n = 2u*std::max(work->nSendChannels, work->nRecvChannels);
  const unsigned descriptors =
      unsigned(send && send->peer == -1 && send->sequence && work->nSendChannels) +
      unsigned(recv && recv->peer == -1 && recv->sequence && work->nRecvChannels);
  if (!n || !batch.host || batch.used + n > pp.limit ||
      batch.peers.size() + descriptors > pp.peerLimit) return;
  const unsigned base = batch.used;
  const auto ptr = reinterpret_cast<uintptr_t>(batch.device + base);
  work->ccldPeerLo = uint32_t(ptr);
  work->ccldPeerHi = uint32_t(ptr >> 32);
  // Initially zero from ccldMappedHostAlloc, then cleared by the poller after a successful fence.
  for (unsigned dir = 0; dir < 2; ++dir) {
    const auto* ep = dir ? recv : send;
    const unsigned parts = dir ? work->nRecvChannels : work->nSendChannels;
    if (!ep || ep->peer != -1 || !ep->sequence || !parts) continue;
    const auto peer = dir ? work->recvRank : work->sendRank;
    batch.peers.push_back({ep->sequence, unsigned(peer), base+dir, parts});
  }
  batch.used += n;
}

// One entry per scheduled peer pair. The planner owns a reserved batch until
// ccldPpCommit. Only a matching packed endpoint's mask may be updated here.
// All count changes, overflows, and mixed PP plans keep the serialized path.
void ccldAttachPeerWork(ncclComm* comm, ncclKernelPlan* plan, ncclDevWorkP2p* work,
                        const CcldPpEndpoint* tx, const CcldPpEndpoint* rx) {
  if (!((tx && tx->peer == -1) || (rx && rx->peer == -1))) {
    if (tx && tx->sequence) ccldPpToPlan(comm, plan, *tx);
    if (rx && rx->sequence) ccldPpToPlan(comm, plan, *rx);
    return;
  }
  auto& pp = *ccldState(comm)->pp;
  if (plan->ccldReserved && !plan->persistent && tx && rx &&
      tx->peer == -1 && rx->peer == -1 && tx->sequence && rx->sequence) {
    auto& b = pp.batches[plan->ccldReserved - 1];
    CcldPpEndpoint* send = nullptr;
    CcldPpEndpoint* recv = nullptr;
    for (unsigned i = 0; i < b.count; ++i) {
      auto& row = b.endpoints[i];
      if (row.peer != -1) continue;
      if (row.sequence == tx->sequence && row.ordinal == tx->ordinal) send = &row;
      if (row.sequence == rx->sequence && row.ordinal == rx->ordinal) recv = &row;
      if (send && recv) {
        send->bytes |= tx->bytes;
        recv->bytes |= rx->bytes;
        ccldBindPeerWork(comm, plan, work, tx, rx);
        return;
      }
    }
  }
  if (tx) ccldPpToPlan(comm, plan, *tx);
  if (rx) ccldPpToPlan(comm, plan, *rx);
  ccldBindPeerWork(comm, plan, work, tx, rx);
}
