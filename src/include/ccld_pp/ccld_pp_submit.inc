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
  std::lock_guard<std::mutex> lock(pp.mutex);
  if (!plan->ccldReserved) {
    for (unsigned i = 0; i < pp.batches.size(); ++i) {
      if (!pp.batches[i].count) { plan->ccldReserved = i + 1; break; }
    }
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
    plan->ccldReserved = 0;
    auto status = batch.event ? hipSuccess : hipEventCreateWithFlags(&batch.event, hipEventDisableTiming);
    if (!batch.fused && status == hipSuccess) status = hipEventRecord(batch.event, stream);
    if (status != hipSuccess) {
      for (unsigned i = 0; i < batch.count; ++i)
        ccldPpDrop(state, batch.endpoints[i], "p2p_event_record_failed");
      batch.count = 0;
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
    batch.submitted = true;
    const unsigned active = pp.inFlight.fetch_add(1, std::memory_order_release) + 1;
    if (state->drainAt && active == state->drainAt && pp.fuse && state->clockedProbe)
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
  plan->ccldReserved = 0;
  for (unsigned i = 0; i < batch.count; ++i)
    ccldPpDrop(state, batch.endpoints[i], "p2p_plan_reclaimed_without_launch");
  batch.count = 0;
}
