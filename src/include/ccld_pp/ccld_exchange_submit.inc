CcldExchangeScope::CcldExchangeScope(ncclComm* c, bool v, size_t count,
    const size_t* sends, const size_t* recvs, int width, uintptr_t stream) :
    comm(c), previous(ccldExchangeContext()), serial(0), start(0), variable(v) {
  auto* s = ccldState(c);
  if (!s || !s->exchangeEnabled) return;
  serial = 1 + s->exchangeSeq.fetch_add(1, std::memory_order_relaxed);
  start = ccldNow();
  // Consecutive submissions on the same host thread, communicator and
  // stream only. No stream pointer crosses the wire. Adjacency alone does
  // not prove blocking: the analyzer also requires overlapping evidence.
  struct Last { const ncclComm* c; uintptr_t stream; uint64_t seq; };
  static thread_local Last last{};
  const uint64_t predecessor = last.c == c && last.seq+1 == serial &&
      last.stream == stream ? last.seq : 0;
  last = {c, stream, serial};
  ccldExchangeContext() = s->pp ? this : nullptr;
  ccldExchangeRows(s, serial, start, v ? 2 : 1, [=](unsigned peer, bool send) {
    const auto* counts = send ? sends : recvs;
    if (v && !counts) return UINT64_MAX;
    return ccldExchangeBytes(v ? counts[peer] : count, width);
  }, predecessor);
}
CcldExchangeScope::~CcldExchangeScope() {
  if (serial) ccldExchangeContext() = previous;
}

// A group is not a collective declaration. A sparse row keeps unknown
// directions. Even a complete rectangular mesh is only a local candidate.
void ccldInspectMesh(ncclComm* comm) {
  auto* s = ccldState(comm);
  auto& p = comm->planner;
  if (!s || !s->exchangeEnabled || !s->pp || comm->nRanks < 3 ||
      p.nTasksColl || p.nTasksP2p < 2 || (p.streams && p.streams->next) ||
      ncclCudaGraphValid(p.capturingGraph)) return;
  const auto task = [&](unsigned peer, bool send) {
    auto& q = p.peers[peer];
    return send ? ncclIntruQueueHead(&q.sendQueue) : ncclIntruQueueHead(&q.recvQueue);
  };
  unsigned peers = 0;
  bool hasSend = false, hasRecv = false;
  for (int peer = 0; peer < comm->nRanks; ++peer) {
    auto* a = task(peer, true);
    auto* b = task(peer, false);
    if (peer != comm->rank && (a || b)) ++peers;
    for (auto* t : {a, b}) {
      if (!t) continue;
      const auto& ep = CCLD_EXCHANGE_ENDPOINT(t);
      if (t->next || ep.peer < 0) return;  // duplicate or another parent
    }
    if (peer != comm->rank) {
      hasSend |= (a != nullptr);
      hasRecv |= (b != nullptr);
    }
  }
  if (peers < 2 || !hasSend || !hasRecv) return;
  const uint64_t id = 1 + s->meshSeq.fetch_add(1, std::memory_order_relaxed);
  ccldExchangeRows(s, id, ccldNow(), 3, [&](unsigned peer, bool send) {
    auto* t = task(peer, send);
    return t ? uint64_t(t->bytes) : UINT64_MAX;
  });
}
