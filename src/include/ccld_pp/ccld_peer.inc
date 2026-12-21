// A channel row is a peer here. Low byte = send, high byte = receive.
// Phase 0 = queued, 1 = running, 2 = all parts returned. Each direction
// carries cumulative primitive bytes, maximum directional wait and maximum
// residual ticks, with subtraction performed BEFORE the partition maximum.
static CcldLogEvent ccldPeerReport(CcldState* s, const CcldPpJournal::Batch& batch,
                                    const CcldPpEndpoint& e, bool final, uint64_t now) {
  auto out = ccldExchangeFence(s, e, final ? 6 : 5, now);
  out.frameChannels = std::min(32u, unsigned(s->nranks)-out.frameBytes);
  auto* cells = static_cast<const CcldPeerCell*>(s->pp->samples.host);
  uint64_t mask = 0;
  for (const auto& it : batch.peers) {
    if (it.seq != e.sequence || it.peer < e.ordinal || it.peer >= e.ordinal+32) continue;
    const unsigned idx = it.peer - e.ordinal, dir = it.base & 1;
    auto& row = out.channels[idx];
    const uint64_t bit = uint64_t(1) << (2*idx+dir);
    if (mask & bit) return ccldExchangeFence(s, e, 3, now);
    mask |= bit;
    uint64_t bytes = 0, wait = 0, residual = 0;
    unsigned done = 0, active = 0;
    for (unsigned j = 0; j < it.parts; ++j) {
      const auto& c = cells[it.base + 2*j];
      const auto phase = __atomic_load_n(&c.phase, __ATOMIC_ACQUIRE);
      if (!phase) continue;
      ++active;
      auto t = __atomic_load_n(&c.waitTicks, __ATOMIC_RELAXED);
      wait = std::max(wait, t);
      bytes += __atomic_load_n(&c.advanced, __ATOMIC_RELAXED);
      if (phase == 2) {
        auto duration = __atomic_load_n(&c.elapsed, __ATOMIC_RELAXED);
        residual = std::max(residual, duration > t ? duration-t : uint64_t(0));
        ++done;
      }
    }
    row.id |= (done == it.parts ? 2 : active ? 1 : 0) << (8*dir);
    row.parent |= it.parts << (8*dir);
    (dir ? row.recv : row.send) = bytes;
    (dir ? row.recvChanges : row.sendChanges) = wait;
    (dir ? row.recvDelta : row.sendDelta) = residual;
    if (final && done != it.parts) return ccldExchangeFence(s, e, 3, now);
  }
  // Never extrapolate from a partial row, including reservation exhaustion.
  if (mask != e.bytes) return ccldExchangeFence(s, e, 3, now);
  return out;
}
