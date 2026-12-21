// Included once after the private CcldState definition. Type 15 is separate
// from Dense, PP, and the experimental MoE records (12-14). Each fragment
// occupies one existing 2088-byte event. Never read device buffer contents.
static thread_local CcldExchangeScope* ccldExchangeActive = nullptr;

static CcldLogEvent ccldExchangeEvent(CcldState* s, uint64_t seq, uint64_t start,
                                     uint32_t source, uint32_t phase, uint64_t now) {
  auto e = ccldLogBase(s, CcldLogExchange, seq, now);
  e.reserved = 0x31413241u;  // A2A1
  e.mode = source;  // 1 equal, 2 variable, 3 untyped grouped P2P
  e.frameGroups = phase;  // 1 declaration, 2 plan observed, 3 missing witness
  e.startNs = start;
  return e;
}

static uint64_t ccldExchangeBytes(size_t n, int width) {
  // UINT64_MAX is an unobserved direction, never a valid zero.
  return width <= 0 || n > (UINT64_MAX-1)/uint64_t(width) ? UINT64_MAX : uint64_t(n)*width;
}

template<typename Read>
static void ccldExchangeRows(CcldState* s, uint64_t seq, uint64_t start, unsigned source,
                             Read read, uint64_t previous = 0) {
  constexpr unsigned peers = sizeof(CcldLogEvent::channels)/16;
  static_assert(peers == 112, "incompatible exchange wire payload");
  for (unsigned base = 0; base < unsigned(s->nranks); base += peers) {
    auto e = ccldExchangeEvent(s, seq, start, source, 1, start);
    e.count = previous;
    e.frameBytes = base;
    e.frameChannels = std::min(peers, unsigned(s->nranks)-base);
    auto* out = reinterpret_cast<unsigned char*>(e.channels);
    for (unsigned i = 0; i < e.frameChannels; ++i) {
      const uint64_t pair[] = {read(base+i, true), read(base+i, false)};
      std::memcpy(out + 16*i, pair, sizeof(pair));
    }
    ccldWrite(s, e);
  }
}

// Host-only plan coverage. A negative peer identifies a packed parent witness,
// never a PP endpoint. One bit per direction and peer, 32 peers per mask.
static bool ccldExchangeChild(ncclComm* comm, int peer, bool send, CcldPpEndpoint& out) {
  const auto* a = ccldExchangeActive;
  if (!a || a->comm != comm) return false;
  if (peer != comm->rank && peer >= 0 && peer < comm->nRanks) {
    out = {a->serial, unsigned(peer)/32*32, a->start, 0,
           uint64_t{1} << (2*(peer%32) + (send ? 0 : 1)), -1, nullptr, a->variable};
  }
  return true;
}

static bool ccldMergeExchange(CcldPpEndpoint* items, unsigned used, const CcldPpEndpoint& e) {
  if (e.peer != -1) return false;
  for (unsigned i = 0; i < used; ++i) {
    auto& p = items[i];
    if (p.peer == -1 && p.sequence == e.sequence && p.ordinal == e.ordinal) {
      p.bytes |= e.bytes;
      return true;
    }
  }
  return false;
}

static CcldLogEvent ccldExchangeFence(CcldState* s, const CcldPpEndpoint& p,
                                     uint32_t phase, uint64_t now) {
  auto e = ccldExchangeEvent(s, p.sequence, p.started, p.send ? 2 : 1, phase, now);
  e.frameBytes = uint32_t(p.ordinal);
  e.bytes = p.bytes;
  return e;
}
