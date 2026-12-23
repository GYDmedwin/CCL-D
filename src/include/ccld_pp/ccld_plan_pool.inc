// Mapped pages are added by the existing growth worker. Index i and its
// event never move. A slot is pinned from reservation through the last
// snapshot copy, including the period before the kernel is submitted.
struct CcldPpJournal {
  static constexpr unsigned first = 32, maximum = 1024;
  struct Peer { uint64_t seq; unsigned peer, base, parts; };
  struct Batch {
    std::vector<Peer> peers;
    CcldPeerCell *host = nullptr, *device = nullptr;
    unsigned used = 0;
    size_t checkedPeers = 0;
    uint64_t lastSample = 0;
    bool quarantine = false;
    void resetPeers(bool unsafe=false) {
      quarantine |= unsafe && used;
      peers.clear();
      checkedPeers = 0;
      used = 0;
      lastSample = 0;
    }
    std::array<CcldPpEndpoint, 32> endpoints{};
    hipEvent_t event = nullptr;
    unsigned count = 0;
    bool submitted = false, fused = false;
  };
  struct Page {
    CcldBudgetCharge meta, data;
    std::unique_ptr<Batch[]> slots;
    CcldMappedAllocation mapping;
    unsigned n = 0;
    bool hsa = false;
    bool release() {
      if (mapping.empty()) return true;
      if (hsa) {
        if (rocm_hsa_amd_memory_pool_free(mapping.host)!=ncclSuccess) return false;
        mapping.reset();
      } else if (ccldMappedHostFree(&mapping)!=hipSuccess) return false;
      data.clear();
      return true;
    }
    ~Page() {
      bool safe = true;
      for (unsigned k=0;k<n;++k) {
        auto& b=slots[k];
        safe &= !b.quarantine && !b.used;
        if (b.event) (void)hipEventDestroy(b.event);
      }
      if (!safe || !release()) data.detach();
    }
  };
  struct Directory {
    std::array<Batch*,maximum> ptr{};
    std::atomic<unsigned> visible{0};
    unsigned size() const { return visible.load(std::memory_order_acquire); }
    Batch& operator[](unsigned i) const { return *ptr[i]; }
  } batches;
  std::array<Page,6> pages;
  std::array<uint64_t,maximum/64> pins{};
  hsa_agent_t agent{};
  hsa_amd_memory_pool_t pool{};
  unsigned peerLimit = 0;
  unsigned limit = 0, top = 0, ceiling = first, quietLimit = 8;
  unsigned occupied = 0, peak = 0, peakCapacity = first, recent = 0, quiet = 0;
  unsigned grows = 0, trims = 0, failures = 0;
  uint64_t misses = 0;
  // action and page construction are serialized by the process grower.
  std::atomic<int> action{0};
  std::atomic<unsigned> trigger{maximum+1};
  uint64_t retiredPlans = 0;
  unsigned probeTurn = 0;
  std::vector<std::array<uint64_t, 2>> ordinals;
  uint64_t sequence = 0;
  std::atomic<unsigned> inFlight{0};
  bool fuse = false;
  uint64_t reused = 0, recorded = 0;
  std::mutex mutex;

  explicit CcldPpJournal(int peers) : ordinals(peers) {}
  bool elastic() const { return pool.handle && ceiling>first; }
  // The registration thread owns page 0. With no HSA host pool, reserve
  // bounded backing at registration only. Never call hipHostMalloc from
  // the submission or polling path, even under severe capacity pressure.
  bool initialize(ncclComm* comm, bool exchange, unsigned upper, unsigned windows) {
    if (exchange) {
      // One scheduled pair binds at most two descriptors, but needs
      // two device cells PER PART. The adaptive planner can change its
      // per-peer width after registration, up to the communicator ceiling.
      // Keep descriptors independent of channel width and charge both pools.
      const unsigned fanout = std::max(8u, std::min(512u, unsigned(comm->nRanks)));
      const unsigned width = unsigned(std::max(1, comm->autoPerPeerOn
                                                 ? comm->p2pnChannels
                                                 : comm->p2pnChannelsPerPeer));
      peerLimit = 4u * fanout;
      limit = 2u * fanout * std::max(2u, width);
      ceiling=upper;
      quietLimit=windows;
      if (upper>first && comm->validHsaAgent &&
          rocmGetFineGrainHostPool(comm->hsaAgent,&pool)==ncclSuccess && pool.handle)
        agent=comm->hsaAgent;
      else pool={};
    }
    unsigned start=elastic() ? first : ceiling;
    while (start>first && !ccldProcessBudget().fits(bytes(start))) start=std::max(first,start/2);
    auto& page=pages[0];
    if (!prepare(page,start,false)) {
      if (!page.slots) return false;
      WARN("CCL-D peer mapping unavailable, retaining declarations only");
      pool={};
    }
    publish(page,0);
    if (!elastic()) ceiling=start;
    return true;
  }

  uint64_t bytes(unsigned n) const {
    return uint64_t(n)*(sizeof(Batch)+uint64_t(peerLimit)*sizeof(Peer)+uint64_t(limit)*sizeof(CcldPeerCell));
  }
  // Only the registration thread or the single grower touches an unpublished page.
  bool prepare(Page& page,unsigned n,bool hsa) {
    if (!page.slots) {
      if (!page.meta.claim(ccldProcessBudget(),uint64_t(n)*(sizeof(Batch)+peerLimit*sizeof(Peer)))) return false;
      std::unique_ptr<Batch[]> fresh;
      try {
        fresh.reset(new Batch[n]);
        if (peerLimit) for (unsigned j=0;j<n;++j) fresh[j].peers.reserve(peerLimit);
      } catch (const std::bad_alloc&) { page.meta.clear();return false; }
      page.slots=std::move(fresh);
      page.n=n;
    }
    if (!limit || !page.mapping.empty()) return true;
    const size_t len=size_t(n)*limit*sizeof(CcldPeerCell);
    if (!page.data.claim(ccldProcessBudget(),len)) return false;
    page.hsa=hsa;
    if (hsa) {
      void* ptr=nullptr;
      if (rocmHsaHostAlloc(agent,pool,len,&ptr)!=ncclSuccess) { page.data.clear();return false; }
      memset(ptr,0,len);
      page.mapping=CcldMappedAllocation{ptr,ptr,len};
    } else if (ccldMappedHostAlloc(&page.mapping,len)!=hipSuccess) {
      page.data.clear();
      return false;
    }
    for (unsigned j=0;j<n;++j) {
      auto& slot=page.slots[j];
      slot.host=static_cast<CcldPeerCell*>(page.mapping.host)+size_t(j)*limit;
      slot.device=static_cast<CcldPeerCell*>(page.mapping.device)+size_t(j)*limit;
    }
    return true;
  }
  void publish(Page& page,unsigned start) {
    for (unsigned j=0;j<page.n;++j) batches.ptr[start+j]=&page.slots[j];
    unsigned cap=start+page.n;
    peakCapacity=std::max(peakCapacity,cap);
    batches.visible.store(cap,std::memory_order_release);
    // Keep one half of the page available for bursts while preparing its successor.
    trigger.store(elastic() && cap<ceiling ? cap/2 : maximum+1,std::memory_order_release);
  }
  // Caller holds mutex. Fill from the bottom so an idle suffix can retire.
  unsigned acquire() {
    unsigned cap=batches.size();
    for (unsigned k=0;k*64<cap;++k) {
      uint64_t free=~pins[k];
      if (!free) continue;
      unsigned idx=k*64+unsigned(__builtin_ctzll(free));
      if (idx>=cap) break;
      pins[k]|=uint64_t(1)<<(idx%64);
      recent=std::max(recent,++occupied);
      peak=std::max(peak,occupied);
      return idx+1;
    }
    ++misses;
    recent=cap;
    return 0;
  }
  void retire(unsigned idx) {
    auto& b=batches[idx];
    if (b.quarantine) return;
    pins[idx/64]&=~(uint64_t(1)<<(idx%64));
    --occupied;
  }
  bool quietTail() {
    const unsigned high=std::max(occupied,recent);
    recent=occupied;
    if (!top || high*4>batches.size()-pages[top].n) { quiet=0;return false; }
    return ++quiet>=quietLimit;
  }
  void resize(int change) {
    unsigned cap=batches.size();
    if (change>0 && cap<ceiling && top+1<pages.size()) {
      auto& next=pages[top+1];
      const unsigned n=std::min(cap,ceiling-cap);
      if (!prepare(next,n,true)) {
        ++failures;
        // Admission or mapping failed. Retry only after the next heartbeat.
        trigger.store(maximum+1,std::memory_order_release);
        return;
      }
      std::lock_guard<std::mutex> lock(mutex);
      ++top; ++grows; quiet=0;
      publish(next,cap);
    } else if (change<0) {
      Page* tail=nullptr;
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (!top) return;
        tail=&pages[top];
        const unsigned keep=cap-tail->n;
        if (std::max(recent,occupied)*4>keep) return;
        for (unsigned i=keep;i<cap;++i)
          if (pins[i/64] & (uint64_t(1)<<(i%64))) return;
        batches.visible.store(keep,std::memory_order_release);
        --top; quiet=0; ++trims;
        trigger.store(keep/2,std::memory_order_release);
      }
      // The directory is closed. Keep event handles stable, even for a
      // fused launch. Only the unreferenced mapped backing can be freed.
      if (!tail->release()) ++failures;
    }
  }
};
