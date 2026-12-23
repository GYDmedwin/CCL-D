// Compile the production directory, page lifetime and process budget on a CPU.
// Only driver calls and opaque payloads are substituted.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "ccld_budget.h"

static CcldProcessBudget bank(64u<<20);
CcldProcessBudget& ccldProcessBudget() { return bank; }
using hipEvent_t = void*;
struct CcldPeerCell { uint64_t data[2]; };
struct CcldPpEndpoint { uint64_t seq; };
struct hsa_agent_t { int handle; };
struct hsa_amd_memory_pool_t { int handle; };
struct ncclComm { int nRanks; bool validHsaAgent; hsa_agent_t hsaAgent;
  bool autoPerPeerOn=false;
  int p2pnChannels=32, p2pnChannelsPerPeer=2;
};
struct CcldMappedAllocation {
  void *host = nullptr, *device = nullptr;
  size_t size = 0;
  bool empty() const {return !host;}
  void reset() { *this = {}; }
};
enum {ncclSuccess=0, hipSuccess=0};
static unsigned freed=0, maps=0, events=0;
static bool fail_alloc=false, fail_free=false;
int rocmGetFineGrainHostPool(hsa_agent_t, hsa_amd_memory_pool_t* p) {p->handle=1;return 0;}
int rocmHsaHostAlloc(hsa_agent_t,hsa_amd_memory_pool_t,size_t n,void** p) {
  if (fail_alloc) return 1;
  ++maps; *p=std::malloc(n); assert(*p); return 0;
}
int rocm_hsa_amd_memory_pool_free(void* ptr) {
  if (fail_free) return 1;
  ++freed;std::free(ptr);return 0;
}
int ccldMappedHostAlloc(CcldMappedAllocation* m,size_t n) {
  void* p=std::calloc(1,n);assert(p); *m={p,p,n};++maps;return 0;
}
int ccldMappedHostFree(CcldMappedAllocation* m) {
  std::free(m->host);m->reset();++freed;return 0;
}
void hipEventDestroy(hipEvent_t) {++events;}
#define WARN(...) (void)0
#include "ccld_pp/ccld_plan_pool.inc"

int main() {
  ncclComm c{64,true,{1}};
  {
    CcldPpJournal p(64);
    assert(p.initialize(&c,true,75,2) && p.elastic());
    assert(p.batches.size()==32 && p.trigger.load()==16);
    auto* stable=p.batches[0].host;
    for (unsigned n=1;n<=16;++n) assert(p.acquire()==n);
    // An unrelated communicator can hold the entire remaining budget.
    CcldBudgetCharge other;
    assert(other.claim(bank,bank.maximum-bank.inUse()));
    p.resize(1);
    assert(p.failures==1 && p.batches.size()==32 && bank.denials());
    other.clear();
    fail_alloc=true; p.resize(1); fail_alloc=false;
    assert(p.failures==2 && p.batches.size()==32);
    p.resize(1);
    assert(p.batches.size()==64 && p.batches[0].host==stable);
    p.resize(1);
    assert(p.batches.size()==75 && p.grows==2 && p.peakCapacity==75);
    for (unsigned n=17;n<=75;++n) assert(p.acquire()==n);
    assert(!p.acquire() && p.misses==1 && p.peak==75);
    for (unsigned n=0;n<74;++n) p.retire(n);
    auto& last=p.batches[74];
    last.event=&c;
    assert(!p.quietTail() && !p.quietTail() && p.quietTail());
    p.resize(-1);
    assert(p.batches.size()==75); // reserved but not yet submitted
    last.used=1;
    last.resetPeers(true);
    p.retire(74);
    p.resize(-1);
    assert(p.batches.size()==75 && last.quarantine && p.occupied==1);
    last.quarantine=false;  // fixture simulates a completion fence
    p.retire(74);
    const auto before=bank.inUse();
    p.resize(-1);
    assert(p.batches.size()==64 && p.trims==1 && bank.inUse()<before);
    p.resize(1);
    assert(&p.batches[74]==&last && last.event==&c && last.host && last.device);
    assert(bank.inUse()==before);
    fail_free=true;
    p.resize(-1);
    fail_free=false;
    assert(p.failures==3 && p.batches.size()==64 && bank.inUse()==before);
    p.resize(1);
    assert(p.batches.size()==75 && bank.inUse()==before);
    p.resize(-1);p.resize(-1);
    assert(p.batches.size()==32 && p.batches[0].host==stable);
  }
  assert(!bank.inUse() && events==1 && freed==maps);
  {
    CcldPpJournal p(64);
    assert(p.initialize(&c,true,1024,2));
    const auto* first=p.batches[0].device;
    std::thread reader([&] {
      for (int n=0;n<100000;++n) {
        std::lock_guard<std::mutex> lock(p.mutex);
        const auto id=p.acquire();
        assert(id && p.batches[id-1].device==first);
        p.retire(id-1);
      }
    });
    for (int i=0;i<5;++i) p.resize(1);
    assert(p.batches.size()==1024);
    for (int i=0;i<5;++i) p.resize(-1);
    reader.join();
    assert(p.batches.size()==32 && !p.occupied && !p.misses);
  }
  {
    c.validHsaAgent=false;
    CcldPpJournal p(64);
    assert(p.initialize(&c,true,80,2) && !p.elastic() && p.batches.size()==80);
    CcldPpJournal pp(64);
    assert(pp.initialize(&c,false,1024,2) && pp.batches.size()==32 && !pp.limit);
  }
  for (int width : {1,2,4,8,16,32}) {
    for (bool adaptive : {false,true}) {
      ncclComm ep{8,true,{1},adaptive,32,width};
      CcldPpJournal pool(8);
      assert(pool.initialize(&ep,true,64,2));
      const auto cells = 2u*8u*(adaptive ? 32 : std::max(2,width));
      assert(pool.limit == cells && pool.peerLimit == 32);
      assert(pool.batches[1].host == pool.batches[0].host + cells);
      assert(pool.batches[0].peers.capacity() >= pool.peerLimit);
      pool.resize(1);
      assert(pool.batches.size()==64 && pool.batches[33].host == pool.batches[32].host + cells);
    }
  }
  assert(bank.inUse()==0 && freed==maps && bank.peak()<=bank.maximum);
}
