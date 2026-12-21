// Host-only ABI fixture. Exercises the same row builder, task tagging, folding
// and mesh rejection used by the HIP library. No runtime or accelerator needed.
#include <atomic>
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <vector>
#include "ccld_log.h"
#include "ccld_alltoall.h"

struct CcldPpEndpoint {
  uint64_t sequence, ordinal, started, count, bytes;
  int peer;
  const char* datatype;
  bool send;
};
struct CcldState {
  unsigned rank, nranks;
  bool exchangeEnabled = true, pp = true;
  std::atomic<uint64_t> exchangeSeq{0}, meshSeq{0};
};
static uint64_t now = 10;
static uint64_t ccldNow() { return ++now; }
static CcldLogEvent ccldLogBase(CcldState* s, CcldLogType type, uint64_t id, uint64_t t) {
  CcldLogEvent e{};
  e.magic=0x444c4343u; e.hash=42; e.version=1; e.type=type; e.seq=id;
  e.rank=s->rank; e.nranks=s->nranks; e.nowNs=t;
  return e;
}
static std::vector<CcldLogEvent> records;
static void ccldWrite(CcldState*,const CcldLogEvent& e) { records.push_back(e); }
struct Task { Task* next; size_t bytes; CcldPpEndpoint ep; };
struct Peer { Task* sendQueue; Task* recvQueue; };
struct Stream { Stream* next; };
struct Planner {
  int nTasksP2p, nTasksColl;
  Stream* streams;
  Peer peers[4];
  bool capturingGraph;
};
struct ncclComm { CcldState state; int rank, nRanks; Planner planner; };
static CcldState* ccldState(ncclComm* c) { return c ? &c->state : nullptr; }
static bool ncclCudaGraphValid(bool b) { return b; }
static Task* ncclIntruQueueHead(Task** q) { return *q; }
#define CCLD_EXCHANGE_ENDPOINT(t) ((t)->ep)
#include "ccld_exchange.inc"
#include "ccld_exchange_submit.inc"

int main() {
  assert(ccldExchangeBytes(0,2)==0 && ccldExchangeBytes(UINT64_MAX,2)==UINT64_MAX);
  assert(ccldExchangeBytes(17,0)==UINT64_MAX);
  for (int r=0;r<4;r++) {
    ncclComm c{};
    c.rank=r; c.nRanks=4; c.state.rank=r; c.state.nranks=4;
    auto* s=&c.state;
    auto init = ccldLogBase(s, CcldLogInit, 0, ccldNow());
    std::strcpy(init.algorithm,"rank_v1");
    std::snprintf(init.protocol,16,"%d",r+8);
    std::strcpy(init.datatype,"16");
    ccldWrite(s,init);
    for (int op=1; op<=4; ++op) {
      size_t a[4],b[4];
      for (int peer=0;peer<4;peer++) {
        a[peer]=(r+2*peer)%4;
        b[peer]=(peer+2*r)%4;
      }
      if (op==3 && r==1) std::swap(a[2],a[3]);
      {
        CcldExchangeScope exchange(&c,op==2 || op==3,op==4 ? 0 : 8,a,b,4);
        if (op == 3 || op==4) continue;
        CcldPpEndpoint items[1] = {};
        unsigned used=0;
        for (int peer=0;peer<4;peer++) for(bool send : {true,false}) {
          CcldPpEndpoint ep{};
          assert(ccldExchangeChild(&c,peer,send,ep));
          if (r==peer) { assert(!ep.sequence); continue; }
          if (!ccldMergeExchange(items,used,ep)) { assert(!used); items[used++]=ep; }
        }
        assert(used==1 && items[0].sequence==unsigned(op));
        ccldWrite(s,ccldExchangeFence(s,items[0],2,ccldNow()));
      }
      assert(!ccldExchangeActive);
    }
    Task tx{},rx{};
    tx.bytes=40; rx.bytes=24;
    auto& p=c.planner;
    p.peers[(r+1)%4].sendQueue=&tx;
    p.peers[(r+2)%4].recvQueue=&rx;
    p.nTasksP2p=2;
    size_t n=records.size();
    p.nTasksColl=1; ccldInspectMesh(&c); p.nTasksColl=0;
    tx.next=&rx; ccldInspectMesh(&c); tx.next=nullptr;
    tx.ep.peer=-2; ccldInspectMesh(&c); tx.ep.peer=0;
    p.capturingGraph=true; ccldInspectMesh(&c); p.capturingGraph=false;
    assert(records.size()==n);
    ccldInspectMesh(&c); assert(records.size()==n+1);
    s->exchangeEnabled=false;
    { CcldExchangeScope inactive(&c,false,3,nullptr,nullptr,2); }
    assert(records.size()==n+1);
    ccldWrite(s,ccldLogBase(s,CcldLogEnd,0,ccldNow()));
  }
  assert(std::fwrite(records.data(),sizeof(CcldLogEvent),records.size(),stdout)==records.size());
}
