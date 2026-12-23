"""Compare the pair planner with the original ordered TX/RX operations."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


def function(source, signature):
    start = source.index(signature)
    return source[start:source.index('\n}', start) + 2] + '\n'


@unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
class PairSemantics(unittest.TestCase):
    def test_mixed_sparse_and_packed(self):
        root = Path(__file__).resolve().parents[2] / 'src/include/ccld_pp'
        header = (root / 'ccld_pp_endpoint.h').read_text()
        pp = (root / 'ccld_pp_submit.inc').read_text()
        exchange = (root / 'ccld_exchange.inc').read_text()
        code = (MOCK + function(header, 'static inline void ccldMarkChild(')
                + function(exchange, 'static bool ccldMergeExchange(')
                + function(pp, 'void ccldPpToPlan(')
                + function(pp, 'void ccldBindPeerWork(')
                + function(pp, 'void ccldAttachPeerWork(') + CHECK)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'plan.cc').write_text(code)
            (d/'other.cc').write_text('#include "ccld_alltoall.h"\n'
                'CcldExchangeScope* currentFromOtherUnit() {return ccldExchangeContext();}\n')
            subprocess.run(['c++','-std=c++17','-O2','-pthread','-I',str(root),
                            'plan.cc','other.cc','-o','plan'], cwd=d, check=True)
            subprocess.run([str(d/'plan')], cwd=d, check=True,timeout=30)


MOCK = r"""
#include <array>
#include <atomic>
#include <algorithm>
#include <cassert>
#include <mutex>
#include <random>
#include <thread>
#include <string>
#include <tuple>
#include <vector>
#include "ccld_alltoall.h"
struct CcldPpEndpoint {
    uint64_t sequence,ordinal,started,count,bytes;
    int peer;
    const char* datatype;
    bool send;
};
struct ncclDevWorkP2p {
    unsigned nSendChannels, nRecvChannels, sendRank, recvRank, ccldPeerLo, ccldPeerHi;
};
struct ncclKernelPlan { unsigned ccldReserved=0; bool persistent=false; };
struct CcldPeerCell { uint64_t content[4]; } cells[8192];
struct Batch {
    CcldPeerCell *host=cells, *device=cells;
    std::array<CcldPpEndpoint,32> endpoints{};
    unsigned count=0, used=0;
    bool quarantine=false;
    std::vector<std::tuple<uint64_t,unsigned,unsigned,unsigned>> peers;
};
struct Book {
    std::mutex mutex;
    std::array<Batch,2> batches{};
    unsigned limit=4096, peerLimit=4096;
    std::atomic<unsigned> trigger{32};
    unsigned occupied=0;
    unsigned acquire(){
      for(unsigned i=0;i<batches.size();++i)
        if (!batches[i].count && !batches[i].quarantine) return i+1;
      return 0;
    }
};
struct Workers { void planRequest(Book&){} }; Workers ccldProcessWorkers(){return {};}
struct State {Book book; Book* pp=&book; std::vector<std::pair<uint64_t,std::string>> drops;};
struct ncclComm {State state;};
State* ccldState(ncclComm* c){return &c->state;}
void ccldPpDrop(State* s,const CcldPpEndpoint& e,const char* why){s->drops.emplace_back(e.sequence,why);}
CcldExchangeScope::CcldExchangeScope(ncclComm* c,bool v,size_t,const size_t*,const size_t*,int,uintptr_t):
  comm(c),previous(ccldExchangeContext()),serial(1),start(123),variable(v){ccldExchangeContext()=this;}
CcldExchangeScope::~CcldExchangeScope(){ccldExchangeContext()=previous;}
CcldExchangeScope* currentFromOtherUnit();
"""
CHECK = r"""
static auto fields(const CcldPpEndpoint& e){
    return std::make_tuple(e.sequence,e.ordinal,e.started,e.count,e.bytes,e.peer,e.datatype,e.send);
}
int main(){
    std::mt19937 rng(43271);
    for(unsigned round=0;round<256;++round){
        ncclComm a,b;
        CcldExchangeScope root(&a,round%2,0,nullptr,nullptr,0);
        assert(currentFromOtherUnit()==&root);
        { CcldExchangeScope nested(&b,true,0,nullptr,nullptr,0);
          assert(currentFromOtherUnit()==&nested); }
        assert(currentFromOtherUnit()==&root);
        if (!round) std::thread([]{assert(!currentFromOtherUnit());}).join();
        ncclKernelPlan plan,fast;
        plan.persistent=fast.persistent=round%11==3;
        for(auto* s:{&a.state,&b.state}){
            if(round%9==0)for (auto& batch:s->book.batches) batch.host=nullptr;
            if(round%7==0)s->book.limit=100;
            s->book.batches[0].quarantine=round%5==0;
            s->book.batches[1].quarantine=round%13==0;
        }
        for(unsigned i=0;i<96;++i){
            CcldPpEndpoint tx{},rx{};
            auto make=[&](CcldPpEndpoint& e,unsigned peer,bool send)->CcldPpEndpoint* {
                auto flag=round%4==0?5:rng()%9;
                root.serial=(round%4==0?1:1+rng()%5);
                if(!flag)return nullptr;
                if(flag==1){e.peer=-2;return &e;}
                if(flag==2){e={1ull<<63,i,321,8,32,int(peer),"float",send};return &e;}
                ccldMarkChild(root,peer,send,e);
                assert(e.peer==-1 && e.started==root.start && e.ordinal==peer/32*32);
                assert(e.sequence==root.serial && e.bytes==(1ull<<(peer%32*2+!send)));
                assert(e.send==root.variable);
                return &e;
            };
            ncclDevWorkP2p x{unsigned(rng()%5),unsigned(rng()%5),i%96,unsigned(rng()%96),0,0};
            auto y=x;
            const auto* u=make(tx,x.sendRank,true);
            const auto* v=make(rx,x.recvRank,false);
            if(u)ccldPpToPlan(&a,&plan,*u);
            if(v)ccldPpToPlan(&a,&plan,*v);
            if ((u && u->peer==-1)||(v && v->peer==-1))ccldBindPeerWork(&a,&plan,&x,u,v);
            ccldAttachPeerWork(&b,&fast,&y,u,v);
            assert(plan.ccldReserved==fast.ccldReserved && a.state.drops==b.state.drops);
            assert(x.ccldPeerLo==y.ccldPeerLo && x.ccldPeerHi==y.ccldPeerHi);
            for(unsigned q=0;q<2;++q){
                auto& l=a.state.book.batches[q];auto& r=b.state.book.batches[q];
                assert(l.count==r.count && l.used==r.used && l.peers==r.peers);
                for(unsigned j=0;j<l.count;++j)assert(fields(l.endpoints[j])==fields(r.endpoints[j]));
            }
        }
    }
}
"""
