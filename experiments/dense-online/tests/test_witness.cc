#include "ccld_witness.hpp"
#include <cassert>
using namespace ccld21;
int main(){
  for(auto proof:{75,150})for(int backup:{0,8,250,5000})for(int cost:{4,8,16,32}){
    Policy p;p.init(0,backup,proof,true,1000);
    Watch hist;
    for(int i=0;i<32;++i) p.learn(hist,ms,251*ms);
    assert(p.typical==250*ms && p.longestTypical==250*ms);
    Watch x; auto last=ms;
    for(uint64_t t=ms;t<=251*ms;t+=ms)
      if(p.due(x,t,ms,last,false,cost*ms,false))last=t;
    assert(!x.sent && p.opened==0);
    if(!backup)assert(x.seeds==2 && p.emitted[background]==0);
    for(uint64_t t=252*ms;t<=4001*ms;t+=ms){
      if(p.due(x,t,ms,last,false,cost*ms,false))last=t;
      if(t>=510*ms)assert(x.sent>=1 && t-last<=proof*ms/2);
    }
    assert(x.sent==3 && p.opened==1);
    for(int i=0;i<64;++i)p.learn(hist,ms,5001*ms);
    assert(p.typical==500*ms && p.longestTypical==500*ms);
    x=Watch{};last=ms;
    for(uint64_t t=ms;t<=501*ms;t+=ms)
      if(p.due(x,t,ms,last,true,cost*ms,false))last=t;
    assert(x.sent && p.emitted[long_active]>0);
    assert(!p.due(x,last-1,ms,last,false,cost*ms,false));
    assert(p.due(x,last,ms,last,false,cost*ms,true));
    Policy local;local.init(0,backup,proof,false,1000);
    for(int i=0;i<32;++i)local.learn(hist,ms,2001*ms);
    x=Watch{};last=ms;
    for(uint64_t t=ms;t<=151*ms;t+=ms)
      if(local.due(x,t,ms,last,false,cost*ms,false))last=t;
    assert(x.sent==3 && local.maxFirst<=19*ms);
    for(int i=0;i<32;++i)p.learn(hist,ms,2*ms);
    assert(p.typical==ms && p.longestTypical==ms);
  }
  puts("adaptive witness and deadline tests passed");
}
