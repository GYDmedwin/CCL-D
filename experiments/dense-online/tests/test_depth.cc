#include "ccld_witness.hpp"
#include <cassert>
using namespace ccld21;
int main(){
 Policy p; p.init(0,0,150,true,1000);
 Watch a,b;
 a.key.bytes=b.key.bytes=41955328ull*4;
 b.key.depth=1;
 for(int i=0;i<12;++i){p.learn(a,ms,ms+74*ms);p.learn(b,ms,ms+136*ms);}
 assert(!p.due(a,2*ms,ms,ms,false,8*ms,false));
 assert(!p.due(b,2*ms,ms,ms,false,8*ms,false));
 assert(a.overdue==111*ms && b.overdue==204*ms);
 assert(p.due(a,114*ms,ms,ms,false,8*ms,false));
 assert(p.due(b,114*ms,ms,ms,false,8*ms,false));
 assert(a.sent && !b.sent && b.seeds==1);
 for(int i=0;i<10;++i){
   Watch c;
   c.key.op=unsigned(i+1);
   p.learn(c,ms,ms+1000*ms);
 }
 assert(p.lookup(a.key) && p.evictions==0 && p.capacity==16);
 for(int i=0;i<540;++i)p.learn(a,ms,ms+74*ms);
 assert(p.capacity==8 && p.shrinks && p.lookup(a.key));
 assert(b.overdue==204*ms && p.due(b,206*ms,ms,114*ms,false,8*ms,false));
 Watch cold;
 assert(!p.due(cold,2*ms,ms,ms,false,8*ms,false) && p.fallback==1 && cold.overdue<=500*ms);
 printf("depth separation, expiry and eviction passed. Policy %zu B, Watch %zu B\n",sizeof(Policy),sizeof(Watch));
}
