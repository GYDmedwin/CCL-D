#include "handoff/tracker.hpp"
#include <cassert>
#include <cstdio>
using namespace handoff;
int main(){
 Scope sc{1,0},other{2,1}; ShadowPool p(96);
 Handle id=0;auto create=[&](Scope){return ++id;};auto record=[](Handle){return true;};
 unsigned retired=0;auto reclaim=[&](Scope s,Handle){assert(s==sc);++retired;return true;};
 ShadowLease held[96];
 for(auto& l:held){l=p.anchor(sc,create,record,reclaim);assert(l);}
 assert(!p.anchor(other,create,record,reclaim) && p.allocated==96);
 auto pin=held[95];auto key=pin.handle();
 for(auto& l:held) l.release();
 for(int i=0;i<800;++i)assert(p.anchor(sc,create,record,reclaim));
 assert(pin.handle()==key && retired==0);
 pin.release();
 for(int i=0;i<2000;++i)assert(p.anchor(sc,create,record,reclaim));
 assert(p.allocated==16 && retired==80 && p.trimmed==80);
 assert(p.anchor(other,create,record,reclaim));
 for(unsigned i=0;i<79;++i){held[i]=p.anchor(sc,create,record,reclaim);assert(held[i]);}
 assert(p.grow && p.prewarm && p.peak==96);
 printf("PASS pinned tail, multi-device budget, shrink and regrowth\n");
}
