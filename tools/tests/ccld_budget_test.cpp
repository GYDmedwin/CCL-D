#include "ccld_budget.h"
#include <cassert>
#include <thread>
#include <vector>
#include <iostream>
int main(){
 CcldProcessBudget b(1024);
 CcldBudgetCharge a,c;
 assert(a.claim(b,640)&&c.claim(b,384));
 CcldBudgetCharge extra;
 assert(!extra.claim(b,1) && b.inUse()==1024);
 assert(c.size()==384 && !b.fits(1));
 auto debt=c.detach();
 assert(!extra.claim(b,1) && debt==384);
 assert(!b.fits(debt));
 b.release(debt);
 assert(b.fits(debt) && !b.fits(debt+1));
 assert(extra.claim(b,1));
 assert(!c.claim(b,UINT64_MAX) && b.inUse()==641);
 { CcldBudgetCharge newOwner(std::move(a));assert(b.inUse()==641); }
 assert(b.inUse()==1);extra.clear();
 assert(b.inUse()==0&&b.peak()==1024&&b.denials()==3);
 std::atomic<unsigned> ready{0},entered{0};
 std::vector<std::thread> workers;
 for(unsigned i=0;i<16;i++) workers.emplace_back([&]{
  CcldBudgetCharge slot;
  if(slot.claim(b,256))++entered;
  ++ready;
  while(ready<16)std::this_thread::yield();
  slot.clear();
  for(int j=0;j<20000;j++){
   CcldBudgetCharge q;
   if(q.claim(b,64+(j%8)*64)){ assert(b.inUse()<=1024);if(j%32==0)std::this_thread::yield(); }
  }
 });
 for(auto& t:workers)t.join();
 assert(entered==4 && b.inUse()==0 && b.peak()==1024);
 std::cout<<"PASS 16 domains, 320000 claims, peak "<<b.peak()<<", deferred refunds, denied "<<b.denials()<<", final "<<b.inUse()<<"\n";
}
