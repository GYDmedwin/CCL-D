#include <cassert>
#include <iostream>
#include <thread>
#include <vector>
#include "ccld_frame_pool.h"
struct S {
 CcldFrameSlots available;
 std::unique_ptr<uint64_t[]> cells;
 S(unsigned a,unsigned n):available(a,n),cells(new uint64_t[n]()){}
};
int main(){
 CcldFramePool<S,4> p;
 assert(p.publish(std::make_unique<S>(0,8)));
 assert(!p.suspendTail());
 assert(p.publish(std::make_unique<S>(8,131)));
 assert(p.capacity()==139);
 auto busy=p.claim(138);
 assert(busy && busy.slot()==138);
 assert(!p.suspendTail());
 for(unsigned i=0;i<130;i++){
  auto r=p.claim(8+i);assert(r && r.slot()==i+8);
  r.segment->available.retire(r.local);
 }
 busy.segment->available.retire(busy.local);
 auto* last=p.suspendTail();
 assert(last&&p.capacity()==8&&!p.suspendTail()&&p.suspended()==last);
 assert(last->available.claimAny()==131);
 assert(!p.publish(std::make_unique<S>(8,131)));
 p.republish();
 std::atomic<unsigned> count{0};
 std::atomic<bool> go{false};
 std::vector<std::thread> v;
 for(unsigned j=0;j<6;j++)v.emplace_back([&,j]{
  while(!go.load()) {}
  for(unsigned k=0;k<100000;k++){
    auto r=p.claim(17*k+j);
    assert(r && r.slot()<p.capacity());
    auto& x=r.segment->cells[r.local];
    assert(x==0);
    x=k+1;
    if(k%999==0)std::this_thread::yield();
    assert(x==k+1);
    x=0;
    r.segment->available.retire(r.local);
    count++;
  }
 });
 go=true;
 int retired=0;
 for(unsigned i=0;i<60000;i++) if(auto* s=p.suspendTail()){
  s->cells.reset();
  assert(p.capacity()==8);
  s->cells.reset(new uint64_t[131]());
  p.republish();retired++;
 }
 for(auto& w:v)w.join();
 assert(count==600000 && retired && p.suspendTail());
 std::cout<<"PASS claims="<<count.load()<<" physical remaps="<<retired<<" final="<<p.capacity()<<"\n";
}
