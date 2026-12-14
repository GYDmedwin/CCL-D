#include "handoff/tracker.hpp"
#include "ccld_witness.hpp"
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>
#include <atomic>
#include <mutex>
#include <unordered_set>
using namespace handoff;
int main(){
 setenv("CCLD_SHADOW_PROCESS_LIMIT","48",1);
 ShadowPool pool;
 assert(pool.cap==48);
 std::atomic<Handle> id{0};std::atomic<int> pin{0},done{0};
 std::mutex gate;
 std::unordered_set<Handle> borrowed;
 auto create=[&](Scope){return ++id;};
 auto record=[&](Handle h){
    std::lock_guard<std::mutex> lk(gate);
    bool unique=borrowed.insert(h).second;assert(unique);return true;
 };
 auto reclaim=[&](Scope,Handle h){
    std::lock_guard<std::mutex> lk(gate);
    assert(!borrowed.count(h));return true;
 };
 std::vector<std::thread> v;
 for(int i=0;i<8;++i)v.emplace_back([&,i]{
    Scope s{Handle(1+i%2),i%2};
    for(int j=0;j<4096;++j){
       auto t=pool.anchor(s,create,record,reclaim);assert(t);
       auto key=t.handle();auto copy=t;t.release();
       if(!j){++pin;while(pin<8)std::this_thread::yield();}
       if(!(j%41))std::this_thread::yield();
       assert(copy.handle()==key && pool.allocated<=pool.cap);
       {std::lock_guard<std::mutex>lk(gate);assert(borrowed.erase(key)==1);}
       copy.release();++done;
    }
 });
 for(auto& t:v)t.join();assert(done==32768&&borrowed.empty()&&pool.full==0);
 Scope s{1,0};
 ShadowPool small(1);
 assert(!small.anchor(s,[](Scope){return Handle(0);},record,reclaim));
 assert(!small.allocated && small.failed);
 assert(!small.anchor(s,create,[](Handle){return false;},reclaim));
 auto l=small.anchor(s,create,record,reclaim);assert(l);
 assert(!small.anchor(s,create,record,reclaim));assert(l.handle()!=0);
 l.release();
 setenv("CCLD_CLASS_LIMIT","8",1);
 ccld21::Policy t;
 for(unsigned i=1;i<=9;++i){ccld21::Watch w;w.key.op=i;t.observe(w,1,1);}
 assert(t.evictions==1&&t.capacity==8);
 ccld21::Watch w;w.key.op=9;assert(t.lookup(w.key)->samples==1);
 puts("PASS 32768 concurrent leases, process cap, creation/record failure recovery and class eviction");
}
