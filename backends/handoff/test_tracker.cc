#include "tracker.hpp"
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
using namespace handoff;
int main() {
  auto* state=new Tracker;
  auto& t=*state;
  const Scope a{0xcafe,0}, b{0xcabb,0}, gpu1{0xabc,1};
  auto ok=[] { return 0; };
  auto answer=[](Scope sc, Handle e) { assert(sc.context==0xcafe && sc.device==0 && e==8); return State::pending; };
  auto call=[&](uint64_t op,uint64_t gen=0){return t.query(44,op,gen,answer);};
  t.stream_created(30,a); t.stream_created(40,a);
  t.event_created(8,a);
  t.record(8,30,true,ok); t.wait(40,8,true,ok); t.enter(44,1,0,0,40);
  assert(t.queries==0 && t.native_queries==0);
  auto first=call(1);
  assert(first.state==State::pending && first.generation>0);
  assert(call(1,first.generation).state==State::pending);
  assert(call(1,first.generation+1).state==State::stale);
  t.enter(44,2,0,0,40);
  assert(call(2).state==State::unbound);
  t.record(8,30,true,ok);
  assert(call(1).state==State::stale);
  t.wait(40,8,true,ok); t.wait(40,8,true,ok); t.enter(44,3,0,0,40);
  assert(call(3).state==State::ambiguous);
  t.wait(40,8,true,ok);
  std::thread other([&]{t.enter(44,4,0,0,40);}); other.join();
  assert(call(4).state==State::unbound);
  t.wait(40,8,true,ok); t.enter(44,5,0,0,40,false);
  t.enter(44,6,0,0,40);
  assert(call(5).state==State::unbound && call(6).state==State::unbound);
  t.stream_created(52,b); t.wait(52,8,true,ok); t.enter(44,7,0,0,52);
  assert(call(7).state==State::unbound);
  t.stream_created(53,gpu1); t.wait(53,8,true,ok); t.enter(44,8,0,1,53);
  assert(call(8).state==State::unbound);
  t.wait(40,8,true,ok); t.enter(44,9,0,0,40); auto g=call(9).generation;
  t.destroy(8,ok);
  assert(call(9,g).state==State::destroyed);
  t.event_created(8,a); t.record(8,30,true,ok);
  assert(call(9,g).state==State::stale);
  t.wait(40,8,true,ok); t.enter(44,10,0,0,40); t.discard(44,10);
  assert(call(10).state==State::unsupported);
  t.record(8,40,true,ok); // completion recorded on an already-known collective stream
  t.wait(30,8,true,ok); t.enter(44,11,0,0,30);
  assert(call(11).state==State::unbound);
  t.record(8,0,true,ok); t.wait(40,8,true,ok); t.enter(44,12,0,0,40);
  // Prove that neither re-record nor destroy may touch the handle during a native query.
  for (bool erase: {false,true}) {
    int op=13+erase;
    t.event_created(8,a); t.record(8,0,true,ok); t.wait(40,8,true,ok); t.enter(44,op,0,0,40);
    std::mutex m; std::condition_variable cv;
    bool entered=false,started=false,release=false;
    std::atomic<bool> unsafe{false};
    std::thread q([&] {
      auto response=t.query(44,op,0,[&](Scope,Handle) {
        std::unique_lock<std::mutex> lk(m); entered=true; cv.notify_all(); cv.wait(lk,[&]{return release;});
        assert(!unsafe); return State::ready;
      });
      assert(response.state==State::ready);
    });
    { std::unique_lock<std::mutex> lk(m); cv.wait(lk,[&]{return entered;}); }
    std::thread writer([&] {
      { std::lock_guard<std::mutex> lk(m); started=true; cv.notify_all(); }
      auto native=[&]{unsafe=true;return 0;};
      if (erase) t.destroy(8,native); else t.record(8,0,true,native);
    });
    { std::unique_lock<std::mutex> lk(m); cv.wait(lk,[&]{return started;}); }
    std::this_thread::sleep_for(std::chrono::milliseconds(5)); assert(!unsafe);
    { std::lock_guard<std::mutex> lk(m); release=true; cv.notify_all(); }
    writer.join(); q.join(); assert(unsafe);
    assert(call(op).state==(erase ? State::destroyed : State::stale));
  }
  t.event_created(8,a); t.stream_created(57,a);
  t.record(8,57,true,ok); t.wait(40,8,true,ok); t.enter(44,20,0,0,40);
  t.enter(90,1,0,0,57); // only subsequently learned that the recorded producer is a collective stream
  assert(call(20).state==State::unsupported);
  t.disable_queries();
  assert(call(20).state==State::unsupported);
  {
    Tracker lazy;
    int reads=0;
    auto current=[&]{++reads; return a;};
    lazy.stream_created(40,a); lazy.stream_created(42,a); lazy.event_created(8,{});
    for (int i=0;i<10;++i) lazy.record_deferred(8,0,true,ok,current);
    assert(reads==0);
    lazy.wait(40,8,true,ok); lazy.enter(44,1,0,0,40);
    assert(lazy.query(44,1,0,answer).state==State::unbound);
    lazy.record_deferred(8,0,true,ok,current);
    lazy.wait(40,8,true,ok); lazy.enter(44,2,0,0,40);
    assert(lazy.query(44,2,0,answer).state==State::pending && reads==1);
    lazy.record_deferred(8,0,true,ok,current);
    assert(lazy.query(44,2,0,answer).state==State::stale && reads==1);
    lazy.destroy(8,ok); lazy.event_created(8,{});
    lazy.record_deferred(8,0,true,ok,[&]{++reads;return gpu1;});
    assert(reads==1); // A recycled raw handle cannot inherit interest or device.
    lazy.stream_created(60,gpu1); lazy.stream_created(62,gpu1);
    lazy.record_deferred(8,60,true,ok,current); // success with explicit device-1 stream
    lazy.wait(40,8,true,ok); lazy.enter(44,3,0,0,40);
    assert(lazy.query(44,3,0,answer).state==State::unbound);
    lazy.wait(62,8,true,ok); lazy.enter(46,1,0,1,62);
    assert(lazy.query(46,1,0,[&](Scope sc,Handle){assert(sc==gpu1);return State::ready;}).state==State::ready);
    assert(reads==1);
  }
  {
    Tracker diag;
    Handle old=8, alias=9;
    diag.event_created(old,a); diag.stream_created(40,a); diag.record(old,0,true,ok);
    for (int i=0;i<16;++i) {
      while (hash(old)%256!=hash(alias)%256) ++alias;
      diag.event_created(alias,a);
      if (i<15) ++alias;
    }
    assert(diag.event_capacity_rejections==1 && diag.event_live_evictions==0);
    diag.wait(40,alias,true,ok); diag.enter(44,3,0,0,40);
    assert(diag.reasons[static_cast<unsigned>(Why::event_capacity)]==1);
    diag.wait(40,old,true,ok); diag.enter(44,1,0,0,40);
    assert(diag.query(44,1,0,answer).state==State::pending);
    diag.enter(44,2,0,0,40); assert(diag.reasons[static_cast<unsigned>(Why::no_wait)]==1);
    unsigned sum=0; for (auto& v: diag.reasons) sum+=v.load();
    assert(sum==diag.enters);
  }
  delete state;
  puts("PASS: known scope, generations, concurrent destroy/re-record, wrong/reused streams, failed and grouped submissions, known communication producer exclusion");
}
