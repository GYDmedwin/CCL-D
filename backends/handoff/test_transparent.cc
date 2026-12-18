#include "tracker.hpp"
#include <cassert>
#include <future>
#include <iostream>

using namespace handoff;
static constexpr Scope device{0,0,true};
static const auto ok=[] { return 0; };

static void retained_generations() {
  Tracker tracker(true,false);
  tracker.stream_created(11,device);
  tracker.stream_created(12,device);
  Handle handle=1000;
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[&](Scope){ return ++handle; },[](Handle){ return true; });
  };
  auto record=[&](bool in_collective) {
    tracker.record_deferred(21,11,true,ok,[]{return device;},anchor,in_collective);
  };
  // The first record can be visible even when creation was private to PyTorch.
  record(true);
  tracker.wait(12,21,true,ok);
  tracker.enter(1,1,0,0,12);
  const auto first=tracker.query(1,1,0,[](Scope,Handle h) {
    assert(h==1001);
    return State::pending;
  });
  assert(first.state==State::pending && first.generation);
  // The first enter learns the bridge for later unarmed calls.
  record(false);
  tracker.wait(12,21,true,ok);
  tracker.enter(1,2,0,0,12);
  tracker.destroy(21,ok);
  auto probe_first=[](Scope,Handle h) { assert(h==1001); return State::pending; };
  assert(tracker.query(1,1,first.generation,probe_first).state==State::pending);
  assert(tracker.query(1,1,first.generation+1,probe_first).state==State::stale);
  const auto second=tracker.query(1,2,0,[](Scope,Handle h) {
    assert(h==1002);
    return State::ready;
  });
  assert(second.state==State::ready && second.generation!=first.generation);
  tracker.complete(1,1);
  assert(tracker.query(1,1,first.generation,[](Scope,Handle) {
    assert(false);
    return State::unknown;
  }).state==State::ready);
  tracker.event_created(22,device);
  tracker.record_deferred(22,11,true,ok,[]{return device;},anchor,false);
  assert(tracker.shadow_recorded==2 && tracker.shadow_unavailable==0);
}

static void bounded_pool() {
  ShadowPool pool(32);
  std::array<ShadowLease,32> held;
  Handle next=0;
  auto create=[&](Scope) { return ++next; };
  auto record=[](Handle) { return true; };
  for (auto& lease:held) {
    lease=pool.anchor(device,create,record);
    assert(lease);
  }
  assert(!pool.anchor(device,create,record));
  ShadowLease copy=held[0];
  held[0].release();
  assert(!pool.anchor(device,create,record));
  const auto first=copy.handle();
  copy.release();
  auto reused=pool.anchor(device,create,record);
  assert(reused && reused.handle()==first && next==32);
}

static void observed_waits() {
  Tracker tracker(false,true);
  for (Handle stream:{11,12,13,14}) tracker.stream_created(stream,device);
  for (Handle event:{21,22,23,24,25}) tracker.event_created(event,device);
  WaitEdge edges[4];
  tracker.enter(1,1,0,0,11);
  tracker.record_deferred(21,11,true,ok,[]{return device;});
  tracker.wait(12,21,true,ok);
  tracker.enter(2,1,1,0,12);
  assert(tracker.drain(edges,4)==1);
  assert(edges[0].producer.comm==1 && edges[0].consumer.comm==2 && !edges[0].host);
  tracker.enter(2,2,1,0,12); // Shared membership cannot supply a dependency.
  assert(tracker.drain(edges,4)==0);

  tracker.wait(0,21,true,ok);
  tracker.record_deferred(22,0,true,ok,[]{return device;},NoAnchor{},true);
  tracker.wait(12,22,true,ok);
  tracker.enter(2,3,1,0,12);
  assert(tracker.drain(edges,4)==1 && edges[0].producer.op==1);

  tracker.enter(3,1,0,0,13);
  tracker.record_deferred(23,13,true,ok,[]{return device;});
  tracker.wait(12,21,true,ok);
  tracker.wait(12,23,true,ok);
  tracker.enter(2,4,1,0,12);
  assert(tracker.drain(edges,4)==0); // Two different sources are not merged.

  const auto source=tracker.event_source(21);
  tracker.complete(1,1);
  tracker.host_synchronized(source,monotonic_ns());
  assert(tracker.drain(edges,4)==0); // The future consumer is still unknown.
  tracker.enter(4,1,0,0,14);
  assert(tracker.drain(edges,4)==1 && edges[0].host && edges[0].consumer.comm==4);

  tracker.wait(12,21,true,ok);
  tracker.enter(2,5,1,0,12);
  assert(tracker.drain(edges,4)==0); // Waiting on an already complete source is not an active edge.
}

static void blocking_edge_relay() {
  Tracker tracker(false,true);
  tracker.stream_created(11,device);
  tracker.stream_created(12,device);
  tracker.event_created(21,device);
  tracker.enter(1,1,0,0,11);
  tracker.record_deferred(21,11,true,ok,[]{return device;});
  auto receive=[&] {
    WaitEdge edge{};
    auto count=tracker.wait_for_edges(&edge,1);
    return std::make_pair(count,edge);
  };
  const auto timeout=std::chrono::milliseconds(20);
  auto delivery=std::async(std::launch::async,receive);
  assert(delivery.wait_for(timeout)==std::future_status::timeout);
  assert(tracker.wait_relay_batches==0);
  tracker.wait(12,21,true,ok);
  tracker.enter(2,2,0,0,12);
  auto [count,edge]=delivery.get();
  assert(count==1 && edge.producer.comm==1 && edge.consumer.op==2);
  assert(tracker.wait_relay_batches==1);
  auto closure=std::async(std::launch::async,receive);
  assert(closure.wait_for(timeout)==std::future_status::timeout);
  tracker.close_edge_relay();
  assert(closure.get().first==0 && tracker.wait_relay_batches==1);
}

static void mixed_input_boundary() {
  Tracker tracker(true,false,true);
  tracker.stream_created(12,device);
  tracker.stream_created(13,device);
  tracker.event_created(21,device);
  tracker.enter(1,1,0,0,0);
  Handle next=1000;
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[&](Scope){ return ++next; },[](Handle){ return true; });
  };
  auto record=[&](uint64_t token) {
    tracker.record_deferred(21,0,true,ok,[]{return device;},anchor,true,token);
  };
  auto first=[](Scope,Handle h) { assert(h==1001); return State::pending; };
  record(41);
  tracker.wait(12,21,true,ok,41);
  tracker.enter(2,1,0,0,12,true,41);
  assert(tracker.query(2,1,0,first).state==State::unbound);
  auto result=tracker.query(2,1,0,first,true);
  assert(result.state==State::pending && result.generation);
  tracker.complete(2,1);
  assert(tracker.query(2,1,result.generation,first,true).state==State::ready);
  assert(tracker.query(2,1,result.generation,first).state==State::unbound);
  record(42);
  tracker.wait(12,21,true,ok,43);
  tracker.enter(2,2,0,0,12,true,43);
  assert(tracker.query(2,2,0,first,true).state==State::unbound);
  tracker.wait(12,21,true,ok,42);
  tracker.enter(2,3,0,0,12,true,44);
  assert(tracker.query(2,3,0,first,true).state==State::unbound);
  tracker.enter(3,1,0,0,13);
  tracker.record_deferred(21,13,true,ok,[]{return device;},anchor,true,45);
  tracker.wait(13,21,true,ok,45);
  tracker.enter(3,2,0,0,13,true,45);
  assert(tracker.query(3,2,0,first,true).state==State::unbound);
  assert(tracker.mixed_shadow_bound==1 && tracker.mixed_shadow_queries==1 && tracker.mixed_shadow_latches==1);
}

static void observed_dp_collision() {
  constexpr uint64_t dp=0x00e18041ca3be4f9, tp=0x1cf9b4b32efa70a4;
  assert(hash(dp ^ hash(11))%8192 == hash(tp ^ hash(896))%8192);
  Tracker tracker(true,false,true);
  tracker.stream_created(12,device);
  tracker.enter(1,1,0,0,0);
  tracker.record_deferred(21,0,true,ok,[]{return device;},[&](Scope sc) {
    return tracker.anchor(sc,[](Scope){return 1001;},[](Handle){return true;});
  },true,51);
  tracker.wait(12,21,true,ok,51);
  tracker.enter(dp,11,1,0,12,true,51);
  tracker.enter(tp,896,2,0,0);
  assert(tracker.mixed_collision_relocations==1 && tracker.mixed_collision_retirements==0);
  auto pending=[](Scope,Handle handle) { assert(handle==1001); return State::pending; };
  assert(tracker.query(dp,11,0,pending,true).state==State::pending);
  tracker.complete(dp,11);
  assert(tracker.query(dp,11,0,pending,true).state==State::ready);
  assert(tracker.query(dp,11,0,pending).state==State::unbound);
  tracker.discard(dp,11);
  assert(tracker.query(dp,11,0,pending,true).state==State::unsupported);
}

static void shadow_permission_is_separate_from_wait_identity() {
  Tracker tracker(true,true,true);
  for (Handle stream:{11,12,13,14,15,16}) tracker.stream_created(stream,device);
  Handle next=1000;
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[&](Scope){ return ++next; },[](Handle){ return true; });
  };
  auto pending=[](Scope,Handle handle) { assert(handle>=1001); return State::pending; };
  auto should_not_probe=[](Scope,Handle) { assert(false); return State::unknown; };
  auto record=[&](Handle event,Handle producer,uint64_t token,bool shadow_allowed) {
    tracker.record_deferred(event,producer,true,ok,[]{return device;},anchor,true,token,shadow_allowed);
  };
  record(21,11,61,true);
  tracker.wait(12,21,true,ok,61);
  tracker.enter(1,1,0,0,12,true,61);
  assert(tracker.query(1,1,0,pending,true).state==State::pending);
  assert(tracker.shadow_recorded==1);

  // Reusing a learned bridge under a capture-only scope still records the
  // original event. Its previously learned status cannot arm a new shadow.
  record(21,11,62,false);
  tracker.wait(12,21,true,ok,62);
  tracker.enter(1,2,0,0,12,true,62);
  assert(tracker.query(1,2,0,should_not_probe,true).state==State::unbound);
  assert(tracker.shadow_recorded==1);
  tracker.record(21,11,true,ok,anchor,false,false);
  tracker.wait(12,21,true,ok);
  tracker.enter(1,3,0,0,12);
  assert(tracker.query(1,3,0,should_not_probe,true).state==State::unbound);
  assert(tracker.shadow_recorded==1);

  tracker.enter(2,1,0,0,13);
  record(22,13,63,false);
  tracker.wait(14,22,true,ok,63);
  tracker.enter(3,1,0,0,14,true,63);
  assert(tracker.query(3,1,0,should_not_probe,true).state==State::unbound);
  assert(tracker.shadow_recorded==1);
  WaitEdge edges[2];
  assert(tracker.drain(edges,2)==1 && edges[0].producer.comm==2 && edges[0].consumer.comm==3 && !edges[0].host);

  tracker.host_synchronized(tracker.event_source(22),monotonic_ns());
  tracker.enter(4,1,0,0,15,true,64);
  assert(tracker.drain(edges,2)==1 && edges[0].producer.comm==2 && edges[0].consumer.comm==4 && edges[0].host);

  record(22,13,65,true);
  tracker.wait(16,22,true,ok,65);
  tracker.enter(5,1,0,0,16,true,65);
  assert(tracker.query(5,1,0,pending,true).state==State::pending);
  assert(tracker.shadow_recorded==2 && tracker.mixed_shadow_bound==1);
  assert(tracker.ordinary_shadow_recorded==1 && tracker.mixed_shadow_recorded==1);
}

static void adaptive_recording_does_not_recover_overwritten_generations() {
  Tracker tracker(true,true,true);
  for (Handle stream:{11,12,13,14}) tracker.stream_created(stream,device);
  Handle next=2000;
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[&](Scope){ return ++next; },[](Handle){ return true; });
  };
  auto should_not_probe=[](Scope,Handle) { assert(false); return State::unknown; };
  auto submit=[&](uint64_t comm,uint64_t op,Handle event,Handle source,Handle consumer,bool arm_shadow) {
    const uint64_t token=1000+10*comm+op;
    tracker.record_deferred(event,source,true,ok,[]{ return device; },anchor,true,token,arm_shadow);
    tracker.wait(consumer,event,true,ok,token);
    tracker.enter(comm,op,0,0,consumer,true,token);
  };

  // A native completion can lag a serial caller's Work.wait() indefinitely.
  // Pending prior native entries do not override the caller's capture-only scope.
  uint64_t prior_generation=0;
  for (uint64_t op=1;op<=3;++op) {
    submit(6,op,21,11,12,false);
    assert(tracker.query(6,op,0,should_not_probe,true).state==State::unbound);
    const auto original=tracker.query(6,op,0,[](Scope,Handle handle) {
      assert(handle==21);
      return State::pending;
    });
    assert(original.state==State::pending && original.generation);
    prior_generation=original.generation;
  }
  assert(tracker.shadow_recorded==0);

  // An explicitly armed second submit retains the newly recorded generation.
  // It cannot turn the preceding unarmed operation into a retained operation.
  submit(6,4,21,11,12,true);
  assert(tracker.query(6,3,prior_generation,should_not_probe).state==State::stale);
  assert(tracker.query(6,3,prior_generation,should_not_probe,true).state==State::unbound);
  const auto retained=tracker.query(6,4,0,[](Scope,Handle handle) {
    assert(handle==2001);
    return State::pending;
  },true);
  assert(retained.state==State::pending && retained.generation!=prior_generation);
  submit(6,5,21,11,12,false);
  assert(tracker.query(6,4,retained.generation,[](Scope,Handle handle) {
    assert(handle==2001);
    return State::pending;
  },true).state==State::pending);
  tracker.complete(6,3);
  assert(tracker.query(6,3,prior_generation,should_not_probe).state==State::stale);
  tracker.complete(6,4);
  assert(tracker.query(6,4,retained.generation,should_not_probe,true).state==State::ready);
  assert(tracker.query(6,4,retained.generation+1,should_not_probe,true).state==State::stale);
  assert(tracker.shadow_recorded==1);

  // The same policy applies to an input stream that also runs communication.
  tracker.enter(7,1,0,0,13);
  submit(8,1,22,13,14,false);
  assert(tracker.query(8,1,0,should_not_probe,true).state==State::unbound);
  submit(8,2,22,13,14,true);
  assert(tracker.query(8,1,0,should_not_probe,true).state==State::unbound);
  assert(tracker.query(8,2,0,[](Scope,Handle handle) {
    assert(handle>=2001);
    return State::pending;
  },true).state==State::pending);
  assert(tracker.shadow_recorded==2 && tracker.mixed_shadow_bound==1);
}

static void ordinary_shadow_collision(bool complete_first) {
  // Same-communicator collision observed on all 16 ranks in Env 3.
  constexpr uint64_t comm=0x8ac195c04bb8a75a;
  constexpr uint64_t first_op=88, second_op=94;
  assert(hash(comm ^ hash(first_op))%8192==5754 && hash(comm ^ hash(second_op))%8192==5754);
  Tracker tracker(true,true,true);
  tracker.stream_created(11,device);
  tracker.stream_created(12,device);
  Handle next=1000;
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[&](Scope){ return ++next; },[](Handle){ return true; });
  };
  auto sample=[](Scope,Handle handle) { assert(handle==1001); return State::pending; };
  auto should_not_probe=[](Scope,Handle) { assert(false); return State::unknown; };
  auto submit=[&](uint64_t op) {
    tracker.record_deferred(21,11,true,ok,[]{ return device; },anchor,true,op);
    tracker.wait(12,21,true,ok,op);
    tracker.enter(comm,op,1,0,12,true,op);
  };
  submit(first_op);
  const auto initial=tracker.query(comm,first_op,0,sample,true);
  assert(initial.state==State::pending && initial.generation && tracker.mixed_shadow_bound==0);
  if (complete_first) tracker.complete(comm,first_op);
  submit(second_op);
  assert(tracker.ordinary_collision_relocations==1 && tracker.ordinary_collision_retirements==0);
  assert(tracker.mixed_collision_relocations==0);
  assert(tracker.query(comm,first_op,initial.generation,should_not_probe).state==State::unbound);
  if (!complete_first) {
    assert(tracker.query(comm,first_op,initial.generation,sample,true).state==State::pending);
    tracker.complete(comm,first_op);
  }
  assert(tracker.query(comm,first_op,initial.generation,should_not_probe,true).state==State::ready);
  assert(tracker.query(comm,first_op,initial.generation+1,should_not_probe,true).state==State::stale);
  tracker.complete(comm,second_op);
  const auto second=tracker.query(comm,second_op,0,should_not_probe,true);
  assert(second.state==State::ready && second.generation!=initial.generation);
  tracker.discard(comm,first_op);
  assert(tracker.query(comm,first_op,0,should_not_probe,true).state==State::unsupported);
}

static void collective_history(bool retain, bool late, bool implicit) {
  Tracker tracker(false,true,false,retain);
  for (Handle stream:{11,12,13}) tracker.stream_created(stream,device);
  tracker.event_created(21,device);
  tracker.event_created(22,device);
  tracker.enter(1,1,0,0,11);
  tracker.record_deferred(21,11,true,ok,[]{return device;});
  if (late) tracker.complete(1,1);
  if (implicit) tracker.work_waited({1,1,0},0,device,monotonic_ns(),false);
  else tracker.wait(13,21,true,ok);
  if (!late) tracker.complete(1,1);
  tracker.record_deferred(22,implicit ? 0 : 13,true,ok,[]{return device;},NoAnchor{},true);
  tracker.wait(12,22,true,ok);
  tracker.enter(2,9,1,0,12);
  WaitEdge edges[2];
  auto n=tracker.drain(edges,2);
  assert(n==unsigned(retain && !late));
  if (n) assert(edges[0].producer.op==1 && edges[0].consumer.op==9 && !edges[0].host);
  tracker.enter(2,10,1,0,12);
  assert(tracker.drain(edges,2)==0);
}

static void mixed_wait_receipt(int mode) {
  Tracker tracker(true,true,true,true);
  tracker.stream_created(11,device);
  tracker.stream_created(12,device);
  tracker.event_created(21,device);
  tracker.enter(3,1,0,0,0);
  tracker.enter(1,2,0,0,11);
  tracker.enter(1,3,0,0,11);
  uint64_t receipt[5]{};
  assert(tracker.last_queue(receipt) && receipt[3]==2 && receipt[1]==3 && receipt[4]);
  tracker.enter(1,5,0,0,11);
  assert(tracker.last_queue(receipt) && receipt[3]==5);
  if (mode==1) tracker.complete(1,5);
  tracker.work_waited({1,5,0},mode==4 ? 1 : 0,device,monotonic_ns(),false);
  auto anchor=[&](Scope sc) {
    return tracker.anchor(sc,[](Scope){ return 1001; },[](Handle){ return true; });
  };
  tracker.record_deferred(21,0,true,ok,[]{return device;},anchor,true,41);
  tracker.wait(12,21,true,ok,mode==2 ? 42 : 41);
  tracker.enter(2,9,1,0,12,true,mode==3 ? 42 : 41);
  WaitEdge edges[2];
  assert(tracker.drain(edges,2)==unsigned(mode==0));
  if (!mode) assert(edges[0].producer.op==5 && edges[0].consumer.op==9);
  tracker.enter(1,6,0,0,11,false);
  assert(!tracker.last_queue(receipt));
}
// A real stream wait must consume the shadow from the same generation.
// Test a completed predecessor, a live one, and evidence that must be rejected.
static void null_predecessor(int mode) {
  auto state=std::make_unique<Tracker>(true,true,true,true);
  auto& tr=*state;
  tr.stream_created(12,device);
  tr.event_created(21,device);
  Handle id=1001;
  auto anchor=[&](Scope s) { return tr.anchor(s,[&](Scope){ return id++; },[](Handle){ return true; }); };
  tr.enter(1,5,0,0,mode==8 ? 2 : 0,mode!=11);
  if (mode==1) tr.complete(1,5);
  if (mode==2) tr.discard(1,5);
  if (mode==3) std::thread([&]{ tr.enter(3,6,0,0,0); }).join();
  if (mode==4) tr.enter(3,7,0,0,12);
  tr.record_deferred(21,0,true,ok,[]{return device;},anchor,true,41,mode!=5);
  if (mode==6) tr.record_deferred(21,0,true,ok,[]{return device;},anchor,false);
  tr.wait(12,21,true,[&]{return int(mode==7);},41);
  if (mode==9) tr.wait(12,21,true,ok,41);
  tr.enter(2,mode==10 ? (1ull<<63)+8 : 8,1,0,12,true,mode==12 ? 42 : 41);
  WaitEdge edges[2];
  assert(tr.drain(edges,2)==unsigned(mode<=1));
  assert(tr.ordered_links==unsigned(mode<=1));
  if (mode<=1) {
    assert(edges[0].producer.op==5 && edges[0].consumer.op==8 && !edges[0].host);
    assert(edges[0].started && edges[0].started<=edges[0].observed);
  }
  tr.enter(2,9,1,0,12,true,42);
  assert(!tr.drain(edges,2));
}

static void delayed_native_wait() {
  auto state=std::make_unique<Tracker>(true,true,true,true);
  auto& tr=*state;
  for (Handle h:{11,12}) tr.stream_created(h,device);
  for (Handle h:{21,22}) tr.event_created(h,device);
  tr.enter(3,1,0,0,0);
  tr.enter(1,5,0,0,11);
  tr.record_deferred(21,11,true,ok,[]{return device;});
  tr.wait(0,21,true,ok);
  tr.complete(1,5);
  const auto before=monotonic_ns();
  std::this_thread::sleep_for(std::chrono::milliseconds(2050));
  auto anchor=[&](Scope s) { return tr.anchor(s,[](Scope){ return 1001; },[](Handle){ return true; }); };
  tr.record_deferred(22,0,true,ok,[]{return device;},anchor,true,41);
  tr.wait(12,22,true,ok,41);
  tr.enter(2,9,1,0,12,true,41);
  WaitEdge edges[2];
  assert(tr.drain(edges,2)==1 && tr.revalidated_links==1);
  assert(edges[0].started<=before && edges[0].producer.op==5 && edges[0].consumer.op==9);
  assert(!edges[0].host && tr.already_done==1);
  tr.enter(2,10,1,0,12,true,42);
  assert(!tr.drain(edges,2));
}

int main() {
  for(int i=0;i<5;i++) mixed_wait_receipt(i);
  for (bool keep:{false,true}) for (bool late:{false,true})
    for (bool implicit:{false,true}) collective_history(keep,late,implicit);
  retained_generations();
  bounded_pool();
  observed_waits();
  blocking_edge_relay();
  mixed_input_boundary();
  observed_dp_collision();
  shadow_permission_is_separate_from_wait_identity();
  adaptive_recording_does_not_recover_overwritten_generations();
  ordinary_shadow_collision(false);
  ordinary_shadow_collision(true);
  setenv("CCLD_HANDOFF_NATIVE_LINKS","1",1);
  setenv("CCLD_HANDOFF_SHARED_NULL","1",1);
  for (int mode=0;mode<=12;mode++) null_predecessor(mode);
  delayed_native_wait();
  std::cout << "PASS: shadow reuse and pool bounds, transparent device and confirmed host waits\n";
}
