#include "wire.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <future>
#include <iostream>
#include <sstream>
#include <thread>

using namespace pinned_query;
namespace {
struct Slot {
  std::atomic<int> phase{0}; std::atomic<bool> done{false},eventFailed{false};
  uint64_t seq=0; int lo=1,hi=2; unsigned activeGroups=1;
};
struct Pair {std::atomic<uint64_t> send{0},recv{0};};
struct Block {uint64_t commHash=0,opCount=0; Pair cells[8];};
struct Fixture {
  uint64_t hash=0xab; int rank=3; struct {uint64_t nowNs=400;} registration;
  bool probeStop=false,probeRuntimeUnloaded=false;
  unsigned frameChannels=4,frameGroups=2,frameBlocks=2;
  std::array<Block,2> memory; Block* frame=memory.data(); Slot slots[2];
  std::mutex probe; std::atomic<uint64_t> clock{1};
  void claim(uint64_t seq) {
    auto i=seq%frameBlocks;auto& s=slots[i];int free=0;
    bool ok=s.phase.compare_exchange_strong(free,1,std::memory_order_acq_rel);assert(ok);
    memory[i].commHash=hash;memory[i].opCount=seq;s.seq=seq;s.done=false;s.eventFailed=false;
    s.phase.store(2,std::memory_order_release);
  }
  void retire(uint64_t seq) {
    std::lock_guard<std::mutex> guard(probe);
    auto i=seq%frameBlocks;auto& block=memory[i];auto& slot=slots[i];
    slot.done.store(true);
    for (auto& p:block.cells) {p.send=0;p.recv=0;}
    block.commHash=0;block.opCount=0;slot.phase.store(0,std::memory_order_release);
  }
};
Status read(void* context,const Key& k,Sample& sample) {
  auto& s=*static_cast<Fixture*>(context);
  std::unique_lock<std::mutex> guard(s.probe,std::try_to_lock);
  if (!guard.owns_lock())return Status::busy;
  return read_locked(s,k,sample,
    [](Fixture& s,unsigned i){return &s.memory[i];},
    [](const Block* b,unsigned i){return Cell{b->cells[i].send,b->cells[i].recv};},
    [&s](){return ++s.clock;});
}
std::string request(Registry& reg,std::string input) {
  std::istringstream in(input);std::ostringstream out;serve(in,out,reg);return out.str();
}
void semantics() {
  Fixture f;Registry reg;Sample sample;Key k{f.hash,1,3,400};
  reg.attach(&f,f.hash,3,400,read);
  assert(reg.query(k,sample)==Status::inactive);
  f.slots[1].phase=1;f.memory[1].cells[2].send=99;
  assert(reg.query(k,sample)==Status::inactive);
  f.slots[1].phase=0;f.memory[1].cells[2].send=0;f.claim(1);
  f.memory[1].cells[0].send=44; f.memory[1].cells[3].recv=88; // outside selected ring role
  assert(reg.query(k,sample)==Status::zero_observed);
  f.slots[1].activeGroups=2;
  assert(reg.query(k,sample)==Status::primitive_observed && sample.cells[1].recv==88);
  assert(request(reg,"ab 1 3 400").find("FRAME_STATE primitive_observed ab 1 3 400 ")==0);
  assert(request(reg,"ab 1 3 400 junk")=="FRAME_STATE invalid\n");
  f.memory[1].opCount=3;assert(reg.query(k,sample)==Status::different_op);f.memory[1].opCount=1;
  f.memory[1].commHash=7;assert(reg.query(k,sample)==Status::different_op);f.memory[1].commHash=f.hash;
  f.slots[1].eventFailed=true;assert(reg.query(k,sample)==Status::unavailable);f.slots[1].eventFailed=false;
  f.slots[1].done=true;assert(reg.query(k,sample)==Status::retired);f.retire(1);
  f.claim(3);assert(reg.query(k,sample)==Status::different_op);
  assert(reg.query({f.hash,3,3,400},sample)==Status::zero_observed);
  assert(reg.query({f.hash,3,2,400},sample)==Status::unavailable);
  assert(reg.query({f.hash,3,3,300},sample)==Status::stale_epoch);
  assert(reg.query({f.hash,3,3,0},sample)==Status::invalid);
  Fixture dup;reg.attach(&dup,f.hash,3,400,read);assert(reg.query(k,sample)==Status::ambiguous);
  reg.detach(&dup);reg.detach(&f);assert(reg.query(k,sample)==Status::unavailable);
}
void reuse_stress() {
  Fixture f;Registry reg; reg.attach(&f,f.hash,3,400,read);
  std::atomic<uint64_t> latest{0},checked{0};std::atomic<bool> finish{false};
  std::thread consumer([&] {
    while (!finish.load()) {
      auto op=latest.load();
      if (!op)continue;
      for (auto q:{op,op>2?op-2:op}) {
        Sample observed;
        Status status=reg.query({f.hash,q,3,400},observed);
        if (status==Status::primitive_observed){assert(observed.cells[0].send==q);++checked;}
      }
    }
  });
  for (uint64_t seq=1;seq<40000;seq+=2) {
    f.claim(seq);latest=seq;f.memory[1].cells[2].send=seq;
    if (seq==1)while (!checked.load()) std::this_thread::yield();
    if (seq%21==0)std::this_thread::yield();
    f.retire(seq);
  }
  finish=true;consumer.join();assert(checked>0);
  std::cout<<"reuse stress: 20000 slot lifetimes, "<<checked<<" positive reads with exact sequence\n";
}
struct Gate {std::promise<void> entered,resume;};
void lifetime() {
  Gate gate;Registry reg;
  reg.attach(&gate,99,5,1,[](void* p,const Key&,Sample&){auto& g=*static_cast<Gate*>(p);
    g.entered.set_value();g.resume.get_future().wait();return Status::zero_observed;});
  Sample s;
  auto reader=std::async(std::launch::async,[&]{return reg.query({99,1,5,1},s);});
  gate.entered.get_future().wait();
  auto detach=std::async(std::launch::async,[&]{reg.detach(&gate);});
  assert(detach.wait_for(std::chrono::milliseconds(10))==std::future_status::timeout);
  gate.resume.set_value();assert(reader.get()==Status::zero_observed);detach.get();
  assert(reg.query({99,1,5,1},s)==Status::unavailable);
}
}
int main(){semantics();reuse_stress();lifetime();std::cout<<"PASS: epoch, exact tags, phase, active roles, reset and lifetime\n";}
