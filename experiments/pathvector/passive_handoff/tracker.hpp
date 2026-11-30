#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <thread>

namespace handoff {
using Handle = uintptr_t;
struct Scope {
  Handle context{};
  int device{-1};
  bool runtime_device{};
  bool known() const { return device >= 0 && (runtime_device || context != 0); }
  bool operator==(const Scope& o) const {
    return context == o.context && device == o.device && runtime_device == o.runtime_device;
  }
};
enum class State { ready, pending, unbound, ambiguous, stale, destroyed, unknown, unsupported };
enum class Why { bound, no_wait, multiple_waits, producer_is_communication, producer_same_stream,
                 consumer_unknown, consumer_capacity, consumer_no_scope, consumer_device_mismatch,
                 event_unknown, event_capacity, event_destroyed, event_no_scope, event_unrecorded,
                 producer_unknown, producer_capacity, producer_scope_mismatch, producer_epoch_changed,
                 default_producer_device_unknown, event_scope_mismatch, nonordinary_record,
                 failed_wait, failed_record, nonordinary_wait, implicit_consumer, other_submitter,
                 duplicate_op, cold_scope, count };
inline constexpr const char* why_names[]={"bound","no_wait","multiple_waits","producer_is_communication",
  "producer_same_stream","consumer_unknown","consumer_capacity","consumer_no_scope","consumer_device_mismatch",
  "event_unknown","event_capacity","event_destroyed","event_no_scope","event_unrecorded",
  "producer_unknown","producer_capacity","producer_scope_mismatch","producer_epoch_changed",
  "default_producer_device_unknown","event_scope_mismatch","nonordinary_record","failed_wait",
  "failed_record","nonordinary_wait","implicit_consumer","other_submitter","duplicate_op","cold_scope"};
static_assert(sizeof(why_names)/sizeof(*why_names)==static_cast<size_t>(Why::count));
struct Recent {
  std::array<Handle,8> recent{};
  unsigned next{};
  void add(Handle h) { recent[next++%recent.size()]=h; }
  bool contains(Handle h) const { for (auto old: recent) if (old==h && h) return true; return false; }
};
inline const char* label(State s) {
  static const char* names[] = {"ready","pending","unbound","ambiguous","stale","destroyed","unknown","unsupported"};
  return names[static_cast<unsigned>(s)];
}
struct Answer { State state; uint64_t generation; };
struct Ticket {
  Handle event{}, producer{}, consumer{};
  Scope scope{};
  uint64_t generation{};
  State reason{State::unbound};
  Why why{Why::no_wait};
};
inline uint64_t hash(uint64_t x) {
  x ^= x >> 30; x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27; x *= UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
class Tracker {
  struct Event {
    Handle handle{}, producer{};
    Scope scope{};
    uint64_t generation{}, producer_epoch{};
    bool alive{}, recorded{}, interested{};
    Why why{Why::event_unrecorded};
    bool vacant() const { return !alive; }
  };
  struct Stream {
    Handle handle{};
    Scope scope{};
    Ticket pending{};
    std::thread::id submitter{};
    uint64_t epoch{};
    bool waited{}, communication{};
    bool vacant() const { return !handle; }
  };
  struct Operation {
    std::mutex lock;
    uint64_t comm{}, op{};
    int member{-1};
    Ticket ticket{};
    bool present{};
  };
  // Retain active identities. Reuse a vacancy after destroy, reject a new
  // identity when its set is full, and never evict an existing live handle.
  template<class T> struct Bucket {
    std::mutex lock;
    std::array<T,16> slots{};
    T absent{};
    Recent refused;
    T& lookup(Handle h) {
      for (auto& slot: slots) if (h && slot.handle==h) return slot;
      return absent;
    }
    T* reserve(Handle h) {
      T* vacancy=nullptr;
      for (auto& slot:slots) {
        if (slot.handle==h) return &slot;
        if (!vacancy && slot.vacant()) vacancy=&slot;
      }
      if (!vacancy) refused.add(h);
      return vacancy;
    }
  };
  std::array<Bucket<Event>,256> events{};
  std::array<Bucket<Stream>,32> streams{};
  std::array<Operation, 8192> operations{};
  std::atomic<uint64_t> serial{1};
  std::shared_mutex query_gate;
  bool unsupported{};
  auto& event(Handle h) { return events[hash(h)%events.size()]; }
  auto& stream(Handle h) { return streams[hash(h)%streams.size()]; }
  std::array<std::atomic<bool>,256> default_communication{};
  Why producer_status(Handle producer,Scope sc,uint64_t* epoch) {
    if (producer<=2) {
      if (sc.device<0 || static_cast<size_t>(sc.device)>=default_communication.size())
        return Why::default_producer_device_unknown;
      return default_communication[sc.device].load(std::memory_order_relaxed) ?
        Why::producer_is_communication : Why::bound;
    }
    auto& bucket=stream(producer); std::lock_guard<std::mutex> g(bucket.lock);
    auto& p=bucket.lookup(producer);
    if (p.handle!=producer) return bucket.refused.contains(producer) ? Why::producer_capacity : Why::producer_unknown;
    if (!(p.scope==sc)) return Why::producer_scope_mismatch;
    if (p.communication) return Why::producer_is_communication;
    if (*epoch && *epoch!=p.epoch) return Why::producer_epoch_changed;
    *epoch=p.epoch;
    return Why::bound;
  }
  Operation& operation(uint64_t c, uint64_t o) { return operations[hash(c ^ hash(o))%operations.size()]; }
public:
  std::atomic<uint64_t> records{}, waits{}, enters{}, bound{}, queries{}, native_queries{};
  std::atomic<uint64_t> actual_native_queries{};
#ifdef HANDOFF_PRODUCTION
  // The healthy path retains only the six stable service counters.
  struct DiagnosticCount {
    DiagnosticCount& operator++() { return *this; }
    operator uint64_t() const { return 0; }
    uint64_t load() const { return 0; }
  };
#else
  using DiagnosticCount=std::atomic<uint64_t>;
#endif
  DiagnosticCount event_creates{},stream_creates{},context_reads{},device_reads{};
  struct ApiCounts {
    DiagnosticCount valid{},empty{},failed{};
    std::atomic<int> last_error{-1};
    void note(int rc,bool nonempty) {
#ifndef HANDOFF_PRODUCTION
      if (rc) { ++failed; last_error.store(rc,std::memory_order_relaxed); }
      else if (nonempty) ++valid;
      else ++empty;
#endif
    }
  };
  ApiCounts stream_context,stream_device,current_context,current_device;
  std::array<std::atomic<uint64_t>,32> cold_ordinals{};
  std::atomic<uint64_t> cold_count{},last_cold_ordinal{};
  DiagnosticCount event_live_evictions{},stream_live_evictions{},event_capacity_rejections{},stream_capacity_rejections{};
  std::array<DiagnosticCount,static_cast<size_t>(Why::count)> reasons{};
  // Only captures exactly one dynamic runtime/driver stack per process.
  // Graph capture or context teardown makes future live queries unsafe.
  void disable_queries() {
    std::unique_lock<std::shared_mutex> g(query_gate);
    unsupported = true;
  }
  void event_created(Handle h, Scope sc) {
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    ++event_creates;
    auto* selected=bucket.reserve(h);
    if (!selected) { ++event_capacity_rejections; return; }
    auto& e=*selected;
    e.handle=h; e.scope=sc; e.alive=true; e.recorded=false;
    e.interested=false;
    e.why=Why::event_unrecorded;
    e.generation=serial.fetch_add(1, std::memory_order_relaxed);
  }
  void stream_created(Handle h, Scope sc) {
    auto& bucket=stream(h); std::lock_guard<std::mutex> g(bucket.lock);
    ++stream_creates;
    auto* selected=bucket.reserve(h);
    if (!selected) { ++stream_capacity_rejections; return; }
    auto& s=*selected;
    s.handle=h; s.scope=sc; s.waited=false; s.communication=false;
    s.epoch=serial.fetch_add(1,std::memory_order_relaxed);
  }
  template<class F> auto stream_destroy(Handle h, F call) {
    auto& bucket=stream(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& s=bucket.lookup(h);
    if (s.handle==h) { s.handle=0; s.scope={}; s.waited=false; }
    return call();
  }
  template<class F> auto destroy(Handle h, F call) {
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(h);
    // Invalidate before calling the runtime, even if its error is asynchronous.
    if (e.handle==h) { e.alive=false; e.recorded=false; }
    return call();
  }
  template<class F> auto record(Handle h, Handle producer, bool ordinary, F call) {
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(h);
    auto rc=call();
    ++records;
    if (e.handle==h && e.alive) {
      e.generation=serial.fetch_add(1,std::memory_order_relaxed);
      e.producer=producer; e.producer_epoch=0;
      e.why=rc!=0 ? Why::failed_record : !ordinary ? Why::nonordinary_record : !e.scope.known() ?
          Why::event_no_scope : producer_status(producer,e.scope,&e.producer_epoch);
      e.recorded=e.why==Why::bound;
    }
    return rc;
  }
  // Successful ordinary EventRecord proves the event and stream share their
  // backend's ownership scope. An explicit producer supplies its cached scope.
  // Discover a default stream's scope on the next successful record of an
  // event already observed at a collective entry.
  template<class F,class G> auto record_deferred(Handle h,Handle producer,bool ordinary,F call,G default_scope) {
    auto& eb=event(h);
    auto update=[&](Event& e,int rc,Why reason,uint64_t epoch) {
      ++records;
      if (e.handle!=h || !e.alive) return;
      e.generation=serial.fetch_add(1,std::memory_order_relaxed);
      e.producer=producer; e.producer_epoch=epoch;
      e.why=rc!=0 ? Why::failed_record : !ordinary ? Why::nonordinary_record : reason;
      e.recorded=e.why==Why::bound;
    };
    if (producer>2) {
      auto& sb=stream(producer); std::scoped_lock g(eb.lock,sb.lock);
      auto& e=eb.lookup(h); auto& s=sb.lookup(producer);
      // Both lifetimes are stable across the original call and ownership proof.
      auto rc=call();
      Why reason=Why::producer_unknown;
      if (s.handle==producer && s.scope.known() && e.handle==h && e.alive && rc==0 && ordinary) {
        if (!e.scope.known()) e.scope=s.scope;
        reason=!(e.scope==s.scope) ? Why::producer_scope_mismatch :
            s.communication ? Why::producer_is_communication : Why::bound;
      }
      update(e,rc,reason,s.epoch);
      return rc;
    }
    std::lock_guard<std::mutex> g(eb.lock);
    auto& e=eb.lookup(h);
    auto rc=call();
    if (e.handle==h && e.alive && rc==0 && ordinary && e.interested && !e.scope.known())
      e.scope=default_scope();
    uint64_t epoch=0;
    const auto reason=e.scope.known() ? producer_status(producer,e.scope,&epoch) : Why::cold_scope;
    update(e,rc,reason,epoch);
    return rc;
  }
  template<class F> auto wait(Handle consumer, Handle h, bool ordinary, F call) {
    auto& eb=event(h); auto& sb=stream(consumer);
    std::scoped_lock guard(eb.lock,sb.lock);
    auto& e=eb.lookup(h); auto& s=sb.lookup(consumer);
    auto rc=call();
    ++waits;
    if (s.handle!=consumer || !s.scope.known()) return rc;
    Ticket t{};
    if (s.waited) { t.reason=State::ambiguous; t.why=Why::multiple_waits; }
    else if (rc!=0) t.why=Why::failed_wait;
    else if (!ordinary) t.why=Why::nonordinary_wait;
    else if (e.handle!=h) t.why=eb.refused.contains(h) ? Why::event_capacity : Why::event_unknown;
    else if (!e.alive) t.why=Why::event_destroyed;
    else if (!e.recorded && e.why==Why::cold_scope) {
      // Carries an interest hint only. Such a ticket can never reach EventQuery.
      t={h,e.producer,consumer,{},e.generation,State::unbound,Why::cold_scope};
    } else if (!e.recorded) t.why=e.why;
    else if (!(s.scope==e.scope)) t.why=Why::event_scope_mismatch;
    else if (consumer<=2) t.why=Why::implicit_consumer;
    else if (e.producer==consumer) t.why=Why::producer_same_stream;
    else t={h,e.producer,consumer,e.scope,e.generation,State::pending,Why::bound};
    s.pending=t; s.waited=true; s.submitter=std::this_thread::get_id();
    return rc;
  }
  void enter(uint64_t comm, uint64_t op, int member, int device, Handle consumer, bool published=true) {
    Ticket t{};
    if (consumer<=2 && device>=0 && static_cast<size_t>(device)<default_communication.size())
      default_communication[device].store(true,std::memory_order_relaxed);
    {
      auto& bucket=stream(consumer); std::lock_guard<std::mutex> g(bucket.lock);
      auto& s=bucket.lookup(consumer);
      if (s.handle==consumer && s.scope.device==device) s.communication=true;
      if (s.handle!=consumer) t.why=bucket.refused.contains(consumer) ? Why::consumer_capacity : Why::consumer_unknown;
      else if (!s.scope.known()) t.why=Why::consumer_no_scope;
      if (s.handle==consumer && s.waited) {
        if (s.scope.device==device && s.submitter==std::this_thread::get_id() && published)
          t=s.pending;
        else t.why=s.scope.device!=device ? Why::consumer_device_mismatch : Why::other_submitter;
        s.waited=false; // Also clear on dropped or unmatched submissions.
      }
    }
    if (!published) return;
    if (t.why==Why::cold_scope && t.event) {
      auto& eb=event(t.event); std::lock_guard<std::mutex> guard(eb.lock);
      auto& e=eb.lookup(t.event);
      if (e.handle==t.event && e.alive && e.generation==t.generation) e.interested=true;
    }
    uint64_t ordinal=++enters;
    auto& o=operation(comm,op); std::lock_guard<std::mutex> g(o.lock);
    if (o.present && o.comm==comm && o.op==op) { t.reason=State::ambiguous; t.why=Why::duplicate_op; }
    o.comm=comm; o.op=op; o.member=member; o.ticket=t; o.present=true;
    if (t.reason==State::pending) ++bound;
    ++reasons[static_cast<size_t>(t.why)];
#ifndef HANDOFF_PRODUCTION
    if (t.why==Why::cold_scope) {
      const auto i=cold_count.fetch_add(1,std::memory_order_relaxed);
      if (i<cold_ordinals.size()) cold_ordinals[i].store(ordinal,std::memory_order_relaxed);
      auto last=last_cold_ordinal.load(std::memory_order_relaxed);
      while (last<ordinal && !last_cold_ordinal.compare_exchange_weak(last,ordinal,std::memory_order_relaxed)) {}
    }
#endif
  }
  void discard(uint64_t comm, uint64_t op) {
    auto& o=operation(comm,op); std::lock_guard<std::mutex> g(o.lock);
    if (o.present && o.comm==comm && o.op==op) o.ticket.reason=State::unsupported;
  }
  template<class F> Answer query(uint64_t comm, uint64_t op, uint64_t expected, F driver) {
    ++queries;
    std::shared_lock<std::shared_mutex> active(query_gate);
    if (unsupported) return {State::unsupported,0};
    auto& o=operation(comm,op); std::lock_guard<std::mutex> op_guard(o.lock);
    if (!o.present || o.comm!=comm || o.op!=op) return {State::unbound,0};
    const auto t=o.ticket;
    if (t.reason!=State::pending) return {t.reason,0};
    if (expected && expected!=t.generation) return {State::stale,t.generation};
    auto& bucket=event(t.event); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(t.event);
    if (e.handle==t.event && e.generation==t.generation && !e.alive) return {State::destroyed,t.generation};
    if (e.handle!=t.event || e.generation!=t.generation || !e.recorded || !(e.scope==t.scope))
      return {State::stale,t.generation};
    if (producer_status(e.producer,e.scope,&e.producer_epoch)!=Why::bound) return {State::unsupported,t.generation};
    ++native_queries;
    return {driver(t.scope,t.event),t.generation};
  }
};
}
