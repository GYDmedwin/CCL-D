#include <algorithm>
#include <memory>
#include <cstdlib>
#include <string_view>
#pragma once
#include <array>
#include <atomic>
#include "dp_page.hpp"
#include <chrono>
#include <condition_variable>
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

struct ShadowSlot {
  std::atomic<unsigned> references{};
  Scope scope{};
  Handle handle{};
};

// The event, an unconsumed stream wait, and its operation can each own the
// same generation. A slot is reusable only after all three release it.
class ShadowLease {
  ShadowSlot* slot{};
public:
  ShadowLease() = default;
  explicit ShadowLease(ShadowSlot* selected) : slot(selected) {
    slot->references.fetch_add(1,std::memory_order_relaxed);
  }
  ShadowLease(const ShadowLease& other) : slot(other.slot) {
    if (slot) slot->references.fetch_add(1,std::memory_order_relaxed);
  }
  ShadowLease& operator=(const ShadowLease& other) {
    if (slot==other.slot) return *this;
    if (other.slot) other.slot->references.fetch_add(1,std::memory_order_relaxed);
    release();
    slot=other.slot;
    return *this;
  }
  ~ShadowLease() { release(); }
  void release() {
    if (!slot) return;
    slot->references.fetch_sub(1,std::memory_order_release);
    slot=nullptr;
  }
  explicit operator bool() const { return slot!=nullptr; }
  Handle handle() const { return slot->handle; }
};

struct KeepSlots { bool operator()(Scope,Handle) const { return false; } };
class ShadowPool {
  // Lease addresses are permanent. Only the small directory is allocated per active GPU.
  struct Device {
    std::mutex lock;
    std::unique_ptr<ShadowSlot[]> slots;
    unsigned limit=0,window=0,high=0,low_windows=0,trim=0;
  };
  std::array<Device,256> devices{};
  static unsigned budget() {
    auto v=std::getenv("CCLD_SHADOW_PROCESS_LIMIT");
    if(!v || !*v)return 256;
    char* end=nullptr; unsigned long k=std::strtoul(v,&end,10);
    return *end || k<1 || k>4096 ? 256 : unsigned(k);
  }
  bool take() {
    auto old=allocated.load();
    while(old<cap)if(allocated.compare_exchange_weak(old,old+1))return true;
    return false;
  }
  template<class Create> bool prepare(ShadowSlot& slot, Scope s, Create create) {
    if(!take())return false;
    auto handle=create(s);
    if(!handle){--allocated;++failed;return false;}
    slot.handle=handle;slot.scope=s;
    auto n=allocated.load();auto prior=peak.load();
    while(n>prior && !peak.compare_exchange_weak(prior,n)){}
    return true;
  }
public:
  const unsigned cap;
  std::atomic<unsigned> allocated{},peak{},grow{},trimmed{},full{},failed{},prewarm{};
  explicit ShadowPool(unsigned limit=budget()):cap(limit) {}
  template<class Create,class Record,class Reclaim=KeepSlots>
  ShadowLease anchor(Scope s,Create create,Record record,Reclaim reclaim={}) {
    if(!s.known() || static_cast<size_t>(s.device)>=devices.size() || !cap)return {};
    auto& d=devices[s.device];
    std::lock_guard<std::mutex> lock(d.lock);
    if(!d.slots) {
      d.slots.reset(new(std::nothrow) ShadowSlot[cap]);
      if(!d.slots){++failed;return {};}
      d.limit=std::min(16u,cap);
    }
    const unsigned floor=std::min(16u,cap);
    unsigned live=0,free=cap,empty=cap;
    for(unsigned i=0;i<d.limit;++i){
      auto& slot=d.slots[i];
      if(slot.references.load(std::memory_order_acquire)){++live;continue;}
      if(!slot.handle){if(empty==cap)empty=i;}
      else if(free==cap && slot.scope==s)free=i;
    }
    // Grow in advance, without touching any live generation, or immediately on a miss.
    if(d.limit<cap && ((live+1)*4>=d.limit*3 || (free==cap && empty==cap))){
      if(empty==cap)empty=d.limit;
      d.limit=std::min(cap,d.limit*2);++grow;d.trim=0;
    }
    if(free==cap){
      if(empty==cap || !prepare(d.slots[empty],s,create)){++full;return {};}
      free=empty;empty=cap;
    }
    auto& chosen=d.slots[free];
    if(!record(chosen.handle)){++failed;return {};}
    ShadowLease result(&chosen);
    if(empty<d.limit && live+1>=8 && empty<=live+3 && allocated.load()+1<cap)
      if(prepare(d.slots[empty],s,create))++prewarm;
    d.high=std::max(d.high,live+1);
    if(++d.window==128){
      d.low_windows=(d.limit>floor && d.high*4<=d.limit)?d.low_windows+1:0;
      if(d.low_windows>=2)d.trim=std::max(floor,d.limit/2);
      d.high=0;d.window=0;
    }
    // Reclaim at most one ready event per record on its owning device. Never wait for it.
    if(d.trim && (live+1)*4>=d.trim*3)d.trim=0;
    while(d.trim && d.limit>d.trim) {
      auto& tail=d.slots[d.limit-1];
      if(tail.references.load(std::memory_order_acquire))break;
      if(tail.handle){
        if(!(tail.scope==s) || !reclaim(s,tail.handle))break;
        tail.handle=0;--allocated;++trimmed;--d.limit;break;
      }
      --d.limit;
    }
    if(d.trim && d.limit==d.trim){d.trim=0;d.low_windows=0;}
    return result;
  }
};
struct NoAnchor {
  ShadowLease operator()(Scope) const { return {}; }
};

struct OpKey {
  uint64_t comm{}, op{};
  int rank{-1};
  explicit operator bool() const { return op && rank>=0; }
  bool operator==(const OpKey& other) const {
    return comm==other.comm && op==other.op && rank==other.rank;
  }
};

inline uint64_t monotonic_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool pp_sequence(uint64_t op) { return (op >> 63) != 0; }

struct WaitSource {
  OpKey key{};
  uint64_t started{};
  bool ambiguous{};
  const std::atomic<uint64_t>* live{};
  uint64_t generation{};
  bool pending_wait_observed{};
  // Historical dependency only. Never treat this flag as a pending wait.
  bool event_link{};
  bool active() const { return key && (!live || live->load(std::memory_order_acquire)==generation); }
  bool usable() const {
    if (active()) return true;
    return key && (pending_wait_observed || event_link) && started && monotonic_ns()-started <= 2000000000ull;
  }
  void merge(WaitSource next) {
    if (key && !usable()) *this={};
    if (next.key && !next.usable()) return;
    if (!next.key && !next.ambiguous) return;
    if (ambiguous || next.ambiguous || (key && !(key==next.key))) {
      *this={};
      ambiguous=true;
    } else if (!key) {
      *this=next;
    }
  }
};

struct WaitEdge {
  OpKey producer{},consumer{};
  uint64_t started{},observed{};
  // A host observation is reported only after the real consumer enters.
  uint64_t host{};
};

struct WorkWaitTarget {
  Handle stream{};
  Scope scope{};
};

enum class WorkWaitResult { inactive,stale,unbound,observed };

struct Ticket {
  Handle event{}, producer{}, consumer{};
  Scope scope{};
  uint64_t generation{};
  State reason{State::unbound};
  Why why{Why::no_wait};
  ShadowLease shadow{};
  bool producer_ready{};
  uint64_t mixed_submission{};
};
inline uint64_t hash(uint64_t x) {
  x ^= x >> 30; x *= UINT64_C(0xbf58476d1ce4e5b9);
  x ^= x >> 27; x *= UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
// Per-thread writers never share a lane. Storage belongs to the tracker, so
// live queries can count threads that have exited and never follow TLS pointers.
class HotCount {
  struct alignas(64) Lane { std::atomic<uint64_t> count{}; };
  static constexpr unsigned capacity=16;
  std::array<Lane,capacity> lanes{};
  Lane overflow{};
  static unsigned acquire_lane() {
    static std::atomic<unsigned> claimed{};
    auto slot=claimed.load(std::memory_order_relaxed);
    while (slot<capacity &&
           !claimed.compare_exchange_weak(slot,slot+1,std::memory_order_relaxed)) {}
    return slot;
  }
public:
  void operator++() {
    static thread_local const unsigned slot=acquire_lane();
    if (slot<capacity) {
      auto& counter=lanes[slot].count;
      counter.store(counter.load(std::memory_order_relaxed)+1,std::memory_order_relaxed);
    } else {
      overflow.count.fetch_add(1,std::memory_order_relaxed);
    }
  }
  uint64_t load(std::memory_order order=std::memory_order_relaxed) const {
    uint64_t count=overflow.count.load(order);
    for (const auto& lane:lanes) count+=lane.count.load(order);
    return count;
  }
  operator uint64_t() const { return load(); }
};
#else
using HotCount=std::atomic<uint64_t>;
#endif

class Tracker {
  struct Event {
    Handle handle{}, producer{};
    Scope scope{};
    uint64_t generation{}, producer_epoch{}, mixed_submission{};
    bool alive{}, recorded{}, interested{};
    bool learned_bridge{};
    Why why{Why::event_unrecorded};
    ShadowLease shadow{};
    WaitSource source{};
    bool vacant() const { return !alive; }
  };
  struct Stream {
    Handle handle{};
    Scope scope{};
    Ticket pending{};
    std::thread::id submitter{};
    uint64_t epoch{};
    bool waited{}, communication{};
    WaitSource last_collective{};
    uint64_t first_on_stream{};
    WaitSource incoming{};
    std::thread::id wait_owner{};
    bool vacant() const { return !handle; }
  };
  struct Operation {
    struct Retained {
      uint64_t comm{},op{};
      Ticket ticket{};
    };
    std::mutex lock;
    uint64_t comm{}, op{};
    int member{-1};
    Ticket ticket{};
    bool present{}, active{};
    uint64_t incarnation{};  // stable across completion, never reused on slot replacement
    bool finished{};
    std::atomic<uint64_t>* receipt{};
    // Only the terminal transition of an already-published page entry can
    // survive a slot conflict. Never copy an event handle or infer progress
    // from a colliding operation. All accesses run under this slot's lock.
    struct Receipt {
      uint64_t comm{}, op{}, id{};
      std::atomic<uint64_t>* target{};
      void retire(bool completed) {
        if (!target) return;
        uint64_t expected=id;
        target->compare_exchange_strong(expected,completed ? id|done_bit : 0);
        target=nullptr;
      }
    };
    std::array<Receipt,2> moved{};
    void retire(bool completed) {
      if (receipt) Receipt{comm,op,incarnation,receipt}.retire(completed);
      receipt=nullptr;
    }
    bool retire_moved(uint64_t c,uint64_t n,bool completed) {
      for (auto& r:moved) if (r.target && r.comm==c && r.op==n) {
        r.retire(completed);
        return true;
      }
      return false;
    }
    void move_receipt() {
      if (!receipt) return;
      auto* dst=&moved[0];
      for (auto& r:moved) {
        if (!r.target || r.target->load()!=r.id) { dst=&r; break; }
        if (r.id<dst->id) dst=&r;
      }
      // Never invalidate a newer occupant of a recycled page cell.
      dst->retire(false);
      *dst={comm,op,incarnation,receipt};
      receipt=nullptr;
    }
    std::atomic<uint64_t> live{};
    std::array<Retained,2> displaced{};
    size_t next_displaced{};
    bool matches(uint64_t c,uint64_t o) const { return present && comm==c && op==o; }
    Ticket* retained(uint64_t c,uint64_t o) {
      for (auto& old:displaced) if (old.op && old.comm==c && old.op==o) return &old.ticket;
      return nullptr;
    }
    bool preserve() {
      auto& old=displaced[next_displaced++%displaced.size()];
      const bool full=old.op!=0;
      old={comm,op,ticket};
      return full;
    }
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
  ShadowPool shadows;
  struct EventBucket : Bucket<Event> {
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
    uint64_t next_generation{}, limit{};
#endif
    uint64_t issue(std::atomic<uint64_t>& serial) {
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
      // The event mutex is held for creation and every record. Handles map
      // to the same bucket after destroy/reuse. Reserve distinct ID blocks
      // from the same allocator as operation and stream epochs.
      if (next_generation==limit) {
        constexpr uint64_t block=256;
        next_generation=serial.fetch_add(block,std::memory_order_relaxed);
        limit=next_generation+block;
      }
      return next_generation++;
#else
      return serial.fetch_add(1,std::memory_order_relaxed);
#endif
    }
  };
  std::array<EventBucket,256> events{};
  std::array<Bucket<Stream>,32> streams{};
  std::array<Operation, 8192> operations{};
  std::atomic<uint64_t> serial{1};
  std::shared_mutex query_gate;
  std::atomic<bool> unsupported{};
  const bool shadow_enabled, wait_enabled, mixed_shadow_enabled, retain_collective_wait;
  std::mutex edge_lock;
  std::condition_variable edge_ready;
  std::array<WaitEdge,256> edges{};
  size_t edge_read{}, edge_size{};
  bool edge_relay_closed{};
  struct ThreadWait {
    const Tracker* owner{};
    WaitSource host{};
    Scope implicit_scope{};
    Handle implicit_stream{};
    WaitSource implicit{};
    // A successful Work.wait has a precise op even if other generic
    // stream events could not be disambiguated. Use it once, on this thread.
    WaitSource work{};
    // A native collective may execute directly on the legacy null stream.
    // Keep one predecessor per submitter, never a cross-thread lookup.
    WaitSource ordered{};
    int ordered_device{-1};
    Handle ordered_event{};
    uint64_t ordered_generation{};
    Handle work_stream{}, work_event{};
    Scope work_scope{};
    uint64_t work_generation{}, work_stream_epoch{}, work_submission{};
    // Fan-out only to a following P2P consumer, on the original stream
    // epoch and only if a new event generation is explicitly waited on.
    WaitSource branch{};
    Scope branch_scope{};
    Handle branch_stream{},branch_event{};
    uint64_t branch_epoch{},branch_generation{},branch_submission{};
    OpKey tail{};
    uint64_t first{}, epoch{};
  };
  auto& event(Handle h) { return events[hash(h)%events.size()]; }
  auto& stream(Handle h) { return streams[hash(h)%streams.size()]; }
  std::array<std::atomic<bool>,256> default_communication{};
  std::array<std::atomic<uint64_t>,256> null_epoch{};
  // Only the legacy null stream has shared order across autograd and
  // scheduler threads. Never transfer through a per-thread default stream.
  struct SharedBranch {
    std::mutex mutex;
    WaitSource wait{};
    Scope scope{};
    uint64_t submit{};
  };
  std::array<SharedBranch,256> shared_branches{};
  const bool raw_links=std::getenv("CCLD_HANDOFF_NATIVE_LINKS") &&
    std::string_view(std::getenv("CCLD_HANDOFF_NATIVE_LINKS"))=="1";
  const bool shared_null=std::getenv("CCLD_HANDOFF_SHARED_NULL") &&
    std::string_view(std::getenv("CCLD_HANDOFF_SHARED_NULL"))=="1";
  // Stream creation exposes actual handles, not the reserved HIP aliases.
  // Preserve the generic path if an unexpected 1/2 is ever registered.
  std::atomic<unsigned> registered_implicit_handles{};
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
  ThreadWait& thread_state() {
    static thread_local ThreadWait state;
    if (state.owner!=this) { state={}; state.owner=this; }
    return state;
  }
  bool active(OpKey key) {
    if (!key) return false;
    auto& o=operation(key.comm,key.op);
    std::lock_guard<std::mutex> g(o.lock);
    return o.present && o.active && o.comm==key.comm && o.op==key.op && o.member==key.rank;
  }
  void report(WaitSource source,OpKey consumer,bool host,bool historical=false) {
    if (unsupported.load(std::memory_order_relaxed) || !source.key || source.ambiguous ||
        source.key.comm==consumer.comm || (!host && !historical && !((source.pending_wait_observed || source.event_link) && source.usable()) &&
                                             (!source.active() || !active(source.key)))) return;
    {
      std::lock_guard<std::mutex> g(edge_lock);
      if (edge_relay_closed) return;
      if (edge_size==edges.size()) { ++wait_edges_dropped; return; }
      edges[(edge_read+edge_size++)%edges.size()]={source.key,consumer,source.started,monotonic_ns(),host};
      ++wait_edges;
    }
    edge_ready.notify_one();
  }
  size_t drain_locked(WaitEdge* output,size_t capacity) {
    size_t count=0;
    while (count<capacity && edge_size) {
      output[count++]=edges[edge_read];
      edge_read=(edge_read+1)%edges.size();
      --edge_size;
    }
    return count;
  }
public:
  explicit Tracker(bool enable_shadow=false,bool enable_wait=false,bool enable_mixed_shadow=false,
                   bool keep_collective=false)
      : shadow_enabled(enable_shadow),wait_enabled(enable_wait),mixed_shadow_enabled(enable_mixed_shadow),
        retain_collective_wait(keep_collective) {}
  HotCount records{}, waits{}, enters{}, bound{};
  std::atomic<uint64_t> queries{}, native_queries{};
  std::atomic<uint64_t> actual_native_queries{};
  std::atomic<uint64_t> shadow_recorded{}, shadow_unavailable{}, shadow_queries{};
  std::atomic<uint64_t> mixed_shadow_bound{}, mixed_shadow_queries{}, mixed_shadow_latches{};
  std::atomic<uint64_t> ordered_links{}, revalidated_links{};
  std::atomic<uint64_t> ordinary_collision_relocations{}, ordinary_collision_retirements{};
  std::atomic<uint64_t> mixed_collision_relocations{}, mixed_collision_retirements{};
  std::atomic<uint64_t> wait_edges{},wait_edges_dropped{};
  std::atomic<uint64_t> wait_relay_batches{};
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
  DiagnosticCount ordinary_shadow_recorded{},mixed_shadow_recorded{};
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
  std::atomic<DpPage*> dp_page{nullptr};
  void set_page(DpPage* page) {
    dp_page.store(page);
    if (unsupported.load()) page->valid=0;
  }
  void disable_queries() {
    std::unique_lock<std::shared_mutex> g(query_gate);
    unsupported.store(true);
    if (auto* page=dp_page.load()) page->valid=0;
  }
  ShadowPool& pool(){return shadows;}
  template<class Create,class Record,class Reclaim=KeepSlots> ShadowLease anchor(Scope sc,Create create,Record record,Reclaim reclaim={}) {
    if (unsupported.load(std::memory_order_relaxed)) return {};
    auto lease=shadows.anchor(sc,create,record,reclaim);
    if (lease) ++shadow_recorded;
    else ++shadow_unavailable;
    return lease;
  }
  void event_created(Handle h, Scope sc) {
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    ++event_creates;
    auto* selected=bucket.reserve(h);
    if (!selected) { ++event_capacity_rejections; return; }
    auto& e=*selected;
    e.handle=h; e.scope=sc; e.alive=true; e.recorded=false;
    e.interested=false;
    e.learned_bridge=false;
    e.mixed_submission=0;
    e.shadow.release();
    e.source={};
    e.why=Why::event_unrecorded;
    e.generation=bucket.issue(serial);
  }
  void stream_created(Handle h, Scope sc) {
    if (h==1 || h==2) registered_implicit_handles.fetch_or(1u<<h,std::memory_order_release);
    auto& bucket=stream(h); std::lock_guard<std::mutex> g(bucket.lock);
    ++stream_creates;
    auto* selected=bucket.reserve(h);
    if (!selected) { ++stream_capacity_rejections; return; }
    auto& s=*selected;
    s.handle=h; s.scope=sc; s.waited=false; s.communication=false;
    s.pending={};
    s.last_collective={}; s.incoming={}; s.wait_owner={};
    s.epoch=serial.fetch_add(1,std::memory_order_relaxed);
  }
  template<class F> auto stream_destroy(Handle h, F call) {
    auto& bucket=stream(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& s=bucket.lookup(h);
    if (s.handle==h) { s.handle=0; s.scope={}; s.waited=false; s.pending={}; }
    return call();
  }
  template<class F> auto destroy(Handle h, F call) {
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(h);
    // Invalidate before calling the runtime, even if its error is asynchronous.
    if (e.handle==h) { e.alive=false; e.recorded=false; e.shadow.release(); e.source={}; }
    return call();
  }
  template<class F,class A=NoAnchor> auto record(Handle h, Handle producer, bool ordinary, F call,
                                                 A make_shadow={},bool armed=false,bool shadow_allowed=true) {
    if (wait_enabled)
      return record_deferred(h,producer,ordinary,call,[]{ return Scope{}; },make_shadow,armed,0,shadow_allowed);
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(h);
    auto rc=call();
    ++records;
    if (e.handle==h && e.alive) {
      e.generation=bucket.issue(serial);
      e.producer=producer; e.producer_epoch=0;
      e.why=rc!=0 ? Why::failed_record : !ordinary ? Why::nonordinary_record : !e.scope.known() ?
          Why::event_no_scope : producer_status(producer,e.scope,&e.producer_epoch);
      e.recorded=e.why==Why::bound;
      e.shadow.release();
      e.source={};
      if (shadow_enabled && shadow_allowed && e.recorded && (e.learned_bridge || armed)) {
        e.shadow=make_shadow(e.scope);
        if (e.shadow) ++ordinary_shadow_recorded;
      }
    }
    return rc;
  }
  // Successful ordinary EventRecord proves the event and stream share their
  // backend's ownership scope. An explicit producer supplies its cached scope.
  // Discover a default stream's scope on the next successful record of an
  // event already observed at a collective entry.
  template<class F,class G,class A=NoAnchor> auto record_deferred(Handle h,Handle producer,bool ordinary,F call,
      G default_scope,A make_shadow={},bool armed=false,uint64_t submission=0,bool shadow_allowed=true) {
    auto& eb=event(h);
    auto owned_event=[&](int rc) -> Event& {
      auto& old=eb.lookup(h);
      if (h && (!old.alive || old.handle!=h) && rc==0 && ordinary && (armed || (raw_links && producer>2)) && (shadow_enabled || wait_enabled)) {
        if (auto* learned=eb.reserve(h)) {
          *learned={};
          learned->handle=h;
          learned->alive=true;
          return *learned;
        }
      }
      return old;
    };
    auto update=[&](Event& e,int rc,Why reason,uint64_t epoch) {
      ++records;
      if (e.handle!=h || !e.alive) return;
      e.generation=eb.issue(serial);
      e.producer=producer; e.producer_epoch=epoch;
      e.why=rc!=0 ? Why::failed_record : !ordinary ? Why::nonordinary_record : reason;
      e.recorded=e.why==Why::bound;
      e.shadow.release();
      e.mixed_submission=0;
      if (shadow_enabled && shadow_allowed && e.recorded && (e.learned_bridge || armed)) {
        e.shadow=make_shadow(e.scope);
        if (e.shadow) ++ordinary_shadow_recorded;
      }
      // A mixed stream can supply this submission's input boundary. Keep it
      // separate from the producer evidence returned by legacy QUERY.
      if (shadow_enabled && shadow_allowed && mixed_shadow_enabled && submission && e.scope.known() &&
          e.why==Why::producer_is_communication) {
        e.shadow=make_shadow(e.scope);
        if (e.shadow) {
          e.mixed_submission=submission;
          ++mixed_shadow_recorded;
        }
      }
      e.source={};
      if (retain_collective_wait && armed && (e.recorded ||
          (submission && submission==e.mixed_submission && e.shadow && e.why==Why::producer_is_communication))) {
        auto& caller=thread_state();
        if (shared_null && !producer && submission && e.scope.known() &&
            e.scope.device>=0 && size_t(e.scope.device)<shared_branches.size()) {
          auto& slot=shared_branches[e.scope.device];
          std::lock_guard<std::mutex> guard(slot.mutex);
          if (slot.submit && submission>slot.submit) {
            if (submission-slot.submit==1 && slot.scope==e.scope && slot.wait.active() &&
                !caller.branch.key && !caller.work.key && !caller.work.ambiguous) {
              caller.branch=slot.wait;caller.branch_stream=0;
              caller.branch_epoch=0;caller.branch_scope=slot.scope;
            }
            slot.wait={};slot.submit=0;
          }
        }
        if (caller.branch.key && submission && caller.branch_stream==producer &&
            caller.branch_scope==e.scope && caller.branch_epoch==epoch && caller.branch.active()) {
          caller.branch_event=h; caller.branch_generation=e.generation;
          caller.branch_submission=submission;
        }
        // No Work.wait is needed when the native producer is already on the
        // recording stream. Only a private shadow in this submission proves
        // which record the explicit consumer subsequently waited on.
        if (caller.ordered.key && !producer && submission && e.mixed_submission==submission &&
            e.scope.runtime_device &&
            e.shadow && caller.ordered_device==e.scope.device) {
          caller.ordered_event=h;
          caller.ordered_generation=e.generation;
          caller.ordered.started=monotonic_ns();
        }
        if (caller.work.key && caller.work_stream==producer && caller.work_scope==e.scope &&
            caller.work_stream_epoch==epoch && ((raw_links && submission && caller.work.event_link && e.shadow) ||
                caller.work.usable())) {
          caller.work_submission=submission;
          caller.work_generation=e.generation;
          caller.work_event=h;
        }
      }
    };
    if (producer>2) {
      auto& sb=stream(producer); std::lock_guard<std::mutex> event_guard(eb.lock), stream_guard(sb.lock);
      // Both lifetimes are stable across the original call and ownership proof.
      auto rc=call();
      auto& e=owned_event(rc); auto& s=sb.lookup(producer);
      Why reason=Why::producer_unknown;
      if (s.handle==producer && s.scope.known() && e.handle==h && e.alive && rc==0 && ordinary) {
        if (!e.scope.known()) e.scope=s.scope;
        reason=!(e.scope==s.scope) ? Why::producer_scope_mismatch :
            s.communication ? Why::producer_is_communication : Why::bound;
      }
      update(e,rc,reason,s.epoch);
      if (wait_enabled && rc==0 && ordinary && e.handle==h && e.alive && s.handle==producer && e.scope==s.scope) {
        if (s.communication && s.last_collective.key) {
          e.source=s.last_collective;
        } else if (s.wait_owner==std::this_thread::get_id()) {
          e.source=s.incoming;
          if (armed) s.incoming={};
        }
      }
      return rc;
    }
    std::lock_guard<std::mutex> g(eb.lock);
    auto rc=call();
    auto& e=owned_event(rc);
    if (e.handle==h && e.alive && rc==0 && ordinary &&
        (e.interested || ((shadow_enabled || wait_enabled) && armed)) && !e.scope.known())
      e.scope=default_scope();
    uint64_t epoch=0;
    const auto reason=e.scope.known() ? producer_status(producer,e.scope,&epoch) : Why::cold_scope;
    update(e,rc,reason,epoch);
    if (wait_enabled && e.recorded) {
      auto& caller=thread_state();
      if (caller.implicit_stream==producer && caller.implicit_scope==e.scope) {
        e.source=caller.implicit;
        if (armed) caller.implicit={};
      }
    }
    return rc;
  }
 private:
  void propagate_wait(const Event& e,Handle h,Handle consumer,bool ordinary,int rc,Stream* stream) {
    if (!wait_enabled || rc!=0 || !ordinary || e.handle!=h || !e.alive || !e.scope.known()
        || (!e.source.key && !e.source.ambiguous) || e.producer==consumer) return;
    auto source=e.source;
    if (!source.started) source.started=monotonic_ns();
    // A completed operation is never reactivated. Preserve a wait observed
    // during its live generation across the subsequent compute-to-CCL bridge.
    if ((retain_collective_wait || pp_sequence(source.key.op)) && source.active())
      source.pending_wait_observed=true;
    if (consumer<=2) {
      auto& caller=thread_state();
      if (!(caller.implicit_scope==e.scope) || caller.implicit_stream!=consumer) {
        caller.implicit_scope=e.scope;
        caller.implicit_stream=consumer;
        caller.implicit={};
      }
      if (raw_links && e.producer>2 && retain_collective_wait &&
          source.key && !source.ambiguous && source.generation &&
          e.producer_epoch && !pp_sequence(source.key.op)) {
        // Real EventRecord on the producer stream followed by a successful
        // wait on this thread. Keep historical identity if completion raced
        // ahead. Do not synthesize pending evidence from completed work.
        auto& slot=operation(source.key.comm,source.key.op);
        if (source.active()) {
          source.event_link=true;
        } else {
          std::lock_guard<std::mutex> guard(slot.lock);
          if (slot.matches(source.key.comm,source.key.op) && slot.finished &&
              slot.member==source.key.rank && slot.incarnation==source.generation)
              source.event_link=true;
        }
        if (source.event_link) remember_work(source,consumer,e.scope,0);
      }
      caller.implicit.merge(source);
    } else if (stream->handle==consumer && stream->scope==e.scope) {
      if (stream->wait_owner!=std::this_thread::get_id()) stream->incoming={};
      stream->wait_owner=std::this_thread::get_id();
      stream->incoming.merge(source);
    }
  }

 public:
  template<class F> auto wait(Handle consumer, Handle h, bool ordinary, F call,
                             uint64_t submission=0,bool* implicit_only=nullptr) {
    auto& eb=event(h);
    if (implicit_only && consumer<=2) {
      std::lock_guard<std::mutex> guard(eb.lock);
      // Zero never resolves a Stream entry. For aliases 1/2, a creation
      // publishes the sticky bit before making any such entry visible.
      if (!consumer || !(registered_implicit_handles.load(std::memory_order_acquire)&(1u<<consumer))) {
        auto& e=eb.lookup(h);
        const auto rc=call();
        ++waits;
        propagate_wait(e,h,consumer,ordinary,rc,nullptr);
        *implicit_only=true;
        return rc;
      }
    }
    auto& sb=stream(consumer);
    std::lock_guard<std::mutex> event_guard(eb.lock), stream_guard(sb.lock);
    auto& e=eb.lookup(h); auto& s=sb.lookup(consumer);
    const auto rc=call();
    ++waits;
    propagate_wait(e,h,consumer,ordinary,rc,&s);
    if (s.handle!=consumer || !s.scope.known()) return rc;
    Ticket t{};
    if (s.waited) { t.reason=State::ambiguous; t.why=Why::multiple_waits; }
    else if (rc!=0) t.why=Why::failed_wait;
    else if (!ordinary) t.why=Why::nonordinary_wait;
    else if (e.handle!=h) t.why=eb.refused.contains(h) ? Why::event_capacity : Why::event_unknown;
    else if (!e.alive) t.why=Why::event_destroyed;
    else if (submission && e.mixed_submission==submission && e.shadow &&
             consumer>2 && e.producer!=consumer && e.scope==s.scope) {
      t={h,e.producer,consumer,e.scope,e.generation,State::pending,e.why,e.shadow};
      t.mixed_submission=submission;
    } else if (!e.recorded && e.why==Why::cold_scope) {
      // Carries an interest hint only. Such a ticket can never reach EventQuery.
      t={h,e.producer,consumer,{},e.generation,State::unbound,Why::cold_scope};
    } else if (!e.recorded) t.why=e.why;
    else if (!(s.scope==e.scope)) t.why=Why::event_scope_mismatch;
    else if (consumer<=2) t.why=Why::implicit_consumer;
    else if (e.producer==consumer) t.why=Why::producer_same_stream;
    else t={h,e.producer,consumer,e.scope,e.generation,State::pending,Why::bound,e.shadow};
    s.pending=t; s.waited=true; s.submitter=std::this_thread::get_id();
    return rc;
  }
  void enter(uint64_t comm, uint64_t op, int member, int device, Handle consumer,
             bool published=true,uint64_t submission=0) {
    Ticket t{};
    const OpKey key{comm,op,member};
    auto& o=operation(comm,op);
    const auto epoch=wait_enabled && published ? serial.fetch_add(1,std::memory_order_relaxed) : 0;
    WaitSource device_wait;
    WaitSource host_wait;
    if (wait_enabled) {
      auto& caller=thread_state();
      if (retain_collective_wait) caller.tail={};
      host_wait=caller.host;
      caller.host={};
    }
    if (consumer<=2 && device>=0 && static_cast<size_t>(device)<default_communication.size())
      default_communication[device].store(true,std::memory_order_relaxed);
    {
      auto& bucket=stream(consumer); std::lock_guard<std::mutex> g(bucket.lock);
      auto& s=bucket.lookup(consumer);
      if (s.handle==consumer && s.scope.device==device) {
        s.communication=true;
        if (wait_enabled) {
          if (retain_collective_wait && published && consumer>2 && s.epoch && !pp_sequence(op)) {
            auto& caller=thread_state();
            auto prev=s.last_collective.key;
            if (!prev || prev.comm!=comm || prev.rank!=member || prev.op+1!=op)
              s.first_on_stream=op;
            caller.first=s.first_on_stream;
            caller.epoch=s.epoch;
            caller.tail=key;
          }
          s.last_collective=published ? WaitSource{key,0,false,&o.live,epoch} : WaitSource{};
          if (s.wait_owner==std::this_thread::get_id()) device_wait=s.incoming;
          s.incoming={};
        }
      }
      if (s.handle!=consumer) t.why=bucket.refused.contains(consumer) ? Why::consumer_capacity : Why::consumer_unknown;
      else if (!s.scope.known()) t.why=Why::consumer_no_scope;
      if (s.handle==consumer && s.waited) {
        if (s.scope.device==device && s.submitter==std::this_thread::get_id() && published)
          t=s.pending;
        else t.why=s.scope.device!=device ? Why::consumer_device_mismatch : Why::other_submitter;
        s.waited=false; // Also clear on dropped or unmatched submissions.
        s.pending={};
      }
    }
    WaitSource direct;
    bool historical=false;
    if (wait_enabled && retain_collective_wait) {
      auto& caller=thread_state();
      const bool p2p=pp_sequence(op);
      const bool mixed=submission && submission==t.mixed_submission &&
          t.shadow && t.why==Why::producer_is_communication;
      const bool isolated=published && submission && !p2p && consumer>2 && t.shadow &&
          !host_wait.key && !host_wait.ambiguous && !device_wait.key && !device_wait.ambiguous;
      if (caller.work.key && !caller.work.ambiguous && caller.work_event &&
          (t.why==Why::bound || mixed) &&
          t.event==caller.work_event && t.generation==caller.work_generation &&
          t.producer==caller.work_stream && t.scope==caller.work_scope) {
        if (raw_links && caller.work.event_link && !p2p && submission && t.shadow) {
          // Native event chains are governed by identity, not the generic
          // wait cache TTL. Check the exact incarnation even for short gaps.
          if (caller.work_submission==submission && caller.work.generation &&
              caller.work.key.comm!=comm && published && !host_wait.ambiguous &&
              !host_wait.key && !device_wait.ambiguous &&
              (!device_wait.key || device_wait.key==caller.work.key)) {
            if (caller.work.active()) direct=caller.work;
            else if (inspect_ticket(caller.work.key,caller.work.generation)==2) {
              historical=true;
              direct=caller.work;
              ++revalidated_links;
            }
          }
        } else if (caller.work.usable()) direct=caller.work;
      }
      if (caller.ordered.key && isolated && mixed && !t.producer &&
          device>=0 && size_t(device)<null_epoch.size() &&
          !caller.work.key && !caller.work.ambiguous && caller.ordered.key.comm!=comm &&
          caller.ordered_device==device && caller.ordered_event==t.event &&
          caller.ordered_generation==t.generation && caller.ordered.started &&
          null_epoch[device].load()==caller.ordered.generation &&
          inspect_ticket(caller.ordered.key,caller.ordered.generation)) {
        direct=caller.ordered;
        historical=true;
        ++ordered_links;
      }
      caller.ordered={};
      if (raw_links && shared_null && consumer<=2 && device>=0 && size_t(device)<null_epoch.size()) {
        null_epoch[device].store(epoch);
        if (!consumer && !submission && published && !p2p) {
          caller.ordered={key,0,false,&o.live,epoch};
          caller.ordered_device=device;
        }
      }
      if (raw_links && submission) {
         ++bridges;
         if (!caller.work.key && !direct.key) ++no_work;
         if (caller.work.ambiguous) ++amb_work;
         if (caller.work.key && !caller.work_event) ++no_event;
         if (direct.key && direct.key.comm!=comm) {
           ++native_bound;
           if (!direct.active()) ++already_done;
         }
      }
      if (p2p && !direct.key && !caller.work.key && !caller.work.ambiguous &&
          caller.branch.key && caller.branch.active() && !caller.branch.ambiguous &&
          caller.branch_event && caller.branch_submission==submission && submission &&
          (t.why==Why::bound || (t.mixed_submission==submission && t.shadow &&
              t.why==Why::producer_is_communication)) &&
          t.event==caller.branch_event && t.generation==caller.branch_generation &&
          t.producer==caller.branch_stream && t.scope==caller.branch_scope)
        direct=caller.branch;
      caller.branch={};caller.branch_event=0;caller.branch_submission=0;
      if (!p2p && published && !historical && direct.active() && !pp_sequence(direct.key.op) &&
          direct.key.comm!=comm && !host_wait.key && !device_wait.ambiguous &&
          (!device_wait.key || device_wait.key==direct.key)) {
        caller.branch=direct; caller.branch_scope=caller.work_scope;
        caller.branch_stream=caller.work_stream;caller.branch_epoch=caller.work_stream_epoch;
        if (shared_null && !caller.work_stream && submission && t.scope.known() &&
            t.scope.device==device && device>=0 && size_t(device)<shared_branches.size()) {
          auto& slot=shared_branches[device];
          std::lock_guard<std::mutex> guard(slot.mutex);
          if (slot.submit<submission) {
            slot.wait=direct; slot.scope=t.scope; slot.submit=submission;
          }
          caller.branch={};
        }
      }
      caller.work={}; caller.work_event=0;
    }
    if (!published) return;
    if (t.mixed_submission && t.mixed_submission!=submission) t={};
    if ((t.why==Why::cold_scope || (shadow_enabled && t.why==Why::bound)) && t.event) {
      auto& eb=event(t.event); std::lock_guard<std::mutex> guard(eb.lock);
      auto& e=eb.lookup(t.event);
      if (e.handle==t.event && e.alive && e.generation==t.generation) {
        e.interested=true;
        if (t.why==Why::bound) e.learned_bridge=true;
      }
    }
#ifdef HANDOFF_PRODUCTION
    ++enters;
#else
    const uint64_t ordinal=++enters;
#endif
    {
      std::lock_guard<std::mutex> g(o.lock);
      const bool same=o.matches(comm,op);
      const bool duplicate=o.retire_moved(comm,op,false);
      if (same || duplicate) { t.reason=State::ambiguous; t.why=Why::duplicate_op; }
      if (!same && o.present && o.ticket.reason==State::pending && (o.ticket.shadow || o.ticket.producer_ready)) {
        // Only immutable shadow evidence is safe to move out of the direct
        // slot. Original event handles can have been recorded again already.
        const bool retired=o.preserve();
        if (o.ticket.mixed_submission) {
          ++mixed_collision_relocations;
          if (retired) ++mixed_collision_retirements;
        } else {
          ++ordinary_collision_relocations;
          if (retired) ++ordinary_collision_retirements;
        }
      }
      if (!same && o.active) o.move_receipt();
      else o.retire(false);
      o.comm=comm; o.op=op; o.member=member; o.ticket=t; o.present=true;
      o.active=t.why!=Why::duplicate_op;
      o.incarnation=o.active ? epoch : 0;
      o.finished=false;
      if (wait_enabled) o.live.store(o.active ? epoch : 0,std::memory_order_release);
    }
    if (wait_enabled && t.why!=Why::duplicate_op) {
      if (direct.key && (!device_wait.key || direct.key==device_wait.key)) device_wait=direct;
      if (host_wait.key && device_wait.key && !(host_wait.key==device_wait.key)) {
        // Both events exist, but this bounded witness cannot separate the
        // two independent sources. Do not emit an assumed primary edge.
        host_wait={}; device_wait={};
      }
      if (host_wait.key) report(host_wait,key,true);
      else report(device_wait,key,false,historical);
    }
    if (t.reason==State::pending) {
      if (t.mixed_submission) ++mixed_shadow_bound;
      else ++bound;
    }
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
  // Metadata only. Never wait for a device query or inherit a displaced slot.
  // 1 live, 2 completed, 0 ambiguous, busy, discarded, reset or evicted.
  int inspect_ticket(OpKey key, uint64_t& id, const uint64_t* publish=nullptr) {
    if (!key || !wait_enabled || unsupported.load(std::memory_order_relaxed)) return 0;
    auto& o=operation(key.comm,key.op);
    std::unique_lock<std::mutex> guard(o.lock,std::try_to_lock);
    if (!guard.owns_lock() || !o.matches(key.comm,key.op) || o.member!=key.rank ||
        !o.incarnation || (id && id!=o.incarnation)) return 0;
    id=o.incarnation;
    if (publish && id<done_bit && (o.active || o.finished)) {
      auto* page=dp_page.load();
      if (page && page->valid) {
        auto& s=page->slots[key.op%63];
        if (!s.busy.test_and_set()) {
          uint64_t prev=s.id.exchange(0);
          if (prev && !(prev&done_bit)) ++page->collisions;
          s.comm=key.comm; s.op=key.op; s.member=key.rank;
          s.first=publish[3]; s.stream=publish[4];
          if (o.active) o.receipt=&s.id;
          s.id.store(o.finished ? id|done_bit : id);
          s.busy.clear();
        }
      }
    }
    if (o.finished) return 2;
    return o.active && o.live.load(std::memory_order_acquire)==id ? 1 : 0;
  }
  void discard(uint64_t comm, uint64_t op) {
    auto& o=operation(comm,op); std::lock_guard<std::mutex> g(o.lock);
    if (o.matches(comm,op)) {
      o.finished=false;
      o.retire(false);
      o.ticket.reason=State::unsupported;
      o.ticket.shadow.release();
      o.active=false;
      o.live.store(0,std::memory_order_release);
    } else {
      o.retire_moved(comm,op,false);
      if (auto* ticket=o.retained(comm,op)) {
        ticket->reason=State::unsupported;
        ticket->shadow.release();
      }
    }
  }
  std::atomic<uint64_t> bridges{},no_work{},amb_work{},no_event{},native_bound{},already_done{};
  void complete(uint64_t comm,uint64_t op) {
    auto& o=operation(comm,op); std::lock_guard<std::mutex> g(o.lock);
    Ticket* ticket=nullptr;
    if (o.matches(comm,op)) {
      o.retire(true);
      o.finished=o.active || o.finished;
      o.active=false;
      o.live.store(0,std::memory_order_release);
      ticket=&o.ticket;
    } else {
      o.retire_moved(comm,op,true);
      ticket=o.retained(comm,op);
    }
    if (ticket && ticket->shadow) {
      ticket->producer_ready=true;
      ticket->shadow.release();
    }
  }
  OpKey event_source(Handle h) {
    if (!wait_enabled) return {};
    auto& bucket=event(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& e=bucket.lookup(h);
    return e.handle==h && e.alive && !e.source.ambiguous ? e.source.key : OpKey{};
  }
  OpKey stream_source(Handle h) {
    if (!wait_enabled || h<=2) return {};
    auto& bucket=stream(h); std::lock_guard<std::mutex> g(bucket.lock);
    auto& s=bucket.lookup(h);
    if (s.handle!=h || !s.scope.known()) return {};
    return s.communication ? s.last_collective.key : (s.incoming.ambiguous ? OpKey{} : s.incoming.key);
  }
  void observe_pp_device_barrier(OpKey source, OpKey consumer, uint64_t started) {
    if (wait_enabled && pp_sequence(source.op))
      report({source,started,false},consumer,true);
  }

  void host_synchronized(OpKey source,uint64_t started) {
    if (wait_enabled && source && started) thread_state().host.merge({source,started,false});
  }
  // Only a known implicit stream can be handled here. The entry is
  // immutable under this lock and merge never executes an external API.
  bool try_implicit_wait(OpKey source,Handle consumer,Scope sc,uint64_t started) {
    if (!wait_enabled || !source || consumer>2 || !sc.known() || !started) return false;
    auto& slot=operation(source.comm,source.op);
    std::unique_lock<std::mutex> guard(slot.lock,std::try_to_lock);
    if (!guard.owns_lock() || !slot.matches(source.comm,source.op) ||
        !slot.active || slot.member!=source.rank) return false;
    const auto generation=slot.live.load(std::memory_order_acquire);
    if (!generation) return false;
    merge_implicit(source,consumer,sc,started,slot,generation);
    return true;
  }
  // Receipt for a consecutive run on one explicit communication stream.
  bool last_queue(uint64_t* result) {
    if (!result || !retain_collective_wait || unsupported.load(std::memory_order_relaxed)) return false;
    const auto& caller=thread_state();
    if (!caller.tail) return false;
    result[0]=caller.tail.comm; result[1]=caller.tail.op; result[2]=caller.tail.rank;
    result[3]=caller.first; result[4]=caller.epoch;
    return true;
  }
  void remember_work(WaitSource proof,Handle stream,Scope scope,uint64_t epoch) {
    if (!retain_collective_wait || pp_sequence(proof.key.op)) return;
    auto& caller=thread_state();
    caller.work.merge(proof);
    caller.work_stream=stream;
    caller.work_scope=scope;
    caller.work_stream_epoch=epoch;
    caller.work_submission=0;
    caller.work_event=0;
  }
  void merge_implicit(OpKey source,Handle consumer,Scope scope,uint64_t started,
                      Operation& slot,uint64_t generation) {
    auto& caller=thread_state();
    if (!(caller.implicit_scope==scope) || caller.implicit_stream!=consumer) {
      caller.implicit_scope=scope;
      caller.implicit_stream=consumer;
      caller.implicit={};
    }
    WaitSource proof{source,started,false,&slot.live,generation,retain_collective_wait || pp_sequence(source.op)};
    caller.implicit.merge(proof);
    remember_work(proof,consumer,scope,0);
  }
  template<class ResolveConsumer>
  WorkWaitResult work_waited_target(OpKey source,ResolveConsumer resolve_consumer,uint64_t started,bool host,
                                    uint64_t expected_generation=0,uint64_t* observed_generation=nullptr) {
    if (!wait_enabled || !source || !started) return WorkWaitResult::inactive;
    if (host) { host_synchronized(source,started); return WorkWaitResult::observed; }
    auto& operation_state=operation(source.comm,source.op);
    const auto generation=operation_state.live.load(std::memory_order_acquire);
    if (!generation || (expected_generation && generation!=expected_generation) || !active(source))
      return WorkWaitResult::inactive;
    const auto [consumer,scope]=resolve_consumer();
    if (operation_state.live.load(std::memory_order_acquire)!=generation) return WorkWaitResult::stale;
    if (observed_generation) *observed_generation=generation;
    if (!scope.known()) return WorkWaitResult::unbound;
    if (consumer<=2) {
      merge_implicit(source,consumer,scope,started,operation_state,generation);
      return WorkWaitResult::observed;
    }
    WaitSource proof{source,started,false,&operation_state.live,generation,retain_collective_wait || pp_sequence(source.op)};
    auto& bucket=stream(consumer); std::lock_guard<std::mutex> g(bucket.lock);
    auto& s=bucket.lookup(consumer);
    if (s.handle!=consumer || !(s.scope==scope)) return WorkWaitResult::unbound;
    if (s.wait_owner!=std::this_thread::get_id()) s.incoming={};
    s.wait_owner=std::this_thread::get_id();
    s.incoming.merge(proof);
    remember_work(proof,consumer,scope,s.epoch);
    return WorkWaitResult::observed;
  }
  template<class ResolveScope>
  void work_waited_lazy(OpKey source,Handle consumer,ResolveScope resolve_scope,uint64_t started,bool host) {
    work_waited_target(source,[&] { return WorkWaitTarget{consumer,resolve_scope()}; },started,host);
  }
  void work_waited(OpKey source,Handle consumer,Scope scope,uint64_t started,bool host) {
    work_waited_lazy(source,consumer,[scope] { return scope; },started,host);
  }
  size_t drain(WaitEdge* output,size_t capacity) {
    if (!wait_enabled || !output || !capacity) return 0;
    std::lock_guard<std::mutex> g(edge_lock);
    return drain_locked(output,capacity);
  }
  size_t wait_for_edges(WaitEdge* output,size_t capacity) {
    if (!wait_enabled || !output || !capacity) return 0;
    std::unique_lock<std::mutex> lock(edge_lock);
    edge_ready.wait(lock,[this] { return edge_size || edge_relay_closed; });
    if (!edge_size) return 0;
    ++wait_relay_batches;
    return drain_locked(output,capacity);
  }
  void close_edge_relay() {
    {
      std::lock_guard<std::mutex> lock(edge_lock);
      edge_relay_closed=true;
    }
    edge_ready.notify_all();
  }
  template<class F> Answer query(uint64_t comm, uint64_t op, uint64_t expected, F driver,
                                bool shadow_only=false) {
    ++queries;
    std::shared_lock<std::shared_mutex> active(query_gate);
    if (unsupported.load(std::memory_order_relaxed)) return {State::unsupported,0};
    auto& o=operation(comm,op); std::lock_guard<std::mutex> op_guard(o.lock);
    auto* ticket=o.matches(comm,op) ? &o.ticket : shadow_only ? o.retained(comm,op) : nullptr;
    if (!ticket) return {State::unbound,0};
    auto& t=*ticket;
    if (t.reason!=State::pending) return {t.reason,0};
    if (t.mixed_submission && !shadow_only) return {State::unbound,0};
    if (expected && expected!=t.generation) return {State::stale,t.generation};
    if (t.producer_ready) {
      if (t.mixed_submission) ++mixed_shadow_latches;
      return {State::ready,t.generation};
    }
    if (t.shadow) {
      ++native_queries;
      ++shadow_queries;
      if (t.mixed_submission) ++mixed_shadow_queries;
      const auto result=driver(t.scope,t.shadow.handle());
      if (result==State::ready) {
        t.producer_ready=true;
        t.shadow.release();
      }
      return {result,t.generation};
    }
    if (shadow_only) return {State::unbound,0};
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
