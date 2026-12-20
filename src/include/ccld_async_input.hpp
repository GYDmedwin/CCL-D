#pragma once
// Host-only implementation. Never query, retain or record into the application's event.
// Bound a consumer stream interval with two private, non-timing events.
#ifdef CCLD_HOST_INPUT
#include <memory>
#include <array>
#include <new>
namespace ccld_async {
using ccld_input::readClock;
static constexpr uint64_t busy = ~uint64_t(0);
struct Pair {
  std::atomic<uint64_t> key{0};
  hipEvent_t prior{}, after{};
  bool prefix{};
  unsigned source{};
  ~Pair() {
    if (prior) hipEventDestroy(prior);
    if (after) hipEventDestroy(after);
  }
  bool init(bool both=true) {
    return (!both || prior || hipEventCreateWithFlags(&prior,hipEventDisableTiming)==hipSuccess) &&
           (after || hipEventCreateWithFlags(&after,hipEventDisableTiming)==hipSuccess);
  }
};
struct Pool {
  // The lifetime is measured in RCCL submissions, not in calls to HIP.
  // One spare cell for a possible next wait, in addition to all frames.
  CcldBudgetCharge charge;
  unsigned capacity{};
  std::atomic<uint64_t> index{0};
  std::atomic<uint64_t> direct{0}, defaultStream{0};
  std::atomic<uint64_t> issued{0}, superseded{0}, failed{0}, linked{0};
  std::atomic<uint64_t> invalidated{0}, unobserved{0};
  std::atomic<uint64_t> nonce{1};
  std::unique_ptr<Pair[]> slot;
  bool init(CcldProcessBudget& budget, unsigned frames) {
    capacity=frames+1;
    if (!charge.claim(budget,sizeof(Pool)+capacity*sizeof(Pair))) return false;
    slot.reset(new (std::nothrow) Pair[capacity]);
    return bool(slot);
  }
};
struct Trace {
  uint64_t id{}, queued{}, head{}, pending{}, ready{};
  bool prefix{};
  unsigned source{};
  void sample(Pool* pool) {
    if (!id || ready || !pool) return;
    auto& pair=pool->slot[id%pool->capacity];
    uint64_t want=id;
    if (!pair.key.compare_exchange_strong(want,busy,std::memory_order_acquire)) {
      ++pool->invalidated;
      id=0;
      return;
    }
    prefix=pair.prefix;
    source=pair.source;
    if (!head && !prefix) {
      const auto before=readClock(CLOCK_MONOTONIC);
      const auto status=hipEventQuery(pair.prior);
      if (status==hipSuccess) head=readClock(CLOCK_MONOTONIC);
      else if (status==hipErrorNotReady) queued=before;
      else id=0;
    }
    if (id && (head || prefix)) {
      const auto before=readClock(CLOCK_MONOTONIC);
      const auto status=hipEventQuery(pair.after);
      if (status==hipSuccess) ready=readClock(CLOCK_MONOTONIC);
      else if (status==hipErrorNotReady) pending=before;
      else id=0;
    }
    pair.key.store(id,std::memory_order_release);
  }
  void emit(CcldLogEvent& e) const {
    if (!id || e.nowNs < e.startNs) return;
    // The Ring layout string and its NUL stay intact at offset 0.
    const uint64_t words[]={e.seq ^ e.hash ^ e.startNs,queued,prefix ? e.startNs : head,pending,ready};
    static_assert(sizeof(words)+24==sizeof(e.reason),"shadow wire size");
    const char* mark=prefix ? "hipPv1\0" :
      source==1 ? "hipWv2R" : source==2 ? "hipWv2B" : "hipWv1\0";
    memcpy(e.reason+16,mark,8);
    memcpy(e.reason+24,words,sizeof(words));
  }
};
struct Link {
  hipStream_t stream{};
  std::weak_ptr<Pool> pool;
  uint64_t ticket{}, epoch{};
  pid_t pid{};
};
// Only the immediately preceding successful application record on this
// thread can supply source evidence. Never dereference an event handle.
// Hash collisions and rerecords invalidate a possible match conservatively.
struct Source {
  uintptr_t handle{};
  uint64_t revision{};
  pid_t pid{};
  unsigned state{};
};
static std::atomic<uint64_t> revisions[4096]{};
static auto& revision(uintptr_t handle) {
  return revisions[((handle>>4)^(handle>>16)) % 4096];
}
struct Threads {
  Source source{};
  Link links[16];
  unsigned cursor{};
  bool nested{};
  Link* find(hipStream_t s) {
    for (auto& p:links) if (s==p.stream) return &p;
    return nullptr;
  }
};
static thread_local Threads tls;
template<class F> static hipError_t record(F call, hipEvent_t event, hipStream_t stream) {
  if (!call) return hipErrorNotSupported;
  if (tls.nested || !event || !ccld_input::observers.load(std::memory_order_acquire))
    return call(event,stream);
  const int saved=errno;
  tls.nested=true;
  tls.source={};
  const auto handle=reinterpret_cast<uintptr_t>(event);
  auto& rev=revision(handle);
  const uint64_t begin=rev.fetch_add(1,std::memory_order_acq_rel)+1;
  unsigned state=0;
  hipStreamCaptureStatus capture;
  if (tls.cursor && hipStreamIsCapturing(stream,&capture)==hipSuccess &&
      capture==hipStreamCaptureStatusNone) {
    const hipError_t q=hipStreamQuery(stream);
    if (q==hipSuccess || q==hipErrorNotReady) state=q==hipSuccess ? 1u : 2u;
  }
  errno=saved;
  const auto rc=call(event,stream);
  const int result=errno;
  const uint64_t end=rev.fetch_add(1,std::memory_order_acq_rel)+1;
  if (end && end==begin+1 && state && rc==hipSuccess)
    tls.source=Source{handle,end,getpid(),state};
  tls.nested=false;
  errno=result;
  return rc;
}

// Use the first actual submission to learn each destination. The TLS map
// holds no communicator pointers. A subsequent use must match the same pool.
static uint64_t paired(const std::shared_ptr<Pool>& pool, hipStream_t stream, bool eligible) {
  if (!stream || !ccld_input::observers.load(std::memory_order_acquire)) return 0;
  auto* p=tls.find(stream);
  if (!p) {
    if (!eligible || !pool) return 0;
    p=&tls.links[tls.cursor++%16];
    p->stream=stream;
    p->ticket=0;
  }
  auto tag=p->ticket;
  p->ticket=0;
  if (!pool || !eligible) return 0;
  if (p->pool.lock()!=pool || p->pid!=getpid()) {
    ++pool->unobserved;
    p->pool=pool;
    p->pid=getpid();
    return 0;
  }
  if (!tag || p->epoch!=pool->nonce.load(std::memory_order_acquire)) {
    ++pool->unobserved;
    return 0;
  }
  // Reject cross-thread collisions even if a stream handle happens to match.
  uint64_t index=pool->index.load(std::memory_order_acquire);
  if (tag%pool->capacity!=index%pool->capacity ||
      !pool->index.compare_exchange_strong(index,index+1,std::memory_order_acq_rel)) {
    ++pool->unobserved;
    return 0;
  }
  ++pool->linked;
  return tag;
}
// Some collectives launch directly on the producer (including stream 0).
// Capture the previous stream prefix only. No upstream identity is implied.
// The event goes on the exact submission stream, never on an auxiliary stream.
static uint64_t take(const std::shared_ptr<Pool>& pool, hipStream_t stream, bool eligible) {
  tls.source={};
  const auto ticket=paired(pool,stream,eligible);
  if (ticket || !eligible || !pool || tls.nested ||
      !ccld_input::observers.load(std::memory_order_acquire)) return ticket;
  if (!stream) ++pool->defaultStream;
  const int saved=errno;
  tls.nested=true;
  hipStreamCaptureStatus cap;
  uint64_t token=0;
  if (hipStreamIsCapturing(stream,&cap)==hipSuccess && cap==hipStreamCaptureStatusNone) {
    const auto epoch=pool->nonce.fetch_add(1,std::memory_order_acq_rel)+1;
    const uint64_t cell=pool->index.fetch_add(1,std::memory_order_relaxed)%pool->capacity;
    auto& pair=pool->slot[cell];
    auto want=pair.key.load(std::memory_order_relaxed);
    if (epoch && epoch < busy/pool->capacity && want!=busy &&
        pair.key.compare_exchange_strong(want,busy,std::memory_order_acquire)) {
      if (pair.init(false) && hipEventRecord(pair.after,stream)==hipSuccess) {
        token=epoch*pool->capacity+cell;
        pair.prefix=true;
        pair.source=0;
        ++pool->direct;
      }
      pair.key.store(token,std::memory_order_release);
    }
  }
  if (!token) ++pool->failed;
  tls.nested=false;
  errno=saved;
  return token;
}
template<class F> static hipError_t wait(F call,hipStream_t s,hipEvent_t e,unsigned flags) {
  if (!call) return hipErrorNotSupported;
  const auto source=tls.source;
  tls.source={};
  if (!s || !ccld_input::observers.load(std::memory_order_acquire) || tls.nested)
    return call(s,e,flags);
  Link* p=tls.find(s);
  if (!p) return call(s,e,flags);
  const auto prev=p->ticket;
  p->ticket=0;
  auto pool=p->pool.lock();
  if (!pool || p->pid!=getpid()) return call(s,e,flags);
  const int saved=errno;
  tls.nested=true;
  const auto epoch=pool->nonce.fetch_add(1,std::memory_order_acq_rel)+1;
  hipStreamCaptureStatus capture;
  const bool safe=flags==0 && e && hipStreamIsCapturing(s,&capture)==hipSuccess &&
                  capture==hipStreamCaptureStatusNone;
  ++pool->issued;
  if (prev) ++pool->superseded;
  const uint64_t cell=pool->index.load(std::memory_order_acquire)%pool->capacity;
  const uint64_t tag=epoch<(busy/pool->capacity) ? epoch*pool->capacity+cell : 0;
  auto& pair=pool->slot[cell];
  uint64_t want=pair.key.load(std::memory_order_relaxed);
  const bool own=safe && tag && tag!=busy && want!=busy &&
    pair.key.compare_exchange_strong(want,busy,std::memory_order_acquire);
  if (own) { pair.prefix=false; pair.source=0; }
  const bool placed=own && pair.init() && hipEventRecord(pair.prior,s)==hipSuccess;
  errno=saved;
  const auto rc=call(s,e,flags);
  const int result=errno;
  if (placed && rc==hipSuccess && hipEventRecord(pair.after,s)==hipSuccess) {
    if (source.state && source.handle==reinterpret_cast<uintptr_t>(e) &&
        source.pid==getpid() && source.revision==revision(source.handle).load(std::memory_order_acquire))
      pair.source=source.state;
    p->ticket=tag;
    p->epoch=epoch;
  }
  if (!p->ticket) ++pool->failed;
  if (own) pair.key.store(p->ticket,std::memory_order_release);
  tls.nested=false;
  errno=result;
  return rc;
}
} // namespace ccld_async
#ifndef CCLD_HOST_MOCK
extern "C" __attribute__((visibility("default"))) hipError_t
hipEventRecord(hipEvent_t e, hipStream_t s) {
  static const auto next=reinterpret_cast<decltype(&hipEventRecord)>(dlsym(RTLD_NEXT,"hipEventRecord"));
  return ccld_async::record(next,e,s);
}
#ifdef CCLD_HIP_EVENT_RECORD_FLAGS
extern "C" __attribute__((visibility("default"))) hipError_t
hipEventRecordWithFlags(hipEvent_t e, hipStream_t s, unsigned flags) {
  static const auto next=reinterpret_cast<decltype(&hipEventRecordWithFlags)>(
      dlsym(RTLD_NEXT,"hipEventRecordWithFlags"));
  if (!next) return hipErrorNotSupported;
  if (flags != 0) {
    ccld_async::tls.source={};
    if (e) ccld_async::revision(reinterpret_cast<uintptr_t>(e)).fetch_add(1,std::memory_order_acq_rel);
    return next(e,s,flags);
  }
  const auto passthrough=+[](hipEvent_t event, hipStream_t stream) {
    return next(event,stream,0u);
  };
  return ccld_async::record(passthrough,e,s);
}
#endif
extern "C" __attribute__((visibility("default"))) hipError_t
hipEventDestroy(hipEvent_t e) {
  static const auto next=reinterpret_cast<decltype(&hipEventDestroy)>(dlsym(RTLD_NEXT,"hipEventDestroy"));
  if (!next) return hipErrorNotSupported;
  if (e) ccld_async::revision(reinterpret_cast<uintptr_t>(e)).fetch_add(1,std::memory_order_acq_rel);
  return next(e);
}
#endif
extern "C" __attribute__((visibility("default"))) hipError_t
hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned flags) {
  static const auto next=reinterpret_cast<decltype(&hipStreamWaitEvent)>(dlsym(RTLD_NEXT,"hipStreamWaitEvent"));
  return ccld_async::wait(next,s,e,flags);
}
#endif
