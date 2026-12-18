#include <new>
#include <vector>
#include "service.hpp"
#include <dlfcn.h>
#ifdef HANDOFF_HIP
#include <cstdlib>
#endif
#if defined(HANDOFF_HIP) && defined(HANDOFF_LAZY_CUDA)
#error "The deferred ownership proof uses CUDA EventRecord semantics"
#endif
#ifdef HANDOFF_HIP
#include <hip/hip_runtime_api.h>
#else
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif

// Nested runtime → public driver calls describe the same API operation. Count only its outer call.
namespace {
thread_local unsigned nesting;
struct Guard { Guard(){++nesting;} ~Guard(){--nesting;} };
handoff::Scope scope(uintptr_t);

bool needs_wait_scope_check([[maybe_unused]] size_t stream) {
#ifdef HANDOFF_HIP
  // HIP can recover an explicit stream's device even after a device switch.
  return stream<=2;
#else
  // CUDA scope() resolves the current context, also for explicit handles.
  return true;
#endif
}

handoff::Scope wait_stream_scope(size_t stream) {
  return scope(stream<=2 ? 0 : stream);
}

struct CapturedWorkWait {
  size_t stream{};
  handoff::Scope scope{};

  bool validate(handoff::Scope* current) const {
    if (needs_wait_scope_check(stream)) {
      if (!(scope==wait_stream_scope(stream))) return false;
      if (current) *current=scope;
    } else if (current) {
      *current=wait_stream_scope(stream);
    }
    return true;
  }
};

struct WorkWaitCapture {
  unsigned depth{};
  bool seen{};
  bool ambiguous{};
  size_t stream{};
  handoff::Scope wait_scope{};

  void begin() {
    if (depth++ == 0) {
      seen=false;
      ambiguous=false;
    } else {
      // A nested wait may refer to a different Work. Neither span can use
      // the enclosing capture as proof of its consumer stream.
      ambiguous=true;
    }
  }
  void observe(size_t consumer) {
    if (!depth || ambiguous) return;
    if (seen && stream!=consumer) {
      ambiguous=true;
      return;
    }
    if (needs_wait_scope_check(consumer)) {
      const auto active_scope=wait_stream_scope(consumer);
      if (!active_scope.known() || (seen && !(wait_scope==active_scope))) {
        ambiguous=true;
        return;
      }
      wait_scope=active_scope;
    }
    stream=consumer;
    seen=true;
  }
  bool extract(CapturedWorkWait* capture) {
    if (!depth || --depth || !capture || !seen || ambiguous) return false;
    *capture={stream,wait_scope};
    return true;
  }
  int end(size_t* consumer) {
    CapturedWorkWait capture;
    if (!extract(consumer ? &capture : nullptr) || !capture.validate(nullptr)) return 0;
    *consumer=capture.stream;
    return 1;
  }
};
thread_local WorkWaitCapture work_wait_capture;
enum FastWorkWaitFlag : unsigned { fast_captured=1,fast_skipped=2,fast_fallback=4,fast_cancelled=8,fast_unbound=16,fast_implicit_wait=64 };
std::atomic<unsigned> fast_work_wait_seen{};
void note_fast_work_wait(FastWorkWaitFlag flag) {
  static thread_local unsigned local_seen;
  if (local_seen & flag) return;
  local_seen|=flag;
  fast_work_wait_seen.fetch_or(flag,std::memory_order_relaxed);
}
template<class T> T next(const char* n) { return reinterpret_cast<T>(dlsym(RTLD_NEXT,n)); }
template<class T> uintptr_t id(T h) { return reinterpret_cast<uintptr_t>(h); }
#ifdef HANDOFF_HIP
using RuntimeError=hipError_t;
using Event=hipEvent_t;
using Stream=hipStream_t;
using Capture=hipStreamCaptureMode;
#else
using RuntimeError=cudaError_t;
using Event=cudaEvent_t;
using Stream=cudaStream_t;
using Capture=cudaStreamCaptureMode;
void* cuda_driver() {
  static void* handle=dlopen("libcuda.so.1",RTLD_LAZY|RTLD_LOCAL);
  return handle;
}
template<class F> F driver(const char* name) {
  auto h=cuda_driver();
  return h ? reinterpret_cast<F>(dlsym(h,name)) : nullptr;
}
#endif
#ifdef HANDOFF_HIP
std::atomic<uint64_t> hip_device_epoch{};
struct HipCurrentDevice {
  uint64_t epoch{};
  int device{-1};
};
thread_local HipCurrentDevice hip_current_device;

RuntimeError set_hip_device(int device) {
  static auto original=next<decltype(&hipSetDevice)>("hipSetDevice");
  if (!original) return static_cast<RuntimeError>(801);
  const auto epoch=hip_device_epoch.load(std::memory_order_acquire);
  Guard guard;
  const auto rc=original(device);
  if (rc==hipSuccess && device>=0) hip_current_device={epoch,device};
  return rc;
}

template<class F> RuntimeError switch_hip_context(F call) {
  // The new context can select a device without calling public hipSetDevice.
  hip_current_device={};
  Guard guard;
  const auto rc=call();
  hip_current_device={};
  return rc;
}

template<class F> RuntimeError retire_hip_context(F call,bool disable_queries) {
  if (disable_queries && !nesting) handoff::tracker().disable_queries();
  Guard guard;
  // Invalidate cached selections in other threads as well as this caller.
  hip_device_epoch.fetch_add(1,std::memory_order_acq_rel);
  const auto rc=call();
  hip_device_epoch.fetch_add(1,std::memory_order_release);
  hip_current_device={};
  return rc;
}

handoff::Scope scope(uintptr_t created_stream) {
  const auto epoch=hip_device_epoch.load(std::memory_order_acquire);
  if (!created_stream && hip_current_device.epoch==epoch && hip_current_device.device>=0)
    return {0,hip_current_device.device,true};
  auto& t=handoff::tracker();
  int dev=-1;
  if (created_stream) {
    using GetStreamDevice=hipError_t(*)(hipStream_t,hipDevice_t*);
    static auto stream_dev=next<GetStreamDevice>("hipStreamGetDevice");
    if (!stream_dev) return {};
    ++t.device_reads;
    auto rc=stream_dev(reinterpret_cast<hipStream_t>(created_stream),&dev);
    t.stream_device.note(rc,dev>=0);
    if (rc==hipSuccess && dev>=0) return {0,dev,true};
    return {};
  }
  static auto get_dev=next<decltype(&hipGetDevice)>("hipGetDevice");
  if (!get_dev) return {};
  ++t.device_reads;
  auto rc=get_dev(&dev);
  t.current_device.note(rc,dev>=0);
  if (rc!=hipSuccess || dev<0) return {};
  hip_current_device={epoch,dev};
  return {0,dev,true};
}
#else
handoff::Scope scope(uintptr_t) {
  int dev=-1;
  CUcontext ctx{};
  static auto get=driver<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
  static auto gd=driver<decltype(&cuCtxGetDevice)>("cuCtxGetDevice");
  if (!get || !gd) return {};
  ++handoff::tracker().context_reads;
  if (get(&ctx)!=CUDA_SUCCESS || !ctx) return {};
  ++handoff::tracker().device_reads;
  if (gd(&dev)!=CUDA_SUCCESS) return {};
  return {id(ctx),dev};
}
#endif
template<class H> handoff::Scope scope_event_created(H) {
#if defined(HANDOFF_LAZY_CUDA) || defined(HANDOFF_HIP)
  return {};
#else
  return scope(0);
#endif
}
template<class H> handoff::Scope scope_stream_created(H stream) {return scope(id(stream));}
handoff::Handle create_shadow(handoff::Scope expected) {
  if (!(scope(0)==expected)) return 0;
#ifdef HANDOFF_HIP
  static auto create=next<decltype(&hipEventCreateWithFlags)>("hipEventCreateWithFlags");
  hipEvent_t shadow{};
  return create && create(&shadow,hipEventDisableTiming)==hipSuccess ? id(shadow) : 0;
#else
  static auto create=driver<decltype(&cuEventCreate)>("cuEventCreate");
  CUevent shadow{};
  return create && create(&shadow,CU_EVENT_DISABLE_TIMING)==CUDA_SUCCESS ? id(shadow) : 0;
#endif
}
bool reclaim_shadow(handoff::Scope s,handoff::Handle h) {
  if(!(scope(0)==s))return false;
#ifdef HANDOFF_HIP
  static auto query=next<decltype(&hipEventQuery)>("hipEventQuery");
  static auto destroy=next<decltype(&hipEventDestroy)>("hipEventDestroy");
  auto e=reinterpret_cast<hipEvent_t>(h);
  return query && destroy && query(e)==hipSuccess && destroy(e)==hipSuccess;
#else
  static auto query=driver<decltype(&cuEventQuery)>("cuEventQuery");
  static auto destroy=driver<decltype(&cuEventDestroy)>("cuEventDestroy_v2");
  auto e=reinterpret_cast<CUevent>(h);
  return query && destroy && query(e)==CUDA_SUCCESS && destroy(e)==CUDA_SUCCESS;
#endif
}
template<class F,class R> auto note_record(uintptr_t event,uintptr_t producer,bool ordinary,F call,R record_shadow) {
  auto& t=handoff::tracker();
  auto anchor=[&](handoff::Scope sc) { return t.anchor(sc,create_shadow,record_shadow,reclaim_shadow); };
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
  const auto policy=handoff::record_policy();
  return t.record_deferred(event,producer,ordinary,call,[]{ return scope(0); },
                           anchor,policy.in_scope,policy.submission,policy.allow_shadow);
#else
  const bool shadow_allowed=handoff::shadow_record_allowed();
  const bool in_scope=handoff::in_submission_scope();
#if defined(HANDOFF_LAZY_CUDA) || defined(HANDOFF_HIP)
  return t.record_deferred(event,producer,ordinary,call,[]{ return scope(0); },
                           anchor,in_scope,handoff::pre_submit_id(),shadow_allowed);
#else
  if (in_scope)
    return t.record_deferred(event,producer,ordinary,call,[]{ return scope(0); },
                             anchor,true,handoff::pre_submit_id(),shadow_allowed);
  return t.record(event,producer,ordinary,call,anchor,false,shadow_allowed);
#endif
#endif
}
#ifdef HANDOFF_HIP
handoff::HotCount private_tracked{},private_bypassed{},private_failed{};

RuntimeError hip_record(Event event,Stream stream,bool bypass_tracker) {
  static auto original=next<decltype(&hipEventRecord)>("hipEventRecord");
  if (!original) return static_cast<RuntimeError>(801);
  if (nesting) return original(event,stream);
  Guard guard;
  if (bypass_tracker) return original(event,stream);
  return note_record(id(event),id(stream),true,[&]{ return original(event,stream); },
                     [&](uintptr_t shadow) {
                       return original(reinterpret_cast<Event>(shadow),stream)==hipSuccess;
                     });
}

bool private_completion_bypass() {
  static const bool bypass=[] {
    const char* value=std::getenv("CCLD_PRIVATE_COMPLETION_BYPASS");
    return value && value[0]=='1' && value[1]=='\0';
  }();
  return bypass;
}
#endif
}
namespace handoff {
unsigned fast_work_wait_flags() { return fast_work_wait_seen.load(std::memory_order_relaxed); }
#ifdef HANDOFF_HIP
PrivateCompletionCounts private_completion_counts() {
  return {private_tracked.load(std::memory_order_relaxed),
          private_bypassed.load(std::memory_order_relaxed),
          private_failed.load(std::memory_order_relaxed)};
}
#endif
State probe(Scope sc, Handle event) {
  Guard guard;
#ifdef HANDOFF_HIP
  static auto query=next<decltype(&hipEventQuery)>("hipEventQuery");
  if (!sc.runtime_device || !sc.known() || !query || set_hip_device(sc.device)!=hipSuccess)
    return State::unknown;
  ++tracker().actual_native_queries;
  auto rc=query(reinterpret_cast<hipEvent_t>(event));
  return rc==hipSuccess ? State::ready : rc==hipErrorNotReady ? State::pending : State::unknown;
#else
  static auto push=driver<decltype(&cuCtxPushCurrent)>("cuCtxPushCurrent_v2");
  static auto pop=driver<decltype(&cuCtxPopCurrent)>("cuCtxPopCurrent_v2");
  static auto query=driver<decltype(&cuEventQuery)>("cuEventQuery");
  CUcontext previous{};
  if (!push || !pop || !query || push(reinterpret_cast<CUcontext>(sc.context))!=CUDA_SUCCESS) return State::unknown;
  ++tracker().actual_native_queries;
  auto rc=query(reinterpret_cast<CUevent>(event));
  if (pop(&previous)!=CUDA_SUCCESS) return State::unknown;
  return rc==CUDA_SUCCESS ? State::ready : rc==CUDA_ERROR_NOT_READY ? State::pending : State::unknown;
#endif
}
}

extern "C" void ccldPassiveBeginWorkWait() { work_wait_capture.begin(); }
extern "C" int ccldPassiveEndWorkWait(size_t* stream) { return work_wait_capture.end(stream); }
extern "C" uint64_t ccldPassiveBeginTimedWorkWait() {
  work_wait_capture.begin();
  return handoff::monotonic_ns();
}
#ifdef HANDOFF_HIP
// Under the GIL, never enter HIP or block on a lock.
// A miss preserves the entire capture for the normal finish path.
extern "C" int ccldPassiveTryFinishImplicitWait(uint64_t comm,uint64_t op,int rank,uint64_t began) {
  const auto& capture=work_wait_capture;
  if (!began || capture.depth!=1 || !capture.seen || capture.ambiguous || capture.stream>2) return 0;
  const auto& selected=hip_current_device;
  if (selected.device<0 || selected.epoch!=hip_device_epoch.load(std::memory_order_acquire) ||
      !(capture.wait_scope==handoff::Scope{0,selected.device,true})) return 0;
  if (!handoff::tracker().try_implicit_wait({comm,op,rank},capture.stream,capture.wait_scope,began))
    return 0;
  CapturedWorkWait consumed;
  if (!work_wait_capture.extract(&consumed)) return 0;
  note_fast_work_wait(fast_captured);
  return 1;
}
#endif
// Returns a live source generation only when Python must resolve the consumer stream.
extern "C" uint64_t ccldPassiveFinishTimedWorkWait(uint64_t comm,uint64_t op,int rank,uint64_t began,int succeeded) {
  if (!succeeded) {
    work_wait_capture.extract(nullptr);
    note_fast_work_wait(fast_cancelled);
    return 0;
  }
  CapturedWorkWait capture;
  const bool found=work_wait_capture.extract(&capture);
  bool fallback=false;
  uint64_t generation=0;
  const auto result=handoff::tracker().work_waited_target({comm,op,rank},[&] {
    Guard guard;
    handoff::Scope active{};
    fallback=!found || !capture.validate(&active);
    return handoff::WorkWaitTarget{capture.stream,active};
  },began,false,0,&generation);
  if (result==handoff::WorkWaitResult::inactive) note_fast_work_wait(fast_skipped);
  else if (result==handoff::WorkWaitResult::observed) note_fast_work_wait(fast_captured);
  else if (result==handoff::WorkWaitResult::unbound && fallback) {
    note_fast_work_wait(fast_fallback);
    return generation;
  } else note_fast_work_wait(fast_unbound);
  return 0;
}
extern "C" void ccldPassiveReportTimedWorkWaitFallback(uint64_t comm,uint64_t op,int rank,uintptr_t stream,
                                                       uint64_t began,uint64_t generation) {
  if (!generation) return;
  Guard guard;
  handoff::tracker().work_waited_target({comm,op,rank},[&] {
    return handoff::WorkWaitTarget{stream,wait_stream_scope(stream)};
  },began,false,generation);
}
extern "C" void ccldPassiveWorkWaited(uint64_t comm,uint64_t op,int rank,uintptr_t stream,
                                        uint64_t began,int host) {
  Guard guard;
  handoff::tracker().work_waited_lazy({comm,op,rank},stream,[stream] { return wait_stream_scope(stream); },
                                     began,host!=0);
}

namespace {
template<class F>
auto tracked_stream_wait(uintptr_t consumer,uintptr_t event,bool ordinary,F call) {
  auto& tracker=handoff::tracker();
#ifdef HANDOFF_HIP
  if (consumer<=2) {
    static const bool enabled=[] {
      const char* value=std::getenv("CCLD_HANDOFF_IMPLICIT_WAIT_FAST_PATH");
      return value && value[0]=='1' && value[1]=='\0';
    }();
    if (enabled) {
      bool implicit_only=false;
      const auto rc=tracker.wait(consumer,event,ordinary,call,handoff::submission_id(),&implicit_only);
      if (implicit_only) note_fast_work_wait(fast_implicit_wait);
      return rc;
    }
  }
#endif
  return tracker.wait(consumer,event,ordinary,call,handoff::submission_id());
}
}

// This is ordinary ELF symbol interposition on documented dynamic entry points.
// A missing optional alias is forwarded as an unsupported API (801 on CUDA/HIP).
#define FORWARD(F, ARGS) \
  static auto original=next<decltype(&F)>(#F); \
  if (!original) return static_cast<decltype(original ARGS)>(801); \
  if (nesting) return original ARGS; Guard guard
#define CREATE(F,R,ARGS,CALL,KIND) \
  extern "C" R F ARGS { FORWARD(F,CALL); auto rc=original CALL; \
  if (rc==0 && out && *out) handoff::tracker().KIND(id(*out),scope_##KIND(*out)); return rc; }
#define RECORD(F,R,ARGS,CALL,ORDINARY) \
  extern "C" R F ARGS { FORWARD(F,CALL); \
  return note_record(id(e),id(s),ORDINARY,[&]{return original CALL;},[&](uintptr_t shadow) { \
    e=reinterpret_cast<decltype(e)>(shadow); return original CALL==0; }); }
#define WAIT(F,R,ARGS,CALL) \
  extern "C" R F ARGS { FORWARD(F,CALL); \
  auto rc=tracked_stream_wait(id(s),id(e),flags==0,[&]{return original CALL;}); \
  if (rc==0) work_wait_capture.observe(id(s)); \
  return rc; }
#define DESTROY(F,R,T,METHOD) \
  extern "C" R F(T h) { FORWARD(F,(h)); \
  return handoff::tracker().METHOD(id(h),[&]{return original(h);}); }
#define SYNCHRONIZE(F,R,T,METHOD) \
  extern "C" R F(T h) { FORWARD(F,(h)); \
  auto& t=handoff::tracker(); const auto key=t.METHOD(id(h)); \
  const auto began=key ? handoff::monotonic_ns() : 0; \
  const auto rc=original(h); if (key && rc==0) t.host_synchronized(key,began); return rc; }
#define DISABLE(F,R,ARGS,CALL) \
  extern "C" R F ARGS { FORWARD(F,CALL); handoff::tracker().disable_queries(); return original CALL; }
#define RUNTIME(P) \
  CREATE(P##EventCreate,RuntimeError,(Event* out),(out),event_created) \
  CREATE(P##EventCreateWithFlags,RuntimeError,(Event* out,unsigned f),(out,f),event_created) \
  CREATE(P##StreamCreate,RuntimeError,(Stream* out),(out),stream_created) \
  CREATE(P##StreamCreateWithFlags,RuntimeError,(Stream* out,unsigned f),(out,f),stream_created) \
  CREATE(P##StreamCreateWithPriority,RuntimeError,(Stream* out,unsigned f,int priority),(out,f,priority),stream_created) \
  RECORD(P##EventRecordWithFlags,RuntimeError,(Event e,Stream s,unsigned f),(e,s,f),f==0) \
  WAIT(P##StreamWaitEvent,RuntimeError,(Stream s,Event e,unsigned flags),(s,e,flags)) \
  DESTROY(P##EventDestroy,RuntimeError,Event,destroy) \
  DESTROY(P##StreamDestroy,RuntimeError,Stream,stream_destroy) \
  SYNCHRONIZE(P##EventSynchronize,RuntimeError,Event,event_source) \
  SYNCHRONIZE(P##StreamSynchronize,RuntimeError,Stream,stream_source) \
  DISABLE(P##StreamBeginCapture,RuntimeError,(Stream s,Capture mode),(s,mode))
#ifdef HANDOFF_HIP
RUNTIME(hip)
extern "C" hipError_t hipEventRecord(Event event,Stream stream) {
  return hip_record(event,stream,false);
}
extern "C" __attribute__((visibility("default"))) hipError_t
ccldPassiveRecordPrivateCompletionEvent(Event event,Stream stream) {
  const bool bypass=private_completion_bypass();
  const auto rc=hip_record(event,stream,bypass);
  ++(bypass ? private_bypassed : private_tracked);
  if (rc!=hipSuccess) ++private_failed;
  return rc;
}
namespace {
struct PpEventSlot {
  handoff::OpKey key;
  int device;
  hipEvent_t event;
};
struct PpEventJournal {
  std::mutex mutex;
  std::vector<PpEventSlot> pending;
};

PpEventJournal& pp_journal() {
  static auto* value = new PpEventJournal;
  return *value;
}

struct ObservedPpBarrier {
  uint64_t start{};
  int device{-1};
  std::array<handoff::OpKey, 32> waiting{};
  std::array<uint64_t, 8> consumers{};
  size_t count{}, used{};
};
thread_local ObservedPpBarrier pp_barrier;
struct ActiveBarriers {
  std::mutex lock;
  size_t count{};
  ObservedPpBarrier current{};
};
ActiveBarriers& barriers() {
  static auto* live = new ActiveBarriers;
  return *live;
}
bool sample_barrier() {
  static const bool on=[] {
    const char* value=std::getenv("CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT");
    return value && value[0]=='1' && !value[1];
  }();
  return on;
}

bool pp_barrier_enabled() {
  static const bool enabled=[] {
    const auto* env=std::getenv("NCCL_CCLD_P2P_ENABLE");
    return env && env[0]=='1' && env[1]=='\0';
  }();
  return enabled;
}
}
extern "C" void ccldPassivePpLaunched(uint64_t comm,uint64_t op,int rank,int device,hipEvent_t event) {
  try {
    auto& journal = pp_journal();
    std::lock_guard<std::mutex> guard(journal.mutex);
    journal.pending.push_back({{comm,op,rank},device,event});
  } catch (const std::bad_alloc&) {
    // Native endpoint records and RCCL launch are independent of the optional wait witness.
  }
}

namespace handoff {
void retire_pp_event(OpKey key) {
  auto& journal = pp_journal();
  std::lock_guard<std::mutex> guard(journal.mutex);
  for (auto it=journal.pending.begin(); it!=journal.pending.end(); ++it) {
    if (it->key.comm==key.comm && it->key.op==key.op) {
      *it=journal.pending.back();
      journal.pending.pop_back();
      return;
    }
  }
}

void collect_pp_device_barrier(OpKey consumer, int device) {
  if (!pp_barrier_enabled()) return;
  auto& proof = pp_barrier;
  if (!proof.count || proof.device!=device || pp_sequence(consumer.op)) return;
  if (monotonic_ns()-proof.start > 2000000000ull) {
    proof = {};
    return;
  }
  for (size_t i=0; i<proof.used; ++i) if (proof.consumers[i]==consumer.comm) return;
  if (proof.used==proof.consumers.size()) return;
  proof.consumers[proof.used++]=consumer.comm;
  for (size_t i=0; i<proof.count; ++i)
    tracker().observe_pp_device_barrier(proof.waiting[i], consumer, proof.start);
}
}

// A device synchronize has no known future consumer. Expose only the
// single native pending endpoint while the original call is outstanding.
extern "C" int ccldPassiveLastQueue(uint64_t* result) {
  return handoff::tracker().last_queue(result);
}
extern "C" int ccldPassivePendingPp(uint64_t* result) {
  if (!result || !sample_barrier()) return 0;
  auto& live=barriers();
  std::lock_guard<std::mutex> guard(live.lock);
  auto& current=live.current;
  if (live.count!=1 || current.count!=1 || !current.start) return 0;
  result[0]=current.waiting[0].comm; result[1]=current.waiting[0].op;
  result[2]=current.waiting[0].rank; result[3]=current.start;
  return 1;
}
extern "C" hipError_t hipDeviceSynchronize() {
  static auto original=next<decltype(&hipDeviceSynchronize)>("hipDeviceSynchronize");
  if (!original) return static_cast<hipError_t>(801);
  if (nesting || !pp_barrier_enabled()) return original();
  Guard guard;
  ObservedPpBarrier sample{};
  sample.start=handoff::monotonic_ns();
  if (hipGetDevice(&sample.device)==hipSuccess) {
    auto& journal=pp_journal();
    std::lock_guard<std::mutex> lock(journal.mutex);
    for (const auto& item : journal.pending) {
      if (item.device!=sample.device || hipEventQuery(item.event)!=hipErrorNotReady) continue;
      if (sample.count==sample.waiting.size()) {
        sample.count=0;
        break;
      }
      sample.waiting[sample.count++]=item.key;
    }
  }
  const bool sample_live=sample_barrier() && sample.count;
  if (sample_live) {
    auto& live=barriers(); std::lock_guard<std::mutex> lock(live.lock);
    if (++live.count==1) live.current=sample;
    else live.current={};
  }
  auto rc=original();
  if (sample_live) {
    auto& live=barriers(); std::lock_guard<std::mutex> lock(live.lock);
    if (--live.count==0) live.current={};
  }
  pp_barrier=rc==hipSuccess ? sample : ObservedPpBarrier{};
  return rc;
}
extern "C" hipError_t hipSetDevice(int device) { return set_hip_device(device); }
#define HIP_CONTEXT(F,ARGS,CALL,TRANSITION) \
  extern "C" hipError_t F ARGS { \
    static auto original=next<decltype(&F)>(#F); \
    if (!original) return static_cast<RuntimeError>(801); \
    return TRANSITION; \
  }
#define HIP_SWITCH(F,ARGS,CALL) HIP_CONTEXT(F,ARGS,CALL,switch_hip_context([&]{ return original CALL; }))
#define HIP_RETIRE(F,ARGS,CALL,DISABLE) HIP_CONTEXT(F,ARGS,CALL,retire_hip_context([&]{ return original CALL; },DISABLE))
HIP_SWITCH(hipCtxCreate,(hipCtx_t* ctx,unsigned int flags,hipDevice_t device),(ctx,flags,device))
HIP_SWITCH(hipCtxSetCurrent,(hipCtx_t ctx),(ctx))
HIP_SWITCH(hipCtxPushCurrent,(hipCtx_t ctx),(ctx))
HIP_SWITCH(hipCtxPopCurrent,(hipCtx_t* ctx),(ctx))
HIP_RETIRE(hipCtxDestroy,(hipCtx_t ctx),(ctx),true)
HIP_RETIRE(hipDeviceReset,(),(),true)
HIP_RETIRE(hipDevicePrimaryCtxReset,(hipDevice_t device),(device),true)
HIP_RETIRE(hipDevicePrimaryCtxRelease,(hipDevice_t device),(device),false)
#undef HIP_RETIRE
#undef HIP_SWITCH
#undef HIP_CONTEXT
#else
RUNTIME(cuda)
RECORD(cudaEventRecord,RuntimeError,(Event e,Stream s),(e,s),true)
DISABLE(cudaDeviceReset,RuntimeError,(),())
RECORD(cudaEventRecord_ptsz,RuntimeError,(Event e,Stream s),(e,s),true)
RECORD(cudaEventRecordWithFlags_ptsz,RuntimeError,(Event e,Stream s,unsigned f),(e,s,f),f==0)
WAIT(cudaStreamWaitEvent_ptsz,RuntimeError,(Stream s,Event e,unsigned flags),(s,e,flags))
SYNCHRONIZE(cudaStreamSynchronize_ptsz,RuntimeError,Stream,stream_source)
DISABLE(cudaStreamBeginCapture_ptsz,RuntimeError,(Stream s,Capture m),(s,m))
CREATE(cuEventCreate,CUresult,(CUevent* out,unsigned f),(out,f),event_created)
CREATE(cuStreamCreate,CUresult,(CUstream* out,unsigned f),(out,f),stream_created)
CREATE(cuStreamCreateWithPriority,CUresult,(CUstream* out,unsigned f,int p),(out,f,p),stream_created)
RECORD(cuEventRecord,CUresult,(CUevent e,CUstream s),(e,s),true)
RECORD(cuEventRecordWithFlags,CUresult,(CUevent e,CUstream s,unsigned f),(e,s,f),f==0)
RECORD(cuEventRecord_ptsz,CUresult,(CUevent e,CUstream s),(e,s),true)
RECORD(cuEventRecordWithFlags_ptsz,CUresult,(CUevent e,CUstream s,unsigned f),(e,s,f),f==0)
WAIT(cuStreamWaitEvent,CUresult,(CUstream s,CUevent e,unsigned flags),(s,e,flags))
WAIT(cuStreamWaitEvent_ptsz,CUresult,(CUstream s,CUevent e,unsigned flags),(s,e,flags))
DESTROY(cuEventDestroy_v2,CUresult,CUevent,destroy)
DESTROY(cuStreamDestroy_v2,CUresult,CUstream,stream_destroy)
SYNCHRONIZE(cuEventSynchronize,CUresult,CUevent,event_source)
SYNCHRONIZE(cuStreamSynchronize,CUresult,CUstream,stream_source)
SYNCHRONIZE(cuStreamSynchronize_ptsz,CUresult,CUstream,stream_source)
DISABLE(cuCtxDestroy_v2,CUresult,(CUcontext ctx),(ctx))
DISABLE(cuDevicePrimaryCtxReset_v2,CUresult,(CUdevice dev),(dev))
DISABLE(cuStreamBeginCapture_v2,CUresult,(CUstream s,CUstreamCaptureMode m),(s,m))
DISABLE(cuStreamBeginCapture_v2_ptsz,CUresult,(CUstream s,CUstreamCaptureMode m),(s,m))
#endif
