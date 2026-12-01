#include "service.hpp"
#include <dlfcn.h>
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
handoff::Scope scope(uintptr_t created_stream) {
  auto& t=handoff::tracker();
  int dev=-1;
  using GetStreamDevice=hipError_t(*)(hipStream_t,hipDevice_t*);
  static auto stream_dev=next<GetStreamDevice>("hipStreamGetDevice");
  if (created_stream && stream_dev) {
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
  return (rc==hipSuccess && dev>=0) ? handoff::Scope{0,dev,true} : handoff::Scope{};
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
template<class F> auto note_record(uintptr_t event,uintptr_t producer,bool ordinary,F call) {
#if defined(HANDOFF_LAZY_CUDA) || defined(HANDOFF_HIP)
  return handoff::tracker().record_deferred(event,producer,ordinary,call,[]{ return scope(0); });
#else
  return handoff::tracker().record(event,producer,ordinary,call);
#endif
}
}
namespace handoff {
State probe(Scope sc, Handle event) {
  Guard guard;
#ifdef HANDOFF_HIP
  static auto query=next<decltype(&hipEventQuery)>("hipEventQuery");
  static auto setdev=next<decltype(&hipSetDevice)>("hipSetDevice");
  if (!sc.runtime_device || !sc.known() || !query || !setdev || setdev(sc.device)!=hipSuccess)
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
  return note_record(id(e),id(s),ORDINARY,[&]{return original CALL;}); }
#define WAIT(F,R,ARGS,CALL) \
  extern "C" R F ARGS { FORWARD(F,CALL); \
  return handoff::tracker().wait(id(s),id(e),flags==0,[&]{return original CALL;}); }
#define DESTROY(F,R,T,METHOD) \
  extern "C" R F(T h) { FORWARD(F,(h)); \
  return handoff::tracker().METHOD(id(h),[&]{return original(h);}); }
#define DISABLE(F,R,ARGS,CALL) \
  extern "C" R F ARGS { FORWARD(F,CALL); handoff::tracker().disable_queries(); return original CALL; }
#define RUNTIME(P) \
  CREATE(P##EventCreate,RuntimeError,(Event* out),(out),event_created) \
  CREATE(P##EventCreateWithFlags,RuntimeError,(Event* out,unsigned f),(out,f),event_created) \
  CREATE(P##StreamCreate,RuntimeError,(Stream* out),(out),stream_created) \
  CREATE(P##StreamCreateWithFlags,RuntimeError,(Stream* out,unsigned f),(out,f),stream_created) \
  CREATE(P##StreamCreateWithPriority,RuntimeError,(Stream* out,unsigned f,int priority),(out,f,priority),stream_created) \
  RECORD(P##EventRecord,RuntimeError,(Event e,Stream s),(e,s),true) \
  RECORD(P##EventRecordWithFlags,RuntimeError,(Event e,Stream s,unsigned f),(e,s,f),f==0) \
  WAIT(P##StreamWaitEvent,RuntimeError,(Stream s,Event e,unsigned flags),(s,e,flags)) \
  DESTROY(P##EventDestroy,RuntimeError,Event,destroy) \
  DESTROY(P##StreamDestroy,RuntimeError,Stream,stream_destroy) \
  DISABLE(P##StreamBeginCapture,RuntimeError,(Stream s,Capture mode),(s,mode)) \
  DISABLE(P##DeviceReset,RuntimeError,(),())
#ifdef HANDOFF_HIP
RUNTIME(hip)
DISABLE(hipCtxDestroy,hipError_t,(hipCtx_t ctx),(ctx))
#else
RUNTIME(cuda)
RECORD(cudaEventRecord_ptsz,RuntimeError,(Event e,Stream s),(e,s),true)
RECORD(cudaEventRecordWithFlags_ptsz,RuntimeError,(Event e,Stream s,unsigned f),(e,s,f),f==0)
WAIT(cudaStreamWaitEvent_ptsz,RuntimeError,(Stream s,Event e,unsigned flags),(s,e,flags))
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
DISABLE(cuCtxDestroy_v2,CUresult,(CUcontext ctx),(ctx))
DISABLE(cuDevicePrimaryCtxReset_v2,CUresult,(CUdevice dev),(dev))
DISABLE(cuStreamBeginCapture_v2,CUresult,(CUstream s,CUstreamCaptureMode m),(s,m))
DISABLE(cuStreamBeginCapture_v2_ptsz,CUresult,(CUstream s,CUstreamCaptureMode m),(s,m))
#endif
