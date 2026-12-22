#include "ccld_witness.hpp"
#include "ccld_cadence.hpp"
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <sched.h>
#include <pthread.h>
#include "ccld.h"
#include "ccld_alloc.h"
#include "ccld_frame_pool.h"
#include "ccld_budget.h"
#include "ccld_log.h"
#include "ccld_global_rank.h"
#include "ccld_launch_fence.h"
#include "ccld_pp_endpoint.h"
#include "ccld_alltoall.h"
#include "ccld_pending.h"
#include "ccld_plan.h"
#include "ccld_queue.h"
#include "ccld_stream.h"
#include "comm.h"
#include "collectives.h"
#include "debug.h"
#include "msccl/msccl_lifecycle.h"
#include "param.h"
#include "ccld_retention.h"
#include "rocmwrap.h"
#include "utils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#ifndef CCLD_WAKE_GATE_H
#define CCLD_WAKE_GATE_H

#include <atomic>
#include <cstdint>

// A live bit is a promise by the probe to rescan this communicator by its
// existing nextPollNs, even if the previous poll retired every active slot.
// The lower bits count avoided notifications for independent run receipts.
class CcldWakeGate {
  static constexpr uint64_t Armed = uint64_t{1} << 63;
  std::atomic<uint64_t> state{0};

 public:
  void arm() { state.fetch_or(Armed, std::memory_order_release); }

  // Only the probe disarms. Acquire pairs with every successful deferral
  // before the following activeFrames load. A concurrent producer that loses
  // the CAS follows the original wakeProbe path, including its generation.
  void disarm() { state.fetch_and(~Armed, std::memory_order_acq_rel); }

  bool defer() {
    uint64_t old = state.load(std::memory_order_relaxed);
    if (!(old & Armed) || old == UINT64_MAX) return false;
    return state.compare_exchange_strong(old, old + 1, std::memory_order_acq_rel,
                                         std::memory_order_relaxed);
  }

  uint64_t deferred() const { return state.load(std::memory_order_relaxed) & ~Armed; }
};

#endif
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <inttypes.h>
#include <mutex>
#include <new>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>
#include <strings.h>
#include <unistd.h>
#include "ccld_host_input.hpp"
#include "ccld_async_input.hpp"

namespace {

static uint64_t ccldEnvNumber(const char* name, uint64_t fallback,
                              uint64_t minimum, uint64_t maximum) {
  const char* value = ncclGetEnv(name);
  if (value == nullptr || *value == '\0') return fallback;
  char* end = nullptr;
  const unsigned long long parsed = strtoull(value, &end, 10);
  if (end == value || *end != '\0' || parsed < minimum || parsed > maximum) return fallback;
  return static_cast<uint64_t>(parsed);
}

constexpr unsigned CcldLegacyMaxFrames = 512;
constexpr unsigned CcldMaxFrames = 4096;
// Eight initial slots and at most nine doublings reach the maximum.
constexpr unsigned CcldMaxSegments = 10;
static_assert(CcldMaxFrames < UINT16_MAX, "plan slot handles must fit");

using CcldWriteValue32 = hipError_t (*)(hipStream_t, void*, uint32_t, unsigned int);


// The experiment launcher passes a CPU from this rank's original Slurm mask.
// Only the calling diagnostic thread changes its affinity.
static void ccldPlaceWorker(const char* role) {
  const char* text = std::getenv("CCLD_PERCENT_WORKER_CPU");
  if (!text || !*text) return;
  char* end = nullptr;
  errno = 0;
  const long requested = std::strtol(text, &end, 10);
  if (errno || *end || requested < 0 || requested >= CPU_SETSIZE) {
    std::fprintf(stderr, "CCLD worker placement role=%s invalid_cpu\n", role);
    return;
  }
  cpu_set_t wanted, actual;
  CPU_ZERO(&wanted);
  CPU_SET(requested, &wanted);
  const int set_result = pthread_setaffinity_np(pthread_self(), sizeof(wanted), &wanted);
  CPU_ZERO(&actual);
  const int read_result = pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual);
  const bool verified = !set_result && !read_result && CPU_COUNT(&actual) == 1 && CPU_ISSET(requested, &actual);
  std::fprintf(stderr, "CCLD worker placement role=%s cpu=%ld verified=%d\n", role, requested, int(verified));
}

static CcldProcessBudget& ccldProcessBudget() {
  // One immutable process policy. An absent limit preserves prior deployments.
  static CcldProcessBudget bank([]{
    const char* raw=ncclGetEnv("NCCL_CCLD_PROCESS_BUDGET_BYTES");
    if (!raw || !*raw) return uint64_t(UINT64_MAX);
    uint64_t n=0;
    for (const char* p=raw;*p;++p) {
      if (*p<'0' || *p>'9' || n>(UINT64_MAX-uint64_t(*p-'0'))/10) return uint64_t(0);
      n=n*10+uint64_t(*p-'0');
    }
    return n;
  }());
  return bank;
}

#include "ccld_plan_pool.inc"

struct CcldState : public CcldCacheAligned {
  bool exchangeEnabled = false, ppEnabled = false;
  std::atomic<uint64_t> exchangeSeq{0}, meshSeq{0}, exchangeMissed{0};
  uint64_t exchangeLossNotices = 0;
  // The RCCL planner invokes ccldDiscardGroupedTask once for each
  // non-head collective, then ccldPlan, on the same scheduling thread.
  // Retain the actual sequence numbers. Never infer them from tensor size.
  struct Followers {
    struct Record { uint64_t seq; CcldStart start; };
    explicit Followers(CcldBudgetCharge&& c):storage(std::move(c)) {}
    CcldBudgetCharge storage;
    std::thread::id planner=std::this_thread::get_id();
    unsigned size=0;
    bool valid=true;
    std::array<Record,15> tasks{};
  };
  bool planLifetime=false;
  std::mutex batchMutex;
  std::unique_ptr<Followers> staging;
  CcldBudgetCharge baseline;
  std::atomic<bool> budgetDenied{false};
  uint64_t retryBytes=0;  // Allocation path and retry are serialized by segmentMu.
  uint64_t retiredBytes=0;
  std::unique_ptr<CcldPpJournal> pp;
  explicit CcldState(size_t pendingSlots,CcldBudgetCharge&& charge) : baseline(std::move(charge)), pending(pendingSlots) {}

  CcldWriteValue32 writeValue32 = nullptr;
  std::atomic<bool> useMarker{false};
  std::unique_ptr<ncclTree[]> treeTopology;
  int parents[MAXCHANNELS] = {}, ringPrev[MAXCHANNELS] = {}, ringNext[MAXCHANNELS] = {};
  bool ringWaitEnabled = false;
  unsigned frameChannels = 0;
  unsigned frameGroups = 0;
  unsigned initialFrames = CCLD_BLOCKS, maxFrames = CCLD_BLOCKS;
  bool elastic = false;
  std::atomic<unsigned> windowHigh{0}, kickAt{0}, pressure{0};
  std::atomic<uint64_t> growthNs{0};
  unsigned quiet=0, cooldown=0, trims=0, maxVisible=0, retry=0, backoff=1;
  unsigned shrinkWindows=8;
  uint64_t lastSample=0, lastCount=0;
  std::atomic<uint64_t> frameMiss{0}, reclaims{0}, reclaimErrors{0};
  // Only accessed under growthMu, except after both workers have exited.
  void *oldFrame=nullptr, *oldWait=nullptr;
  size_t waitBlockBytes = 0;
  hsa_agent_t growthAgent{};
  hsa_amd_memory_pool_t growthPool{};
  uint64_t mode = 0;
  uint8_t countMode = CcldCountBuffered;
  const uint32_t* abortFlag = nullptr;
  CcldSequence sequence;
  CcldPendingTable<> pending;
  struct ChannelSample {
    uint64_t lastSend, lastRecv, dumpSend, dumpRecv, changesSend, changesRecv;
    struct Cut { uint32_t send, recv, data, credit; };
    Cut cuts[2];
    uint64_t firstDataWaitNs;  // host observation, not device start time
  };
  struct Slot {
#ifdef CCLD_HOST_INPUT
    ccld_async::Trace streamTrace;
#endif
    std::atomic<int> phase{0};
    std::atomic<bool> done{false};
    std::atomic<bool> eventRecorded{false}, markerArmed{false};
    uint32_t expectedTag = 0;
    std::atomic<uint64_t> endNs{0};
    hipEvent_t completionEvent = nullptr;
    std::atomic<bool> eventFailed{false};
    uint64_t seq = 0;
    uint64_t startNs = 0, lastDumpNs = 0, firstProgressNs = 0;
    uint32_t cutAge = 0, priorAge = 0;
    unsigned cutIndex = 0;
    uint64_t count = 0, bytes = 0;
    uint32_t builtinReduction = 0;
    int32_t root = -1;
    bool mixedPlan = false;
    std::unique_ptr<Followers> followers;
    const char* op = nullptr;
    const char* datatype = nullptr;
    const char* algorithm = nullptr;
    const char* protocol = nullptr;
    int channelLo = 0, channelHi = -1;
    unsigned activeGroups = 0;
    ccld21::Watch watch;
    const CcldWaitChannel* ringWait = nullptr;
    ChannelSample* channels = nullptr;
    const CcldTreeWaitChannel* treeWait = nullptr;
  };
  struct Segment {
    CcldBudgetCharge metadata, backing;
    Segment(unsigned first, unsigned count, unsigned channels, unsigned groups, size_t waitBlock, CcldBudgetCharge&& charge)
        : metadata(std::move(charge)), available(first, count), blockBytes(ccldBlockBytes(channels, groups)),
          waitBlockBytes(waitBlock), slots(new (std::nothrow) Slot[count]),
          samples(new (std::nothrow) ChannelSample[size_t(count) * channels]{}) {}

    ~Segment() {
      for (unsigned i = 0; i < events; ++i) hipEventDestroy(slots[i].completionEvent);
      bool released=true;
      if (hsaMapping) {
        if (waits.host && rocm_hsa_amd_memory_pool_free(waits.host)!=ncclSuccess) released=false;
        if (frame.host && rocm_hsa_amd_memory_pool_free(frame.host)!=ncclSuccess) released=false;
      } else {
        if (ccldMappedHostFree(&waits)!=hipSuccess) released=false;
        if (ccldMappedHostFree(&frame)!=hipSuccess) released=false;
      }
      if (!released) (void)backing.detach();  // Do not credit unconfirmed frees.
    }

    unsigned char* block(unsigned local, bool device) const {
      return static_cast<unsigned char*>(device ? frame.device : frame.host) +
          offsetof(CcldFrame, blocks) + size_t(local) * blockBytes;
    }
    CcldChannel* counts(unsigned local, bool device) const {
      return reinterpret_cast<CcldChannel*>(block(local, device) + offsetof(CcldBlock, channel));
    }
    CcldWaitChannel* wait(unsigned local, bool device) const {
      auto* base = static_cast<unsigned char*>(device ? waits.device : waits.host);
      return base ? reinterpret_cast<CcldWaitChannel*>(base + size_t(local) * waitBlockBytes) : nullptr;
    }
    uint32_t* completion(unsigned local, bool device) const {
      if (completionOffset == 0) return nullptr;
      auto* base = static_cast<unsigned char*>(device ? frame.device : frame.host);
      return reinterpret_cast<uint32_t*>(base + completionOffset) + local;
    }

    CcldFrameSlots available;
    size_t blockBytes, waitBlockBytes;
    std::unique_ptr<Slot[]> slots;
    std::unique_ptr<ChannelSample[]> samples;
    CcldMappedAllocation frame, waits;
    size_t completionOffset = 0;
    unsigned events = 0;
    bool hsaMapping = false;
  };
  using FramePool = CcldFramePool<Segment, CcldMaxSegments>;
  FramePool pool;
  bool fuseLaunchEvent = false;
  CcldLaunchFence<hipEvent_t> launchFence;
  hipEvent_t spareLaunchEvent = nullptr;
  std::atomic<uint64_t> fusedLaunchEvents{0}, extraCompletionEvents{0};
  ~CcldState() {
    bool freed=true;
    if (oldFrame && rocm_hsa_amd_memory_pool_free(oldFrame)!=ncclSuccess) freed=false;
    if (oldWait && rocm_hsa_amd_memory_pool_free(oldWait)!=ncclSuccess) freed=false;
    if (freed && retiredBytes) ccldProcessBudget().release(retiredBytes);
    if (spareLaunchEvent) hipEventDestroy(spareLaunchEvent);
  }
  // Unpublished segment metadata and whichever resources are prepared at
  // communicator initialization. Growth completes the remaining resources.
  std::array<std::unique_ptr<Segment>, CcldMaxSegments> prepared;
  size_t preparedFrameBytes = 0, preparedWaitBytes = 0;
  // Group writes by the submitting thread, away from per-poll scheduling.
  alignas(64) std::atomic<unsigned> activeFrames{0};
  std::atomic<uint64_t> clockedFirst{0};
  std::atomic<unsigned> peakFrames{0}, growthRequest{0};
  std::atomic<unsigned> asyncGrowths{0}, syncGrowths{0};
  std::atomic<bool> growthFailed{false};
  std::mutex segmentMu;
  bool needsGrower() const { return expandable() || (pp && pp->elastic()); }
  bool expandable() const { return maxFrames > initialFrames; }
  alignas(64) std::atomic<uint64_t> logDrops{0}, lastDroppedSeq{0};
  std::atomic<int> callbacksOutstanding{0};
  // Registry flags are guarded by their respective worker mutex.
  bool probeStop = false, probeDone = false, deviceFailed = false;
  bool probeRuntimeUnloaded = false;
  uint64_t nextDrainNs = 0;  // probe worker only
  unsigned drainAt = 0;
  bool writerStop = false, writerDone = false, ioFailed = false;
  uint64_t writerGeneration = 0, lostThrough = 0;
  CcldLogEvent registration{};
  alignas(64) uint64_t nextPollNs = 0, lastHeartbeatNs = 0;
  bool coalesceProbeWake = false;
  bool clockedProbe = false;
  bool demandProbe = false;
  // Poller-owned. An interval can grow only after a pure EP sweep with no
  // retirement, and never beyond the snapshot and slot-pressure budgets.
  unsigned emptySweeps = 0;
  CcldWakeGate wakeGate;
  std::unique_ptr<CcldQueue<CcldLogEvent>> logQueue;
  std::unique_ptr<CcldQueue<CcldQueuedEntry>> enteredQueue;
  size_t queueSlots = 0;
  FILE* output = nullptr;
  uint64_t commHash = 0;
  uint64_t pollUs = 200;
  ccld21::Policy witness;
  ccld19::Cadence cadence;
  uint64_t dumpNs = 1000000000ull, treeDumpNs = 1000000000ull;
  int rank = 0, nranks = 0, device = -1;
#ifdef CCLD_HOST_INPUT
  bool observeInput = false;
  std::shared_ptr<ccld_async::Pool> asyncInput;
#endif
  bool useEvent = true;
  char host[64] = {};
#ifdef CCLD_FAULT_INJECTION
  uint64_t faultKind = 0, faultRank = UINT64_MAX, faultOp = 0, faultCycles = 0, faultRepeats = 1;
#endif
};

struct CcldCallback { CcldState* state; CcldState::Slot* slot; };

static CcldState* ccldState(struct ncclComm* comm) {
  return comm == nullptr ? nullptr : static_cast<CcldState*>(comm->ccldState);
}

static bool ccldEnabled() {
  return ccldEnvNumber("NCCL_CCLD_ENABLE", 0, 0, 1) == 1;
}

enum class CcldGrowPreparation : unsigned {
  None, Everything, Mapping, Events, Metadata
};

static std::unique_ptr<CcldState::Segment> ccldNewFrameSegment(
    CcldState* state, unsigned first, unsigned count) {
  CcldBudgetCharge meta;
  const uint64_t bytes=sizeof(CcldState::Segment)+((count+63)/64)*sizeof(std::atomic<uint64_t>)+
      uint64_t(count)*(sizeof(CcldState::Slot)+state->frameChannels*sizeof(CcldState::ChannelSample));
  if (!meta.claim(ccldProcessBudget(),bytes)) { state->retryBytes=bytes; state->budgetDenied=true; return nullptr; }
  std::unique_ptr<CcldState::Segment> segment(new (std::nothrow) CcldState::Segment(
      first, count, state->frameChannels, state->frameGroups, state->waitBlockBytes,std::move(meta)));
  if (!segment || !segment->available.valid() || !segment->slots || !segment->samples)
    return nullptr;
  for (unsigned i = 0; i < count; ++i)
    segment->slots[i].channels = segment->samples.get() + size_t(i) * state->frameChannels;
  return segment;
}

static hipError_t ccldAllocateFrameMapping(CcldState* state, bool hsa, size_t bytes,
                                            CcldMappedAllocation* allocation) {
  if (!hsa) return ccldMappedHostAlloc(allocation, bytes);
  if (bytes == 0) return hipSuccess;
  void* memory = nullptr;
  if (rocmHsaHostAlloc(state->growthAgent, state->growthPool, bytes, &memory) != ncclSuccess)
    return hipErrorUnknown;
  memset(memory, 0, bytes);
  *allocation = CcldMappedAllocation{memory, memory, bytes};
  return hipSuccess;
}

static hipError_t ccldMapFrameSegment(CcldState* state, CcldState::Segment& segment, bool hsa = false) {
  const unsigned count = segment.available.count;
  segment.hsaMapping = hsa;
  size_t bytes = ccldFrameBytes(state->frameChannels, state->frameGroups, count);
  if (state->writeValue32) {
    segment.completionOffset = (bytes + 63) & ~size_t(63);
    bytes = segment.completionOffset + count * sizeof(uint32_t);
  }
  // Account each allocation separately, rounded to host pages.
  auto pages=[](uint64_t v) { return (v+4095u)&~uint64_t(4095u); };
  const uint64_t charge=pages(bytes)+pages(uint64_t(count)*state->waitBlockBytes);
  if (!segment.backing.claim(ccldProcessBudget(),charge)) {
    state->retryBytes=charge;
    state->budgetDenied=true;
    return hipErrorOutOfMemory;
  }
  hipError_t error = ccldAllocateFrameMapping(state, hsa, bytes, &segment.frame);
  if (error != hipSuccess) return error;
  auto* frame = static_cast<CcldFrame*>(segment.frame.host);
  frame->mode = state->mode;
  frame->detectChannel = state->frameChannels;
  return ccldAllocateFrameMapping(state, hsa, size_t(count) * state->waitBlockBytes, &segment.waits);
}

static hipError_t ccldCreateSegmentEvents(CcldState::Segment& segment) {
  for (unsigned i = 0; i < segment.available.count; ++i) {
    const auto error = hipEventCreateWithFlags(&segment.slots[i].completionEvent, hipEventDisableTiming);
    if (error != hipSuccess) return error;
    ++segment.events;
  }
  return hipSuccess;
}

static hipError_t ccldInitializeFramePool(CcldState* state) {
  auto initial = ccldNewFrameSegment(state, 0, state->initialFrames);
  if (!initial) return hipErrorOutOfMemory;
  auto error = ccldMapFrameSegment(state, *initial);
  if (error == hipSuccess && state->useEvent) error = ccldCreateSegmentEvents(*initial);
  if (error != hipSuccess) return error;
  if (!state->pool.publish(std::move(initial))) return hipErrorInvalidValue;

  const auto preparation = static_cast<CcldGrowPreparation>(
      ccldEnvNumber("NCCL_CCLD_GROW_PREALLOCATE", 0, 0,
                    static_cast<unsigned>(CcldGrowPreparation::Metadata)));
  if (!state->expandable() || preparation == CcldGrowPreparation::None) return hipSuccess;

  const bool map = preparation == CcldGrowPreparation::Everything ||
                   preparation == CcldGrowPreparation::Mapping;
  const bool events = state->useEvent && (preparation == CcldGrowPreparation::Everything ||
                                         preparation == CcldGrowPreparation::Events);
  if (map) {
    state->preparedFrameBytes = state->pool.at(0).frame.bytes;
    state->preparedWaitBytes = state->pool.at(0).waits.bytes;
  }
  unsigned first = state->initialFrames;
  for (unsigned index = 1; first < state->maxFrames; ++index) {
    const unsigned count = std::min(first, state->maxFrames - first);
    auto segment = ccldNewFrameSegment(state, first, count);
    if (!segment) return hipErrorOutOfMemory;
    if (map) {
      error = ccldMapFrameSegment(state, *segment);
      if (error != hipSuccess) return error;
      state->preparedFrameBytes += segment->frame.bytes;
      state->preparedWaitBytes += segment->waits.bytes;
    }
    if (events) {
      error = ccldCreateSegmentEvents(*segment);
      if (error != hipSuccess) return error;
    }
    state->prepared[index] = std::move(segment);
    first += count;
  }
  return hipSuccess;
}

static hipError_t ccldFinishGrowth(CcldState* state, CcldState::Segment& segment) {
  // A failed rollback may leave one backing allocation pinned. Never
  // republish that incomplete segment or overwrite the retained charge.
  if (segment.waitBlockBytes && segment.frame.empty()!=segment.waits.empty())
    return hipErrorOutOfMemory;
  const bool map = segment.frame.empty();
  const bool events = state->useEvent && segment.events == 0;
  if (!map && !events) return hipSuccess;
  const bool hsa = map && state->growthPool.handle != 0;
  const bool needsHipDevice = events || !hsa;
  int device = -1;
  auto error = needsHipDevice ? hipGetDevice(&device) : hipSuccess;
  if (error == hipSuccess && needsHipDevice && device != state->device) error = hipSetDevice(state->device);
  if (error != hipSuccess) return error;
  const unsigned first = segment.available.first;
  if (map) {
    INFO(NCCL_INIT, "CCL-D grow rank %d comm %016" PRIx64 " slot %u mapping begin backend %s",
         state->rank, state->commHash, first, hsa ? "hsa" : "hip");
    error = ccldMapFrameSegment(state, segment, hsa);
    INFO(NCCL_INIT, "CCL-D grow rank %d comm %016" PRIx64 " slot %u mapping end status %d backend %s",
         state->rank, state->commHash, first, static_cast<int>(error), hsa ? "hsa" : "hip");
  }
  if (error == hipSuccess && events) {
    INFO(NCCL_INIT, "CCL-D grow rank %d comm %016" PRIx64 " slot %u events begin",
         state->rank, state->commHash, first);
    error = ccldCreateSegmentEvents(segment);
    INFO(NCCL_INIT, "CCL-D grow rank %d comm %016" PRIx64 " slot %u events end status %d",
         state->rank, state->commHash, first, static_cast<int>(error));
  }
  return error;
}

// Only the growth thread may allocate or wait for this lock. In particular a
// rank must be able to submit the peer's missing operation during growth.
static bool ccldGrowFramePool(CcldState* state, unsigned expected) {
  std::lock_guard<std::mutex> lock(state->segmentMu);
  const unsigned size = state->pool.capacity();
  if (size > expected) return true;
  if (size >= state->maxFrames || state->growthFailed.load(std::memory_order_acquire))
    return false;
  state->budgetDenied=false;
  const auto begin = state->elastic ? clockNano() : 0;
  auto* retired = state->elastic ? state->pool.suspended() : nullptr;
  auto segment = std::move(state->prepared[state->pool.segments()]);
  if (!segment && !retired) segment = ccldNewFrameSegment(state, size, std::min(size, state->maxFrames - size));
  auto* target=retired ? retired : segment.get();
  auto error = target ? ccldFinishGrowth(state, *target) : hipErrorOutOfMemory;
  if (error==hipSuccess && retired) state->pool.republish();
  else if (error == hipSuccess && !state->pool.publish(std::move(segment))) error = hipErrorInvalidValue;
  if (error != hipSuccess) {
    // Roll back a partial HSA mapping before a retry. The segment is sealed
    // and has no readers. Keep the retirement mask until a full remap.
    if (retired && retired->hsaMapping) {
      for (auto* a : {&retired->frame,&retired->waits}) {
        if (a->host && rocm_hsa_amd_memory_pool_free(a->host)==ncclSuccess) a->reset();
      }
    }
    if (retired && retired->frame.empty() && retired->waits.empty()) retired->backing.clear();
    if (state->budgetDenied.load() && segment)
      state->retryBytes+=segment->metadata.size(); // this segment is about to be destroyed
    state->growthFailed.store(true, std::memory_order_release);
    WARN("CCL-D rank %d could not grow frame pool: %s", state->rank, hipGetErrorString(error));
    return false;
  }
  if (state->elastic) {
    const uint64_t elapsed=clockNano()-begin;
    const uint64_t old=state->growthNs.load(std::memory_order_relaxed);
    state->growthNs.store(std::max(elapsed,old-old/4),std::memory_order_relaxed);
    state->kickAt.store(state->pool.capacity()/2,std::memory_order_relaxed);
  }
  state->asyncGrowths.fetch_add(1, std::memory_order_relaxed);
  INFO(NCCL_INIT, "CCL-D frame pool rank %d comm %016" PRIx64 " grew %u->%u (%s)",
      state->rank, state->commHash, size, state->pool.capacity(), "background");
  return true;
}

static uint64_t ccldNow() { return clockNano(); }

// Only use on a just-cleared wire record. The untouched suffix stays zero.
template<size_t N>
static inline void ccldWireText(char (&dst)[N], const char* src) {
  static_assert(N > 0, "wire field must fit a terminator");
  if (src) for (size_t i = 0; i < N - 1 && src[i]; ++i) dst[i] = src[i];
}

static inline void ccldInitRecord(CcldLogEvent& event, CcldState* state,
                                  CcldLogType type, uint64_t seq, uint64_t now) {
  event = CcldLogEvent{};
  event.magic = 0x444c4343u;
  event.version = 1;
  event.type = type;
  event.hash = state->commHash;
  event.seq = seq;
  event.nowNs = now;
  event.rank = state->rank;
  event.nranks = state->nranks;
  ccldWireText(event.host, state->host);
}

static CcldLogEvent ccldLogBase(CcldState* state, CcldLogType type,
                                uint64_t seq, uint64_t now) {
  CcldLogEvent event;
  ccldInitRecord(event, state, type, seq, now);
  return event;
}

static void ccldPoolSummary(CcldState* state, CcldLogEvent& event) {
  const unsigned visible = state->pool.segments();
  event.reserved = state->pool.capacity(visible);
  event.count = state->peakFrames.load(std::memory_order_acquire);
  event.bytes = state->syncGrowths.load(std::memory_order_relaxed);
  event.windowNs = state->asyncGrowths.load(std::memory_order_relaxed);
  event.mode = state->growthFailed.load(std::memory_order_relaxed);
  if (state->preparedFrameBytes) {
    event.frameBytes = state->preparedFrameBytes;
    event.frameChannels = state->preparedWaitBytes;
  } else {
    for (unsigned i = 0; i < visible; ++i) {
      const auto& segment = state->pool.at(i);
      event.frameBytes += segment.frame.bytes;
      event.frameChannels += segment.waits.bytes;
    }
  }
  snprintf(event.reason, sizeof(event.reason), "%s", "frame_pool_v1");
}

static void ccldWrite(CcldState* state, const CcldLogEvent* events, size_t count) {
  if (state->logQueue != nullptr && state->logQueue->pushBatch(events, count)) return;
  if (events[0].type == CcldLogExchange) {
    // Never inject an exchange ordinal into the Dense dropped-op frontier.
    state->exchangeMissed.fetch_add(count, std::memory_order_release);
    return;
  }
  state->lastDroppedSeq.store(events[count - 1].seq, std::memory_order_relaxed);
  state->logDrops.fetch_add(count, std::memory_order_release);
}

static void ccldWrite(CcldState* state, const CcldLogEvent& event) {
  ccldWrite(state, &event, 1);
}

static void ccldWriteEntered(CcldState* state, const CcldQueuedEntry& slim) {
  if (state->enteredQueue->push(slim)) return;
  state->lastDroppedSeq.store(slim.seq, std::memory_order_relaxed);
  state->logDrops.fetch_add(1, std::memory_order_release);
}

static void ccldExpandEntered(CcldState* state, const CcldQueuedEntry& slim, CcldLogEvent& event) {
  ccldInitRecord(event, state, CcldLogEntered, slim.seq, slim.nowNs);
#ifdef CCLD_HOST_INPUT
  const auto& m = slim.input;
  if (m.kind && m.release <= slim.nowNs && m.cpu <= slim.nowNs - m.release) {
    const uint64_t words[] = {m.begin,m.release,m.cpu,m.kind,slim.seq,state->commHash,slim.nowNs};
    static_assert(sizeof(words)+8 == sizeof(event.reason), "input witness field");
    memcpy(event.reason,"hipInV1",8);
    memcpy(event.reason+8,words,sizeof(words));
  }
#endif
  event.count = slim.count;
  event.bytes = slim.bytes;
  ccldLogReduction(event, slim.reduction);
  if (slim.root >= 0) ccldLogCompletionOnly(event, slim.root);
  ccldWireText(event.op, ncclFuncToString(static_cast<ncclFunc_t>(slim.op & 0x7fffffffu)));
  if ((slim.op >> 31) && !event.reason[0]) {
    // Only AG/RS on entered records. The host input and device wait
    // payloads retain their own independent fields and validation.
    const uint64_t sp[7] = {slim.seq, state->commHash, slim.nowNs, uint64_t(event.rank),
                            uint64_t(event.nranks), slim.count,
                            uint64_t((slim.op & 0x7fffffffu) == ncclFuncAllGather ? 1 : 2)};
    static_assert(sizeof(sp)+8 == sizeof(event.reason), "sequence witness field");
    memcpy(event.reason, "seqSPv1", 8);
    memcpy(event.reason+8, sp, sizeof(sp));
  }
  ccldWireText(event.datatype, ncclDatatypeToString(static_cast<ncclDataType_t>(slim.datatype)));
}

static size_t ccldReadBatch(CcldState* state, CcldLogEvent* batch, size_t capacity) {
  size_t count = 0;
  const uint64_t drops = (!state->writerStop &&
                          state->logDrops.load(std::memory_order_acquire) == 0)
      ? 0 : state->logDrops.exchange(0, std::memory_order_acq_rel);
  if (drops != 0) {
    batch[count] = ccldLogBase(state, CcldLogDropped,
                               state->lastDroppedSeq.load(std::memory_order_relaxed), ccldNow());
    batch[count].count = drops;
    snprintf(batch[count].reason, sizeof(batch[count].reason), "%s", "binary_queue_overflow");
    ++count;
  }
  if (state->exchangeEnabled && count < capacity &&
      state->exchangeMissed.load(std::memory_order_acquire)) {
    auto& notice = batch[count++];
    const uint64_t now = ccldNow();
    notice = ccldLogBase(state, CcldLogExchange, ++state->exchangeLossNotices, now);
    notice.startNs = now;
    notice.reserved = 0x31413241u;
    notice.mode = 4;
    notice.frameGroups = 4;
    notice.count = state->exchangeMissed.exchange(0, std::memory_order_acq_rel);
  }
  while (count < capacity) {
    const CcldLogEvent* event = state->logQueue->peek();
    const CcldQueuedEntry* entered = state->enteredQueue->peek();
    if (entered && (!event || entered->seq <= event->seq)) {
      CcldQueuedEntry slim{};
      if (state->enteredQueue->pop(slim)) ccldExpandEntered(state, slim, batch[count++]);
    } else {
      size_t ready = state->logQueue->popBatch(batch + count, capacity - count);
      if (!ready) break;
      count += ready;
    }
  }
  return count;
}

extern "C" __attribute__((weak, visibility("default"))) void ccldPassiveDiscard(uint64_t, uint64_t);
static void ccldDropped(CcldState* state, uint64_t seq, const char* reason) {
  // This entry can never receive a trustworthy terminal from this plan.
  // Retire the exact native lifetime even if the drop notice itself is lost.
  if (ccldPassiveDiscard) ccldPassiveDiscard(state->commHash, seq);
  CcldLogEvent event = ccldLogBase(state, CcldLogDropped, seq, ccldNow());
  snprintf(event.reason, sizeof(event.reason), "%s", reason);
  ccldWrite(state, event);
}

static uint64_t ccldLoad(const uint64_t* value) {
  return __atomic_load_n(value, __ATOMIC_RELAXED);
}

static bool ccldSample(CcldState* state, CcldState::Segment& segment, unsigned local, bool done, uint64_t pollNs) {
  CcldState::Slot& slot = segment.slots[local];
  const CcldChannel* channels = segment.counts(local, false);
  bool changed=false, observedWait=false;
  // A terminal poll may fall arbitrarily close to the preceding read.
  // Preserve one closed interval between live polls. Its start provides
  // the prefix, the most recent observation certifies another live poll.
  // This keeps a tail of unknown length from overwriting the interval.
  // Long waits before admission can dominate total age. A geometric
  // interval alone then leaves both saved samples before the last entry.
  // Keep the existing short-call spacing, but cap the interval by the
  // geometric mean of elapsed time and the configured polling period.
  // Visits are unchanged. We refresh the same two buffers at O(sqrt(N))
  // checkpoints in N nominal periods before the first regular snapshot.
  // pollNs precedes the reads, hence is a lower bound on the checkpoint.
  const uint64_t age = pollNs > slot.startNs ? pollNs - slot.startNs : 0;
  const bool track = !done && slot.ringWait && !slot.treeWait && state->nranks > 2;
  bool checkpoint = false;
  if (track && slot.lastDumpNs == slot.startNs && age <= UINT32_MAX && age > slot.cutAge) {
    const uint64_t elapsed = age - slot.cutAge;
    // age is at most 32 bits and pollUs is bounded by 1 second.
    checkpoint = elapsed > slot.cutAge / 4 ||
                 elapsed * elapsed >= uint64_t(slot.cutAge) * (state->pollUs * 1000);
  }
  if (checkpoint) {
    slot.priorAge = slot.cutAge;
    slot.cutIndex ^= 1;
    slot.cutAge = uint32_t(age);
  }
  uint64_t progress = 0;
  for (int channel = slot.channelLo; channel <= slot.channelHi; ++channel) {
    CcldState::ChannelSample& sample = slot.channels[channel];
    uint64_t send = 0, recv = 0;
    for (unsigned group = 0; group < slot.activeGroups; ++group) {
      const CcldChannel& counts = channels[channel * state->frameGroups + group];
      send += ccldLoad(&counts.send);
      recv += ccldLoad(&counts.recv);
    }
    // A nonzero Data Wait count belongs to this slot and this incoming
    // channel. Record only its first observation. No extra device stores,
    // snapshots, or reads on the completion-only path.
    if (track && (checkpoint || !sample.firstDataWaitNs)) {
      const auto& edge = slot.ringWait[channel];
      const uint64_t data = ccldLoad(&edge.data);
      if (checkpoint) {
        auto& cut = sample.cuts[slot.cutIndex];
        cut.send = uint32_t(std::min<uint64_t>(send, UINT32_MAX));
        cut.recv = uint32_t(std::min<uint64_t>(recv, UINT32_MAX));
        cut.data = uint32_t(std::min<uint64_t>(data, UINT32_MAX));
        cut.credit = uint32_t(std::min<uint64_t>(ccldLoad(&edge.credit), UINT32_MAX));
      }
      if (!sample.firstDataWaitNs && data) {
        sample.firstDataWaitNs = UINT64_MAX;
        observedWait = true;
      }
    }
    changed |= (send != sample.lastSend || recv != sample.lastRecv);
    if (send != sample.lastSend) ++sample.changesSend;
    if (recv != sample.lastRecv) ++sample.changesRecv;
    sample.lastSend = send;
    sample.lastRecv = recv;
    progress |= send | recv;
  }
  if (observedWait) {
    // Timestamp *after* the batch of reads: the observation upper-bounds
    // the first wait even if this polling thread was briefly descheduled.
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const uint64_t upper = ccldNow();
    for (int c = slot.channelLo; c <= slot.channelHi; ++c)
      if (slot.channels[c].firstDataWaitNs == UINT64_MAX)
        slot.channels[c].firstDataWaitNs = upper;
  }
  if (!done && slot.firstProgressNs == 0 && progress != 0)
    slot.firstProgressNs = ccldNow();
  return changed;
}

static size_t ccldEmitPart(CcldState* state, CcldState::Slot& slot, CcldLogType type,
                        uint64_t now, unsigned part, unsigned parts, CcldLogEvent* records) {
  const bool tree = slot.treeWait != nullptr;
  const CcldWaitChannel* ring = slot.ringWait;
  CcldLogEvent* wait = (tree || ring) ? records : nullptr;
  CcldLogEvent& event = records[wait != nullptr];
  ccldInitRecord(event, state, type, slot.seq, now);
  if (parts > 1) {
    event.version = CCLD_FRAGMENT_VERSION;
    event.reserved = (parts << 16) | (part << 8) | type;
  }
  event.startNs = slot.startNs;
  event.windowNs = now > slot.lastDumpNs ? now - slot.lastDumpNs : 1;
  if (slot.firstProgressNs >= slot.startNs && slot.firstProgressNs < now)
    ccldLogFirstProgress(event, slot.firstProgressNs);
  ccldLogReduction(event, slot.builtinReduction);
  event.count = slot.count;
  event.bytes = slot.bytes;
  const unsigned offset = part * CCLD_RECORD_CHANNELS;
  const unsigned channels = slot.channelHi - slot.channelLo + 1;
  event.nChannels = std::min(CCLD_RECORD_CHANNELS, channels - offset);
  ccldWireText(event.op, slot.op);
  ccldWireText(event.algorithm, slot.algorithm);
  ccldWireText(event.protocol, slot.protocol);
  ccldWireText(event.datatype, slot.datatype);
  if (wait != nullptr) {
    ccldInitRecord(*wait, state, tree ? CcldLogTreeWait : CcldLogRingWait, slot.seq, now);
    wait->version = event.version;
    wait->reserved = parts > 1 ? event.reserved : type;
    wait->nChannels = event.nChannels;
    ccldWireText(event.reason, tree ? "tree_wait_v1" : "ring_wait_v1");
#ifdef CCLD_HOST_INPUT
    if (ring && type==CcldLogComplete) slot.streamTrace.emit(event);
#endif
  }
  for (unsigned i = 0; i < event.nChannels; ++i) {
    const unsigned channel = slot.channelLo + offset + i;
    auto& sample = slot.channels[channel];
    const int parent = slot.activeGroups > 1 ? state->parents[channel] : -1;
    event.channels[i] = {static_cast<int32_t>(channel), parent, sample.lastSend,
        sample.lastRecv, sample.changesSend, sample.changesRecv,
        sample.lastSend - sample.dumpSend, sample.lastRecv - sample.dumpRecv};
    sample.dumpSend = sample.lastSend;
    sample.dumpRecv = sample.lastRecv;
    sample.changesSend = sample.changesRecv = 0;
    if (tree) {
      const ncclTree& topology = state->treeTopology[channel];
      CcldTreeLogChannel row{};
      row.id = channel;
      row.parent = topology.up;
      static_assert(CCLD_TREE_PEERS - 1 == NCCL_MAX_TREE_ARITY, "Tree peer count differs");
      for (unsigned p = 0; p < CCLD_TREE_PEERS - 1; ++p) row.children[p] = topology.down[p];
      for (unsigned p = 0; p < CCLD_TREE_PEERS; ++p) {
        const auto& edge = slot.treeWait[channel].peers[p];
        row.data[p] = std::min<uint64_t>(ccldLoad(&edge.data), UINT32_MAX);
        row.credit[p] = std::min<uint64_t>(ccldLoad(&edge.credit), UINT32_MAX);
      }
      memcpy(&wait->channels[i], &row, sizeof(row));
    } else if (ring) {
      wait->channels[i] = {static_cast<int32_t>(channel), state->ringPrev[channel],
          ccldLoad(&ring[channel].data), ccldLoad(&ring[channel].credit),
          static_cast<uint64_t>(state->ringNext[channel]), 0, 0, 0};
      // Optional RDW1 extension in previously unused Ring payload words.
      // The legacy decoder ignores the suffix. Never reuse Tree fields.
      const uint64_t first = sample.firstDataWaitNs;
      if (first >= slot.startNs && first && first < now && wait->channels[i].send) {
        wait->channels[i].recvChanges = first;
        wait->channels[i].sendDelta = 0x31574452u;
      }
      // RDW2 stores a lower time bound plus two 31-bit counter prefixes.
      // Top bits say whether each direction still made observable progress.
      // Only the optional witness is omitted on overflow. Raw totals are 64-bit.
      // The prefix itself must be later than the analyzer's bound on
      // admission. Do not extrapolate from an earlier checkpoint.
      const bool closed = slot.priorAge && now > slot.startNs && slot.cutAge < now - slot.startNs;
      const auto& cut = sample.cuts[slot.cutIndex ^ unsigned(closed)];
      const uint32_t prefixAge = closed ? slot.priorAge : slot.cutAge;
      if (type == CcldLogComplete && slot.lastDumpNs == slot.startNs && prefixAge &&
          now > slot.startNs && prefixAge < now - slot.startNs &&
          cut.data <= INT32_MAX && cut.credit <= INT32_MAX &&
          cut.send < UINT32_MAX && cut.recv < UINT32_MAX) {
        const uint64_t data = cut.data | (uint64_t(cut.recv < sample.lastRecv) << 31);
        const uint64_t credit = cut.credit | (uint64_t(cut.send < sample.lastSend) << 31);
        wait->channels[i].sendDelta = (uint64_t(0x32574452u) << 32) | prefixAge;
        wait->channels[i].recvDelta = data | (credit << 32);
      }
    }
  }
  // Preserve the entire original per-channel directional payload.
  // The optional aggregate is scoped to a single complete fragment.
  if (ring && type == CcldLogComplete && parts == 1 && !slot.mixedPlan &&
      (!strcmp(slot.op, "AllGather") || !strcmp(slot.op, "ReduceScatter"))) {
    uint64_t mask = 0, least = UINT64_MAX, most = 0;
    const auto* samples = ring + slot.channelHi + 1;
    for (unsigned j = 0; j < event.nChannels; ++j) {
      const auto& cell = samples[slot.channelLo + j];
      const uint64_t ticks = ccldLoad(&cell.data);
      if (!ticks || (ticks>>63) || ccldLoad(&cell.credit)) continue;
      mask |= uint64_t(1) << j;
      least = std::min(least, ticks);
      most = std::max(most, ticks);
    }
    if (mask) {
      ccldWireText(wait->reason, "srcFree1");
      wait->count = mask;
      wait->bytes = least;
      wait->windowNs = most;
    }
  }
  return wait != nullptr ? 2 : 1;
}

static void ccldEmitWide(CcldState* state, CcldState::Slot& slot, CcldLogType type,
                        uint64_t now, unsigned parts) {
  constexpr unsigned maxParts = (MAXCHANNELS + CCLD_RECORD_CHANNELS - 1) / CCLD_RECORD_CHANNELS;
  CcldLogEvent records[2 * maxParts];
  size_t count = 0;
  for (unsigned part = 0; part < parts; ++part)
    count += ccldEmitPart(state, slot, type, now, part, parts, records + count);
  ccldWrite(state, records, count);
}

extern "C" __attribute__((weak, visibility("default"))) void ccldPassiveComplete(uint64_t, uint64_t);
static void ccldEmit(CcldState* state, CcldState::Slot& slot, bool complete, uint64_t now) {
  if (complete && ccldPassiveComplete) ccldPassiveComplete(state->commHash, slot.seq);
  const auto type = complete ? CcldLogComplete : CcldLogSnapshot;
  const unsigned channels = slot.channelHi - slot.channelLo + 1;
  const unsigned parts = (channels + CCLD_RECORD_CHANNELS - 1) / CCLD_RECORD_CHANNELS;
  if (parts == 1) {
    CcldLogEvent records[2];
    const size_t count = ccldEmitPart(state, slot, type, now, 0, 1, records);
    ccldWrite(state, records, count);
  } else {
    ccldEmitWide(state, slot, type, now, parts);
  }
  slot.lastDumpNs = now;
}

static bool ccldSelectEventDevice(CcldState* state, int& currentDevice) {
  if (state->deviceFailed) return false;
  if (state->device == currentDevice) return true;
  const hipError_t status = hipSetDevice(state->device);
  if (status == hipErrorDeinitialized) {
    state->probeRuntimeUnloaded = true;
    return false;
  }
  if (status == hipSuccess) {
    currentDevice = state->device;
    return true;
  }
  state->deviceFailed = true;
  currentDevice = -1;
  WARN("CCL-D rank %d sampler could not select device %d", state->rank, state->device);
  return false;
}

static void ccldResetCompletedSlot(CcldState::Segment& segment, unsigned local, CcldState::Slot& slot) {
  if (auto* marker = segment.completion(local, false))
    __atomic_store_n(marker, 0u, __ATOMIC_RELAXED);
  if (slot.root >= 0 || slot.mixedPlan) return;
  memset(segment.block(local, false), 0, segment.blockBytes);
  if (auto* waits = segment.wait(local, false)) memset(waits, 0, segment.waitBlockBytes);
  std::fill(slot.channels + slot.channelLo, slot.channels + slot.channelHi + 1, CcldState::ChannelSample{});
}

static void ccldCancelFollowers(CcldState* state, std::unique_ptr<CcldState::Followers>& tail) {
  if (!tail) return;
  for (unsigned i=0;i<tail->size;++i)
    ccldDropped(state,tail->tasks[i].seq,"unverified_group_plan");
  tail.reset();
}

static void ccldPollSlot(CcldState* state, CcldState::Segment& segment, unsigned local, int& currentDevice, uint64_t now,
                         bool finishing) {
  CcldState::Slot& slot = segment.slots[local];
  if (state->probeRuntimeUnloaded || slot.phase.load(std::memory_order_acquire) != 2) return;
  if (!slot.done.load(std::memory_order_relaxed) && !slot.eventFailed.load(std::memory_order_relaxed)) {
    bool complete = false;
    if (slot.markerArmed.load(std::memory_order_acquire)) {
      complete = __atomic_load_n(segment.completion(local, false), __ATOMIC_ACQUIRE) == slot.expectedTag;
    } else if (slot.eventRecorded.load(std::memory_order_acquire)) {
      if (!ccldSelectEventDevice(state, currentDevice)) {
        if (state->probeRuntimeUnloaded) return;
        slot.eventFailed.store(true, std::memory_order_relaxed);
        ccldDropped(state, slot.seq, "completion_event_worker_device_setup_failed");
      } else {
#ifdef CCLD_HOST_INPUT
        if (slot.streamTrace.id) slot.streamTrace.sample(state->asyncInput.get());
#endif
        const hipError_t query = hipEventQuery(slot.completionEvent);
        if (query == hipErrorDeinitialized) {
          state->probeRuntimeUnloaded = true;
          return;
        }
        complete = query == hipSuccess;
#ifdef CCLD_HOST_INPUT
        // A marker may have passed between the first poll and completion.
        // Recheck once only, never derive a ready time from completion.
        if (complete && slot.streamTrace.id && !slot.streamTrace.ready)
          slot.streamTrace.sample(state->asyncInput.get());
#endif
        if (!complete && query != hipErrorNotReady) {
          slot.eventFailed.store(true, std::memory_order_relaxed);
          ccldDropped(state, slot.seq, "completion_event_query_failed");
        }
      }
    }
    if (complete) {
      slot.endNs.store(ccldNow(), std::memory_order_relaxed);
      slot.done.store(true, std::memory_order_release);
    }
  }
  if (slot.eventFailed.load(std::memory_order_acquire) && slot.followers)
    ccldCancelFollowers(state,slot.followers);
  const bool done = slot.done.load(std::memory_order_acquire);
  const bool completionOnly = slot.root >= 0 || slot.mixedPlan;
  const bool moved = !completionOnly && ccldSample(state, segment, local, done, now);
  if (done) {
    const uint64_t endNs = slot.endNs.load(std::memory_order_relaxed);
    if (!completionOnly) {
      if (state->witness.fresh && slot.ringWait && endNs>slot.startNs)
        state->witness.learn(slot.watch,slot.startNs,endNs);
      ccldEmit(state, slot, true, endNs);
    } else if (state->abortFlag && __atomic_load_n(state->abortFlag, __ATOMIC_ACQUIRE)) {
      ccldDropped(state, slot.seq, "completion_only_aborted");
      ccldCancelFollowers(state,slot.followers);
    } else {
      if (ccldPassiveComplete) ccldPassiveComplete(state->commHash, slot.seq);
      CcldLogEvent event = ccldLogBase(state, CcldLogComplete, slot.seq, endNs);
      event.startNs = slot.startNs;
      event.count = slot.count;
      event.bytes = slot.bytes;
      snprintf(event.op, sizeof(event.op), "%s", slot.op);
      snprintf(event.datatype, sizeof(event.datatype), "%s", slot.datatype);
      ccldLogReduction(event, slot.builtinReduction);
      ccldLogCompletionOnly(event, slot.root, slot.mixedPlan);
      if (slot.mixedPlan && !slot.followers &&
          (!strcmp(slot.algorithm, "Symmetric") || !strcmp(slot.algorithm, "PAT"))) {
        ccldWireText(event.algorithm, slot.algorithm);
        ccldWireText(event.protocol, slot.protocol);
      }
      ccldWrite(state, event);
      if (slot.followers) {
        // A single fence closes all entries. No synthetic channel samples,
        // individual completion order or per-bucket progress are claimed.
        for (unsigned i=0;i<slot.followers->size;++i) {
          auto& member=slot.followers->tasks[i];
          auto& saved=member.start;
          if (ccldPassiveComplete) ccldPassiveComplete(state->commHash,member.seq);
          auto item=ccldLogBase(state,CcldLogComplete,member.seq,endNs);
          item.startNs=saved.ns; item.count=saved.count; item.bytes=saved.bytes;
          ccldWireText(item.op,saved.op); ccldWireText(item.datatype,saved.datatype);
          ccldLogReduction(item,saved.builtinReduction);
          ccldLogCompletionOnly(item,-1,true);
          ccldWrite(state,item);
        }
        slot.followers.reset();
      }
    }
    ccldResetCompletedSlot(segment, local, slot);
    state->activeFrames.fetch_sub(1, std::memory_order_release);
    if (state->fuseLaunchEvent)
      state->launchFence.complete(slot.completionEvent, state->spareLaunchEvent);
    slot.phase.store(0, std::memory_order_release);
    segment.available.retire(local);
  } else if (!completionOnly && ((state->witness.fresh && slot.ringWait && !slot.treeWait) ?
            state->witness.due(slot.watch,now,slot.startNs,slot.lastDumpNs,moved,
                               state->cadence.interval(state->dumpNs),finishing) :
            (finishing || (now >= slot.lastDumpNs &&
             now - slot.lastDumpNs >= (slot.treeWait ? state->treeDumpNs : state->cadence.interval(state->dumpNs)))))) {
    if (!slot.treeWait) state->cadence.snapshot();
    ccldEmit(state, slot, false, ccldNow());
  }
}

#include "ccld_exchange.inc"
#include "ccld_peer.inc"
#include "ccld_pp_endpoint.inc"

static uint64_t ccldDemandPeriod(uint64_t normal, uint64_t snapshot,
                                 unsigned depth, unsigned limit, bool regular,
                                 bool polled, unsigned retired, unsigned& misses) {
  if (regular || !depth || !limit || depth >= limit / 4 || retired) {
    misses = 0;
  } else if (polled && misses < 3) {
    ++misses;
  }
  if (!regular && !depth) return UINT64_MAX;
  // A snapshot must still have at least 32 probe opportunities. Never
  // shorten an operator-selected base period. A Dense frame overrides EP.
  return std::max(normal, std::min(normal << misses, snapshot / 32));
}

static void ccldPoll(CcldState* state, int& currentDevice, uint64_t now, bool finishing) {
  state->cadence.refresh(now);
  ccldPpPoll(state, currentDevice, now, finishing);
  if (state->demandProbe && !finishing &&
      !state->activeFrames.load(std::memory_order_acquire)) return;
  const unsigned visible = state->pool.segments();
  for (unsigned i = 0; i < visible; ++i) {
    auto& segment = state->pool.at(i);
    segment.available.forEachClaimed([&](unsigned local) {
      ccldPollSlot(state, segment, local, currentDevice, now, finishing);
    });
  }
}

// Registry locks only serialize worker loops and communicator lifecycle.
// Collective enqueue keeps using its own bounded queue and frame slots.
class CcldProcessWorkers {
  std::mutex probeMu, writerMu;
  std::mutex probeWakeMu;
  std::condition_variable probeCv, probeRetiredCv, writerCv;
  uint64_t probeGeneration = 0;
  std::vector<CcldState*> probes, writers;
  std::thread probe, writer;
  bool stopProbe = false, stopWriter = false;
  std::mutex growthMu;
  std::condition_variable growthCv;
  std::vector<CcldState*> expandable;
  std::thread grower;
  CcldState* growing = nullptr;
  bool stopGrowth = false;
  CcldNodeStream stream;
  std::string socketPath;
  size_t onlineUsers = 0;
  bool connected = false;
  uint64_t connectionGeneration = 0, reconnectAtNs = 0, reconnectDelayMs = 10;

  // Probe-side prediction includes time to the next poll and observed
  // provisioning latency. A submission crossing the watermark can also wake
  // the worker between polls. Neither path waits for the growth mutex.
  void forecast(CcldState* s,uint64_t now) {
    const unsigned cap=s->pool.capacity();
    const uint64_t seq=s->sequence.current();
    const unsigned active=s->activeFrames.load(std::memory_order_relaxed);
    uint64_t lead=0;
    if (s->lastSample && now>s->lastSample && seq>=s->lastCount) {
      const auto delta=std::min<uint64_t>(seq-s->lastCount,cap);
      const auto horizon=std::min<uint64_t>(1000000000,s->pollUs*1000+s->growthNs.load());
      lead=(delta*horizon)/(now-s->lastSample);
    }
    s->lastCount=seq; s->lastSample=now;
    const unsigned reserve=std::min<unsigned>(cap/2,std::max<uint64_t>(cap/4,lead));
    const unsigned kick=cap-reserve;
    s->kickAt.store(kick,std::memory_order_relaxed);
    // Admission pressure is not a driver failure. If the competing
    // reservation has gone away, retry on the next active probe instead of
    // waiting for a heartbeat. The grower still performs the authoritative CAS.
    if (s->growthFailed.load(std::memory_order_relaxed) && s->budgetDenied.load()) {
      std::unique_lock<std::mutex> guard(s->segmentMu,std::try_to_lock);
      if (guard && s->growthFailed.load() && s->budgetDenied.load() &&
          ccldProcessBudget().fits(s->retryBytes)) {
        s->growthFailed.store(false, std::memory_order_release);
        s->retry=0;
        nudge(s);
      }
    }
    if (active>=kick) nudge(s);
  }

  void cool(CcldState* s) {
    unsigned cap=s->pool.capacity();
    unsigned peak=s->windowHigh.exchange(0);
    peak=std::max(peak,s->activeFrames.load());
    const unsigned pressure=s->pressure.exchange(0);
    if (pressure || cap>s->maxVisible) {
      s->quiet=0; s->cooldown=s->shrinkWindows;
    }
    s->maxVisible=cap;
    // Retry temporary allocation failure from a worker on a bounded backoff.
    if (s->growthFailed.load()) {
      if (++s->retry>=s->backoff) {
        s->retry=0;
        std::unique_lock<std::mutex> guard(s->segmentMu,std::try_to_lock);
        auto* parked=guard ? s->pool.suspended() : nullptr;
        if (guard && (!s->budgetDenied.load() || ccldProcessBudget().fits(s->retryBytes)) &&
            (!parked || (parked->frame.empty() && parked->waits.empty()))) {
          s->backoff=std::min(8u,2*s->backoff);
          s->growthFailed.store(false);
          nudge(s);
        }
      }
      return;
    }
    if (cap>s->initialFrames) s->retry=0;
    if (!pressure && s->quiet) s->backoff=1;
    if (s->cooldown) { --s->cooldown;return; }
    if (cap<=s->initialFrames || s->growthRequest.load() || s->callbacksOutstanding.load()) {
      s->quiet=0;return;
    }
    std::unique_lock<std::mutex> guard(s->segmentMu,std::try_to_lock);
    if (!guard || s->pool.capacity()!=cap) { s->quiet=0;return; }
    auto& tail=s->pool.at(s->pool.segments()-1);
    if (!tail.hsaMapping || 2*peak>tail.available.first) { s->quiet=0;return; }
    if (++s->quiet<s->shrinkWindows) return;
    std::unique_lock<std::mutex> lock(growthMu,std::try_to_lock);
    if (!lock || s->oldFrame || s->oldWait || growing==s || s->growthRequest.load()) return;
    auto* seg=s->pool.suspendTail();
    if (!seg) return;
    // No active slot can reference these allocations. Keep events and slot
    // metadata stable for the fused launch fence. Free on the growth worker.
    s->oldFrame=seg->frame.host;s->oldWait=seg->waits.host;
    s->retiredBytes=seg->backing.detach();
    seg->frame.reset();seg->waits.reset();
    s->quiet=0;s->maxVisible=s->pool.capacity();++s->trims;
    s->kickAt.store(s->maxVisible/2);
    growthCv.notify_one();
  }

  void requestGrowth(CcldState* state) {
    const unsigned size = state->pool.capacity();
    if (size >= state->maxFrames || state->peakFrames.load(std::memory_order_acquire) * 4 < size * 3 ||
        state->growthFailed.load(std::memory_order_acquire) ||
        state->growthRequest.load(std::memory_order_relaxed) != 0) return;
    {
      std::lock_guard<std::mutex> lock(growthMu);
      state->growthRequest.store(size, std::memory_order_relaxed);
    }
    growthCv.notify_one();
  }

  void growLoop() {
    (void)pthread_setname_np(pthread_self(), "ccld-grow");
    std::unique_lock<std::mutex> lock(growthMu);
    while (true) {
      auto next = expandable.end();
      growthCv.wait(lock, [&] {
        if (stopGrowth) return true;
        next = std::find_if(expandable.begin(), expandable.end(), [](CcldState* state) {
          return state->growthRequest.load(std::memory_order_relaxed) != 0 || state->oldFrame || state->oldWait ||
                 (state->pp && state->pp->action.load(std::memory_order_relaxed));
        });
        return next != expandable.end();
      });
      if (stopGrowth) return;
      CcldState* state = *next;
      const unsigned size = state->growthRequest.exchange(0, std::memory_order_relaxed);
      growing = state;
      void* oldFrame=state->oldFrame;void* oldWait=state->oldWait;
      state->oldFrame=state->oldWait=nullptr;
      const uint64_t debt=state->retiredBytes;state->retiredBytes=0;
      lock.unlock();
      if (state->pp) {
        const int change=state->pp->action.load(std::memory_order_acquire);
        if (change) {
          state->pp->resize(change);
          state->pp->action.store(0,std::memory_order_release);
        }
      }
      if (size && state->pool.capacity()==size) ccldGrowFramePool(state, size);
      if (oldFrame || oldWait) {
        bool ok=true;
        if (oldFrame && rocm_hsa_amd_memory_pool_free(oldFrame)!=ncclSuccess) ok=false;
        if (oldWait && rocm_hsa_amd_memory_pool_free(oldWait)!=ncclSuccess) ok=false;
        if (ok) { ccldProcessBudget().release(debt);++state->reclaims; } else ++state->reclaimErrors;
      }
      lock.lock();
      growing = nullptr;
      growthCv.notify_all();
    }
  }

  void retireProbe() {
    stopProbe = true;
    for (auto* state : probes) state->probeDone = true;
    probes.clear();
    probeRetiredCv.notify_all();
  }

  void probeLoop() {
    (void)pthread_setname_np(pthread_self(), "ccld-probe");
    ccldPlaceWorker("probe");
    int currentDevice = -1;
    uint64_t commonNext = 0;
    while (true) {
      std::unique_lock<std::mutex> wakeLock(probeWakeMu);
      const uint64_t generation = probeGeneration;
      wakeLock.unlock();

      uint64_t deadline = UINT64_MAX;
      {
        std::unique_lock<std::mutex> lock(probeMu);
        if (stopProbe) return;
        // Only this thread removes entries. detach waits for probeDone.
        // Registration can append and reallocate while the lock is dropped,
        // so retain a state pointer and an index, never an iterator.
        const uint64_t scan = ccldNow();
        const bool due = scan >= commonNext;
        uint64_t commonPeriod = UINT64_MAX;
        size_t index = 0;
        for (size_t left = probes.size(); left; --left) {
          CcldState* state = probes[index];
          uint64_t now = ccldNow();
          if (state->probeStop) {
            lock.unlock();
            ccldPoll(state, currentDevice, now, true);
            lock.lock();
            if (state->probeRuntimeUnloaded) {
              retireProbe();
              return;
            }
            probes.erase(probes.begin() + index);
            state->probeDone = true;
            probeRetiredCv.notify_all();
            continue;
          }
          if (state->coalesceProbeWake && state->nextPollNs && now >= state->nextPollNs)
            state->wakeGate.disarm();
          const auto previous = state->demandProbe ? state->pp->retiredPlans : 0;
          bool polled = false;
          if (state->clockedProbe && !state->demandProbe)
            commonPeriod = std::min(commonPeriod, state->pollUs * uint64_t{1000});
          const auto pressure = [state]() {
            return state->drainAt && (state->activeFrames.load(std::memory_order_acquire) >= state->drainAt ||
                (state->pp && state->pp->inFlight.load(std::memory_order_acquire) >= state->drainAt));
          };
          const bool scheduled = state->clockedProbe ? due : now >= state->nextPollNs;
          if ((scheduled || (pressure() && now >= state->nextDrainNs)) &&
              (state->activeFrames.load(std::memory_order_acquire) != 0 || ccldPpBusy(state))) {
            if (state->pp && state->pp->inFlight.load(std::memory_order_relaxed) >=
                state->pp->trigger.load(std::memory_order_relaxed))
              planRequest(*state->pp);
            if (state->elastic) forecast(state,now);
            else if (state->expandable()) requestGrowth(state);
            lock.unlock();
            ccldPoll(state, currentDevice, now, false);
            polled = true;
            lock.lock();
            if (state->probeRuntimeUnloaded) {
              retireProbe();
              return;
            }
            if (state->drainAt) state->nextDrainNs = ccldNow() + 1000000;
            if (!state->clockedProbe && scheduled) state->nextPollNs = ccldNow() + state->pollUs * 1000;
            if (state->coalesceProbeWake) state->wakeGate.arm();
          }
          if (state->demandProbe) {
            const auto period = ccldDemandPeriod(state->pollUs*1000, state->dumpNs,
                state->pp->inFlight.load(std::memory_order_acquire),
                state->pp->batches.size(),
                state->activeFrames.load(std::memory_order_acquire) != 0, polled,
                state->pp->retiredPlans != previous, state->emptySweeps);
            commonPeriod = std::min(commonPeriod,period);
          }
          if (pressure()) deadline = std::min(deadline, state->nextDrainNs);
          // Honor the original earliest possible poll time after an idle
          // transition. At most one timer fires after an isolated final poll.
          if (!state->clockedProbe && ((state->coalesceProbeWake && now < state->nextPollNs) ||
              (state->activeFrames.load(std::memory_order_acquire) != 0 || ccldPpBusy(state)))) {
            deadline = std::min(deadline, state->nextPollNs);
          }
          // RCCL also uses the dump period for fine Tree snapshots.
          // Park idle communicators until a heartbeat even in that mode.
          const uint64_t heartbeatNs = std::max(state->dumpNs, uint64_t{1000000000});
          if (now - state->lastHeartbeatNs >= heartbeatNs) {
            if (state->pp && state->pp->elastic()) {
              auto& pp=*state->pp;
              std::unique_lock<std::mutex> journal(pp.mutex,std::try_to_lock);
              if (journal && !pp.action.load(std::memory_order_acquire)) {
                const unsigned cap=pp.batches.size();
                if (cap<pp.ceiling && pp.trigger.load()>cap) pp.trigger.store(cap/2);
                if (pp.quietTail()) planRequest(pp,-1);
              }
            }
            if (state->elastic) cool(state);
            CcldLogEvent heartbeat = ccldLogBase(state, CcldLogHeartbeat, state->sequence.current(), now);
            ccldPoolSummary(state, heartbeat);
            ccldWrite(state, heartbeat);
            state->lastHeartbeatNs = now;
          }
          deadline = std::min(deadline, state->lastHeartbeatNs + heartbeatNs);
          ++index;
        }
        if (commonPeriod != UINT64_MAX) {
          // Registry changes may shorten deadlines. Skip missed ticks.
          if (due) {
            commonNext = scan + commonPeriod;
            const uint64_t end = ccldNow();
            if (commonNext <= end) commonNext = end + commonPeriod;
          } else {
            commonNext = std::min(commonNext, scan + commonPeriod);
          }
          deadline = std::min(deadline, commonNext);
        } else commonNext = 0;
      }

      // A transition during the scan changes the generation. A transition
      // during parking shares this lock with the condition-variable wait.
      wakeLock.lock();
      auto ready = [this, generation] { return probeGeneration != generation; };
      if (deadline == UINT64_MAX) {
        probeCv.wait(wakeLock, ready);
      } else {
        const uint64_t now = ccldNow();
        if (deadline > now) probeCv.wait_for(wakeLock, std::chrono::nanoseconds(deadline - now), ready);
      }
    }
  }

  void deferReconnect() {
    reconnectAtNs = ccldNow() + reconnectDelayMs * 1000000;
    reconnectDelayMs = std::min<uint64_t>(reconnectDelayMs * 2, 1000);
  }

  void connectWriter(std::unique_lock<std::mutex>& lock) {
    if (!onlineUsers || connected || ccldNow() < reconnectAtNs) return;
    // The socket path stays pinned by the writer registry until onlineUsers reaches zero.
    const char* path = socketPath.c_str();
    constexpr char preface[] = "CCLDMS01";
    lock.unlock();
    const bool ready = stream.open(path) && stream.write(preface, sizeof(preface) - 1);
    if (!ready) stream.close();
    lock.lock();
    if (ready) {
      connected = true;
      ++connectionGeneration;
      reconnectAtNs = 0;
      reconnectDelayMs = 10;
    } else {
      deferReconnect();
    }
  }

  void send(const CcldLogEvent* batch, size_t n) {
    if (n && connected && !stream.write(batch, n * sizeof(CcldLogEvent))) {
      connected = false;
      stream.close();
      deferReconnect();
      WARN("CCL-D shared writer lost its node agent");
    }
  }

  void writerLoop() {
    (void)pthread_setname_np(pthread_self(), "ccld-writer");
    ccldPlaceWorker("writer");
    constexpr size_t perComm = 16, maxBatch = 64;
    CcldLogEvent mixed[maxBatch], file[perComm];
    while (true) {
      std::unique_lock<std::mutex> lock(writerMu);
      if (stopWriter) return;
      if (writers.empty()) {
        writerCv.wait(lock);
        continue;
      }
      connectWriter(lock);
      if (stopWriter) return;
      size_t used = 0;
      bool worked = false;
      // detach cannot free this state until this worker reports writerDone.
      // No iterator survives an unlock, including the final socket flush.
      size_t index = 0;
      for (size_t left = writers.size(); left; --left) {
        CcldState* state = writers[index];
        if (!state->output && used + perComm + 3 > maxBatch) {
          lock.unlock();
          send(mixed, used);
          lock.lock();
          used = 0;
        }
        if (!state->output && !connected) {
          // Preserve queued records for a retry. Destruction remains bounded
          // during an outage and leaves the interrupted coverage explicit.
          if (!state->writerStop) {
            ++index;
            continue;
          }
          --onlineUsers;
          writers.erase(writers.begin() + index);
          state->writerDone = true;
          writerCv.notify_all();
          continue;
        }
        if (!state->output && state->writerGeneration != connectionGeneration) {
          mixed[used++] = state->registration;
          if (state->writerGeneration) {
            // A disconnected stream may have delivered only the start of a batch.
            // Drop overlap through this operation so it cannot complete an old fragment.
            state->lostThrough = state->sequence.current();
            auto gap = ccldLogBase(state, CcldLogDropped, state->lostThrough, ccldNow());
            std::strncpy(gap.reason, "agent_reconnect", sizeof(gap.reason) - 1);
            mixed[used++] = gap;
          }
          state->writerGeneration = connectionGeneration;
          worked = true;
        }
        size_t n = ccldReadBatch(state, state->output ? file : mixed + used, perComm);
        if (n) {
          worked = true;
          if (!state->output) {
            CcldLogEvent* begin = mixed + used;
            if (state->lostThrough) {
              CcldLogEvent* end = std::remove_if(begin, begin + n, [state](const CcldLogEvent& event) {
                return event.seq <= state->lostThrough;
              });
              used += end - begin;
            } else {
              used += n;
            }
          } else if (!state->ioFailed) {
            lock.unlock();
            if (fwrite(file, sizeof(CcldLogEvent), n, state->output) != n || fflush(state->output) != 0) {
              state->ioFailed = true;
              WARN("CCL-D shared writer lost a file sink");
            }
            lock.lock();
          }
        }
        if (n || !state->writerStop) {
          ++index;
          continue;
        }
        CcldLogEvent end = ccldLogBase(state, CcldLogEnd, state->sequence.next(), ccldNow());
        ccldPoolSummary(state, end);
        if (!state->output) {
          mixed[used++] = end;
          --onlineUsers;
        } else if (!state->ioFailed) {
          lock.unlock();
          if (fwrite(&end, sizeof(end), 1, state->output) != 1 || fflush(state->output) != 0)
            WARN("CCL-D shared writer could not finish a file sink");
          lock.lock();
        }
        writers.erase(writers.begin() + index);
        state->writerDone = true;
        writerCv.notify_all();
      }
      // Capture the connection epoch under the registry lock. Even if a
      // new first user arrives during send, never reuse the old connection.
      const bool retire = onlineUsers == 0 && !socketPath.empty();
      if (retire) socketPath.clear();
      if (used || retire) {
        lock.unlock();
        send(mixed, used);
        if (retire) {
          stream.close();
          connected = false;
          reconnectAtNs = 0;
          reconnectDelayMs = 10;
        }
        lock.lock();
      }
      if (!worked && !writers.empty()) writerCv.wait_for(lock, std::chrono::milliseconds(2));
    }
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(growthMu);
      stopGrowth = true;
    }
    growthCv.notify_all();
    {
      std::lock_guard<std::mutex> lock(probeMu);
      stopProbe = true;
    }
    wakeProbe();
    {
      std::lock_guard<std::mutex> lock(writerMu);
      stopWriter = true;
    }
    writerCv.notify_all();
    if (probe.joinable()) probe.join();
    if (writer.joinable()) writer.join();
    if (grower.joinable()) grower.join();
  }

 public:
  CcldProcessWorkers() {
    probe = std::thread(&CcldProcessWorkers::probeLoop, this);
    try {
      writer = std::thread(&CcldProcessWorkers::writerLoop, this);
    } catch (...) {
      stop();
      throw;
    }
  }
  ~CcldProcessWorkers() { stop(); }

  void wakeProbe() {
    std::lock_guard<std::mutex> lock(probeWakeMu);
    ++probeGeneration;
    probeCv.notify_one();
  }

  // Never wait behind a mapping request on the submission thread. A
  // skipped notification is retried at the next probe or reservation.
  void planRequest(CcldPpJournal& pp, int change=1) {
    if (!pp.elastic() || pp.action.load(std::memory_order_relaxed)) return;
    std::unique_lock<std::mutex> lock(growthMu,std::try_to_lock);
    if (!lock || pp.action.load(std::memory_order_acquire)) return;
    pp.action.store(change,std::memory_order_release);
    growthCv.notify_one();
  }

  void nudge(CcldState* s) {
    const unsigned size=s->pool.capacity();
    if (size>=s->maxFrames || s->growthFailed.load() || s->growthRequest.load()) return;
    std::unique_lock<std::mutex> lock(growthMu,std::try_to_lock);
    if (!lock || growing==s || s->growthRequest.load() || s->pool.capacity()!=size) return;
    s->growthRequest.store(size);
    growthCv.notify_one();
  }

  bool attach(CcldState* state, const char* path) {
    std::unique_lock<std::mutex> plock(probeMu, std::defer_lock);
    std::unique_lock<std::mutex> wlock(writerMu, std::defer_lock);
    std::lock(plock, wlock);
    if (stopProbe || stopWriter) return false;
    probes.reserve(probes.size() + 1);
    writers.reserve(writers.size() + 1);
    std::unique_lock<std::mutex> growthLock(growthMu, std::defer_lock);
    if (state->needsGrower()) {
      growthLock.lock();
      expandable.reserve(expandable.size() + 1);
      if (!grower.joinable()) grower = std::thread(&CcldProcessWorkers::growLoop, this);
    }
    if (path) {
      if (!onlineUsers) socketPath = path;
      else if (socketPath != path) return false;
      ++onlineUsers;
    }
    state->lastHeartbeatNs = ccldNow();
    probes.push_back(state);
    writers.push_back(state);
    if (state->needsGrower()) expandable.push_back(state);
    wakeProbe();
    writerCv.notify_one();
    return true;
  }

  void detach(CcldState* state) {
    if (state->needsGrower()) {
      std::unique_lock<std::mutex> lock(growthMu);
      expandable.erase(std::remove(expandable.begin(), expandable.end(), state), expandable.end());
      growthCv.wait(lock, [this, state] { return growing != state; });
    }
    {
      std::unique_lock<std::mutex> lock(probeMu);
      state->probeStop = true;
      wakeProbe();
      probeRetiredCv.wait(lock, [state] { return state->probeDone; });
    }
    {
      std::unique_lock<std::mutex> lock(writerMu);
      state->writerStop = true;
      writerCv.notify_all();
      writerCv.wait(lock, [state] { return state->writerDone; });
    }
  }
};

static CcldProcessWorkers& ccldProcessWorkers() {
  static CcldProcessWorkers workers;
  return workers;
}

static void ccldDone(void* data) {
  CcldCallback* callback = static_cast<CcldCallback*>(data);
  CcldState* state = callback->state;
  CcldState::Slot& slot = *callback->slot;
  slot.endNs.store(ccldNow(), std::memory_order_relaxed);
  slot.done.store(true, std::memory_order_release);
  delete callback;
  // This must be the callback's last access to state.
  state->callbacksOutstanding.fetch_sub(1, std::memory_order_release);
}

} // namespace

void ccldInit(struct ncclComm* comm) {
  if (comm == nullptr || !ccldEnabled()) return;
  const uint64_t mode = ccldEnvNumber("NCCL_CCLD_MODE", 1, 0, 2);
  if (mode != 1) {
    WARN("CCL-D RCCL prototype supports mode 1 only; telemetry disabled");
    return;
  }
  if (comm->nChannels < 1 || comm->nChannels > MAXCHANNELS) {
    WARN("CCL-D channel count %d is outside the supported frame range", comm->nChannels);
    return;
  }

  const char* outputDir = ncclGetEnv("NCCL_CCLD_OUT_DIR");
  const char* nodeSocket = ncclGetEnv("NCCL_CCLD_NODE_SOCKET");
  if (!CcldRetention::select(outputDir, nodeSocket)) return;
  if ((!outputDir || !*outputDir) && (!nodeSocket || !*nodeSocket)) {
    WARN("CCL-D requires NCCL_CCLD_NODE_SOCKET or NCCL_CCLD_OUT_DIR for binary telemetry");
    return;
  }
  const size_t pending=ccldEnvNumber("NCCL_CCLD_PENDING_SLOTS",1024,256,16384);
  // Respect explicit sizing, including legacy fixed pools and small budgets.
  const bool automatic = !ncclGetEnv("NCCL_CCLD_INIT_FRAMES") &&
      !ncclGetEnv("NCCL_CCLD_FRAME_BLOCKS") && !ncclGetEnv("NCCL_CCLD_MAX_FRAMES") &&
      !ncclGetEnv("NCCL_CCLD_PROCESS_BUDGET_BYTES");
  const size_t q=ccldEnvNumber("NCCL_CCLD_QUEUE_SLOTS",automatic ? 512 : 128,128,4096);
  const bool recordPp=ccldEnvNumber("NCCL_CCLD_P2P_ENABLE",0,0,1)!=0;
  const bool exchange=ccldEnvNumber("NCCL_CCLD_ALLTOALL_ENABLE",0,0,1)!=0;
  const bool withPp=recordPp || exchange;
  const uint64_t baseBytes=sizeof(CcldState)+CcldPendingTable<>::storageBytes(pending)+
      sizeof(CcldQueue<CcldLogEvent>)+CcldQueue<CcldLogEvent>::storageBytes(q)+
      sizeof(CcldQueue<CcldQueuedEntry>)+CcldQueue<CcldQueuedEntry>::storageBytes(q)+
      MAXCHANNELS*sizeof(ncclTree)+(withPp ? sizeof(CcldPpJournal)+uint64_t(comm->nRanks)*sizeof(std::array<uint64_t,2>) : 0);
  auto& bank=ccldProcessBudget();
  CcldBudgetCharge reservation;
  if (!reservation.claim(bank,baseBytes)) {
    WARN("CCL-D process budget refused registration comm=%016" PRIx64 " rank=%d bytes=%" PRIu64,
         comm->commHash,comm->rank,baseBytes);
    return;
  }
  CcldState* state = new (std::nothrow) CcldState(pending,std::move(reservation));
  if (!state || !state->pending.valid() || !state->sequence.lockFree()) {
    delete state;
    WARN("CCL-D state allocation failed");
    return;
  }
  state->mode = mode;
  state->exchangeEnabled = exchange;
  state->ppEnabled = recordPp;
  state->countMode = static_cast<uint8_t>(ccldEnvNumber(
      "NCCL_CCLD_COUNT_MODE", CcldCountBuffered, CcldCountLegacy, CcldCountSilent));
  state->commHash = comm->commHash;
  state->rank = comm->rank;
  state->nranks = comm->nRanks;
  state->device = comm->cudaDev;
  state->abortFlag = comm->abortFlag;
  if (withPp) {
    try {
      state->pp.reset(new CcldPpJournal(comm->nRanks));
      const auto maxPlans=unsigned(ccldEnvNumber("NCCL_CCLD_EP_PLAN_SLOTS",
          CcldPpJournal::maximum,CcldPpJournal::first,CcldPpJournal::maximum));
      if (!state->pp->initialize(comm,exchange,maxPlans,
              unsigned(ccldEnvNumber("NCCL_CCLD_QUIET_WINDOWS",8,2,256)))) {
        WARN("CCL-D rank %d cannot admit the initial plan page",state->rank);
        state->pp.reset();
      }
    } catch (const std::bad_alloc&) {
      WARN("CCL-D rank %d could not allocate the P2P journal", state->rank);
    }
  }
  gethostname(state->host, sizeof(state->host) - 1);
  state->pollUs = ccldEnvNumber("NCCL_CCLD_POLL_US", 200, 20, 1000000);
  state->clockedProbe = ccldEnvNumber("NCCL_CCLD_COMMON_PROBE", 0, 0, 1) == 1;
  state->coalesceProbeWake = !state->clockedProbe && ccldEnvNumber("NCCL_CCLD_COALESCE_WAKE", 0, 0, 1) == 1;
  state->dumpNs = ccldEnvNumber("NCCL_CCLD_DUMP_MS", 1000, 1, 60000) * 1000000ull;
  if (ccldEnvNumber("CCLD_EVENT21",0,0,1))
    state->witness.init(state->commHash, ccldEnvNumber("CCLD_BACKGROUND_MS",0,0,60000),
                        ccldEnvNumber("CCLD_PROOF_MS",150,24,150),comm->nNodes>1,
                        ccldEnvNumber("CCLD_DEADLINE_MS",1000,300,60000));
  state->cadence.attach(state->commHash,state->nranks,unsigned(state->dumpNs/1000000));
  state->treeDumpNs = ccldEnvNumber("NCCL_CCLD_TREE_SNAPSHOT_MS", state->dumpNs / 1000000ull, 1, 60000) * 1000000ull;
  const char* completion = ncclGetEnv("NCCL_CCLD_COMPLETION");
  state->useEvent = completion == nullptr || strcmp(completion, "hostfunc") != 0;
  state->planLifetime=state->useEvent && ccldEnvNumber("NCCL_CCLD_BATCH_FENCE",0,0,1);
  const bool markerRequested =
      state->useEvent && ((completion && !strcmp(completion, "stream_memop")) ||
                          ccldEnvNumber("NCCL_CCLD_STREAM_MEMOP", 0, 0, 1) == 1);
  // Use the launch's end event for eligible plans. A separate record after
  // launch can block the host before peers have submitted the matching work.
  // The launch fence retains ownership until both RCCL and the poller are done.
  const bool fuseRequested = ccldEnvNumber("NCCL_CCLD_FUSED_END_EVENT", 1, 0, 1) == 1;
  // MSCCL also waits on and records comm->doneEvent outside these launch paths.
  state->fuseLaunchEvent = fuseRequested && state->useEvent && !markerRequested && !mscclEnabled();
  if (state->fuseLaunchEvent) {
    hipEvent_t spare = nullptr;
    if (hipEventCreateWithFlags(&spare, hipEventDisableTiming) == hipSuccess)
      state->spareLaunchEvent = spare;
    else
      state->fuseLaunchEvent = false;
  }
  if (state->pp)
    state->pp->fuse = state->fuseLaunchEvent &&
        ccldEnvNumber("NCCL_CCLD_PP_FUSED_END_EVENT", exchange && !recordPp ? 1 : 0, 0, 1) == 1;
  state->demandProbe = state->clockedProbe && state->exchangeEnabled &&
      state->pp && state->pp->fuse && !state->ppEnabled &&
      ccldEnvNumber("NCCL_CCLD_EP_DEMAND_PROBE", 0, 0, 1);
  INFO(NCCL_INIT, "CCL-D completion rank=%d requested_fusion=%d eligible=%d",
       state->rank, int(fuseRequested), int(state->fuseLaunchEvent));
  if (fuseRequested && !state->fuseLaunchEvent)
    INFO(NCCL_INIT, "CCL-D rank %d retains original completion mode (fusion unavailable)", state->rank);
  if (markerRequested) {
    state->writeValue32 = reinterpret_cast<CcldWriteValue32>(dlsym(RTLD_DEFAULT, "hipStreamWriteValue32"));
    if (!state->writeValue32)
      INFO(NCCL_INIT, "CCL-D rank %d stream memop unavailable, using event completion", state->rank);
  }
#ifdef CCLD_FAULT_INJECTION
  const char* faultKind = ncclGetEnv("NCCL_CCLD_FAULT_KIND");
  if (faultKind != nullptr && strcmp(faultKind, "H3") == 0) state->faultKind = 1;
  else if (faultKind != nullptr && strcmp(faultKind, "S2") == 0) state->faultKind = 2;
  state->faultRank = ccldEnvNumber("NCCL_CCLD_FAULT_RANK", UINT64_MAX, 0,
                                   static_cast<uint64_t>(comm->nRanks - 1));
  state->faultOp = ccldEnvNumber("NCCL_CCLD_FAULT_OP", 0, 1, UINT64_MAX);
  state->faultRepeats = ccldEnvNumber("NCCL_CCLD_FAULT_REPEATS", 1, 1, 100);
  state->faultCycles = ccldEnvNumber("NCCL_CCLD_FAULT_CYCLES", 0, 1, 30000000000ull);
  if (state->faultKind != 0 && (state->faultRank == UINT64_MAX || state->faultOp == 0 || state->faultCycles == 0)) {
    WARN("CCL-D fault simulation disabled: rank, operation and bounded cycles are required");
    state->faultKind = 0;
  }
#else
  if (ncclGetEnv("NCCL_CCLD_FAULT_KIND") != nullptr)
    WARN("CCL-D fault injection is not compiled into this build");
#endif
  state->frameChannels = static_cast<unsigned>(comm->nChannels);
  const char* algorithm = ncclGetEnv("NCCL_ALGO");
  const bool forcedRing = algorithm && !strcasecmp(algorithm, "Ring");
  const bool forcedTree = algorithm && !strcasecmp(algorithm, "Tree");
  state->frameGroups = forcedRing ? 1 : CCLD_GROUPS;
  const bool waitRequested = ccldEnvNumber("NCCL_CCLD_WAIT_ENABLE", 0, 0, 1) == 1;
  const bool treeRequested = ccldEnvNumber("NCCL_CCLD_TREE_WAIT_ENABLE", 0, 0, 1) == 1;
  state->ringWaitEnabled = waitRequested && !forcedTree;
  const bool treeWait = treeRequested && !forcedRing;
  for (unsigned c = 0; c < state->frameChannels; ++c) {
    state->parents[c] = comm->channels[c].tree.up;
    state->ringPrev[c] = comm->channels[c].ring.prev;
    state->ringNext[c] = comm->channels[c].ring.next;
  }
  if (treeWait) {
    state->treeTopology.reset(new (std::nothrow) ncclTree[state->frameChannels]);
    if (!state->treeTopology) {
      WARN("CCL-D Tree wait topology allocation failed");
      delete state;
      return;
    }
    for (unsigned c = 0; c < state->frameChannels; ++c)
      state->treeTopology[c] = comm->channels[c].tree;
  }
  const auto legacy = ccldEnvNumber("NCCL_CCLD_FRAME_BLOCKS", automatic ? 32 : CCLD_BLOCKS, CCLD_BLOCKS, CcldLegacyMaxFrames);
  state->initialFrames = static_cast<unsigned>(
      ccldEnvNumber("NCCL_CCLD_INIT_FRAMES", legacy, CCLD_BLOCKS, CcldMaxFrames));
  state->maxFrames = static_cast<unsigned>(
      ccldEnvNumber("NCCL_CCLD_MAX_FRAMES", automatic ? 256 : state->initialFrames, state->initialFrames, CcldMaxFrames));
  if (state->expandable() && ccldEnvNumber("NCCL_CCLD_GROW_HSA_MAPPING",
          automatic && state->useEvent && !state->writeValue32, 0, 1) == 1) {
    if (!comm->validHsaAgent || rocmGetFineGrainHostPool(comm->hsaAgent, &state->growthPool) != ncclSuccess) {
      state->growthPool = {};
      WARN("CCL-D rank %d has no HSA growth pool, using background HIP mapping", state->rank);
    } else state->growthAgent = comm->hsaAgent;
    if (state->growthPool.handle && state->writeValue32) {
      INFO(NCCL_INIT, "CCL-D rank %d uses event completion for HSA frame growth", state->rank);
      state->writeValue32 = nullptr;
    }
  }
  if (treeWait || state->ringWaitEnabled)
    state->waitBlockBytes = state->frameChannels * (treeWait ? sizeof(CcldTreeWaitChannel) :
                            2*sizeof(CcldWaitChannel));
  state->elastic=state->expandable() && state->growthPool.handle && state->useEvent &&
      ccldEnvNumber("NCCL_CCLD_GROW_PREALLOCATE",0,0,4)==0 &&
      ccldEnvNumber("NCCL_CCLD_ELASTIC",automatic,0,1)==1;
  if (state->elastic) {
    state->kickAt.store(state->initialFrames/2);
    state->maxVisible=state->initialFrames;
    state->shrinkWindows=ccldEnvNumber("NCCL_CCLD_QUIET_WINDOWS",8,2,256);
  }
  // A long requested poll interval must not let completed frames exhaust
  // the pool. This changes reclamation frequency only, not dump thresholds.
  if (state->pollUs > 1000)
    state->drainAt = std::min(8u, state->initialFrames / 2);
  const hipError_t error = ccldInitializeFramePool(state);
  if (error != hipSuccess) {
    WARN("CCL-D initial frame pool allocation failed: %s", hipGetErrorString(error));
    delete state;
    return;
  }
  state->useMarker.store(state->writeValue32 != nullptr, std::memory_order_relaxed);

  state->queueSlots = q;
  state->logQueue.reset(new (std::nothrow) CcldQueue<CcldLogEvent>(state->queueSlots));
  state->enteredQueue.reset(new (std::nothrow) CcldQueue<CcldQueuedEntry>(state->queueSlots));
  if (!state->logQueue || !state->logQueue->valid() || !state->logQueue->lockFree() ||
      !state->enteredQueue || !state->enteredQueue->valid() || !state->enteredQueue->lockFree()) {
    WARN("CCL-D binary queue is unavailable");
    delete state;
    return;
  }
  if (outputDir != nullptr && *outputDir != '\0') {
    char path[4096];
    const int length = snprintf(path, sizeof(path), "%s/ccld-%016" PRIx64 "-rank%d-pid%ld.ccldbin",
                                outputDir, state->commHash, state->rank, static_cast<long>(getpid()));
    if (length < 0 || static_cast<size_t>(length) >= sizeof(path) ||
        (state->output = fopen(path, "wb")) == nullptr) {
      WARN("CCL-D rank %d could not open telemetry output", state->rank);
      delete state;
      return;
    }
  }

  state->queueSlots = state->logQueue->slots();
  CcldLogEvent init = ccldLogBase(state, CcldLogInit, 0, ccldNow());
  ccldLogGlobalRank(init, std::getenv("RANK"), std::getenv("WORLD_SIZE"));
  init.reserved = state->initialFrames;
  init.frameBytes = state->preparedFrameBytes ? state->preparedFrameBytes : state->pool.at(0).frame.bytes;
  init.frameChannels = state->frameChannels;
  init.frameGroups = state->frameGroups;
  init.pollUs = static_cast<uint32_t>(state->pollUs);
  init.mode = static_cast<uint32_t>(state->mode);
  init.count = state->preparedFrameBytes ? state->preparedWaitBytes : state->pool.at(0).waits.bytes;
  init.bytes = state->queueSlots;
  init.windowNs = state->logQueue->allocatedBytes();
  const char* completionMode = state->writeValue32 ? "stream_memop" : (state->useEvent ? "event_query" : "hostfunc");
  snprintf(init.reason, sizeof(init.reason), "%s", completionMode);
  INFO(NCCL_INIT, "CCL-D rank %d completion=%s", state->rank, completionMode);
  state->registration = init;
  if (state->output) ccldWrite(state, init);
  bool registered = false;
  try {
    registered = ccldProcessWorkers().attach(state, state->output == nullptr ? nodeSocket : nullptr);
  } catch (const std::exception& errorException) {
    WARN("CCL-D shared worker creation failed: %s", errorException.what());
  }
  if (!registered) {
    WARN("CCL-D rank %d could not register a telemetry sink", state->rank);
    if (state->output != nullptr) fclose(state->output);
    delete state;
    return;
  }
#ifdef CCLD_HOST_INPUT
  state->observeInput = state->ringWaitEnabled && state->output == nullptr &&
      nodeSocket && *nodeSocket;
  if (state->observeInput) {
    state->asyncInput.reset(new (std::nothrow) ccld_async::Pool);
    if (state->asyncInput && !state->asyncInput->init(ccldProcessBudget(),state->maxFrames))
      state->asyncInput.reset();
    ccld_input::enable();
  }
#endif
  comm->ccldState = state;
}

void ccldFree(struct ncclComm* comm) {
  CcldState* state = ccldState(comm);
  if (state == nullptr) return;
#ifdef CCLD_HOST_INPUT
  if (state->observeInput) ccld_input::disable();
#endif
  ccldProcessWorkers().detach(state);
#ifdef CCLD_HOST_INPUT
  if (auto* a=state->asyncInput.get()) {
    INFO(NCCL_INIT, "CCL-D async comm=%016" PRIx64 " rank=%d cells=%u issued=%" PRIu64
         " superseded=%" PRIu64 " failed=%" PRIu64 " linked=%" PRIu64
         " invalidated=%" PRIu64 " unobserved=%" PRIu64 " direct=%" PRIu64 " defaultStream=%" PRIu64,
         state->commHash,state->rank,a->capacity,a->issued.load(),a->superseded.load(),
         a->failed.load(),a->linked.load(),a->invalidated.load(),a->unobserved.load(),a->direct.load(),a->defaultStream.load());
  }
#endif
  auto& budget=ccldProcessBudget();
  if (budget.maximum!=UINT64_MAX)
    INFO(NCCL_INIT,"CCL-D budget comm=%016" PRIx64 " rank=%d cap=%" PRIu64 " charged=%" PRIu64 " peak=%" PRIu64 " denials=%" PRIu64,
      state->commHash,state->rank,budget.maximum,budget.inUse(),budget.peak(),budget.denials());
  if (state->elastic) INFO(NCCL_INIT, "CCL-D elastic comm=%016" PRIx64 " rank=%d final=%u peak=%u bg=%u sync=%u miss=%" PRIu64 " trim=%u freed=%" PRIu64 " freefail=%" PRIu64 " grow_ns=%" PRIu64,
      state->commHash,state->rank,state->pool.capacity(),state->peakFrames.load(),
      state->asyncGrowths.load(),state->syncGrowths.load(),state->frameMiss.load(),
      state->trims,state->reclaims.load(),state->reclaimErrors.load(),state->growthNs.load());
  if (state->pp && state->exchangeEnabled) {
    auto& pp=*state->pp;
    INFO(NCCL_INIT, "CCL-D EP plans comm=%016" PRIx64 " rank=%d active_max=%u capacity_max=%u"
         " current=%u grows=%u trims=%u failed=%u misses=%" PRIu64 " elastic=%d",
         state->commHash,state->rank,pp.peak,pp.peakCapacity,pp.batches.size(),pp.grows,
         pp.trims,pp.failures,pp.misses,int(pp.elastic()));
  }
  if (state->pp && state->pp->fuse && (state->pp->reused || state->pp->recorded))
    INFO(NCCL_INIT, "CCL-D PP end comm=%016" PRIx64 " rank=%d reused=%" PRIu64 " recorded=%" PRIu64,
         state->commHash, state->rank, state->pp->reused, state->pp->recorded);
  if (state->fuseLaunchEvent) {
    INFO(NCCL_INIT, "CCL-D fused launch comm=%016" PRIx64 " rank=%d fused=%" PRIu64 " extra=%" PRIu64,
         state->commHash, state->rank, state->fusedLaunchEvents.load(), state->extraCompletionEvents.load());
  }
  bool active = state->callbacksOutstanding.load(std::memory_order_acquire) != 0;
  const unsigned visible = state->pool.segments();
  for (unsigned i = 0; i < visible; ++i)
    state->pool.at(i).available.forEachClaimed([&](unsigned) { active = true; });
  if (state->clockedProbe)
    INFO(NCCL_INIT, "CCL-D probe clock comm=%016" PRIx64 " rank=%d deferred=%" PRIu64,
         state->commHash, state->rank, state->clockedFirst.load());
  if (state->coalesceProbeWake)
    INFO(NCCL_INIT, "CCL-D probe rearm comm=%016" PRIx64 " rank=%d deferred=%" PRIu64,
         state->commHash, state->rank, state->wakeGate.deferred());
  comm->ccldState = nullptr;
  if (state->output != nullptr) {
    fclose(state->output);
    state->output = nullptr;
  }
  if (active) {
    WARN("CCL-D retains mapped storage while completion callback is active");
    return;
  }
  delete state;
}


#define CCLD_EXCHANGE_ENDPOINT(t) ((t)->ccldEndpoint)
#include "ccld_exchange_submit.inc"
#undef CCLD_EXCHANGE_ENDPOINT
#include "ccld_pp_submit.inc"

// Optional passive observer, provided only by the explicitly preloaded training sidecar.
extern "C" __attribute__((weak, visibility("default"))) void
ccldPassiveEnter(uint64_t, uint64_t, int, int, uintptr_t, int);
// Optional, thread-local Megatron SP binding. The caller scopes exactly
// one collective and restores the previous value in a finally block. Never
// transfer Python objects, stream handles or event references across threads.
// Bits 63..62 = operation, 61..31 = group size, 30..0 = group-local rank.
static thread_local uint64_t ccldSequenceScope = 0;
extern "C" __attribute__((visibility("default"))) uint64_t
ccldSequenceScopeV1(uint64_t next) {
  const uint64_t prior = ccldSequenceScope;
  ccldSequenceScope = next;
  return prior;
}

static inline uint32_t ccldEntryOp(const ncclComm* comm, ncclFunc_t op) {
  const uint32_t plain = static_cast<uint32_t>(op);
  if (op != ncclFuncAllGather && op != ncclFuncReduceScatter) return plain;
  const uint64_t scope = ccldSequenceScope;
  if (!scope) return plain;
  ccldSequenceScope = 0;  // A second submission in the same scope cannot inherit the tag.
  const uint64_t expected = (uint64_t(op == ncclFuncAllGather ? 1 : 2) << 62)
      | (uint64_t(comm->nRanks) << 31) | uint32_t(comm->rank);
  return scope == expected ? plain | 0x80000000u : plain;
}

uint64_t ccldEnter(struct ncclComm* comm, const struct ncclInfo* info) {
  CcldState* state = ccldState(comm);
#ifdef CCLD_HOST_INPUT
  const auto observed = ccld_input::consume(state && state->observeInput && info &&
                                            info->coll==ncclFuncAllReduce && !ccldPassiveEnter);
#endif
  if (state == nullptr || info == nullptr) return 0;
  bool valid = false;
  const uint64_t seq = state->sequence.next(&valid);
  if (!valid) { if (ccldPassiveEnter) ccldPassiveEnter(comm->commHash, seq, comm->rank, comm->cudaDev, reinterpret_cast<uintptr_t>(info->stream), 0); return seq; }
  uint64_t bytes = static_cast<uint64_t>(info->count) * static_cast<uint64_t>(ncclTypeSize(info->datatype));
  if (info->coll == ncclFuncAllGather || info->coll == ncclFuncReduceScatter) {
    bytes *= static_cast<uint64_t>(comm->nRanks);
  }
  CcldStart start{clockNano(), static_cast<uint64_t>(info->count), bytes,
                  ncclFuncToString(info->coll), ncclDatatypeToString(info->datatype)};
  if (info->coll == ncclFuncBroadcast || info->coll == ncclFuncReduce) start.root = info->root;
  if ((info->coll == ncclFuncAllReduce || info->coll == ncclFuncReduceScatter ||
       info->coll == ncclFuncReduce) && info->op >= ncclSum && info->op < ncclNumOps)
    start.builtinReduction = static_cast<uint32_t>(info->op) + 1;
#ifdef CCLD_HOST_INPUT
  // The stream boundary belongs to the collective, irrespective of
  // whether the framework uses the group for tensor or sequence work.
  const bool ringInput = info->coll == ncclFuncAllReduce || info->coll == ncclFuncAllGather ||
                         info->coll == ncclFuncReduceScatter;
  start.asyncTicket = ccld_async::take(state->asyncInput, info->stream,
      state->observeInput && ringInput && !ccldPassiveEnter);
#endif
  if (!state->pending.publish(seq, start)) {
    if (ccldPassiveEnter) ccldPassiveEnter(comm->commHash, seq, comm->rank, comm->cudaDev, reinterpret_cast<uintptr_t>(info->stream), 0);
    ccldDropped(state, seq, "pending_ring_full_or_counter_wrap");
    return seq;
  }
  if (ccldPassiveEnter) ccldPassiveEnter(comm->commHash, seq, comm->rank, comm->cudaDev, reinterpret_cast<uintptr_t>(info->stream), 1);
  const CcldEnteredSlim entry{seq, start.ns, start.count, start.bytes,
      ccldEntryOp(comm, info->coll), static_cast<uint32_t>(info->datatype), start.builtinReduction, start.root};
#ifdef CCLD_HOST_INPUT
  ccldWriteEntered(state, CcldQueuedEntry(entry, observed));
#else
  ccldWriteEntered(state, entry);
#endif
  return seq;
}

void ccldDiscardGroupedTask(struct ncclComm* comm, uint64_t seq) {
  CcldState* state=ccldState(comm);
  if (!state) return;
  if (!state->planLifetime) {
    if (state->pending.forget(seq)) ccldDropped(state,seq,"multiple_collectives");
    else if (ccldPassiveDiscard) ccldPassiveDiscard(comm->commHash,seq);
    return;
  }
  std::lock_guard<std::mutex> guard(state->batchMutex);
  CcldStart start{};
  if (!state->pending.take(seq,&start)) {
    if (state->staging) state->staging->valid=false;
    ccldDropped(state,seq,"pending_metadata_missing");
    return;
  }
  if (!state->staging) {
    CcldBudgetCharge storage;
    if (storage.claim(ccldProcessBudget(),sizeof(CcldState::Followers))) {
      state->staging.reset(new (std::nothrow) CcldState::Followers(std::move(storage)));
    }
  }
  auto* tail=state->staging.get();
  if (!tail || tail->size==tail->tasks.size() || tail->planner!=std::this_thread::get_id() ||
      !start.op || strcmp(start.op,"AllReduce") || start.root>=0 || start.count<=1000000) {
    if (tail) tail->valid=false;
    ccldDropped(state,seq,"multiple_collectives");
    return;
  }
  tail->tasks[tail->size++]={seq,start};
}

void ccldPlan(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  CcldState* state = ccldState(comm);
  if (state == nullptr || plan == nullptr) return;
  struct BatchGuard {
    CcldState* state;
    std::unique_ptr<CcldState::Followers> tail;
    ~BatchGuard() { if (tail) ccldCancelFollowers(state,tail); }
  } batch{state,nullptr};
  if (state->planLifetime && plan->ccldTaskCount>1) {
    std::lock_guard<std::mutex> guard(state->batchMutex);
    batch.tail=std::move(state->staging);
  }
  if (plan->ccldSeq==0) return;
  const bool rooted = plan->ccldFunc == ncclFuncBroadcast || plan->ccldFunc == ncclFuncReduce;
  CcldPlanDescriptor descriptor;
  descriptor.persistent = plan->persistent;
  descriptor.multipleCollectives = plan->ccldTaskCount != 1;
  descriptor.collective = plan->ccldFunc == ncclFuncAllReduce ? CcldCollective::AllReduce :
      plan->ccldFunc == ncclFuncAllGather ? CcldCollective::AllGather :
      plan->ccldFunc == ncclFuncReduceScatter ? CcldCollective::ReduceScatter :
      plan->ccldFunc == ncclFuncBroadcast ? CcldCollective::Broadcast :
      plan->ccldFunc == ncclFuncReduce ? CcldCollective::Reduce : CcldCollective::Other;
  descriptor.algorithm = plan->ccldAlgorithm == NCCL_ALGO_RING ? CcldAlgorithm::Ring :
      plan->ccldAlgorithm == NCCL_ALGO_TREE ? CcldAlgorithm::Tree : CcldAlgorithm::Other;

  ncclWorkList* first = ncclIntruQueueHead(&plan->workQueue);
  ncclWorkList* node = first;
  unsigned nonP2pWork = 0;
  while (node != nullptr) {
    if (node->workType == ncclDevWorkTypeP2p) descriptor.p2pPresent = true;
    else ++nonP2pWork;
    node = node->next;
  }
  descriptor.multipleWork = nonP2pWork != 1;
  if (first != nullptr && first->workType == ncclDevWorkTypeColl) {
    descriptor.workType = CcldWorkType::Collective;
  } else if (first != nullptr && first->workType == ncclDevWorkTypeCollReg) {
    descriptor.workType = CcldWorkType::CollectiveRegistered;
  }
  descriptor.mixedPlanFence = descriptor.p2pPresent && nonP2pWork == 1 &&
      descriptor.workType != CcldWorkType::Other;
  const bool grouped = batch.tail && batch.tail->valid &&
      batch.tail->planner==std::this_thread::get_id() && !descriptor.persistent &&
      !descriptor.p2pPresent && plan->ccldFunc==ncclFuncAllReduce &&
      batch.tail->size+1==static_cast<unsigned>(plan->ccldTaskCount) &&
      nonP2pWork==batch.tail->size+1 && descriptor.workType!=CcldWorkType::Other;
  // 2.27 uses different kernel arguments for symmetric windows and a
  // different peer schedule for PAT. Observe only a proven single launch.
  const bool fenceable = !descriptor.persistent && !descriptor.multipleCollectives &&
      !descriptor.p2pPresent && !batch.tail && (plan->ccldFunc == ncclFuncAllReduce ||
      plan->ccldFunc == ncclFuncAllGather || plan->ccldFunc == ncclFuncReduceScatter);
  const bool nativeFence = fenceable && (plan->isSymColl ?
      first == nullptr : (plan->ccldAlgorithm == NCCL_ALGO_PAT && nonP2pWork == 1 &&
      descriptor.workType != CcldWorkType::Other));
  const bool completionOnly = nativeFence || grouped || rooted || descriptor.mixedPlanFence;

  if (first != nullptr && !descriptor.p2pPresent &&
      (first->workType == ncclDevWorkTypeColl || first->workType == ncclDevWorkTypeCollReg)) {
    ncclDevWorkColl* work = reinterpret_cast<ncclDevWorkColl*>(first + 1);
    descriptor.channelLo = work->channelLo;
    descriptor.channelHi = work->channelHi;
  }
  descriptor.frameChannels = state->frameChannels;
  descriptor.frameGroups = state->frameGroups;
  const CcldPlanDecision decision = ccldPlanDecision(descriptor);
  if (!nativeFence && !grouped && !decision.supported()) {
    if (state->pending.forget(plan->ccldSeq)) {
      ccldDropped(state, plan->ccldSeq, ccldPlanReasonString(decision.reason));
    }
    return;
  }
  if (!completionOnly && plan->ccldProtocol == NCCL_PROTO_LL128) {
    state->pending.forget(plan->ccldSeq);
    ccldDropped(state, plan->ccldSeq, "ll128_unsupported_gfx936");
    return;
  }
  if (!completionOnly && plan->ccldProtocol != NCCL_PROTO_SIMPLE && plan->ccldProtocol != NCCL_PROTO_LL) {
    state->pending.forget(plan->ccldSeq);
    ccldDropped(state, plan->ccldSeq, "unsupported_protocol");
    return;
  }
  const bool ringCollective = plan->ccldAlgorithm == NCCL_ALGO_RING &&
      (plan->ccldFunc == ncclFuncAllReduce || plan->ccldFunc == ncclFuncAllGather ||
       plan->ccldFunc == ncclFuncReduceScatter);
  const bool treeAllReduce = plan->ccldAlgorithm == NCCL_ALGO_TREE &&
      plan->ccldFunc == ncclFuncAllReduce;
  if (!completionOnly && !ringCollective && !treeAllReduce) {
    state->pending.forget(plan->ccldSeq);
    ccldDropped(state, plan->ccldSeq, "unsupported_collective_algorithm");
    return;
  }

  CcldStart start{};
  if (!state->pending.take(plan->ccldSeq, &start)) {
    ccldDropped(state, plan->ccldSeq, "pending_metadata_missing");
    return;
  }
  if (grouped) {
    uint64_t lo=plan->ccldSeq, hi=lo;
    bool matching=start.count>1000000 && start.root<0 && start.datatype &&
                  start.op && !strcmp(start.op,"AllReduce");
    for (unsigned i=0;i<batch.tail->size;++i) {
      const auto& f=batch.tail->tasks[i];
      lo=std::min(lo,f.seq); hi=std::max(hi,f.seq);
      matching=matching && f.start.datatype && !strcmp(f.start.datatype,start.datatype) &&
          start.builtinReduction==f.start.builtinReduction;
    }
    // The pending table can yield each nonzero sequence at most once.
    if (!matching || hi-lo!=batch.tail->size) {
      ccldDropped(state,plan->ccldSeq,"unverified_group_plan");
      return;
    }
  }
  if (rooted && (start.root < 0 || start.root >= state->nranks)) {
    ccldDropped(state, plan->ccldSeq, "completion_only_invalid_root");
    return;
  }
  auto claim = state->pool.claim(plan->ccldSeq);
  if (!claim) {
    const unsigned size = state->pool.capacity();
    if (state->elastic) state->pressure.fetch_add(1);
    if (size < state->maxFrames) ccldProcessWorkers().nudge(state);
    // A completion or segment publication can race the first claim. Retry
    // once, then report the coverage gap without delaying RCCL dispatch.
    claim = state->pool.claim(plan->ccldSeq);
    if (!claim) {
      if (state->elastic) ++state->frameMiss;
      ccldDropped(state, plan->ccldSeq, state->budgetDenied.load() ? "frame_budget_exhausted" :
          state->growthFailed.load(std::memory_order_acquire)
          ? "frame_segment_allocation_failed" : "frame_slot_busy");
      return;
    }
  }
  auto& segment = *claim.segment;
  auto& slot = segment.slots[claim.local];
  slot.phase.store(1, std::memory_order_relaxed);

  ncclDevWorkColl* work = completionOnly ? nullptr : reinterpret_cast<ncclDevWorkColl*>(first + 1);
  auto* waits = completionOnly ? nullptr : segment.wait(claim.local, false);
  if (!completionOnly) {
    auto* block = reinterpret_cast<CcldBlock*>(segment.block(claim.local, false));
    block->commHash = comm->commHash;
    block->opCount = plan->ccldSeq;
#ifdef CCLD_FAULT_INJECTION
    work->ccldFaultKind = 0;
    work->ccldFaultCycles = 0;
    if (state->faultKind != 0 && state->faultRank == static_cast<uint64_t>(state->rank) &&
        plan->ccldSeq >= state->faultOp && plan->ccldSeq - state->faultOp < state->faultRepeats) {
      work->ccldFaultKind = static_cast<uint32_t>(state->faultKind);
      work->ccldFaultCycles = state->faultCycles;
      fprintf(stderr,"TESTONLY_RCCL_INJECT comm=%016" PRIx64 " op=%" PRIu64 " rank=%d world=%d kind=%u cycles=%" PRIu64 " ns=%" PRIu64 "\n",
              state->commHash,uint64_t(plan->ccldSeq),state->rank,state->nranks,unsigned(work->ccldFaultKind),
              uint64_t(work->ccldFaultCycles),uint64_t(ccldNow()));
    }
#endif
    auto* frame = static_cast<CcldFrame*>(segment.frame.host);
    __atomic_store_n(&frame->kernelIndex, uint64_t(claim.local), __ATOMIC_RELAXED);
    __atomic_store_n(&frame->counter, plan->ccldSeq, __ATOMIC_RELAXED);
    __atomic_store_n(&frame->detectChannel, uint64_t(descriptor.channelHi - descriptor.channelLo + 1), __ATOMIC_RELAXED);
  }
  slot.seq = plan->ccldSeq;
  slot.startNs = start.ns;
#ifdef CCLD_HOST_INPUT
  slot.streamTrace = {};
  if (ringCollective && !completionOnly)
    slot.streamTrace.id=start.asyncTicket;
#endif
  slot.treeWait = state->treeTopology && treeAllReduce && plan->ccldProtocol == NCCL_PROTO_SIMPLE ?
      reinterpret_cast<const CcldTreeWaitChannel*>(waits) : nullptr;
  slot.activeGroups = ringCollective ? 1 : state->frameGroups;
  slot.ringWait = ringCollective && state->ringWaitEnabled ? waits : nullptr;
  slot.watch = {};
  slot.cutAge = slot.priorAge = slot.cutIndex = 0;
  slot.firstProgressNs = 0;
  slot.count = start.count;
  slot.bytes = start.bytes;
  slot.builtinReduction = start.builtinReduction;
  slot.root = start.root;
  slot.mixedPlan = nativeFence || grouped || descriptor.mixedPlanFence;
  if (grouped) slot.followers=std::move(batch.tail);
  slot.op = start.op;
  slot.datatype = start.datatype;
  slot.algorithm = nativeFence ? (plan->isSymColl ? "Symmetric" : "PAT") :
      (plan->ccldAlgorithm == NCCL_ALGO_RING ? "Ring" : "Tree");
  slot.protocol = plan->isSymColl ? "" : plan->ccldProtocol == NCCL_PROTO_SIMPLE ? "Simple" :
      plan->ccldProtocol == NCCL_PROTO_LL ? "LL" : "LL128";
  slot.channelLo = static_cast<int>(descriptor.channelLo);
  slot.channelHi = static_cast<int>(descriptor.channelHi);
  slot.lastDumpNs = slot.startNs;
  slot.done.store(false, std::memory_order_relaxed);
  slot.eventRecorded.store(false, std::memory_order_relaxed);
  slot.markerArmed.store(false, std::memory_order_relaxed);
  slot.expectedTag = (uint32_t(slot.seq) & 0x7fffffffu) | 0x80000000u;
  slot.eventFailed.store(false, std::memory_order_relaxed);
  const unsigned previous = state->activeFrames.fetch_add(1, std::memory_order_release);
  if (state->elastic) {
    auto observed=state->windowHigh.load(std::memory_order_relaxed);
    while (observed<=previous && !state->windowHigh.compare_exchange_weak(observed,
           previous+1,std::memory_order_relaxed)) {}
    if (previous+1==state->kickAt.load(std::memory_order_relaxed)) ccldProcessWorkers().nudge(state);
  }
  unsigned peak = state->peakFrames.load(std::memory_order_relaxed);
  while (peak <= previous && !state->peakFrames.compare_exchange_weak(
      peak, previous + 1, std::memory_order_release, std::memory_order_relaxed)) {}
  // Reuse the existing depth counter, before the release to the probe worker.
  if (state->witness.fresh && state->witness.remote && slot.ringWait) {
    slot.watch.key.bytes=slot.bytes;
    slot.watch.key.op=unsigned(plan->ccldFunc);
    slot.watch.key.proto=unsigned(plan->ccldProtocol);
    slot.watch.key.depth=std::min(previous,7u);
  }
  slot.phase.store(2, std::memory_order_release);
  if (!completionOnly) {
    work->ccldChannels = segment.counts(claim.local, true);
    work->ccldWaitChannels = (slot.treeWait || slot.ringWait) ? segment.wait(claim.local, true) : nullptr;
    work->ccldGroups = static_cast<uint8_t>(state->frameGroups);
    work->ccldWaitMode = slot.treeWait ? CCLD_TREE_WAIT_MODE : (slot.ringWait ? CCLD_RING_WAIT_MODE : 0);
    // Ring-only storage extends by one sample per active channel. A
    // Tree-enabled pool already reserves at least that many bytes.
    if (slot.ringWait && !slot.mixedPlan && plan->ccldProtocol == NCCL_PROTO_SIMPLE &&
        state->nranks > 2 && (!strcmp(slot.op, "AllGather") || !strcmp(slot.op, "ReduceScatter")))
      work->ccldWaitMode = 3;
    // Ring/LL still publishes progress directly to mapped host memory.
    work->ccldCountMode = plan->ccldProtocol == NCCL_PROTO_SIMPLE
        ? state->countMode : static_cast<uint8_t>(CcldCountLegacy);
  }
  plan->ccldSlotPlus1 = static_cast<uint16_t>(claim.slot() + 1);
  if (!state->elastic && state->expandable()) {
    const unsigned cap = state->pool.capacity();
    if (cap < state->maxFrames && previous + 1 == cap / 2)
      ccldProcessWorkers().nudge(state);
  }
  if (state->drainAt && previous + 1 == state->drainAt) ccldProcessWorkers().wakeProbe();
  if (previous == 0) {
    if (state->demandProbe) ccldProcessWorkers().wakeProbe();
    else if (state->clockedProbe) state->clockedFirst.fetch_add(1, std::memory_order_relaxed);
    else if (!(state->coalesceProbeWake && state->wakeGate.defer())) ccldProcessWorkers().wakeProbe();
  }
}

extern "C" __attribute__((weak, visibility("default"))) hipError_t
ccldPassiveRecordPrivateCompletionEvent(hipEvent_t, hipStream_t);

hipEvent_t ccldGetKernelEndEvent(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  CcldState* state = ccldState(comm);
  if (!state->fuseLaunchEvent) return comm->doneEvent;
  if (plan->ccldSlotPlus1 == 0) {
    // Mixed plans own their collective fence. Multi-stream and graph
    // launches do not enter this path. A failed allocation leaves ordinary
    // RCCL ordering and the standalone PP record available as fallback.
    if (plan->ccldReserved && !plan->ccldTaskCount && state->pp && state->pp->fuse) {
      auto& pp = *state->pp;
      std::lock_guard<std::mutex> lock(pp.mutex);
      auto& batch = pp.batches[plan->ccldReserved - 1];
      if (batch.count && !batch.submitted) {
        if (batch.event) return batch.event;
        hipEvent_t event = nullptr;
        if (hipEventCreateWithFlags(&event, hipEventDisableTiming) == hipSuccess) {
          batch.event = event;
          return event;
        }
      }
    }
    return comm->doneEvent;
  }
  const auto claim = state->pool.locate(plan->ccldSlotPlus1 - 1, state->pool.segments());
  return claim.segment->slots[claim.local].completionEvent;
}

void ccldCommitKernelEndEvent(struct ncclComm* comm, struct ncclKernelPlan* plan, hipEvent_t ending) {
  CcldState* state = ccldState(comm);
  if (!state->fuseLaunchEvent) return;
  if (ending == comm->doneEvent) {
    state->launchFence.set(nullptr);
    return;
  }
  if (plan->ccldSlotPlus1 == 0) {
    // Exclusive ownership lasts until ccldPpCommit publishes submitted.
    // Publish the ordering fence first. Neither lock nests inside the other.
    state->launchFence.set(ending);
    auto& pp = *state->pp;
    std::lock_guard<std::mutex> lock(pp.mutex);
    pp.batches[plan->ccldReserved - 1].fused = true;
    return;
  }
  const auto claim = state->pool.locate(plan->ccldSlotPlus1 - 1, state->pool.segments());
  // Publish the fence before making this event eligible for polling.
  state->launchFence.set(ending);
  state->fusedLaunchEvents.fetch_add(1, std::memory_order_relaxed);
  claim.segment->slots[claim.local].eventRecorded.store(true, std::memory_order_release);
}

hipError_t ccldWaitPreviousKernelEnd(struct ncclComm* comm, hipStream_t stream) {
  CcldState* state = ccldState(comm);
  if (!state->fuseLaunchEvent) return hipStreamWaitEvent(stream, comm->doneEvent, 0);
  return state->launchFence.wait([&](hipEvent_t previous) {
    const hipEvent_t ending = previous ? previous : comm->doneEvent;
    return hipStreamWaitEvent(stream, ending, 0);
  });
}

void ccldCallbackEnqueue(struct ncclComm* comm, struct ncclKernelPlan* plan,
                         hipStream_t stream) {
  CcldState* state = ccldState(comm);
  if (state == nullptr || plan == nullptr || plan->ccldSlotPlus1 == 0) return;
  if (state->fuseLaunchEvent) state->extraCompletionEvents.fetch_add(1, std::memory_order_relaxed);
  const auto claim = state->pool.locate(plan->ccldSlotPlus1 - 1, state->pool.segments());
  CcldState::Slot& slot = claim.segment->slots[claim.local];
  if (state->useEvent) {
    if (state->useMarker.load(std::memory_order_relaxed)) {
      const hipError_t result = state->writeValue32(
          stream, claim.segment->completion(claim.local, true), slot.expectedTag, 0);
      if (result == hipSuccess) {
        slot.markerArmed.store(true, std::memory_order_release);
        return;
      }
      if (state->useMarker.exchange(false, std::memory_order_relaxed))
        INFO(NCCL_INIT, "CCL-D rank %d stream memop rejected (%s), using event completion",
             state->rank, hipGetErrorString(result));
    }
    hipError_t error = ccldPassiveRecordPrivateCompletionEvent
        ? ccldPassiveRecordPrivateCompletionEvent(slot.completionEvent, stream)
        : hipEventRecord(slot.completionEvent, stream);
    if (error == hipSuccess) {
      slot.eventRecorded.store(true, std::memory_order_release);
    } else {
      slot.eventFailed.store(true, std::memory_order_release);
      ccldDropped(state, slot.seq, "completion_event_record_failed");
    }
    return;
  }
  CcldCallback* callback = new (std::nothrow) CcldCallback{state, &slot};
  if (callback == nullptr) {
    ccldDropped(state, slot.seq, "host_callback_allocation_failed");
    return;
  }
  state->callbacksOutstanding.fetch_add(1, std::memory_order_relaxed);
  hipError_t error = hipLaunchHostFunc(stream, ccldDone, callback);
  if (error != hipSuccess) {
    delete callback;
    state->callbacksOutstanding.fetch_sub(1, std::memory_order_release);
    ccldDropped(state, slot.seq, "host_callback_enqueue_failed");
  }
}
