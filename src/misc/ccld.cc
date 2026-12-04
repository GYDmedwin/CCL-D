#include "ccld.h"
#include "ccld_frame_pool.h"
#include "ccld_alloc.h"
#include "ccld_log.h"
#include "ccld_pending.h"
#include "ccld_plan.h"
#include "ccld_queue.h"
#include "ccld_stream.h"
#include "comm.h"
#include "info.h"
#include "collectives.h"
#include "debug.h"

#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <inttypes.h>
#include <memory>
#include <mutex>
#include <new>
#include <pthread.h>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

static uint64_t ccldNow() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec;
}

using CcldCuStreamWriteValue32Fn = CUresult (CUDAAPI *)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);

static CcldCuStreamWriteValue32Fn ccldResolveStreamMemOp() {
  void* fn = nullptr;
#if CUDART_VERSION >= 12080
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  // V2 is available by default and includes a stream-scoped system fence.
  if (cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fn, 11070, cudaEnableDefault, &status) != cudaSuccess ||
      status != cudaDriverEntryPointSuccess) return nullptr;
#elif CUDART_VERSION >= 12000
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  if (cudaGetDriverEntryPoint("cuStreamWriteValue32", &fn, cudaEnableDefault, &status) != cudaSuccess ||
      status != cudaDriverEntryPointSuccess) return nullptr;
#elif CUDART_VERSION >= 11070
  if (cudaGetDriverEntryPoint("cuStreamWriteValue32", &fn, cudaEnableDefault) != cudaSuccess) return nullptr;
#endif
  return reinterpret_cast<CcldCuStreamWriteValue32Fn>(fn);
}

constexpr unsigned CCLD_BITMAP_WORDS = (CCLD_MAX_BLOCKS + 63) / 64;
static_assert(CCLD_BITMAP_WORDS * 64 >= CCLD_MAX_BLOCKS, "active bitmap must cover all blocks");
static_assert(CCLD_MAX_BLOCKS <= UINT16_MAX, "device slot index must fit the wide work layout");

struct CcldSlot {
  // 0=free (pre-zeroed), 1=producer preparing fields, 2=visible to the sampler.
  std::atomic<int> phase{0};
  std::atomic<bool> done{false};
  std::atomic<bool> eventRecorded{false};
  std::atomic<bool> streamMemOpArmed{false};
  std::atomic<uint64_t> endNs{0};
  cudaEvent_t completionEvent = nullptr;
  uint32_t expectedTag = 0;
  std::atomic<bool> eventFailed{false};
  uint64_t seq = 0, startNs = 0, lastDumpNs = 0, firstProgressNs = 0;
  uint32_t builtinReduction = 0;
  uint64_t count = 0, bytes = 0;
  const char* op = nullptr;
  const char* dtype = nullptr;
  const char* algo = nullptr;
  const char* proto = nullptr;
  int lo = 0, hi = -1;
  unsigned activeGroups = 0;
  bool ringWait = false;
  const CcldTreeWaitChannel* treeWait = nullptr;
  uint64_t lastSend[CCLD_MAX_CHANNELS] = {}, lastRecv[CCLD_MAX_CHANNELS] = {};
  uint64_t dumpSend[CCLD_MAX_CHANNELS] = {}, dumpRecv[CCLD_MAX_CHANNELS] = {};
  uint32_t changesSend[CCLD_MAX_CHANNELS] = {}, changesRecv[CCLD_MAX_CHANNELS] = {};
};

struct CcldState : public CcldCacheAligned {
  explicit CcldState(size_t pendingSlots) : pending(pendingSlots) {}

  alignas(64) CcldSequence sequence;
  std::atomic<unsigned> activeFrames{0};
  std::atomic<int> callbacksOutstanding{0};
  std::atomic<uint64_t> logDrops{0}, lastDroppedSeq{0};
  alignas(64) std::atomic<uint64_t> activeWords[CCLD_BITMAP_WORDS]{};
  alignas(64) uint64_t nextPollNs = 0, lastHeartbeatNs = 0;
  FILE* out = nullptr;
  // Sample and writer flags respectively use the worker's registry mutex.
  bool probeStop = false, probeDone = false, deviceFailed = false;
  bool probeRuntimeUnloaded = false;
  bool writerStop = false, writerDone = false, ioFailed = false;
  uint64_t writerGeneration = 0, lostThrough = 0;
  CcldLogEvent registration{};
  CcldMappedAllocation frameAllocation, waitAllocation;
  CcldFrame* frame = nullptr;
  CcldFrame* device = nullptr;
  uint32_t* doneTags = nullptr;
  CUdeviceptr doneTagsDev = 0;
  CcldCuStreamWriteValue32Fn writeValue32Fn = nullptr;
  CcldWaitChannel* waitFrame = nullptr;
  CcldWaitChannel* waitDevice = nullptr;
  std::unique_ptr<ncclTree[]> treeTopology;
  int parents[CCLD_MAX_CHANNELS] = {};
  int ringPrev[CCLD_MAX_CHANNELS] = {}, ringNext[CCLD_MAX_CHANNELS] = {};
  size_t waitBytes = 0, waitBlockBytes = 0;
  size_t frameBytes = 0;
  unsigned frameChannels = 0, frameGroups = 0, frameBlocks = CCLD_BLOCKS;
  CcldFramePool framePool;
  std::unique_ptr<CcldSlot[]> slots;
  CcldPendingTable<> pending;
  std::unique_ptr<CcldQueue<CcldLogEvent>> logQueue;
  std::unique_ptr<CcldQueue<CcldEnteredSlim>> enteredQueue;
  size_t queueSlots = 0;
  uint64_t hash = 0, pollUs = 200, dumpNs = 1000000000ull, treeDumpNs = 1000000000ull;
  uint64_t mode = 1;
  uint8_t countMode = CcldCountLegacy;
  int cudaDev = -1;
  bool useEvent = true;
  std::atomic<bool> useStreamMemOp{false};
  bool reuseNcclCompletionEvent = false;
  // Owned by the NCCL launch path until communicator destruction.
  uint64_t reusedCompletionEvents = 0;
  bool ringWaitEnabled = false;
  bool treeWaitEnabled = false;
  char host[64] = {};
#ifdef CCLD_FAULT_INJECTION
  uint64_t faultKind = 0, faultRank = UINT64_MAX, faultOp = 0, faultCycles = 0, faultRepeats = 1;
#endif
  int rank = 0, nranks = 0;
  ~CcldState() { if (out) fclose(out); }
};
struct CcldCallback { CcldState* state; int slot; };

static uint64_t envNumber(const char* key, uint64_t fallback, uint64_t lo, uint64_t hi) {
  const char* s = getenv(key);
  if (!s || !*s) return fallback;
  char* end = nullptr;
  unsigned long long v = strtoull(s, &end, 10);
  return end != s && *end == 0 && v >= lo && v <= hi ? v : fallback;
}
static void ccldCopyString(char* dst, size_t bytes, const char* src) {
  if (src && bytes) { strncpy(dst, src, bytes-1); dst[bytes-1] = '\0'; }
}
static CcldLogEvent ccldLogBase(CcldState* s, CcldLogType type, uint64_t seq, uint64_t now) {
  CcldLogEvent e{};
  e.magic = 0x444c4343u; e.version = 1; e.type = type;
  e.hash = s->hash; e.seq = seq; e.nowNs = now; e.rank = s->rank; e.nranks = s->nranks;
  return e;
}
static void ccldLogBatch(CcldState* s, const CcldLogEvent* events, size_t count) {
  if (!s->logQueue->pushBatch(events, count)) {
    s->lastDroppedSeq.store(events[count - 1].seq, std::memory_order_relaxed);
    s->logDrops.fetch_add(count, std::memory_order_release);
  }
}
static void ccldLog(CcldState* s, const CcldLogEvent& e) {
  ccldLogBatch(s, &e, 1);
}
static void ccldLogEnteredSlim(CcldState* s, const CcldEnteredSlim& slim) {
  if (!s->enteredQueue->push(slim)) {
    s->lastDroppedSeq.store(slim.seq, std::memory_order_relaxed);
    s->logDrops.fetch_add(1, std::memory_order_release);
  }
}
static CcldLogEvent ccldExpandEntered(CcldState* s, const CcldEnteredSlim& slim) {
  CcldLogEvent e = ccldLogBase(s, CcldLogEntered, slim.seq, slim.nowNs);
  e.count = slim.count;
  e.bytes = slim.bytes;
  ccldCopyString(e.op, sizeof(e.op), ncclFuncToString(static_cast<ncclFunc_t>(slim.op)));
  ccldCopyString(e.datatype, sizeof(e.datatype), ncclDatatypeToString(static_cast<ncclDataType_t>(slim.datatype)));
  ccldLogReduction(e, slim.reduction);
  return e;
}
static void ccldStatus(CcldState* s, const char*, uint64_t seq, const char* reason) {
  CcldLogEvent e = ccldLogBase(s, CcldLogDropped, seq, ccldNow());
  ccldCopyString(e.reason, sizeof(e.reason), reason);
  ccldLog(s, e);
}
static size_t ccldReadBatch(CcldState* s, CcldLogEvent* batch, size_t capacity) {
  size_t n = 0;
  uint64_t lost = s->logDrops.exchange(0, std::memory_order_acq_rel);
  if (lost) {
    batch[n] = ccldLogBase(s, CcldLogDropped, s->lastDroppedSeq.load(std::memory_order_relaxed), ccldNow());
    batch[n].count = lost;
    ccldCopyString(batch[n].reason, sizeof(batch[n].reason), "binary_queue_overflow");
    ++n;
  }
  while (n < capacity) {
    const CcldLogEvent* nextLog = s->logQueue->peek();
    const CcldEnteredSlim* nextEnt = s->enteredQueue ? s->enteredQueue->peek() : nullptr;
    if (nextEnt && (!nextLog || nextEnt->seq <= nextLog->seq)) {
      CcldEnteredSlim slim{};
      if (s->enteredQueue->pop(slim)) batch[n++] = ccldExpandEntered(s, slim);
    } else if (nextLog) {
      size_t ready = s->logQueue->popBatch(batch + n, capacity - n);
      if (!ready) break;
      n += ready;
    } else {
      break;
    }
  }
  return n;
}
static uint64_t ccldLoad(const uint64_t* p) {
  return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static void ccldSample(CcldState* s, int idx, bool done) {
  CcldSlot& slot = s->slots[idx];
  const CcldBlock& b = *ccldFrameBlock(s->frame, idx, s->frameChannels, s->frameGroups);
  const CcldChannel* channels = reinterpret_cast<const CcldChannel*>(
      reinterpret_cast<const unsigned char*>(&b) + offsetof(CcldBlock, channel));
  const unsigned groups = slot.activeGroups ? slot.activeGroups : s->frameGroups;
  uint64_t progress = 0;
  for (int c = slot.lo; c <= slot.hi; ++c) {
    uint64_t send = 0, recv = 0;
    const CcldChannel* base = &channels[c * s->frameGroups];
    for (unsigned g = 0; g < groups; ++g) {
      send += ccldLoad(&base[g].send);
      recv += ccldLoad(&base[g].recv);
    }
    if (send != slot.lastSend[c]) ++slot.changesSend[c];
    if (recv != slot.lastRecv[c]) ++slot.changesRecv[c];
    slot.lastSend[c] = send;
    slot.lastRecv[c] = recv;
    progress |= send | recv;
  }
  if (!done && !slot.firstProgressNs && progress) slot.firstProgressNs = ccldNow();
}
static size_t ccldEmitPart(CcldState* s, int idx, CcldLogType type, uint64_t now,
                           unsigned part, unsigned parts, CcldLogEvent* batch) {
  CcldSlot& slot = s->slots[idx];
  const uint64_t window = now > slot.lastDumpNs ? now - slot.lastDumpNs : 1;
  const bool treeWait = slot.treeWait != nullptr;
  const bool ringWait = slot.ringWait && s->waitFrame != nullptr;
  const bool hasWait = ringWait || treeWait;
  CcldLogEvent& e = batch[hasWait];
  e = ccldLogBase(s, type, slot.seq, now);
  if (parts > 1) {
    e.version = CCLD_FRAGMENT_VERSION;
    e.reserved = (parts << 16) | (part << 8) | type;
  }
  if (slot.firstProgressNs >= slot.startNs && slot.firstProgressNs < now)
    ccldLogFirstProgress(e, slot.firstProgressNs);
  ccldLogReduction(e, slot.builtinReduction);
  e.startNs = slot.startNs; e.windowNs = window; e.count = slot.count; e.bytes = slot.bytes;
  const int first = slot.lo + part * CCLD_RECORD_CHANNELS;
  e.nChannels = std::min(CCLD_RECORD_CHANNELS, unsigned(slot.hi - first + 1));
#ifdef CCLD_FAULT_INJECTION
  if (s->faultKind != 0 && parts == 1) {
    const CcldBlock& block = *ccldFrameBlock(s->frame, idx, s->frameChannels, s->frameGroups);
    const auto* channels = reinterpret_cast<const CcldChannel*>(
        reinterpret_cast<const unsigned char*>(&block) + offsetof(CcldBlock, channel));
    for (int c = slot.lo; c <= slot.hi; ++c)
      for (unsigned g = 0; g < s->frameGroups; ++g)
        e.reserved |= uint32_t(ccldLoad(&channels[c * s->frameGroups + g].executedFault));
  }
#endif
  ccldCopyString(e.op, sizeof(e.op), slot.op); ccldCopyString(e.algorithm, sizeof(e.algorithm), slot.algo);
  ccldCopyString(e.protocol, sizeof(e.protocol), slot.proto); ccldCopyString(e.datatype, sizeof(e.datatype), slot.dtype);
  CcldLogEvent& w = batch[0];
  const CcldWaitChannel* ringWaits = ringWait ? reinterpret_cast<const CcldWaitChannel*>(
      reinterpret_cast<const unsigned char*>(s->waitFrame) + size_t(idx) * s->waitBlockBytes) : nullptr;
  if (ringWait || treeWait) {
    ccldCopyString(e.reason, sizeof(e.reason), treeWait ? "tree_wait_v1" : "ring_wait_v1");
    w = ccldLogBase(s, treeWait ? CcldLogTreeWait : CcldLogRingWait, slot.seq, now);
    w.version = e.version;
    w.reserved = parts > 1 ? e.reserved : type;
    w.nChannels = e.nChannels;
  }
  for (unsigned i = 0; i < e.nChannels; ++i) {
    const int c = first + i;
    CcldLogChannel& channel = e.channels[i];
    channel.id = c; channel.parent = s->parents[c];
    channel.send = slot.lastSend[c]; channel.recv = slot.lastRecv[c];
    channel.sendChanges = slot.changesSend[c]; channel.recvChanges = slot.changesRecv[c];
    channel.sendDelta = slot.lastSend[c] - slot.dumpSend[c]; channel.recvDelta = slot.lastRecv[c] - slot.dumpRecv[c];
    if (treeWait) {
      const ncclTree& topology = s->treeTopology[c];
      CcldTreeLogChannel row{};
      row.id = c;
      row.parent = topology.up;
      static_assert(CCLD_TREE_PEERS - 1 == NCCL_MAX_TREE_ARITY, "Tree peer count differs");
      for (unsigned p = 0; p < CCLD_TREE_PEERS - 1; ++p) row.children[p] = topology.down[p];
      for (unsigned p = 0; p < CCLD_TREE_PEERS; ++p) {
        const auto& edge = slot.treeWait[c].peers[p];
        row.data[p] = std::min<uint64_t>(ccldLoad(&edge.data), UINT32_MAX);
        row.credit[p] = std::min<uint64_t>(ccldLoad(&edge.credit), UINT32_MAX);
      }
      memcpy(&w.channels[i], &row, sizeof(row));
    } else if (ringWait) {
      const uint64_t data = ccldLoad(&ringWaits[c].data);
      const uint64_t credit = ccldLoad(&ringWaits[c].credit);
      CcldLogChannel& wait = w.channels[i];
      wait.id = c; wait.parent = s->ringPrev[c]; wait.sendChanges = uint64_t(s->ringNext[c]);
      wait.send = data; wait.recv = credit;
    }
    slot.dumpSend[c] = slot.lastSend[c];
    slot.dumpRecv[c] = slot.lastRecv[c];
    slot.changesSend[c] = slot.changesRecv[c] = 0;
  }
  return hasWait ? 2 : 1;
}

static void ccldEmit(CcldState* s, int idx, CcldLogType type, uint64_t now) {
  CcldSlot& slot = s->slots[idx];
  const unsigned parts = (slot.hi - slot.lo + CCLD_RECORD_CHANNELS) / CCLD_RECORD_CHANNELS;
  constexpr unsigned maxParts = (CCLD_MAX_CHANNELS + CCLD_RECORD_CHANNELS - 1) / CCLD_RECORD_CHANNELS;
  CcldLogEvent batch[2 * maxParts];
  size_t count = 0;
  for (unsigned part = 0; part < parts; ++part)
    count += ccldEmitPart(s, idx, type, now, part, parts, batch + count);
  ccldLogBatch(s, batch, count);
  slot.lastDumpNs = now;
}

static void ccldResetCompletedSlot(CcldState* s, unsigned idx, CcldSlot& slot) {
  if (s->frame) {
    memset(ccldFrameBlock(s->frame, idx, s->frameChannels, s->frameGroups), 0,
           ccldBlockBytes(s->frameChannels, s->frameGroups));
  }
  if (s->waitFrame) {
    memset(reinterpret_cast<unsigned char*>(s->waitFrame) + size_t(idx) * s->waitBlockBytes, 0, s->waitBlockBytes);
  }
  if (s->doneTags) {
    __atomic_store_n(&s->doneTags[idx], 0u, __ATOMIC_RELAXED);
  }
  if (slot.lo >= 0 && slot.hi >= slot.lo && slot.hi < CCLD_MAX_CHANNELS) {
    const size_t nCh = size_t(slot.hi - slot.lo + 1);
    memset(&slot.lastSend[slot.lo], 0, nCh * sizeof(uint64_t));
    memset(&slot.lastRecv[slot.lo], 0, nCh * sizeof(uint64_t));
    memset(&slot.dumpSend[slot.lo], 0, nCh * sizeof(uint64_t));
    memset(&slot.dumpRecv[slot.lo], 0, nCh * sizeof(uint64_t));
    memset(&slot.changesSend[slot.lo], 0, nCh * sizeof(uint32_t));
    memset(&slot.changesRecv[slot.lo], 0, nCh * sizeof(uint32_t));
  }
}

static bool ccldSelectEventDevice(CcldState* s, int& currentDevice) {
  if (s->deviceFailed) return false;
  if (s->cudaDev == currentDevice) return true;
  const auto status = cudaSetDevice(s->cudaDev);
  if (status == cudaErrorCudartUnloading) {
    s->probeRuntimeUnloaded = true;
    return false;
  }
  if (status == cudaSuccess) {
    currentDevice = s->cudaDev;
    return true;
  }
  s->deviceFailed = true;
  currentDevice = -1;
  ccldStatus(s, "dropped", 0, "event_worker_device_setup_failed");
  return false;
}

static void ccldPollSlot(CcldState* s, unsigned i, int& currentDevice, uint64_t now, bool draining) {
  CcldSlot& slot = s->slots[i];
  if (s->probeRuntimeUnloaded || slot.phase.load(std::memory_order_acquire) != 2) return;
  if (!slot.done.load(std::memory_order_relaxed) && !slot.eventFailed.load(std::memory_order_relaxed)) {
    if (slot.streamMemOpArmed.load(std::memory_order_acquire)) {
      if (s->doneTags && __atomic_load_n(&s->doneTags[i], __ATOMIC_ACQUIRE) == slot.expectedTag) {
        slot.endNs.store(ccldNow(), std::memory_order_relaxed);
        slot.done.store(true, std::memory_order_release);
      }
    } else if (s->useEvent && slot.eventRecorded.load(std::memory_order_acquire) &&
               ccldSelectEventDevice(s, currentDevice)) {
      cudaError_t query = cudaEventQuery(slot.completionEvent);
      if (query == cudaErrorCudartUnloading) {
        s->probeRuntimeUnloaded = true;
        return;
      }
      if (query == cudaSuccess) {
        slot.endNs.store(ccldNow(), std::memory_order_relaxed);
        slot.done.store(true, std::memory_order_release);
      } else if (!draining && query != cudaErrorNotReady) {
        slot.eventFailed.store(true, std::memory_order_relaxed);
        ccldStatus(s, "dropped", slot.seq, "completion_event_query_failed");
      }
    }
  }
  if (s->probeRuntimeUnloaded) return;
  const bool done = slot.done.load(std::memory_order_acquire);
  ccldSample(s, int(i), done);
  if (done) {
    ccldEmit(s, int(i), CcldLogComplete, slot.endNs.load(std::memory_order_relaxed));
    ccldResetCompletedSlot(s, i, slot);
    s->activeWords[i >> 6].fetch_and(~(1ull << (i & 63)), std::memory_order_release);
    s->activeFrames.fetch_sub(1, std::memory_order_release);
    slot.phase.store(0, std::memory_order_release);
  } else if (draining ||
             (now >= slot.lastDumpNs && now - slot.lastDumpNs >= (slot.treeWait ? s->treeDumpNs : s->dumpNs))) {
    ccldEmit(s, int(i), CcldLogSnapshot, now);
  }
}

static void ccldPoll(CcldState* s, int& currentDevice, uint64_t now, bool draining) {
  const unsigned blocks = s->framePool.expandable() ? s->framePool.capacity() : s->frameBlocks;
  if (draining) {
    for (unsigned i = 0; i < blocks; ++i) ccldPollSlot(s, i, currentDevice, now, true);
    return;
  }
  const unsigned words = (blocks + 63) / 64;
  bool usedBitmap = false;
  for (unsigned w = 0; w < words; ++w) {
    uint64_t mask = s->activeWords[w].load(std::memory_order_acquire);
    if (!mask) continue;
    usedBitmap = true;
    while (mask) {
      const unsigned bit = unsigned(__builtin_ctzll(mask));
      mask &= mask - 1;
      const unsigned idx = (w << 6) + bit;
      if (idx < blocks) ccldPollSlot(s, idx, currentDevice, now, false);
    }
  }
  // Fallback for standalone unit tests that populate slot.phase directly without ccldPlan().
  if (!usedBitmap && s->activeFrames.load(std::memory_order_acquire) != 0) {
    for (unsigned i = 0; i < blocks; ++i) ccldPollSlot(s, i, currentDevice, now, false);
  }
}

// Registry locks only serialize worker loops and communicator lifecycle.
// Collective enqueue keeps using its own bounded queue and frame slots.
class CcldProcessWorkers {
  std::mutex probeMu, writerMu;
  std::mutex probeWakeMu;
  std::condition_variable probeCv, probeRetiredCv, writerCv;
  uint64_t probeGeneration = 0;
  alignas(64) std::atomic<bool> probeParked{true};
  std::vector<CcldState*> probes, writers;
  std::thread probe, writer;
  bool stopProbe = false, stopWriter = false;
  CcldNodeStream stream;
  std::string socketPath;
  size_t onlineUsers = 0;
  bool connected = false;
  uint64_t connectionGeneration = 0, reconnectAtNs = 0, reconnectDelayMs = 10;

  void retireProbe() {
    stopProbe = true;
    for (auto* state : probes) state->probeDone = true;
    probes.clear();
    probeRetiredCv.notify_all();
  }

  void probeLoop() {
    (void)pthread_setname_np(pthread_self(), "ccld-probe");
    int currentDevice = -1;
    uint64_t busyUntilNs = 0;
    constexpr uint64_t hysteresisNs = 2000000ull; // 2 ms active-poll grace window
    while (true) {
      std::unique_lock<std::mutex> wakeLock(probeWakeMu);
      const uint64_t generation = probeGeneration;
      probeParked.store(false, std::memory_order_relaxed);
      wakeLock.unlock();

      uint64_t deadline = UINT64_MAX;
      uint64_t minPollNs = 200000ull;
      bool anyActive = false;
      bool sawActive = false;
      {
        std::lock_guard<std::mutex> lock(probeMu);
        if (stopProbe) return;
        const uint64_t scanStart = ccldNow();
        for (auto it = probes.begin(); it != probes.end();) {
          CcldState* s = *it;
          uint64_t now = scanStart;
          minPollNs = std::min(minPollNs, s->pollUs * uint64_t{1000});
          if (s->probeStop) {
            ccldPoll(s, currentDevice, ccldNow(), true);
            if (s->probeRuntimeUnloaded) {
              retireProbe();
              return;
            }
            it = probes.erase(it);
            s->probeDone = true;
            probeRetiredCv.notify_all();
            continue;
          }
          if (s->activeFrames.load(std::memory_order_acquire) != 0) {
            sawActive = true;
            now = ccldNow();
            if (now >= s->nextPollNs) {
              ccldPoll(s, currentDevice, now, false);
              if (s->probeRuntimeUnloaded) {
                retireProbe();
                return;
              }
              s->nextPollNs = ccldNow() + s->pollUs * 1000ull;
            }
            if (s->activeFrames.load(std::memory_order_acquire) != 0) {
              anyActive = true;
              deadline = std::min(deadline, s->nextPollNs);
            }
          }
          if (now - s->lastHeartbeatNs >= s->dumpNs) {
            ccldLog(s, ccldLogBase(s, CcldLogHeartbeat, s->sequence.current(), now));
            s->lastHeartbeatNs = now;
          }
          deadline = std::min(deadline, s->lastHeartbeatNs + s->dumpNs);
          ++it;
        }
        if (sawActive) {
          busyUntilNs = ccldNow() + hysteresisNs;
        }
      }

      const uint64_t nowAfter = ccldNow();
      if (!anyActive && nowAfter < busyUntilNs) {
        const uint64_t graceWake = std::min(busyUntilNs, nowAfter + minPollNs);
        deadline = std::min(deadline, graceWake);
        wakeLock.lock();
        auto ready = [this, generation] { return probeGeneration != generation; };
        if (deadline > nowAfter) {
          probeCv.wait_for(wakeLock, std::chrono::nanoseconds(deadline - nowAfter), ready);
        }
        continue;
      }

      // Entering true idle park (or active short sleep): publish probeParked
      // with seq_cst and verify no communicator activated concurrently.
      if (!anyActive) {
        probeParked.store(true, std::memory_order_seq_cst);
        bool racedActive = false;
        {
          std::lock_guard<std::mutex> lock(probeMu);
          if (stopProbe) return;
          for (CcldState* s : probes) {
            if (s->probeStop || s->activeFrames.load(std::memory_order_seq_cst) != 0) {
              racedActive = true;
              break;
            }
          }
        }
        if (racedActive) {
          probeParked.store(false, std::memory_order_relaxed);
          continue;
        }
      }

      wakeLock.lock();
      auto ready = [this, generation] { return probeGeneration != generation; };
      if (deadline == UINT64_MAX) {
        probeCv.wait(wakeLock, ready);
      } else {
        const uint64_t now = ccldNow();
        if (deadline > now) probeCv.wait_for(wakeLock, std::chrono::nanoseconds(deadline - now), ready);
      }
      probeParked.store(false, std::memory_order_relaxed);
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
      for (auto it = writers.begin(); it != writers.end();) {
        CcldState* s = *it;
        if (!s->out && used + perComm + 3 > maxBatch) {
          send(mixed, used);
          used = 0;
        }
        if (!s->out && !connected) {
          // Preserve queued records for a retry. Destruction remains bounded
          // during an outage and leaves the interrupted coverage explicit.
          if (!s->writerStop) {
            ++it;
            continue;
          }
          --onlineUsers;
          it = writers.erase(it);
          s->writerDone = true;
          writerCv.notify_all();
          continue;
        }
        if (!s->out && s->writerGeneration != connectionGeneration) {
          mixed[used++] = s->registration;
          if (s->writerGeneration) {
            // A disconnected stream may have delivered only the start of a batch.
            // Drop overlap through this operation so it cannot complete an old fragment.
            s->lostThrough = s->sequence.current();
            auto gap = ccldLogBase(s, CcldLogDropped, s->lostThrough, ccldNow());
            std::strncpy(gap.reason, "agent_reconnect", sizeof(gap.reason) - 1);
            mixed[used++] = gap;
          }
          s->writerGeneration = connectionGeneration;
          worked = true;
        }
        size_t n = ccldReadBatch(s, s->out ? file : mixed + used, perComm);
        if (n) {
          worked = true;
          if (!s->out) {
            CcldLogEvent* begin = mixed + used;
            if (s->lostThrough) {
              CcldLogEvent* end = std::remove_if(begin, begin + n, [s](const CcldLogEvent& event) {
                return event.seq <= s->lostThrough;
              });
              used += end - begin;
            } else {
              used += n;
            }
          } else if (!s->ioFailed &&
                     (fwrite(file, sizeof(CcldLogEvent), n, s->out) != n || fflush(s->out) != 0)) {
            s->ioFailed = true;
            WARN("CCL-D shared writer lost a file sink");
          }
        }
        if (n || !s->writerStop) {
          ++it;
          continue;
        }
        if (!s->out) {
          mixed[used++] = ccldLogBase(s, CcldLogEnd, s->sequence.current(), ccldNow());
          --onlineUsers;
        }
        it = writers.erase(it);
        s->writerDone = true;
        writerCv.notify_all();
      }
      send(mixed, used);
      if (onlineUsers == 0 && !socketPath.empty()) {
        stream.close();
        connected = false;
        socketPath.clear();
        reconnectAtNs = 0;
        reconnectDelayMs = 10;
      }
      if (!worked && !writers.empty()) writerCv.wait_for(lock, std::chrono::milliseconds(2));
    }
  }

  void stop() {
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

  bool isParked() const {
    return probeParked.load(std::memory_order_seq_cst);
  }

  void wakeProbe() {
    std::lock_guard<std::mutex> lock(probeWakeMu);
    ++probeGeneration;
    probeParked.store(false, std::memory_order_relaxed);
    probeCv.notify_one();
  }

  bool attach(CcldState* s, const char* path) {
    std::unique_lock<std::mutex> plock(probeMu, std::defer_lock);
    std::unique_lock<std::mutex> wlock(writerMu, std::defer_lock);
    std::lock(plock, wlock);
    if (stopProbe || stopWriter) return false;
    probes.reserve(probes.size() + 1);
    writers.reserve(writers.size() + 1);
    if (path) {
      if (!onlineUsers) socketPath = path;
      else if (socketPath != path) return false;
      ++onlineUsers;
    }
    s->lastHeartbeatNs = ccldNow();
    probes.push_back(s);
    writers.push_back(s);
    wakeProbe();
    writerCv.notify_one();
    return true;
  }

  void detach(CcldState* s) {
    {
      std::unique_lock<std::mutex> lock(probeMu);
      s->probeStop = true;
      wakeProbe();
      probeRetiredCv.wait(lock, [s] { return s->probeDone; });
    }
    {
      std::unique_lock<std::mutex> lock(writerMu);
      s->writerStop = true;
      writerCv.notify_all();
      writerCv.wait(lock, [s] { return s->writerDone; });
    }
  }
};

static CcldProcessWorkers& ccldProcessWorkers() {
  static CcldProcessWorkers workers;
  return workers;
}
void ccldInit(ncclComm* comm) {
  static_assert(MAXCHANNELS <= CCLD_MAX_CHANNELS, "increase CCLD_MAX_CHANNELS");
  if (envNumber("NCCL_CCLD_ENABLE", 0, 0, 1) != 1) return;
  uint64_t mode = envNumber("NCCL_CCLD_MODE", 1, 0, 2);
  if (mode == 0) return;
  if (mode != 1) {
    WARN("CCL-D store-only prototype supports mode 1 only; telemetry disabled");
    return;
  }
  const char* dir = getenv("NCCL_CCLD_OUT_DIR");
  const char* nodeSocket = getenv("NCCL_CCLD_NODE_SOCKET");
  const bool inMemory = nodeSocket && *nodeSocket;
  if (!inMemory && (!dir || !*dir)) {
    WARN("CCL-D requires NCCL_CCLD_NODE_SOCKET or NCCL_CCLD_OUT_DIR; telemetry disabled");
    return;
  }
  CcldState* s = new (std::nothrow) CcldState(size_t(envNumber("NCCL_CCLD_PENDING_SLOTS", 1024, 256, 16384)));
  if (!s) {
    WARN("CCL-D state allocation failed"); return;
  }
  s->queueSlots = size_t(envNumber("NCCL_CCLD_QUEUE_SLOTS", 128, 128, 4096));
  s->logQueue.reset(new (std::nothrow) CcldQueue<CcldLogEvent>(s->queueSlots));
  s->enteredQueue.reset(new (std::nothrow) CcldQueue<CcldEnteredSlim>(s->queueSlots));
  if (!s->logQueue || !s->logQueue->valid() || !s->logQueue->lockFree() ||
      !s->enteredQueue || !s->enteredQueue->valid() || !s->enteredQueue->lockFree() ||
      !s->sequence.lockFree() || !s->pending.valid()) {
    WARN("CCL-D requires lock-free host queue and counter atomics"); delete s; return;
  }
  s->queueSlots = s->logQueue->slots();
  for (auto& word : s->activeWords) word.store(0, std::memory_order_relaxed);
  s->rank = comm->rank; s->nranks = comm->nRanks; s->hash = comm->commHash; s->mode = mode;
  s->countMode = static_cast<uint8_t>(
      envNumber("NCCL_CCLD_COUNT_MODE", CcldCountBuffered, CcldCountLegacy, CcldCountSilent));
  s->cudaDev = comm->cudaDev;
  const char* completion = getenv("NCCL_CCLD_COMPLETION");
  if (completion && strcmp(completion, "hostfunc") == 0) s->useEvent = false;
  else if (completion && strcmp(completion, "event") != 0) WARN("CCL-D unknown completion mode; using event");
  if (s->useEvent && envNumber("NCCL_CCLD_STREAM_MEMOP", 0, 0, 1) == 1) {
    s->writeValue32Fn = ccldResolveStreamMemOp();
    s->useStreamMemOp.store(s->writeValue32Fn != nullptr, std::memory_order_relaxed);
  }
#ifdef CCLD_FAULT_INJECTION
  const char* kind = getenv("NCCL_CCLD_FAULT_KIND");
  if (kind && strcmp(kind, "H3") == 0) s->faultKind = 1;
  else if (kind && strcmp(kind, "S2") == 0) s->faultKind = 2;
  if (getenv("NCCL_CCLD_FAULT_COMM_SIZE") &&
      envNumber("NCCL_CCLD_FAULT_COMM_SIZE", 0, 1, UINT64_MAX) != uint64_t(s->nranks))
    s->faultKind = 0;
  s->faultRank = envNumber("NCCL_CCLD_FAULT_RANK", UINT64_MAX, 0, uint64_t(comm->nRanks-1));
  s->faultOp = envNumber("NCCL_CCLD_FAULT_OP", 0, 1, UINT64_MAX);
  s->faultRepeats = envNumber("NCCL_CCLD_FAULT_REPEATS", 1, 1, 100);
  // Bound the simulated stall: user may choose up to 30 billion GPU clock cycles.
  s->faultCycles = envNumber("NCCL_CCLD_FAULT_CYCLES", 0, 1, 30000000000ull);
  if (s->faultKind && (s->faultRank == UINT64_MAX || s->faultOp == 0 || s->faultCycles == 0)) {
    WARN("CCL-D fault simulation disabled: rank, operation and bounded cycles are required");
    s->faultKind = 0;
  }
#else
  if (getenv("NCCL_CCLD_FAULT_KIND")) WARN("CCL-D fault injection is not compiled into this build");
#endif
  s->pollUs = envNumber("NCCL_CCLD_POLL_US", 200, 20, 1000000);
  const uint64_t dumpMs = envNumber("NCCL_CCLD_DUMP_MS", 1000, 10, 60000);
  s->dumpNs = dumpMs * 1000000ull;
  s->treeDumpNs = envNumber("NCCL_CCLD_TREE_SNAPSHOT_MS", dumpMs, 1, 60000) * 1000000ull;
  if (!inMemory) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/ccld-%016" PRIx64 "-rank%d-pid%ld.ccldbin", dir, s->hash, s->rank, (long)getpid());
    if (n < 0 || size_t(n) >= sizeof(path) || (s->out = fopen(path, "wb")) == nullptr) {
      WARN("CCL-D cannot open output; telemetry disabled"); delete s; return;
    }
  }
  if (comm->nChannels < 1 || comm->nChannels > CCLD_MAX_CHANNELS) {
    WARN("CCL-D channel count is outside the supported frame range");
    delete s; return;
  }
  s->frameChannels = unsigned(comm->nChannels);
  for (unsigned c = 0; c < s->frameChannels; ++c) {
    s->parents[c] = comm->channels[c].tree.up;
    s->ringPrev[c] = comm->channels[c].ring.prev;
    s->ringNext[c] = comm->channels[c].ring.next;
  }
  const char* selectedAlgo = getenv("NCCL_ALGO");
  const bool forcedRing = selectedAlgo && strcasecmp(selectedAlgo, "Ring") == 0;
  const bool forcedTree = selectedAlgo && strcasecmp(selectedAlgo, "Tree") == 0;
  s->frameGroups = forcedRing ? 1 : CCLD_GROUPS;
  const bool waitRequested = envNumber("NCCL_CCLD_WAIT_ENABLE", 0, 0, 1) == 1;
  const bool treeRequested = envNumber("NCCL_CCLD_TREE_WAIT_ENABLE", 0, 0, 1) == 1;
  s->ringWaitEnabled = waitRequested && !forcedTree;
  s->treeWaitEnabled = treeRequested && !forcedRing;
  if (waitRequested && !s->ringWaitEnabled) WARN("CCL-D Ring wait disabled because NCCL_ALGO=Tree");
  if (treeRequested && !s->treeWaitEnabled) WARN("CCL-D Tree wait disabled because NCCL_ALGO=Ring");
  if (s->treeWaitEnabled) {
    s->treeTopology.reset(new (std::nothrow) ncclTree[s->frameChannels]);
    if (!s->treeTopology) {
      WARN("CCL-D Tree topology allocation failed");
      delete s; return;
    }
    for (unsigned c = 0; c < s->frameChannels; ++c) s->treeTopology[c] = comm->channels[c].tree;
  }
  const unsigned fixed = unsigned(envNumber("NCCL_CCLD_FRAME_BLOCKS", CCLD_BLOCKS, CCLD_BLOCKS, CCLD_MAX_BLOCKS));
  const unsigned initial = unsigned(envNumber("NCCL_CCLD_INIT_FRAMES", fixed, CCLD_BLOCKS, CCLD_MAX_BLOCKS));
  s->frameBlocks = unsigned(envNumber("NCCL_CCLD_MAX_FRAMES", initial, initial, CCLD_MAX_BLOCKS));
  s->framePool.initialize(initial, s->frameBlocks);
  s->slots.reset(new (std::nothrow) CcldSlot[s->frameBlocks]);
  if (!s->slots) {
    WARN("CCL-D frame slot metadata allocation failed");
    delete s; return;
  }
  s->frameBytes = ccldFrameBytes(s->frameChannels, s->frameGroups, s->frameBlocks);
  const size_t doneOffset = (s->frameBytes + 63u) & ~size_t(63u);
  const size_t totalFrameAlloc = s->useStreamMemOp ? (doneOffset + s->frameBlocks * sizeof(uint32_t)) : s->frameBytes;
  cudaError_t err = ccldMappedHostAlloc(&s->frameAllocation, totalFrameAlloc);
  if (err != cudaSuccess) {
    WARN("CCL-D mapped allocation failed: %s", cudaGetErrorString(err));
    delete s; return;
  }
  s->frame = static_cast<CcldFrame*>(s->frameAllocation.host);
  s->device = static_cast<CcldFrame*>(s->frameAllocation.device);
  if (s->useStreamMemOp) {
    s->doneTags = reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(s->frame) + doneOffset);
    s->doneTagsDev = reinterpret_cast<CUdeviceptr>(reinterpret_cast<unsigned char*>(s->device) + doneOffset);
  }
  if (s->treeWaitEnabled || s->ringWaitEnabled) {
    s->waitBlockBytes = size_t(s->frameChannels) * (s->treeWaitEnabled ? sizeof(CcldTreeWaitChannel) : sizeof(CcldWaitChannel));
    s->waitBytes = s->frameBlocks * s->waitBlockBytes;
    err = ccldMappedHostAlloc(&s->waitAllocation, s->waitBytes);
    if (err != cudaSuccess) {
      WARN("CCL-D wait frame allocation failed: %s", cudaGetErrorString(err));
      ccldMappedHostFree(&s->frameAllocation); delete s; return;
    }
    s->waitFrame = static_cast<CcldWaitChannel*>(s->waitAllocation.host);
    s->waitDevice = static_cast<CcldWaitChannel*>(s->waitAllocation.device);
  }
  if (s->useEvent) {
    for (unsigned i = 0; i < s->frameBlocks; ++i) {
      err = cudaEventCreateWithFlags(&s->slots[i].completionEvent, cudaEventDisableTiming);
      if (err != cudaSuccess) {
        WARN("CCL-D event allocation failed: %s", cudaGetErrorString(err));
        for (unsigned j = 0; j < i; ++j) cudaEventDestroy(s->slots[j].completionEvent);
        ccldMappedHostFree(&s->waitAllocation);
        ccldMappedHostFree(&s->frameAllocation); delete s; return;
      }
    }
  }
  if (s->framePool.expandable())
    INFO(NCCL_INIT, "CCL-D rank %d frame_pool initial=%u limit=%u mapped_frame_bytes=%zu mapped_wait_bytes=%zu",
         s->rank, initial, s->frameBlocks, s->frameAllocation.bytes, s->waitAllocation.bytes);
  s->frame->mode = mode;
  gethostname(s->host, sizeof(s->host)-1);
  CcldLogEvent init = ccldLogBase(s, CcldLogInit, 0, ccldNow());
  init.reserved = s->frameBlocks; // Version-1 init records used zero before this extension.
  init.bytes = s->queueSlots; init.windowNs = s->logQueue->allocatedBytes();
  init.count = s->waitBytes;
  init.frameBytes = s->frameAllocation.bytes; init.frameChannels = s->frameChannels; init.frameGroups = s->frameGroups;
  init.pollUs = s->pollUs; init.mode = s->mode;
  ccldCopyString(init.host, sizeof(init.host), s->host);
  const char* completionMode = s->useStreamMemOp.load(std::memory_order_relaxed) ?
      "stream_memop" : (s->useEvent ? "event_query" : "hostfunc");
  ccldCopyString(init.reason, sizeof(init.reason), completionMode);
  INFO(NCCL_INIT, "CCL-D rank %d completion=%s", s->rank, completionMode);
  s->reuseNcclCompletionEvent = envNumber("NCCL_CCLD_REUSE_NCCL_COMPLETION_EVENT", 0, 0, 1) == 1;
  INFO(NCCL_INIT, "CCL-D rank %d commHash=%016llx nccl_completion_event_reuse=%s",
       s->rank, static_cast<unsigned long long>(s->hash), s->reuseNcclCompletionEvent ? "on" : "off");
  s->registration = init;
  if (s->out) ccldLog(s, init);
  bool registered = false;
  try {
    registered = ccldProcessWorkers().attach(s, inMemory ? nodeSocket : nullptr);
  } catch (const std::exception& e) {
    WARN("CCL-D shared worker setup failed: %s", e.what());
  }
  if (!registered) {
    WARN("CCL-D shared telemetry registration failed");
    if (s->useEvent) for (unsigned i = 0; i < s->frameBlocks; ++i) cudaEventDestroy(s->slots[i].completionEvent);
    ccldMappedHostFree(&s->waitAllocation);
    ccldMappedHostFree(&s->frameAllocation); delete s; return;
  }
  comm->ccldState = s;
}
void ccldDeviceConfig(ncclComm* comm, CcldFrame** frame, uint32_t* blockBytes,
                      uint8_t* groups, uint8_t* countMode,
                      CcldWaitChannel** waitFrame, uint32_t* waitBlockBytes) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  *frame = s ? s->device : nullptr;
  *blockBytes = s ? uint32_t(ccldBlockBytes(s->frameChannels, s->frameGroups)) : 0;
  *groups = s ? s->frameGroups : 0;
  *countMode = s ? s->countMode : static_cast<uint8_t>(CcldCountLegacy);
  *waitFrame = s ? s->waitDevice : nullptr;
  uint32_t waitCfg = s ? (uint32_t(s->waitBlockBytes) & CCLD_WAIT_BYTES_MASK) : 0;
  if (s && s->ringWaitEnabled) waitCfg |= CCLD_WAIT_RING_FLAG;
  if (s && s->treeWaitEnabled) waitCfg |= CCLD_WAIT_TREE_FLAG;
  *waitBlockBytes = waitCfg;
}
uint64_t ccldEnter(ncclComm* comm, const ncclInfo* info) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  bool valid = false;
  uint64_t seq = s->sequence.next(&valid);
  if (!valid) return seq;
  const uint64_t now = ccldNow();
  uint64_t bytes = info->count * uint64_t(ncclTypeSize(info->datatype));
  if (info->coll == ncclFuncAllGather || info->coll == ncclFuncReduceScatter) bytes *= comm->nRanks;
  CcldStart start(now, info->count, bytes, ncclFuncToString(info->coll), ncclDatatypeToString(info->datatype));
  if ((info->coll == ncclFuncAllReduce || info->coll == ncclFuncReduceScatter ||
       info->coll == ncclFuncReduce) && info->op >= ncclSum && info->op < ncclNumOps)
    start.builtinReduction = static_cast<uint32_t>(info->op) + 1;
  if (!s->pending.publish(seq, start)) {
    ccldStatus(s, "dropped", seq, "pending_ring_full_or_counter_wrap");
    return seq;
  }
  ccldLogEnteredSlim(s, CcldEnteredSlim{seq, now, start.count, start.bytes,
      uint32_t(info->coll), uint32_t(info->datatype), start.builtinReduction});
  return seq;
}

void ccldDiscardGroupedTask(ncclComm* comm, uint64_t seq) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  if (s && s->pending.forget(seq)) ccldStatus(s, "dropped", seq, "multiple_collectives");
}

void ccldPlan(ncclComm* comm, ncclKernelPlan* plan) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  ncclTaskColl* task = ncclIntruQueueHead(&plan->collTaskQueue);
  if (!task) return;
  if (task->next) {
    for (ncclTaskColl* t = task; t; t = t->next) ccldDiscardGroupedTask(comm, t->ccldSeq);
    return;
  }
  CcldStart start{};
  if (!s->pending.take(task->ccldSeq, &start)) {
    ccldStatus(s, "dropped", task->ccldSeq, "pending_metadata_missing");
    return;
  }
  CcldPlanDescriptor desc;
  desc.persistent = plan->persistent;
  desc.p2pPresent = !ncclIntruQueueEmpty(&plan->p2pTaskQueue);
  desc.collective = task->func == ncclFuncAllReduce ? CcldCollective::AllReduce :
      task->func == ncclFuncAllGather ? CcldCollective::AllGather :
      task->func == ncclFuncReduceScatter ? CcldCollective::ReduceScatter : CcldCollective::Other;
  desc.algorithm = task->algorithm == NCCL_ALGO_RING ? CcldAlgorithm::Ring :
      task->algorithm == NCCL_ALGO_TREE ? CcldAlgorithm::Tree : CcldAlgorithm::Other;
  ncclWorkList* node = ncclIntruQueueHead(&plan->workQueue);
  ncclDevWorkColl* work = nullptr;
  if (node && (node->workType == ncclDevWorkTypeColl || node->workType == ncclDevWorkTypeCollReg)) {
    desc.workType = node->workType == ncclDevWorkTypeColl ? CcldWorkType::Collective : CcldWorkType::CollectiveRegistered;
    work = reinterpret_cast<ncclDevWorkColl*>(node + 1);
    desc.channelLo = work->channelLo;
    desc.channelHi = work->channelHi;
  }
  desc.multipleWork = node && node->next;
  desc.frameChannels = s->frameChannels;
  desc.frameGroups = s->frameGroups;
  const CcldPlanDecision decision = ccldPlanDecision(desc);
  if (!decision.supported()) {
    ccldStatus(s, "dropped", task->ccldSeq, ccldPlanReasonString(decision.reason));
    return;
  }
  // The narrow slot encoding can reuse work->root only on rootless collectives.
  if (task->func != ncclFuncAllReduce && task->func != ncclFuncAllGather &&
      task->func != ncclFuncReduceScatter) {
    ccldStatus(s, "dropped", task->ccldSeq, "unsupported_collective");
    return;
  }
  const unsigned index = s->framePool.claim(task->ccldSeq, [s](unsigned candidate) {
    int freePhase = 0;
    return s->slots[candidate].phase.compare_exchange_strong(freePhase, 1, std::memory_order_acq_rel);
  });
  if (index == s->frameBlocks) {
    ccldStatus(s, "dropped", task->ccldSeq, "frame_slot_busy");
    return;
  }
  CcldSlot& slot = s->slots[index];
  // Free slots (phase==0) are pre-zeroed at ccldInit and upon completion by ccld-probe.
  CcldBlock* block = ccldFrameBlock(s->frame, index, s->frameChannels, s->frameGroups);
  block->commHash = s->hash;
  block->opCount = task->ccldSeq;
#ifdef CCLD_FAULT_INJECTION
  if (s->faultKind && s->faultRank == uint64_t(s->rank) && task->ccldSeq >= s->faultOp && task->ccldSeq - s->faultOp < s->faultRepeats) {
    work->ccldFaultKind = s->faultKind;
    work->ccldFaultCycles = s->faultCycles;
  }
#endif
  __atomic_store_n(&s->frame->kernelIndex, uint64_t(index), __ATOMIC_RELAXED);
  __atomic_store_n(&s->frame->counter, task->ccldSeq, __ATOMIC_RELAXED);
  __atomic_store_n(&s->frame->detectChannel, uint64_t(work->channelHi - work->channelLo + 1), __ATOMIC_RELAXED);
  slot.seq = task->ccldSeq; slot.startNs = start.ns; slot.lastDumpNs = slot.startNs;
  slot.count = start.count; slot.bytes = start.bytes;
  slot.builtinReduction = start.builtinReduction;
  slot.firstProgressNs = 0;
  slot.op = start.op; slot.dtype = start.datatype;
  slot.algo = ncclAlgoToString(task->algorithm); slot.proto = ncclProtoToString(task->protocol);
  slot.lo = work->channelLo; slot.hi = work->channelHi;
  slot.activeGroups = task->algorithm == NCCL_ALGO_RING ? 1u : s->frameGroups;
  slot.ringWait = s->ringWaitEnabled && task->algorithm == NCCL_ALGO_RING;
  slot.treeWait = s->treeWaitEnabled && s->treeTopology && task->algorithm == NCCL_ALGO_TREE &&
      task->protocol == NCCL_PROTO_SIMPLE ?
      reinterpret_cast<const CcldTreeWaitChannel*>(
          reinterpret_cast<const unsigned char*>(s->waitFrame) + size_t(index) * s->waitBlockBytes) : nullptr;
  slot.expectedTag = (uint32_t(task->ccldSeq) & 0x7fffffffu) | 0x80000000u;
  slot.done.store(false, std::memory_order_relaxed);
  slot.endNs.store(0, std::memory_order_relaxed);
  slot.eventRecorded.store(false, std::memory_order_relaxed);
  slot.streamMemOpArmed.store(false, std::memory_order_relaxed);
  slot.eventFailed.store(false, std::memory_order_relaxed);
  slot.phase.store(2, std::memory_order_release);
  s->activeWords[unsigned(index) >> 6].fetch_or(1ull << (unsigned(index) & 63), std::memory_order_release);
  const bool wasIdle = s->activeFrames.fetch_add(1, std::memory_order_seq_cst) == 0;
  ccldSetWorkSlotPlus1(work, index + 1);
  plan->ccldSlotPlus1 = index + 1;
  if (wasIdle && ccldProcessWorkers().isParked()) ccldProcessWorkers().wakeProbe();
}
static void CUDART_CB ccldDone(void* data) {
  CcldCallback* cb = static_cast<CcldCallback*>(data);
  CcldState* s = cb->state;
  CcldSlot& slot = s->slots[cb->slot];
  slot.endNs.store(ccldNow(), std::memory_order_relaxed);
  slot.done.store(true, std::memory_order_release);
  delete cb;
  // This must be the callback's last access to s; destruction checks it.
  s->callbacksOutstanding.fetch_sub(1, std::memory_order_release);
}
void ccldCallbackEnqueue(ncclComm* comm, ncclKernelPlan* plan, cudaStream_t stream) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  const int slotIdx = plan->ccldSlotPlus1 - 1;
  if (s->useEvent) {
    CcldSlot& slot = s->slots[slotIdx];
    if (s->useStreamMemOp.load(std::memory_order_relaxed)) {
#if CUDART_VERSION >= 11030
      if (s->reuseNcclCompletionEvent && !plan->persistent &&
          !ncclCudaGraphValid(comm->planner.capturingGraph) &&
          !comm->sharedRes->deviceStream.everCaptured &&
          plan == ncclIntruQueueHead(&comm->planner.planQueue) && plan->next == nullptr) {
        // Only the host plan changes. The GPU work still has the original slot index.
        plan->ccldSlotPlus1 = -plan->ccldSlotPlus1;
        return;
      }
#endif
      CUresult cuErr = s->writeValue32Fn(reinterpret_cast<CUstream>(stream),
          s->doneTagsDev + size_t(slotIdx) * sizeof(uint32_t),
          slot.expectedTag, CU_STREAM_WRITE_VALUE_DEFAULT);
      if (cuErr == CUDA_SUCCESS) {
        slot.streamMemOpArmed.store(true, std::memory_order_release);
        return;
      }
      if (cuErr != CUDA_ERROR_NOT_SUPPORTED && cuErr != CUDA_ERROR_INVALID_VALUE) {
        slot.eventFailed.store(true, std::memory_order_relaxed);
        ccldStatus(s, "dropped", slot.seq, "completion_event_record_failed");
        WARN("CCL-D stream write-value failed: %d", int(cuErr));
        return;
      }
      // Graceful fallback to cudaEventRecord if stream memops are rejected on this stream.
      if (s->useStreamMemOp.exchange(false, std::memory_order_relaxed))
        INFO(NCCL_INIT, "CCL-D rank %d stream memop rejected (%d), using event completion", s->rank, int(cuErr));
    }
    cudaError_t err = cudaEventRecord(slot.completionEvent, stream);
    if (err == cudaSuccess) {
      slot.eventRecorded.store(true, std::memory_order_release);
    } else {
      slot.eventFailed.store(true, std::memory_order_relaxed);
      ccldStatus(s, "dropped", slot.seq, "completion_event_record_failed");
      WARN("CCL-D event record failed: %s", cudaGetErrorString(err));
      // Do not reuse the slot while a kernel may still be writing to it.
    }
    return;
  }
  CcldCallback* cb = new CcldCallback{s, slotIdx};
  s->callbacksOutstanding.fetch_add(1, std::memory_order_relaxed);
  cudaError_t err = cudaLaunchHostFunc(stream, ccldDone, cb);
  if (err != cudaSuccess) {
    delete cb;
    s->callbacksOutstanding.fetch_sub(1, std::memory_order_release);
    ccldStatus(s, "dropped", s->slots[slotIdx].seq, "host_callback_failed");
    WARN("CCL-D callback enqueue failed: %s", cudaGetErrorString(err));
    // Do not reuse the slot: the kernel may still be writing to it.
  }
}
cudaEvent_t ccldDeferredCompletionEvent(ncclComm* comm, int slotPlus1) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  return s->slots[slotPlus1 - 1].completionEvent;
}

void ccldFinishDeferredCompletion(ncclComm* comm, int slotPlus1, bool success, bool eventRecorded) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  CcldSlot& slot = s->slots[slotPlus1 - 1];
  if (success) {
    ++s->reusedCompletionEvents;
    // Do not let the probe recycle this event before CUDA captures its record
    // in the strong stream's wait command.
    slot.eventRecorded.store(true, std::memory_order_release);
  } else {
    ccldStatus(s, "dropped", slot.seq, "completion_event_dependency_failed");
    if (eventRecorded) {
      // The launch stream still owns a valid completion fence even when its
      // dependency could not be installed on the strong stream.
      slot.eventRecorded.store(true, std::memory_order_release);
    } else {
      slot.eventFailed.store(true, std::memory_order_relaxed);
    }
  }
}

void ccldFree(ncclComm* comm) {
  CcldState* s = static_cast<CcldState*>(comm->ccldState);
  if (!s) return;
  ccldProcessWorkers().detach(s);
  if (s->framePool.expandable())
    INFO(NCCL_INIT, "CCL-D rank %d frame_pool final=%u limit=%u",
         s->rank, s->framePool.capacity(), s->frameBlocks);
  INFO(NCCL_INIT, "CCL-D rank %d commHash=%016llx nccl_completion_events_reused=%llu",
       s->rank, static_cast<unsigned long long>(s->hash),
       static_cast<unsigned long long>(s->reusedCompletionEvents));
  bool active = false;
  for (unsigned i = 0; i < s->frameBlocks; ++i) active |= s->slots[i].phase.load(std::memory_order_acquire) != 0;
  active |= s->callbacksOutstanding.load(std::memory_order_acquire) != 0;
  if (s->out) {
    fclose(s->out);
    s->out = nullptr;
  }
  comm->ccldState = nullptr;
  if (active) {
    // An aborted/erroring CUDA stream may suppress callbacks. Keep storage alive
    // until process exit rather than risking a device or callback use-after-free.
    WARN("CCL-D retains pinned storage after incomplete/aborted kernel");
    return;
  }
  if (s->useEvent) for (unsigned i = 0; i < s->frameBlocks; ++i) cudaEventDestroy(s->slots[i].completionEvent);
  ccldMappedHostFree(&s->waitAllocation);
  ccldMappedHostFree(&s->frameAllocation);
  delete s;
}
