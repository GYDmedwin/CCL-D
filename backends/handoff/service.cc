#include "service.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace handoff {
static bool enabled(const char* name) {
  const char* value=getenv(name);
  return value && strcmp(value,"1")==0;
}
static thread_local unsigned submission_depth;
static thread_local unsigned capture_only_depth;
static thread_local unsigned pp_sends, pp_receives;
static thread_local bool submission_shadow_armed;
static thread_local uint64_t submission_token;
static std::atomic<uint64_t> submission_serial{1};
static thread_local OpKey submitted;
static thread_local bool ambiguous_submission;
static thread_local bool native_seen;
bool in_submission_scope() { return submission_depth!=0; }
uint64_t submission_id() { return submission_depth ? submission_token : 0; }
uint64_t pre_submit_id() { return native_seen ? 0 : submission_id(); }
static inline bool allow_shadow() {
  // Event ownership and wait tracing still use the submission token.
  static const bool armed_only=enabled("CCLD_HANDOFF_ARMED_ONLY");
  if (capture_only_depth) return false;
  return !armed_only || (submission_depth && submission_shadow_armed && !native_seen);
}

bool shadow_record_allowed() { return allow_shadow(); }
#if defined(HANDOFF_HIP) && defined(HANDOFF_PRODUCTION)
RecordPolicy record_policy() {
  const bool active=submission_depth!=0;
  return {active && !native_seen ? submission_token : 0,active,allow_shadow()};
}
#endif

enum class ShadowScope { legacy, capture_only, armed };
static uint64_t begin_submission(ShadowScope scope) {
  static const bool mixed=enabled("CCLD_HANDOFF_MIXED_SHADOW_EVENTS");
  if (submission_depth++==0) {
    submission_token=mixed || scope!=ShadowScope::legacy ?
        submission_serial.fetch_add(1,std::memory_order_relaxed) : 0;
    submission_shadow_armed=scope==ShadowScope::armed;
    native_seen=false;
    submitted={};
    ambiguous_submission=false;
    pp_sends=pp_receives=0;
  }
  if (scope==ShadowScope::capture_only && !capture_only_depth) capture_only_depth=submission_depth;
  if (!submission_token && scope!=ShadowScope::legacy)
    submission_token=submission_serial.fetch_add(1,std::memory_order_relaxed);
  return submission_token;
}

Tracker& tracker() {
  static auto* state = new Tracker(enabled("CCLD_HANDOFF_SHADOW_EVENTS"),
                                   enabled("CCLD_HANDOFF_TRANSPARENT_WAITS"),
                                   enabled("CCLD_HANDOFF_MIXED_SHADOW_EVENTS"),
                                   enabled("CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT"));
  return *state;
}
static std::string details() {
  auto& t=tracker();
  std::ostringstream out;
  out<<"{\"shadow_recorded\":"<<t.shadow_recorded<<",\"shadow_unavailable\":"<<t.shadow_unavailable
     <<",\"shadow_queries\":"<<t.shadow_queries<<",\"wait_edges\":"<<t.wait_edges
     <<",\"mixed_shadow_bound\":"<<t.mixed_shadow_bound
     <<",\"mixed_shadow_queries\":"<<t.mixed_shadow_queries
     <<",\"mixed_shadow_latches\":"<<t.mixed_shadow_latches
     <<",\"ordinary_collision_relocations\":"<<t.ordinary_collision_relocations
     <<",\"ordinary_collision_retirements\":"<<t.ordinary_collision_retirements
     <<",\"mixed_collision_relocations\":"<<t.mixed_collision_relocations
     <<",\"mixed_collision_retirements\":"<<t.mixed_collision_retirements
     <<",\"wait_edges_dropped\":"<<t.wait_edges_dropped<<",\"wait_relay_batches\":"<<t.wait_relay_batches<<',';
  const auto fast_wait=fast_work_wait_flags();
  out<<"\"fast_work_wait_flags\":"<<fast_wait<<',';
#ifdef HANDOFF_HIP
  const auto private_counts=private_completion_counts();
  out<<"\"private_completion_tracked\":"<<private_counts.tracked
     <<",\"private_completion_bypassed\":"<<private_counts.bypassed
     <<",\"private_completion_failed\":"<<private_counts.failed<<',';
#endif
#ifdef HANDOFF_PRODUCTION
  out<<"\"diagnostic_counters_enabled\":false,\"actually_queried\":"<<t.actual_native_queries<<"}\n";
#else
  auto api=[&](const char* n, const Tracker::ApiCounts& a) {
    out<<'\"'<<n<<"\":{\"valid\":"<<a.valid<<",\"empty\":"<<a.empty<<",\"failed\":"<<a.failed
       <<",\"last_error\":"<<a.last_error<<"},";
  };
  api("stream_context",t.stream_context); api("stream_device",t.stream_device);
  api("current_context",t.current_context); api("current_device",t.current_device);
  out<<"\"first_cold_entry_ordinals\":[";
  for (size_t i=0;i<std::min<uint64_t>(t.cold_count.load(),t.cold_ordinals.size());++i)
    out<<(i?",":"")<<t.cold_ordinals[i];
  out<<"],\"last_cold_entry_ordinal\":"<<t.last_cold_ordinal<<',';
  out<<"\"ordinary_shadow_recorded\":"<<t.ordinary_shadow_recorded
     <<",\"mixed_shadow_recorded\":"<<t.mixed_shadow_recorded<<',';
  out<<"\"event_creates\":"<<t.event_creates<<",\"stream_creates\":"<<t.stream_creates
     <<",\"context_reads\":"<<t.context_reads<<",\"device_reads\":"<<t.device_reads
     <<",\"enters\":"<<t.enters<<",\"actually_queried\":"<<t.actual_native_queries
     <<",\"event_live_evictions\":"<<t.event_live_evictions<<",\"stream_live_evictions\":"<<t.stream_live_evictions
     <<",\"event_capacity_rejections\":"<<t.event_capacity_rejections
     <<",\"stream_capacity_rejections\":"<<t.stream_capacity_rejections
     <<",\"enter_outcome\":{";
  for (size_t i=0;i<t.reasons.size();++i)
    out<<(i?",":"")<<'\"'<<why_names[i]<<"\":"<<t.reasons[i];
  out<<"}}\n";
#endif
  return out.str();
}
static void reply(int fd) {
  char buf[192];
  size_t used=0;
  while (used+1<sizeof(buf)) {
    ssize_t n=recv(fd,buf+used,sizeof(buf)-1-used,0);
    if (n<=0) return;
    used+=n;
    if (memchr(buf,'\n',used)) break;
  }
  buf[used]=0;
  std::istringstream request(buf);
  std::string verb,extra;
  request>>verb;
  std::ostringstream out;
  auto& t=tracker();
  if (verb=="DETAILS" && !(request>>extra)) out<<details();
  else if (verb=="STATS" && !(request>>extra)) {
    out<<"STATS "<<t.records<<' '<<t.waits<<' '<<t.enters<<' '<<t.bound<<' '<<t.queries<<' '<<t.native_queries<<'\n';
  } else if (verb=="FINISHED") {
    // Compatibility for a private node collector receiving an actual native
    // completion record from a backend built before the weak completion hook.
    uint64_t comm,op;
    if (!(request>>std::hex>>comm>>std::dec>>op) || (request>>extra)) return;
    t.complete(comm,op);
    out<<"OK\n";
  } else {
    uint64_t comm,op,expected;
    const bool shadow_only=verb=="QUERY_SHADOW";
    if ((!shadow_only && verb!="QUERY") || !(request>>std::hex>>comm>>std::dec>>op>>expected) || (request>>extra)) return;
    auto r=t.query(comm,op,expected,probe,shadow_only);
    out<<"STATE "<<label(r.state)<<' '<<r.generation<<'\n';
  }
  auto s=out.str(); (void)send(fd,s.data(),s.size(),MSG_NOSIGNAL);
}
static void final_stats() {
  const char* dir=getenv("CCLD_HANDOFF_STATS_DIR");
  const char* rank=getenv("RANK");
  if (!dir || !*dir || !rank || !*rank || strspn(rank,"0123456789")!=strlen(rank)) return;
  auto& t=tracker();
  const auto path=std::string(dir)+"/rank-"+rank+"-"+std::to_string(getpid())+".stats";
  std::ofstream out(path+".tmp");
  out<<"STATS "<<t.records<<' '<<t.waits<<' '<<t.enters<<' '<<t.bound<<' '<<t.queries<<' '<<t.native_queries<<'\n';
  out.close();
  if (out) rename((path+".tmp").c_str(),path.c_str());
  std::ofstream extra(path+".details.tmp");
  extra<<details(); extra.close();
  if (extra) rename((path+".details.tmp").c_str(),(path+".details.json").c_str());
}
class Service {
  std::string dir,filename;
  int listener{-1};
  std::mutex registry;
  std::set<std::pair<uint64_t,int>> registered;
public:
  Service() {
    std::atexit(final_stats);
    const char* p=getenv("CCLD_HANDOFF_DIR");
    if (!p || !*p) return;
    dir=p;
    filename="rank-process-"+std::to_string(getpid())+".sock";
    const auto path=dir+"/"+filename;
    sockaddr_un addr{};
    if (path.size()>=sizeof(addr.sun_path)) { fprintf(stderr,"CCL-D passive socket path too long\n"); return; }
    addr.sun_family=AF_UNIX;
    memcpy(addr.sun_path,path.c_str(),path.size()+1);
    listener=socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0);
    if (listener<0 || bind(listener,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)) ||
        chmod(path.c_str(),0600) || listen(listener,16)) {
      perror("CCL-D passive listener"); if (listener>=0) close(listener); listener=-1; return;
    }
    std::thread([this] {
      for (;;) {
        int fd=accept4(listener,nullptr,nullptr,SOCK_CLOEXEC);
        if (fd<0) { if (errno==EINTR) continue; return; }
        timeval limit{0,250000};
        setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&limit,sizeof(limit));
        reply(fd); close(fd);
      }
    }).detach();
  }
  void publish(uint64_t c,int member) {
    if (listener<0) return;
    // Rank labels usually alternate among a small set of process groups.
    using Key=std::pair<uint64_t,int>;
    static thread_local std::array<Key,8> recently{};
    static thread_local std::array<bool,8> valid{};
    auto slot=hash(c ^ hash(static_cast<uint32_t>(member)))%recently.size();
    Key key{c,member};
    if (valid[slot] && recently[slot]==key) return;
    std::lock_guard<std::mutex> g(registry);
    if (registered.insert(key).second) {
      char alias[96];
      snprintf(alias,sizeof(alias),"/%016llx-%d.sock",static_cast<unsigned long long>(c),member);
      if (symlink(filename.c_str(),(dir+alias).c_str())) perror("CCL-D passive register (use a fresh local directory)");
    }
    recently[slot]=key; valid[slot]=true;
  }
};
void publish_endpoint(uint64_t c,int member) {
  static auto* service=new Service;
  service->publish(c,member);
}
}
#ifdef HANDOFF_HIP
namespace handoff {
void collect_pp_device_barrier(OpKey, int);
void retire_pp_event(OpKey);
}
#endif
extern "C" void ccldPassiveEnter(uint64_t c,uint64_t op,int rank,int device,uintptr_t stream,int valid) {
#ifdef HANDOFF_HIP
  if (valid) handoff::collect_pp_device_barrier({c,op,rank}, device);
#endif
  handoff::tracker().enter(c,op,rank,device,stream,valid!=0,handoff::submission_id());
  handoff::native_seen=true;
  if (handoff::submission_depth && valid) {
    if (handoff::submitted) handoff::ambiguous_submission=true;
    else handoff::submitted={c,op,rank};
  }
  if (valid) handoff::publish_endpoint(c,rank);
}
extern "C" void ccldPassivePpEndpoint(uint64_t c,uint64_t op,int rank,int device,uintptr_t stream,
                                       int receive) {
  if (!handoff::submission_depth) return;
  if (!receive && handoff::pp_receives) return;
  auto& count=receive ? handoff::pp_receives : handoff::pp_sends;
  const bool unknown_prior=handoff::submitted && !handoff::pp_sends && !handoff::pp_receives;
  const bool unique=++count==1 && !unknown_prior && (!handoff::ambiguous_submission ||
      (receive && handoff::pp_sends>1 && handoff::pp_receives==1));
  handoff::tracker().enter(c,op,rank,device,stream,unique,handoff::submission_id());
  handoff::native_seen=true;
  // In a Send+Recv group the received activation is the explicit data source.
  // Stages with multiple receives keep endpoint telemetry and omit the Work key.
  handoff::ambiguous_submission=!unique;
  handoff::submitted=unique ? handoff::OpKey{c,op,rank} : handoff::OpKey{};
  if (unique) handoff::publish_endpoint(c,rank);
}

extern "C" void ccldPassiveDiscard(uint64_t c,uint64_t op) {
#ifdef HANDOFF_HIP
  if (handoff::pp_sequence(op)) handoff::retire_pp_event({c,op,0});
#endif
  handoff::tracker().discard(c,op);
}
extern "C" void ccldPassiveComplete(uint64_t c,uint64_t op) {
#ifdef HANDOFF_HIP
  if (handoff::pp_sequence(op)) handoff::retire_pp_event({c,op,0});
#endif
  handoff::tracker().complete(c,op);
}
extern "C" void ccldPassiveBeginSubmission() {
  handoff::begin_submission(handoff::ShadowScope::legacy);
}
extern "C" uint64_t ccldPassiveBeginSubmissionWithShadow(int arm_shadow) {
  return handoff::begin_submission(arm_shadow ? handoff::ShadowScope::armed : handoff::ShadowScope::capture_only);
}
extern "C" int ccldPassiveEndSubmission(handoff::OpKey* key) {
  if (!handoff::submission_depth) return 0;
  if (handoff::capture_only_depth==handoff::submission_depth) handoff::capture_only_depth=0;
  if (--handoff::submission_depth || !key ||
      handoff::ambiguous_submission || !handoff::submitted) return 0;
  *key=handoff::submitted;
  return 1;
}
extern "C" void ccldPassiveHostSynchronized(uint64_t comm,uint64_t op,int rank,uint64_t started) {
  handoff::tracker().host_synchronized({comm,op,rank},started);
}
extern "C" size_t ccldPassiveDrainWaitEdges(handoff::WaitEdge* output,size_t capacity) {
  return handoff::tracker().drain(output,capacity);
}
extern "C" size_t ccldPassiveWaitEdges(handoff::WaitEdge* output,size_t capacity) {
  return handoff::tracker().wait_for_edges(output,capacity);
}
extern "C" void ccldPassiveCloseWaitRelay() { handoff::tracker().close_edge_relay(); }
