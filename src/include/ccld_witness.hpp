#pragma once
#include <memory>
#include <cstdlib>
#include <new>
#include <algorithm>
#include <cstdio>
#include <cstdint>

// Probe thread only. These thresholds affect acquisition, never classification.
namespace ccld21 {
constexpr uint64_t ms=1000000;
enum Reason : unsigned { quiet=0, long_active, anchor, progress, renewed, background, flush, reasons };
struct ClassKey {
  uint64_t bytes=0;
  unsigned op=0,proto=0,depth=0;
  bool operator==(const ClassKey& k) const {
    return bytes==k.bytes && op==k.op && proto==k.proto && depth==k.depth;
  }
};
struct Profile {
  ClassKey key;
  uint64_t touched=0, samples=0, durations[32]={}, gaps[32]={};
  uint64_t duration=0, silence=0, uses=0, escalated=0;
};
struct Watch {
  ClassKey key;
  uint64_t lastMove=0, gate=0, longest=0, overdue=0;
  unsigned seeds=0;
  unsigned sent=0;
  bool moved=false;
};
struct Policy {
  uint64_t hash=0, base=0, fresh=0, typical=0;
  // The probe owns this bounded cache. A slot never retains a pointer.
  // Inline cold store; expand only when the current working set actually recurs.
  Profile baseRows[8];
  std::unique_ptr<Profile[]> pages;
  unsigned capacity=8,peak=8,expansions=0,shrinks=0;
  static unsigned bound(){
    static unsigned cap=[](){
      auto v=std::getenv("CCLD_CLASS_LIMIT");
      if(!v)return 32u;
      char* e=nullptr;unsigned long x=std::strtoul(v,&e,10);
      return e && !*e && x>=8 && x<=128?unsigned(x):32u;
    }();
    return cap;
  }
  Profile* rows(){return pages ? pages.get() : baseRows;}
  bool resize(unsigned target){
    std::unique_ptr<Profile[]> buf(target>8?new(std::nothrow) Profile[target]:nullptr);
    if(target>8 && !buf)return false;
    Profile* dst=buf?buf.get():baseRows;
    Profile* src=rows();
    unsigned j=0;
    for(unsigned i=0;i<capacity;++i)if(src[i].touched &&
       (target>=capacity || updates-src[i].touched<=256)){
        if(j==target)return false;
        dst[j++]=src[i];
    }
    while(j<target)dst[j++]=Profile{};
    if(target>capacity)++expansions;else ++shrinks;
    pages=std::move(buf);capacity=target;peak=std::max(peak,capacity);
    return true;
  }
  uint64_t updates=0, evictions=0, classified=0, fallback=0, seeds=0;
  bool remote=false;
  Profile* lookup(const ClassKey& key) {
    auto a=rows();
    for(unsigned i=0;i<capacity;++i) if(a[i].touched && a[i].key==key)return &a[i];
    return nullptr;
  }
  void observe(const Watch& x,uint64_t duration,uint64_t gap) {
    if(capacity>8 && !(updates%256) && updates>=512) {
      unsigned recent=0;
      for(unsigned i=0;i<capacity;++i)if(rows()[i].touched && updates-rows()[i].touched<=256) ++recent;
      if(recent*4<=capacity)resize(std::max(8u,capacity/2));
    }
    auto* p=lookup(x.key);
    if(!p){
      p=rows();
      for(unsigned i=1;i<capacity;++i)if(rows()[i].touched<p->touched)p=&rows()[i];
      if(p->touched && updates-p->touched<256 && capacity<bound()){
        const unsigned old=capacity;
        if(resize(std::min(bound(),2*old))) p=rows()+old;
      }
      if(p->touched)++evictions;
      *p=Profile{};
      p->key=x.key;
    }
    p->touched=++updates;
    auto i=p->samples++%32;
    p->durations[i]=duration;
    p->gaps[i]=gap;
    if(p->samples>=8){
      auto count=unsigned(std::min<uint64_t>(32,p->samples));
      p->duration=upper(p->durations,count);
      p->silence=upper(p->gaps,count);
    }
  }
  uint64_t limit=0, longestTypical=0;
  uint64_t hist[32]={}, silence[32]={};
  unsigned n=0, pos=0;
  uint64_t emitted[reasons]={}, started=0, closed=0, opened=0, maxFirst=0;
  void init(uint64_t key,uint64_t interval,uint64_t freshness,bool multi,uint64_t deadline){
    hash=key; base=interval*ms; fresh=freshness*ms; remote=multi;
    limit=remote ? deadline*ms/2 : fresh/8;
  }
  static uint64_t upper(const uint64_t* data,unsigned size){
    uint64_t tmp[32];
    std::copy(data,data+size,tmp);
    std::nth_element(tmp,tmp+3*size/4,tmp+size);
    return tmp[3*size/4];
  }
  void learn(const Watch& x,uint64_t start,uint64_t end){
    if(!fresh || end<=start)return;
    ++closed;
    const auto last=x.lastMove?x.lastMove:start;
    const auto gap=end>=last?end-last:0;
    const unsigned index=pos++%32;
    hist[index]=std::min(end-start,limit);
    if(remote)silence[index]=std::min(std::max(gap,x.longest),limit);
    if(remote)observe(x,hist[index],silence[index]);
    if(n<32)++n;
    if(n>=8 && (pos%8)==0){
      typical=upper(hist,n);
      if(remote)longestTypical=upper(silence,n);
    }
  }
  uint64_t envelope(uint64_t recent,uint64_t floor)const{
    return std::min(limit, std::max(floor,recent+recent/2));
  }
  bool take(Reason why,Watch& x,uint64_t age){
    ++emitted[why];
    if(why!=background && why!=flush){
      if(!x.sent && remote){
        if(auto* p=lookup(x.key))++p->escalated;
      }
      if(!x.sent){++opened; maxFirst=std::max(maxFirst,age);}
      if(x.sent<3)++x.sent;
      x.moved=false;
    }
    return true;
  }
  bool due(Watch& x,uint64_t now,uint64_t start,uint64_t last,
           bool changed,uint64_t cost,bool finishing){
    if(finishing)return take(flush,x,0);
    if(now<start || now<last || !fresh)return false;
    const auto age=now-start, delta=now-last;
    if(!x.gate){
      ++started;
      x.lastMove=start;
      // Freeze the budget for this slot. A later completion cannot change it.
      if(remote){
        auto* p=lookup(x.key);
        const bool mature=p && p->samples>=8;
        if(mature){++classified;++p->uses;}else ++fallback;
        x.gate=envelope(mature?p->silence:longestTypical,fresh/4);
        x.overdue=envelope(mature?p->duration:typical,fresh/2);
      }else{
        x.gate=std::min(fresh/8,std::max(cost,2*typical));
        x.overdue=fresh/3;
      }
    }
    if(remote && now>=x.lastMove)x.longest=std::max(x.longest,now-x.lastMove);
    if(changed){
      x.lastMove=now;
      x.moved=true;
    }
    if(!x.sent){
      if(now>=x.lastMove && now-x.lastMove>=x.gate)return take(quiet,x,age);
      if(age>=x.overdue)return take(long_active,x,age);
      // Two bounded seeds preserve early directional subtraction and late
      // admission evidence. No streaming snapshots on healthy long buckets.
      if(remote && x.seeds<2 && age>=fresh/8 && delta>=cost){
        ++x.seeds; ++seeds;
        ++emitted[anchor];
        return true;
      }
      if(base && delta>=base)return take(background,x,age);
      return false;
    }
    // Only an open incident earns two extra anchors. Progress renews its
    // evidence. Idle evidence is renewed at half-life, never per poll.
    if(delta<cost)return false;
    if(x.moved && (!remote || x.sent<3 || now-x.lastMove>=x.gate || delta>=fresh/2))
      return take(progress,x,age);
    if(x.sent<3)return take(anchor,x,age);
    if(delta>=fresh/2)return take(renewed,x,age);
    return false;
  }
  ~Policy(){
    if(!fresh || !hash)return;
    if(remote && closed){
      using U=unsigned long long;
      std::fprintf(stderr,"CLASS23 %016llx %llu %llu %llu %llu %llu\n",
          U(hash),U(classified),U(fallback),U(evictions),U(seeds),U(updates));
      std::fprintf(stderr,"CACHE26 %016llx %u %u %u %u\n",U(hash),capacity,peak,expansions,shrinks);
      for(unsigned i=0;i<capacity;++i){const auto& p=rows()[i];if(p.touched)
        std::fprintf(stderr,"PROFILE23 %016llx %llu %u %u %u %llu %llu %llu %llu %llu %llu %llu\n",
          U(hash),U(p.key.bytes),p.key.op,p.key.proto,p.key.depth,U(p.samples),U(p.uses),U(p.escalated),
          U(p.duration),U(p.silence),U(envelope(p.duration,fresh/2)),U(envelope(p.silence,fresh/4)));
    }}
    std::fprintf(stderr,"WITNESS21 %016llx %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
      (unsigned long long)hash,(unsigned long long)base,(unsigned long long)fresh,
      (unsigned long long)started,(unsigned long long)closed,(unsigned long long)opened,
      (unsigned long long)maxFirst,(unsigned long long)emitted[quiet],
      (unsigned long long)emitted[long_active],(unsigned long long)emitted[anchor],
      (unsigned long long)emitted[progress],(unsigned long long)emitted[renewed],
      (unsigned long long)emitted[background],(unsigned long long)emitted[flush]);
  }
};
}
