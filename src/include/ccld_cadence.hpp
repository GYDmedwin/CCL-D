#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// One private, immutable-length file per node and step. Single writer.
// key is published once, the complete renewable lease fits in one word.
namespace ccld19 {
constexpr unsigned entries=256;
struct alignas(16) Entry {uint64_t key,lease;};
static_assert(sizeof(Entry)*entries==4096,"page layout");
static_assert(__atomic_always_lock_free(8,0),"64-bit atomics required");
static inline uint64_t get(const uint64_t* p){return __atomic_load_n(p,__ATOMIC_ACQUIRE);}
static inline bool publish(Entry* page,unsigned index,uint64_t key,unsigned ms,uint64_t timeMs) {
  if (!page || index>=entries || !key || !timeMs || timeMs>=(1ull<<56) || ms<1 || ms>64) return false;
  Entry* e=page+index;
  const auto old=get(&e->key);
  if(old && old!=key)return false;
  __atomic_store_n(&e->lease,(timeMs<<8)|ms,__ATOMIC_RELEASE);
  if(!old)__atomic_store_n(&e->key,key,__ATOMIC_RELEASE);
  return true;
}
struct Cadence {
  const Entry* page=nullptr;
  uint64_t hash=0,next=0;
  unsigned idx=entries,current=0,fallback=0,nranks=0;
  unsigned changes=0,acks=0,expired=0;
  unsigned samples[5]={};
  bool diagnostics=false;
  void attach(uint64_t key,unsigned world,unsigned safe) {
    const char* path=std::getenv("CCLD_CADENCE_PAGE");
    if (!path || !*path || !key || world<3) return;
    const int fd=::open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if(fd<0)return;
    struct stat st{};
    if(!::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
       !(st.st_mode&0077) && st.st_size==4096){
       auto* m=mmap(nullptr,4096,PROT_READ,MAP_SHARED,fd,0);
       if(m!=MAP_FAILED)page=static_cast<const Entry*>(m);
    }
    close(fd);
    if(!page)return;
    nranks=world;hash=key;
    current=fallback=safe;
    diagnostics=std::getenv("CCLD_CADENCE_RECEIPT")!=nullptr;
  }
  // Only the process probe thread reads leases, never the submitting thread.
  void refresh(uint64_t now) {
    if(!page || now<next)return;
    next=now+1000000;
    if(idx==entries){
       for(unsigned i=0;i<entries;++i) {
         auto k=get(&page[i].key);
         if(!k)break;
         if(k==hash){idx=i;break;}
       }
       if(idx==entries){next=now+4000000;return;}
    }
    auto w=get(&page[idx].lease);
    auto then=w>>8;unsigned ms=w&255;
    uint64_t t=now/1000000;
    if(!then || then>t+1 || (then<=t && t-then>250) || !ms || ms>64 || get(&page[idx].key)!=hash){
       ms=fallback; ++expired;
    }else ++acks;
    if(ms!=current){current=ms;++changes;}
  }
  uint64_t interval(uint64_t fixedNs)const{return page?uint64_t(current)*1000000:fixedNs;}
  void snapshot(){if(diagnostics)++samples[current==4?0:current==8?1:current==16?2:current==32?3:4];}
  ~Cadence(){
    if(!page)return;
    if(diagnostics)std::fprintf(stderr,"CADENCE19 %016llx %u %u %u %u %u %u %u %u %u\n",
      (unsigned long long)hash,nranks,changes,acks,expired,samples[0],samples[1],samples[2],samples[3],samples[4]);
    munmap((void*)page,4096);
  }
};
}
