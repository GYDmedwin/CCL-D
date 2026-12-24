// Exact fast path for the existing little-endian CcldLogEvent (A2A1).
// No unaligned typed loads, casts to wire structs, or extrapolation from sums.
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cstddef>

namespace {
constexpr size_t record = 2088, payload = 296, channel = 56, limit = 112;
using u64 = uint64_t;
using u32 = uint32_t;
inline u32 word(const char* p) { u32 v; std::memcpy(&v, p, 4); return v; }
inline u64 wide(const char* p) { u64 v; std::memcpy(&v, p, 8); return v; }

// Return zero for ANY unsupported or suspect record. The ordinary strict
// decoder owns the error contract, including loss records and snapshots.
static unsigned eligible(const char* p, u64& active) {
  active=0;
  bool queued=true;
  if (word(p+8)!=15 || word(p)!=0x444c4343 || word(p+4)!=1 ||
      word(p+12)!=0x31413241 || word(p+100)) return 0;
  const u32 r=word(p+72), n=word(p+76), base=word(p+80), size=word(p+84);
  const u32 phase=word(p+88), mode=word(p+96);
  const u64 seq=wide(p+24), start=wide(p+40), now=wide(p+32), mask=wide(p+56);
  if (n<2 || n>limit || r>=n || (mode!=1 && mode!=2) ||
      !seq || seq>>63 || !start || now<start || base>=n) return 0;
  if (phase==1) {
    const u64 prev=wide(p+48);
    if (base || size!=n || mask || now!=start || (prev && prev+1!=seq)) return 0;
    for(unsigned j=0;j<2*n;++j)
      if (wide(p+payload+8*j)==UINT64_MAX) return 0;
    return 1;
  }
  if ((phase!=5 && phase!=6) || base%32 || !mask || size!=std::min(32u,n-base) ||
      (size<32 && mask>>(2*size)) ||
      (r>=base && r<base+size && ((mask>>(2*(r-base)))&3))) return 0;
  for(unsigned i=0;i<size;++i) {
    const char* q=p+payload+i*channel;
    const u32 state=word(q), parts=word(q+4);
    if ((state|parts)>>16) return 0;
    for(unsigned d=0;d<2;++d) {
      const unsigned stage=(state>>(8*d))&255, count=(parts>>(8*d))&255;
      const u64 bytes=wide(q+8+8*d), wait=wide(q+24+8*d), local=wide(q+40+8*d);
      if ((mask>>(2*i+d))&1) {
        if (stage>2 || (phase==6 && stage!=2) || !count || (wait|local)>>63 ||
            (!stage && (bytes || wait || local))) return 0;
        if (stage) queued=false;
        if (stage==1) active|=u64(1)<<(2*i+d);
      } else if (stage || count || bytes || wait || local) return 0;
    }
  }
  // Class 7 is an entirely queued snapshot. A mixed snapshot
  // still supplies exactly the running endpoints via its active bitmap.
  return phase==6 ? 6 : queued ? 7 : 5;
}
}
extern "C" unsigned ccld_exchange_abi_v1() { return record; }
extern "C" void ccld_exchange_scan_v2(const char* p, size_t bytes, unsigned char* flags, u64* active) {
  for(size_t i=0;i<bytes/record;++i) flags[i]=eligible(p+i*record,active[i]);
}
// Full directed equality (including self). Fall back to the reference
// classifier on the very first discrepancy, before waiting for completions.
extern "C" int ccld_exchange_declared(const char* rows, size_t bytes, unsigned n) {
  if(n<2 || n>limit || bytes!=record*n) return 0;
  bool nonzero=false;
  for(unsigned r=0;r<n;++r) for(unsigned j=0;j<n;++j) {
    const auto tx=wide(rows+r*record+payload+j*16);
    if (tx!=wide(rows+j*record+payload+r*16+8)) return 0;
    nonzero|=tx!=0;
  }
  return nonzero?1:2;
}
// Called only after exact, duplicate-free mask union in the operation book.
// The original bytes remain available for a directional query or fallback.
extern "C" int ccld_exchange_seal(const char* rows, size_t bytes, unsigned n,
                                  const char* p, size_t length, u64* tails) {
  if(n<2 || n>limit || bytes!=record*n || length%record) return 0;
  u64 tx=0,rx=0,credit=0;
  for(size_t at=0;at<length;at+=record) {
    const char* e=p+at;
    const unsigned r=word(e+72), base=word(e+80), count=word(e+84);
    if(r>=n || base>=n || count>32 || count>n-base) return 0;
    u64 bits=wide(e+56);
    const char* declared=rows+r*record+payload+16*base;
    for(unsigned j=0;j<count;++j,bits>>=2) {
      const char* row=e+payload+j*channel;
      if(bits&1) {
        if (wide(row+8)!=wide(declared+16*j)) return 0;
        tx=std::max(tx,wide(row+40));
        credit=std::max(credit,wide(row+24));
      }
      if(bits&2) {
        if (wide(row+16)!=wide(declared+16*j+8)) return 0;
        rx=std::max(rx,wide(row+32));
      }
    }
  }
  tails[0]=tx; tails[1]=rx; tails[2]=credit;
  return 1;
}

// Native ingest cursor. Python retains FIFO ownership, capacity and every
// decision. Stop before an unrecognised record or a change of identity, and
// after each seal or pressure crossing. No reordering across a cut.
#include <vector>
#include <array>
#include <new>
namespace {
struct RankInfo { u64 rank,start,end,prev,active,queued; };
struct Period { u64 rank,lane,done,first,last,w0,w1; };
struct Slot {
  u64 comm, seq, cells=0, seen=0, span=0, tails[3]={};
  unsigned n,mode,declared=0,directions=0;
  std::vector<int> order, index;
  std::vector<u64> masks;
  std::vector<RankInfo> ranks;
  std::vector<Period> periods;
  // Allocated only for a transient snapshot with a completed receive.
  // Do not retain whole snapshots or extend the wire/Period layout.
  std::vector<u64> received;
  using Block=std::array<char,record>;
  std::vector<Block> tx, end;
  std::vector<unsigned> fifo;
  Slot(u64 c,u64 s,unsigned world,unsigned m):
    comm(c),seq(s),n(world),mode(m),order(n,-1),masks(n*((n+31)/32)) {
    ranks.reserve(n);
  }
  void running(unsigned r,unsigned lane,u64 done,u64 t,u64 w) {
    if(index.empty()) index.resize(2*n*n,-1);
    int& id=index[2*r*n+lane];
    if(id<0) {
      id=int(periods.size()); ++cells;
      periods.push_back({r,lane,done,t,t,w,w});
    } else {
      Period& v=periods[id];
      if(done>v.done) v={r,lane,done,t,t,w,w};
      else if(done==v.done) {
        if(t<v.first) {v.first=t;v.w0=w;}
        if(t>v.last) {v.last=t;v.w1=w;}
        span=std::max(span,v.last-v.first);
      }
    }
  }
  // 0 = continue, 1 = seal, 2 = scalar retry (not consumed),
  // 3 = expand including this record.
  unsigned push(const char* p,unsigned kind,u64 active) {
    unsigned r=word(p+72), base=word(p+80);
    u64 t=wide(p+32), start=wide(p+40), mask=wide(p+56);
    if(n!=word(p+76)||mode!=word(p+96)) return 2;
    if(order[r]<0) {
      order[r]=int(ranks.size());
      ranks.push_back({r,start,0,0,0,0});
    }
    auto& a=ranks[order[r]];
    if(a.start!=start) return 2;
    if(kind==1) {
      if(tx.empty()) tx.resize(n);
      if(tx[r][0]) return 2; // eligible records always start with nonzero magic
      std::memcpy(tx[r].data(),p,record);
      fifo.push_back(r);
      a.prev=wide(p+48);
      cells+=n;
      if(++declared==n) {
        int status=ccld_exchange_declared(tx[0].data(),record*n,n);
        if(!status || (status==2 && mode==1)) return 3;
      }
    } else if(kind==6) {
      auto& prior=masks[r*((n+31)/32)+base/32];
      if(prior&mask) return 2;
      if(end.empty()) end.reserve(masks.size());
      fifo.push_back(n+unsigned(end.size()));
      end.emplace_back();
      std::memcpy(end.back().data(),p,record);
      unsigned bits=__builtin_popcountll(mask);
      directions+=bits; cells+=bits+(!prior); prior|=mask;
      a.end=std::max(a.end,t);
    } else {
      if(kind==7) a.queued=std::max(a.queued,t);
      if(kind==5) {
        const unsigned stride=(n+63)/64;
        for(u64 rx=mask & 0xaaaaaaaaaaaaaaaaULL;rx;rx&=rx-1) {
          const unsigned j=__builtin_ctzll(rx)/2;
          const char* entry=p+payload+j*channel;
          if(((word(entry)>>8)&255)!=2 || !wide(entry+16)) continue;
          if(received.empty()) received.resize(n*stride);
          received[r*stride+(base+j)/64] |= u64(1)<<((base+j)%64);
        }
      }
      if(active) a.active=std::max(a.active,t);
      for(;active;active&=active-1) {
        unsigned i=__builtin_ctzll(active);
        const char* q=p+payload+(i/2)*channel+8*(i%2);
        running(r,2*base+i,wide(q+8),t,wide(q+24));
      }
      return 0;
    }
    if(declared==n && directions==2*n*(n-1)) {
      if(!ccld_exchange_seal(tx[0].data(),record*n,n,end[0].data(),record*end.size(),tails)) return 3;
      for(const auto& v:periods)
        if(v.done>wide(tx[v.rank].data()+payload+8*v.lane)) return 3;
      return 1;
    }
    return 0;
  }
};
static_assert(sizeof(Slot::Block)==record && sizeof(RankInfo)==48 && sizeof(Period)==56,"wire");
}
extern "C" void* ccld_slot_new(u64 c,u64 s,unsigned n,unsigned mode) {
  if(n<2 || n>limit || (mode!=1 && mode!=2)) return nullptr;
  try {return new Slot(c,s,n,mode);} catch(...) {return nullptr;}
}
extern "C" void ccld_slot_delete(void* h) {delete static_cast<Slot*>(h);}
extern "C" const void* ccld_slot_rx_v1(void* h) {
  const auto& rx=static_cast<Slot*>(h)->received;
  return rx.empty() ? nullptr : rx.data();
}
extern "C" void ccld_slot_read(void* h, u64* meta, const void** ptr) {
  Slot& x=*static_cast<Slot*>(h);
  meta[0]=x.cells;meta[1]=x.span;meta[2]=x.ranks.size();meta[3]=x.periods.size();
  meta[4]=x.fifo.size();meta[5]=x.end.size();
  std::memcpy(meta+6,x.tails,sizeof(x.tails));
  ptr[0]=x.ranks.data();ptr[1]=x.periods.data();ptr[2]=x.fifo.data();
  ptr[3]=x.tx.data();ptr[4]=x.end.data();
}
// Result: cursor after accepted prefix, cell delta, boundary reason, slot.
// Pointers are borrowed only during this call, backed by live Python owners.
extern "C" int ccld_ingest_v3(const char* p,size_t bytes,size_t first,void* const* slots,
                              u64 room,u64* result) {
  if(bytes%record || first>bytes/record) return -1;
  size_t i=first;u64 delta=0;unsigned action=0,k=0;
  try {
    while(i<bytes/record) {
      const char* e=p+i*record;
      u64 active;
      unsigned kind=eligible(e,active);
      if(!kind) {action=4;break;}
      u64 seq=wide(e+24);
      k=unsigned(seq&255);
      auto* x=static_cast<Slot*>(slots[k]);
      if(!x || x->comm!=wide(e+16) || x->seq!=seq) {action=5;break;}
      u64 old=x->cells;
      action=x->push(e,kind,active);
      if(action==2) break;
      delta+=x->cells-old;
      ++i;
      if(action || delta>room) break;
    }
  } catch(...) {return -1;}
  result[0]=i;result[1]=delta;result[2]=action;result[3]=k;
  return 0;
}

// Read only after the directed seal. For a given receiver and part count,
// retain the largest positive transfer and the worst data wait across *all*
// positive transfers. These maxima need not come from the same lane.
extern "C" size_t ccld_receiver_controls_v1(void* h, void* output, size_t capacity) {
  struct Sample { u32 rank, parts; u64 bytes, wait; };
  static_assert(sizeof(Sample) == 24, "receiver sample ABI");
  const auto& slot = *static_cast<Slot*>(h);
  uint16_t ids[limit][256] = {};
  auto* dst = static_cast<char*>(output);
  size_t used = 0;
  for (const auto& block : slot.end) {
    const char* raw = block.data();
    const unsigned r = word(raw+72), count = word(raw+84);
    u64 mask = wide(raw+56);
    for (unsigned j=0; j<count; ++j, mask>>=2) {
      if (!(mask&2)) continue;
      const char* lane = raw+payload+j*channel;
      const u64 size = wide(lane+16);
      if (!size) continue;
      const unsigned parts = (word(lane+4)>>8)&255;
      uint16_t& id = ids[r][parts];
      Sample v{r,parts,size,wide(lane+32)};
      if (!id) {
        if (used+sizeof(v)>capacity) return SIZE_MAX;
        id = uint16_t(1+used/sizeof(v));
        used += sizeof(v);
      } else {
        Sample old;
        std::memcpy(&old,dst+(id-1)*sizeof(v),sizeof(v));
        v.bytes = std::max(old.bytes,v.bytes);
        v.wait = std::max(old.wait,v.wait);
      }
      std::memcpy(dst+(id-1)*sizeof(v),&v,sizeof(v));
    }
  }
  return used;
}
