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
