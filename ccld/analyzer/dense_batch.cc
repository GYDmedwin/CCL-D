// Fixed-width, in-process representation. No changes to the CCL-D wire ABI.
#include <algorithm>
#include <tuple>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <type_traits>
#include <stdexcept>

using U = uint64_t;
using I = uint32_t;
constexpr U hi = U(1) << 63;
struct Row { U c,op,n,a,b,t; I rank,world,peer,type; };
static_assert(sizeof(Row)==64);
struct Key {
    U c,n; I r,p; U extra=0;
    bool operator==(const Key& k) const {
        return c==k.c && n==k.n && r==k.r && p==k.p && extra==k.extra;
    }
};
struct Hash {
    size_t operator()(const Key& k) const {
        U seed = k.c * 0x9e3779b97f4a7c15ULL + k.n * 0xbf58476d1ce4e5b9ULL;
        seed ^= U(k.r)*0x94d049bb133111ebULL + k.p;
        return size_t(seed ^ (seed >> 32) ^ (k.extra*0x9e3779b97f4a7c15ULL));
    }
};
struct Pair { Row row[2]{}; U began[2]{}; I seen=0,closed=0; U quiet_after=0; bool notified=false, checked=false, deferred=false; };
struct Wait { U c,n,id,producer,op; I rank,pos; };
struct Delta { U seen=0,matched=0; };
struct Change { Key k; Delta v; };
struct Endpoint { Row row; U opposite; I both,done; U began; };
template<class T> using Index = std::unordered_map<Key,T,Hash>;
struct Ledger {
    Index<Pair> pairs;
    Index<U> latest;
    Index<Wait> waits;
    Index<Delta> phases;
    std::vector<Change> changes, requests;
    Index<Delta> queries;
    std::vector<Endpoint> stale, selected;
    std::vector<Wait> proofs,pulses;
    std::vector<Row> released, ends;
    std::vector<char> snapshot;
    std::unordered_map<U,I> groups,worlds;
    Index<I> needed;
    U counts[6]{}, peak=0, capacity, expired=0;
    Ledger(U cap):capacity(cap) {}
    void ingest(Row x,U now,U owner,U size) {
        if(x.c%size!=owner || x.rank>=x.world || x.type>=6 || !x.op)
            throw std::runtime_error("wrong domain or record");
        auto w = worlds.find(x.c);
        if(w==worlds.end() || w->second!=x.world) throw std::runtime_error("layout mismatch");
        ++counts[x.type];
        if(x.type>=4) {
            if(!(x.b&hi) || !x.n || x.a==x.c) throw std::runtime_error("invalid PP dependency");
            // Wait identity includes consumer, producer, global scope via local rank and wait ID.
            Key k{x.c,x.n,x.rank,0,x.op};
            auto it=waits.find(k);
            if(it!=waits.end() && (it->second.n!=x.op || it->second.producer!=x.a ||
               it->second.op!=x.b || it->second.pos!=x.peer)) {
                if (x.type==5) return;
                throw std::runtime_error("ambiguous wait ID");
            }
            if(x.type==5) {
                if(it!=waits.end()) waits.erase(it);
            } else {
                Wait w{x.c,x.op,x.n,x.a,x.b,x.rank,x.peer};
                waits[k]=w;
                if(needed.count(Key{x.c,x.op,0,0})) pulses.push_back(w);
                if(waits.size()>capacity*8) throw std::runtime_error("wait capacity");
            }
            return;
        }
        if(!(x.op&hi) || !x.n || x.peer==x.rank || x.peer>=x.world)
            throw std::runtime_error("invalid PP endpoint");
        const I side=x.type&1;
        const I src=side?x.peer:x.rank, dst=side?x.rank:x.peer;
        Key k{x.c,x.n,src,dst};
        if(x.type<2) {
            auto& previous=latest[Key{x.c,side,src,dst}];
            if(previous+1!=x.n) throw std::runtime_error("discontinuous PP ordinal");
            previous=x.n;
            auto& p=pairs[k];
            if(pairs.size()>capacity) throw std::runtime_error("open pair capacity");
            auto it=groups.find(x.c);
            if(it==groups.end()) throw std::runtime_error("unregistered PP communicator");
            auto& d=phases[Key{it->second,x.n,src,dst}];
            if(!p.seen) ++d.seen;
            else {
                if(p.row[1-side].a!=x.a || p.row[1-side].b!=x.b)
                    throw std::runtime_error("incompatible PP sizes");
                ++d.matched;
            }
            if(p.notified && p.seen!=3 && !p.closed) released.push_back(p.row[p.seen==2]);
            if(p.deferred) {++expired; p.deferred=false;}
            p.seen|=1u<<side;
            p.began[side]=x.t;
            x.t=now;
            p.row[side]=x;
        } else {
            auto it=pairs.find(k);
            if(it==pairs.end()) throw std::runtime_error("unknown PP completion");
            auto& p=it->second;
            const auto& prior=p.row[side];
            if(prior.op!=x.op || prior.a!=x.a || prior.b!=x.b || p.closed&(1u<<side))
                throw std::runtime_error("conflicting PP completion");
            if(p.notified && p.seen!=3 && !p.closed) released.push_back(p.row[p.seen==2]);
            if(p.deferred) {++expired; p.deferred=false;}
            if(p.notified) ends.push_back(x);
            p.closed|=1u<<side;
            if(p.closed==3) pairs.erase(it);
        }
    }
    void end(U now,U age) {
        for(auto& e:phases) changes.push_back({e.first,e.second});
        peak=std::max<U>(peak,pairs.size());
        queries.clear(); requests.clear();
        for(auto& e:pairs) {
            const auto& k=e.first;
            const auto& p=e.second;
            for(I side=0;side<2;side++) {
                const auto& row=p.row[side];
                if(!row.op || (p.closed&(1u<<side)) || now<row.t || now-row.t<age/2) continue;
                auto it=latest.find(Key{k.c,1-side,k.r,k.p});
                U opposite=it==latest.end()?0:it->second;
                stale.push_back({row,opposite,p.seen==3,p.closed,p.began[side]});
                if(!p.notified && p.seen!=3 && p.closed==0 && now-row.t>=age && opposite+1==row.n) {
                    auto& query=queries[Key{groups.at(k.c),k.n,k.r,k.p}];
                    // Query deltas encode oldest arrival and candidate count.
                    if(!query.seen || row.t<query.seen) query.seen=row.t;
                    ++query.matched;
                }
            }
        }
        for(auto& e:queries) requests.push_back({e.first,e.second});
    }
    template<class T> void save(const T& v) {
        static_assert(std::is_trivially_copyable<T>::value);
        auto a=reinterpret_cast<const char*>(&v);
        snapshot.insert(snapshot.end(),a,a+sizeof(T));
    }
    template<class T> void save_index(const Index<T>& idx) {
        save(U(idx.size()));
        for(auto& e:idx) { save(e.first); save(e.second); }
    }
    template<class T> static T load(const char*& p,size_t& n) {
        if(n<sizeof(T)) throw std::runtime_error("short snapshot");
        T v; memcpy(&v,p,sizeof(T)); n-=sizeof(T); p+=sizeof(T); return v;
    }
    template<class T> void restore(Index<T>& idx,const char*& p,size_t& n) {
        U len=load<U>(p,n);
        while(len--) {
            auto k=load<Key>(p,n);
            idx.emplace(k,load<T>(p,n));
        }
    }
};
extern "C" {
U dense_endpoint_bytes_v2() {return sizeof(Endpoint);}
Ledger* create_ledger(U cap) { try {return new Ledger(cap);} catch(...) {return nullptr;} }
void destroy_ledger(Ledger* l) {delete l;}
int register_domain(Ledger* l,U c,I family,I world) {
    try { l->groups[c]=family;l->worlds[c]=world;return 0; } catch(...) { return -1; }
}
int start_batch(Ledger* l,const U* keys,U n) {
    try {
        l->phases.clear();l->changes.clear();l->stale.clear();l->pulses.clear();l->released.clear();l->ends.clear();l->needed.clear();
        for(U i=0;i<n;i++) l->needed[Key{keys[2*i],keys[2*i+1],0,0}]=1;
        return 0;
    } catch(...) {return -1;}
}
int ingest_block(Ledger* l,const char* data,U n,U now,U id,U size) {
    try {
        for(U i=0;i<n;i++) {
            Row r; memcpy(&r,data+i*sizeof(Row),sizeof(Row));
            l->ingest(r,now,id,size);
        }
        return 0;
    } catch(...) {return -1;}
}
int finish_batch(Ledger* l,U now,U age,const U* keys,U n,U* out) {
    try {
        l->end(now,age);
        l->proofs.clear();
        if(n) {
            for(U i=0;i<n;i++) l->needed[Key{keys[2*i],keys[2*i+1],0,0}]=1;
            for(auto& e:l->waits)
                if(l->needed.count(Key{e.second.c,e.second.n,0,0})) l->proofs.push_back(e.second);
        }
        for(int i=0;i<6;i++) {out[i]=l->counts[i];l->counts[i]=0;}
        out[6]=l->peak;out[7]=l->expired;l->expired=0;
        return 0;
    } catch(...) {return -1;}
}
// A granted PP phase requires exactly its open endpoint(s) and older
// simultaneous work of the absent participant, never all aged PP lanes.
int select_proof(Ledger* l,const char* raw,U n,U now,U age,I fold,U limit,const char* priority,U nhot,U* stats) {
    try {
        Index<I> grants, busy, requested;
        for(U i=0;i<nhot;i++) {
            Key k{};
            memcpy(&k,priority+i*sizeof(Key),sizeof(Key));
            requested[k]=1;
        }
        std::vector<const Endpoint*> pending;
        for(U i=0;i<n;i++) {
            Key key{};
            memcpy(&key,raw+i*sizeof(Key),sizeof(Key));
            grants[key]=1;
        }
        // Conservative veto only. Match the Python _occupied rule: the
        // absent local rank must already have a different live PP peer on
        // this same communicator, for at least half the guard interval.
        // Two distinct peers suffice to test "exists other than this peer".
        struct Peers {
            I first=UINT32_MAX, other=UINT32_MAX;
            void add(I peer) {
                if(first==UINT32_MAX) first=peer;
                else if(first!=peer) other=peer;
            }
            bool different(I peer) const {return first!=peer || other!=UINT32_MAX;}
        };
        Index<Peers> neighbors;
        if(fold) for(auto& e:l->stale) {
            auto& x=e.row;
            neighbors[Key{x.c,0,x.rank,0}].add(x.peer);
        }
        l->selected.clear();
        stats[0]=l->stale.size();
        std::fill(stats+1,stats+8,0);
        for(auto& e:l->stale) {
            const auto& x=e.row;
            if(e.done || e.both || now-x.t<age || x.n!=e.opposite+1) continue;
            const I s=x.type?x.peer:x.rank, d=x.type?x.rank:x.peer;
            if(!grants.count(Key{l->groups.at(x.c),x.n,s,d})) continue;
            if(l->pairs.at(Key{x.c,x.n,s,d}).notified) continue;
            ++stats[1];
            if(fold) {
                auto& quiet=l->pairs.at(Key{x.c,x.n,s,d}).quiet_after;
                auto j=neighbors.find(Key{x.c,0,x.peer,0});
                if(j!=neighbors.end() && j->second.different(x.rank)) {
                    quiet=UINT64_MAX;
                    ++stats[2];
                    continue;
                }
                if(quiet==UINT64_MAX) quiet=now+std::min<U>(75000000,age/5);
                if(now<quiet) {
                    ++stats[3];
                    continue;
                }
            }
            if(limit) {
                auto& pair=l->pairs.at(Key{x.c,x.n,s,d});
                if(requested.count(Key{x.c,x.op,x.rank,0})) {
                    ++stats[5];
                } else if(!pair.checked) {
                    pending.push_back(&e);
                    continue;
                }
                pair.deferred=false;
                pair.checked=true;
            }
            l->selected.push_back(e);
            if(fold) continue;
            busy[Key{x.c,0,x.peer,0}]=1;
        }
        // Budget only NEW unanchored symptoms. Active proof requests and
        // previously expanded candidates bypass it to preserve revisions.
        auto earlier=[](const Endpoint* a,const Endpoint* b) {
            const auto &x=a->row, &y=b->row;
            return std::tie(x.t,x.c,x.op,x.rank,x.peer,x.n) <
                   std::tie(y.t,y.c,y.op,y.rank,y.peer,y.n);
        };
        if(pending.size()>limit)
            std::nth_element(pending.begin(),pending.begin()+limit,pending.end(),earlier);
        for(U i=0;i<pending.size();i++) {
            const auto& x=pending[i]->row;
            const I s=x.type?x.peer:x.rank, d=x.type?x.rank:x.peer;
            auto& pair=l->pairs.at(Key{x.c,x.n,s,d});
            pair.deferred=i>=limit;
            if(pair.deferred) {
                ++stats[6];
                stats[7]=std::max(stats[7],now-x.t-age);
            } else {
                l->selected.push_back(*pending[i]);
                pair.checked=true;
            }
        }
        if(!busy.empty()) for(auto& e:l->stale) {
            if(!busy.count(Key{e.row.c,0,e.row.rank,0})) continue;
            Endpoint context=e;
            context.both=1; // concurrent evidence only
            l->selected.push_back(context);
        }
        stats[4]=l->selected.size();
        return 0;
    } catch(...) {return -1;}
}
// A reported endpoint remains a live concurrent witness until completion.
// Never discard its raw pair or the coordinator's bounded root revision.
int mark_notified(Ledger* l,const char* raw,U n) {
    try {
        for(U i=0;i<n;i++) {
            Key k{};
            memcpy(&k,raw+i*sizeof(Key),sizeof(Key));
            auto& pair=l->pairs.at(k);
            if(pair.seen==3 || pair.closed || pair.notified) return -1;
            pair.notified=true;
        }
        return 0;
    } catch(...) {return -1;}
}
const void* contents(Ledger* l,I which,U* bytes) {
    try {
#define RESULT(v) *bytes=sizeof((v)[0])*(v).size(); return (v).data()
        switch(which) {
            case 0: {RESULT(l->changes);}
            case 1: {RESULT(l->selected);}
            case 2: {RESULT(l->proofs);}
            case 3: {RESULT(l->pulses);}
            case 5: {RESULT(l->requests);}
            case 6: {RESULT(l->released);}
            case 7: {RESULT(l->ends);}
            case 4: {
                l->snapshot.clear();
                l->save_index(l->pairs); l->save_index(l->latest); l->save_index(l->waits);
                RESULT(l->snapshot);
            }
        }
#undef RESULT
    } catch(...) {}
    *bytes=~U(0);return nullptr;
}
int restore_state(Ledger* l,const char* p,size_t n) {
    try {
        l->restore(l->pairs,p,n);l->restore(l->latest,p,n);l->restore(l->waits,p,n);
        return n==0?0:-1;
    } catch(...) {return -1;}
}
// Split v1 PP and PP wait records into compact local messages. Every other
// record remains intact, on its original agent stream, for WaitDecoder.
U read64(const char* p) {U v;memcpy(&v,p,8);return v;}
I read32(const char* p) {I v;memcpy(&v,p,4);return v;}
int dispatch(const char* raw,U n,I stride,I size,char* out,U* offsets) {
    if(!size || (stride!=2088 && stride!=64)) return -1;
    try {
        std::vector<U> positions(size*2,0);
        auto parse=[](const char* p,Row& x)->bool {
            if(read32(p)!=0x444c4343 || read32(p+4)!=1 || read32(p+100)) return false;
            const I kind=read32(p+8);
            x.c=read64(p+16);x.op=read64(p+24);
            x.rank=read32(p+72);x.world=read32(p+76);
            if(read32(p+96)&(1u<<29)) {
                if((kind!=2 && kind!=4) || !read64(p+40) || read64(p+40)>read64(p+32)) return false;
                bool recv=!memcmp(p+168,"Recv",5);
                if(!recv && memcmp(p+168,"Send",5)) return false;
                x.type=(kind==4?2:0)+I(recv); x.t=read64(p+32);
                x.peer=read32(p+80); x.n=read64(p+84);
                x.a=read64(p+48); x.b=read64(p+56);
            } else {
                // Native bindings are historical, not open scopes. Preserve their
                // source and timestamps for the ordinary decoder (reason offset 232).
                if(kind!=9 || !memcmp(p+232,"transparent_",12) || !(read64(p+48)&hi) || read64(p+56)>UINT32_MAX ||
                   (read32(p+12)!=1 && read32(p+12)!=2)) return false;
                x.type=3+read32(p+12);x.n=read64(p+64);
                x.a=read64(p+40);x.b=read64(p+48);x.peer=read32(p+56);
            }
            return true;
        };
        for(I pass=0;pass<2;pass++) {
            for(U i=0;i<n;i++) {
                const char* p=raw+i*stride;
                Row x{};
                bool compact=stride==64 || parse(p,x);
                U comm=stride==64?read64(p):read64(p+16);
                I k=2*(comm%size)+I(!compact);
                I len=compact?64:stride;
                if(pass) memcpy(out+positions[k], compact && stride!=64 ? reinterpret_cast<const char*>(&x) : p,len);
                positions[k]+=len;
            }
            if(!pass) {
                U pos=0;
                for(I i=0;i<size*2;i++) {U len=positions[i];positions[i]=offsets[i]=pos;pos+=len;}
                offsets[size*2]=pos;
            }
        }
        return 0;
    } catch(...) {return -1;}
}
}
