#include "ccld_cadence.hpp"
extern "C" int ccld19_publish(void* page,unsigned i,uint64_t key,unsigned ms,uint64_t t){
 return ccld19::publish(static_cast<ccld19::Entry*>(page),i,key,ms,t);
}
