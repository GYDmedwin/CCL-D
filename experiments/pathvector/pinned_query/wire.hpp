#pragma once
#include "registry.hpp"
#include <istream>
#include <ostream>
#include <string>

namespace pinned_query {
inline void serve(std::istream& in,std::ostream& out,Registry& registry) {
  Key k{}; std::string extra;
  if (!(in>>std::hex>>k.comm>>std::dec>>k.op>>k.member>>k.init_ns) || (in>>extra)) {
    out<<"FRAME_STATE invalid\n";return;
  }
  Sample s;
  Status status=registry.query(k,s);
  out<<"FRAME_STATE "<<label(status)<<" "<<std::hex<<k.comm<<std::dec<<" "<<k.op<<" "<<k.member<<" "<<k.init_ns;
  if (status==Status::primitive_observed || status==Status::zero_observed) {
    out<<" "<<s.observed_ns<<" "<<s.lo<<" "<<s.hi<<" "<<s.groups;
    for (unsigned i=0;i<(s.hi-s.lo+1)*s.groups;++i)out<<" "<<s.cells[i].send<<" "<<s.cells[i].recv;
  }
  out<<"\n";
}
}
