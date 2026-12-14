#include "ccld_cadence.hpp"
#include <cassert>
#include <cstring>
using namespace ccld19;
int main(){
  unsetenv("CCLD_CADENCE_PAGE");
  Cadence f; f.attach(12,8,16); assert(!f.page && f.interval(4000000)==4000000);
  char file[]="/tmp/cad19-test-XXXXXX";
  int fd=mkstemp(file);assert(fd>=0);assert(!ftruncate(fd,4096));
  auto* m=(Entry*)mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
  assert(m!=(void*)-1);
  setenv("CCLD_CADENCE_PAGE",file,1);
  Cadence a;a.attach(17,8,16);assert(a.page);
  assert(!publish(m,256,17,8,50));assert(!publish(m,0,17,0,50));
  assert(publish(m,0,29,4,50));a.refresh(50000000);assert(a.current==16);
  assert(!publish(m,0,17,4,50));assert(publish(m,1,17,8,56));
  a.refresh(58000000);assert(a.current==8);
  assert(publish(m,1,17,32,60));a.refresh(61000000);assert(a.current==32);
  a.refresh(312000000);assert(a.current==16 && a.expired==1);
  assert(publish(m,1,17,8,314));a.refresh(315000000);assert(a.current==8);
  assert(publish(m,1,17,8,500));a.refresh(316000000);assert(a.current==16);
  Cadence pp;pp.attach(17,2,16);assert(!pp.page);
  fchmod(fd,0644);Cadence wrong;wrong.attach(17,8,16);assert(!wrong.page);
  unlink(file);close(fd);munmap(m,4096);puts("native lease tests passed");
}
