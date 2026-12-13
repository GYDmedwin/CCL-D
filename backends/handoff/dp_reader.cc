// Deliberately independent of HIP/CUDA and the training runtime.
#include "dp_page.hpp"
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
using namespace handoff;
struct Reader { int fd; const DpPage* map; };
static bool alive(int fd,uint64_t pid) {
  // A reader runs in a different process in the publisher's PID namespace.
  // Require the publisher itself, not a surviving child with an inherited fd.
  struct flock owner{};
  owner.l_type=F_RDLCK;
  owner.l_whence=SEEK_SET;
  return fcntl(fd,F_GETLK,&owner)==0 && owner.l_type==F_WRLCK &&
      owner.l_pid>0 && uint64_t(owner.l_pid)==pid && !owner.l_start && !owner.l_len;
}
extern "C" void* ccldOpenDpPage(const char* file,uint64_t pid,uint64_t boot) {
  if (!file || !pid || pid==uint64_t(getpid())) return nullptr;
  int fd=open(file,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
  if (fd<0) return nullptr;
  struct stat st{};
  if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size!=sizeof(DpPage) ||
      st.st_uid!=geteuid() || (st.st_mode&077) || !alive(fd,pid)) { close(fd);return nullptr; }
  void* mem=mmap(nullptr,sizeof(DpPage),PROT_READ,MAP_SHARED,fd,0);
  if (mem==MAP_FAILED) { close(fd);return nullptr; }
  auto* m=static_cast<const DpPage*>(mem);
  if (m->version!=page_version || m->pid!=pid || m->boot!=boot || !m->valid) {
    munmap(mem,sizeof(DpPage)); close(fd);return nullptr;
  }
  return new Reader{fd,m};
}
extern "C" void ccldCloseDpPage(void* handle) {
  auto* r=static_cast<Reader*>(handle);
  if (r) { munmap(const_cast<DpPage*>(r->map),sizeof(DpPage)); close(r->fd);delete r; }
}
extern "C" int ccldReadDpPage(void* handle, const uint64_t* q) {
  auto* r=static_cast<Reader*>(handle);
  if (!r || !q || !q[7] || q[7]>=done_bit) return 0;
  const auto* m=r->map;
  const auto& s=m->slots[q[1]%63];
  uint64_t id=s.id.load();
  if ((id&~done_bit)!=q[7] || s.comm!=q[0] || s.op!=q[1] || s.member!=q[2] ||
      s.first!=q[3] || s.stream!=q[4] || m->pid!=q[5] || m->boot!=q[6] ||
      !alive(r->fd,q[5]) || !m->valid || s.id.load()!=id) return 0;
  return (id&done_bit) ? 2 : 1;
}
