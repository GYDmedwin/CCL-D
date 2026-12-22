#ifndef CCLD_ALLTOALL_H
#define CCLD_ALLTOALL_H
#include <cstddef>
#include <cstdint>
struct ncclComm;

// Stack lifetime covers synchronous task construction only. No pointers to
// caller-owned counts or to this scope escape into a plan or HIP callback.
struct CcldExchangeScope {
  ncclComm* comm;
  CcldExchangeScope* previous;
  uint64_t serial, start;
  bool variable;
  CcldExchangeScope(ncclComm*, bool, size_t, const size_t*, const size_t*, int, uintptr_t stream = 0);
  ~CcldExchangeScope();
  CcldExchangeScope(const CcldExchangeScope&) = delete;
  CcldExchangeScope& operator=(const CcldExchangeScope&) = delete;
};
// Only the declaring thread may borrow this pointer. The caller must
// materialize the stable identifiers before leaving task construction.
__attribute__((visibility("hidden"))) inline CcldExchangeScope*& ccldExchangeContext() {
  static thread_local CcldExchangeScope* current = nullptr;
  return current;
}
void ccldInspectMesh(ncclComm*);
#endif
