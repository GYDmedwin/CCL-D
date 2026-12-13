#pragma once
#include <atomic>
#include <cstdint>
#include <utility>

// One counter per instrumentation DSO, shared by all communicator workers.
// Charges cover requested storage, not opaque driver objects or process RSS.
class CcldProcessBudget {
 public:
  explicit CcldProcessBudget(uint64_t bytes) : maximum(bytes) {}
  bool reserve(uint64_t n) {
    auto old=used.load(std::memory_order_relaxed);
    do {
      if (n>maximum-old) { ++denied;return false; }
    } while (!used.compare_exchange_weak(old,old+n,std::memory_order_relaxed));
    auto high=watermark.load(std::memory_order_relaxed);
    while (old+n>high && !watermark.compare_exchange_weak(high,old+n,std::memory_order_relaxed)) {}
    return true;
  }
  void release(uint64_t n) { used.fetch_sub(n,std::memory_order_relaxed); }
  bool fits(uint64_t bytes) const {
    return bytes<=maximum-used.load(std::memory_order_acquire);
  }
  uint64_t inUse() const { return used.load(); }
  uint64_t peak() const { return watermark.load(); }
  uint64_t denials() const { return denied.load(); }
  const uint64_t maximum;
 private:
  std::atomic<uint64_t> used{0},watermark{0},denied{0};
};
class CcldBudgetCharge {
 public:
  CcldBudgetCharge() = default;
  CcldBudgetCharge(const CcldBudgetCharge&)=delete;
  CcldBudgetCharge& operator=(const CcldBudgetCharge&)=delete;
  CcldBudgetCharge(CcldBudgetCharge&& from) noexcept
      : owner(from.owner), bytes(from.detach()) {}
  ~CcldBudgetCharge(){ clear(); }
  bool claim(CcldProcessBudget& bank,uint64_t n) {
    if (bytes || !bank.reserve(n)) return false;
    owner=&bank;bytes=n;return true;
  }
  uint64_t size() const { return bytes; }
  void clear(){ if (bytes) owner->release(detach()); }
  uint64_t detach(){ const auto n=bytes; bytes=0;return n; }
 private:
  CcldProcessBudget* owner=nullptr;
  uint64_t bytes=0;
};
