#pragma once
#include <atomic>
#include <cstdint>

namespace handoff {
static_assert(std::atomic<uint64_t>::is_always_lock_free,"ticket status must be lock-free");
constexpr uint64_t done_bit = uint64_t(1)<<63;
constexpr uint64_t page_version = 0x43434c4454500002ULL;
struct alignas(64) DpSlot {
  std::atomic<uint64_t> id{},comm{},op{},member{},first{},stream{};
  std::atomic_flag busy=ATOMIC_FLAG_INIT;
};
struct alignas(64) DpPage {
  std::atomic<uint64_t> version{},pid{},boot{},valid{},collisions{};
  DpSlot slots[63];
};
static_assert(sizeof(DpPage)==4096,"unexpected ticket ABI");
}
