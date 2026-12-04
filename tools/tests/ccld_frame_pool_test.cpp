#include "ccld_frame_pool.h"

#include <cassert>
#include <thread>
#include <vector>

struct TestSegment {
  TestSegment(unsigned first, unsigned count)
      : available(first, count), data(count), owners(new std::atomic<bool>[count]) {
    for (unsigned i = 0; i < count; ++i) owners[i].store(false, std::memory_order_relaxed);
  }

  CcldFrameSlots available;
  std::vector<unsigned> data;
  std::unique_ptr<std::atomic<bool>[]> owners;
};

using TestPool = CcldFramePool<TestSegment, 10>;

static std::unique_ptr<TestSegment> segment(unsigned first, unsigned count) {
  return std::make_unique<TestSegment>(first, count);
}

static void testCollisionAndGrowth() {
  TestPool pool;
  assert(!pool.claim(0));
  assert(pool.publish(segment(0, 65)));
  assert(!pool.publish(segment(64, 1)));
  auto first = pool.claim(0);
  auto other = pool.claim(65);
  assert(first.slot() == 0 && other.slot() != 0);
  auto* original = &first.segment->data[first.local];
  *original = 123;
  std::vector<TestPool::Claim> claims = {first, other};
  while (auto claim = pool.claim(65)) claims.push_back(claim);
  assert(claims.size() == 65);
  unsigned observed = 0;
  first.segment->available.forEachClaimed([&](unsigned i) {
    assert(i < 65);
    ++observed;
  });
  assert(observed == 65);
  assert(pool.publish(segment(65, 5)));
  assert(pool.capacity() == 70 && !pool.locate(70, pool.segments()));
  auto newSlot = pool.claim(0);
  assert(newSlot.slot() == 65);
  assert(&pool.locate(0, pool.segments()).segment->data[0] == original && *original == 123);
  for (auto claim : claims) claim.segment->available.retire(claim.local);
  newSlot.segment->available.retire(newSlot.local);
  assert(pool.claim(0).slot() == 0);
}

static void testConcurrentPublicationAndReuse() {
  TestPool pool;
  assert(pool.publish(segment(0, 8)));
  auto pin = pool.claim(0);
  pin.segment->data[0] = 728;
  std::atomic<unsigned> started{0};
  std::vector<std::thread> workers;
  for (unsigned thread = 0; thread < 8; ++thread) {
    workers.emplace_back([&, thread] {
      started.fetch_add(1, std::memory_order_release);
      for (uint64_t sequence = thread + 1; sequence < 32001; sequence += 8) {
        auto claim = pool.claim(sequence);
        while (!claim) {
          std::this_thread::yield();
          claim = pool.claim(sequence);
        }
        assert(claim.slot() != pin.slot());
        auto& owner = claim.segment->owners[claim.local];
        assert(!owner.exchange(true, std::memory_order_acquire));
        auto& data = claim.segment->data[claim.local];
        data = static_cast<unsigned>(sequence);
        assert(data == sequence);
        owner.store(false, std::memory_order_release);
        assert(pool.locate(claim.slot(), pool.segments()).segment == claim.segment);
        claim.segment->available.retire(claim.local);
      }
    });
  }
  while (started.load(std::memory_order_acquire) != 8) std::this_thread::yield();
  for (unsigned size = 8; size < 4096; size *= 2) assert(pool.publish(segment(size, size)));
  for (auto& worker : workers) worker.join();
  assert(pool.capacity() == 4096);
  assert(!pool.publish(segment(4096, 1)));
  unsigned occupied = 0;
  for (unsigned i = 0; i < pool.segments(); ++i)
    pool.at(i).available.forEachClaimed([&](unsigned) { ++occupied; });
  assert(occupied == 1 && pin.segment->data[0] == 728);
  pin.segment->available.retire(pin.local);
}

int main() {
  testCollisionAndGrowth();
  testConcurrentPublicationAndReuse();
}
