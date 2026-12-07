// SPDX-License-Identifier: Apache-2.0
// Host-side batched submission ring for gfx1151 (ROCm / WSL GPU-PV).
//
// Producers push POD commands; one submitter thread drains a burst and issues
// it as a single HIP graph launch (or a tight launch loop when no graph is
// cached for that shape). Header-only and HIP-free so it can be included by
// the JIT extension and unit-tested on the host.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strix_halo {

// One ROCm topk invocation. Pointers must stay alive until `seq` completes.
struct TopkCmd {
  const float* score;
  int32_t* out;
  const int32_t* lengths;
  int B;
  int topk;
  int L;
  uint64_t seq;  // completion ticket, assigned by the submitter
};

// Single-producer / single-consumer bounded ring. CapacityPow2 must be a power
// of two. Head/tail live on separate cache lines; the record itself is copied
// by value so the producer can recycle its own buffers after try_push returns.
template <typename T, uint32_t CapacityPow2>
class SpscRing {
  static_assert(CapacityPow2 >= 2 && (CapacityPow2 & (CapacityPow2 - 1)) == 0,
                "CapacityPow2 must be a power of two");

 public:
  bool try_push(const T& value) {
    const uint32_t head = head_.load(std::memory_order_relaxed);
    if (head - tail_.load(std::memory_order_acquire) >= CapacityPow2) {
      return false;  // full: caller should apply backpressure
    }
    buffer_[head & (CapacityPow2 - 1)] = value;
    head_.store(head + 1, std::memory_order_release);
    return true;
  }

  bool try_pop(T* value) {
    const uint32_t tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) {
      return false;  // empty
    }
    *value = buffer_[tail & (CapacityPow2 - 1)];
    tail_.store(tail + 1, std::memory_order_release);
    return true;
  }

  uint32_t size() const {
    return head_.load(std::memory_order_acquire) -
           tail_.load(std::memory_order_acquire);
  }

 private:
  alignas(64) std::atomic<uint32_t> head_{0};
  alignas(64) std::atomic<uint32_t> tail_{0};
  T buffer_[CapacityPow2];
};

// Shape key for graph caching; two commands can share a graph iff they match.
struct ShapeKey {
  int B;
  int L;
  int topk;

  bool operator==(const ShapeKey& other) const {
    return B == other.B && L == other.L && topk == other.topk;
  }
};

// Layer 1 (device-side scheduler) sketch, kept here as the contract:
//
//   struct DeviceCmdRing {
//     volatile uint64_t head;     // written by the host (hipMemcpyAsync)
//     volatile uint64_t tail;     // written by the GPU
//     volatile uint64_t done;     // highest completed seq
//     TopkCmd slots[kRingDepth];
//   };
//
// Each persistent block polls `head`, claims a slot with an atomic, runs the
// phase encoded in the command, and bumps `done` with __threadfence_system().
// The host waits on `done` (or a HIP event) and reuses the slot. On WSL the
// kernel must park with a bounded sleep and be killable, see README.

}  // namespace strix_halo
