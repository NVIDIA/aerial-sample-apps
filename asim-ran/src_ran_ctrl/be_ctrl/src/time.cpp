// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "time.hpp"

using namespace aerialsim;
namespace aerialsim {
uint64_t get_ns(void) {
  struct timespec t;
  int ret;
  ret = clock_gettime(CLOCK_REALTIME, &t);
  if (ret != 0) {
    // NVLOGE_FMT(TAG, AERIAL_CLOCK_API_EVENT, "clock_gettime failed");
  }
  return (uint64_t)t.tv_nsec + (uint64_t)t.tv_sec * 1000 * 1000 * 1000;
}

void wait_ns(uint64_t ns) {
  uint64_t end_t = get_ns() + ns, start_t = 0;
  while ((start_t = get_ns()) < end_t) {
    for (int spin_cnt = 0; spin_cnt < 1000; ++spin_cnt) {
      __asm__ __volatile__("");
    }
  }
}
} // namespace aerialsim

Time::Time() {}

Time::~Time() {}

t_tp Time::nowTimepoint() { return std::chrono::system_clock::now(); }

t_ns Time::nowNs() {
  return std::chrono::system_clock::now().time_since_epoch();
}

t_ns Time::zeroNs() { return t_ns::zero(); }

t_ns Time::getDifference(t_ns &first, t_ns &second) { return first - second; }

t_ns Time::getDifferenceNowToNs(t_ns &first) { return nowNs() - first; }

t_ns Time::getDifferenceNsToNow(t_ns &first) { return first - nowNs(); }

bool Time::greater(t_ns &first, t_ns &second) { return first > second; }
bool Time::greatereq(t_ns &first, t_ns &second) { return first >= second; }

bool Time::belowThreshold(t_ns &first, t_ns &second, t_ns &threshold) {
  return ((first - second) <= threshold);
}

bool Time::aboveThreshold(t_ns &first, t_ns &second, t_ns &threshold) {
  return ((first - second) > threshold);
}

bool Time::waitDurationNs(t_ns &waitns) {
  t_ns end_t = nowNs() + waitns;
  t_ns start_t;
  while ((start_t = nowNs()) < end_t) {
    for (int spin_cnt = 0; spin_cnt < 1000; ++spin_cnt) {
      __asm__ __volatile__("");
    }
  }

  return true;
}

bool Time::waitTimeNs(t_ns &waitns) {
  t_ns start_t;
  while ((start_t = nowNs()) < waitns) {
    for (int spin_cnt = 0; spin_cnt < 1000; ++spin_cnt) {
      __asm__ __volatile__("");
    }
  }

  return true;
}

t_us Time::NsToUs(t_ns time) { return std::chrono::duration_cast<t_us>(time); }

t_ns Time::UsToNs(t_us time) { return std::chrono::duration_cast<t_ns>(time); }
