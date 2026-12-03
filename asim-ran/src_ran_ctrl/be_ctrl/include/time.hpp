// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef TIME_H
#define TIME_H

#include <cstdint>
#include <iostream>
#include <chrono>
#include <time.h>

namespace aerialsim {

uint64_t get_ns(void);
void wait_ns(uint64_t);

using t_ns = std::chrono::nanoseconds;
using t_us = std::chrono::microseconds;
using t_ms = std::chrono::milliseconds;
using t_tp = std::chrono::time_point<std::chrono::system_clock>;

class Time {
public:
  Time();
  ~Time();

  static t_tp nowTimepoint();
  static t_ns nowNs();
  static t_ns zeroNs();
  static t_ns getDifference(t_ns &first, t_ns &second);
  static t_ns getDifferenceNowToNs(t_ns &first);
  static t_ns getDifferenceNsToNow(t_ns &first);
  static bool greater(t_ns &first, t_ns &second);
  static bool greatereq(t_ns &first, t_ns &second);
  static bool belowThreshold(t_ns &first, t_ns &second, t_ns &threshold);
  static bool aboveThreshold(t_ns &first, t_ns &second, t_ns &threshold);
  static bool waitDurationNs(t_ns &waitns);
  static bool waitTimeNs(t_ns &waitns);
  static t_us NsToUs(t_ns time);
  static t_ns UsToNs(t_us time);
};

} // namespace aerialsim

#endif
