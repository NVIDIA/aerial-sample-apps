// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef AERIALSIM_RING_BUFFER_HPP__
#define AERIALSIM_RING_BUFFER_HPP__

#include <queue>
#include "ring_buffer_api.hpp"

namespace aerialsim {

class RingBuffer {
public:
  RingBuffer(RingBufferInfo const *info);
  ~RingBuffer();
  int enqueue(void *obj);
  int dequeue(void **obj);
  size_t free_count() const;
  bool full() const;
  bool empty() const;

protected:
  std::queue<void *> ring_;
  RingBufferInfo info_;
  size_t size;
};

} // namespace aerialsim

#endif // ifndef AERIALSIM_RING_BUFFER_HPP__
