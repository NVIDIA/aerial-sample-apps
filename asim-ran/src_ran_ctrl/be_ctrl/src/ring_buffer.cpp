// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ring_buffer.hpp"
#include "logger.hpp"

using namespace aerialsim;
RingBuffer::RingBuffer(RingBufferInfo const *info) : info_{*info} {
  LOG(VERBOSE) << "Creating ring buffer " << info_.name << " of size "
               << info_.count;
  size = info_.count;
}

RingBuffer::~RingBuffer() {
  // NVLOGI_FMT(TAG, "Destroying ring buffer '{}' of size {}", info_.name,
  // info_.count); rte_ring_free(ring_);
}

int RingBuffer::enqueue(void *obj) {
  if (ring_.size() == size)
    return -1;
  ring_.push(obj);
  return 0; // rte_ring_enqueue(ring_, obj);
}

int RingBuffer::dequeue(void **obj) {
  if (ring_.empty())
    return -1;
  *obj = ring_.front();
  ring_.pop();
  return 0;
}

size_t RingBuffer::free_count() const { return size - ring_.size(); }

bool RingBuffer::full() const {
  if (size - ring_.size())
    return false;
  else
    return true;
}

bool RingBuffer::empty() const { return ring_.empty(); }
