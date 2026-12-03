// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ring_buffer.hpp"
#include "logger.hpp"

namespace aerialsim {
int ring_create(RingBufferInfo const *info, RingBufferHandle *ring) {
  *ring = new RingBuffer(info);
  return 0;
}

int ring_destroy(RingBufferHandle handle) {
  auto ring = static_cast<RingBuffer *>(handle);
  delete ring;
  return 0;
}

int ring_enqueue(RingBufferHandle handle, void *obj) {
  auto ring = static_cast<RingBuffer *>(handle);
  return ring->enqueue(obj);
}

int ring_dequeue(RingBufferHandle handle, void **obj) {
  auto ring = static_cast<RingBuffer *>(handle);
  return ring->dequeue(obj);
}

size_t ring_free_count(RingBufferHandle handle) {
  auto ring = static_cast<RingBuffer *>(handle);
  return ring->free_count();
}

bool ring_full(RingBufferHandle handle) {
  auto ring = static_cast<RingBuffer *>(handle);
  return ring->full();
}

bool ring_empty(RingBufferHandle handle) {
  auto ring = static_cast<RingBuffer *>(handle);
  return ring->empty();
}
} // namespace aerialsim
