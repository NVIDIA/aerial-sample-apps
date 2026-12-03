// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef HARQB_H
#define HARQB_H

#include <unordered_map>
#include <iostream>
#include <typeinfo>
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>
#include <mutex>
#include "gpudevice.hpp"
#include "time.hpp"
#include "ring_buffer.hpp"
#include "matx.h"

#ifndef ASIM_EXPORT
#define ASIM_EXPORT __attribute__((visibility("default")))
#endif
namespace aerialsim {

static constexpr int MAX_HARQ_POOLS = 3;
// Assume sizes are populated from the smaller to the bigger
static constexpr int HARQ_POOL_SIZE[] = {
    262144, 4000000,
    8000000}; // 4 use-cases: HARQ 7325, F13 small, F08, F13 big
static constexpr int MAX_HARQ_BUFFER_X_POOL =
    100; // 384; // reduce the pool size temporarily to have more room for BE.
static constexpr int MAX_HARQ_RE_TX = 4;
static constexpr int MAX_BUCKET_ENTRY = 16;
static constexpr int MAX_HARQ_PID = 16;
static constexpr int MAX_BUCKET_MAP_ENTRIES =
    64; // FIXME: more than 64 conflicts?
static constexpr float MAX_HARQB_NS_BUCKET = 1000000000; // 1s
static constexpr uint32_t HARQ_CLEANUP_HYSTERSIS = 5;

// #define DEBUG_HARQ_POOL

/////////////////////////////////////////////////////////////////
//// HARQ buffer
/////////////////////////////////////////////////////////////////
typedef struct _HarqBuffer {

protected:
  t_ns lastUsed_t;
  uint32_t tx_count;
  // Useful to release the buffer into the right HarqPool
  size_t size;
  matx::tensor_t<uint8_t, 1> buffer;
  // Useful to retrieve the right HarqBucket where the buffer is
  uint32_t rnti;
  uint32_t harq_pid;
  uint64_t cell_id;
  uint16_t sfn;
  uint16_t slot;
  std::atomic<bool> in_use;

#ifdef DEBUG_HARQ_POOL
  std::atomic<int> ref_count;
#endif

public:
  _HarqBuffer(size_t _size, cudaStream_t stream = nullptr)
      : size(_size),
        buffer(matx::make_tensor<uint8_t, 1>({static_cast<matx::index_t>(size)},
                                             matx::MATX_ASYNC_DEVICE_MEMORY,
                                             stream)) {
    in_use = false;
    tx_count = 0;
    rnti = 0;
    harq_pid = 0;
    cell_id = 0;
    sfn = 0;
    slot = 0;
    lastUsed_t = {};
#ifdef DEBUG_HARQ_POOL
    ref_count.store(0);
#endif
  }

  uint8_t *getAddr() { return buffer.Data(); }

  uint32_t getTxCount() const { return tx_count; }

  bool increaseTxCount() {
    tx_count = (tx_count + 1) % MAX_HARQ_RE_TX;
    // FIXME: what if it reaches MAX_HARQ_RE_TX ?
    return true;
  }

  void resetTxCount() { tx_count = 0; }

  t_ns getTimestampLastUsed() const { return lastUsed_t; }

  void setTimestampLastUsed() { lastUsed_t = Time::nowNs(); }

  size_t getSize() const { return size; }

  int init(uint32_t _rnti, uint32_t _harq_pid, uint64_t _cell_id) {
    rnti = _rnti;
    harq_pid = _harq_pid;
    tx_count = 0;
    lastUsed_t = Time::nowNs();
    cell_id = _cell_id;
    return 0;
  }

  uint32_t getRnti() const { return rnti; }

  uint32_t getHarqPid() const { return harq_pid; }

  uint64_t getCellId() const { return cell_id; }

  void setSfnSlot(uint16_t _sfn, uint16_t _slot) {
    sfn = _sfn;
    slot = _slot;
  }

  uint16_t getSfn() { return sfn; }

  uint16_t getSlot() { return slot; }

#ifdef DEBUG_HARQ_POOL
  int refAdd() { return ref_count.fetch_add(1); }

  int refSub() { return ref_count.fetch_sub(1); }
#endif

  void setInUse() { in_use = true; }

  void unsetInUse() { in_use = false; }

  bool isInUse() {
    bool ret = in_use;
    return ret;
  }

  void clear() {
    tx_count = 0;
    lastUsed_t = Time::zeroNs();
    rnti = 0;
    harq_pid = 0;
    in_use = false;
  }

} HarqBuffer;

/////////////////////////////////////////////////////////////////
//// rnti bucket to hold HARQ busy buffers
/////////////////////////////////////////////////////////////////
struct HarqBucketEntry {
  std::mutex mlock; // fixme: multi-consumer/producer?
  // std::unordered_map<uint32_t, HarqBuffer *> hb_rnti_map;
  std::array<HarqBuffer *, MAX_BUCKET_MAP_ENTRIES> hb_rnti_v; // vector
};

class HarqBucket {

public:
  HarqBucket(int _rnti) : rnti(_rnti) {
    for (int i = 0; i < MAX_BUCKET_ENTRY; i++) {
      for (int j = 0; j < MAX_HARQ_PID; j++) {
        for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++)
          bucket_map[i][j].hb_rnti_v[k] = nullptr;
      }
    }
  }

  ~HarqBucket() {}

  int getBucketRnti() const;
  int pushBuffer(HarqBuffer *hb_ptr, uint32_t rnti, uint32_t harq_pid,
                 uint64_t cell_id);
  int getBuffer(HarqBuffer **hb_ptr, uint32_t rnti, uint32_t harq_pid,
                uint64_t cell_id);
  int pullBuffer(uint32_t rnti, uint32_t harq_pid, uint64_t cell_id);

  // Each bucket (rnti%10) has a matrix of maps to address conflics (same
  // process id, different rnti)
  struct HarqBucketEntry bucket_map[MAX_BUCKET_ENTRY][MAX_HARQ_PID];

protected:
  int rnti;
};

/////////////////////////////////////////////////////////////////
//// Pool of free HARQ buffers with fixed size
/////////////////////////////////////////////////////////////////

class HarqPool {

public:
  HarqPool(size_t _size, char *dir, cudaStream_t stream = nullptr);
  ~HarqPool();

  size_t getSize() const;
  size_t countElements() const;

  // Pull a free buffer from the pool
  HarqBuffer *pullBuffer();
  // Re-insert a buffer into the pool
  int pushBuffer(HarqBuffer *buf);

protected:
  // List of allocated HARQ buffers
  std::vector<std::unique_ptr<HarqBuffer>> hb_list;
  // (DPDK) lockless ring to maintain the pool
  RingBufferHandle hb_ring;
  RingBufferInfo ring_info;
  int totRingElems;
  size_t size;
};

/////////////////////////////////////////////////////////////////
//// Manager of all HARQ pools
/////////////////////////////////////////////////////////////////

class HarqPoolManager {

public:
  ASIM_EXPORT HarqPoolManager(char *dir, cudaStream_t stream = nullptr);
  ASIM_EXPORT ~HarqPoolManager();

  HarqPool *poolAlloc(size_t buf_size);
  HarqPool *poolFind(size_t buf_size);
  void checkPoolDepletion();
  // Look for a buffer in the bucket according to rnti and process id
  int bucketFindBuffer(HarqBuffer **hb_ptr, uint32_t rnti, uint32_t harq_pid,
                       uint64_t cell_id);
  // If buffer is not there, pull a new free buffer of the right size from the
  // HarqPool and place it into the bucket
  int bucketAllocateBuffer(HarqBuffer **hb_ptr, size_t buf_size, uint32_t rnti,
                           uint32_t harq_pid, uint8_t *ndi, uint64_t cell_id);
  // Remove the buffer from the bucket and re-insert it into the right HarqPool
  int bucketReleaseBuffer(HarqBuffer *hb_ptr);
  // Buffer is needed by retransmission but no thread is using it currently
  int unsetInUse(HarqBuffer *hb_ptr);
  // Massive cleanup of unused HARQ buffers
  int cleanupHarqBuckets();
  void freeAllHarqBuffers();
  // Check if a harq buffer is still in use
  uint64_t getId() const;

protected:
  uint64_t id;
  // List of HARQ pools, one per size
  std::vector<HarqPool *> hb_pool_list;
  // List of HARQ buckets
  std::vector<HarqBucket *> hb_bucket_list;
};

} // namespace aerialsim

#endif
