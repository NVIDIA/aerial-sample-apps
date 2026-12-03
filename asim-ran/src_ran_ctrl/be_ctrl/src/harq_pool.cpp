// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "harq_pool.hpp"
#include "logger.hpp"
#include <matx.h>

using namespace aerialsim;

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
//// Pool of free HARQ buffers with fixed size
//////////////////////////////////////////////////////////////////////////////////////////////////////////////
HarqPool::HarqPool(size_t _size, char *dir, cudaStream_t stream) : size(_size) {
  if (size == 0) {
    LOG(ERROR) << "aerialsim::HarqPool bad input size";
  }

  char *temp_ring_name = (char *)calloc(256, sizeof(char));
  char *ring_name = (char *)calloc(256, sizeof(char));

  snprintf(ring_name, 4, "%s", dir);
  snprintf(temp_ring_name, 250, "HARQ_POOL_%zd", size);
  ring_name = strcat(ring_name, temp_ring_name);
  free(temp_ring_name);

  ring_info.count = MAX_HARQ_BUFFER_X_POOL;
  ring_info.name = (const char *)ring_name;
  // Create (DPDK) lockless ring to maintain the pool
  // Assume MAX_HARQ_BUFFER_X_POOL is a power of 2
  if (ring_create(&ring_info, &hb_ring))
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " ring_create error";

  totRingElems = (int)ring_free_count(hb_ring);

  // Create HARQ set of free buffers
  for (int i = 0; i < MAX_HARQ_BUFFER_X_POOL - 1; i++) {
    hb_list.push_back(std::make_unique<HarqBuffer>(size, stream));
    // Push all the HARQ buffers in the ring
    if (ring_enqueue(hb_ring, (void *)hb_list[i].get())) {
      LOG(ERROR) << "Error inserting obj " << i;
      LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " ring_enqueue error";
    }
    // else
    //   printf("aerialsim::%s:%d Free item in the ring %d", __func__, __LINE__,
    //   (int)aerialsim::ring_free_count(hb_ring));
  }

  LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
               << " HarqPool created with " << countElements()
               << " elements of size " << size;
}

HarqPool::~HarqPool() {
  for (auto &i : hb_list) {
    i.reset(nullptr);
  }

  hb_list.clear();
  if (ring_destroy(hb_ring))
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " Error destroying hb_ring";
}

size_t HarqPool::getSize() const { return size; }

size_t HarqPool::countElements() const {
  return MAX_HARQ_BUFFER_X_POOL - ((int)ring_free_count(hb_ring));
}

// Allocate a buffer from FH rte_ring
HarqBuffer *HarqPool::pullBuffer() {

  HarqBuffer *buf = nullptr;

  if (ring_dequeue(hb_ring, (void **)&buf)) {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " ring_dequeue";
    return nullptr;
  }

  if (buf == nullptr) {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " pullBuffer: nullptr";
    return nullptr;
  }

  buf->setInUse();

#ifdef DEBUG_HARQ_POOL
  if (buf->getSize() != size) {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " pullBuffer: Wrong HarqPool: size: " << buf->getSize()
                 << "-" << size << " " << reinterpret_cast<void *>(buf)
                 << ": rnti " << buf->getRnti() << " hpid " << buf->getHarqPid()
                 << " cell_id " << buf->getCellId() << " tx_count "
                 << buf->getTxCount();
  }

  if (buf->refAdd() != 0) {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " Dequeued used buf " << reinterpret_cast<void *>(buf)
                 << ": rnti " << buf->getRnti() << " hpid " << buf->getHarqPid()
                 << " cell_id " << buf->getCellId() << " tx_count "
                 << buf->getTxCount();
  }
#endif

  return buf;
}

// Release the buffer back to FH rte_ring
int HarqPool::pushBuffer(HarqBuffer *buf) {

  if (!buf)
    return EINVAL;

  if (buf->getSize() != size) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " Wrong HarqPool: size: " << buf->getSize() << "-" << size
               << " " << reinterpret_cast<void *>(buf) << ": rnti "
               << buf->getRnti() << " hpid " << buf->getHarqPid() << " cell_id "
               << buf->getCellId() << " tx_count=" << buf->getTxCount();
  }

#ifdef DEBUG_HARQ_POOL
  int ref = buf->refSub();
  if (ref > 1) {
    NVLOGE_FMT(TAG, AERIAL_ORAN_FH_EVENT,
               "Double enqueue buf {}: rnti {} hpid{} cell_id {} TxCount={}",
               reinterpret_cast<void *>(buf), buf->getRnti(), buf->getHarqPid(),
               buf->getCellId(), buf->getTxCount());
    return 0;
  } else if (ref < 1) {
    NVLOGE_FMT(
        TAG, AERIAL_ORAN_FH_EVENT,
        "Double enqueue buf {}: SFN {}.{} rnti {} hpid{} cell_id {} TxCount={}",
        reinterpret_cast<void *>(buf), buf->getSfn(), buf->getSlot(),
        buf->getRnti(), buf->getHarqPid(), buf->getCellId(), buf->getTxCount());
    return 0;
  }
  NVLOGD_FMT(TAG,
             "clear buffer: {} SFN {}.{} rnti {} hPID {} ndi {} cell_id {}",
             reinterpret_cast<void *>(buf), buf->getSfn(), buf->getSlot(),
             buf->getRnti(), buf->getHarqPid(), buf->getCellId());
#endif

  buf->clear();

  if (ring_enqueue(hb_ring, (void *)buf)) {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " ring_enqueue " << reinterpret_cast<void *>(buf);
    return -1;
  }

  return 0;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
//// HARQ Bucket
//////////////////////////////////////////////////////////////////////////////////////////////////////////////

int HarqBucket::getBucketRnti() const { return rnti; }

// Allocate a buffer, add to bucket_map
int HarqBucket::pushBuffer(HarqBuffer *hb_ptr, uint32_t rnti, uint32_t harq_pid,
                           uint64_t cell_id) {
  bool found = false;
  int r_index = (rnti % 100) / MAX_BUCKET_ENTRY;
  if (harq_pid >= MAX_HARQ_PID)
    return EINVAL;

  bucket_map[r_index][harq_pid].mlock.lock();

  for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++) {
    if (bucket_map[r_index][harq_pid].hb_rnti_v[k] == nullptr) {
      bucket_map[r_index][harq_pid].hb_rnti_v[k] = hb_ptr;
      if (hb_ptr->init(rnti, harq_pid, cell_id)) {
        LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__ << " rnti "
                     << rnti << " harq_pid " << harq_pid
                     << " setBucketInfo error";
      }
      found = true;
      break;
    }
  }

  bucket_map[r_index][harq_pid].mlock.unlock();

  return found ? 0 : -1;
}

int HarqBucket::getBuffer(HarqBuffer **hb_ptr, uint32_t rnti, uint32_t harq_pid,
                          uint64_t cell_id) {
  int r_index = (rnti % 100) / MAX_BUCKET_ENTRY;
  bool found = false;

  (*hb_ptr) = nullptr;

  if (harq_pid >= MAX_HARQ_PID) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " Invalid harq_pid: bucket " << r_index << " rnti " << rnti
               << " harq_pid " << harq_pid;
    return EINVAL;
  }

  (*hb_ptr) = nullptr;

  LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
               << " Looking for HARQ buffer in bucket " << r_index << " rnti "
               << rnti << " harq_pid " << harq_pid;

  bucket_map[r_index][harq_pid].mlock.lock();

  for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++) {
    if (bucket_map[r_index][harq_pid].hb_rnti_v[k] != nullptr &&
        bucket_map[r_index][harq_pid].hb_rnti_v[k]->getRnti() == rnti &&
        bucket_map[r_index][harq_pid].hb_rnti_v[k]->getCellId() == cell_id) {
      (*hb_ptr) = bucket_map[r_index][harq_pid].hb_rnti_v[k];
      found = true;
    }

    if (found)
      break;
  }

  // auto it = std::find_if(
  //     bucket_map[r_index][harq_pid].hb_rnti_v.begin(),
  //     bucket_map[r_index][harq_pid].hb_rnti_v.end(),
  //     [&rnti, &cell_id](HarqBuffer * hb_ptr) {
  //                 return ((hb_ptr != nullptr) && (hb_ptr->getCellId() ==
  //                 cell_id) && (hb_ptr->getRnti() == rnti));
  //             }
  // );

  // if(it != bucket_map[r_index][harq_pid].hb_rnti_v.end()){
  //     (*hb_ptr) = (*it);
  // }

  bucket_map[r_index][harq_pid].mlock.unlock();

  return 0;
}

// Release a buffer, clean from bucket_map
int HarqBucket::pullBuffer(uint32_t rnti, uint32_t harq_pid, uint64_t cell_id) {
  int r_index = (rnti % 100) / MAX_BUCKET_ENTRY;
  bool found = false;

  if (harq_pid >= MAX_HARQ_PID)
    return EINVAL;

  bucket_map[r_index][harq_pid].mlock.lock();

  for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++) {
    if (bucket_map[r_index][harq_pid].hb_rnti_v[k] != nullptr &&
        bucket_map[r_index][harq_pid].hb_rnti_v[k]->getRnti() == rnti && // >= ?
        bucket_map[r_index][harq_pid].hb_rnti_v[k]->getCellId() == cell_id) {
      bucket_map[r_index][harq_pid].hb_rnti_v[k] = nullptr;
      found = true;
      break;
    }
  }

  bucket_map[r_index][harq_pid].mlock.unlock();

  if (found)
    return 0;
  return -1;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
//// HARQ Pool Manager
//////////////////////////////////////////////////////////////////////////////////////////////////////////////
HarqPoolManager::HarqPoolManager(char *dir, cudaStream_t stream) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  // Create HARQ buffer pools for each size
  for (int i = 0; i < MAX_HARQ_POOLS; i++) {
    hb_pool_list.push_back((new HarqPool(HARQ_POOL_SIZE[i], dir, stream)));
  }

  // Prepare MAX_BUCKET_ENTRY buckets
  for (int i = 0; i < MAX_BUCKET_ENTRY; i++) {
    hb_bucket_list.push_back((new HarqBucket(i)));
  }
}

HarqPoolManager::~HarqPoolManager() {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
  for (auto &i : hb_pool_list) {
    delete i;
  }
  hb_pool_list.clear();
  for (auto &i : hb_bucket_list)
    delete i;
  hb_bucket_list.clear();
}

// Allocate a HARQ pool based on size
HarqPool *HarqPoolManager::poolAlloc(size_t buf_size) {
  for (auto it = hb_pool_list.begin(); it != hb_pool_list.end(); ++it) {
    if ((*it)->getSize() >= buf_size && (*it)->countElements() > 0) {
      return (*it);
    }
  }
  LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
             << " HARQ buffer pool is empty. buf_size=" << buf_size;
  return nullptr;
}

// Find the right HARQ pool based on size
HarqPool *HarqPoolManager::poolFind(size_t buf_size) {
  for (auto it = hb_pool_list.begin(); it != hb_pool_list.end(); ++it) {
    if ((*it)->getSize() >= buf_size) {
      return (*it);
    }
  }
  LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
             << " HARQ buffer pool is not found. buf_size=" << buf_size;
  return nullptr;
}

void HarqPoolManager::checkPoolDepletion() {
  static uint32_t hystersis = 0;
  if (hb_pool_list[MAX_HARQ_POOLS - 1]->countElements() * 100 /
          MAX_HARQ_BUFFER_X_POOL <
      30) {
    LOG(WARNING) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " Largest sized HARQ pool at less than 30 percent "
                    "availability. Free all HARQ buffers";
    freeAllHarqBuffers();
  } else {
    if ((hb_pool_list[0]->countElements() * 100 / MAX_HARQ_BUFFER_X_POOL <
         30) ||
        (hb_pool_list[1]->countElements() * 100 / MAX_HARQ_BUFFER_X_POOL <
         30)) {
      hystersis++;
      if (HARQ_CLEANUP_HYSTERSIS == hystersis) {
        LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
                   << " HARQ pool[0/1] at less than 30 percent availability. "
                      "Entering massive cleanup";
        hystersis = 0;
        cleanupHarqBuckets();
      } else
        LOG(WARNING) << "aerialsim::" << __func__ << ":" << __LINE__
                     << " HARQ pool[0/1] at less than 30 percent availability. "
                        "Hystersis=%d"
                     << hystersis;
    }
  }
}

int HarqPoolManager::bucketFindBuffer(HarqBuffer **hb_ptr, uint32_t rnti,
                                      uint32_t harq_pid, uint64_t cell_id) {
  if (hb_bucket_list[rnti % MAX_BUCKET_ENTRY]->getBuffer(hb_ptr, rnti, harq_pid,
                                                         cell_id)) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " No HB found in bucket for rnti " << rnti << " harq pid "
               << harq_pid;
    return -1;
  }

  return 0;
}

int HarqPoolManager::bucketAllocateBuffer(HarqBuffer **hb_ptr, size_t buf_size,
                                          uint32_t rnti, uint32_t harq_pid,
                                          uint8_t *ndi, uint64_t cell_id) {
  HarqPool *hb_pool = nullptr;
  t_ns now = Time::nowNs();

  if (buf_size == 0)
    return EINVAL;

  while (1) {
    if (hb_bucket_list[rnti % MAX_BUCKET_ENTRY]->getBuffer(hb_ptr, rnti,
                                                           harq_pid, cell_id)) {
      LOG(ERROR) << __func__ << ":" << __LINE__
                 << " aerialsim::getBuffer error size " << buf_size;
      return -1;
    }

    // FIXME: in_use is not locked, caller need to make sure there's no
    // multi-thread competition.
    if ((*hb_ptr) != nullptr && (*hb_ptr)->isInUse() == false &&
        ((*hb_ptr)->getTxCount() >= MAX_HARQ_RE_TX /* ||
(now - (*hb_ptr)->getTimestampLastUsed()).count() > MAX_HARQB_NS_BUCKET*/
         )) {
      LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                   << " Release expired buffer: "
                   << reinterpret_cast<void *>(*hb_ptr) << " SFN "
                   << (*hb_ptr)->getSfn() << "." << (*hb_ptr)->getSlot()
                   << " rnti " << (*hb_ptr)->getRnti() << " hPID "
                   << (*hb_ptr)->getHarqPid() << " ndi " << *ndi << " cell_id "
                   << (*hb_ptr)->getCellId();
      bucketReleaseBuffer((*hb_ptr));
      (*hb_ptr) = nullptr;
    } else
      break;
  }

  if ((*hb_ptr) == nullptr) {
    // NVLOGD_FMT(TAG, "hb_bucket_list[{}]->getBuffer(rnti {}, harq_pid {}) ndi
    // == {}", rnti%MAX_BUCKET_ENTRY, rnti, harq_pid, *ndi);
    //  Buffer not found in the bucket, need a new buffer
    hb_pool = poolAlloc(buf_size);
    if (hb_pool == nullptr) {
      return -1;
    }

    (*hb_ptr) = hb_pool->pullBuffer();
    if ((*hb_ptr) == nullptr) {
      LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " pullBuffer error size " << buf_size;
      return -1;
    }

    if (hb_bucket_list[rnti % MAX_BUCKET_ENTRY]->pushBuffer(
            (*hb_ptr), rnti, harq_pid, cell_id)) {
      LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " pushBuffer error size " << buf_size;
      return -1;
    }

    if (*ndi == 0) {
      // PHY uses ndi to reset the HARQ buffer to 0s
      *ndi = 1;
      (*hb_ptr)->resetTxCount();
      LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                   << " new buffer resetting the tx_count to 0 and NDI=1 for "
                      "NDI == 0 , hqbuf rnti "
                   << rnti << " hpid " << harq_pid << " cell_id " << cell_id;
    }
  } else {
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " hb_bucket_list[" << rnti % MAX_BUCKET_ENTRY
                 << "] found (rnti " << rnti << ", harq_pid " << harq_pid
                 << ") ndi == " << *ndi
                 << ", tx_count = " << (*hb_ptr)->getTxCount();

    /* If the buffer was found in bucket and is still in use - means MAC reusing
       harq buffer while UL processing still in flight. Cannot honor this
       request as it will lead to race condition. Return failure If the buffer
       was found in bucket and is NOT in use and NDI is 1, means MAC trying to
       reuse the buffer without waiting for harq retx to complete. Log a warning
       and allow reuse */
    if ((*hb_ptr)->isInUse() == true) {
      LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " Error: MAC reusing hqbuf for SFN " << (*hb_ptr)->getSfn()
                 << "." << (*hb_ptr)->getSlot() << " rnti " << rnti << " hpid "
                 << harq_pid << " cell_id " << cell_id
                 << " While UL processing in flight Return failure";
      return -1;
    }
    if (*ndi == 1) {
      (*hb_ptr)->resetTxCount();
      LOG(WARNING) << "aerialsim::" << __func__ << ":" << __LINE__ << " SFN "
                   << (*hb_ptr)->getSfn() << "." << (*hb_ptr)->getSlot()
                   << " Warning: reused buffer resetting the tx_count to 0 for "
                      "NDI == 1, hqbuf rnti "
                   << rnti << " hpid " << harq_pid << " cell_id " << cell_id;
    }
  }

  (*hb_ptr)->increaseTxCount();
  (*hb_ptr)->setTimestampLastUsed();

  return 0;
}

int HarqPoolManager::bucketReleaseBuffer(HarqBuffer *hb_ptr) {

  HarqPool *hb_pool = nullptr;

  if (hb_ptr == nullptr)
    return EINVAL;

  // Remove buffer from bucket
  if (hb_bucket_list[hb_ptr->getRnti() % MAX_BUCKET_ENTRY]->pullBuffer(
          hb_ptr->getRnti(), hb_ptr->getHarqPid(), hb_ptr->getCellId())) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__ << " SFN "
               << hb_ptr->getSfn() << "." << hb_ptr->getSlot() << " buffer "
               << reinterpret_cast<void *>(hb_ptr) << " not found for rnti "
               << hb_ptr->getRnti() << " hpid " << hb_ptr->getHarqPid()
               << " cell_id " << hb_ptr->getCellId();
    return -1;
  }

  // Restore buffer into original pool
  hb_pool = poolFind(hb_ptr->getSize());
  if (hb_pool == nullptr) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " poolFind size " << hb_ptr->getSize();
    return -1;
  }

  if (hb_pool->pushBuffer(hb_ptr)) {
    LOG(ERROR) << "aerialsim::" << __func__ << ":" << __LINE__
               << " pushBuffer error";
    return -1;
  }

  return 0;
}

int HarqPoolManager::unsetInUse(HarqBuffer *hb_ptr) {
  if (hb_ptr == nullptr)
    return EINVAL;

  hb_ptr->unsetInUse();

  return 0;
}

int HarqPoolManager::cleanupHarqBuckets() {
  HarqBuffer *hb_ptr;
  t_ns now = Time::nowNs();
  uint32_t count = 0;

  for (int hb_idx = 0; hb_idx < MAX_BUCKET_ENTRY; hb_idx++) {
    for (int i = 0; i < MAX_BUCKET_ENTRY; i++) {
      for (int j = 0; j < MAX_HARQ_PID; j++) {
        for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++) {
          hb_ptr = hb_bucket_list[hb_idx]->bucket_map[i][j].hb_rnti_v[k];
          if (hb_ptr != nullptr) {
            // FIXME: in_use is not locked, caller need to make sure there's no
            // multi-thread competition.
            if (hb_ptr->isInUse() == false &&
                (hb_ptr->getTxCount() >= MAX_HARQ_RE_TX ||
                 (now - hb_ptr->getTimestampLastUsed()).count() >
                     MAX_HARQB_NS_BUCKET)) {
              /*printf("\naerialsim::"<<__func__<<":"<<__LINE__<<" Clean HARQ
                 buffer rnti %d hpid %d cell_id %d tx_count=%d,",
                  __func__, __LINE__, hb_ptr->getRnti(), hb_ptr->getHarqPid(),
                 hb_ptr->getCellId(), hb_ptr->getTxCount());*/
              bucketReleaseBuffer(hb_ptr);
              count++;
              hb_ptr = nullptr;
            }
            /*else
                printf("aerialsim::"<<__func__<<":"<<__LINE__<<" Clean HARQ
               buffer rnti %d hpid %d cell_id %d tx_count %d time= %d",
                    __func__, __LINE__, hb_ptr->getRnti(), hb_ptr->getHarqPid(),
               hb_ptr->getCellId(), hb_ptr->getTxCount(), (now -
               hb_ptr->getTimestampLastUsed()).count());*/
          }
        }
      }
    }
  }

  LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__ << " Freed "
               << count << " stale buffers";
  for (int i = 0; i < MAX_HARQ_POOLS; i++)
    LOG(VERBOSE) << "aerialsim::" << __func__ << ":" << __LINE__
                 << " HARQ pool[" << i << "] has "
                 << hb_pool_list[i]->countElements() << " buffers";
  return 0;
}

void HarqPoolManager::freeAllHarqBuffers() {
  HarqBuffer *hb_ptr;
  uint32_t count = 0;

  for (int hb_idx = 0; hb_idx < MAX_BUCKET_ENTRY; hb_idx++) {
    for (int i = 0; i < MAX_BUCKET_ENTRY; i++) {
      for (int j = 0; j < MAX_HARQ_PID; j++) {
        for (int k = 0; k < MAX_BUCKET_MAP_ENTRIES; k++) {
          hb_ptr = hb_bucket_list[hb_idx]->bucket_map[i][j].hb_rnti_v[k];
          if (hb_ptr != nullptr) {
            // FIXME: in_use is not locked, caller need to make sure there's no
            // multi-thread competition.
            if (hb_ptr->isInUse() == false) {
              /*printf("\naerialsim::"<<__func__<<":"<<__LINE__<<" Clean HARQ
                 buffer rnti %d hpid %d cell_id %d tx_count %d",
                  __func__, __LINE__, hb_ptr->getRnti(), hb_ptr->getHarqPid(),
                 hb_ptr->getCellId(), hb_ptr->getTxCount());*/
              bucketReleaseBuffer(hb_ptr);
              count++;
              hb_ptr = nullptr;
            }
          }
        }
      }
    }
  }
  LOG(INFO) << "aerialsim::" << __func__ << ":" << __LINE__ << " Freed "
            << count << " buffers";
  for (int i = 0; i < MAX_HARQ_POOLS; i++) {
    LOG(INFO) << "aerialsim::" << __func__ << ":" << __LINE__ << __LINE__
              << " HARQ pool[" << i << "] has "
              << hb_pool_list[i]->countElements() << " buffers";
  }
}
