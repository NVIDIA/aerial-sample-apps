// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ASIM_UE_HARQ_INFO_H
#define ASIM_UE_HARQ_INFO_H

#include <cstdint>
#include <string>
#include <vector>
#include <list>
#include <algorithm>
#include "matx.h"
#include "harq_pool.hpp"

#define MAX_NUM_PRBGS 136
#define MAX_NUM_HARQ_RETX 4
#define MAX_HARQ_PROCESS 16
#define MAX_NUM_UES_FOR_PERIODIC_CFR_UPDATE 32

#define PRG_SIZE 63
#define MAX_LAYERS 4

namespace aerialsim {
class HarqProcessInfo {
public:
  HarqProcessInfo() {
    hpId_ = mcs = rv = 0;
    tbPtr = nullptr;
    hbPtr_ = nullptr;
  }

  ~HarqProcessInfo() {
    if (tbPtr != nullptr)
      cudaFree(tbPtr);
  }

  void clear() {
    mcs = rv = 0;
    if (tbPtr != nullptr) {
      cudaFree(tbPtr);
      tbPtr = nullptr;
    }
    // caller of clear should call HarqPoolManager::bucketReleaseBuffer(hpPtr)
    // before calling clear()
    hbPtr_ = nullptr;
  }

  void setHpId(uint8_t hpId) { hpId_ = hpId; }

  void setHarqBuffer(HarqBuffer *hbPtr) { hbPtr_ = hbPtr; }

  void setTbPtr(uint8_t *ptr) { tbPtr = ptr; }

  uint8_t *getTbPtr() { return tbPtr; }

  HarqBuffer *getHarqBuffer() { return hbPtr_; }

private:
  uint8_t hpId_;
  uint8_t mcs;
  uint8_t rv;
  uint8_t *tbPtr;
  HarqBuffer *hbPtr_;
};

class UeHarqContext {
public:
  // Dl HARQ active proc ID
  int32_t dlHpId = -1;
  // DL Tb Buffer with random content
  uint8_t *tbBuffer = nullptr;

  // UL HARQ active proc ID
  int32_t ulHpId = -1;
  // UL Tb Buffer with random content
  matx::tensor_t<uint8_t, 1> randTbBuffUL;

  UeHarqContext() {
    for (uint8_t i = 0; i < MAX_HARQ_PROCESS; i++) {
      dlHPInfo[i].setHpId(i);
      ulHPInfo[i].setHpId(i);
      dlFreeHarqProcess.emplace_back(i);
      ulFreeHarqProcess.emplace_back(i);
    }
    cid = -1;
  }

  ~UeHarqContext() {
    if (tbBuffer != nullptr)
      cudaFree(tbBuffer);
  }

  int32_t getFreeHarqProcess(uint32_t dir) {
    int32_t hpId = -1;
    if (dir == 0) { // DL
      if (!dlFreeHarqProcess.empty()) {
        hpId = dlFreeHarqProcess.front();
        dlFreeHarqProcess.pop_front();
      }
    } else { // UL
      if (!ulFreeHarqProcess.empty()) {
        hpId = ulFreeHarqProcess.front();
        ulFreeHarqProcess.pop_front();
      }
    }
    if (hpId == -1) {
      LOG(ERROR) << "No free harq process available";
    }
    return hpId;
  }

  void freeHarqProcess(uint32_t dir, uint32_t hpId, HarqPoolManager *hpMgr) {
    if (dir == 0) { // DL
      if (dlHPInfo[hpId].getHarqBuffer()) {
        LOG(VERBOSE) << "Releasing DL HPID = " << hpId
                     << " hb_ptr = " << dlHPInfo[hpId].getHarqBuffer();
        hpMgr->bucketReleaseBuffer(dlHPInfo[hpId].getHarqBuffer());
        dlHPInfo[hpId].clear();
        dlFreeHarqProcess.push_back(hpId);
      }
    } else { // UL
      if (ulHPInfo[hpId].getHarqBuffer()) {
        LOG(VERBOSE) << "Releasing UL HPID = " << hpId
                     << " hb_ptr = " << ulHPInfo[hpId].getHarqBuffer();
        hpMgr->bucketReleaseBuffer(ulHPInfo[hpId].getHarqBuffer());
        ulHPInfo[hpId].clear();
        ulFreeHarqProcess.push_back(hpId);
      }
    }
  }

  void freeHarqProcess(uint32_t dir, uint32_t hpId) {
    if (dir == 0) { // DL
      dlHPInfo[hpId].clear();
      dlFreeHarqProcess.push_back(hpId);
    } else { // UL
      ulHPInfo[hpId].clear();
      ulFreeHarqProcess.push_back(hpId);
    }
  }

  void setHarqBuffer(uint32_t dir, uint32_t hpId, HarqBuffer *hbPtr) {
    if (hpId >= MAX_HARQ_PROCESS)
      return;

    if (dir == 0) // DL
      dlHPInfo[hpId].setHarqBuffer(hbPtr);
    else // UL
      ulHPInfo[hpId].setHarqBuffer(hbPtr);
  }

  HarqBuffer *getHarqBuffer(uint32_t dir, uint32_t hpId) {
    if (hpId >= MAX_HARQ_PROCESS)
      return nullptr;

    if (dir == 0) // DL
      return dlHPInfo[hpId].getHarqBuffer();
    else // UL
      return ulHPInfo[hpId].getHarqBuffer();
  }

  void freeAllHarqProcess(HarqPoolManager *dlHpMgr, HarqPoolManager *ulHpMgr) {
    for (uint32_t i = 0; i < MAX_HARQ_PROCESS; i++) {
      freeHarqProcess(0, i, dlHpMgr);
      freeHarqProcess(1, i, ulHpMgr);
    }
  }

  void clear(HarqPoolManager *dlHpMgr, HarqPoolManager *ulHpMgr) {
    for (uint8_t i = 0; i < MAX_HARQ_PROCESS; i++) {
      auto dl_itr =
          std::find(dlFreeHarqProcess.begin(), dlFreeHarqProcess.end(), i);
      if (dl_itr == dlFreeHarqProcess.end())
        freeHarqProcess(0, i, dlHpMgr);
      auto ul_itr =
          std::find(ulFreeHarqProcess.begin(), ulFreeHarqProcess.end(), i);
      if (ul_itr == ulFreeHarqProcess.end())
        freeHarqProcess(1, i, ulHpMgr);
    }
    cid = -1;
  }

  void setCellId(int32_t cellId) { cid = cellId; }

  int32_t getCellId() { return cid; }

private:
  int32_t cid;
  std::list<uint8_t> dlFreeHarqProcess;
  std::list<uint8_t> ulFreeHarqProcess;
  std::array<HarqProcessInfo, MAX_HARQ_PROCESS> dlHPInfo;
  std::array<HarqProcessInfo, MAX_HARQ_PROCESS> ulHPInfo;
};
#endif
}
