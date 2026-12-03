// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "matx.h"
#include "asim.hpp"
#include "be_ctrl_utils.hpp"

#include <iostream>
#include <cstdint>
#include <cmath>
#include <random>
#include <chrono>
#include <string>
#include "cuda.h"
#include "cuda_fp16.h"
#include <fstream>
#include "H5Cpp.h"
#include <chrono>
#include <fstream>
#include <random>
#include "cuComplex.h"
#include <cuda/std/complex>
#include "logger.hpp"

#include "api.h"
#include "cumac.h"
#include "generate_schedule_gpu.h"

#ifndef ASIM_SRS_SCHEDULER_HPP
#define ASIM_SRS_SCHEDULER_HPP

namespace cumacSrsScheduler {

struct srsSchedulerInitInfo_t final {
  const uint32_t maxTotalCellsSupported{};
  const uint32_t maxTotalUsersSupported{};
};

struct srsSchedulerSetupInfo_t final {
  const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
      &associations;
  const uint16_t nMaxActUePerCell{};
  const std::vector<uint16_t> coordinatedCells{};
  const cumacScheduler::cuMacAllAPIs *cumacAllApis{};
  const cudaStream_t strm{};
};

struct srsSchedulerRunInfo_t final {
  const cudaStream_t strm{};
};

// class to manage SRS scheduler API structures
class ASIM_EXPORT srsSchedulerApi {

public:
  cumac::cumacSrsCellGrpUeStatus srsCellGrpUeStatus;
  cumac::cumacSrsSchdSol srsSchdSol;
  cumac::cumacSrsCellGrpPrms srsCellGrpPrms;

  std::unique_ptr<cumac::multiCellSrsScheduler> srsScheduler =
      std::make_unique<cumac::multiCellSrsScheduler>();

  const srsSchedulerInitInfo_t srsSchedulerInitInfo_;

  srsSchedulerApi(const srsSchedulerInitInfo_t srsSchedulerInitInfo);

  // Delete copy constructor
  srsSchedulerApi(const srsSchedulerApi &) = delete;

  // Delete copy assignment operator
  srsSchedulerApi &operator=(const srsSchedulerApi &) = delete;

  // Optionally, delete move constructor and move assignment operator
  srsSchedulerApi(srsSchedulerApi &&) = delete;
  srsSchedulerApi &operator=(srsSchedulerApi &&) = delete;

  ~srsSchedulerApi();
};

class ASIM_EXPORT srsScheduler {
private:
  srsSchedulerApi &api_;
  const aerialsim::Config &config_;

public:
  srsScheduler(const aerialsim::Config &config, srsSchedulerApi &srsApi)
      : config_(config), api_(srsApi) {}

  void Setup(const srsSchedulerSetupInfo_t &srsSchedulerSetupInfo) {
    setupSrsScheduler(config_, api_, srsSchedulerSetupInfo);
  }

  void Run(const srsSchedulerRunInfo_t &srsSchedulerRunInfo) {
    runSrsScheduler(api_, srsSchedulerRunInfo);
  }

  void setupSrsScheduler(const aerialsim::Config &config,
                         srsSchedulerApi &srsApi,
                         const srsSchedulerSetupInfo_t &srsSchedulerSetupInfo);
  void runSrsScheduler(srsSchedulerApi &srsApi,
                       const srsSchedulerRunInfo_t &srsSchedulerRunInfo);

  // Delete copy constructor
  srsScheduler(const srsScheduler &) = delete;

  // Delete copy assignment operator
  srsScheduler &operator=(const srsScheduler &) = delete;

  // Optionally, delete move constructor and move assignment operator
  srsScheduler(srsScheduler &&) = delete;
  srsScheduler &operator=(srsScheduler &&) = delete;

  ~srsScheduler() {}
};
} // namespace cumacSrsScheduler

#endif