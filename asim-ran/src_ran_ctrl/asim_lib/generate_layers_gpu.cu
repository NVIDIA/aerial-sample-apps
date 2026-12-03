// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "matx.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cuda/std/ccomplex>
#include <cuda_profiler_api.h>
#include <map>
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <unordered_map>

#include "asim.h"
#include "prepare_dl_gpu.h"

#define NVTX_COLOR_BLUE 0x0000FF
#define NVTX_COLOR_GREEN 0x00FF00
#define NVTX_COLOR_RED 0xFF0000

using namespace std::chrono;
using namespace pybind11::literals;
using namespace matx;
using complex = cuda::std::complex<float>;

namespace {

template <typename OutType, typename InType>
class filterLayers : public BaseOp<filterLayers<OutType, InType>> {
public:
  filterLayers(OutType outTensor, InType inTensor, uint8_t mask)
      : outTensor_(outTensor), inTensor_(inTensor), mask_(mask) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = index_t;
  using self_type = filterLayers<OutType, InType>;

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(inTensor_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx, index_t x, index_t y) {
    if ((mask_ >> x) & 1)
      outTensor_(idx, x, y) = inTensor_(idx, x, y);
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return outTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  typename detail::base_type_t<OutType> outTensor_;
  InType inTensor_;
  uint8_t mask_;
};

// NOTE: Use UMap as OutType (first param) to have indices match input Tensor's
// shape
template <typename UMapType, typename InType, typename UserChannelIndicesType,
          typename TrueOutType>
class filterS
    : public BaseOp<
          filterS<UMapType, InType, UserChannelIndicesType, TrueOutType>> {
public:
  filterS(UMapType uMap, InType inTensor, uint32_t selectionIdx,
          uint32_t option, UserChannelIndicesType userChannelIndices,
          TrueOutType outTensor)
      : uMap_(uMap), inTensor_(inTensor), selectionIdx_(selectionIdx),
        option_(option), userChannelIndices_(userChannelIndices),
        outTensor_(outTensor) {}

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(inTensor_),
          detail::get_operator_capability<Cap>(userChannelIndices_),
          detail::get_operator_capability<Cap>(uMap_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx) {
    outTensor_(uMap_(idx), selectionIdx_,
               idx - userChannelIndices_(uMap_(idx), 0)) =
        inTensor_(idx, 0) / inTensor_(idx, option_);
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return uMap_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return UMapType::Rank();
  }

private:
  TrueOutType outTensor_;
  InType inTensor_;
  UserChannelIndicesType userChannelIndices_;
  UMapType uMap_;
  uint32_t selectionIdx_;
  uint32_t option_;
};

template <typename MaxPortsType, typename PortsType, typename ScheduleType,
          typename AvailablePortsType, typename SelectedLayersType,
          typename CidIndicesType>
class portSelection
    : public BaseOp<portSelection<MaxPortsType, PortsType, ScheduleType,
                                  AvailablePortsType, SelectedLayersType,
                                  CidIndicesType>> {
public:
  portSelection(MaxPortsType maxPorts, PortsType ports, ScheduleType schedule,
                AvailablePortsType availablePorts,
                SelectedLayersType selectedLayers, CidIndicesType cidIndices,
                uint32_t dlGnbLayers, uint32_t subcarriersPerPrb)
      : maxPorts_(maxPorts), ports_(ports), schedule_(schedule),
        availablePorts_(availablePorts), selectedLayers_(selectedLayers),
        cidIndices_(cidIndices), dlGnbLayers_(dlGnbLayers),
        subcarriersPerPrb_(subcarriersPerPrb) {}

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(selectedLayers_),
          detail::get_operator_capability<Cap>(maxPorts_),
          detail::get_operator_capability<Cap>(ports_),
          detail::get_operator_capability<Cap>(schedule_),
          detail::get_operator_capability<Cap>(availablePorts_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx) {
    maxPorts_(idx) = -1;
    for (int i = cidIndices_(idx, 0); i < cidIndices_(idx, 1); i++) {
      uint32_t sched0 = schedule_(i, 0);
      for (int ix = 0; ix < dLayerCountsMap[selectedLayers_(i)]; ix++) {
        for (int portIdx = 0; portIdx < dlGnbLayers_; portIdx++) {
          if (availablePorts_(idx, sched0, portIdx) == 1) {
            ports_(i, portIdx) = portIdx;
            availablePorts_(idx, sched0, portIdx) = 0;
            maxPorts_(idx) =
                (maxPorts_(idx) > portIdx ? maxPorts_(idx) : portIdx);
            break;
          }
        }
      }
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return cidIndices_.Size(0);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return MaxPortsType::Rank();
  }

private:
  PortsType ports_;
  MaxPortsType maxPorts_;
  ScheduleType schedule_;
  AvailablePortsType availablePorts_;
  SelectedLayersType selectedLayers_;
  CidIndicesType cidIndices_;
  uint32_t dlGnbLayers_;
  uint32_t subcarriersPerPrb_;
};

template <typename SelectedLayersType, typename CandidateSelectionsType,
          typename BufferCondsType, typename UserChannelIndicesType,
          typename NUsersInPrbType>
class candidateSel
    : public BaseOp<candidateSel<SelectedLayersType, CandidateSelectionsType,
                                 BufferCondsType, UserChannelIndicesType,
                                 NUsersInPrbType>> {
public:
  candidateSel(SelectedLayersType selectedLayers,
               CandidateSelectionsType candidateSelections,
               BufferCondsType bufferConds,
               UserChannelIndicesType userChannelIndices,
               NUsersInPrbType nUsersInPrb, float condThreshold,
               uint32_t dlGnbLayers)
      : selectedLayers_(selectedLayers),
        candidateSelections_(candidateSelections), bufferConds_(bufferConds),
        userChannelIndices_(userChannelIndices), nUsersInPrb_(nUsersInPrb),
        condThreshold_(condThreshold), dlGnbLayers_(dlGnbLayers) {}

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(selectedLayers_),
          detail::get_operator_capability<Cap>(bufferConds_),
          detail::get_operator_capability<Cap>(userChannelIndices_),
          detail::get_operator_capability<Cap>(nUsersInPrb_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx) {

    for (int k = 0; k < userChannelIndices_(idx, 1); k++) {

      for (int i = LAYER_OPTIONS_SIZE - 1; i >= 0; i--) {
        if (dLayerOptions[i] > (dlGnbLayers_ / nUsersInPrb_(idx))) {
          continue;
        }
        uint32_t selectionIdx =
            (dLayerOptions[i] - 1) * MAX_N_MASKS_PER_SELECTION;
        float minCond = std::numeric_limits<float>::max();
        uint32_t minKey;
        for (int j = 0; j < dLayerMapBitMaskLengths[dLayerOptions[i] - 1];
             j++) {
          uint32_t sel = selectionIdx + j;
          if (minCond > bufferConds_(idx, sel, k)) {
            minCond = bufferConds_(idx, sel, k);
            minKey = sel;
          }
        }
        if (minCond <= condThreshold_) {
          candidateSelections_(idx, minKey) = 1;
          break; // when n layers satisfies all subcarriers, then less than n
                 // layers will alwayls be false
        }
      }
    }
    uint32_t minIndex = 0;
    float minWeightedCond = std::numeric_limits<float>::max();
    for (int i = LAYER_OPTIONS_SIZE - 1; i >= 0; i--) {

      uint32_t selectionIdx =
          (dLayerOptions[i] - 1) * MAX_N_MASKS_PER_SELECTION;
      for (int j = 0; j < dLayerMapBitMaskLengths[dLayerOptions[i] - 1]; j++) {
        uint32_t sel = selectionIdx + j;
        if (candidateSelections_(idx, sel) == 1) {

          float weightedCond = 0;

          for (int k = 0; k < userChannelIndices_(idx, 1); k++) {
            weightedCond += bufferConds_(idx, sel, k);
          }
          if (weightedCond < minWeightedCond) {
            minWeightedCond = weightedCond;
            minIndex = sel;
          }
        }
      }
    }
    selectedLayers_(idx) = minIndex;
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return selectedLayers_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return SelectedLayersType::Rank();
  }

private:
  CandidateSelectionsType candidateSelections_;
  SelectedLayersType selectedLayers_;
  BufferCondsType bufferConds_;
  UserChannelIndicesType userChannelIndices_;
  NUsersInPrbType nUsersInPrb_;
  float condThreshold_;
  uint32_t dlGnbLayers_;
};

} // namespace

void aerialsim::PrepareDl::initGenerateLayers(
    uint32_t nChannels, uint32_t subcarriers, uint32_t uePanelEl,
    uint32_t gnbPanelEl, uint32_t maxUsers, uint32_t maxCids,
    uint32_t nStreams) {
  // zero out the structure
  MATX_NVTX_START("init layers", matx::MATX_NVTX_LOG_USER);

  cleanUpGenerateLayers();

  gen_layers_ptrs.nStreams_ = nStreams;

  gen_layers_ptrs.hStreamOffset_ = nChannels * uePanelEl * gnbPanelEl;
  gen_layers_ptrs.optionsStreamOffset_ = uePanelEl;
  gen_layers_ptrs.bufferCondStreamOffset_ =
      maxUsers * NLAYERS * MAX_N_MASKS_PER_SELECTION * subcarriers;
  gen_layers_ptrs.candidateSelectionsStreamOffset_ =
      maxUsers * NLAYERS * MAX_N_MASKS_PER_SELECTION;
  gen_layers_ptrs.tempBufferStreamOffset_ =
      std::max(std::max(gen_layers_ptrs.hStreamOffset_,
                        gen_layers_ptrs.bufferCondStreamOffset_),
               maxCids * subcarriers *
                   uePanelEl); // last value is for availablePorts tensor
  gen_layers_ptrs.uMapStreamOffset_ = nChannels;
  gen_layers_ptrs.nUsersInPrbStreamOffset_ = maxUsers;
  gen_layers_ptrs.selectedLayersStreamOffset_ = maxUsers;
  gen_layers_ptrs.userChannelIndicesStreamOffset_ = maxUsers * 2;
  gen_layers_ptrs.portsStreamOffset_ = maxUsers * uePanelEl;
  gen_layers_ptrs.maxPortsStreamOffset_ = maxCids;
  gen_layers_ptrs.cidIndicesStreamOffset_ = maxCids * 2;
  gen_layers_ptrs.scheduleStreamOffset_ = maxUsers * 2;

  maxPortsVector_.resize(nStreams);

  for (int i = 0; i < nStreams; i++) {
    maxPortsVector_[i].resize(gen_layers_ptrs.maxPortsStreamOffset_);

    cudaHostRegister(maxPortsVector_[i].data(),
                     gen_layers_ptrs.maxPortsStreamOffset_ * sizeof(uint32_t),
                     0);
  }

  /// *** Memory allocation *** ///
  matxAlloc((void **)&gen_layers_ptrs.dHPtr_,
            sizeof(complex) * nStreams * gen_layers_ptrs.hStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dOptionsPtr_,
            sizeof(int) * nStreams * gen_layers_ptrs.optionsStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dBufferCondPtr_,
            sizeof(float) * nStreams * gen_layers_ptrs.bufferCondStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dTempBufferPtr_,
            sizeof(complex) * nStreams *
                gen_layers_ptrs.tempBufferStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dTempBufferPtr1_,
            sizeof(complex) * nStreams *
                gen_layers_ptrs.tempBufferStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dTempBufferPtr2_,
            sizeof(complex) * nStreams *
                gen_layers_ptrs.tempBufferStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dTempBufferPtr3_,
            sizeof(complex) * nStreams *
                gen_layers_ptrs.tempBufferStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dUMapPtr_,
            sizeof(uint32_t) * nStreams * gen_layers_ptrs.uMapStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dUserChannelIndicesPtr_,
            sizeof(uint32_t) * nStreams *
                gen_layers_ptrs.userChannelIndicesStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dCandidateSelectionsPtr_,
            sizeof(uint32_t) * nStreams *
                gen_layers_ptrs.candidateSelectionsStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dSelectedLayersPtr_,
            sizeof(uint32_t) * nStreams *
                gen_layers_ptrs.selectedLayersStreamOffset_,
            MATX_MANAGED_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dPortsPtr_,
            sizeof(int32_t) * nStreams * gen_layers_ptrs.portsStreamOffset_,
            MATX_MANAGED_MEMORY);
  matxAlloc((void **)&gen_layers_ptrs.dMaxPortsPtr_,
            sizeof(int32_t) * nStreams * gen_layers_ptrs.maxPortsStreamOffset_,
            MATX_DEVICE_MEMORY);
}

void aerialsim::PrepareDl::runGenerateLayers(
    matx::tensor_t<int, 2> &mSchedule,
    matx::tensor_t<uint32_t, 1> &mNUsersInPrb,
    matx::tensor_t<uint32_t, 2> &mCidIndices, uint32_t nScheduledSubcarriers,
    uint32_t nCids, uint32_t nUsers, uint32_t subcarriers, float condThreshold,
    uint32_t stream) {

  uint32_t nPrbs = subcarriers / SUBCARRIERS_PER_PRB;
  auto mH = matx::make_tensor<complex, 3>(
      gen_layers_ptrs.dHPtr_ + stream * gen_layers_ptrs.hStreamOffset_,
      {nScheduledSubcarriers, config_.ue_panel_el(), config_.gnb_panel_el()});

  auto mS = matx::make_tensor<float, 2>(
      (float *)gen_layers_ptrs.dTempBufferPtr_ +
          stream * gen_layers_ptrs.tempBufferStreamOffset_,
      {nScheduledSubcarriers, config_.ue_panel_el()});
  auto mU = matx::make_tensor<complex, 3>(
      gen_layers_ptrs.dTempBufferPtr1_ +
          stream * gen_layers_ptrs.tempBufferStreamOffset_,
      {nScheduledSubcarriers, config_.ue_panel_el(), config_.ue_panel_el()});
  auto mV = matx::make_tensor<complex, 3>(
      gen_layers_ptrs.dTempBufferPtr2_ +
          stream * gen_layers_ptrs.tempBufferStreamOffset_,
      {nScheduledSubcarriers, config_.ue_panel_el(), config_.gnb_panel_el()});

  auto mHSel = matx::make_tensor<complex, 3>(
      gen_layers_ptrs.dTempBufferPtr3_ +
          stream * gen_layers_ptrs.tempBufferStreamOffset_,
      {nScheduledSubcarriers, config_.ue_panel_el(), config_.gnb_panel_el()});

  auto mUserChannelIndices = matx::make_tensor<uint32_t, 2>(
      gen_layers_ptrs.dUserChannelIndicesPtr_ +
          stream * gen_layers_ptrs.optionsStreamOffset_,
      {nUsers, 2});
  auto mCandidateSelections = matx::make_tensor<uint32_t, 2>(
      gen_layers_ptrs.dCandidateSelectionsPtr_ +
          stream * gen_layers_ptrs.candidateSelectionsStreamOffset_,
      {nUsers, NLAYERS * MAX_N_MASKS_PER_SELECTION});
  auto mUMap = matx::make_tensor<uint32_t, 1>(
      gen_layers_ptrs.dUMapPtr_ + stream * gen_layers_ptrs.uMapStreamOffset_,
      {nScheduledSubcarriers});
  auto mUMap2 = matx::make_tensor<uint32_t, 2>(
      gen_layers_ptrs.dUMapPtr_ + stream * gen_layers_ptrs.uMapStreamOffset_,
      {nScheduledSubcarriers, 1});
  auto mBufferCond = matx::make_tensor<float, 3>(
      gen_layers_ptrs.dBufferCondPtr_ +
          stream * gen_layers_ptrs.bufferCondStreamOffset_,
      {nUsers, NLAYERS * MAX_N_MASKS_PER_SELECTION, subcarriers});
  auto mSelectedLayers = matx::make_tensor<uint32_t, 1>(
      gen_layers_ptrs.dSelectedLayersPtr_ +
          stream * gen_layers_ptrs.selectedLayersStreamOffset_,
      {nUsers});
  auto mWeightedConds = matx::make_tensor<float, 2>(
      (float *)gen_layers_ptrs.dTempBufferPtr_ +
          stream * gen_layers_ptrs.tempBufferStreamOffset_,
      {nUsers, NLAYERS * MAX_N_MASKS_PER_SELECTION});
  auto mPorts = matx::make_tensor<int32_t, 2>(
      gen_layers_ptrs.dPortsPtr_ + stream * gen_layers_ptrs.portsStreamOffset_,
      {nUsers, config_.dl_max_gnb_layers});
  auto mMaxPorts = matx::make_tensor<int32_t, 1>(
      gen_layers_ptrs.dMaxPortsPtr_ +
          stream * gen_layers_ptrs.maxPortsStreamOffset_,
      {nCids});
  auto mAvailablePorts = matx::make_tensor<uint32_t, 3>(
      (uint32_t *)(gen_layers_ptrs.dTempBufferPtr_ +
                   stream * gen_layers_ptrs.tempBufferStreamOffset_),
      {nCids, nPrbs, config_.dl_max_gnb_layers});

  uint32_t iterations = 100;
  auto x0 = matx::make_tensor<complex, 2>(
      {nScheduledSubcarriers, config_.ue_panel_el()}, MATX_ASYNC_DEVICE_MEMORY);
  (x0 = random<complex, 2>({nScheduledSubcarriers, config_.ue_panel_el()},
                           NORMAL, seed_.gen()))
      .run(streams_[stream]);

  (mBufferCond = 0).run(streams_[stream]);

  for (int i = LAYER_OPTIONS_SIZE - 1; i >= 0; i--) {

    uint32_t selectionIdx = (layerOptions[i] - 1) * MAX_N_MASKS_PER_SELECTION;
    for (int j = 0; j < layerMapBitMaskLengths[layerOptions[i] - 1]; j++) {
      (mHSel = 0).run(streams_[stream]);
      (filterLayers(mHSel, mH, layerMapBitMasks[layerOptions[i] - 1][j]))
          .run(streams_[stream]);

      {
        MATX_NVTX_START("svdpi for layers", MATX_NVTX_LOG_USER);

        (mtie(mU, mS, mV) = svdpi(mHSel, x0, iterations, config_.ue_panel_el()))
            .run(streams_[stream]);
      }

      (filterS(mUMap, mS, selectionIdx + j, layerOptions[i] - 1,
               mUserChannelIndices, mBufferCond))
          .run(streams_[stream]);
    }
  }

  // printf("mBufferCond...\n");
  // auto mBufferCond_tmp = matx::make_tensor<float, 3>(
  //     {nUsers, NLAYERS * MAX_N_MASKS_PER_SELECTION, subcarriers});
  // (mBufferCond_tmp = mBufferCond).run();
  // cudaDeviceSynchronize();
  // mBufferCond_tmp.Print({3,0,0*12},{4,1,60*12});

  (mCandidateSelections = 0).run(streams_[stream]);
  (candidateSel(mSelectedLayers, mCandidateSelections, mBufferCond,
                mUserChannelIndices, mNUsersInPrb, condThreshold,
                config_.dl_max_gnb_layers))
      .run(streams_[stream]);

  // printf("mSelectedLayers...\n");
  // print(mSelectedLayers);
  // printf("mCandidateSelections...\n");
  // print(mCandidateSelections);

  (mAvailablePorts = 1).run(streams_[stream]);
  (mPorts = -1).run(streams_[stream]);
  (portSelection(mMaxPorts, mPorts, mSchedule, mAvailablePorts, mSelectedLayers,
                 mCidIndices, config_.dl_max_gnb_layers, SUBCARRIERS_PER_PRB))
      .run(streams_[stream]);
}

void aerialsim::PrepareDl::cleanUpGenerateLayers() {

  matxFree(gen_layers_ptrs.dHPtr_);
  gen_layers_ptrs.dHPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dOptionsPtr_);
  gen_layers_ptrs.dOptionsPtr_ = nullptr;

  matxFree(gen_layers_ptrs.dBufferCondPtr_);
  gen_layers_ptrs.dBufferCondPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dSelectedLayersPtr_);
  gen_layers_ptrs.dSelectedLayersPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dCandidateSelectionsPtr_);
  gen_layers_ptrs.dCandidateSelectionsPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dUMapPtr_);
  gen_layers_ptrs.dUMapPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dUserChannelIndicesPtr_);
  gen_layers_ptrs.dUserChannelIndicesPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dPortsPtr_);
  gen_layers_ptrs.dPortsPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dMaxPortsPtr_);
  gen_layers_ptrs.dMaxPortsPtr_ = nullptr;

  matxFree(gen_layers_ptrs.dTempBufferPtr_);
  gen_layers_ptrs.dTempBufferPtr_ = nullptr;
  matxFree(gen_layers_ptrs.dTempBufferPtr1_);
  gen_layers_ptrs.dTempBufferPtr1_ = nullptr;
  matxFree(gen_layers_ptrs.dTempBufferPtr2_);
  gen_layers_ptrs.dTempBufferPtr2_ = nullptr;
  matxFree(gen_layers_ptrs.dTempBufferPtr3_);
  gen_layers_ptrs.dTempBufferPtr3_ = nullptr;

  for (int i = 0; i < maxPortsVector_.size(); i++) {
    cudaHostUnregister(maxPortsVector_[i].data());
  }
  maxPortsVector_.clear();

  CUDA_CHECK_LAST_ERROR();
}
