// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "asim.h"
#include "asim.hpp"
#include "asim_common_utils.hpp"
#include "asim_cuphy_pdsch.hpp"
#include "asim_cuphy_pusch.hpp"
#include "py_utils.h"
#include "generate_bmdl_gpu.h"
#include "generate_schedule_gpu.h"
#include "logger.hpp"

#define NVTX_COLOR_BLUE 0x0000FF
#define NVTX_COLOR_GREEN 0x00FF00
#define NVTX_COLOR_RED 0xFF0000

using namespace matx;

/* CUSTOM MATX OPERATORS ***/
namespace aerialsim {

template <typename DataType, typename uegIdxType, typename uidxInUegType>
class randomScheduleMU
    : public BaseOp<randomScheduleMU<DataType, uegIdxType, uidxInUegType>> {
public:
  using matxop = bool;
  using value_type = typename DataType::value_type;
  using shape_type = matx::index_t;
  using self_type = randomScheduleMU<DataType, uegIdxType, uidxInUegType>;

  randomScheduleMU(
      DataType &schedule, uegIdxType &uegIdx, uidxInUegType &uidxInUeg,
      const aerialsim::Associations<
          aerialsim::cidType, aerialsim::uidType>::associations_t &association)
      : schedule_(schedule), uegIdx_(uegIdx), uidxInUeg_(uidxInUeg),
        association_(association) {}

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(schedule_),
          matx::detail::get_operator_capability<Cap>(uegIdx_),
          matx::detail::get_operator_capability<Cap>(uidxInUeg_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t c) {

    int first_uidx = 0;
    for (int i = 0; i < c; i++) {
      first_uidx += association_.nUsersInCell(i);
    }

    int nUegs = ceil(association_.nUsersInCell(c) / 2.0);
    int nPrbs_per_ueg = 273 / nUegs;

    for (int u = 0; u < association_.nUsersInCell(c); u++) {
      int ueg_idx = u / 2;

      schedule_(first_uidx + u, 0) = ueg_idx * nPrbs_per_ueg;
      schedule_(first_uidx + u, 1) = (ueg_idx + 1) * nPrbs_per_ueg;

      uegIdx_(first_uidx + u) = ueg_idx;
      uidxInUeg_(first_uidx + u) = u % 2;

      if (ueg_idx == nUegs - 1) // last ueg
      {
        schedule_(first_uidx + u, 1) = 273;
      }
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return association_.nCells;
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return 1;
  }

private:
  DataType schedule_;
  uegIdxType uegIdx_;
  uidxInUegType uidxInUeg_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t association_;
};

template <typename DataType, typename uegIdxType, typename uidxInUegType>
class randomScheduleSU
    : public BaseOp<randomScheduleSU<DataType, uegIdxType, uidxInUegType>> {
public:
  using matxop = bool;
  using value_type = typename DataType::value_type;
  using shape_type = matx::index_t;
  using self_type = randomScheduleSU<DataType, uegIdxType, uidxInUegType>;

  randomScheduleSU(
      DataType &schedule, uegIdxType &uegIdx, uidxInUegType &uidxInUeg,
      const aerialsim::Associations<
          aerialsim::cidType, aerialsim::uidType>::associations_t &association)
      : schedule_(schedule), uegIdx_(uegIdx), uidxInUeg_(uidxInUeg),
        association_(association) {}
  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(schedule_),
          matx::detail::get_operator_capability<Cap>(uegIdx_),
          matx::detail::get_operator_capability<Cap>(uidxInUeg_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t c) {

    int first_uidx = 0;
    for (int i = 0; i < c; i++) {
      first_uidx += association_.nUsersInCell(i);
    }

    int nUegs = association_.nUsersInCell(c);
    int nPrbs_per_ueg = 273 / nUegs;

    for (int u = 0; u < association_.nUsersInCell(c); u++) {
      int ueg_idx = u;

      uegIdx_(first_uidx + u) = ueg_idx;
      uidxInUeg_(first_uidx + u) = 0;

      schedule_(first_uidx + u, 0) = ueg_idx * nPrbs_per_ueg;
      schedule_(first_uidx + u, 1) = (ueg_idx + 1) * nPrbs_per_ueg;

      if (ueg_idx == nUegs - 1) // last ueg
      {
        schedule_(first_uidx + u, 1) = 273;
      }
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return association_.nCells;
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return 1;
  }

private:
  DataType schedule_;
  uegIdxType uegIdx_;
  uidxInUegType uidxInUeg_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t association_;
};

template <asimMultiUserType_t is_multi_user, typename DataType,
          typename uegIdxType, typename uidxInUegType>
class RandomScheduler {
protected:
  DataType &schedule_;
  uegIdxType &uegIdx_;
  uidxInUegType &uidxInUeg_;
  const aerialsim::Associations<
      aerialsim::cidType, aerialsim::uidType>::associations_t &association_;

public:
  RandomScheduler(
      DataType &schedule, uegIdxType &uegIdx, uidxInUegType &uidxInUeg,
      const aerialsim::Associations<
          aerialsim::cidType, aerialsim::uidType>::associations_t &association)
      : schedule_(schedule), uegIdx_(uegIdx), uidxInUeg_(uidxInUeg),
        association_(association) {}

  void Run(cudaStream_t stream) {
    if constexpr (ASIM_SU_MIMO == is_multi_user) {
      randomScheduleSU(schedule_, uegIdx_, uidxInUeg_, association_)
          .run(stream);
    } else if constexpr (ASIM_MU_MIMO == is_multi_user) {
      randomScheduleMU(schedule_, uegIdx_, uidxInUeg_, association_)
          .run(stream);
    }
  }
};

template <typename chGenerateLayersTensorType, typename uMapType,
          typename userChanneIndicesType, typename scheduleTensorType,
          typename channelType, typename mChCidUidxType>
class setupLayers
    : public BaseOp<setupLayers<chGenerateLayersTensorType, uMapType,
                                userChanneIndicesType, scheduleTensorType,
                                channelType, mChCidUidxType>> {
public:
  using matxop = bool;
  using value_type = typename chGenerateLayersTensorType::value_type;
  using shape_type = matx::index_t;
  using self_type =
      setupLayers<chGenerateLayersTensorType, uMapType, userChanneIndicesType,
                  scheduleTensorType, channelType, mChCidUidxType>;

  setupLayers(
      chGenerateLayersTensorType chGenerateLayersTensor, uMapType uMap,
      userChanneIndicesType userChanneIndices,
      aerialsim::Associations<aerialsim::cidType,
                              aerialsim::uidType>::associations_t associations,
      scheduleTensorType scheduleTensor, channelType channels,
      mChCidUidxType mChCidUidx)
      : chGenerateLayersTensor_(chGenerateLayersTensor), uMap_(uMap),
        userChanneIndices_(userChanneIndices), associations_(associations),
        scheduleTensor_(scheduleTensor), channels_(channels),
        mChCidUidx_(mChCidUidx) {}
  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap,
          matx::detail::get_operator_capability<Cap>(chGenerateLayersTensor_),
          matx::detail::get_operator_capability<Cap>(uMap_),
          matx::detail::get_operator_capability<Cap>(userChanneIndices_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void
  operator()(index_t n, index_t k, index_t ue_panel_i, index_t gnb_panel) {

    uint32_t prb_cnt = 0;
    int u = 0;
    uint32_t prb_num = 0;
    for (; u < associations_.nActiveUsers; u++) {
      prb_num = scheduleTensor_(u, 1) - scheduleTensor_(u, 0);
      if (n < (prb_cnt + prb_num)) {
        break;
      }
      prb_cnt += prb_num;
    }

    uint32_t prb_idx = n - prb_cnt + scheduleTensor_(u, 0);

    int c = mChCidUidx_(u, 0);
    int u_in_ch = mChCidUidx_(u, 1);

    // out

    chGenerateLayersTensor_(n * SUBCARRIERS_PER_PRB + k, ue_panel_i,
                            gnb_panel) =
        channels_[c](u_in_ch, 0, prb_idx * SUBCARRIERS_PER_PRB + k, ue_panel_i,
                     gnb_panel);

    if (ue_panel_i == 0 && gnb_panel == 0)
      uMap_(n * SUBCARRIERS_PER_PRB + k) = u;

    if (k == 0 && ue_panel_i == 0 && gnb_panel == 0) {
      userChanneIndices_(u, 0) =
          prb_cnt * SUBCARRIERS_PER_PRB; // userChanneIndicesOffset
      userChanneIndices_(u, 1) = prb_num * SUBCARRIERS_PER_PRB;
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    // dimension 0 is the total number of allocated PRBs .
    if (i == 0)
      return chGenerateLayersTensor_.Size(0) / SUBCARRIERS_PER_PRB;
    else if (i == 1)
      return SUBCARRIERS_PER_PRB;
    else if (i == 2)
      return chGenerateLayersTensor_.Size(1);
    else if (i == 3)
      return chGenerateLayersTensor_.Size(2);

    return -1;
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return 4;
  }

private:
  // out
  chGenerateLayersTensorType chGenerateLayersTensor_;
  uMapType uMap_;
  userChanneIndicesType userChanneIndices_;
  // in
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t associations_;
  scheduleTensorType scheduleTensor_;
  channelType channels_;
  mChCidUidxType mChCidUidx_;
};

template <typename OutType, typename InType>
class generatePrbMcs : public BaseOp<generatePrbMcs<OutType, InType>> {
public:
  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = generatePrbMcs<OutType, InType>;

  generatePrbMcs(OutType dstTensor, InType srcTensor, uint32_t nLayers)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), nLayers_(nLayers) {}

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(dstTensor_),
          matx::detail::get_operator_capability<Cap>(srcTensor_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()() {
    dstTensor_() = 0;
    for (int i = MCS_LUT_SIZE - 1; i >= 0; i--) {
      if (srcTensor_() > mcs_to_10_percent_ber[nLayers_ - 1][i]) {
        dstTensor_() = i;
        break;
      }
    }
  }

  __MATX_DEVICE__ inline void operator()() {
    operator()<matx::detail::ElementsPerThread::ONE>();
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  InType srcTensor_;
  uint32_t nLayers_;
};

template <typename OutType, typename InType, typename uidPortsType>
class selectPorts : public BaseOp<selectPorts<OutType, InType, uidPortsType>> {
public:
  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = selectPorts<OutType, InType, uidPortsType>;

  selectPorts(OutType dstTensor, InType srcTensor, uidPortsType uidPorts)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), uidPorts_(uidPorts) {}
  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(dstTensor_),
          matx::detail::get_operator_capability<Cap>(srcTensor_),
          matx::detail::get_operator_capability<Cap>(uidPorts_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx, index_t x, index_t y) {
    if (uidPorts_(idx, x, y) != -1) {
      dstTensor_(idx, x, y) = srcTensor_(idx, uidPorts_(idx, x, y));
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  InType srcTensor_;
  uidPortsType uidPorts_;
};

template <typename UserLayersType, typename UserNLayerType,
          typename UserPortType, typename SelectedLayersType,
          typename PortsType, typename UidxInTotal2UidxInActiveType>
class getUserLayersAndPorts
    : public BaseOp<getUserLayersAndPorts<
          UserLayersType, UserNLayerType, UserPortType, SelectedLayersType,
          PortsType, UidxInTotal2UidxInActiveType>> {
public:
  using matxop = bool;
  using value_type = typename UserLayersType::value_type;
  using shape_type = matx::index_t;
  using self_type =
      getUserLayersAndPorts<UserLayersType, UserNLayerType, UserPortType,
                            SelectedLayersType, PortsType,
                            UidxInTotal2UidxInActiveType>;

  getUserLayersAndPorts(
      UserLayersType userLayers, UserNLayerType userNLayer,
      UserPortType userPorts,
      aerialsim::Associations<aerialsim::cidType,
                              aerialsim::uidType>::associations_t association,
      SelectedLayersType selectedLayers, PortsType ports,
      UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive)
      : userLayers_(userLayers), userNLayer_(userNLayer), userPorts_(userPorts),
        association_(association), selectedLayers_(selectedLayers),
        ports_(ports), uidxInTotal2UidxInActive_(uidxInTotal2UidxInActive) {}
  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(userLayers_),
          matx::detail::get_operator_capability<Cap>(userNLayer_),
          matx::detail::get_operator_capability<Cap>(userPorts_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void
  operator()(index_t idx) { // user idx in associations

    if (!association_.activeIndicator(idx))
      return;

    int cidx = association_.parentCidxPerUser(idx);
    int uidx_in_cidx = association_.uidx_in_cidx(idx);

    int uidxInActive = uidxInTotal2UidxInActive_(idx);

    int layer_count = dLayerCountsMap[selectedLayers_(uidxInActive)];
    int layer_mask =
        dLayerMapBitMasks[layer_count - 1]
                         [selectedLayers_(uidxInActive) -
                          (layer_count - 1) * MAX_N_MASKS_PER_SELECTION];

    userNLayer_[cidx](uidx_in_cidx) = layer_count;

    int cnt = 0;
    for (int l = 0; l < NLAYERS; l++) {
      if ((layer_mask >> l) & 1) {
        userLayers_[cidx](uidx_in_cidx, cnt) = l;
        cnt++;
      }
      if (cnt >= layer_count)
        break;
    }

    int p = 0;
    for (int portIdx = 0; portIdx < ports_.Size(1); portIdx++) {
      if (ports_(uidxInActive, portIdx) != -1) {
        userPorts_[cidx](uidx_in_cidx, p) = portIdx;
        p++;
      }
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return association_.nTotalAssociatedUsers;
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return SelectedLayersType::Rank();
  }

private:
  UserLayersType userLayers_; // out
  UserNLayerType userNLayer_;
  UserPortType userPorts_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t
      association_; // in
  SelectedLayersType selectedLayers_;
  PortsType ports_;
  UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive_;
};

// Split version of getUserLayersAndPorts to stay within the 4096B CUDA kernel
// parameter limit. Use getUserLayers + getUserPorts as two separate .run()
// calls.
template <typename UserLayersType, typename UserNLayerType,
          typename SelectedLayersType, typename UidxInTotal2UidxInActiveType>
class getUserLayers
    : public BaseOp<
          getUserLayers<UserLayersType, UserNLayerType, SelectedLayersType,
                        UidxInTotal2UidxInActiveType>> {
public:
  using matxop = bool;
  using value_type = typename UserLayersType::value_type;
  using shape_type = matx::index_t;

  getUserLayers(
      UserLayersType userLayers, UserNLayerType userNLayer,
      aerialsim::Associations<aerialsim::cidType,
                              aerialsim::uidType>::associations_t association,
      SelectedLayersType selectedLayers,
      UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive)
      : userLayers_(userLayers), userNLayer_(userNLayer),
        association_(association), selectedLayers_(selectedLayers),
        uidxInTotal2UidxInActive_(uidxInTotal2UidxInActive) {}

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(userLayers_),
          matx::detail::get_operator_capability<Cap>(userNLayer_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx) {
    if (!association_.activeIndicator(idx))
      return;

    int cidx = association_.parentCidxPerUser(idx);
    int uidx_in_cidx = association_.uidx_in_cidx(idx);
    int uidxInActive = uidxInTotal2UidxInActive_(idx);

    int layer_count = dLayerCountsMap[selectedLayers_(uidxInActive)];
    int layer_mask =
        dLayerMapBitMasks[layer_count - 1]
                         [selectedLayers_(uidxInActive) -
                          (layer_count - 1) * MAX_N_MASKS_PER_SELECTION];

    userNLayer_[cidx](uidx_in_cidx) = layer_count;

    int cnt = 0;
    for (int l = 0; l < NLAYERS; l++) {
      if ((layer_mask >> l) & 1) {
        userLayers_[cidx](uidx_in_cidx, cnt) = l;
        cnt++;
      }
      if (cnt >= layer_count)
        break;
    }
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return association_.nTotalAssociatedUsers;
  }
  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return SelectedLayersType::Rank();
  }

private:
  UserLayersType userLayers_;
  UserNLayerType userNLayer_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t association_;
  SelectedLayersType selectedLayers_;
  UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive_;
};

template <typename UserPortType, typename PortsType,
          typename UidxInTotal2UidxInActiveType>
class getUserPorts
    : public BaseOp<
          getUserPorts<UserPortType, PortsType, UidxInTotal2UidxInActiveType>> {
public:
  using matxop = bool;
  using value_type = typename UserPortType::value_type;
  using shape_type = matx::index_t;

  getUserPorts(
      UserPortType userPorts,
      aerialsim::Associations<aerialsim::cidType,
                              aerialsim::uidType>::associations_t association,
      PortsType ports, UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive)
      : userPorts_(userPorts), association_(association), ports_(ports),
        uidxInTotal2UidxInActive_(uidxInTotal2UidxInActive) {}

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(userPorts_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx) {
    if (!association_.activeIndicator(idx))
      return;

    int cidx = association_.parentCidxPerUser(idx);
    int uidx_in_cidx = association_.uidx_in_cidx(idx);
    int uidxInActive = uidxInTotal2UidxInActive_(idx);

    int p = 0;
    for (int portIdx = 0; portIdx < ports_.Size(1); portIdx++) {
      if (ports_(uidxInActive, portIdx) != -1) {
        userPorts_[cidx](uidx_in_cidx, p) = portIdx;
        p++;
      }
    }
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return association_.nTotalAssociatedUsers;
  }
  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return UidxInTotal2UidxInActiveType::Rank();
  }

private:
  UserPortType userPorts_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t association_;
  PortsType ports_;
  UidxInTotal2UidxInActiveType uidxInTotal2UidxInActive_;
};

/* END CUSTOM MATX OPERATORS ***/

/**
Generates Associations given config

@param streamEvents size of cells
*/

class PrepareDl {
public:
  using FiltersType = aerialsim::Filters<int>;
  using BeamformersTypeGNB = aerialsim::Beamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, gNB, DL>;
  using BeamformersTypeUE = aerialsim::Beamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, UE, DL>;
  // using BeamformersTypeTemp =
  // aerialsim::Beamformers<aerialsim::BeamformersValueType,
  // aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>;

  using complex = aerialsim::ChannelsValueType;

  PrepareDl() : m_LinearAlloc(MAX_TB_SIZE + MAX_XTF_SIZE) {}

  PrepareDl(const py::object &cuphyStatPrms, uint64_t cuStream)
      : m_LinearAlloc(MAX_TB_SIZE + MAX_XTF_SIZE) {
    MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);
    setPuschStatsPrms(cuphyStatPrms, (cudaStream_t)cuStream);
  }

  PrepareDl(const PrepareDl &) = delete;           // delete copy constructor
  PrepareDl(PrepareDl &&) = delete;                // delete move constructor
  PrepareDl operator=(const PrepareDl &) = delete; // delete assignment operator
  PrepareDl operator=(PrepareDl &&) = delete;      // delete move operator

  ASIM_EXPORT
  ~PrepareDl() { cleanUp(); };

  ASIM_EXPORT
  void setPuschStatsPrms(const py::object &cuphyStatPrms,
                         cudaStream_t cuStream) {
    asim_cuphy::getPuschStatPrmsFromPython(cuphyStatPrms, cuphy_pusch_pipeline,
                                           cuStream);
  }

  ASIM_EXPORT
  void init(const Config &cfg, // const cuphyPuschStatPrms_t & puschStatPrms,
            uint32_t filterSize, std::vector<int> &cids,
            uint32_t maxTotalCellsSupported, uint32_t maxTotalUsersSupported,
            uint32_t maxTotalUsersPerCellSupported, uint32_t maxNChannels,
            uint32_t maxNChannelsInterf);

  ASIM_EXPORT
  void be_ctrl_init(const Config &cfg, uint32_t filterSize,
                    std::vector<int> &cids, uint32_t maxTotalCellsSupported,
                    uint32_t maxTotalUsersSupported,
                    uint32_t maxTotalUsersPerCellSupported,
                    uint32_t maxNChannels, uint32_t maxNChannelsInterf);

  void ASIM_EXPORT loadInput(const FiltersType &filter);

  void ASIM_EXPORT loadInput(const std::vector<int> &cids_filter,
                             const std::vector<std::vector<int>> &uids_filter,
                             const py::dict &gpuFilters, const int fs);

  ASIM_EXPORT
  void setup(uint32_t nCells);

  ASIM_EXPORT
  auto getChannels() { return channels_; }

  ASIM_EXPORT
  aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                      aerialsim::CfrType::BE> &
  prerun(const std::vector<int> &cids_filter,
         const std::vector<std::vector<int>> &uids_filter,
         const std::vector<int> &uids, uint32_t filterSize);

  /// return new updated_associations by schedule
  ASIM_EXPORT
  aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
  run(const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      const std::vector<int> &cids_filter,
      const std::vector<std::vector<int>> &uids_filter,
      const std::vector<int> &uids, uint32_t slot, uint32_t filterSize,
      const aerialsim::Schedule<int> &schedule_from_python,
      asimBeamformingMethod_t bf_type, const std::string &svd_algo,
      uint32_t svd_iterations, bool disableNoise = true,
      bool disableInt = false, bool copyXtfToCpu = false,
      asimSchedulerMode_t schedulerMode = PYTHON_SCHEDULER, // python scheduler
      bool is_mu = false,
      bfGrpLevel_t bfGrpLevel = bfGrpLevel_t::SUBCARRIER_LEVEL);

  // freq and associations
  ASIM_EXPORT void initGenFreqTd(uint32_t nChannels, uint32_t gnbPanelNH,
                                 uint32_t gnbPanelNV, uint32_t uePanelNH,
                                 uint32_t uePanelNV, uint32_t cp,
                                 uint32_t fftSize, uint32_t subcarriers,
                                 uint32_t filterSize, uint32_t nSamples,
                                 uint32_t nUsers, uint32_t nCids);
  ASIM_EXPORT void ofdmModGpu(uint32_t cp, uint32_t fftSize,
                              uint32_t subcarriers);
  ASIM_EXPORT void cleanUpTd();

  /// This method populates channels_ - now returns channels_
  ASIM_EXPORT std::vector<aerialsim::Channels<aerialsim::ChannelsValueType, int,
                                              int, aerialsim::CfrType::BE>> &
  runGenFreqTd(const std::vector<int> &cids_filter,
               const std::vector<std::vector<int>> &uids_filter,
               uint32_t filterSize, int nCids);
  pybind11::array_t<std::complex<float>>
      ASIM_EXPORT getFreqChannels(int nChannels, bool is_td);

  ASIM_EXPORT
  std::vector<uint32_t> &getAssociations();

  // void ASIM_EXPORT generate_cir_from_cfr(const std::vector<int> & cids,
  // Filters<cidType> & CIRs,
  //                           const Channels<ChannelsValueType, cidType,
  //                           uidType, BE> & CFRs);

  void ASIM_EXPORT runRandomSchedule(
      const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                aerialsim::CfrType::BE> &channels,
      aerialsim::Schedule<int> &schedule_tmp,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      asimMultiUserType_t is_multi_user);

  template <typename BeamformersType>
  void ASIM_EXPORT runSinrAndMcs(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                          aerialsim::CfrType::BE> &channels,
      const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                              aerialsim::LayersValueType> &layers,
      const aerialsim::Schedule<int> &schedule,
      const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                             aerialsim::PortsValueType> &ports,
      const BeamformersType &beamformers, uint32_t slot, uint32_t filterSize,
      bool zf_svd = false); // zero-forcing bf default)

  void ASIM_EXPORT syncCells(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations);
  ASIM_EXPORT pybind11::array_t<std::complex<float>> getOutputSignals(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      bool is_svd);
  auto ASIM_EXPORT getSinrss() { return sinrs_[0].toPython(); }
  auto ASIM_EXPORT getMcss() { return mcss_[0].toPython(); }
  pybind11::array_t<std::complex<float>> ASIM_EXPORT getXtf(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations);
  std::vector<uint32_t> ASIM_EXPORT getRateMatchingOutput(int cell);
  std::vector<uint8_t> ASIM_EXPORT getTbInput(int cell);

  template <int RANK>
  int ASIM_EXPORT dump_tensor(std::string ofile,
                              matx::tensor_t<complex, RANK> &tensor);

  ASIM_EXPORT
  void cleanUp();

  template <typename BeamformersType>
  void ASIM_EXPORT applyBFgNB(
      matx::tensor_t<complex, 4> mBtxFdSignal, // output, beamformed xtf signal
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      BeamformersType &beamformers,
      matx::tensor_t<complex, 4> &mTxSignals // input xtf signal
  );

  void ASIM_EXPORT demodulateGpuBatch(
      matx::tensor_t<complex, 4> &mRxSignal, // output
      matx::tensor_t<complex, 4> &mRxTdSignal,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      bool disableNoise);

  void ASIM_EXPORT modulateAndConvGpuList(
      matx::tensor_t<complex, 4> &mRxTdSignal,  //  output
      matx::tensor_t<complex, 4> &mBtxFdSignal, // beamformed xtf
      matx::tensor_t<aerialsim::LayersValueType, 1> &userLayers,
      matx::tensor_t<aerialsim::FiltersValueType, 6> &filter, int filterSize,
      uint32_t start, uint32_t end, uint32_t cellIdInterf, uint32_t cellId,
      float tx_power_dbm);

  void ASIM_EXPORT prepare_dl_chanemu(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &updated_associations,
      const FiltersType filters, const aerialsim::Schedule<int> &schedule,
      aerialsim::Beamformers<
          aerialsim::BeamformersValueType,
          aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, gNB,
          DL> &beamformers,
      const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                              aerialsim::LayersValueType> &layers,
      const int filterSize, const asimBeamformingMethod_t bf_type,
      const bool disableInt, const bool disableNoise,
      const bool copyXtfToCpu = 0);

  void ASIM_EXPORT prepareTB(std::vector<uint8_t *> &tbBuffer, uint32_t slot);

  ASIM_EXPORT
  pybind11::array_t<int> getSchedule();

  // layers
  void ASIM_EXPORT initGenerateLayers(uint32_t nChannels, uint32_t subcarriers,
                                      uint32_t uePanelEl, uint32_t gnbPanelEl,
                                      uint32_t maxUsers, uint32_t maxCids,
                                      uint32_t nStreams);
  void ASIM_EXPORT runGenerateLayers(matx::tensor_t<int, 2> &mSchedule,
                                     matx::tensor_t<uint32_t, 1> &mNUsersInPrb,
                                     matx::tensor_t<uint32_t, 2> &mCidIndices,
                                     uint32_t n, uint32_t nCids,
                                     uint32_t nUsers, uint32_t subcarriers,
                                     float condThreshold, uint32_t stream);
  void ASIM_EXPORT cleanUpGenerateLayers();
  py::dict ASIM_EXPORT getSelectedLayers();
  py::dict ASIM_EXPORT getPorts();
  ASIM_EXPORT std::vector<uint32_t> &getMaxPorts(uint32_t stream);
  ASIM_EXPORT const pybind11::array_t<
      matx::detail::matx_convert_complex_type<BeamformersTypeGNB::value_type>>
  getBeamformers();
  ASIM_EXPORT const pybind11::array_t<
      matx::detail::matx_convert_complex_type<BeamformersTypeUE::value_type>>
  getBeamformersUe();

  ASIM_EXPORT std::vector<std::vector<std::complex<float>>> &getV();
  ASIM_EXPORT std::vector<std::vector<std::complex<float>>> &getU();
  ASIM_EXPORT std::vector<std::vector<float>> &getS();
  ASIM_EXPORT std::vector<std::vector<float>> &getUeSnrs();
  ASIM_EXPORT std::vector<std::vector<float>> &getUeSnrsSVD();
  pybind11::array_t<std::complex<float>> ASIM_EXPORT getRxSignalAfterSvdBf(
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations);

  asim_cuphy::PdschPipeline cuphy_pdsch_pipeline = asim_cuphy::PdschPipeline();
  asim_cuphy::PuschPipeline cuphy_pusch_pipeline = asim_cuphy::PuschPipeline();
  // void print_assoc(const aerialsim::Associations<aerialsim::cidType,
  // aerialsim::uidType> & associations);
  void ASIM_EXPORT be_ctrl_print_results(
      const char *dir, const uint32_t batch, const uint32_t slot,
      asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
      asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      asim_cuphy::_puschDataOutBuffers &dataOut,
      const std::vector<uint32_t> &cids_be_ui_mapping,
      const std::vector<uint32_t> &uids_be_ui_mapping);
  void print_results(
      asim_cuphy::getCuphyPdschApi &asimPdschCuphyApi,
      asim_cuphy::getCuphyPuschApi &asimPuschCuphyApi,
      const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
          &associations,
      asim_cuphy::_puschDataOutBuffers &dataOut, uint16_t cuphyRxAnt);
  void check_mem(std::string str = "") {
    size_t free_byte;
    size_t total_byte;
    auto result = cudaMemGetInfo(&free_byte, &total_byte);
    if (result == cudaSuccess) {
      std::cout << str << "  Free: " << free_byte / 1024.0 / 1024.0 / 1024.0
                << " (GB) "
                << "Total: " << total_byte / 1024.0 / 1024.0 / 1024.0 << " (GB)"
                << std::endl;
    }
  };

  asim::seed_generator<uint64_t> seed_{0};

  cuphy::type_traits<CUPHY_C_16F>::type *dOutputDataPtr_ = nullptr;
  std::vector<cudaStream_t> streams_;
  // bmdl
  GenerateBmdl bmdl;
  cuphy::type_traits<CUPHY_C_32F>::type *hOutputDataPtr_ = nullptr;
  std::vector<cuphyTensorPrm_t> output_data_tensor_prm;
  cuphy::linear_alloc<128U, cuphy::device_alloc> m_LinearAlloc;
  complex *dTxSignalsPtr_ = nullptr;
  std::vector<aerialsim::Beamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, gNB, DL>>
      beamformers_;
  std::vector<aerialsim::Beamformers<
      aerialsim::BeamformersValueType,
      aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>, UE, DL>>
      beamformersUe_;

private:
  std::vector<FiltersType> filters_;
  std::vector<aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                  aerialsim::CfrType::BE>>
      channels_;
  // aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
  // associations_;
  std::vector<aerialsim::Schedule<int>> schedule_;
  std::vector<aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                aerialsim::LayersValueType>>
      layers_;
  std::vector<aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                               aerialsim::PortsValueType>>
      ports_;

  std::vector<aerialsim::Sinrs<int, aerialsim::SinrsValueType>> sinrs_;
  std::vector<aerialsim::Mcss<int, aerialsim::McssValueType>> mcss_;

  aerialsim::Config config_;
  std::vector<cudaEvent_t> streamEvents_;
  std::vector<std::complex<float>> resultDemodulate_;
  std::complex<float> *resultPtr_ = nullptr;
  complex *dTxTdSignalPtr_ = nullptr;
  complex *dRxTdSignalPtr_ = nullptr;
  complex *dTempBufferPtr_ = nullptr;
  complex *dTempBufferPtr1_ = nullptr;
  complex *dTempBufferPtr2_ = nullptr;
  complex *dSubFramesPtr_ = nullptr;

  complex *dTxSignalsBeforeSVDPtr_ = nullptr;
  complex *dBtxFdSignalPtr_ = nullptr;
  uint32_t maxTotalUsersSupported_ = 0;
  uint32_t tempBufferCellOffset_ = 0;
  cudaEvent_t matMulEndEvent_ = 0;

  float *dSinrsPtr_ = nullptr;
  float *dSignalPowerPtr_ = nullptr;
  float *dInterfPowerPtr_ = nullptr;
  int *dPortsPtr_ = nullptr;
  complex *dBeamformersDlUePtr_ = nullptr;
  uint32_t beamformersCellOffset_ = 0;
  uint32_t mcssStreamOffset_ = 0;

  // gen freq
  struct _gen_freq_ptrs {
    complex *dModSymbolPtr_ = nullptr;
    complex *dSymbolPtr_ = nullptr;
    complex *dConvPtr_ = nullptr;
    complex *dFFTPtr_ = nullptr;
    complex *dFFTShiftPtr_ = nullptr;
    complex *dDemSymbolPtr_ = nullptr;

    float *dFrequenciesPtr_ = nullptr;
    float *dTauPtr_ = nullptr;
    float *dMatMul1FloatPtr_ = nullptr;
    complex *dMatMul1Ptr_ = nullptr;
    complex *dMatMul2Ptr_ = nullptr;
    complex *dMatMul3DPtr_ = nullptr;
    uint32_t *dUserChannelIndicesPtr_ = nullptr;
    uint32_t *dAssociationsPtr_ = nullptr;
    uint32_t *dChannelCidsPtr_ = nullptr;
    float *dTempBufferPtr_ = nullptr;
  } gen_freq_ptrs;

  std::vector<std::complex<float>> channelsVector_;
  std::vector<uint32_t> associationsVector_;

  // layers

  std::vector<std::vector<uint32_t>> maxPortsVector_;
  struct _gen_layers_ptrs // FIXME: to optimize, combine... remove...
  {
    complex *dHPtr_ = nullptr;
    float *dBufferCondPtr_ = nullptr;
    uint32_t *dCandidateSelectionsPtr_ = nullptr;
    uint32_t *dSelectedLayersPtr_ = nullptr;
    uint32_t *dUMapPtr_ = nullptr;
    uint32_t *dUserChannelIndicesPtr_ = nullptr;
    uint32_t *dOptionsPtr_ = nullptr;
    int32_t *dPortsPtr_ = nullptr;
    int32_t *dMaxPortsPtr_ = nullptr;
    // uint32_t *dSchedulePtr_ = nullptr;

    complex *dTempBufferPtr_ = nullptr;
    complex *dTempBufferPtr1_ = nullptr;
    complex *dTempBufferPtr2_ = nullptr;
    complex *dTempBufferPtr3_ = nullptr;

    uint32_t nStreams_;
    uint32_t hStreamOffset_;
    uint32_t optionsStreamOffset_;
    uint32_t bufferCondStreamOffset_;
    uint32_t candidateSelectionsStreamOffset_;
    uint32_t selectedLayersStreamOffset_;
    uint32_t uMapStreamOffset_;
    uint32_t nUsersInPrbStreamOffset_;
    uint32_t userChannelIndicesStreamOffset_;
    uint32_t tempBufferStreamOffset_;
    uint32_t portsStreamOffset_;
    uint32_t maxPortsStreamOffset_;
    uint32_t cidIndicesStreamOffset_;
    uint32_t scheduleStreamOffset_;
  } gen_layers_ptrs;

  // cuphy
  std::vector<uint8_t *> dTbBufferPtr_;
};

} // namespace aerialsim
