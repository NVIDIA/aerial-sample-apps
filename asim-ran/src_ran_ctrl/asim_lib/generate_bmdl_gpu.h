// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef GENERATE_BMDL_GPU_H
#define GENERATE_BMDL_GPU_H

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

#include "asim.hpp"
#include "asim_common_utils.hpp"
#include "bm_utils.hpp"

using namespace matx;

int constexpr NVTX_COLOR_BLUE = 0x0000FF;
int constexpr NVTX_COLOR_GREEN = 0x00FF00;
int constexpr NVTX_COLOR_RED = 0xFF0000;

namespace aerialsim {

namespace generate_bmdl {

// assign beamformer weights for no precoding case
// "identity matrix" beamformer but considering ports and power normalization
// e.g. ports = [0, 2], ru_ant = 4, max_ports = 8, then
// beamformer = [[1/sqrt(2), 0, 0,         0, 0, 0, 0, 0],
//               [0,         0, 1/sqrt(2), 0, 0, 0, 0, 0],
//               [0,         0, 0,         0, 0, 0, 0, 0],
//               [0,         0, 0,         0, 0, 0, 0, 0]]
// (for all subcarriers)
template <typename OutBeamformerType, typename InLayerType,
          typename InUidPortsType>
class noPrecWithPorts
    : public BaseOp<
          noPrecWithPorts<OutBeamformerType, InLayerType, InUidPortsType>> {
public:
  noPrecWithPorts(OutBeamformerType &outBeamformer, InLayerType &inLayer,
                  InUidPortsType &inUidPorts)
      : outBeamformer_(outBeamformer), inLayer_(inLayer),
        inUidPorts_(inUidPorts) {}

  using matxop = bool;
  using value_type = typename OutBeamformerType::value_type;
  using shape_type = matx::index_t;
  using self_type =
      noPrecWithPorts<OutBeamformerType, InLayerType, InUidPortsType>;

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
          matx::detail::get_operator_capability<Cap>(outBeamformer_),
          matx::detail::get_operator_capability<Cap>(inLayer_),
          matx::detail::get_operator_capability<Cap>(inUidPorts_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t sc_idx,
                                         matx::index_t ru_ant_idx,
                                         matx::index_t port_idx) {

    int prb_idx = sc_idx / SUBCARRIERS_PER_PRB;
    int total_layer = inLayer_(prb_idx);
    int layer_idx = ru_ant_idx; // use the first layer antennas
    typename OutBeamformerType::value_type result = 0;
    if (layer_idx < total_layer) {
      // uidPorts_: [nPrb, maxUesPerPrb_, dlGnbLayers_]
      int ue_idx = 0; // single UE per PRB for no precoding case
      int port = inUidPorts_(prb_idx, ue_idx, layer_idx);
      if (port_idx == port) {
        result = 1.0 / sqrt(total_layer);
      }
    }
    outBeamformer_(sc_idx, ru_ant_idx, port_idx) = result;
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return outBeamformer_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutBeamformerType::Rank();
  }

private:
  OutBeamformerType outBeamformer_;
  InLayerType inLayer_;
  InUidPortsType inUidPorts_;
};

template <typename OutType, typename TotalLayersType, typename BeamgroupsType>
class diagPad
    : public BaseOp<diagPad<OutType, TotalLayersType, BeamgroupsType>> {
public:
  diagPad(OutType &tensor, TotalLayersType &total_layers_per_prb,
          BeamgroupsType &beamgroups, float rho)
      : tensor_(tensor), total_layers_per_prb_(total_layers_per_prb),
        beamgroups_(beamgroups), rho_(rho) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = diagPad<OutType, TotalLayersType, BeamgroupsType>;

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(tensor_),
          matx::detail::get_operator_capability<Cap>(total_layers_per_prb_),
          matx::detail::get_operator_capability<Cap>(beamgroups_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    if (x == y && x >= static_cast<matx::index_t>(total_layers_per_prb_(
                           beamgroups_(idx, 0) / SUBCARRIERS_PER_PRB)))
      tensor_(idx, x, y) = {1.0, 0};

    // regularized ZF
    if (x == y) {
      tensor_(idx, x, y) += rho_;
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return tensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType tensor_;
  const TotalLayersType total_layers_per_prb_;
  const BeamgroupsType beamgroups_;
  const float rho_;
};

template <typename OutType, typename InType, typename IndexType,
          typename BeamgroupsType>
class extractColsAndClone
    : public BaseOp<
          extractColsAndClone<OutType, InType, IndexType, BeamgroupsType>> {
public:
  extractColsAndClone(OutType &dstTensor, InType &srcTensor, IndexType &indices,
                      BeamgroupsType &beamgroups, int subcarriers_per_group)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), indices_(indices),
        beamgroups_(beamgroups), subcarriers_per_group_(subcarriers_per_group) {
  }

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type =
      extractColsAndClone<OutType, InType, IndexType, BeamgroupsType>;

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
          matx::detail::get_operator_capability<Cap>(indices_),
          matx::detail::get_operator_capability<Cap>(beamgroups_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    auto max_layer = indices_.Size(1);
    if (y >= max_layer) {
      return;
    }

    if (indices_(idx, y) != -1) {
      int group_idx = -1;
      if constexpr ((std::is_same<
                        BeamgroupsType,
                        BeamformingScLevelGroups<
                            cidType, Associations<cidType, uidType>>>::value) ||
                    (std::is_same<
                        BeamgroupsType,
                        BeamformingPrbgLevelGroups<
                            cidType, Associations<cidType, uidType>>>::value)) {
        group_idx = idx / subcarriers_per_group_;
      } else { // group size are different
        for (int i = 0; i < beamgroups_.Size(0); i++) {
          if (idx >= beamgroups_(i, 0) && idx < beamgroups_(i, 1)) {
            group_idx = i;
          }
        }
      }
      dstTensor_(idx, x, indices_(idx, y)) = srcTensor_(group_idx, x, y);
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  const InType srcTensor_;
  const IndexType indices_;
  const BeamgroupsType beamgroups_;
  const int subcarriers_per_group_;
};

template <typename OutType, typename InType, typename uidPortsType>
class selectEnergy
    : public BaseOp<selectEnergy<OutType, InType, uidPortsType>> {
public:
  selectEnergy(OutType dstTensor, InType srcTensor, uidPortsType uidPorts)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), uidPorts_(uidPorts) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = selectEnergy<OutType, InType, uidPortsType>;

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

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    if (uidPorts_(idx, x, y) != -1) {
      dstTensor_(idx, x, y) = srcTensor_(idx, uidPorts_(idx, x, y));
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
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

template <typename OutType, typename InType, typename MinType>
class selectDivEMin2 : public BaseOp<selectDivEMin2<OutType, InType, MinType>> {
public:
  selectDivEMin2(OutType dstTensor, InType srcTensor, MinType eMins)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), eMins_(eMins) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = selectDivEMin2<OutType, InType, MinType>;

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
          matx::detail::get_operator_capability<Cap>(eMins_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t x, matx::index_t y) {
    if (eMins_(x) < 0) {
      dstTensor_(x, y) = dstTensor_(x, y) / srcTensor_(x);
    } else
      dstTensor_(x, y) = dstTensor_(x, y);
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  InType srcTensor_;
  MinType eMins_;
};

template <typename OutType, typename InType, typename NType>
class filterLayersPow2
    : public BaseOp<filterLayersPow2<OutType, InType, NType>> {
public:
  filterLayersPow2(OutType outTensor, InType inTensor, NType nTensor)
      : outTensor_(outTensor), inTensor_(inTensor), nTensor_(nTensor) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = filterLayersPow2<OutType, InType, NType>;

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(outTensor_),
          matx::detail::get_operator_capability<Cap>(inTensor_),
          matx::detail::get_operator_capability<Cap>(nTensor_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t y) {
    if (y < nTensor_(idx / SUBCARRIERS_PER_PRB))
      outTensor_(idx, y) = inTensor_(idx, y) * inTensor_(idx, y);
    else
      outTensor_(idx, y) = 0;
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return outTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType outTensor_;
  InType inTensor_;
  NType nTensor_;
};

template <typename OutType, typename InType, typename NType>
class filterLayers : public BaseOp<filterLayers<OutType, InType, NType>> {
public:
  filterLayers(OutType outTensor, InType inTensor, NType nTensor)
      : outTensor_(outTensor), inTensor_(inTensor), nTensor_(nTensor) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = filterLayers<OutType, InType, NType>;

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(outTensor_),
          matx::detail::get_operator_capability<Cap>(inTensor_),
          matx::detail::get_operator_capability<Cap>(nTensor_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    if (y < nTensor_(idx / SUBCARRIERS_PER_PRB))
      outTensor_(idx, x, y) = inTensor_(idx, x, y);
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return outTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType outTensor_;
  InType inTensor_;
  NType nTensor_;
};

template <typename OutType, typename InType, typename UidPortsType>
class selectCols : public BaseOp<selectCols<OutType, InType, UidPortsType>> {
public:
  selectCols(OutType dstTensor, InType srcTensor, UidPortsType uidPorts)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), uidPorts_(uidPorts) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = selectCols<OutType, InType, UidPortsType>;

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

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    auto uidPortVal = uidPorts_(idx / SUBCARRIERS_PER_PRB, 0, y);
    if (uidPortVal != Ports<cidType, uidType, PortsValueType>::INVALID) {
      dstTensor_(idx, x, uidPortVal) = (srcTensor_(idx, x, y));
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  InType srcTensor_;
  UidPortsType uidPorts_;
};

template <typename OutType, typename InType, typename UidPortsType>
class mulCols : public BaseOp<mulCols<OutType, InType, UidPortsType>> {
public:
  mulCols(OutType dstTensor, InType srcTensor, UidPortsType uidPorts)
      : dstTensor_(dstTensor), srcTensor_(srcTensor), uidPorts_(uidPorts) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = matx::index_t;
  using self_type = mulCols<OutType, InType, UidPortsType>;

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

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t idx, matx::index_t x,
                                         matx::index_t y) {
    auto max_layer = uidPorts_.Size(2);
    for (int i = 0; i < srcTensor_.Size(1); i++) {
      if (y < max_layer && uidPorts_(idx / SUBCARRIERS_PER_PRB, i, y) != -1) {
        dstTensor_(idx, x, uidPorts_(idx / SUBCARRIERS_PER_PRB, i, y)) *=
            sqrt(srcTensor_(idx / SUBCARRIERS_PER_PRB, i));
      }
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return dstTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  OutType dstTensor_;
  InType srcTensor_;
  UidPortsType uidPorts_;
};

template <typename BeamformerType, typename uidPortsType>
class equalPowerAlloc
    : public BaseOp<equalPowerAlloc<BeamformerType, uidPortsType>> {
public:
  equalPowerAlloc(BeamformerType &beamformers, uidPortsType &uidPorts)
      : beamformers_(beamformers), uidPorts_(uidPorts) {}

  using matxop = bool;
  using value_type = typename BeamformerType::value_type;
  using shape_type = matx::index_t;
  using self_type = equalPowerAlloc<BeamformerType, uidPortsType>;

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
          matx::detail::get_operator_capability<Cap>(beamformers_),
          matx::detail::get_operator_capability<Cap>(uidPorts_));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t k, matx::index_t x,
                                         matx::index_t y) {
    int prb_idx = k / SUBCARRIERS_PER_PRB;
    int nUe = 0;
    int nLayer = 0;
    // uidPorts: [nPrb, maxUesPerPrb_, dlGnbLayers_]
    for (int u = 0; u < uidPorts_.Size(1); u++) {
      int u_nLayer = 0; // layer number for this UE
      bool same_ue = 0;
      for (int l = 0; l < uidPorts_.Size(2); l++) {
        if (uidPorts_(prb_idx, u, l) >= 0) {
          u_nLayer++;
        }
        if (uidPorts_(prb_idx, u, l) == y) {
          same_ue = 1;
        }
      }
      if (same_ue == 1)
        nLayer = u_nLayer;
      if (u_nLayer > 0)
        nUe++;
    }

    if (nLayer > 0) {
      float power = sqrt(1.0 / nUe / nLayer);
      beamformers_(k, x, y) *= power;
    }
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(int i) const {
    return beamformers_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return BeamformerType::Rank();
  }

private:
  BeamformerType beamformers_;
  uidPortsType uidPorts_;
};

} // namespace generate_bmdl

class GenerateBmdl {
public:
  using complex = aerialsim::ChannelsValueType;
  GenerateBmdl() = default;
  GenerateBmdl(const GenerateBmdl &) = delete; // delete copy constructor
  GenerateBmdl(GenerateBmdl &&) = delete;      // delete move constructor
  GenerateBmdl
  operator=(const GenerateBmdl &) = delete; // delete assignment operator
  GenerateBmdl operator=(GenerateBmdl &&) = delete; // delete move operator
  ~GenerateBmdl() { cleanUp(); };

  void init(uint32_t nCell, uint32_t maxNChannels, uint32_t subcarriers,
            uint32_t gnbPanelEl, uint32_t dlGnbLayers, uint32_t uePanelEl,
            uint32_t dlUeLayers, uint32_t maxUesPerPrb, float bw, float ueNf,
            std::vector<cudaStream_t> streams);

  void ASIM_EXPORT
  setup(const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                                aerialsim::LayersValueType> &layers,
        const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                               aerialsim::PortsValueType> &ports,
        const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                  aerialsim::CfrType::BE> &channels,
        matx::tensor_t<int, 2> &mChCidUidx_for_bmdl,
        const matx::tensor_t<int, 3> &h_prbsTensor,
        const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
            &associations_,
        const asimBeamformingMethod_t BF);

  template <typename BeamformersType, typename beamgroupType>
  void runZF(const Config &config,
             const aerialsim::Associations<aerialsim::cidType,
                                           aerialsim::uidType> &associations_,
             const beamgroupType &beamgroups, const float rho,
             const bfPwrAllc_t power_alloc, BeamformersType &beamformers) {

    using namespace generate_bmdl;

    // zero out the structure
    MATX_NVTX_START("Generate bmdl run", MATX_NVTX_LOG_USER);

    int active_cidx = 0;
    for (uint32_t c = 0; c < associations_.get_nTotalCells(); c++) {

      auto cid = associations_.get_cid(c);

      if (associations_.assoc_.nActiveUsersInCell(c) == 0)
        continue;

      uint32_t nPrbs = subcarriers_ / SUBCARRIERS_PER_PRB;

      auto mH = matx::make_tensor<complex, 3>(
          dHPtr_ + active_cidx * hStreamOffset_,
          {subcarriers_, gnbPanelEl_, gnbPanelEl_});

      auto mBeamformers =
          matx::slice<3>(beamformers.data(), {active_cidx, 0, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, gnbPanelEl_,
                          config.max_dmrs_ports()});

      auto mBeamformersTemp = matx::make_tensor<float, 3>(
          {subcarriers_, gnbPanelEl_, config.max_dmrs_ports()},
          matx::MATX_ASYNC_DEVICE_MEMORY, streams_[active_cidx]);

      auto mLayerTxEnergy3 = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
          {subcarriers_ / SUBCARRIERS_PER_PRB, SUBCARRIERS_PER_PRB,
           config.max_dmrs_ports()});

      auto mLayerTxEnergy = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
          {subcarriers_, config.max_dmrs_ports()});

      auto mLayerTxEnergyK = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_),
          {subcarriers_ / SUBCARRIERS_PER_PRB, config.max_dmrs_ports()});

      auto mLayerTxEnergyKSel = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
          {nPrbs, maxUesPerPrb_, dlGnbLayers_});

      auto mT = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
          {nPrbs, maxUesPerPrb_});

      auto mE = matx::make_tensor<float, 2>(dUeSnrPtr_ + active_cidx *
                                                             ueSnrStreamOffset_,
                                            {nPrbs, maxUesPerPrb_});

      auto mTE = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
          {nPrbs, maxUesPerPrb_});
      auto mEMin = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_), {nPrbs});

      auto mL = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_), {nPrbs});

      auto mTDiv = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
          {nPrbs, maxUesPerPrb_});

      auto mTESum = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_), {nPrbs});

      auto mNorm = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
          {subcarriers_});

      auto mPIndices = matx::make_tensor<int, 2>(
          dPIndicesPtr_ + active_cidx * pIndicesStreamOffset_,
          {subcarriers_, dlGnbLayers_});

      auto mTotalLayers = matx::make_tensor<int, 1>(
          dTotalLayersPtr_ + active_cidx * totalLayersStreamOffset_, {nPrbs});

      auto mTotalLayers1 = matx::make_tensor<int, 1>(
          dTotalLayersPtr_ + active_cidx * totalLayersStreamOffset_, {nPrbs});

      auto mUidPorts = matx::make_tensor<int, 3>(
          dUidPortsPtr_ + active_cidx * uidPortOffset_,
          {nPrbs, maxUesPerPrb_, dlGnbLayers_});

      auto mNLayersPerUser = matx::make_tensor<int, 2>(
          dNLayersPerUserPtr_ + active_cidx * nLayersPerUserStreamOffset_,
          {nPrbs, maxUesPerPrb_});

      auto mAvg = matx::make_tensor<float>(
          (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_), {});

      float factor = sqrt(pow(10.0, config.get_gnb_power_by_cid(cid) / 10.0) /
                          static_cast<float>(gnbPanelEl_)) *
                     sqrt(static_cast<float>(gnbPanelEl_) /
                          static_cast<float>(subcarriers_));

      (mBeamformers = 0).run(streams_[active_cidx]);

      matx::tensor_t<BeamformersValueType, 3> h_grp_cid;

      if constexpr (beamgroups.reductionType == ReductionType::AVERAGING) {
        if (beamgroups.subcarriers_per_group == 1) {
          h_grp_cid.Shallow(mH);
        } else if (beamgroups.subcarriers_per_group > 0) {
          h_grp_cid.Shallow(matx::make_tensor<BeamformersValueType, 3>(
              {beamgroups.getGroupCnt(cid), mH.Size(1), mH.Size(2)},
              matx::MATX_ASYNC_DEVICE_MEMORY));
          auto h_cid_truncated = matx::slice<3>(
              mH, {0, 0, 0},
              {static_cast<matx::index_t>(beamgroups.getGroupCnt(cid) *
                                          beamgroups.subcarriers_per_group),
               matx::matxEnd, matx::matxEnd});
          auto h_cid_reshape = h_cid_truncated.View(
              {beamgroups.getGroupCnt(cid),
               static_cast<matx::index_t>(beamgroups.subcarriers_per_group),
               h_cid_truncated.Size(1), h_cid_truncated.Size(2)});
          (h_grp_cid = matx::mean(h_cid_reshape, {1}))
              .run(streams_[active_cidx]);
        } else {
          THROW_AERIAL_SIM_EXCEPTION("Beamformer group size error.");
        }
      } else if constexpr (beamgroups.reductionType == ReductionType::MIDDLE) {
        auto middle_idx = matx::make_tensor<int, 1>(
            {beamgroups[cid].Size(0)}, matx::MATX_ASYNC_DEVICE_MEMORY);
        (middle_idx = (matx::slice<1>(beamgroups[cid], {0, 1},
                                      {matx::matxEnd, matx::matxDropDim}) +
                       matx::slice<1>(beamgroups[cid], {0, 0},
                                      {matx::matxEnd, matx::matxDropDim})) /
                      2)
            .run(streams_[active_cidx]);

        h_grp_cid.Shallow(matx::make_tensor<BeamformersValueType, 3>(
            {beamgroups.getGroupCnt(cid), mH.Size(1), mH.Size(2)},
            matx::MATX_ASYNC_DEVICE_MEMORY));
        (h_grp_cid = matx::remap<0>(mH, middle_idx)).run(streams_[active_cidx]);
      }

      (h_grp_cid = h_grp_cid * factor).run(streams_[active_cidx]);

      auto hh_cid = matx::make_tensor<BeamformersValueType, 3>(
          {h_grp_cid.Size(0), h_grp_cid.Size(1),
           h_grp_cid.Size(1)}); //, matx::MATX_ASYNC_DEVICE_MEMORY
      (hh_cid = matmul(h_grp_cid, hermitianT(h_grp_cid)))
          .run(streams_[active_cidx]);

      (diagPad(hh_cid, mTotalLayers, beamgroups[cid], rho))
          .run(streams_[active_cidx]);

      auto w_cid = matx::make_tensor<BeamformersValueType, 3>(
          {h_grp_cid.Size(0), h_grp_cid.Size(2), h_grp_cid.Size(1)},
          matx::MATX_ASYNC_DEVICE_MEMORY);
      (w_cid = matmul(hermitianT(h_grp_cid), inv(hh_cid)))
          .run(streams_[active_cidx]);

      // if w_cid is all zeros on sc (when h_grp_cid is all zeros), set to
      // identity,
      // i.e., if  norm(w_cid[sc, :, :]) == 0, then w_cid[sc, :, :] = I for
      // every sc
      auto w_cid_norm_per_sc = make_tensor<float, 1>(
          {w_cid.Size(0)}, matx::MATX_ASYNC_DEVICE_MEMORY);
      (w_cid_norm_per_sc = matx::sum(abs2(w_cid), {1, 2}))
          .run(streams_[active_cidx]);
      const auto identity = matx::clone<3>(
          eye<BeamformersValueType>({w_cid.Size(1), w_cid.Size(2)}),
          {w_cid.Size(0), matx::matxKeepDim, matx::matxKeepDim});
      matx::IF(
          matx::clone<3>(w_cid_norm_per_sc, {matx::matxKeepDim, w_cid.Size(1),
                                             w_cid.Size(2)}) == 0,
          w_cid = identity)
          .run(streams_[active_cidx]);

      // extract cols and broadcast to subcarriers
      (extractColsAndClone(mBeamformers, w_cid, mPIndices, beamgroups[cid],
                           beamgroups.subcarriers_per_group))
          .run(streams_[active_cidx]);

      if (power_alloc == bfPwrAllc_t::RAW) {
        (mNorm = sqrt(sum(abs2(mBeamformers), {1, 2})))
            .run(streams_[active_cidx]);
        auto mN = matx::clone<3>(
            mNorm, {matx::matxKeepDim, gnbPanelEl_, config.max_dmrs_ports()});
        matx::IF(mN != 0, mBeamformers = mBeamformers / mN)
            .run(streams_[active_cidx]);
      } else if (power_alloc == bfPwrAllc_t::EQUAL) {
        auto col_norm = matx::make_tensor<float, 2>(
            {mBeamformers.Size(0), mBeamformers.Size(2)},
            matx::MATX_ASYNC_DEVICE_MEMORY);
        (col_norm = sqrt(sum(abs2(mBeamformers), {1})))
            .run(streams_[active_cidx]);
        auto col_norm_cloned =
            matx::clone<3>(col_norm, {matx::matxKeepDim, mBeamformers.Size(1),
                                      matx::matxKeepDim});
        matx::IF(col_norm_cloned != 0,
                 mBeamformers = mBeamformers / col_norm_cloned)
            .run(streams_[active_cidx]);
        (mNorm = sqrt(sum(abs2(mBeamformers), {1, 2})))
            .run(streams_[active_cidx]);
        auto mN = matx::clone<3>(
            mNorm, {matx::matxKeepDim, gnbPanelEl_, dlGnbLayers_});
        matx::IF(mN != 0, mBeamformers = mBeamformers / mN)
            .run(streams_[active_cidx]);

        // equal power across UEs:
        // (equalPowerAlloc(mBeamformers,
        // mUidPorts)).run(streams_[active_cidx]);
      } else if (power_alloc == bfPwrAllc_t::WATER_FILLING) {

        (mBeamformersTemp = abs(mBeamformers)).run(streams_[active_cidx]);

        (mBeamformersTemp = pow(mBeamformersTemp, 2))
            .run(streams_[active_cidx]);

        (mLayerTxEnergy = sum(mBeamformersTemp, {1}))
            .run(streams_[active_cidx]);

        (mLayerTxEnergyK = sum(mLayerTxEnergy3, {1}))
            .run(streams_[active_cidx]);

        (mLayerTxEnergyKSel = 0).run(streams_[active_cidx]);
        (selectEnergy(mLayerTxEnergyKSel, mLayerTxEnergyK, mUidPorts))
            .run(streams_[active_cidx]);

        (mT = sum(mLayerTxEnergyKSel, {2})).run(streams_[active_cidx]);
        (mT = mT / SUBCARRIERS_PER_PRB).run(streams_[active_cidx]);
        (mL = sum(mT, {1})).run(streams_[active_cidx]);

        float noiseEnergyDBm =
            -174.0 + 10.0 * log10(bw_ / static_cast<float>(subcarriers_)) +
            ueNf_;
        float N0 = powf(10.0, noiseEnergyDBm / 10.0);

        (mL = (mTotalLayers1 / (mL * N0 + 1))).run(streams_[active_cidx]);
        auto mLClone = mL.Clone<2>({matx::matxKeepDim, maxUesPerPrb_});
        IFELSE(mT == 0, mE = static_cast<typename decltype(mE)::value_type>(0),
               mE = (mNLayersPerUser / (mLClone * mT)) - N0)
            .run(streams_[active_cidx]);

        (mEMin = min(mE, {1})).run(streams_[active_cidx]);

        IF(mT != 0, IF(clone<2>(mEMin, {matx::matxKeepDim, mE.Size(1)}) < 0,
                       mE = mNLayersPerUser / mT))
            .run(streams_[active_cidx]);

        (mTE = mT * mE).run(streams_[active_cidx]);

        (mTESum = sum(mTE, {1})).run(streams_[active_cidx]);

        (selectDivEMin2(mE, mTESum, mEMin)).run(streams_[active_cidx]);

        (mulCols(mBeamformers, mE, mUidPorts)).run(streams_[active_cidx]);

        (mE = round(100.0 * (10.0 * log10(mE / N0))) / 100)
            .run(streams_[active_cidx]);

        (mNorm = sqrt(sum(abs2(mBeamformers), {1, 2})))
            .run(streams_[active_cidx]);

        // subcarrier BF, normalize power based on prbg
        if (beamgroups.subcarriers_per_group == 1) {

          constexpr auto prgSize = 4;
          auto sc_per_prbg = SUBCARRIERS_PER_PRB * prgSize;
          auto n_prbg = beamgroups.getGroupCnt(cid) / sc_per_prbg;

          // mean norm over prgSize: mean_norm[prg_idx] =
          // np.mean(norm[start_sc_in_prg_idx:end_sc_in_prg_idx])
          auto mean_norm = matx::make_tensor<float, 1>(
              {n_prbg}, matx::MATX_ASYNC_DEVICE_MEMORY);
          auto wnorm_cid_prg_view =
              matx::reshape(matx::slice<1>(mNorm, {0}, {n_prbg * sc_per_prbg}),
                            {n_prbg, sc_per_prbg});
          (mean_norm = matx::mean(wnorm_cid_prg_view, {1}))
              .run(streams_[active_cidx]);

          // copy mean norm to all sc within prbg
          (wnorm_cid_prg_view =
               matx::clone<2>(mean_norm, {matx::matxKeepDim, sc_per_prbg}))
              .run(streams_[active_cidx]);
        }

        auto mN = matx::clone<3>(
            mNorm, {matx::matxKeepDim, gnbPanelEl_, config.max_dmrs_ports()});

        matx::IF(mN != 0, mBeamformers = mBeamformers / mN)
            .run(streams_[active_cidx]);
      }

      cudaMemcpyAsync(ueSnrVector_[active_cidx].data(),
                      dUeSnrPtr_ + active_cidx * ueSnrStreamOffset_,
                      sizeof(float) * nPrbs * maxUesPerPrb_,
                      cudaMemcpyDeviceToHost, streams_[active_cidx]);

      active_cidx++;
    }

    for (uint32_t c = 0; c < associations_.get_nTotalCells(); c++) {
      cudaStreamSynchronize(streams_[c]);
    }
  }

  template <typename BeamformersType, typename BeamformersUEType>
  void runSVD(const aerialsim::Associations<aerialsim::cidType,
                                            aerialsim::uidType> &associations_,
              BeamformersType &beamformers, BeamformersUEType &beamformersUe,
              const std::unordered_map<aerialsim::cidType, float> &gnbPower,
              const std::string &algo, uint32_t iterations) {

    using namespace generate_bmdl;

    // zero out the structure
    MATX_NVTX_START("Generate bmdl run", MATX_NVTX_LOG_USER);

    int active_cidx = 0;
    for (uint32_t c = 0; c < associations_.get_nTotalCells(); c++) {

      auto cid = associations_.get_cid(c);

      if (associations_.assoc_.nActiveUsersInCell(c) == 0)
        continue;

      uint32_t nPrbs = 273; // to deprecate

      auto mH = matx::make_tensor<complex, 3>(
          dHPtr_ + active_cidx * hStreamOffset_,
          {subcarriers_, uePanelEl_, gnbPanelEl_});
      auto mHTranspose = matx::make_tensor<complex, 3>(
          dTempBufferPtr_ + active_cidx * hStreamOffset_,
          {subcarriers_, gnbPanelEl_, uePanelEl_});
      auto mU =
          matx::make_tensor<complex, 3>(dUPtr_ + active_cidx * uStreamOffset_,
                                        {subcarriers_, uePanelEl_, uePanelEl_});
      auto mS = matx::make_tensor<float, 2>(
          (float *)(dSPtr_ + active_cidx * sStreamOffset_),
          {subcarriers_, uePanelEl_});
      auto mS2 = matx::make_tensor<float, 2>(
          (float *)(dTempBufferPtr3_ + active_cidx * hStreamOffset_),
          {subcarriers_, uePanelEl_});
      auto mS3 = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr3_ + active_cidx * hStreamOffset_),
          {subcarriers_ / SUBCARRIERS_PER_PRB, SUBCARRIERS_PER_PRB,
           uePanelEl_});
      auto mUeSnr = matx::make_tensor<float, 1>(
          (float *)(dUeSnrSVDPtr_ + active_cidx * ueSnrSVDStreamOffset_),
          {subcarriers_ / SUBCARRIERS_PER_PRB});
      auto mVH = matx::make_tensor<complex, 3>(
          dVHPtr_ + active_cidx * vStreamOffset_,
          {subcarriers_, gnbPanelEl_, uePanelEl_});
      auto mV = matx::make_tensor<complex, 3>(
          dVPtr_ + active_cidx * vStreamOffset_,
          {subcarriers_, uePanelEl_, gnbPanelEl_});

      auto mBeamformers = matx::slice<3>(
          beamformers.data(), {active_cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, gnbPanelEl_, dlGnbLayers_});
      auto mBeamformersUe = matx::slice<3>(
          beamformersUe.data(), {active_cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, uePanelEl_, dlUeLayers_});

      auto mBeamformersTemp = matx::make_tensor<float, 3>(
          (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_),
          {subcarriers_, gnbPanelEl_, dlGnbLayers_});

      auto mNorm = matx::make_tensor<float, 1>(
          (float *)(dTempBufferPtr3_ + active_cidx * hStreamOffset_),
          {subcarriers_});

      auto mPIndices = matx::make_tensor<int, 2>(
          dPIndicesPtr_ + active_cidx * pIndicesStreamOffset_,
          {subcarriers_, dlGnbLayers_});

      auto mTotalLayers = matx::make_tensor<int, 1>(
          dTotalLayersPtr_ + active_cidx * totalLayersStreamOffset_, {nPrbs});

      auto mUidPorts = matx::make_tensor<int, 3>(
          dUidPortsPtr_ + active_cidx * uidPortOffset_,
          {nPrbs, maxUesPerPrb_, dlGnbLayers_});

      auto mNLayersPerUser = matx::make_tensor<int, 2>(
          dNLayersPerUserPtr_ + active_cidx * nLayersPerUserStreamOffset_,
          {nPrbs, maxUesPerPrb_});

      float factor = sqrt(pow(10.0, gnbPower.at(cid) / 10.0) /
                          static_cast<float>(gnbPanelEl_)) *
                     sqrt(static_cast<float>(gnbPanelEl_) /
                          static_cast<float>(subcarriers_));

      (mBeamformers = 0).run(streams_[active_cidx]);
      (mBeamformersUe = 0).run(streams_[active_cidx]);
      (mV = 0).run(streams_[active_cidx]);
      (mU = 0).run(streams_[active_cidx]);
      (mS = 0).run(streams_[active_cidx]);

      (mH = mH * factor).run(streams_[active_cidx]);

      // SVD

      if (algo == "SVDBPI") {
        (mtie(mU, mS, mV) = svdbpi(mH, iterations)).run(streams_[active_cidx]);
      } else // "SVDPI"
      {
        auto x0 = make_tensor<complex, 2>({subcarriers_, uePanelEl_},
                                          MATX_ASYNC_DEVICE_MEMORY);
        (x0 = random<complex, 2>({subcarriers_, uePanelEl_}, NORMAL,
                                 seed_.gen()))
            .run(streams_[active_cidx]);
        (mtie(mU, mS, mV) = svdpi(mH, x0, iterations, uePanelEl_))
            .run(streams_[active_cidx]);
      }

      (mBeamformersUe = mU).run(streams_[active_cidx]);

      (mVH = hermitianT(mV)).run(streams_[active_cidx]);

      (selectCols(mBeamformers, mVH, mUidPorts)).run(streams_[active_cidx]);

      (mNorm = sqrt(sum(abs2(mBeamformers), {1, 2})))
          .run(streams_[active_cidx]);

      auto mN = mNorm.Clone<3>({matx::matxKeepDim, gnbPanelEl_, dlGnbLayers_});

      matx::IF(mN != 0, mBeamformers = mBeamformers / mN)
          .run(streams_[active_cidx]);

      (mNorm = sqrt(sum(abs2(mBeamformersUe), {1, 2})))
          .run(streams_[active_cidx]);

      auto mNUe = mNorm.Clone<3>({matx::matxKeepDim, uePanelEl_, dlUeLayers_});
      matx::IF(mNUe != 0, mBeamformersUe = mBeamformersUe / mNUe)
          .run(streams_[active_cidx]);

      (filterLayersPow2(mS2, mS, mTotalLayers)).run(streams_[active_cidx]);

      (mUeSnr = sum(mS3, {1, 2})).run(streams_[active_cidx]);

      float noiseEnergyDBm =
          -174.0 +
          10.0 * log10(bw_ /
                       static_cast<float>(subcarriers_ / SUBCARRIERS_PER_PRB)) +
          ueNf_;
      float N0PerPrb = powf(10.0, noiseEnergyDBm / 10.0);

      (mUeSnr = round(100.0 * (10.0 * log10(mUeSnr / N0PerPrb))) / 100)
          .run(streams_[active_cidx]);

      // To remove from real-time path
      cudaMemcpyAsync(vVector_[active_cidx].data(),
                      dVPtr_ + active_cidx * vStreamOffset_,
                      sizeof(complex) * subcarriers_ * uePanelEl_ * gnbPanelEl_,
                      cudaMemcpyDeviceToHost, streams_[active_cidx]);
      cudaMemcpyAsync(uVector_[active_cidx].data(),
                      dUPtr_ + active_cidx * uStreamOffset_,
                      sizeof(complex) * subcarriers_ * uePanelEl_ * uePanelEl_,
                      cudaMemcpyDeviceToHost, streams_[active_cidx]);
      cudaMemcpyAsync(sVector_[active_cidx].data(),
                      dSPtr_ + active_cidx * sStreamOffset_,
                      sizeof(float) * subcarriers_ * uePanelEl_,
                      cudaMemcpyDeviceToHost, streams_[active_cidx]);
      cudaMemcpyAsync(ueSnrVector_[active_cidx].data(),
                      dUeSnrPtr_ + active_cidx * ueSnrStreamOffset_,
                      sizeof(float) * nPrbs * maxUesPerPrb_,
                      cudaMemcpyDeviceToHost, streams_[active_cidx]);
      cudaMemcpyAsync(ueSnrSVDVector_[active_cidx].data(),
                      dUeSnrSVDPtr_ + active_cidx * ueSnrSVDStreamOffset_,
                      sizeof(float) * nPrbs * 1, cudaMemcpyDeviceToHost,
                      streams_[active_cidx]);

      active_cidx++;
    }
  }

  template <typename BeamformersType>
  void
  runNoPrec(const Config &config,
            const aerialsim::Associations<aerialsim::cidType,
                                          aerialsim::uidType> &associations,
            BeamformersType &beamformers,
            const aerialsim::Prbs<aerialsim::cidType, int> &prbs,
            const Layers<cidType, uidType, LayersValueType> &layers) {

    using namespace generate_bmdl;

    uint32_t nPrbs = config.subcarriers / config.subcarriers_per_prb;

    int active_cidx = 0;
    for (uint32_t c = 0; c < associations.get_nTotalCells(); c++) {

      auto cid = associations.get_cid(c);

      if (associations.assoc_.nActiveUsersInCell(c) == 0)
        continue;

      auto mUidPorts = matx::make_tensor<int, 3>(
          dUidPortsPtr_ + active_cidx * uidPortOffset_,
          {nPrbs, maxUesPerPrb_, dlGnbLayers_});

      auto mBeamformers =
          matx::slice<3>(beamformers.data(), {active_cidx, 0, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, gnbPanelEl_,
                          config.max_dmrs_ports()});
      (mBeamformers = 0).run(streams_[active_cidx]);

      auto prb_cid = prbs(c); // retrieves all prbs for cid

      auto nlayers_each_prb_each_uidx = matx::make_tensor<int, 2>(
          {config.subcarriers / config.subcarriers_per_prb,
           config.dl_max_ue_per_prb},
          matx::MATX_ASYNC_DEVICE_MEMORY);

      auto nlayers_cid = layers.nlayers_per_user(cid);

      (GetNLayersForEachPrb(nlayers_each_prb_each_uidx, nlayers_cid, prb_cid))
          .run(streams_[active_cidx]);

      auto nlayers_each_prb = matx::make_tensor<int, 1>(
          {config.subcarriers / config.subcarriers_per_prb},
          matx::MATX_ASYNC_DEVICE_MEMORY);
      (nlayers_each_prb = matx::sum(nlayers_each_prb_each_uidx, {1}))
          .run(streams_[active_cidx]);

      // assign beamformer weights for no precoding case
      // "identity matrix" beamformer but considering ports
      // already normalized power by sqrt(total_layer)
      (noPrecWithPorts(mBeamformers, nlayers_each_prb, mUidPorts))
          .run(streams_[active_cidx]);

      active_cidx++;
    }

    for (uint32_t c = 0; c < associations.get_nTotalCells(); c++) {
      cudaStreamSynchronize(streams_[c]);
    }
  }

  void copyOutput(uint32_t subcarriers, uint32_t gnbPanelEl,
                  uint32_t dlGnbLayers, uint32_t uePanelEl, uint32_t dlUeLayers,
                  uint32_t maxUesPerPrb, uint32_t nPrbs, uint32_t nCids);
  void sync(uint32_t nCids);
  std::vector<std::vector<std::complex<float>>> &getBeamformers();
  std::vector<std::vector<std::complex<float>>> &getBeamformersUe();
  std::vector<std::vector<std::complex<float>>> &getV();
  std::vector<std::vector<std::complex<float>>> &getU();
  std::vector<std::vector<float>> &getS();
  std::vector<std::vector<float>> &getUeSnrs();
  std::vector<std::vector<float>> &getUeSnrsSVD();

  ASIM_EXPORT
  void cleanUp();

private:
  uint32_t subcarriers_;
  uint32_t gnbPanelEl_;
  uint32_t uePanelEl_;
  uint32_t dlGnbLayers_;
  uint32_t dlUeLayers_;
  uint32_t maxUesPerPrb_;
  uint32_t nCells_;
  float bw_;
  float ueNf_;

  asim::seed_generator<uint64_t> seed_{2};

  std::vector<cudaStream_t> streams_;
  std::vector<std::vector<std::complex<float>>> vVector_;
  std::vector<std::vector<std::complex<float>>> uVector_;
  std::vector<std::vector<float>> sVector_;
  std::vector<std::vector<float>> ueSnrVector_;
  std::vector<std::vector<float>> ueSnrSVDVector_;
  complex *dHPtr_ = nullptr;
  int *dPIndicesPtr_ = nullptr;
  int *dTotalLayersPtr_ = nullptr;
  int *dNLayersPerUserPtr_ = nullptr;
  int *dUidPortsPtr_ = nullptr;
  complex *dTempBufferPtr_ = nullptr;
  complex *dTempBufferPtr1_ = nullptr;
  complex *dTempBufferPtr2_ = nullptr;
  complex *dTempBufferPtr3_ = nullptr;
  complex *dVHPtr_ = nullptr;
  complex *dUPtr_ = nullptr;
  float *dSPtr_ = nullptr;
  complex *dVPtr_ = nullptr;
  float *dUeSnrPtr_ = nullptr;
  float *dUeSnrSVDPtr_ = nullptr;
  std::vector<cudaEvent_t> streamEvents_;
  uint32_t nStreams_;
  uint32_t beamformersStreamOffset_;
  uint32_t beamformersUeStreamOffset_;
  uint32_t hStreamOffset_;
  uint32_t vStreamOffset_;
  uint32_t uStreamOffset_;
  uint32_t sStreamOffset_;
  uint32_t nLayersPerUserStreamOffset_;
  uint32_t pIndicesStreamOffset_;
  uint32_t totalLayersStreamOffset_;
  uint32_t ueSnrStreamOffset_;
  uint32_t ueSnrSVDStreamOffset_;
  uint32_t uidPortOffset_;

  ///////////////////////////
  complex *dGpuChPtr_ = nullptr;
};

// PYBIND11_MODULE(generate_bmdl_gpu, m) {
//   m.doc() = "pybind11 MatX port of generate_bmdl functions";
//   pybind11::class_<GenerateBmdl>(m, "GenerateBmdl")
//       .def(pybind11::init<>())
//       .def("cleanUp", &GenerateBmdl::cleanUp, "Clean-up")
//     //   .def("init", &GenerateBmdl::init, "Init")
//       .def("sync", &GenerateBmdl::sync, "Sync CUDA streams")
//       .def("copyOutput", &GenerateBmdl::copyOutput, "Copy output signal to
//       CPU") .def("getBeamformers", &GenerateBmdl::getBeamformers,
//            "Returns beamformers")
//       .def("getBeamformersUe", &GenerateBmdl::getBeamformersUe,
//            "Returns beamformersUe")
//       .def("getV", &GenerateBmdl::getV, "Returns V")
//       .def("getU", &GenerateBmdl::getU, "Returns V")
//       .def("getS", &GenerateBmdl::getS, "Returns V")
//       .def("getUeSnrs", &GenerateBmdl::getUeSnrs, "Returns UE SNR values")
//       .def("getUeSnrsSVD", &GenerateBmdl::getUeSnrsSVD,
//            "Returns UE SNR values SVD")
//     //   .def("loadInput", &GenerateBmdl::loadInput,
//     //        "Allocate memory and copy filter list to GPU")
//       .def("loadGpuCh", &GenerateBmdl::loadGpuCh,
//            "To move after fuse generate_fre")
//       .def("run", &GenerateBmdl::run, "Generate bmdl run function")
//       .def("runSVD", &GenerateBmdl::runSVD, "Generate bmdl SVD run
//       function");
// }

} // namespace aerialsim

#endif
