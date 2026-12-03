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

#include "generate_bmdl_gpu.h"

using namespace std::chrono;
using namespace pybind11::literals;
using namespace matx;

template <typename OutType, typename nLayersPerUserType,
          typename totalLayersType, typename uidPortsType,
          typename portIndicesType, typename channelType,
          typename mChCidUidxType, typename layersTensorType,
          typename nLayersTensorType, typename portTensorType,
          typename PrbsType, typename asimBeamformingMethod_t>
class constructBmdlCh
    : public BaseOp<
          constructBmdlCh<OutType, nLayersPerUserType, totalLayersType,
                          uidPortsType, portIndicesType, channelType,
                          mChCidUidxType, layersTensorType, nLayersTensorType,
                          portTensorType, PrbsType, asimBeamformingMethod_t>> {
public:
  constructBmdlCh(
      OutType outTensor, nLayersPerUserType nLayersPerUserTensor,
      totalLayersType totalLayersTensor, uidPortsType uidPorts,
      portIndicesType portIndices, channelType channels,
      mChCidUidxType mChCidUidx, layersTensorType layersTensor,
      nLayersTensorType nLayersTensor, portTensorType portTensor, PrbsType prbs,
      aerialsim::Associations<aerialsim::cidType,
                              aerialsim::uidType>::associations_t associations,
      asimBeamformingMethod_t bf_method)
      : outTensor_(outTensor), nLayersPerUserTensor_(nLayersPerUserTensor),
        totalLayersTensor_(totalLayersTensor), uidPorts_(uidPorts),
        portIndices_(portIndices), channels_(channels), mChCidUidx_(mChCidUidx),
        layersTensor_(layersTensor), nLayersTensor_(nLayersTensor),
        portTensor_(portTensor), prbs_(prbs), associations_(associations),
        bf_method_(bf_method) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = index_t;
  using self_type =
      constructBmdlCh<OutType, nLayersPerUserType, totalLayersType,
                      uidPortsType, portIndicesType, channelType,
                      mChCidUidxType, layersTensorType, nLayersTensorType,
                      portTensorType, PrbsType, asimBeamformingMethod_t>;

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(outTensor_),
          detail::get_operator_capability<Cap>(nLayersPerUserTensor_),
          detail::get_operator_capability<Cap>(totalLayersTensor_),
          detail::get_operator_capability<Cap>(uidPorts_),
          detail::get_operator_capability<Cap>(portIndices_),
          detail::get_operator_capability<Cap>(channels_),
          detail::get_operator_capability<Cap>(mChCidUidx_),
          detail::get_operator_capability<Cap>(layersTensor_),
          detail::get_operator_capability<Cap>(nLayersTensor_),
          detail::get_operator_capability<Cap>(portTensor_),
          detail::get_operator_capability<Cap>(prbs_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t k, index_t h_combine_ue_i,
                                         index_t h_gnb_i) {

    uint32_t k_prb = k / 12;
    int total_layer = 0;
    for (int u_idx = 0; u_idx < prbs_.Size(1); u_idx++) {
      int uid = prbs_(k_prb, u_idx);
      if (uid < 0) {
        break;
      }

      int uidx_in_cidx = -1;
      int uidx_in_active = 0;
      for (int i = 0; i < associations_.nTotalAssociatedUsers; i++) {
        if (uid == associations_.uids(i)) {
          uidx_in_cidx = associations_.uidx_in_cidx(i);
          break;
        }
        if (associations_.activeIndicator(i)) {
          uidx_in_active++;
        }
      }

      int u_in_ch = mChCidUidx_(uidx_in_active, 1);

      // int layer_count = dLayerCountsMap[selectedLayers_(u_in_a)];
      // int layer_mask =
      // dLayerMapBitMasks[layer_count-1][selectedLayers_(u_in_a) -
      // (layer_count-1) * MAX_N_MASKS_PER_SELECTION];

      int layer_count = nLayersTensor_(uidx_in_cidx);

      if (h_gnb_i == 0 && (h_combine_ue_i >= total_layer) &&
          (h_combine_ue_i < total_layer + layer_count)) {
        int cnt = 0;
        int port_in_portg;
        for (int i = 0; i < MAX_DL_GNB_LAYERS; i++) {
          if (portTensor_(uidx_in_cidx, i) != -1) {
            cnt++;
          }
          if (cnt > h_combine_ue_i - total_layer) {
            port_in_portg = i;
            break;
          }
        }
        portIndices_(k, h_combine_ue_i) =
            portTensor_(uidx_in_cidx, port_in_portg);
      }

      if ((k % 12) == 0 && h_gnb_i == 0 && h_combine_ue_i < layer_count) {
        int cnt = 0;
        int port_in_portg;
        for (int i = 0; i < MAX_DL_GNB_LAYERS; i++) {
          if (portTensor_(uidx_in_cidx, i) != -1) {
            cnt++;
          }
          if (h_combine_ue_i == cnt - 1) {
            port_in_portg = i;
            break;
          }
        }
        uidPorts_(k_prb, u_idx, h_combine_ue_i) =
            portTensor_(uidx_in_cidx, port_in_portg);
      }

      if (bf_method_ == ASIM_BF_SVD || bf_method_ == ASIM_BF_NO_PREC) {
        outTensor_(k, h_combine_ue_i, h_gnb_i) =
            channels_(u_in_ch, 0, k, h_combine_ue_i, h_gnb_i);
      } else if (bf_method_ == ASIM_BF_ZF) {
        if ((h_combine_ue_i >= total_layer) &&
            (h_combine_ue_i < total_layer + layer_count)) {
          int layer_in_gpuRawCh = -1;
          int cnt = 0;
          for (int l = 0; l < layer_count; l++) {
            layer_in_gpuRawCh = layersTensor_(uidx_in_cidx, l);
            cnt++;
            if (cnt > (h_combine_ue_i - total_layer))
              break;
          }

          outTensor_(k, h_combine_ue_i, h_gnb_i) =
              channels_(u_in_ch, 0, k, layer_in_gpuRawCh, h_gnb_i);
        }
      } else {
        printf("Beamforming type not supported! \n");
      }

      if ((k % 12) == 0 && h_combine_ue_i == 0 && h_gnb_i == 0)
        nLayersPerUserTensor_(k_prb, u_idx) = layer_count;

      total_layer += layer_count;
    }

    if ((k % 12) == 0 && h_combine_ue_i == 0 && h_gnb_i == 0) {
      totalLayersTensor_(k_prb) = total_layer;
    }
  }
  constexpr __MATX_HOST__ __MATX_DEVICE__ inline index_t Size(int i) const {
    return outTensor_.Size(i);
  }

  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return OutType::Rank();
  }

private:
  // out
  OutType outTensor_;
  nLayersPerUserType nLayersPerUserTensor_;
  totalLayersType totalLayersTensor_;
  uidPortsType uidPorts_;
  portIndicesType portIndices_;
  // in
  channelType channels_;
  mChCidUidxType mChCidUidx_;
  layersTensorType layersTensor_;
  nLayersTensorType nLayersTensor_;
  portTensorType portTensor_;
  PrbsType prbs_;
  aerialsim::Associations<aerialsim::cidType,
                          aerialsim::uidType>::associations_t associations_;
  asimBeamformingMethod_t bf_method_;
};

template <typename OutType, typename InType>
class setZerosToOne : public BaseOp<setZerosToOne<OutType, InType>> {
public:
  setZerosToOne(OutType dstTensor, InType srcTensor)
      : dstTensor_(dstTensor), srcTensor_(srcTensor) {}

  using matxop = bool;
  using value_type = typename OutType::value_type;
  using shape_type = index_t;
  using self_type = setZerosToOne<OutType, InType>;

  template <detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap == detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap = detail::capability_attributes<Cap>::default_value;
      return detail::combine_capabilities<Cap>(
          self_has_cap, detail::get_operator_capability<Cap>(dstTensor_),
          detail::get_operator_capability<Cap>(srcTensor_));
    }
  }

  template <detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(index_t idx, index_t x) {
    if (srcTensor_(idx, x) == 0.0) {
      dstTensor_(idx, x) = 1.0;
    } else
      dstTensor_(idx, x) = srcTensor_(idx, x);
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
};

namespace aerialsim {

void GenerateBmdl::init(uint32_t nCell, uint32_t maxNChannels,
                        uint32_t subcarriers, uint32_t gnbPanelEl,
                        uint32_t dlGnbLayers, uint32_t uePanelEl,
                        uint32_t dlUeLayers, uint32_t maxUesPerPrb, float bw,
                        float ueNf, std::vector<cudaStream_t> streams) {
  MATX_NVTX_START("init bmdl", MATX_NVTX_LOG_USER);

  cleanUp();

  subcarriers_ = subcarriers;
  uePanelEl_ = uePanelEl;
  gnbPanelEl_ = gnbPanelEl;
  dlUeLayers_ = dlUeLayers;
  dlGnbLayers_ = dlGnbLayers;
  maxUesPerPrb_ = maxUesPerPrb;
  bw_ = bw;
  ueNf_ = ueNf;
  nCells_ = nCell;

  hStreamOffset_ = subcarriers * gnbPanelEl * gnbPanelEl;
  vStreamOffset_ = subcarriers * gnbPanelEl * uePanelEl;
  uStreamOffset_ = subcarriers * uePanelEl * uePanelEl;
  sStreamOffset_ = subcarriers * uePanelEl;
  pIndicesStreamOffset_ = subcarriers * dlGnbLayers;
  beamformersStreamOffset_ = subcarriers * gnbPanelEl * dlGnbLayers;
  beamformersUeStreamOffset_ = subcarriers * uePanelEl * dlUeLayers;
  totalLayersStreamOffset_ = (subcarriers / SUBCARRIERS_PER_PRB);
  ueSnrStreamOffset_ = (subcarriers / SUBCARRIERS_PER_PRB) * maxUesPerPrb;
  ueSnrSVDStreamOffset_ = (subcarriers / SUBCARRIERS_PER_PRB) * 1;
  uidPortOffset_ =
      (subcarriers / SUBCARRIERS_PER_PRB) * maxUesPerPrb * dlGnbLayers;
  nLayersPerUserStreamOffset_ =
      (subcarriers / SUBCARRIERS_PER_PRB) * maxUesPerPrb;

  vVector_.resize(nCells_);
  uVector_.resize(nCells_);
  sVector_.resize(nCells_);
  ueSnrVector_.resize(nCells_);
  ueSnrSVDVector_.resize(nCells_);

  for (int i = 0; i < nCells_; i++) {
    vVector_[i].resize(vStreamOffset_);
    uVector_[i].resize(uStreamOffset_);
    sVector_[i].resize(sStreamOffset_);
    ueSnrVector_[i].resize(ueSnrStreamOffset_);
    ueSnrSVDVector_[i].resize(ueSnrSVDStreamOffset_);
    cudaHostRegister(vVector_[i].data(),
                     vStreamOffset_ * sizeof(std::complex<float>), 0);
    cudaHostRegister(uVector_[i].data(),
                     uStreamOffset_ * sizeof(std::complex<float>), 0);
    cudaHostRegister(sVector_[i].data(), sStreamOffset_ * sizeof(float), 0);
    cudaHostRegister(ueSnrVector_[i].data(), ueSnrStreamOffset_ * sizeof(float),
                     0);
    cudaHostRegister(ueSnrSVDVector_[i].data(),
                     ueSnrSVDStreamOffset_ * sizeof(float), 0);
  }

  /// *** Memory allocation *** ///
  matxAlloc((void **)&dHPtr_, sizeof(complex) * nCells_ * hStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dUeSnrPtr_, sizeof(float) * nCells_ * ueSnrStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dUeSnrSVDPtr_,
            sizeof(float) * nCells_ * ueSnrSVDStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr_,
            sizeof(complex) * nCells_ * hStreamOffset_, MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr1_,
            sizeof(complex) * nCells_ * hStreamOffset_, MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr2_,
            sizeof(complex) * nCells_ * hStreamOffset_, MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTempBufferPtr3_,
            sizeof(complex) * nCells_ * hStreamOffset_, MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dUPtr_, sizeof(complex) * nCells_ * uStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dSPtr_, sizeof(float) * nCells_ * sStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dVHPtr_, sizeof(complex) * nCells_ * vStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dVPtr_, sizeof(complex) * nCells_ * vStreamOffset_);
  matxAlloc((void **)&dPIndicesPtr_,
            sizeof(int) * nCells_ * pIndicesStreamOffset_, MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dTotalLayersPtr_,
            sizeof(int) * nCells_ * totalLayersStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dNLayersPerUserPtr_,
            sizeof(int) * nCells_ * nLayersPerUserStreamOffset_,
            MATX_DEVICE_MEMORY);
  matxAlloc((void **)&dUidPortsPtr_, sizeof(int) * nCells_ * uidPortOffset_,
            MATX_DEVICE_MEMORY);

  // create Cuda streams_
  streams_.resize(nCells_);
  streamEvents_.resize(nCells_);
  for (int i = 0; i < nCells_; i++) {
    // cudaStreamCreate(&streams_[i]);
    streams_[i] = streams[i]; // passing from external
    cudaEventCreateWithFlags(&streamEvents_[i], cudaEventDisableTiming);
  }

  for (int i = 0; i < nCells_; i++) {
    auto mH = matx::make_tensor<complex, 3>(
        dHPtr_ + i * hStreamOffset_, {subcarriers, gnbPanelEl, gnbPanelEl});
    auto mHTranspose =
        matx::make_tensor<complex, 3>(dTempBufferPtr_ + i * hStreamOffset_,
                                      {subcarriers, gnbPanelEl, gnbPanelEl});
    auto mMatMul1 =
        matx::make_tensor<complex, 3>(dTempBufferPtr1_ + i * hStreamOffset_,
                                      {subcarriers, gnbPanelEl, gnbPanelEl});
    auto mMatMul2 =
        matx::make_tensor<complex, 3>(dTempBufferPtr1_ + i * hStreamOffset_,
                                      {subcarriers, gnbPanelEl, gnbPanelEl});
    auto mInv =
        matx::make_tensor<complex, 3>(dTempBufferPtr2_ + i * hStreamOffset_,
                                      {subcarriers, gnbPanelEl, gnbPanelEl});
    (mMatMul1 = matmul(mH, mHTranspose)).run(streams_[i]);
    (mMatMul1 = random<complex, 3>({subcarriers, gnbPanelEl, gnbPanelEl},
                                   UNIFORM, seed_.gen()))
        .run(streams_[i]);
    (mInv = inv(mMatMul1)).run(streams_[i]);
    (mMatMul2 = matmul(mHTranspose, mInv)).run(streams_[i]);
  }
}

// template <typename BeamformersType>
// void GenerateBmdl::runZF(
//     const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
//     associations_, BeamformersType & beamformers, float gnbPower) {

//   // zero out the structure
//   nvtxEventAttributes_t eventAttrib = {0};

//   // set version and size
//   eventAttrib.version = NVTX_VERSION;
//   eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
//   eventAttrib.colorType = NVTX_COLOR_ARGB;
//   eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;

//   eventAttrib.message.ascii = "Generate bmdl run";
//   eventAttrib.color = NVTX_COLOR_RED;
//   nvtxRangePushEx(&eventAttrib);

//   int active_cidx = 0;
//   for (uint32_t c = 0; c < associations_.get_nTotalCells(); c++) {

//     if (associations_.assoc_.nActiveUsersInCell(c) == 0)
//         continue;

//     uint32_t nPrbs = subcarriers_ / SUBCARRIERS_PER_PRB;

//     auto mH =
//         matx::make_tensor<complex, 3>(dHPtr_ + active_cidx * hStreamOffset_,
//                                       {subcarriers_, gnbPanelEl_,
//                                       gnbPanelEl_});
//     auto mHTranspose =
//         matx::make_tensor<complex, 3>(dTempBufferPtr_ + active_cidx *
//         hStreamOffset_,
//                                       {subcarriers_, gnbPanelEl_,
//                                       gnbPanelEl_});
//     auto mMatMul1 = matx::make_tensor<complex, 3>(
//         dTempBufferPtr1_ + active_cidx * hStreamOffset_,
//         {subcarriers_, gnbPanelEl_, gnbPanelEl_});
//     auto mMatMul2 = matx::make_tensor<complex, 3>(
//         dTempBufferPtr1_ + active_cidx * hStreamOffset_,
//         {subcarriers_, gnbPanelEl_, gnbPanelEl_});
//     auto mInv = matx::make_tensor<complex, 3>(
//         dTempBufferPtr2_ + active_cidx * hStreamOffset_,
//         {subcarriers_, gnbPanelEl_, gnbPanelEl_});

//     auto mBeamformers = matx::slice<3>(beamformers.data(), {active_cidx, 0,
//     0, 0}, {matxDropDim, matxEnd, gnbPanelEl_, dlGnbLayers_});

//     auto mBeamformersTemp = matx::make_tensor<float, 3>(
//         (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_),
//         {subcarriers_, gnbPanelEl_, dlGnbLayers_});

//     auto mLayerTxEnergy3 = matx::make_tensor<float, 3>(
//         (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
//         {subcarriers_ / SUBCARRIERS_PER_PRB, SUBCARRIERS_PER_PRB,
//         dlGnbLayers_});

//     auto mLayerTxEnergy = matx::make_tensor<float, 2>(
//         (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
//         {subcarriers_, dlGnbLayers_});

//     auto mLayerTxEnergyK = matx::make_tensor<float, 2>(
//         (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_),
//         {subcarriers_ / SUBCARRIERS_PER_PRB, dlGnbLayers_});

//     auto mLayerTxEnergyKSel = matx::make_tensor<float, 3>(
//         (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
//         {nPrbs, maxUesPerPrb_, dlGnbLayers_});

//     auto mT = matx::make_tensor<float, 2>(
//         (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
//         {nPrbs, maxUesPerPrb_});

//     auto mE = matx::make_tensor<float, 2>(
//         dUeSnrPtr_ + active_cidx * ueSnrStreamOffset_, {nPrbs,
//         maxUesPerPrb_});

//     auto mTE = matx::make_tensor<float, 2>(
//         (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_),
//         {nPrbs, maxUesPerPrb_});
//     auto mEMin = matx::make_tensor<float, 1>(
//         (float *)(dTempBufferPtr1_ + active_cidx * hStreamOffset_), {nPrbs});

//     auto mL = matx::make_tensor<float, 1>(
//         (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_), {nPrbs});

//     auto mTDiv = matx::make_tensor<float, 2>(
//         (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
//         {nPrbs, maxUesPerPrb_});

//     auto mTESum = matx::make_tensor<float, 1>(
//         (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_), {nPrbs});

//     auto mNorm = matx::make_tensor<float, 1>(
//         (float *)(dTempBufferPtr2_ + active_cidx * hStreamOffset_),
//         {subcarriers_});

//     auto mPIndices = matx::make_tensor<int, 2>(
//         dPIndicesPtr_ + active_cidx * pIndicesStreamOffset_,
//         {subcarriers_, dlGnbLayers_});

//     auto mTotalLayers = matx::make_tensor<int, 1>(
//         dTotalLayersPtr_ + active_cidx * totalLayersStreamOffset_, {nPrbs});

//     auto mTotalLayers1 = matx::make_tensor<int, 1>(
//         dTotalLayersPtr_ + active_cidx * totalLayersStreamOffset_, {nPrbs});

//     auto mUidPorts =
//         matx::make_tensor<int, 3>(dUidPortsPtr_ + active_cidx *
//         uidPortOffset_,
//                                   {nPrbs, maxUesPerPrb_, dlGnbLayers_});

//     auto mNLayersPerUser = matx::make_tensor<int, 2>(
//         dNLayersPerUserPtr_ + active_cidx * nLayersPerUserStreamOffset_,
//         {nPrbs, maxUesPerPrb_});

//     auto mAvg = matx::make_tensor<float>(
//         (float *)(dTempBufferPtr_ + active_cidx * hStreamOffset_), {});

//     float factor =
//         sqrt(pow(10.0, gnbPower / 10.0) / static_cast<float>(gnbPanelEl_)) *
//         sqrt(static_cast<float>(gnbPanelEl_) /
//         static_cast<float>(subcarriers_));

//     (mBeamformers = 0).run(streams_[active_cidx]);

//     (mH = mH * factor).run(streams_[active_cidx]);

//     (mHTranspose = hermitianT(mH)).run(streams_[active_cidx]);

//     (mMatMul1 = matmul(mH, mHTranspose)).run(streams_[active_cidx]);

//     (diagPad(mMatMul1, mTotalLayers)).run(streams_[active_cidx]);

//     (mInv = inv(mMatMul1)).run(streams_[active_cidx]);

//     (mMatMul2 = matmul(mHTranspose, mInv)).run(streams_[active_cidx]);

//     // printf("mMatMul2 \n");
//     // print(mMatMul2);

//     (extractCols(mBeamformers, mMatMul2, mPIndices, mKMap))
//         .run(streams_[active_cidx]);

//     (extractCols1(mBeamformersList, mMatMul2, mPIndices))
//         .run(streams_[active_cidx]);

//     (mBeamformersTemp = abs(mBeamformersList)).run(streams_[active_cidx]);

//     (mBeamformersTemp = pow(mBeamformersTemp, 2)).run(streams_[active_cidx]);

//     (mLayerTxEnergy = sum(mBeamformersTemp, {1})).run(streams_[active_cidx]);

//     (mLayerTxEnergyK = sum(mLayerTxEnergy3, {1})).run(streams_[active_cidx]);

//     (mLayerTxEnergyKSel = 0).run(streams_[active_cidx]);
//     (selectEnergy(mLayerTxEnergyKSel, mLayerTxEnergyK, mUidPorts))
//         .run(streams_[active_cidx]);

//     (mT = sum(mLayerTxEnergyKSel, {2})).run(streams_[active_cidx]);
//     (mT = mT / SUBCARRIERS_PER_PRB).run(streams_[active_cidx]);
//     (mL = sum(mT, {1})).run(streams_[active_cidx]);

//     float noiseEnergyDBm =
//         -174.0 + 10.0 * log10(bw_ / static_cast<float>(subcarriers_)) +
//         ueNf_;
//     float N0 = powf(10.0, noiseEnergyDBm / 10.0);

//     (mL = (mTotalLayers1 / (mL * N0 + 1))).run(streams_[active_cidx]);
//     auto mLClone = mL.Clone<2>({matxKeepDim, maxUesPerPrb_});
//     (mE = (mNLayersPerUser / (mLClone * mT)) -
//     N0).run(streams_[active_cidx]);

//     (mEMin = rmin(mE, {1})).run(streams_[active_cidx]);

//     (mTDiv = mNLayersPerUser / mT).run(streams_[active_cidx]);

//     (selectEMin1(mE, mTDiv, mEMin)).run(streams_[active_cidx]);

//     (mTE = mT * mE).run(streams_[active_cidx]);

//     (mTESum = sum(mTE, {1})).run(streams_[active_cidx]);

//     (selectDivEMin2(mE, mTESum, mEMin)).run(streams_[active_cidx]);

//     (mulCols(mBeamformers, mE, mUidPorts, mKMap))
//         .run(streams_[active_cidx]);

//     (mE = round(100.0 * (10.0 * log10(mE / N0))) /
//     100).run(streams_[active_cidx]);

//     (mBeamformersTemp = norm(mBeamformers)).run(streams_[active_cidx]);

//     (mNorm = sum(mBeamformersTemp, {1, 2})).run(streams_[active_cidx]);

//     (mNorm = sqrt(mNorm)).run(streams_[active_cidx]);

//     (mAvg = mean(mNorm)).run(streams_[active_cidx]);

//     (mBeamformers = mBeamformers / mAvg).run(streams_[active_cidx]);
//     cudaMemcpyAsync(ueSnrVector_[active_cidx].data(),
//                     dUeSnrPtr_ + active_cidx * ueSnrStreamOffset_,
//                     sizeof(float) * nPrbs * maxUesPerPrb_,
//                     cudaMemcpyDeviceToHost, streams_[active_cidx]);

//     active_cidx++;
//   }
//   nvtxRangePop();
// }

void GenerateBmdl::cleanUp() {

  streams_.clear();

  for (int i = 0; i < streamEvents_.size(); i++) {
    cudaEventDestroy(streamEvents_[i]);
  }

  streamEvents_.clear();

  matxFree(dHPtr_);
  dHPtr_ = nullptr;
  matxFree(dPIndicesPtr_);
  dPIndicesPtr_ = nullptr;

  matxFree(dTempBufferPtr_);
  dTempBufferPtr_ = nullptr;
  matxFree(dTempBufferPtr1_);
  dTempBufferPtr1_ = nullptr;
  matxFree(dTempBufferPtr2_);
  dTempBufferPtr2_ = nullptr;
  matxFree(dTempBufferPtr3_);
  dTempBufferPtr3_ = nullptr;
  matxFree(dVHPtr_);
  dVHPtr_ = nullptr;
  matxFree(dVPtr_);
  dVPtr_ = nullptr;
  matxFree(dUPtr_);
  dUPtr_ = nullptr;
  matxFree(dSPtr_);
  dSPtr_ = nullptr;

  dUeSnrPtr_ = nullptr;
  matxFree(dUeSnrSVDPtr_);
  dUeSnrSVDPtr_ = nullptr;
  matxFree(dTotalLayersPtr_);
  dTotalLayersPtr_ = nullptr;
  matxFree(dNLayersPerUserPtr_);
  dNLayersPerUserPtr_ = nullptr;
  matxFree(dUidPortsPtr_);
  dUidPortsPtr_ = nullptr;

  for (int i = 0; i < vVector_.size(); i++) {
    cudaHostUnregister(vVector_[i].data());
    cudaHostUnregister(uVector_[i].data());
    cudaHostUnregister(sVector_[i].data());
  }
  vVector_.clear();
  uVector_.clear();
  sVector_.clear();

  for (int i = 0; i < ueSnrVector_.size(); i++) {
    cudaHostUnregister(ueSnrVector_[i].data());
    cudaHostUnregister(ueSnrSVDVector_[i].data());
  }
  ueSnrVector_.clear();
  ueSnrSVDVector_.clear();

  CUDA_CHECK_LAST_ERROR();
}

void GenerateBmdl::copyOutput(uint32_t subcarriers, uint32_t gnbPanelEl,
                              uint32_t dlGnbLayers, uint32_t uePanelEl,
                              uint32_t dlUeLayers, uint32_t maxUesPerPrb,
                              uint32_t nPrbs, uint32_t nCids) {
  for (uint32_t stream = 0; stream < nCids; stream++) {
  }
}

void GenerateBmdl::sync(uint32_t nCids) {

  for (uint32_t stream = 0; stream < nCids; stream++)
    cudaStreamSynchronize(streams_[stream]);
}

std::vector<std::vector<std::complex<float>>> &GenerateBmdl::getU() {
  return uVector_;
}
std::vector<std::vector<float>> &GenerateBmdl::getS() { return sVector_; }
std::vector<std::vector<std::complex<float>>> &GenerateBmdl::getV() {
  return vVector_;
}
std::vector<std::vector<float>> &GenerateBmdl::getUeSnrs() {
  return ueSnrVector_;
}
std::vector<std::vector<float>> &GenerateBmdl::getUeSnrsSVD() {
  return ueSnrSVDVector_;
}

void GenerateBmdl::setup(
    const aerialsim::Layers<aerialsim::cidType, aerialsim::uidType,
                            aerialsim::LayersValueType> &layers,
    const aerialsim::Ports<aerialsim::cidType, aerialsim::uidType,
                           aerialsim::PortsValueType> &ports,
    const aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                              aerialsim::CfrType::BE> &channels,
    matx::tensor_t<int, 2> &mChCidUidx_for_bmdl,
    const matx::tensor_t<int, 3> &h_prbsTensor,
    const aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>
        &associations_,
    const asimBeamformingMethod_t BF) {

  int nPrb = subcarriers_ / 12;

  cudaDeviceSynchronize();

  int active_cidx = 0;
  for (int c = 0; c < associations_.get_nTotalCells(); c++) {

    if (associations_.assoc_.nActiveUsersInCell(c) == 0)
      continue;

    int cid = associations_.get_cid(c);
    auto prbsTensor =
        matx::slice<2>(h_prbsTensor, {c, 0, 0},
                       {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

    CUDA_CHECK_LAST_ERROR();
    auto layersTensor = layers.items_per_user_per_cid.at(cid);
    auto nLayersTensor = layers.nitems_per_user_per_cid.at(cid);
    auto portTensor = ports.items_per_user_per_cid.at(cid);

    auto nLayersPerUserTensorForBmdl = make_tensor<int, 2>(
        dNLayersPerUserPtr_ + nLayersPerUserStreamOffset_ * active_cidx,
        {nPrb, maxUesPerPrb_});
    auto totalLayersTensor = make_tensor<int, 1>(
        dTotalLayersPtr_ + totalLayersStreamOffset_ * active_cidx, {nPrb});
    auto uidPortsTensor =
        make_tensor<int, 3>(dUidPortsPtr_ + uidPortOffset_ * active_cidx,
                            {nPrb, maxUesPerPrb_, dlGnbLayers_}, false);
    (uidPortsTensor = -1).run(streams_[active_cidx]);
    auto portIndicesTensor =
        make_tensor<int, 2>(dPIndicesPtr_ + pIndicesStreamOffset_ * active_cidx,
                            {subcarriers_, dlGnbLayers_}, false);
    (portIndicesTensor = -1).run(streams_[c]);

    if (BF == ASIM_BF_ZF) {
      auto outTensor = matx::make_tensor<aerialsim::ChannelsValueType, 3>(
          dHPtr_ + subcarriers_ * gnbPanelEl_ * gnbPanelEl_ * active_cidx,
          {subcarriers_, gnbPanelEl_, gnbPanelEl_});

      constructBmdlCh(outTensor, nLayersPerUserTensorForBmdl, totalLayersTensor,
                      uidPortsTensor, portIndicesTensor, channels(cid),
                      mChCidUidx_for_bmdl, layersTensor, nLayersTensor,
                      portTensor, prbsTensor, associations_.assoc_, ASIM_BF_ZF)
          .run(streams_[active_cidx]);
    } else if (BF == ASIM_BF_SVD || BF == ASIM_BF_NO_PREC) {
      auto outTensor = matx::make_tensor<aerialsim::ChannelsValueType, 3>(
          dHPtr_ +
              subcarriers_ * gnbPanelEl_ * gnbPanelEl_ *
                  active_cidx, // the buffer is in gnbPanelEl_ * gnbPanelEl_
          {subcarriers_, uePanelEl_, gnbPanelEl_});

      constructBmdlCh(outTensor, nLayersPerUserTensorForBmdl, totalLayersTensor,
                      uidPortsTensor, portIndicesTensor, channels(cid),
                      mChCidUidx_for_bmdl, layersTensor, nLayersTensor,
                      portTensor, prbsTensor, associations_.assoc_, BF)
          .run(streams_[active_cidx]);
    } else {
      THROW_AERIAL_SIM_EXCEPTION("BF not implemented");
    }
    CUDA_CHECK_LAST_ERROR();

    active_cidx++;
  }

  cudaDeviceSynchronize();

  CUDA_CHECK_LAST_ERROR();
}

} // namespace aerialsim
