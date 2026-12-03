// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "matx.h"

#include <cassert>
#include <chrono>
#include <cstdio>
// #include <cuda/std/ccomplex>
#include <cuda_profiler_api.h>
// #include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "asim.h"
#include "asim.hpp"
#include "prepare_dl_gpu.h"

using namespace std::chrono;
using namespace pybind11::literals;
using namespace matx;
// using complex = aerialsim::ChannelsValueType;

namespace aerialsim {

void PrepareDl::ofdmModGpu(uint32_t cp, uint32_t fftSize,
                           uint32_t subcarriers) {

  auto mSymbol =
      matx::make_tensor<complex, 1>(gen_freq_ptrs.dSymbolPtr_, {subcarriers});
  auto mModSymbol = matx::make_tensor<complex, 1>(gen_freq_ptrs.dModSymbolPtr_,
                                                  {fftSize + cp});
  auto mVec = matx::make_tensor<complex, 1>(gen_freq_ptrs.dFFTPtr_, {fftSize});
  auto mVecShifted =
      matx::make_tensor<complex, 1>(gen_freq_ptrs.dFFTShiftPtr_, {fftSize});
  auto mVecShiftedTime =
      matx::make_tensor<complex, 1>(gen_freq_ptrs.dFFTPtr_, {fftSize});

  nvtxRangePush("ofdmModGpu");

  (mModSymbol = 0).run(streams_[0]);
  (mVec = 0).run(streams_[0]);

  auto mVecSlice =
      mVec.Slice({(fftSize - subcarriers) / 2}, {(fftSize + subcarriers) / 2});
  (mVecSlice = mSymbol).run(streams_[0]);
  (mVecShifted = ifftshift1D(mVec)).run(streams_[0]);

  (mVecShiftedTime = ifft(mVecShifted, fftSize)).run(streams_[0]);
  (mModSymbol = concat(0, mVecShiftedTime.Slice({fftSize - cp}, {fftSize}),
                       mVecShiftedTime))
      .run(streams_[0]);
  nvtxRangePop();
}

void PrepareDl::initGenFreqTd(uint32_t nChannels, uint32_t gnbPanelNH,
                              uint32_t gnbPanelNV, uint32_t uePanelNH,
                              uint32_t uePanelNV, uint32_t cp, uint32_t fftSize,
                              uint32_t subcarriers, uint32_t filterSize,
                              uint32_t nSamples, uint32_t nUsers,
                              uint32_t nCids) {

  nvtxRangePush("initTd");
  cleanUpTd();

  uint32_t demSymbolSize = nChannels * subcarriers;

  [[maybe_unused]] uint32_t filterTensorSize =
      nChannels * nSamples * uePanelNH * uePanelNV * gnbPanelNH * gnbPanelNV *
      filterSize;
  uint32_t panelSizesProd = gnbPanelNH * gnbPanelNV * uePanelNH * uePanelNV;
  uint32_t convTensorSize =
      nChannels * panelSizesProd * nSamples * (filterSize + fftSize + cp - 1);
  uint32_t fftTensorSize = nChannels * panelSizesProd * nSamples * (fftSize);
  uint32_t demSymbolTensorSize = panelSizesProd * nSamples * demSymbolSize;

  uint32_t tempBufferSize = demSymbolTensorSize;

  associationsVector_.resize(nUsers);
  cudaHostRegister(associationsVector_.data(), nUsers * sizeof(uint32_t), 0);

  /// *** Memory allocation *** ///

  matxAlloc((void **)&gen_freq_ptrs.dModSymbolPtr_,
            sizeof(complex) * (fftSize + cp), MATX_ASYNC_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dSymbolPtr_,
            sizeof(complex) * demSymbolSize, MATX_ASYNC_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dConvPtr_, sizeof(complex) * convTensorSize,
            MATX_MANAGED_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dFFTPtr_, sizeof(complex) * fftTensorSize,
            MATX_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dFFTShiftPtr_,
            sizeof(complex) * fftTensorSize, MATX_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dDemSymbolPtr_,
            sizeof(complex) * demSymbolTensorSize, MATX_ASYNC_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dUserChannelIndicesPtr_,
            sizeof(uint32_t) * 2 * nUsers, MATX_ASYNC_DEVICE_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dAssociationsPtr_,
            sizeof(uint32_t) * nUsers, MATX_MANAGED_MEMORY);

  matxAlloc((void **)&gen_freq_ptrs.dChannelCidsPtr_,
            sizeof(uint32_t) * nChannels, MATX_ASYNC_DEVICE_MEMORY);
  matxAlloc((void **)&gen_freq_ptrs.dTempBufferPtr_,
            sizeof(float) * tempBufferSize, MATX_DEVICE_MEMORY);

  // cache FFT plan
  auto mFFT = matx::make_tensor<complex, 7>(
      gen_freq_ptrs.dFFTPtr_, {nChannels, nSamples, gnbPanelNH, gnbPanelNV,
                               uePanelNH, uePanelNV, fftSize});
  auto mConv = matx::make_tensor<complex, 7>(gen_freq_ptrs.dConvPtr_,
                                             {nChannels, nSamples, gnbPanelNH,
                                              gnbPanelNV, uePanelNH, uePanelNV,
                                              filterSize + fftSize + cp - 1});

  (mFFT = fft(
       mConv.Slice({0, 0, 0, 0, 0, 0, cp}, {matxEnd, matxEnd, matxEnd, matxEnd,
                                            matxEnd, matxEnd, cp + fftSize}),
       fftSize))
      .run(streams_[0]);

  // Initialize Symbol
  auto mSymbol =
      matx::make_tensor<complex, 1>(gen_freq_ptrs.dSymbolPtr_, {subcarriers});
  complex val(1.0, 0.0);
  (mSymbol = val).run(streams_[0]);
  // modulate symbol
  ofdmModGpu(cp, fftSize, subcarriers);

  nvtxRangePop();
}

void PrepareDl::cleanUpTd() {

  /// *** Memory dallocation *** ///

  matxFree(gen_freq_ptrs.dModSymbolPtr_);
  gen_freq_ptrs.dModSymbolPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dSymbolPtr_);
  gen_freq_ptrs.dSymbolPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dConvPtr_);
  gen_freq_ptrs.dConvPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dFFTPtr_);
  gen_freq_ptrs.dFFTPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dFFTShiftPtr_);
  gen_freq_ptrs.dFFTShiftPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dDemSymbolPtr_);
  gen_freq_ptrs.dDemSymbolPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dUserChannelIndicesPtr_);
  gen_freq_ptrs.dUserChannelIndicesPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dChannelCidsPtr_);
  gen_freq_ptrs.dChannelCidsPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dAssociationsPtr_);
  gen_freq_ptrs.dAssociationsPtr_ = nullptr;

  matxFree(gen_freq_ptrs.dTempBufferPtr_);
  gen_freq_ptrs.dTempBufferPtr_ = nullptr;

  if (associationsVector_.size() > 0) {
    cudaHostUnregister(associationsVector_.data());
    associationsVector_.clear();
  }

  CUDA_CHECK_LAST_ERROR();
}

std::vector<aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                                aerialsim::CfrType::BE>> &
PrepareDl::runGenFreqTd(const std::vector<int> &cids_filter,
                        const std::vector<std::vector<int>> &uids_filter,
                        uint32_t filterSize, int nCids) {

  auto &filter = filters_[0];

  int fftSize = config_.fft_size;
  int subcarriers = config_.subcarriers;
  int gnbPanelNH = config_.gnb_panel_nh;
  int gnbPanelNV = config_.gnb_panel_nv;
  int uePanelNH = config_.ue_panel_nh;
  int uePanelNV = config_.ue_panel_nv;
  int nSamples = config_.symbols;
  int cp = config_.cp;

  uint32_t demSymbolSize =
      (((fftSize + subcarriers) / 2) - ((fftSize - subcarriers) / 2));

  int nChannel_offset = 0;
  for (int c = 0; c < nCids; c++) {

    int nChannels = filter.uids[c].size();

    auto mcirs = matx::make_tensor<complex, 7>((complex *)filter.data[c].Data(),
                                               {nChannels, nSamples, gnbPanelNH,
                                                gnbPanelNV, uePanelNH,
                                                uePanelNV, filterSize});
    // MatX
    auto mModSymbol = matx::make_tensor<complex, 1>(
        gen_freq_ptrs.dModSymbolPtr_, {fftSize + cp});

    auto mFFT = matx::make_tensor<complex, 7>(
        gen_freq_ptrs.dFFTPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * fftSize),
        {nChannels, nSamples, gnbPanelNH, gnbPanelNV, uePanelNH, uePanelNV,
         fftSize});
    auto mFFT2 = matx::make_tensor<complex, 2>(
        gen_freq_ptrs.dFFTPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * fftSize),
        {nChannels * nSamples * gnbPanelNH * gnbPanelNV * uePanelNH * uePanelNV,
         fftSize});
    auto mFFTShift = matx::make_tensor<complex, 7>(
        gen_freq_ptrs.dFFTShiftPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * fftSize),
        {nChannels, nSamples, gnbPanelNH, gnbPanelNV, uePanelNH, uePanelNV,
         fftSize});
    auto mDemSymbol = matx::make_tensor<complex, 7>(
        gen_freq_ptrs.dDemSymbolPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * demSymbolSize),
        {nChannels, nSamples, gnbPanelNH, gnbPanelNV, uePanelNH, uePanelNV,
         demSymbolSize});
    auto mConv = matx::make_tensor<complex, 7>(
        gen_freq_ptrs.dConvPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * (filterSize + fftSize + cp - 1)),
        {nChannels, nSamples, gnbPanelNH, gnbPanelNV, uePanelNH, uePanelNV,
         filterSize + fftSize + cp - 1});
    auto mConv2 = matx::make_tensor<complex, 2>(
        gen_freq_ptrs.dConvPtr_ +
            nChannel_offset * (nSamples * gnbPanelNH * gnbPanelNV * uePanelNH *
                               uePanelNV * (filterSize + fftSize + cp - 1)),
        {nChannels * nSamples * gnbPanelNH * gnbPanelNV * uePanelNH * uePanelNV,
         filterSize + fftSize + cp - 1});
    auto mDemSymbolP = matx::make_tensor<complex, 7>(
        gen_freq_ptrs.dConvPtr_ +
            nChannel_offset * (nSamples * subcarriers * uePanelNH * uePanelNV *
                               gnbPanelNH * gnbPanelNV),
        {nChannels, nSamples, subcarriers, uePanelNH, uePanelNV, gnbPanelNH,
         gnbPanelNV});

    (lcollapse<6>(mConv) =
         matx::conv1d(lcollapse<6>(mcirs), mModSymbol,
                      matx::matxConvCorrMode_t::MATX_C_MODE_FULL))
        .run(streams_[0]);

    (mFFT2 = fft(mConv2.Slice({0, cp}, {matxEnd, cp + fftSize}), fftSize))
        .run(streams_[0]);
    (mFFTShift = fftshift1D(mFFT)).run(streams_[0]);

    (mDemSymbol =
         mFFTShift.Slice({0, 0, 0, 0, 0, 0, (fftSize - subcarriers) / 2},
                         {matxEnd, matxEnd, matxEnd, matxEnd, matxEnd, matxEnd,
                          (fftSize + subcarriers) / 2}))
        .run(streams_[0]);

    (mDemSymbolP = mDemSymbol.Permute({0, 1, 6, 4, 5, 2, 3})).run(streams_[0]);

    nChannel_offset += filter.uids[c].size();
  }

  CUDA_CHECK_LAST_ERROR();

  // form Channels
  channels_.clear(); // only keep one slot channel.
  aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                      aerialsim::CfrType::BE>::MatXDictType channel_data;
  aerialsim::Channels<aerialsim::ChannelsValueType, int, int,
                      aerialsim::CfrType::BE>::UserIndexDictType user_idx_map;
  nChannel_offset = 0;
  for (int c = 0; c < nCids; c++) {
    uint32_t cid = filter.cids[c];
    uint32_t nUes = filter.uids[c].size();
    auto tensor = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
        gen_freq_ptrs.dConvPtr_ +
            nChannel_offset * (nSamples * subcarriers * uePanelNH * uePanelNV *
                               gnbPanelNH * gnbPanelNV),
        {nUes, nSamples, subcarriers, uePanelNH * uePanelNV,
         gnbPanelNH * gnbPanelNV});
    channel_data.emplace(cid, tensor);

    std::unordered_map<int, py::ssize_t> uid_map;
    for (int u = 0; u < nUes; u++) {
      int uid = filter.uids[c][u];
      uid_map.emplace(uid, u);
    }
    user_idx_map.emplace(cid, uid_map);

    // debug
    // if (cid == 46){
    //   cudaDeviceSynchronize();
    //   printf("channel_data: \n");
    //   auto tensor_tmp = matx::make_tensor<aerialsim::ChannelsValueType, 5>(
    //                 {nUes, nSamples, subcarriers, uePanelNH * uePanelNV,
    //                 gnbPanelNH * gnbPanelNV});
    //   (tensor_tmp = tensor).run(streams_[0]);
    //   cudaDeviceSynchronize();
    //   print(tensor_tmp.Slice<2>({2, 0, 0,0,0},{matxDropDim,matxDropDim,
    //   matxDropDim, matxEnd,matxEnd}));
    // }

    nChannel_offset += nUes;
  }

  bool downsample_dl = false;
  bool downsample_ul = false;
  channels_.emplace_back(aerialsim::Channels<aerialsim::ChannelsValueType, int,
                                             int, aerialsim::CfrType::BE>(
      config_, channel_data, user_idx_map, downsample_dl, downsample_ul));

  return channels_;
}

pybind11::array_t<std::complex<float>> PrepareDl::getFreqChannels(int nChannels,
                                                                  bool is_td) {

  py::buffer_info buf = {
      gen_freq_ptrs.dConvPtr_,     // Pointer to the data
      sizeof(std::complex<float>), // Size of each element (std::complex<float>)
      py::format_descriptor<std::complex<float>>::format(), // Format descriptor
      5, // Number of dimensions
      {nChannels, config_.symbols, config_.subcarriers, config_.ue_panel_el(),
       config_.gnb_panel_el()}, // shape                             // Shape of
                                // the array
      {config_.symbols * config_.subcarriers * config_.ue_panel_el() *
           config_.gnb_panel_el() * sizeof(std::complex<float>),
       config_.subcarriers * config_.ue_panel_el() * config_.gnb_panel_el() *
           sizeof(std::complex<float>),
       config_.ue_panel_el() * config_.gnb_panel_el() *
           sizeof(std::complex<float>),
       config_.gnb_panel_el() * sizeof(std::complex<float>),
       sizeof(std::complex<float>)} // Strides
  };

  return py::array_t<std::complex<float>>(buf);

  // TensorViewToNumpy is too slow
  // auto tensor = matx::make_tensor<aerialsim::ChannelsValueType,
  // 5>(gen_freq_ptrs.dConvPtr_, {nChannels, config_.symbols,
  // config_.subcarriers, config_.ue_panel_el(), config_.gnb_panel_el()});

  // auto pb = std::make_unique<matx::detail::MatXPybind>();

  // auto np_ten = pb->TensorViewToNumpy(tensor);
  // return  np_ten;
}

std::vector<uint32_t> &PrepareDl::getAssociations() {
  return associationsVector_;
}

} // namespace aerialsim