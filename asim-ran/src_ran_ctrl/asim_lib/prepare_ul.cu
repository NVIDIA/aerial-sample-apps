// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "prepare_ul.hpp"

namespace aerialsim {

template <typename OutputType, typename AType, typename BType>
class SimpleMatMul
    : public matx::BaseOp<SimpleMatMul<OutputType, AType, BType>> {
  OutputType output_;
  const AType A; // should be {subcarriers, symbols, ant, layers}
  const BType B; // {subcarriers, symbols, layers, 1}

public:
  SimpleMatMul(OutputType output, const AType _A, const BType _B)
      : output_(output), A(_A), B(_B) {}

  __device__ inline void operator()(matx::index_t i, matx::index_t j,
                                    matx::index_t k, matx::index_t l) {
    typename OutputType::value_type sum = 0;

    for (int L = 0; L < A.Size(A.Rank() - 1); L++) {
      sum += A(i, j, k, L) * B(i, j, L, l);
    }
    output_(i, j, k, l) = sum;
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    if (i < AType::Rank() - 1)
      return A.Size(i);
    else
      return B.Size(BType::Rank() - 1);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return BType::Rank();
  }
};

template <typename FrameType>
auto modulate(const Config &config, const FrameType &subframe, int layers,
              cudaStream_t stream) {
  MATX_NVTX_START("modulate", matx::MATX_NVTX_LOG_USER);
  using frame_scalar = typename FrameType::value_type;

  auto modulated_signal = matx::make_tensor<frame_scalar>(
      {layers, config.symbols, (config.fft_size + config.cp)},
      matx::MATX_ASYNC_DEVICE_MEMORY, stream);

  // fft_size = 4096, subcarriers = 3276
  // vec_subframe = (4096 + 3276)/2 = 3686
  auto vec_all =
      matx::make_tensor<frame_scalar>({layers, config.symbols, config.fft_size},
                                      matx::MATX_ASYNC_DEVICE_MEMORY, stream);
  (modulated_signal = 0).run(stream);
  (vec_all = 0).run(stream);

  auto vec_subframe = matx::slice<3>(
      vec_all, {0, 0, (config.fft_size - config.subcarriers) >> 1},
      {matx::matxEnd, matx::matxEnd,
       (config.fft_size + config.subcarriers) >> 1});
  (vec_subframe = subframe.Permute({2, 1, 0})).run(stream);

  auto ifft_vec_all = matx::make_tensor<frame_scalar>(
      vec_all.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY, stream);
  (ifft_vec_all = 0).run(stream);
  (ifft_vec_all = matx::ifft(matx::ifftshift1D(vec_all), {2}, config.fft_size))
      .run(stream);

  (modulated_signal.Slice({0, 0, 0},
                          {matx::matxEnd, matx::matxEnd, config.cp}) =
       ifft_vec_all.Slice({0, 0, config.fft_size - config.cp},
                          {matx::matxEnd, matx::matxEnd, config.fft_size}))
      .run(stream);

  (modulated_signal.Slice({0, 0, config.cp}, {matx::matxEnd, matx::matxEnd,
                                              matx::matxEnd}) = ifft_vec_all)
      .run(stream);

  return modulated_signal;
}

/**
 * @brief Transfer time domain signal to frequency domain signals.
 * @param frame Output tensor with dimension {config.subcarriers,
 * config.symbols, ue antennas}.
 * @param config BE configurations.
 * @param signal Input tensor of time domain signals, with dimension
 * {config.gnb_panel_el(), config.symbols, config.fft_size + config.cp}
 * @param stream cuda stream
 * @return Freq domain signal frame.
 */
template <typename SignalType>
auto demodulate(matx::tensor_t<FiltersValueType, 3> &frame,
                const Config &config, const SignalType &signal,
                cudaStream_t stream) {
  MATX_NVTX_START("demodulate", matx::MATX_NVTX_LOG_USER);
  using signal_scalar = typename SignalType::value_type;

  // note in modulate we made modulated_signal {layers, config.symbols,
  // (fft_size+cp)}
  auto signal_slice = matx::slice<3>(
      signal, {0, 0, config.cp}, {matx::matxEnd, matx::matxEnd, matx::matxEnd});
  auto vec = matx::make_tensor<signal_scalar>(
      signal_slice.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY, stream);
  (vec = 0.).run(stream);
  auto vec2 = matx::make_tensor<signal_scalar>(
      signal_slice.Shape(), matx::MATX_ASYNC_DEVICE_MEMORY, stream);
  (vec2 = 0.).run(stream);

  (vec = matx::fft(signal_slice, {2}, config.fft_size)).run(stream);
  (vec2 = matx::fftshift1D(vec)).run(stream);

  auto vec_slice = vec2.Slice(
      {0, 0,
       static_cast<matx::index_t>((config.fft_size - config.subcarriers) >> 1)},
      {matx::matxEnd, matx::matxEnd,
       static_cast<matx::index_t>((config.fft_size + config.subcarriers) >>
                                  1)});

  (frame = vec_slice.Permute({2, 1, 0})).run(stream);
}

/**
 * @brief Channel convolution.
 * *Channel convolution for each Tx antenna and Rx antenna pair, at symbol sidx;
 * *Sum up the signal across all Rx antennas at each Tx.
 * This function performs channel convolution between transmit signals and
 * channel impulse responses. Note: This operation represents a significant
 * portion of the compute time in prepare_ul, as it must process convolutions
 * across all Tx-Rx antenna pairs and symbols.
 * @param cid_rx_td_signal Output tensor of the recieved signals at each rx,
 * with dimension {symbols, rx antennas, conv_size}.
 * @param config BE configurations.
 * @param cirs CIRs, with dimension {symbols, gnb_h, gnb_v, ue_h, ue_v, filter
 * size}
 * @param signal Input signals from tx, with dimension {tx layers,
 * config.symbols, (config.fft_size + config.cp)}
 * @param stream cuda stream
 * @return Freq domain signal frame.
 */
template <typename BufferType, typename CirsType_uid, typename SignalType>
auto mt_conv(BufferType &cid_rx_td_signal, const Config &config,
             const CirsType_uid &cirs_reshaped_pad, const SignalType &signal,
             matx::tensor_t<typename SignalType::type, 4> &conv_rx_tx_pad,
             cudaStream_t stream) {
  MATX_NVTX_START("mt_conv", matx::MATX_NVTX_LOG_USER);

  // signal_perm {sidx, tx layers, (config.fft_size + config.cp)}
  auto signal_perm = signal.Permute({1, 0, 2});

  // cirs_reshaped_pad {sidx, gnb ant, ue ant, filter size}
  // cid_rx_td_signal {sidx, gnb ant, (config.fft_size + config.cp + fs - 1)}

  // reshape to {gnb ant, ue ant, filter size}
  // sidx x rx ant x tx ant x time samples
  (conv_rx_tx_pad = matx::conv1d(
       cirs_reshaped_pad,
       matx::clone<4>(signal_perm, {matx::matxKeepDim, cid_rx_td_signal.Size(1),
                                    matx::matxKeepDim, matx::matxKeepDim}),
       {3}, matx::matxConvCorrMode_t::MATX_C_MODE_FULL,
       matx::matxConvCorrMethod_t::MATX_C_METHOD_FFT))
      .run(stream);

  // truncate
  auto conv_rx_tx = matx::slice(
      conv_rx_tx_pad, {0, 0, 0, 0},
      {matx::matxEnd, matx::matxEnd, matx::matxEnd, cid_rx_td_signal.Size(2)});
  (cid_rx_td_signal = matx::sum(conv_rx_tx, {2}))
      .run(stream); // sum up across Tx antennas
}

std::unordered_map<uidType, fd_signal_type> prepare_tx_tf_pusch(
    const Config &config, const Associations<cidType, uidType> &associations,
    const std::unordered_map<cidType, fd_signal_type> &pusch_tx_fd_signal,
    const Schedule<uidType> &schedule, const Filters<cidType> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const asimBeamformingMethod_t algo, const cudaStream_t &stream) {

  std::unordered_map<uidType, fd_signal_type> tx_fd_signal;

  for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
    auto cid = associations.get_cid(cidx);

    for (int uidx_in_cidx = 0;
         uidx_in_cidx < associations.get_nusers_cidx(cidx); ++uidx_in_cidx) {
      auto uid = associations.get_uid(cidx, uidx_in_cidx);

      if (schedule[uid](0) < 0) {
        continue;
      }

      auto start_sc = schedule[uid](0) * config.subcarriers_per_prb;
      auto end_sc = schedule[uid](1) * config.subcarriers_per_prb;

      auto uid_ports = ports(cid, uid);

      auto tx_fd_signal_cid = pusch_tx_fd_signal.at(cid);

      auto rnti_tx_fd_signal_shp = tx_fd_signal_cid.Shape();
      rnti_tx_fd_signal_shp[2] = config.ue_panel_el();

      // make copy of tx_fd_signal_cid
      auto rnti_tx_fd_signal =
          matx::make_tensor<FiltersValueType>(rnti_tx_fd_signal_shp);
      rnti_tx_fd_signal.PrefetchDevice(stream);

      auto tx_fd_signal_slice = tx_fd_signal_cid.Slice<3>(
          {start_sc, 0, 0}, {end_sc, matx::matxEnd, matx::matxEnd});

      // zero-initialize to zero out range not within [start_sc, end_sc] x
      // [uid_ports]
      (rnti_tx_fd_signal = 0).run(stream);

      // we're only in interested in copying uid_ports portion of the signal
      // from start_sc to end_Sc
      auto rnti_tx_fd_signal_slice =
          matx::slice<3>(rnti_tx_fd_signal, {start_sc, 0, 0},
                         {end_sc, matx::matxEnd, matx::matxEnd});
      if (algo == ASIM_BF_ZF || algo == ASIM_BF_NO_PREC) {
        auto temp = matx::make_tensor<FiltersValueType, 3>(
            {tx_fd_signal_slice.Size(0), tx_fd_signal_slice.Size(1),
             uid_ports.Size(0)},
            matx::MATX_ASYNC_DEVICE_MEMORY);
        (temp = matx::remap<2>(tx_fd_signal_slice, uid_ports)).run(stream);
        (matx::remap<2>(rnti_tx_fd_signal_slice, layers(cid, uid)) = temp)
            .run(stream);
      } else {
        // just copy for SVD
        (rnti_tx_fd_signal_slice = tx_fd_signal_slice).run(stream);
      }

      // for ZF or no precoder, average power across layers. SVD case is
      // handled by UE beamformer
      if (algo == ASIM_BF_ZF || algo == ASIM_BF_NO_PREC)
        (rnti_tx_fd_signal /= std::sqrt(1.0f * uid_ports.Size(0))).run(stream);

      tx_fd_signal.emplace(uid, rnti_tx_fd_signal);
    }
  }

  cudaStreamSynchronize(stream);

  return tx_fd_signal;
}

matx::tensor_t<FiltersValueType, 4>
prepare_ul(const Config &config,
           const Associations<cidType, uidType> &associations,
           const Schedule<uidType> &schedule, const Filters<cidType> &channels,
           const std::unordered_map<uidType, fd_signal_type> &tx_fd_signal,
           const int fs, const uint64_t seed, bool td_channel,
           bool disableInterf, bool disableNoise, cudaStream_t stream) {

  MATX_NVTX_START("Prepare UL", matx::MATX_NVTX_LOG_USER);

  matx::tensor_t<FiltersValueType, 4> rx_fd_signal_all =
      matx::make_tensor<FiltersValueType, 4>(
          {associations.get_nTotalCells(), config.subcarriers, config.symbols,
           config.gnb_panel_el()});

  auto noise_var_dbm =
      -174. + 10. * log10(config.fft_size * config.scs * 1.) + config.gnb_nf;
  auto noise_std = (float)sqrt(pow(10., (noise_var_dbm - 30) / 10));

  auto cid_rx_td_signal_all = matx::make_tensor<FiltersValueType>(
      {static_cast<matx::index_t>(associations.get_nTotalCells()),
       config.gnb_panel_el(), (config.fft_size + config.cp) * config.symbols});
  cid_rx_td_signal_all.PrefetchDevice(stream);
  (cid_rx_td_signal_all = 0).run(stream);

  [[maybe_unused]] auto check_cuda = [](int line) {
    auto e = cudaGetLastError();
    if (e != cudaSuccess) {
      THROW_AERIAL_SIM_EXCEPTION(std::to_string(line) + ":" +
                                 std::string(cudaGetErrorString(e)));
    }
  };

  [[maybe_unused]] auto check_mem = []() {
    size_t free_byte;
    size_t total_byte;
    auto result = cudaMemGetInfo(&free_byte, &total_byte);
    if (result == cudaSuccess) {
      std::cout << "Free: " << free_byte << " "
                << "Total: " << total_byte << std::endl;
    }
  };

  // Calculate interference relationships
  // interference[cidx] = {icidx, get_uidx(cidx,uid)}
  std::vector<std::vector<std::pair<int, int>>> interference(
      associations.get_nTotalCells());
  std::vector<matx::tensor_t<double, 1>> interference_std(
      associations.get_nTotalCells());
  std::vector<matx::tensor_t<bool, 1>> interference_above(
      associations.get_nTotalCells()); // above noise floor
  if (!disableInterf) {
    // Scan for sizes
    for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
      auto cid = associations.get_cid(cidx);
      for (int icidx = 0; icidx < associations.get_nTotalCells(); icidx++) {
        if (icidx != cidx) {
          // go through all keys in channels
          for (int uidx_in_cidx = 0; uidx_in_cidx < size(channels.uids[cidx]);
               ++uidx_in_cidx) {
            // # the interfering ue may not have rays with cid
            auto iuid = channels.get_uid(cidx, uidx_in_cidx);
            if (associations.uidx_in_cidx[icidx].count(iuid) > 0) {
              interference[cidx].push_back({icidx, uidx_in_cidx});
            }
          }
        }
      }
    }
    // Copy to interference_std
    for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
      auto cid = associations.get_cid(cidx);

      if (interference[cidx].size() > 0) {
        // check_mem();
        interference_std[cidx].Shallow(matx::make_tensor<double>(
            {static_cast<matx::index_t>(interference[cidx].size())}));

        // check_mem();
        auto interference_std_cid = interference_std[cidx];

        interference_above[cidx].Shallow(matx::make_tensor<bool>(
            {static_cast<matx::index_t>(interference[cidx].size())}));
        auto interference_above_cid = interference_above[cidx];
        (interference_above_cid = true).run(stream);

        auto interference_uids = matx::make_tensor<int>(
            {static_cast<matx::index_t>(size(interference[cidx]))});

        for (int i = 0; i < size(interference[cidx]); i++) {
          interference_uids(i) = std::get<1>(interference[cidx][i]);
        }

        auto filter_cidx = channels.get_cidx(cid);

        auto remap =
            matx::remap<0>(channels.get_filter(filter_cidx), interference_uids);

        // Slice based on label first
        auto channels_slice =
            matx::slice<2>(remap, {0, 0, 0, 0, 0, 0, 0},
                           {matx::matxEnd, matx::matxDropDim, matx::matxDropDim,
                            matx::matxDropDim, matx::matxDropDim,
                            matx::matxDropDim, matx::matxEnd});

        auto perm =
            matx::detail::getPermuteDims<decltype(channels_slice)::Rank()>({1});

        auto in = matx::pow(matx::abs(channels_slice), 2.);

        (interference_std_cid = matx::sqrt(matx::real(matx::sum(in, {1}))))
            .run(stream);

        check_cuda(__LINE__);

        // set whether particular interference uids are above the nosie floor
        matx::IF(td_channel and config.ue_panel_el() * interference_std_cid <
                                    0.1 * noise_std,
                 interference_above_cid = false)
            .run(stream);

        check_cuda(__LINE__);
        cudaStreamSynchronize(stream);
      }
    }
  }

  const matx::index_t conv_size = (config.fft_size + config.cp) + fs - 1;
  auto buffers = matx::make_tensor<FiltersValueType>(
      {config.symbols, config.gnb_panel_el(), conv_size},
      matx::MATX_ASYNC_DEVICE_MEMORY, stream);

  (buffers = 0).run(stream);

  // zero padding used to take fast_path for cufft.
  // Since fft_size (signal_size + filter_size - 1) = 8479
  // According to cufft we can get the fast-path if the size is made up of the
  // product of powers of primes If we pad by 1, 8480 = 2^5 x 5^1 x 53^1
  constexpr int zero_pad = 1;

  // Create conv_rx_tx_pad once and reuse throughout
  auto conv_rx_tx_pad = matx::make_tensor<typename fd_signal_type::value_type>(
      {buffers.Size(0), buffers.Size(1), config.ue_panel_el(),
       buffers.Size(2) + zero_pad},
      matx::MATX_ASYNC_DEVICE_MEMORY, stream);

  for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
    auto cid = associations.get_cid(cidx);

    auto filter_cidx = channels.get_cidx(cid);

    auto cid_rx_td_signal = cid_rx_td_signal_all.Slice<2>(
        {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

    for (int uidx_in_cidx = 0;
         uidx_in_cidx < associations.get_nusers_cidx(cidx); ++uidx_in_cidx) {
      auto uid = associations.get_uid(cidx, uidx_in_cidx);

      if (tx_fd_signal.find(uid) == tx_fd_signal.end())
        continue;

      auto rnti_tx_td_signal =
          modulate(config, tx_fd_signal.at(uid), config.ue_panel_el(), stream);

      auto start_sc = schedule[uid](0) * config.subcarriers_per_prb;
      auto end_sc = schedule[uid](1) * config.subcarriers_per_prb;

      // To achieve E[|g*x[n]|^2] = 1
      float factor = std::sqrt(1.0 * config.ue_panel_el());
      if (start_sc >= 0) { // pusch
        factor *= config.fft_size / std::sqrt(end_sc - start_sc);
      } else { // srs xtf normalized at gen_srs_tx_tf()
        factor *= config.fft_size / 1.0;
      }

      (rnti_tx_td_signal *= factor).run(stream);

      const matx::index_t conv_size =
          rnti_tx_td_signal.Size(rnti_tx_td_signal.Rank() - 1) + fs - 1;

      auto cirs_uid =
          channels.get_filter(filter_cidx, channels.get_uidx(filter_cidx, uid));
      auto cirs_uid_reshaped = matx::make_tensor<FiltersValueType, 4>(
          {cirs_uid.Size(0), cirs_uid.Size(1) * cirs_uid.Size(2),
           cirs_uid.Size(3) * cirs_uid.Size(4), cirs_uid.Size(5) + zero_pad},
          matx::MATX_ASYNC_DEVICE_MEMORY, stream);

      auto el_sqrt_power = (float)std::sqrt(
          std::pow(10., (config.get_ue_power_by_uid(uid) - 30) / 10.) /
          config.ue_panel_el());

      (cirs_uid_reshaped = matx::concat(
           3,
           el_sqrt_power *
               matx::reshape<4>(
                   cirs_uid,
                   {static_cast<int>(cirs_uid.Size(0)),
                    static_cast<int>(cirs_uid.Size(1) * cirs_uid.Size(2)),
                    static_cast<int>(cirs_uid.Size(3) * cirs_uid.Size(4)),
                    static_cast<int>(cirs_uid.Size(5))}),
           matx::zeros<FiltersValueType, 4>(
               {static_cast<int>(cirs_uid.Size(0)),
                static_cast<int>(cirs_uid.Size(1) * cirs_uid.Size(2)),
                static_cast<int>(cirs_uid.Size(3) * cirs_uid.Size(4)),
                static_cast<int>(zero_pad)})))
          .run(stream);

      mt_conv(buffers, config, cirs_uid_reshaped, rnti_tx_td_signal,
              conv_rx_tx_pad, stream);

      for (int sidx = 0; sidx < config.symbols; sidx++) {
        auto buffers_sidx = buffers.Slice<2>(
            {sidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

        auto buffers_slice = buffers_sidx.Slice(
            {0, 0}, {matx::matxEnd, config.fft_size + config.cp});
        auto cid_rx_td_signal_slice = cid_rx_td_signal.Slice<2>(
            {0, sidx * (config.fft_size + config.cp)},
            {matx::matxEnd, (sidx + 1) * (config.fft_size + config.cp)});
        (cid_rx_td_signal_slice += buffers_slice).run(stream);
      }
    }

    if (!disableInterf) {
      // Calculate interference contributions
      for (int int_i = 0; int_i < interference[cidx].size(); int_i++) {
        if (interference_above[cidx](int_i)) {
          // get actual index
          auto [icidx, uidx_in_cidx] = interference[cidx][int_i];
          auto iuid = channels.get_uid(cidx, uidx_in_cidx);

          auto cirs_iuid = channels.get_filter(
              filter_cidx, channels.get_uidx(filter_cidx, iuid));
          auto cirs_iuid_reshaped = matx::make_tensor<FiltersValueType, 4>(
              {cirs_iuid.Size(0), cirs_iuid.Size(1) * cirs_iuid.Size(2),
               cirs_iuid.Size(3) * cirs_iuid.Size(4),
               cirs_iuid.Size(5) + zero_pad},
              matx::MATX_ASYNC_DEVICE_MEMORY, stream);

          auto el_sqrt_power = (float)std::sqrt(
              std::pow(10., (config.get_ue_power_by_uid(iuid) - 30) / 10.) /
              config.ue_panel_el());

          (cirs_iuid_reshaped = matx::concat(
               3,
               el_sqrt_power *
                   matx::reshape<4>(
                       cirs_iuid,
                       {static_cast<int>(cirs_iuid.Size(0)),
                        static_cast<int>(cirs_iuid.Size(1) * cirs_iuid.Size(2)),
                        static_cast<int>(cirs_iuid.Size(3) * cirs_iuid.Size(4)),
                        static_cast<int>(cirs_iuid.Size(5))}),
               matx::zeros<FiltersValueType, 4>(
                   {static_cast<int>(cirs_iuid.Size(0)),
                    static_cast<int>(cirs_iuid.Size(1) * cirs_iuid.Size(2)),
                    static_cast<int>(cirs_iuid.Size(3) * cirs_iuid.Size(4)),
                    static_cast<int>(zero_pad)})))
              .run(stream);

          if (tx_fd_signal.find(iuid) == tx_fd_signal.end()) {
            continue;
          }

          auto iuid_tx_td_signal = modulate(config, tx_fd_signal.at(iuid),
                                            config.ue_panel_el(), stream);

          auto start_sc = schedule[iuid](0) * config.subcarriers_per_prb;
          auto end_sc = schedule[iuid](1) * config.subcarriers_per_prb;

          float factor = std::sqrt(1.0 * config.ue_panel_el());
          if (start_sc >= 0) { // pusch
            factor *= config.fft_size / std::sqrt(end_sc - start_sc);
          } else { // srs xtf normalized at gen_srs_tx_tf()
            factor *= config.fft_size / 1.0;
          }

          (iuid_tx_td_signal *= factor).run(stream);

          const matx::index_t conv_size =
              iuid_tx_td_signal.Size(iuid_tx_td_signal.Rank() - 1) + fs - 1;

          (buffers = 0).run(stream);

          mt_conv(buffers, config, cirs_iuid_reshaped, iuid_tx_td_signal,
                  conv_rx_tx_pad, stream);

          for (int sidx = 0; sidx < config.symbols; sidx++) {
            auto buffers_sidx =
                buffers.Slice<2>({sidx, 0, 0}, {matx::matxDropDim,
                                                matx::matxEnd, matx::matxEnd});

            auto buffers_slice = buffers_sidx.Slice(
                {0, 0}, {matx::matxEnd, config.fft_size + config.cp});
            auto cid_rx_td_signal_slice = cid_rx_td_signal.Slice<2>(
                {0, sidx * (config.fft_size + config.cp)},
                {matx::matxEnd, (sidx + 1) * (config.fft_size + config.cp)});
            (cid_rx_td_signal_slice += buffers_slice).run(stream);
          }
        }
      }
    }

    check_cuda(__LINE__);

    // Noise injection for cid
    if (!disableNoise) {
      using RandomType = FiltersValueType;
      auto noise = noise_std / std::sqrt(2.f) *
                   matx::random<RandomType>(cid_rx_td_signal.Shape(),
                                            matx::NORMAL, seed);
      (cid_rx_td_signal += noise).run(stream);
    }

    // Demodulation
    auto cid_rx_td_signal_reshape = matx::reshape(
        cid_rx_td_signal, {static_cast<int32_t>(cid_rx_td_signal.Size(0)),
                           config.symbols, config.fft_size + config.cp});

    // cid_rx_fd_singal[subcarriers, symbols, layers]
    auto cid_rx_fd_signal = matx::slice<3>(
        rx_fd_signal_all, {cidx, 0, 0, 0},
        {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

    demodulate(cid_rx_fd_signal, config, cid_rx_td_signal_reshape, stream);

    // convert back to freq domain power
    (cid_rx_fd_signal /= static_cast<float>(config.fft_size)).run(stream);
  }

  return rx_fd_signal_all;
}

matx::tensor_t<FiltersValueType, 4> apply_gnb_bf(
    const Config &config, const Associations<cidType, uidType> &associations,
    const matx::tensor_t<FiltersValueType, 4> &rx_fd_signal_all,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB,
                      UL> &beamformers_ul,
    const asimBeamformingMethod_t algo, const cudaStream_t &stream) {
  MATX_NVTX_START("apply_gnb_bf", matx::MATX_NVTX_LOG_USER);
  matx::tensor_t<FiltersValueType, 4> brx_fd_signal_all;
  if (algo == ASIM_BF_NO_PREC || algo == ASIM_BF_SVD) {
    brx_fd_signal_all.Shallow(matx::make_tensor<FiltersValueType, 4>(
        {associations.get_nTotalCells(), config.subcarriers, config.symbols,
         config.gnb_panel_el()}));
  } else {
    brx_fd_signal_all.Shallow(matx::make_tensor<FiltersValueType, 4>(
        {associations.get_nTotalCells(), config.subcarriers, config.symbols,
         config.ul_max_gnb_layers}));
  }
  brx_fd_signal_all.PrefetchDevice(stream);

  // Handle NO_PREC and SVD cases - just copy the signals
  if (algo == ASIM_BF_NO_PREC || algo == ASIM_BF_SVD) {
    // Simply copy all signals at once for NO_PREC and SVD cases
    (brx_fd_signal_all = rx_fd_signal_all).run(stream);
  }
  // Handle other beamforming algorithms (e.g. ZF)
  else {
    // Initialize output to zero
    (brx_fd_signal_all = 0).run(stream);

    // Apply beamforming matrix multiplication directly on the tensors
    (brx_fd_signal_all = matmul(
         rx_fd_signal_all, beamformers_ul.data().Permute({0, 1, 3, 2}), {2, 3}))
        .run(stream);
  }

  brx_fd_signal_all.PrefetchHost(stream);
  return brx_fd_signal_all;
}

std::unordered_map<cidType, fd_signal_type> generate_after_ue_bf(
    const Config &config, const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule,
    const std::unordered_map<cidType, fd_signal_type> &tx_fd_signal,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE,
                      UL> &beamformers_ul_ue,
    cudaStream_t stream) {
  MATX_NVTX_START("generate_after_ue_bf UL", matx::MATX_NVTX_LOG_USER);

  std::unordered_map<cidType, fd_signal_type> tx_after_svd;

  for (auto [cid, tx_signal_cid] : tx_fd_signal) {
    tx_after_svd.emplace(
        cid, matx::make_tensor<fd_signal_type::type>(
                 {config.subcarriers, config.symbols, config.ue_panel_el()}));

    auto tx_after_svd_cid = tx_after_svd[cid];

    auto associations_cidx = associations.get_cidx(cid);
    if (associations.get_nusers_cidx(associations_cidx) > 0) {
      auto beamformers_ul_ue_cidx =
          beamformers_ul_ue.get_cidx(associations_cidx);

      // increase to {subcarriers, symbols, layers, ant}
      auto beamformers_ul_ue_cidx_cloned = matx::clone(
          beamformers_ul_ue_cidx, {matx::matxKeepDim, config.symbols,
                                   matx::matxKeepDim, matx::matxKeepDim});

      auto tx_signal_cid_slice = tx_signal_cid.Slice(
          {0, 0, 0}, {matx::matxEnd, matx::matxEnd, config.ul_max_ue_layers});
      // increase to {subcarriers, symbols, layers, 1}
      auto tx_signal_cid_slice_clone = matx::clone(
          tx_signal_cid_slice,
          {matx::matxKeepDim, matx::matxKeepDim, matx::matxKeepDim, 1});
      // increase to {subcarriers, symbols, ant, 1}
      auto tx_after_svd_cid_clone =
          matx::clone(tx_after_svd_cid, {matx::matxKeepDim, matx::matxKeepDim,
                                         matx::matxKeepDim, 1});
      (tx_after_svd_cid_clone =
           matx::matmul(matx::hermitianT(beamformers_ul_ue_cidx_cloned),
                        tx_signal_cid_slice_clone))
          .run(stream);
    }
  }
  cudaStreamSynchronize(stream);
  return tx_after_svd;
}

py::dict generate_after_ue_bf_py(
    const Config &config, const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule, const py::dict &tx_fd_signal,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE,
                      UL> &beamformers_ul_ue) {
  auto tx_signal = import_numpy_dict<cidType, fd_signal_type>(tx_fd_signal);
  auto result = generate_after_ue_bf(config, associations, schedule, tx_signal,
                                     beamformers_ul_ue);

  py::dict dict;

  auto pb = std::make_unique<matx::detail::MatXPybind>();
  for (auto [cid, matx_tensor] : result) {
    // Note: Python code uses keys() for iteration and expects all keys to be
    // "non-empty". Remove here for now
    if (associations.assoc_.nUsersInCell(associations.get_cidx(cid)) > 0) {
      dict[py::int_(cid)] = pb->TensorViewToNumpy(matx_tensor);
    }
  }
  return dict;
}

py::dict prepare_ul_py(
    const Config &config, int slot, const py::dict &pusch_tx_fd_signal,
    const Associations<cidType, uidType> &associations,
    const Schedule<uidType> &schedule, const Filters<cidType> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB,
                      UL> &beamformers_ul,
    int fs, bool td_channel, bool disableInterf, bool disableNoise,
    asimBeamformingMethod_t bf_type) {

  auto pusch_tx_signal =
      import_numpy_dict<cidType, fd_signal_type>(pusch_tx_fd_signal);

  cudaStream_t stream = nullptr;
  auto uid_fd_signal =
      prepare_tx_tf_pusch(config, associations, pusch_tx_signal, schedule,
                          channels, layers, ports, bf_type, stream);

  constexpr auto seed = 0;
  matx::tensor_t<FiltersValueType, 4> rx_fd_signal_all =
      prepare_ul(config, associations, schedule, channels, uid_fd_signal, fs,
                 seed, td_channel, disableInterf, disableNoise, stream);

  auto result = apply_gnb_bf(config, associations, rx_fd_signal_all,
                             beamformers_ul, bf_type, stream);
  cudaStreamSynchronize(stream);

  py::dict dict;

  auto pb = std::make_unique<matx::detail::MatXPybind>();
  for (int cidx = 0; cidx < associations.get_nTotalCells(); cidx++) {
    auto cid = associations.get_cid(cidx);

    // Note: Python code uses keys() for iteration and expects all keys to be
    // "non-empty". Remove here for now
    if (associations.assoc_.nUsersInCell(associations.get_cidx(cid)) > 0) {
      dict[py::int_(cid)] = pb->TensorViewToNumpy(matx::slice<3>(
          result, {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd}));
    }
  }
  return dict;
}

} // namespace aerialsim
