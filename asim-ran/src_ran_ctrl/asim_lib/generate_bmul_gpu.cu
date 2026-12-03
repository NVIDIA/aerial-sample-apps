// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim.hpp"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cooperative_groups/scan.h>
#include <variant>
#include "generate_bmul_gpu.hpp"
#include "bm_utils.hpp"

namespace cg = cooperative_groups;

namespace aerialsim {

// gets samples for each prb
template <typename OutputType, typename PrbValueType>
class GetSamplesForEachPrb
    : public matx::BaseOp<GetSamplesForEachPrb<OutputType, PrbValueType>> {
  OutputType output_;
  const PrbValueType prbs_cid; // should just be tensor_t(nprbs, nue_per_prb)

public:
  GetSamplesForEachPrb(OutputType output, const PrbValueType prbs)
      : output_(output), prbs_cid(prbs) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t prb_idx,
                                    matx::index_t prb_uidx) {
    auto uidx_in_cid = prbs_cid(prb_idx, prb_uidx);
    // check for invalid indices

    // 0 is for sample symbol 0, while -1 is an invalid symbol
    output_(prb_idx, prb_uidx) = 0;
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return prbs_cid.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return PrbValueType::Rank();
  }

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(output_),
          matx::detail::get_operator_capability<Cap>(prbs_cid));
    }
  }
};

template <typename OutputType, typename NLayersType>
class SumEachPrb : public matx::BaseOp<SumEachPrb<OutputType, NLayersType>> {
  OutputType output_;
  const NLayersType nlayers_cid; // should just be tensor_t(nprbs, nue_per_prb)

public:
  SumEachPrb(OutputType &output, const NLayersType &layers)
      : output_(output), nlayers_cid(layers) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t prb_idx) {
    typename OutputType::value_type sum = 0;
    for (int i = 0; i < nlayers_cid.Size(1); i++) {
      sum += nlayers_cid(prb_idx, i);
    }
    output_(prb_idx) = sum;
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return nlayers_cid.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return NLayersType::Rank() - 1;
  }

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(output_),
          matx::detail::get_operator_capability<Cap>(nlayers_cid));
    }
  }
};

// inclusive scan , Note tile_size should be nue_per_prb
template <int tile_size, typename OutputType, typename NLayersType>
class OffsetsEachPrb
    : public matx::BaseOp<OffsetsEachPrb<tile_size, OutputType, NLayersType>> {
  OutputType output_;
  const NLayersType nlayers_cid; // should just be tensor_t(nprbs, nue_per_prb)

public:
  OffsetsEachPrb(OutputType &output, const NLayersType &layers)
      : output_(output), nlayers_cid(layers) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t prb_idx,
                                    matx::index_t prb_uidx) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<tile_size, cg::thread_block> tile =
        cg::tiled_partition<tile_size>(block);
    auto offset = cg::inclusive_scan(tile, nlayers_cid(prb_idx, prb_uidx));
    output_(prb_idx, prb_uidx + 1) = offset;
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return nlayers_cid.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return NLayersType::Rank();
  }

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(output_),
          matx::detail::get_operator_capability<Cap>(nlayers_cid));
    }
  }
};

template <typename OutputType, typename NLayersType>
std::variant<OffsetsEachPrb<2, OutputType, NLayersType>,
             OffsetsEachPrb<4, OutputType, NLayersType>,
             OffsetsEachPrb<8, OutputType, NLayersType>>
dispatchOffsetsEachPrb(int nue_per_prb, OutputType &output,
                       const NLayersType &layers) {
  // List of supported nue_per_prb
  switch (nue_per_prb) {
  case 2:
    return OffsetsEachPrb<2, OutputType, NLayersType>(output, layers);

  case 4:
    return OffsetsEachPrb<4, OutputType, NLayersType>(output, layers);

  case 8:
    return OffsetsEachPrb<8, OutputType, NLayersType>(output, layers);

  default:
    THROW_AERIAL_SIM_EXCEPTION("nue_per_prb " + std::to_string(nue_per_prb) +
                               " not supported");
  }
}

template <typename ChannelsType, typename PrbType, typename LayersType,
          typename SamplesType, typename OffsetsType,
          typename ChannelsAssocType, typename HType>
class GetHFromChannelsPorts
    : public matx::BaseOp<
          GetHFromChannelsPorts<ChannelsType, PrbType, LayersType, SamplesType,
                                OffsetsType, ChannelsAssocType, HType>> {
  const ChannelsType channels_;
  HType h_cid_;
  const PrbType prb_cid_;
  const SamplesType samples_;
  const Config config_;
  const OffsetsType offsets_;
  const LayersType layers_;
  const ChannelsAssocType channels_assoc_map_;
  const matx::tensor_t<float, 1> ue_power_scale_;

public:
  GetHFromChannelsPorts(HType &h_cid, const ChannelsType &channels,
                        const PrbType &prb_cid, const SamplesType &samples,
                        const Config &config, const OffsetsType &offsets_cid,
                        const LayersType &layers_cid,
                        const ChannelsAssocType &channels_assoc_map_cid,
                        const matx::tensor_t<float, 1> &ue_power_scale)
      : channels_(channels), h_cid_(h_cid), prb_cid_(prb_cid),
        samples_(samples), config_(config), offsets_(offsets_cid),
        layers_(layers_cid), channels_assoc_map_(channels_assoc_map_cid),
        ue_power_scale_(ue_power_scale) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t k, matx::index_t row,
                                    matx::index_t col) {
    const int k_prb = k / config_.subcarriers_per_prb;
    [[maybe_unused]] const int sub_k = k % config_.subcarriers_per_prb;

    // PrbType (subcarriers, max_ue_per_prb)
    const int max_ues_prb = prb_cid_.Size(1);

    // find ue in prb
    int ue = -1; // prbs can possibly be empty
    for (int r = 1; r < offsets_.Size(1); r++) {
      if (row < offsets_(k_prb, r)) {
        // found the user
        ue = r - 1;
        break;
      }
    }

    // get layer corresponding to row, we want to know given row index
    if (ue >= 0) {

      // get uidx in cid from prb_cid_
      const auto uidx = prb_cid_(k_prb, ue);
      // get sample
      const auto sample = samples_(k_prb, ue);

      const auto channels_uidx = channels_assoc_map_(uidx);
      const int layer_uidx_idx = row - offsets_(k_prb, ue);
      const auto layer = layers_(uidx, layer_uidx_idx);
      const auto ue_power_scale = ue_power_scale_(channels_uidx);
      // grab from channels
      // h_cid_(k, row, col) = channels_(channels_uidx, sample, k, row, col);
      h_cid_(k, row, col) =
          channels_(channels_uidx, sample, k, layer, col) * ue_power_scale;
    }
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return h_cid_.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return HType::Rank();
  }

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(channels_),
          matx::detail::get_operator_capability<Cap>(h_cid_),
          matx::detail::get_operator_capability<Cap>(prb_cid_),
          matx::detail::get_operator_capability<Cap>(samples_),
          matx::detail::get_operator_capability<Cap>(config_),
          matx::detail::get_operator_capability<Cap>(offsets_),
          matx::detail::get_operator_capability<Cap>(layers_),
          matx::detail::get_operator_capability<Cap>(channels_assoc_map_),
          matx::detail::get_operator_capability<Cap>(ue_power_scale_));
    }
  }
};

template <typename ChannelsType, typename PrbType, typename SamplesType,
          typename ChannelsAssocType, typename HType>
class GetHFromChannelsSVD
    : public matx::BaseOp<GetHFromChannelsSVD<
          ChannelsType, PrbType, SamplesType, ChannelsAssocType, HType>> {
  const ChannelsType channels_;
  HType h_cid_;
  const PrbType prb_cid_;
  const SamplesType samples_;
  const Config config_;
  const ChannelsAssocType channels_assoc_map_;
  const matx::tensor_t<float, 1> ue_power_scale_;

public:
  GetHFromChannelsSVD(HType &h_cid, const ChannelsType &channels,
                      const PrbType &prb_cid, const SamplesType &samples,
                      const Config &config,
                      const ChannelsAssocType &channels_assoc_map_cid,
                      const matx::tensor_t<float, 1> &ue_power_scale)
      : channels_(channels), h_cid_(h_cid), prb_cid_(prb_cid),
        samples_(samples), config_(config),
        channels_assoc_map_(channels_assoc_map_cid),
        ue_power_scale_(ue_power_scale) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t k, matx::index_t row,
                                    matx::index_t col) {
    const int k_prb = k / config_.subcarriers_per_prb;
    [[maybe_unused]] const int sub_k = k % config_.subcarriers_per_prb;

    // PrbType (subcarriers, max_ue_per_prb)
    const int max_ues_prb = prb_cid_.Size(1);

    // find ue in prb
    constexpr int ue = 0; // it's always the first user since we assume each prb
                          // is only assigned to one user

    // get uidx in cid from prb_cid_
    const auto uidx = prb_cid_(k_prb, ue);
    // get sample
    const auto sample = samples_(k_prb, ue);
    // get layer corresponding to row, we want to know given row index
    if (uidx >= 0) {
      const auto channels_uidx = channels_assoc_map_(uidx);
      auto ue_power_scale = ue_power_scale_(channels_uidx);
      // grab from channels
      h_cid_(k, row, col) =
          channels_(channels_uidx, sample, k, row, col) * ue_power_scale;
    }
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return h_cid_.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return HType::Rank();
  }

  template <matx::detail::OperatorCapability Cap>
  __MATX_INLINE__ __MATX_HOST__ auto get_capability() const {
    if constexpr (Cap ==
                  matx::detail::OperatorCapability::ELEMENTS_PER_THREAD) {
      return matx::detail::ElementsPerThread::ONE;
    } else {
      auto self_has_cap =
          matx::detail::capability_attributes<Cap>::default_value;
      return matx::detail::combine_capabilities<Cap>(
          self_has_cap, matx::detail::get_operator_capability<Cap>(channels_),
          matx::detail::get_operator_capability<Cap>(h_cid_),
          matx::detail::get_operator_capability<Cap>(prb_cid_),
          matx::detail::get_operator_capability<Cap>(samples_),
          matx::detail::get_operator_capability<Cap>(config_),
          matx::detail::get_operator_capability<Cap>(channels_assoc_map_),
          matx::detail::get_operator_capability<Cap>(ue_power_scale_));
    }
  }
};

template <typename TensorType, typename TotalLayersType,
          typename BeamgroupsType>
class DiagonalPad
    : public matx::BaseOp<
          DiagonalPad<TensorType, TotalLayersType, BeamgroupsType>> {
public:
  TensorType tensor_;
  const TotalLayersType total_layers_per_prb_;
  const Config config_;
  const BeamgroupsType beamgroups_;

  DiagonalPad(TensorType &tensor, const TotalLayersType &total_layers_per_prb,
              const Config &config, const BeamgroupsType &beamgroups)
      : tensor_(tensor), total_layers_per_prb_(total_layers_per_prb),
        config_(config), beamgroups_(beamgroups) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t k, matx::index_t row,
                                    matx::index_t col) {
    if (row == col &&
        row >= total_layers_per_prb_(beamgroups_(k, 0) /
                                     config_.subcarriers_per_prb)) {
      tensor_(k, row, col) += TensorType::type(1);
    }
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return tensor_.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return TensorType::Rank();
  }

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
          matx::detail::get_operator_capability<Cap>(config_),
          matx::detail::get_operator_capability<Cap>(beamgroups_));
    }
  }
};

template <typename PostBFType, typename LayerRxNoiseType,
          typename LayersOffsetType, typename PrbType>
class ComputePostBFNoise
    : public matx::BaseOp<ComputePostBFNoise<PostBFType, LayerRxNoiseType,
                                             LayersOffsetType, PrbType>> {
public:
  // [k, max_ue_per_prb]
  PostBFType post_bf_noise_am_cid_;

  // [k, gnb_panel_el]
  const LayerRxNoiseType layerRxNoiseEnergy_;

  // [k, max_ue_per_prb+1]
  const LayersOffsetType layer_offsets_;

  // [k, max_ue_per_prb]
  const PrbType prb_cid_;

  const Config config_;

  ComputePostBFNoise(PostBFType &post_bf_noise_am_cid,
                     const LayerRxNoiseType &layerRxNoiseEnergy,
                     const LayersOffsetType &layer_offsets,
                     const PrbType &prb_cid, const Config &config)
      : post_bf_noise_am_cid_(post_bf_noise_am_cid),
        layerRxNoiseEnergy_(layerRxNoiseEnergy), layer_offsets_(layer_offsets),
        prb_cid_(prb_cid), config_(config) {}

  template <matx::detail::ElementsPerThread EPT>
  __device__ inline void operator()(matx::index_t k, matx::index_t ue) {
    const auto k_prb = k / config_.subcarriers_per_prb;
    const auto uidx_in_cid = prb_cid_(k_prb, ue);

    // check for invalid user
    typename PostBFType::type sum = 0.;
    if (uidx_in_cid >= 0) {
      const auto nlayers =
          layer_offsets_(k_prb, ue + 1) - layer_offsets_(k_prb, ue);
      if (nlayers > 0) {
        for (int i = layer_offsets_(k_prb, ue);
             i < layer_offsets_(k_prb, ue + 1); i++) {
          sum += layerRxNoiseEnergy_(k, i);
        }
        sum /= nlayers;
      }
    }
    post_bf_noise_am_cid_(k, ue) = sum;
  }

  __host__ __device__ inline matx::index_t Size(uint32_t i) const {
    return post_bf_noise_am_cid_.Size(i);
  }
  static inline constexpr __host__ __device__ int32_t Rank() {
    return PostBFType::Rank();
  }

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
          matx::detail::get_operator_capability<Cap>(post_bf_noise_am_cid_),
          matx::detail::get_operator_capability<Cap>(layerRxNoiseEnergy_),
          matx::detail::get_operator_capability<Cap>(layer_offsets_),
          matx::detail::get_operator_capability<Cap>(prb_cid_),
          matx::detail::get_operator_capability<Cap>(config_));
    }
  }
};

// gpu version
template <typename beamgroupType>
void bmul_zf_initialized(
    bmul_resource &res, const Associations<cidType, uidType> &assoc,
    const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, aerialsim::CfrType::BE>
        &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const beamgroupType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream) {
  MATX_NVTX_START("bmul", matx::MATX_NVTX_LOG_USER);

  // Generate channels_assoc_map indirection array
  auto &channels_assoc_map = res.slot.channels_assoc_map;

  auto &ue_power_dbm_by_channels = res.slot.ue_power_dbm_by_channels;

  [[maybe_unused]] int n_prbs = config.subcarriers / config.subcarriers_per_prb;

  auto &total_layers_per_prb_cid = res.slot.total_layers_per_prb_cid.data;

  // [ncid, prbs]
  auto &layers_list_nlayers_prb_cid = res.slot.layers_list_nlayers_prb_cid;

  // we want inclusive offset scan starting with 0
  auto offsets_shape = prbs.users_per_prb.Shape();
  offsets_shape[2] += 1;

  auto &layers_list_offsets_prb_cid = res.slot.layers_list_offsets_prb_cid;

  // cid, nprb, dl_max_ue_per_prb
  auto &samples_uid_prb_cid = res.slot.samples_uid_prb_cid;

  // create h_all_cids [cid, subcarriers, dl_max_gnb_layers < gnb_panel_el,
  // gnb_panel_el] subcarriers = (k_prb, subcarriers_per_prb)
  auto &h_all = res.temp.h_all;

  auto &w_all = res.temp.w_all;
  auto &wnorm_all = res.temp.wnorm_all;

  // get port indexing [cid, subcarriers, port_layers]
  auto &p_all = res.temp.p_all;

  (p_all = matx::ones(p_all.Shape()) * -1).run(stream);

  auto &hh_all = res.temp.hh_all;

  auto &hhinv_all = res.temp.hhinv_all;

  auto &layerRxNoiseEnergy_all = res.temp.layerRxNoiseEnergy_all;

  auto &post_bf_noise_am_all = res.temp.post_bf_noise_am_all;

  auto &total_post_bf_noise_am_all = res.temp.total_post_bf_noise_am_all;

  cudaError_t err;

  auto checkCudaError = [&](auto arg) {
    cudaStreamSynchronize(stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cout << cudaGetErrorString(err) << " " << arg << std::endl;
      THROW_IF_FALSE(err == cudaSuccess);
    }
  };

  checkCudaError(__LINE__);

  // for (auto & cid : assoc.cids) {
  for (matx::index_t cidx = 0; cidx < assoc.get_nTotalCells(); cidx++) {
    auto cid = assoc.get_cid(cidx);
    const auto nusers = assoc.get_nusers_cidx(cidx);

    if (nusers > 0) {

      // nprbs, dl_max_ue_per_prb
      auto prb_cid = prbs(cidx); // retrieves all prbs for cid

      // auto layers_list_nlayers_prb =
      // layers_list_nlayers_prb_cid.Slice<2>({cidx, 0, 0}, {matx::matxDropDim,
      // matx::matxEnd, matx::matxEnd});
      auto layers_list_nlayers_prb =
          matx::slice<2>(layers_list_nlayers_prb_cid, {cidx, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
      auto layers_list_offsets_prb = layers_list_offsets_prb_cid.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      auto nlayers_cid = layers.nlayers_per_user(cid);

      auto get_nlayers_matx_op =
          GetNLayersForEachPrb(layers_list_nlayers_prb, nlayers_cid, prb_cid);
      get_nlayers_matx_op.run(stream);

      auto total_layers_per_prb = total_layers_per_prb_cid.Slice<1>(
          {cidx, 0}, {matx::matxDropDim, matx::matxEnd});

      auto sum_nlayers_matx_op =
          SumEachPrb(total_layers_per_prb, layers_list_nlayers_prb);
      sum_nlayers_matx_op.run(stream);

      const int nue_per_prb = config.ul_max_ue_per_prb;

      THROW_IF_FALSE(prb_cid.Size(1) >= nue_per_prb);

      auto get_offsets_op = dispatchOffsetsEachPrb(
          nue_per_prb, layers_list_offsets_prb, layers_list_nlayers_prb);

      // get_offsets_op.run(stream);
      std::visit([stream](auto &offsets) { offsets.run(stream); },
                 get_offsets_op);

      // samples_uid_prb( nprb, dl_max_ue_per_prb)
      auto samples_uid_prb = samples_uid_prb_cid.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
      auto get_samples_matx_op = GetSamplesForEachPrb(samples_uid_prb, prb_cid);
      get_samples_matx_op.run(stream);

      checkCudaError(__LINE__);

      // get slice/view of h just for cid
      auto h_cid = matx::slice<3>(
          h_all, {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

      matx::tensor_t<BeamformersValueType, 3> h_grp_cid;

      auto hh_cid =
          matx::slice<3>(hh_all, {cidx, 0, 0, 0},
                         {matx::matxDropDim, beamgroups.getGroupCnt(cid),
                          matx::matxEnd, matx::matxEnd});

      auto hhinv_cid = hhinv_all.Slice<3>(
          {cidx, 0, 0, 0},
          {matx::matxDropDim, hh_cid.Size(0), matx::matxEnd, matx::matxEnd});

      auto w_cid = w_all.Slice<3>(
          {cidx, 0, 0, 0}, {matx::matxDropDim, beamgroups.getGroupCnt(cid),
                            matx::matxEnd, matx::matxEnd});

      auto wnorm_cid = wnorm_all.Slice<1>(
          {cidx, 0}, {matx::matxDropDim, beamgroups.getGroupCnt(cid)});

      checkCudaError(__LINE__);

      // get layers for the given cid
      auto layers_cid = layers.items_per_user_per_cid.at(cid);

      auto ue_power_scale =
          matx::make_tensor<float, 1>({ue_power_dbm_by_channels[cidx].Size(0)},
                                      matx::MATX_ASYNC_DEVICE_MEMORY);
      (ue_power_scale =
           matx::sqrt(matx::pow(10, ue_power_dbm_by_channels[cidx] / 10) /
                      config.subcarriers))
          .run(stream);

      auto get_h_op =
          GetHFromChannelsPorts(h_cid, channels(cid), prb_cid, samples_uid_prb,
                                config, layers_list_offsets_prb, layers_cid,
                                channels_assoc_map[cidx], ue_power_scale);

      get_h_op.run(stream);

      checkCudaError(__LINE__);

      if constexpr (beamgroups.reductionType == ReductionType::AVERAGING) {
        if (beamgroups.subcarriers_per_group == 1) {
          h_grp_cid.Shallow(h_cid);
        } else if (beamgroups.subcarriers_per_group > 0) {
          h_grp_cid.Shallow(matx::make_tensor<BeamformersValueType, 3>(
              {beamgroups.getGroupCnt(cid), h_cid.Size(1), h_cid.Size(2)},
              matx::MATX_ASYNC_DEVICE_MEMORY));
          auto h_cid_truncated = matx::slice<3>(
              h_cid, {0, 0, 0},
              {static_cast<matx::index_t>(beamgroups.getGroupCnt(cid) *
                                          beamgroups.subcarriers_per_group),
               matx::matxEnd, matx::matxEnd});
          auto h_cid_reshape = h_cid_truncated.View(
              {beamgroups.getGroupCnt(cid),
               static_cast<matx::index_t>(beamgroups.subcarriers_per_group),
               h_cid_truncated.Size(1), h_cid_truncated.Size(2)});
          (h_grp_cid = matx::mean(h_cid_reshape, {1})).run(stream);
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
            .run(stream);

        h_grp_cid.Shallow(matx::make_tensor<BeamformersValueType, 3>(
            {beamgroups.getGroupCnt(cid), h_cid.Size(1), h_cid.Size(2)},
            matx::MATX_ASYNC_DEVICE_MEMORY));
        (h_grp_cid = matx::remap<0>(h_cid, middle_idx)).run(stream);
      }

      // HH = H . conj(H)
      (hh_cid = matx::matmul(h_grp_cid, matx::hermitianT(h_grp_cid)))
          .run(stream);

      checkCudaError(__LINE__);

      // diagonal pad
      (DiagonalPad(hh_cid, total_layers_per_prb, config, beamgroups[cid]))
          .run(stream);

      checkCudaError(__LINE__);

      // compute hh_inv
      (hh_cid =
           hh_cid + rho * matx::clone<3>(matx::eye<ChannelsValueType>(
                                             {hh_cid.Size(2), hh_cid.Size(2)}),
                                         {hh_cid.Size(0), matx::matxKeepDim,
                                          matx::matxKeepDim}))
          .run(stream);
      (hhinv_cid = matx::inv(hh_cid)).run(stream);
      checkCudaError(__LINE__);

      // commpute w
      (w_cid = matx::matmul(matx::hermitianT(h_grp_cid), hhinv_cid))
          .run(stream);
      checkCudaError(__LINE__);

      (wnorm_cid = matx::sqrt(matx::sum(matx::abs2(w_cid), {1, 2})))
          .run(stream);

      // if w_cid is all zeros on grp (when h_grp_cid is all zeros), set to
      // identity, i.e., if  norm(w_cid[grp, :, :]) == 0, then w_cid[grp, :, :]
      // = I for every grp
      const auto identity = matx::clone<3>(
          matx::eye<BeamformersValueType>({w_cid.Size(1), w_cid.Size(2)}),
          {w_cid.Size(0), matx::matxKeepDim, matx::matxKeepDim});
      matx::IF(matx::clone<3>(wnorm_cid, {matx::matxKeepDim, w_cid.Size(1),
                                          w_cid.Size(2)}) == 0,
               w_cid = identity)
          .run(stream);

      // if norm == 0, set it to 1 to avoid divided by 0. Beamformer with norm
      // == 0 may happen when such subcarrier is not allocated with any UE.
      matx::IF(wnorm_cid == 0, wnorm_cid = 1.).run(stream);

      // compute beamformers
      auto beamformers_cid = matx::slice<3>(
          beamformers.data(), {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

      checkCudaError(__LINE__);

      // subcarrier BF, normalize power based on prbg
      if (beamgroups.subcarriers_per_group == 1) {

        constexpr auto prgSize = 4;
        auto sc_per_prbg = config.subcarriers_per_prb * prgSize;
        auto n_prbg = beamgroups.getGroupCnt(cid) / sc_per_prbg;

        // mean norm over prgSize: mean_norm[prg_idx] =
        // np.mean(norm[start_sc_in_prg_idx:end_sc_in_prg_idx])
        auto mean_norm = matx::make_tensor<float, 1>(
            {n_prbg}, matx::MATX_ASYNC_DEVICE_MEMORY);
        auto wnorm_cid_prg_view = matx::reshape(
            matx::slice<1>(wnorm_cid, {0}, {n_prbg * sc_per_prbg}),
            {n_prbg, sc_per_prbg});
        (mean_norm = matx::mean(wnorm_cid_prg_view, {1})).run(stream);

        // copy mean norm to all sc within prbg
        (wnorm_cid_prg_view =
             matx::clone<2>(mean_norm, {matx::matxKeepDim, sc_per_prbg}))
            .run(stream);

        (beamformers_cid =
             matx::slice<3>(
                 w_cid.PermuteMatrix(), {0, 0, 0},
                 {matx::matxEnd, beamformers_cid.Size(1), matx::matxEnd}) /
             matx::clone<3>(wnorm_cid,
                            {matx::matxKeepDim, beamformers_cid.Size(1),
                             beamformers_cid.Size(2)}))
            .run(stream);

      } else if (beamgroups.subcarriers_per_group > 0) {

        auto bf_cid_truncated = matx::slice<3>(
            beamformers_cid, {0, 0, 0},
            {static_cast<matx::index_t>(beamgroups.getGroupCnt(cid) *
                                        beamgroups.subcarriers_per_group),
             matx::matxEnd, matx::matxEnd});
        auto bf_cid_reshape = bf_cid_truncated.View(
            {beamgroups.getGroupCnt(cid),
             static_cast<matx::index_t>(beamgroups.subcarriers_per_group),
             bf_cid_truncated.Size(1), bf_cid_truncated.Size(2)});
        // normalize on each grp and then broadcast to higher rank
        auto bf_cid_normalize =
            matx::slice<3>(
                w_cid.PermuteMatrix(), {0, 0, 0},
                {matx::matxEnd, beamformers_cid.Size(1), matx::matxEnd}) /
            matx::clone<3>(wnorm_cid,
                           {matx::matxKeepDim, beamformers_cid.Size(1),
                            beamformers_cid.Size(2)});
        (bf_cid_reshape = matx::clone<4>(
             bf_cid_normalize,
             {matx::matxKeepDim, beamgroups.subcarriers_per_group,
              matx::matxKeepDim, matx::matxKeepDim}))
            .run(stream);

      } else {
        // group size are different, could use a kernel, use loop for now:
        for (auto i = 0; i < beamgroups.getGroupCnt(cid); i++) {

          auto w_grp_normalized =
              matx::slice<2>(
                  w_cid.PermuteMatrix(), {i, 0, 0},
                  {matx::matxDropDim, beamformers_cid.Size(1), matx::matxEnd}) /
              matx::slice<0>(wnorm_cid, {i}, {matx::matxDropDim});
          (matx::slice<3>(beamformers_cid, {beamgroups[cid](i, 0), 0, 0},
                          {beamgroups[cid](i, 1), matx::matxEnd,
                           matx::matxEnd}) = w_grp_normalized)
              .run(stream);
        }
      }

      checkCudaError(__LINE__);

      // compute noise
      auto layerRxNoiseEnergy_cid =
          matx::slice<2>(layerRxNoiseEnergy_all, {cidx, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      // why is it different than np.sum(np.power(np.abs(beamformers[k]),2),1) ?
      (layerRxNoiseEnergy_cid =
           matx::sum(matx::pow(matx::abs(beamformers_cid), 2.), {2}))
          .run(stream);

      checkCudaError(__LINE__);

      // compute post_bf_noise_am over all prbs
      auto post_bf_noise_am_cid = post_bf_noise_am_all.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      auto total_post_bf_noise_am_cid = total_post_bf_noise_am_all.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      BeamformersValueType::value_type noiseEnergy_dBm =
          -174. + 10. * std::log10(config.bw / config.subcarriers * 1.) +
          config.gnb_nf;
      BeamformersValueType::value_type N0 =
          std::pow(10., noiseEnergy_dBm / 10.);
      N0 = N0 / config.subcarriers_per_prb /
           (static_cast<BeamformersValueType::value_type>(config.fft_size) /
            static_cast<BeamformersValueType::value_type>(config.fft_size +
                                                          config.cp));

      (ComputePostBFNoise(post_bf_noise_am_cid, layerRxNoiseEnergy_cid,
                          layers_list_offsets_prb, prb_cid, config))
          .run(stream);

      auto post_bf_noise_am_cid_reshape = post_bf_noise_am_cid.View(
          {matx::index_t{post_bf_noise_am_cid.Size(0) /
                         config.subcarriers_per_prb},
           matx::index_t{config.subcarriers_per_prb},
           matx::index_t{post_bf_noise_am_cid.Size(1)}});

      (total_post_bf_noise_am_cid = sum(post_bf_noise_am_cid_reshape, {1}))
          .run(stream);

      checkCudaError(__LINE__);

      (total_post_bf_noise_am_cid *= N0).run(stream);

      auto ueSnr_cid = ueSnr.data.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      (ueSnr_cid =
           matx::round(-10. * matx::log10(total_post_bf_noise_am_cid) * 100.) /
           100.)
          .run(stream);

      checkCudaError(__LINE__);

      // filter out entries for non-existant users.. overwrite with -1 since SNR
      // cannot be negative?

      matx::IF(prb_cid == Prbs<cidType, uidType>::INVALID, ueSnr_cid = -1.)
          .run(stream);

      auto temp =
          matx::make_tensor<BeamformersValueType>(beamformers_cid.Shape());
      (temp = matx::pow(matx::abs(beamformers_cid), 2.)).run(stream);

      cudaStreamSynchronize(stream);
    }
  }
}

template <typename beamgroupType>
ASIM_EXPORT void bmul_zf(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, aerialsim::CfrType::BE>
        &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const beamgroupType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream) {
  bmul_resource res(config, assoc, channels, prbs, beamgroups, stream);

  bmul_zf_initialized(res, assoc, config, channels, layers, prbs, ports,
                      beamgroups, rho, beamformers, ueSnr, stream);
}

template <typename beamgroupType>
bmul_resource::bmul_resource(
    const Config &config, const Associations<cidType, uidType> &assoc,
    const Channels<ChannelsValueType, cidType, uidType, CfrType::BE> &channels,
    const Prbs<cidType, uidType> &prbs, const beamgroupType &beamgroups,
    cudaStream_t stream) {

  MATX_NVTX_START("bmul_resource allocation", matx::MATX_NVTX_LOG_API);

  slot.channels_assoc_map = channels.get_association_map(assoc);
  slot.ue_power_dbm_by_channels = channels.get_ue_power_dbm_by_channels(config);

  slot.total_layers_per_prb_cid.data.Shallow(matx::make_tensor<int>(
      {static_cast<matx::index_t>(assoc.get_nTotalCells()),
       config.subcarriers}));
  slot.total_layers_per_prb_cid.data.PrefetchDevice(stream);

  slot.layers_list_nlayers_prb_cid.Shallow(
      matx::make_tensor<int>(prbs.users_per_prb.Shape()));
  slot.layers_list_nlayers_prb_cid.PrefetchDevice(stream);

  auto offsets_shape = prbs.users_per_prb.Shape();
  offsets_shape[2] += 1;
  slot.layers_list_offsets_prb_cid.Shallow(
      matx::make_tensor<int>(offsets_shape));
  (slot.layers_list_offsets_prb_cid = 0.).run(stream);

  slot.samples_uid_prb_cid.Shallow(
      matx::make_tensor<SymbolType>(prbs.users_per_prb.Shape()));

  (slot.samples_uid_prb_cid = matx::zeros(prbs.users_per_prb.Shape()))
      .run(stream);

  temp.h_all.Shallow(matx::make_tensor<ChannelsValueType>(
      {static_cast<matx::index_t>(assoc.get_nTotalCells()), config.subcarriers,
       config.gnb_panel_el(), config.gnb_panel_el()}));

  temp.w_all.Shallow(matx::make_tensor<ChannelsValueType>(temp.h_all.Shape()));

  temp.wnorm_all.Shallow(matx::make_tensor<BeamformersValueType::value_type>(
      {static_cast<matx::index_t>(assoc.get_nTotalCells()),
       config.subcarriers}));

  temp.p_all.Shallow(matx::make_tensor<PortsValueType>(
      {static_cast<matx::index_t>(assoc.get_nTotalCells()), config.subcarriers,
       config.ul_max_gnb_layers}));

  temp.hh_all.Shallow(matx::make_tensor<ChannelsValueType>(
      {static_cast<matx::index_t>(assoc.get_nTotalCells()), config.subcarriers,
       config.gnb_panel_el(), config.gnb_panel_el()}));

  temp.hhinv_all.Shallow(
      matx::make_tensor<ChannelsValueType>(temp.hh_all.Shape()));

  temp.layerRxNoiseEnergy_all.Shallow(
      matx::make_tensor<BeamformersValueType::value_type>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()),
           config.subcarriers, config.ul_max_gnb_layers}));

  temp.post_bf_noise_am_all.Shallow(
      matx::make_tensor<BeamformersValueType::value_type>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()),
           config.subcarriers, prbs.users_per_prb.Size(2)}));

  temp.total_post_bf_noise_am_all.Shallow(
      matx::make_tensor<BeamformersValueType::value_type>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()), config.n_prbs(),
           prbs.users_per_prb.Size(2)}));

  // temporary tensors
  temp.U.Shallow(matx::make_tensor<ChannelsValueType>(
      {config.subcarriers, config.gnb_panel_el(), config.ul_max_gnb_layers}));
  temp.S.Shallow(matx::make_tensor<ChannelsValueType::value_type>(
      {config.subcarriers, config.ul_max_gnb_layers}));
  temp.VT.Shallow(matx::make_tensor<ChannelsValueType>(
      {config.subcarriers, config.ul_max_gnb_layers,
       config.ul_max_gnb_layers}));
}

void bmul_svd(const Associations<cidType, uidType> &assoc, const Config &config,
              const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
              const Layers<cidType, uidType, LayersValueType> &layers,
              const Prbs<cidType, uidType> &prbs,
              Beamformers<BeamformersValueType, Associations<cidType, uidType>,
                          gNB, UL> &beamformers_gnb,
              Beamformers<BeamformersValueType, Associations<cidType, uidType>,
                          UE, UL> &beamformers_ue,
              UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
                      ASIM_BF_SVD> &ueSnr,
              cudaStream_t stream) {
  MATX_NVTX_START("bmul_svd", matx::MATX_NVTX_LOG_USER);

  THROW_IF_FALSE(prbs.users_per_prb.Size(1) == config.n_prbs());
  const int totol_prbs = config.n_prbs();

  cudaError_t err;

  auto checkCudaError = [&](auto arg) {
    cudaStreamSynchronize(stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cout << cudaGetErrorString(err) << " " << arg << std::endl;
      THROW_IF_FALSE(err == cudaSuccess);
    }
  };

  BeamformersValueType::value_type noiseEnergy_dBm =
      -174. + 10. * std::log10(config.bw / totol_prbs * 1.) + config.ue_nf;
  BeamformersValueType::value_type N0_per_prb =
      std::pow(10., noiseEnergy_dBm / 10.);

  // Generate channels_assoc_map indirection array
  // Maps the user association_uidx(ue) -> channel_uidx(ue)
  std::vector<matx::tensor_t<int, 1>> channels_assoc_map(
      channels.get_association_map(assoc));

  auto ue_power_dbm_by_channels = channels.get_ue_power_dbm_by_channels(config);

  // Check if there is more than one ue per prb
  for (auto [cid, channels_cidx] : channels.cidx_map) {
    const auto cidx = assoc.get_cidx(cid);
    auto nusers_per_prb_cid = prbs.nusers_cid(cidx);

    for (int prb_idx = 0; prb_idx < nusers_per_prb_cid.Size(0); prb_idx++) {
      if (nusers_per_prb_cid(prb_idx) > 1) {
        THROW_AERIAL_SIM_EXCEPTION("Cannot support MU-MIMO by SVD BF!");
      }
    }
  }

  for (auto [cid, channels_cidx] : channels.cidx_map) {
    const auto cidx = assoc.get_cidx(cid);
    auto prb_cid = prbs(cidx); // retrieves all prbs for cid

    const auto nusers = assoc.get_nusers_cidx(cidx);

    if (nusers > 0) {

      auto layers_list_nlayers_prb_cid =
          matx::make_tensor<int>(prbs.users_per_prb.Shape());
      auto layers_list_nlayers_prb =
          matx::slice<2>(layers_list_nlayers_prb_cid, {cidx, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      auto nlayers_cid = layers.nlayers_per_user(cid); // can't find cid..

      auto get_nlayers_matx_op =
          GetNLayersForEachPrb(layers_list_nlayers_prb, nlayers_cid, prb_cid);
      get_nlayers_matx_op.run(stream);

      auto total_layers_per_prb_cid = matx::make_tensor<int>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()),
           config.n_prbs()});
      auto total_layers_per_prb = total_layers_per_prb_cid.Slice<1>(
          {cidx, 0}, {matx::matxDropDim, matx::matxEnd});

      auto sum_nlayers_matx_op =
          SumEachPrb(total_layers_per_prb, layers_list_nlayers_prb);
      sum_nlayers_matx_op.run(stream);

      auto samples_uid_prb_cid =
          matx::make_tensor<SymbolType>(prbs.users_per_prb.Shape());
      auto samples_uid_prb = samples_uid_prb_cid.Slice<2>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxEnd});
      auto get_samples_matx_op = GetSamplesForEachPrb(samples_uid_prb, prb_cid);
      get_samples_matx_op.run(stream);

      checkCudaError(__LINE__);

      // get channels relative index per prb
      auto h_all = matx::make_tensor<ChannelsValueType>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()),
           config.subcarriers, channels(cid).Size(3), channels(cid).Size(4)});

      // get slice/view of h just for cid
      auto h_cid = matx::slice<3>(
          h_all, {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});

      auto ue_power_scale =
          matx::make_tensor<float, 1>({ue_power_dbm_by_channels[cidx].Size(0)},
                                      matx::MATX_ASYNC_DEVICE_MEMORY);
      (ue_power_scale =
           matx::sqrt(matx::pow(10, ue_power_dbm_by_channels[cidx] / 10) /
                      config.subcarriers))
          .run(stream);

      auto get_h_op =
          GetHFromChannelsSVD(h_cid, channels(cid), prb_cid, samples_uid_prb,
                              config, channels_assoc_map[cidx], ue_power_scale);
      get_h_op.run(stream);

      // temporary tensors
      auto U = matx::make_tensor<ChannelsValueType>(
          {config.subcarriers, channels(cid).Size(3), channels(cid).Size(3)});
      auto S = matx::make_tensor<ChannelsValueType::value_type>(
          {config.subcarriers, channels(cid).Size(3)});
      auto VT = matx::make_tensor<ChannelsValueType>(
          {config.subcarriers, channels(cid).Size(3), channels(cid).Size(4)});

      (U = 0).run(stream);
      (S = 0).run(stream);
      (VT = 0).run(stream);

      constexpr int svd_iterations = 1000;
      (matx::mtie(U, S, VT) = matx::svdbpi(h_cid, svd_iterations)).run(stream);

      checkCudaError(__LINE__);

      // now assign beamformers_gnb[:total_layers, :] = VT[:total_layers,
      // :].conj() and beamformers_ue[:total_layers, :] = U[:total_layers, :]
      auto beamformers_gnb_cid = matx::slice<3>(
          beamformers_gnb.data(), {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
      (beamformers_gnb_cid = 0.).run(stream);

      auto beamformers_ue_cid = matx::slice<3>(
          beamformers_ue.data(), {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
      (beamformers_ue_cid = 0.).run(stream);

      // Note: Clone creates {n_prb, subcarriers_per_prb} -> {subcarriers}
      auto total_layers_per_prb_k = matx::lcollapse<2>(
          matx::clone<2>(total_layers_per_prb,
                         {matx::matxKeepDim, config.subcarriers_per_prb}));

      (beamformers_gnb_cid = matx::conj(VT)).run(stream);

      // np.linalg.norm (beamformers_gnb_cid, "fro")
      auto beamformers_gnb_cid_norm =
          matx::make_tensor<BeamformersValueType::value_type, 1>(
              {beamformers_gnb_cid.Size(0)});
      (beamformers_gnb_cid_norm =
           matx::sqrt(matx::sum(matx::abs2(beamformers_gnb_cid), {1, 2})))
          .run(stream);

      checkCudaError(__LINE__);

      // normalize per subcarrier
      auto beamformers_gnb_cid_norm_cloned =
          matx::clone<3>(beamformers_gnb_cid_norm,
                         {matx::matxKeepDim, beamformers_gnb_cid.Size(1),
                          beamformers_gnb_cid.Size(2)});
      matx::IF(beamformers_gnb_cid_norm_cloned > 0,
               beamformers_gnb_cid =
                   beamformers_gnb_cid / beamformers_gnb_cid_norm_cloned)
          .run(stream);

      checkCudaError(__LINE__);

      // clone creates {subcarriers, ul_max_ue_layers , gnb_pane_el}
      auto U_slice = matx::slice<3>(U.Permute({0, 2, 1}), {0, 0, 0},
                                    beamformers_ue_cid.Shape());
      matx::IFELSE(
          matx::index(1) <
              matx::clone<3>(total_layers_per_prb_k,
                             {matx::matxKeepDim, beamformers_ue_cid.Size(1),
                              beamformers_ue_cid.Size(2)}),
          beamformers_ue_cid = U_slice,
          beamformers_ue_cid =
              static_cast<typename decltype(U_slice)::value_type>(0))
          .run(stream);

      // np.linalg.norm (beamformers_ue_cid, "fro")
      auto beamformers_ue_cid_norm =
          matx::make_tensor<BeamformersValueType::value_type, 1>(
              {beamformers_ue_cid.Size(0)});
      (beamformers_ue_cid_norm =
           matx::sqrt(matx::sum(matx::abs2(beamformers_ue_cid), {1, 2})))
          .run(stream);

      // normalize per subcarrier
      auto beamformers_ue_cid_norm_cloned =
          matx::clone<3>(beamformers_ue_cid_norm,
                         {matx::matxKeepDim, beamformers_ue_cid.Size(1),
                          beamformers_ue_cid.Size(2)});
      matx::IF(beamformers_ue_cid_norm_cloned > 0,
               beamformers_ue_cid =
                   beamformers_ue_cid / beamformers_ue_cid_norm_cloned)
          .run(stream);

      checkCudaError(__LINE__);

      // calculate energy per prb
      auto energy_prb_cid =
          matx::make_tensor<UserSnrValueType>({prb_cid.Size(0)});

      // S_filter = {subcarriers, gnb_panel_el}
      auto S_filter = matx::make_tensor<typename decltype(S)::type>(S.Shape());
      matx::IFELSE(matx::index(1) < matx::clone<2>(total_layers_per_prb_k,
                                                   {matx::matxKeepDim,
                                                    matx::index_t{S.Size(1)}}),
                   S_filter = S,
                   S_filter = static_cast<typename decltype(S)::value_type>(0))
          .run(stream);

      // View(S_filter) = {n_prbs, subcarriers_per_prb, gnb_pane_el}
      auto S_filter_reshape = S_filter.View(
          {config.subcarriers / config.subcarriers_per_prb,
           config.subcarriers_per_prb, static_cast<int32_t>(S.Size(1))});
      (energy_prb_cid = matx::sum(matx::pow(S_filter_reshape, 2.), {1, 2}))
          .run(stream);

      // collapse ueSNR right most dimensions
      auto ueSnr_cid = ueSnr.data.Slice<1>(
          {cidx, 0, 0}, {matx::matxDropDim, matx::matxEnd, matx::matxDropDim});

      (ueSnr_cid =
           matx::round(10. * matx::log10(energy_prb_cid / N0_per_prb) * 100.) /
           100.)
          .run(stream);

      checkCudaError(__LINE__);
    }
  }

  cudaStreamSynchronize(stream);
}

void bmul_svd_python(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers_gnb,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE, UL>
        &beamformers_ue,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_SVD> &ueSnr) {

  // Call the main function with stream = nullptr
  bmul_svd(assoc, config, channels, layers, prbs, beamformers_gnb,
           beamformers_ue, ueSnr, nullptr);
}

void bmul_no_prec(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, BE> &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers_gnb,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, UE, UL>
        &beamformers_ue,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_SVD> &ueSnr,
    cudaStream_t stream) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  THROW_IF_FALSE(prbs.users_per_prb.Size(1) == config.n_prbs());
  const int totol_prbs = config.n_prbs();

  cudaError_t err;

  auto checkCudaError = [&](auto arg) {
    cudaStreamSynchronize(stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cout << cudaGetErrorString(err) << " " << arg << std::endl;
      THROW_IF_FALSE(err == cudaSuccess);
    }
  };

  // Generate channels_assoc_map indirection array
  // Maps the user association_uidx(ue) -> channel_uidx(ue)
  std::vector<matx::tensor_t<int, 1>> channels_assoc_map(
      channels.get_association_map(assoc));

  // Check if there is more than one ue per prb
  // for (int cidx = 0; cidx < assoc.get_nTotalCells(); ++cidx)
  for (auto [cid, channels_cidx] : channels.cidx_map) {
    const auto cidx = assoc.get_cidx(cid);
    auto nusers_per_prb_cid = prbs.nusers_cid(cidx);

    for (int prb_idx = 0; prb_idx < nusers_per_prb_cid.Size(0); prb_idx++) {
      if (nusers_per_prb_cid(prb_idx) > 1) {
        THROW_AERIAL_SIM_EXCEPTION(
            "Cannot support MU-MIMO by No BF!"); // Need to fix the BF data
                                                 // structure and logic in
                                                 // generate_after_ue_bf
      }
    }
  }
  for (auto [cid, channels_cidx] : channels.cidx_map) {
    const auto cidx = assoc.get_cidx(cid);
    auto prb_cid = prbs(cidx); // retrieves all prbs for cid

    const auto nusers = assoc.get_nusers_cidx(cidx);

    if (nusers > 0) {

      auto layers_list_nlayers_prb_cid =
          matx::make_tensor<int>(prbs.users_per_prb.Shape());
      auto layers_list_nlayers_prb =
          matx::slice<2>(layers_list_nlayers_prb_cid, {cidx, 0, 0},
                         {matx::matxDropDim, matx::matxEnd, matx::matxEnd});

      auto nlayers_cid = layers.nlayers_per_user(cid); // can't find cid..

      auto get_nlayers_matx_op =
          GetNLayersForEachPrb(layers_list_nlayers_prb, nlayers_cid, prb_cid);
      get_nlayers_matx_op.run(stream);

      auto total_layers_per_prb_cid = matx::make_tensor<int>(
          {static_cast<matx::index_t>(assoc.get_nTotalCells()),
           config.n_prbs()});
      auto total_layers_per_prb = total_layers_per_prb_cid.Slice<1>(
          {cidx, 0}, {matx::matxDropDim, matx::matxEnd});

      auto sum_nlayers_matx_op =
          SumEachPrb(total_layers_per_prb, layers_list_nlayers_prb);
      sum_nlayers_matx_op.run(stream);

      checkCudaError(__LINE__);

      // temporary tensors
      auto U = matx::make_tensor<ChannelsValueType>(
          {config.subcarriers, channels(cid).Size(3), channels(cid).Size(3)});
      auto V = matx::make_tensor<ChannelsValueType>(
          {config.subcarriers, channels(cid).Size(4), channels(cid).Size(4)});

      (U = matx::clone<3>(
           matx::eye<ChannelsValueType>(
               {channels(cid).Size(3), channels(cid).Size(3)}),
           {config.subcarriers, matx::matxKeepDim, matx::matxKeepDim}))
          .run(stream);
      (V = matx::clone<3>(
           matx::eye<ChannelsValueType>(
               {channels(cid).Size(4), channels(cid).Size(4)}),
           {config.subcarriers, matx::matxKeepDim, matx::matxKeepDim}))
          .run(stream);

      checkCudaError(__LINE__);

      // now assign beamformers_gnb[:total_layers, :] = VT[:total_layers,
      // :].conj() and beamformers_ue[:total_layers, :] = U[:total_layers, :]
      auto beamformers_gnb_cid = matx::slice<3>(
          beamformers_gnb.data(), {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
      (beamformers_gnb_cid = 0.).run(stream);

      auto beamformers_ue_cid = matx::slice<3>(
          beamformers_ue.data(), {cidx, 0, 0, 0},
          {matx::matxDropDim, matx::matxEnd, matx::matxEnd, matx::matxEnd});
      (beamformers_ue_cid = 0.).run(stream);

      // Note: Clone creates {n_prb, subcarriers_per_prb} -> {subcarriers}
      auto total_layers_per_prb_k = matx::lcollapse<2>(
          matx::clone<2>(total_layers_per_prb,
                         {matx::matxKeepDim, config.subcarriers_per_prb}));

      (beamformers_gnb_cid = matx::conj(V)).run(stream);

      checkCudaError(__LINE__);

      // clone creates {subcarriers, ul_max_ue_layers , gnb_pane_el}
      auto U_slice = matx::slice<3>(U, {0, 0, 0}, beamformers_ue_cid.Shape());
      matx::IFELSE(
          matx::index(1) <
              matx::clone<3>(total_layers_per_prb_k,
                             {matx::matxKeepDim, beamformers_ue_cid.Size(1),
                              beamformers_ue_cid.Size(2)}),
          beamformers_ue_cid = U_slice,
          beamformers_ue_cid =
              static_cast<typename decltype(U_slice)::value_type>(0))
          .run(stream);

      // np.linalg.norm (beamformers_ue_cid, "fro")
      auto beamformers_ue_cid_norm =
          matx::make_tensor<BeamformersValueType::value_type, 1>(
              {beamformers_ue_cid.Size(0)});
      (beamformers_ue_cid_norm =
           matx::sqrt(matx::sum(matx::abs2(beamformers_ue_cid), {1, 2})))
          .run(stream);

      // normalize per subcarrier
      auto beamformers_ue_cid_norm_cloned =
          matx::clone<3>(beamformers_ue_cid_norm,
                         {matx::matxKeepDim, beamformers_ue_cid.Size(1),
                          beamformers_ue_cid.Size(2)});
      matx::IF(beamformers_ue_cid_norm_cloned > 0,
               beamformers_ue_cid =
                   beamformers_ue_cid / beamformers_ue_cid_norm_cloned)
          .run(stream);

      checkCudaError(__LINE__);
    }
  }

  cudaStreamSynchronize(stream);
}

using BeamformingScLevelGroupsType =
    BeamformingScLevelGroups<cidType, Associations<cidType, uidType>>;
template void ASIM_EXPORT bmul_zf<BeamformingScLevelGroupsType>(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, aerialsim::CfrType::BE>
        &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const BeamformingScLevelGroupsType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream);

using BeamformingPrbgLevelGroupsType =
    BeamformingPrbgLevelGroups<cidType, Associations<cidType, uidType>>;
template void ASIM_EXPORT bmul_zf<BeamformingPrbgLevelGroupsType>(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, aerialsim::CfrType::BE>
        &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const BeamformingPrbgLevelGroupsType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream);

using BeamformingUegLevelGroupsType =
    BeamformingUegLevelGroups<cidType, Associations<cidType, uidType>>;
template void ASIM_EXPORT bmul_zf<BeamformingUegLevelGroupsType>(
    const Associations<cidType, uidType> &assoc, const Config &config,
    const Channels<ChannelsValueType, cidType, uidType, aerialsim::CfrType::BE>
        &channels,
    const Layers<cidType, uidType, LayersValueType> &layers,
    const Prbs<cidType, uidType> &prbs,
    const Ports<cidType, uidType, PortsValueType> &ports,
    const BeamformingUegLevelGroupsType &beamgroups, const float rho,
    Beamformers<BeamformersValueType, Associations<cidType, uidType>, gNB, UL>
        &beamformers,
    UserSnr<cidType, UserSnrValueType, Associations<cidType, uidType>,
            ASIM_BF_ZF> &ueSnr,
    cudaStream_t stream);

} // namespace aerialsim
