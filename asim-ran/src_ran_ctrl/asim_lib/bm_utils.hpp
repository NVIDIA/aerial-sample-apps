// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "asim.hpp"

namespace aerialsim {

// gets nlayers for each prb
template <typename OutputType, typename NLayersType, typename PrbType>
class GetNLayersForEachPrb
    : public matx::BaseOp<
          GetNLayersForEachPrb<OutputType, NLayersType, PrbType>> {
  OutputType output_;
  const NLayersType nlayers_cid; // should just be tensor_t(nprbs)
  const PrbType prbs_cid;        // should just be tensor_t(nprbs, nue_per_prb)

public:
  GetNLayersForEachPrb(OutputType &output, const NLayersType &layers,
                       const PrbType &prbs)
      : output_(output), nlayers_cid(layers), prbs_cid(prbs) {}

  using matxop = bool;
  using value_type = typename OutputType::value_type;
  using shape_type = matx::index_t;
  using self_type = GetNLayersForEachPrb<OutputType, NLayersType, PrbType>;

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
          matx::detail::get_operator_capability<Cap>(nlayers_cid),
          matx::detail::get_operator_capability<Cap>(prbs_cid));
    }
  }

  template <matx::detail::ElementsPerThread EPT>
  __MATX_DEVICE__ inline void operator()(matx::index_t prb_idx,
                                         matx::index_t prb_uidx) {

    auto uidx_in_cid = prbs_cid(prb_idx, prb_uidx);
    // // check for invalid indices
    if (uidx_in_cid >= 0) {
      output_(prb_idx, prb_uidx) = nlayers_cid(uidx_in_cid);
    } else {
      output_(prb_idx, prb_uidx) = 0; // INVALID
    }
  }

  constexpr __MATX_HOST__ __MATX_DEVICE__ inline matx::index_t
  Size(uint32_t i) const {
    return prbs_cid.Size(i);
  }
  static inline constexpr __MATX_HOST__ __MATX_DEVICE__ int32_t Rank() {
    return PrbType::Rank();
  }
};
} // namespace aerialsim