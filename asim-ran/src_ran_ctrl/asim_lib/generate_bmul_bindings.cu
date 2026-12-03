// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "generate_bmul_gpu.hpp"

PYBIND11_MODULE(generate_bmul, m) {
  m.doc() = "pybind11 MatX compatible generate_bmul methods";
  m.def("bmul_zf_sc",
        &aerialsim::bmul_zf_python<aerialsim::BeamformingScLevelGroups<
            aerialsim::cidType,
            aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>>);
  m.def("bmul_zf_prbg",
        &aerialsim::bmul_zf_python<aerialsim::BeamformingPrbgLevelGroups<
            aerialsim::cidType,
            aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>>);
  m.def("bmul_zf_ueg",
        &aerialsim::bmul_zf_python<aerialsim::BeamformingUegLevelGroups<
            aerialsim::cidType,
            aerialsim::Associations<aerialsim::cidType, aerialsim::uidType>>>);
  m.def("bmul_svd", &aerialsim::bmul_svd_python);
}