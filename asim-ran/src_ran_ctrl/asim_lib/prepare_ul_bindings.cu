// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "asim.hpp"
#include "prepare_ul.hpp"

PYBIND11_MODULE(prepare_ul, m) {
  m.doc() = "pybind11 MatX compatible prepare_ul methods";
  m.def("prepare_ul_gpu", &aerialsim::prepare_ul_py);
  m.def("generate_after_ue_bf_gpu", &aerialsim::generate_after_ue_bf_py);
}