// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

template <typename T>
pybind11::array_t<T> hostToNumpy(T *dataPtr, uint32_t dim0, uint32_t dim1) {
  return pybind11::array_t<T>(
      {dim0, dim1},                  // Shape
      {sizeof(T), sizeof(T) * dim0}, // Strides (in bytes) for each index
      dataPtr                        // The data pointer
  );
}

template <typename T>
pybind11::array_t<T> hostToNumpy(T *dataPtr, uint32_t dim0, uint32_t dim1,
                                 uint32_t dim2) {
  return pybind11::array_t<T>(
      {dim0, dim1, dim2}, // Shape
      {sizeof(T), sizeof(T) * dim0,
       sizeof(T) * dim0 * dim1}, // Strides (in bytes) for each index
      dataPtr                    // The data pointer
  );
}

template <typename T>
pybind11::array_t<T> hostToNumpy(T *dataPtr, uint32_t dim0, uint32_t dim1,
                                 uint32_t dim2, uint32_t dim3) {
  return pybind11::array_t<T>(
      {dim0, dim1, dim2, dim3}, // Shape
      {sizeof(T), sizeof(T) * dim0, sizeof(T) * dim0 * dim1,
       sizeof(T) * dim0 * dim1 * dim2}, // Strides (in bytes) for each index
      dataPtr                           // The data pointer
  );
}

template <typename T>
pybind11::array_t<T> hostToNumpy(T *dataPtr, uint32_t dim0, uint32_t dim1,
                                 uint32_t dim2, uint32_t dim3, uint32_t dim4) {
  return pybind11::array_t<T>(
      {dim0, dim1, dim2, dim3, dim4}, // Shape
      {sizeof(T), sizeof(T) * dim0, sizeof(T) * dim0 * dim1,
       sizeof(T) * dim0 * dim1 * dim2,
       sizeof(T) * dim0 * dim1 * dim2 *
           dim3}, // Strides (in bytes) for each index
      dataPtr     // The data pointer
  );
}

template <typename T>
pybind11::array_t<T> hostToNumpyRowMajor(T *dataPtr, uint32_t dim0,
                                         uint32_t dim1, uint32_t dim2,
                                         uint32_t dim3) {
  return pybind11::array_t<T>(
      {dim0, dim1, dim2, dim3}, // Shape
      {sizeof(T) * dim1 * dim2 * dim3, sizeof(T) * dim2 * dim3,
       sizeof(T) * dim3, sizeof(T)}, // Strides (in bytes) for each index
      dataPtr                        // The data pointer
  );
}

template <typename T>
pybind11::array_t<T> hostToNumpyRowMajor(T *dataPtr, uint32_t dim0,
                                         uint32_t dim1, uint32_t dim2,
                                         uint32_t dim3, uint32_t dim4) {
  return pybind11::array_t<T>(
      {dim0, dim1, dim2, dim3, dim4}, // Shape
      {sizeof(T) * dim1 * dim2 * dim3 * dim4, sizeof(T) * dim2 * dim3 * dim4,
       sizeof(T) * dim3 * dim4, sizeof(T) * dim4,
       sizeof(T)}, // Strides (in bytes) for each index
      dataPtr      // The data pointer
  );
}
