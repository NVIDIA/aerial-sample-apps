// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef GPUDEVICE_H
#define GPUDEVICE_H

#include <atomic>
#include <vector>
#include <array>
#include <stdio.h>
#include <assert.h>
#include <memory>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include "logger.hpp"

namespace aerialsim {

#define CUDA_CHECK_PHYDRIVER(stmt)                                             \
  do {                                                                         \
    cudaError_t result1 = (stmt);                                              \
    if (cudaSuccess != result1) {                                              \
      LOG(ERROR) << "[" << __FILE__ << ":" << __LINE__                         \
                 << "] cuda failed with result1 "                              \
                 << cudaGetErrorString(result1);                               \
      cudaError_t result2 = cudaGetLastError();                                \
      if (cudaSuccess != result2) {                                            \
        LOG(ERROR) << "[" << __FILE__ << ":" << __LINE__                       \
                   << "] cuda failed with result2 "                            \
                   << cudaGetErrorString(result2) << " result1 "               \
                   << cudaGetErrorString(result1);                             \
        cudaError_t result3 = cudaGetLastError(); /*check for stickiness*/     \
        if (cudaSuccess != result3) {                                          \
          LOG(ERROR) << "[" << __FILE__ << ":" << __LINE__                     \
                     << "] cuda failed with result3 "                          \
                     << cudaGetErrorString(result3) << " result2 "             \
                     << cudaGetErrorString(result2) << " result1 "             \
                     << cudaGetErrorString(result1);                           \
        }                                                                      \
      }                                                                        \
    }                                                                          \
  } while (0)

// NB. Buffer management inspired by cuPHY
struct device_alloc {
  static void *allocate(size_t nbytes) {
    void *addr;
    CUDA_CHECK_PHYDRIVER(cudaMalloc(&addr, nbytes));
    return addr;
  }
  static void deallocate(void *addr) {
    // NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "device_alloc
    // CUDA_CHECK_PHYDRIVER(cudaFree"));
    CUDA_CHECK_PHYDRIVER(cudaFree(addr));
  }

  static void clear(void *addr, size_t nbytes) {
    CUDA_CHECK_PHYDRIVER(cudaMemset(addr, 0, nbytes));
  }
};

// NB. Buffer management inspired by cuPHY
struct hpinned_alloc {
  static void *allocate(size_t nbytes) {
    void *addr;
    // CUDA_CHECK_PHYDRIVER(cudaMallocHost(&addr, nbytes));
    CUDA_CHECK_PHYDRIVER(cudaHostAlloc(
        &addr, nbytes, cudaHostAllocDefault | cudaHostAllocPortable));
    return addr;
  }

  static void deallocate(void *addr) {
    // NVLOGE_FMT(TAG, AERIAL_CUDA_API_EVENT, "hpinned_alloc
    // CUDA_CHECK_PHYDRIVER(cudaFreeHost"));
    CUDA_CHECK_PHYDRIVER(cudaFreeHost(addr));
  }

  static void clear(void *addr, size_t nbytes) { memset(addr, 0, nbytes); }
};

template <typename T, class TAllocator> class IOBuf {
public:
  IOBuf() : _addr(nullptr), _size(0) {}
  IOBuf(size_t numElements)
      : // addr(static_cast<T*>(TAllocator::allocate(numElements * sizeof(T)))),
        _size(numElements) {
    _addr = static_cast<T *>(TAllocator::allocate(_size * sizeof(T)));
  };

  ~IOBuf() {
    if (_addr) {
      // NVLOGI_FMT(TAG, "Free the IOBuf of {} bytes", _size);
      TAllocator::deallocate(_addr);
    }
  }

  T *addr() { return _addr; }
  size_t size() const { return _size; }
  void clear() { TAllocator::clear(_addr, _size); }

private:
  T *_addr;
  size_t _size;
};

typedef IOBuf<uint8_t, device_alloc> dev_buf;
typedef IOBuf<uint8_t, hpinned_alloc> host_buf;

} // namespace aerialsim

#endif
