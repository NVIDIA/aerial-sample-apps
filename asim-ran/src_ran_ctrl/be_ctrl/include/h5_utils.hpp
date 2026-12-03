// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <vector>
#include <string>
#include <cstring>
#include <future>
#include <hdf5.h>
#include "asim.hpp"

namespace aerialsim {

static constexpr bool UseDeviceSync = true;
static constexpr bool UseHostMemory = false;
// Helper class to manage synchronization for HDF5 write thread
// Template parameter selects synchronization domain at compile time:
//   UseDeviceSync = true  -> GPU event-based sync (copy enqueued on CUDA
//   stream) UseDeviceSync = false -> CPU promise/future-based sync (immediate
//   memcpy)
template <bool UseDeviceSync> class WriteThreadSync {
private:
  cudaEvent_t event_ = nullptr;
  std::promise<void> promise_;
  std::future<void> future_;

public:
  // Constructor selects sync mechanism based on template argument
  explicit WriteThreadSync() {
    if constexpr (UseDeviceSync) {
      cudaEventCreate(&event_);
    } else {
      future_ = promise_.get_future();
    }
  }

  // Check if using device memory path
  bool is_device_memory() const { return UseDeviceSync; }

  // Get CUDA event for device memory path
  cudaEvent_t get_event() const { return event_; }

  // Get promise reference for managed/host memory path
  std::promise<void> &get_promise() { return promise_; }

  // Prepare copy to host memory.
  // - Device sync (UseDeviceSync=true): requires a valid CUDA stream; performs
  // async copy and records an event.
  // - Host sync (UseDeviceSync=false): ignores stream; performs CPU memcpy and
  // fulfills promise.
  template <typename Tensor>
  auto prepare(const Tensor &src_tensor, cudaStream_t stream = nullptr) {
    using ValueType = typename Tensor::value_type;
    constexpr int Rank = Tensor::Rank();

    // Allocate host memory
    auto host_tensor = matx::make_tensor<ValueType>(src_tensor.Shape(),
                                                    matx::MATX_HOST_MEMORY);

    if constexpr (UseDeviceSync) {
      // Device path: async copy on provided stream and record event
      matx::copy(host_tensor, src_tensor, stream);
      if (event_ != nullptr) {
        cudaEventRecord(event_, stream);
      }

    } else {
      // Host/managed path: synchronous memcpy and signal completion
      std::memcpy(host_tensor.Data(), src_tensor.Data(),
                  src_tensor.TotalSize() * sizeof(ValueType));
      promise_.set_value();
    }

    return host_tensor;
  }

  // Wait for copy to complete (either event or future)
  void wait() {
    if constexpr (UseDeviceSync) {
      if (event_ != nullptr) {
        cudaEventSynchronize(event_);
        event_ = nullptr;
      }
    } else {
      if (future_.valid()) {
        future_.wait();
        // Invalidate the future to make wait() idempotent
        future_ = std::future<void>();
      }
    }
  }

  // Destructor cleans up CUDA event if not already done
  ~WriteThreadSync() {
    // Ensure any pending operations are complete
    wait();

    if constexpr (UseDeviceSync) {
      if (event_ != nullptr) {
        cudaEventDestroy(event_);
      }
    }
  }

  // Disable copy (move-only type)
  WriteThreadSync(const WriteThreadSync &) = delete;
  WriteThreadSync &operator=(const WriteThreadSync &) = delete;
  WriteThreadSync(WriteThreadSync &&) = default;
  WriteThreadSync &operator=(WriteThreadSync &&) = default;
};

} // namespace aerialsim

void set_h5_compression(hid_t plist_id) { H5Pset_deflate(plist_id, 9); }

/// Currently metdata must always be written first for the firs time slot
void write_rx_ft_grid_metadata_to_h5(std::string filename, unsigned int slot,
                                     uint8_t slot_type,
                                     const std::vector<int> &uids,
                                     const std::vector<int> &cids) {
  // Open the file with H5F_ACC_TRUNC and LZF compression
  hid_t file_id =
      (slot == 0)
          ? H5Fcreate(filename.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)
          : H5Fopen(filename.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  ;
  hid_t group_id = H5Gcreate(file_id, std::to_string(slot).c_str(), H5P_DEFAULT,
                             H5P_DEFAULT, H5P_DEFAULT);
  hid_t plist_id = H5Pcreate(H5P_DATASET_CREATE);

  // Create the dataset for uids
  {
    const hsize_t dims[1] = {size(uids)};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id = H5Dcreate(group_id, "uids", H5T_NATIVE_INT, dataspace_id,
                                 H5P_DEFAULT, plist_id, H5P_DEFAULT);
    H5Dwrite(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT,
             uids.data());
    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
  }

  // Create the dataset for cids
  {
    const hsize_t dims[1] = {size(cids)};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id = H5Dcreate(group_id, "cids", H5T_NATIVE_INT, dataspace_id,
                                 H5P_DEFAULT, plist_id, H5P_DEFAULT);
    H5Dwrite(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT,
             cids.data());
    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
  }

  // Create the dataset for tids
  {
    const hsize_t dims[1] = {1};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id =
        H5Dcreate(group_id, "slot_type", H5T_NATIVE_INT, dataspace_id,
                  H5P_DEFAULT, plist_id, H5P_DEFAULT);
    H5Dwrite(dataset_id, H5T_NATIVE_UINT8, H5S_ALL, H5S_ALL, H5P_DEFAULT,
             &slot_type);
    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
  }

  // Close the file
  H5Pclose(plist_id);
  H5Gclose(group_id);
  H5Fclose(file_id);
}

// Helper function to write HDF5 data (common code)
// hdf5_payload is always a host memory copy prepared by
// WriteThreadSync::prepare()
void write_rx_ft_grid_data_to_h5_impl(
    std::string filename, unsigned int slot,
    const matx::tensor_t<aerialsim::ChannelsValueType, 4> &hdf5_payload) {
  // Open the file with H5F_ACC_TRUNC and LZF compression
  hid_t file_id = H5Fopen(filename.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
  hid_t group_id = H5Gopen(file_id, std::to_string(slot).c_str(), H5P_DEFAULT);

  // Create the HDF5 compound type
  hid_t complex_float_type =
      H5Tcreate(H5T_COMPOUND, sizeof(aerialsim::ChannelsValueType));

  // Insert the real and imaginary parts into the compound type
  H5Tinsert(complex_float_type, "real", 0, H5T_NATIVE_FLOAT);
  H5Tinsert(complex_float_type, "imag", sizeof(float), H5T_NATIVE_FLOAT);

  // Create the dataset for mRxSignal
  const hsize_t dims[hdf5_payload.Rank()] = {
      static_cast<hsize_t>(hdf5_payload.Size(0)),
      static_cast<hsize_t>(hdf5_payload.Size(1)),
      static_cast<hsize_t>(hdf5_payload.Size(2)),
      static_cast<hsize_t>(hdf5_payload.Size(3))};

  // set chunking information for compression per cid
  hid_t plist_id = H5Pcreate(H5P_DATASET_CREATE);
  const hsize_t chunk_dims[hdf5_payload.Rank()] = {
      1, static_cast<hsize_t>(hdf5_payload.Size(1)),
      static_cast<hsize_t>(hdf5_payload.Size(2)),
      static_cast<hsize_t>(hdf5_payload.Size(3))};

  if (hdf5_payload.Size(0) != 1) {
    [[maybe_unused]] auto status = H5Pset_chunk(plist_id, 4, chunk_dims);
    set_h5_compression(plist_id);
  }

  hid_t dataspace_id = H5Screate_simple(hdf5_payload.Rank(), dims, NULL);
  hid_t dataset_id =
      H5Dcreate(group_id, "mRxSignal", complex_float_type, dataspace_id,
                H5P_DEFAULT, plist_id, H5P_DEFAULT);

  H5Dwrite(dataset_id, complex_float_type, H5S_ALL, H5S_ALL, H5P_DEFAULT,
           hdf5_payload.Data());
  H5Dclose(dataset_id);
  H5Sclose(dataspace_id);
  H5Pclose(plist_id);

  // Close the file
  H5Gclose(group_id);
  H5Fclose(file_id);
}

// Overload for device memory: uses CUDA stream and event
void write_rx_ft_grid_data_to_h5(
    std::string filename, unsigned int slot,
    const matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal,
    cudaStream_t stream, cudaEvent_t copy_complete_event) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  // Wait for GPU copy to complete before HDF5 write
  cudaEventSynchronize(copy_complete_event);

  // mRxSignal is already the host copy (hdf5_payload) prepared by prepare()
  write_rx_ft_grid_data_to_h5_impl(filename, slot, mRxSignal);
}

// Overload for managed/host memory: uses promise for CPU synchronization
void write_rx_ft_grid_data_to_h5(
    std::string filename, unsigned int slot,
    const matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  // mRxSignal is already the host copy (hdf5_payload) prepared by prepare()
  write_rx_ft_grid_data_to_h5_impl(filename, slot, mRxSignal);
}

// Overload for device memory: uses CUDA stream and event
void write_rx_ft_grid_to_h5(
    std::string filename, unsigned int slot, uint8_t slot_type,
    const matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal,
    const std::vector<aerialsim::uidType> &uids,
    const std::vector<aerialsim::cidType> &cids, cudaStream_t stream,
    cudaEvent_t copy_complete_event) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  // write user information
  write_rx_ft_grid_metadata_to_h5(filename, slot, slot_type, uids, cids);

  // write rx ft grid (device memory path)
  write_rx_ft_grid_data_to_h5(filename, slot, mRxSignal, stream,
                              copy_complete_event);
}

// Overload for managed/host memory: uses promise for CPU synchronization
void write_rx_ft_grid_to_h5(
    std::string filename, unsigned int slot, uint8_t slot_type,
    const matx::tensor_t<aerialsim::ChannelsValueType, 4> &mRxSignal,
    const std::vector<aerialsim::uidType> &uids,
    const std::vector<aerialsim::cidType> &cids) {
  MATX_NVTX_START("", matx::MATX_NVTX_LOG_USER);

  // write user information
  write_rx_ft_grid_metadata_to_h5(filename, slot, slot_type, uids, cids);

  // write rx ft grid (managed/host memory path)
  write_rx_ft_grid_data_to_h5(filename, slot, mRxSignal);
}