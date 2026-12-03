// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#if !defined(ASIM_H_INCLUDED_)
#define ASIM_H_INCLUDED_
#include <complex>
#include <cuda/std/complex>
// #define DEBUG_MODE

enum cumacWbSinrMode_t {
  CUMAC_SINR_MODULE = 0,
  L1_REPORT = 1,
};

enum bfGrpLevel_t {
  SUBCARRIER_LEVEL = 0,
  PRBG_LEVEL = 1,
  UEG_LEVEL = 2,
};

enum bfPwrAllc_t {
  RAW = 0,           // simply normalize F without any power adjustment
  WATER_FILLING = 1, // for MU-MIMO, water filling between UEs
  EQUAL = 2,         // equal power allocation across layers
};

// TODO: nice to move all asim constants to namespace
namespace asim_constants {

constexpr int CHEST_DURATION_1US = 1;
constexpr int CHEST_DURATION_2US = 2;

constexpr float sinValThr = 0.1; // TODO: add to API
constexpr float olla_delta = 0.0;
constexpr int numUeForGrpPerCell = 16;

constexpr bool enable_cumac_bf = false;

constexpr bool ASIM_PDSCH_PRINT_CONFIG() { return false; }
// constexpr float AFTER_SCALING_SIGMA_CONST() {return pow(10.0f, -2.4082f);} //
// noise sigma after scaling to improve precision
constexpr float AFTER_SCALING_SIGMA_CONST() { return 1; }

constexpr cumacWbSinrMode_t CUMAC_WBSINR_MODE() { return L1_REPORT; }
#ifdef ASIM_CUPHY_FP32_ENABLED
constexpr cudaDataType CUPHY_RX_SINGAL_TYPE =
    CUDA_C_32F; // switch between FP16 and FP32
#else
constexpr cudaDataType CUPHY_RX_SINGAL_TYPE = CUDA_C_16F;
#endif
} // namespace asim_constants

#define SUBCARRIERS_PER_PRB (12)

// cuMac
#define MAX_PRB_GRPS (68)

#define MAX_TB_SIZE_4LAYER_BYTES                                               \
  (160000) // approximately larger than tb size for 273*14*4 MCS 27
#define MAX_TB_SIZE (ASIM_PDSCH_MAX_CELL_NUM * MAX_TB_SIZE_4LAYER_BYTES) //
#define MAX_XTF_SIZE (ASIM_PDSCH_MAX_CELL_NUM * 273 * 12 * 14 * 4 * 8)

#define MAX_DL_GNB_LAYERS (4)

// 4 LAYERS MAX SUPPORTED
#define MAX_N_MASKS_PER_SELECTION 6
#define NLAYERS 4

#define MAX_N_COMBS (4 + 6 + 4 + 1)

#define MCS_LUT_SIZE 28

#define LAYER_OPTIONS_SIZE (3)

static __device__ uint32_t dLayerOptions[3] = {1, 2, 4};
static inline uint32_t layerOptions[3] = {1, 2, 4};

static __device__ uint32_t
    dLayerCountsMap[NLAYERS * MAX_N_MASKS_PER_SELECTION] = {
        1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 0, 0, 4, 0, 0, 0, 0, 0};

static __device__ uint8_t
    dLayerMapBitMasks[NLAYERS][MAX_N_MASKS_PER_SELECTION] = {
        {1, 2, 4, 8, 0, 0},
        {3, 5, 9, 6, 10, 12},
        {7, 11, 13, 14, 0, 0},
        {15, 0, 0, 0, 0, 0}};
static inline uint16_t layerMapBitMasks[NLAYERS][MAX_N_MASKS_PER_SELECTION] = {
    {1, 2, 4, 8, 0, 0},
    {3, 5, 9, 6, 10, 12},
    {7, 11, 13, 14, 0, 0},
    {15, 0, 0, 0, 0, 0}};

static __device__ uint32_t dLayerCounts[NLAYERS] = {1, 2, 3, 4};
static __device__ uint32_t dLayerMapBitMaskLengths[NLAYERS] = {4, 6, 4, 1};
static inline uint32_t layerMapBitMaskLengths[NLAYERS] = {4, 6, 4, 1};

static __device__ float mcs_to_10_percent_ber[4][MCS_LUT_SIZE] = {
    {0.3,  0.2,  2.0,  3.6,  5.2,  7.4,  8.2,  9.4,  10.3, 11.0,
     11.3, 12.8, 13.7, 15.0, 15.4, 16.5, 17.5, 18.6, 19.1, 20.4,
     21.6, 22.2, 23.2, 24.5, 25.2, 26.0, 27.1, 28.3},
    {0.0,  0.1,  1.9,  3.5,  5.1,  7.3,  8.3,  9.3,  10.2, 10.7,
     11.3, 12.9, 13.7, 14.8, 15.7, 16.5, 17.6, 18.6, 19.1, 20.4,
     21.6, 22.2, 23.2, 24.5, 25.2, 26.0, 27.1, 28.2},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.0,  0.1,  1.9,  3.5,  5.1,  7.3,  8.3,  9.3,  10.2, 10.7,
     11.3, 12.9, 13.7, 14.8, 15.7, 16.5, 17.6, 18.6, 19.1, 20.4,
     21.6, 22.2, 23.2, 24.5, 25.2, 26.0, 27.1, 28.2}};

enum asimMultiUserType_t {
  ASIM_SU_MIMO = 0,
  ASIM_MU_MIMO = 1,
};

enum asimSchedulerMode_t {
  PYTHON_SCHEDULER = 0,
  RANDOM_SCHEDULER = 1,
  CUMAC_SCHEDULER_PF = 2,
  CUMAC_SCHEDULER_RR = 3,
};

/* derive scaling factor for cuMac
1. Get a large set of raw per-RE SNR data points. Pt_perRePerAnt = tx power per
SC per antenna
2. Find the largest and smallest per-RE SNR in dB, gamma_max and gamma_min
3. a = log10(sqrt(10^(gamma_max/10)/Pt_perRePerAnt)), b =
log10(sqrt(10^(gamma_min/10)/Pt_perRePerAnt)) 4 scaling factor should be
sigma*10^((a+b)/2)

And optimal scaling factor for channel coeffs is sigma*10^2.4082
(sigma^2*10^4.8164 for noise variance)
*/

/*Pt_perRePerAnt is not used any more. scale by Pt_perPrbgPerAnt*/

enum asimBeamformingMethod_t {
  ASIM_BF_ZF = 0,
  ASIM_BF_SVD = 1,
  ASIM_BF_NO_PREC = 2,
};

template <typename T> inline T ConvertComplex(const T &in) { return in; }

template <typename T>
inline cuda::std::complex<T> ConvertComplex(const std::complex<T> in) {
  return {in.real(), in.imag()};
}

template <typename T>
inline std::complex<T> ConvertComplex(const cuda::std::complex<T> in) {
  return {in.real(), in.imag()};
}

#endif /* !defined(ASIM_H_INCLUDED_) */