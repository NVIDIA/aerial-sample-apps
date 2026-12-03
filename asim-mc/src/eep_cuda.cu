// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// eep_cuda.cu -- CUDA twin of ArrayWire::embedded_element_patterns(): same
// summation order and beamforming math, parallelized over (excited element x
// angle).

#include "eep_cuda.h"
#include "mom_constants.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

inline void cuda_check(cudaError_t e, const char *what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("eep_cuda: ") + what + ": " +
                             cudaGetErrorString(e));
  }
}
#define CU(x) cuda_check((x), #x)

// Array factor phase, k * (r_hat . r_element). Mirrors the CPU phase table in
// ArrayWire::embedded_element_patterns(). pos is {y, z} already carried into
// the polarization's local frame by ArrayWire::local_element_positions_m().
__device__ __forceinline__ double beamforming(const double *pos, double th,
                                              double phi, double k) {
  return k * (pos[0] * sin(th) * sin(phi) + pos[1] * cos(th));
}

struct DevInputs {
  int n_elements, n_horizontal, n_vertical, n_theta, n_phi, dual_polarized;
  double k, dtheta_rad, dphi_rad;
  const double2 *q_inv; // row-major [n*n_elements + e]
  const double *g_theta, *theta_axis, *phi_axis, *element_pos_m;
};

// power[e, angle] = | g_theta * sum_n In_prime[n] * exp(j*bf(n,angle)) |^2
__global__ void power_kernel(DevInputs in, double *power) {
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const int n_ang = in.n_theta * in.n_phi;
  const long long total = (long long)in.n_elements * n_ang;
  if (tid >= total)
    return;

  const int e = (int)(tid / n_ang);
  const int angle = (int)(tid % n_ang);
  const int th_idx = angle / in.n_phi;
  const int phi_idx = angle % in.n_phi;
  const double thi = in.theta_axis[th_idx];
  const double phi_i = in.phi_axis[phi_idx];
  const int N = in.n_elements / 2;

  double sumr = 0.0, sumi = 0.0;
  for (int nInt = 0; nInt < in.n_elements; ++nInt) {
    if (in.dual_polarized && ((nInt >= N) != (e >= N))) {
      continue; // cross-polarization term contributes 0 (matches CPU)
    }
    const double bf =
        beamforming(&in.element_pos_m[2 * nInt], thi, phi_i, in.k);
    const double c = cos(bf), s = sin(bf);
    const double2 q =
        in.q_inv[(long long)nInt * in.n_elements + e]; // in_prime[nInt]
    sumr += q.x * c - q.y * s;
    sumi += q.x * s + q.y * c;
  }
  sumr *= in.g_theta[th_idx];
  sumi *= in.g_theta[th_idx];
  power[tid] = sumr * sumr + sumi * sumi;
}

// prad[e] = sum_angle power[e, angle] * sin(theta[th]); one block per element.
__global__ void prad_kernel(DevInputs in, const double *power, double *prad) {
  extern __shared__ double sh[];
  const int e = blockIdx.x;
  const int n_ang = in.n_theta * in.n_phi;
  double local = 0.0;
  for (int a = threadIdx.x; a < n_ang; a += blockDim.x) {
    const int th_idx = a / in.n_phi;
    local += power[(long long)e * n_ang + a] * sin(in.theta_axis[th_idx]);
  }
  sh[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    prad[e] = sh[0];
}

// out[e, angle] = sqrt( power[e,angle] * 4pi / (prad[e]*dtheta_rad*dphi_rad) )
__global__ void normalize_kernel(DevInputs in, const double *power,
                                 const double *prad, double *out) {
  const long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  const int n_ang = in.n_theta * in.n_phi;
  const long long total = (long long)in.n_elements * n_ang;
  if (tid >= total)
    return;
  const int e = (int)(tid / n_ang);
  const double denom = (prad[e] * in.dtheta_rad * in.dphi_rad) / (4.0 * M_PI);
  out[tid] = (denom > 0.0) ? sqrt(power[tid] / denom) : 0.0;
}

} // namespace

namespace eep_cuda {

void embedded_element_patterns_cuda(const EepInputs &in,
                                    std::vector<double> &out_ampl) {
  const int n_ang = in.n_theta * in.n_phi;
  const long long total = (long long)in.n_elements * n_ang;
  out_ampl.assign((size_t)total, 0.0);

  double2 *dQ = nullptr;
  double *dg = nullptr, *dth = nullptr, *dph = nullptr, *dpos = nullptr,
         *dpow = nullptr, *dprad = nullptr, *dout = nullptr;

  CU(cudaMalloc(&dQ, sizeof(double2) * (size_t)in.n_elements * in.n_elements));
  CU(cudaMalloc(&dg, sizeof(double) * in.n_theta));
  CU(cudaMalloc(&dth, sizeof(double) * in.n_theta));
  CU(cudaMalloc(&dph, sizeof(double) * in.n_phi));
  CU(cudaMalloc(&dpos, sizeof(double) * 2 * (size_t)in.n_elements));
  CU(cudaMalloc(&dpow, sizeof(double) * (size_t)total));
  CU(cudaMalloc(&dprad, sizeof(double) * in.n_elements));
  CU(cudaMalloc(&dout, sizeof(double) * (size_t)total));

  // std::complex<double> is layout-compatible with double2 {re, im}.
  CU(cudaMemcpy(dQ,
                reinterpret_cast<const double2 *>(in.q_inv),
                sizeof(double2) * (size_t)in.n_elements * in.n_elements,
                cudaMemcpyHostToDevice));
  CU(cudaMemcpy(dg,
                in.g_theta,
                sizeof(double) * in.n_theta,
                cudaMemcpyHostToDevice));
  CU(cudaMemcpy(dth,
                in.theta_axis,
                sizeof(double) * in.n_theta,
                cudaMemcpyHostToDevice));
  CU(cudaMemcpy(dph,
                in.phi_axis,
                sizeof(double) * in.n_phi,
                cudaMemcpyHostToDevice));
  CU(cudaMemcpy(dpos,
                in.element_pos_m,
                sizeof(double) * 2 * (size_t)in.n_elements,
                cudaMemcpyHostToDevice));

  DevInputs d{in.n_elements,
              in.n_horizontal,
              in.n_vertical,
              in.n_theta,
              in.n_phi,
              in.dual_polarized,
              in.k,
              in.dtheta_rad,
              in.dphi_rad,
              dQ,
              dg,
              dth,
              dph,
              dpos};

  const int block = mom_constants::Cuda::kThreadsPerBlock;
  const long long grid = (total + block - 1) / block;
  power_kernel<<<(unsigned)grid, block>>>(d, dpow);
  CU(cudaGetLastError());
  prad_kernel<<<in.n_elements, block, block * sizeof(double)>>>(d, dpow, dprad);
  CU(cudaGetLastError());
  normalize_kernel<<<(unsigned)grid, block>>>(d, dpow, dprad, dout);
  CU(cudaGetLastError());
  CU(cudaDeviceSynchronize());

  CU(cudaMemcpy(out_ampl.data(),
                dout,
                sizeof(double) * (size_t)total,
                cudaMemcpyDeviceToHost));

  cudaFree(dQ);
  cudaFree(dg);
  cudaFree(dth);
  cudaFree(dph);
  cudaFree(dpos);
  cudaFree(dpow);
  cudaFree(dprad);
  cudaFree(dout);
}

} // namespace eep_cuda
