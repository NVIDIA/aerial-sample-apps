# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CFR reconstruction + tau_min reference tests (NumPy backend)."""

import numpy as np
import pytest

from src.channel_client import (
    VALID_DELAY_SENTINEL_S,
    reconstruct_cfr_dft,
    tau_min_from_paths,
    valid_path_mask,
)
from src.errors import ChannelError

N = 4096
SCS = 30_000.0


def test_single_tap_quarter_cycle_phase():
    # Pick a bin exactly 334 subcarriers above center: dfn = 10.02 MHz.
    # Choose tau so that dfn * tau = 0.25 -> phase = -pi/2 -> H = -j/sqrt(N).
    n0 = N // 2 + 334
    dfn = 334 * SCS
    tau = 0.25 / dfn
    h = reconstruct_cfr_dft(np.array([1.0 + 0j]), np.array([tau]), N, SCS)
    expected = -1j / np.sqrt(N)
    assert h.dtype == np.complex64
    np.testing.assert_allclose(h[n0], expected, rtol=1e-5)
    # Center bin: dfn = 0, no phase rotation.
    np.testing.assert_allclose(h[N // 2], 1.0 / np.sqrt(N), rtol=1e-5)


def test_zero_delay_tap_is_flat():
    h = reconstruct_cfr_dft(np.array([2.0 + 0j]), np.array([0.0]), N, SCS)
    np.testing.assert_allclose(h, np.full(N, 2.0 / np.sqrt(N)), rtol=1e-5)


def test_matches_bruteforce_sum():
    rng = np.random.default_rng(7)
    p = 12
    gains = (rng.standard_normal(p) + 1j * rng.standard_normal(p)).astype(
        np.complex64)
    delays = rng.uniform(0, 2e-6, p).astype(np.float32)  # non-uniform
    h = reconstruct_cfr_dft(gains, delays, N, SCS)

    n = np.arange(N)
    dfn = (n - N / 2) * SCS
    brute = np.zeros(N, dtype=np.complex128)
    for g, tau in zip(gains, delays):
        brute += g * np.exp(-2j * np.pi * dfn * float(tau))
    brute /= np.sqrt(N)
    np.testing.assert_allclose(h, brute.astype(np.complex64), rtol=1e-4)


def test_gains_delays_shape_mismatch_rejected():
    with pytest.raises(ChannelError, match="shape mismatch"):
        reconstruct_cfr_dft(np.ones(3, complex), np.zeros(2), N, SCS)


# ------------------------------------------------------------------ tau_min


def test_valid_path_mask_rules():
    gains = np.array([1 + 0j, 0 + 0j, 1 + 0j, 1 + 0j])
    delays = np.array([1e-7, 2e-7, VALID_DELAY_SENTINEL_S, 3e-7])
    # index 1: zero tap; index 2: sentinel delay -> both invalid
    np.testing.assert_array_equal(
        valid_path_mask(gains, delays), [True, False, False, True])


def test_tau_min_reduces_across_antenna_pairs():
    # Two antenna pairs of one link, each [P] paths.
    gains = np.array([[1 + 0j, 1 + 0j], [1 + 0j, 0 + 0j]])
    delays = np.array([[5e-7, 3e-7], [2e-7, 1e-7]])  # 1e-7 is a zero tap
    # Valid delays: {5e-7, 3e-7, 2e-7} -> min 2e-7 (across both pairs)
    assert tau_min_from_paths(gains, delays) == pytest.approx(2e-7)


def test_whole_link_no_path_aborts():
    gains = np.zeros((2, 3), dtype=complex)  # all zero taps
    delays = np.full((2, 3), VALID_DELAY_SENTINEL_S)
    with pytest.raises(ChannelError, match="whole-link no-path"):
        tau_min_from_paths(gains, delays)
