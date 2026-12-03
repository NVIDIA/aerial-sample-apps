# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ChannelClient fetch-cycle and reconstruction tests against a stub client.

The stub mimics the aodt_client CIR surface (allocate_cirs_memory, get_cirs,
to_numpy, deallocate_cirs_memory, transport_mode) and serves synthetic CIR
buffers in the documented layout:
    values: [rx][sample][rx_h][rx_v][rx_p][tx_h][tx_v][tx_p][tap]  complex64
    delays: [rx][sample][rx_h][rx_v][tx_h][tx_v][tap]              float32
"""

import types
from pathlib import Path

import numpy as np
import pytest

import src.channel_client as channel_client_mod
from src.channel_client import (
    VALID_DELAY_SENTINEL_S,
    ChannelClient,
    ChannelRequest,
    reconstruct_cfr_dft,
)
from src.config.scenario_yaml import build_ran_settings
from src.errors import ChannelError, TransportError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

FFT = 4096
SCS = 30_000.0
TAPS = 3


def _settings(scenario_yaml):
    return build_ran_settings(scenario_yaml)


class _FakeSlotIndex:
    def __init__(self, value: int) -> None:
        self.value = value


class StubAllocation:
    def __init__(self) -> None:
        self.transport_mode = "LOCAL_IPC"
        self.temporal_indices: list[int] = []


class StubCirClient:
    """aodt_client CIR surface serving one synthetic (values, delays) pair."""

    has_gpu = True

    def __init__(self, values: np.ndarray, delays: np.ndarray,
                 computed_slot: int | None = None) -> None:
        self._values = values
        self._delays = delays
        self._computed_slot = computed_slot  # None => echo the request
        self.allocate_calls: list = []
        self.deallocated: list = []

    def allocate_cirs_memory(self, ru_indices, ue_indices_per_ru, *,
                             write_cir_angles, is_full_antenna_pair=False):
        self.allocate_calls.append((ru_indices, ue_indices_per_ru,
                                    is_full_antenna_pair))
        return StubAllocation()

    def get_cirs(self, alloc, batch_index, temporal_index):
        slot = (temporal_index.value if self._computed_slot is None
                else self._computed_slot)
        alloc.temporal_indices = [slot]

    def to_numpy(self, alloc, temporal_idx, ru_idx, data_type="values"):
        return self._values if data_type == "values" else self._delays

    def deallocate_cirs_memory(self, alloc):
        self.deallocated.append(alloc)


@pytest.fixture(autouse=True)
def fake_slot_index(monkeypatch):
    """_get_cirs uses the module-level SlotIndex; install the fake."""
    monkeypatch.setattr(channel_client_mod, "SlotIndex", _FakeSlotIndex)


def _synthetic_cir(nu=1, ns=1, tap_delay=25e-9, tap_gain=1.0 + 0j):
    """One valid tap on the first antenna pair; everything else invalid.

    Panel dims from the basic example: UE 1x2 dual-pol (2 loc x 2 pol),
    gNB 2x1 dual-pol (2 loc x 2 pol) -> 4x4 antenna pairs.
    """
    values = np.zeros((nu, ns, 1, 2, 2, 2, 1, 2, TAPS), dtype=np.complex64)
    delays = np.full((nu, ns, 1, 2, 2, 1, TAPS), VALID_DELAY_SENTINEL_S,
                     dtype=np.float32)
    # First UE, first symbol, first location/pol pair on both sides, tap 0.
    values[:, :, 0, 0, 0, 0, 0, 0, 0] = tap_gain
    delays[:, :, 0, 0, 0, 0, 0] = tap_delay
    return values, delays


def _request(slot=0, full=True):
    return ChannelRequest(batch=0, slot=slot, selected_rus=[0],
                          selected_ues=[[0]], full_antenna_pair=full)


def _client(stub, scenario_yaml):
    session = types.SimpleNamespace(server_gpu_uuid=None)
    client = ChannelClient(stub, session, _settings(scenario_yaml))
    client._xp = np  # force the numpy backend in tests
    return client


def test_fetch_reconstructs_expected_cfr_and_tau(scenario_yaml):
    values, delays = _synthetic_cir()
    stub = StubCirClient(values, delays)
    chan = _client(stub, scenario_yaml).fetch(_request())

    assert len(chan.cfr_tensors) == 1
    cfr = chan.cfr_tensors[0]
    assert cfr.shape == (1, 1, FFT, 4, 4)
    assert cfr.dtype == np.complex64

    # The one valid tap lands on antenna pair (ua=0, ga=0) and must match
    # the reference DFT exactly; every other pair stays zero.
    expected = reconstruct_cfr_dft(
        np.array([1.0 + 0j]), np.array([25e-9]), FFT, SCS)
    np.testing.assert_allclose(cfr[0, 0, :, 0, 0], expected, rtol=1e-6)
    others = np.delete(cfr[0, 0].reshape(FFT, 16), 0, axis=1)
    assert np.abs(others).max() == 0

    assert chan.tau_mins[0][0] == pytest.approx(25e-9)
    assert chan.valid_path_counts[0][0] == 1


def test_fetch_deallocates_even_on_failure(scenario_yaml):
    values, delays = _synthetic_cir()
    stub = StubCirClient(values, delays, computed_slot=99)  # wrong slot
    client = _client(stub, scenario_yaml)
    with pytest.raises(ChannelError, match="absent from computed"):
        client.fetch(_request(slot=0))
    assert len(stub.deallocated) == 1  # finally path ran


def test_fetch_sorts_ue_lists_for_allocation(scenario_yaml):
    values, delays = _synthetic_cir(nu=3)
    delays[:] = 1e-7  # all valid so reconstruction succeeds
    values[:] = 1.0
    stub = StubCirClient(values, delays)
    req = ChannelRequest(batch=0, slot=0, selected_rus=[0],
                         selected_ues=[[2, 0, 1]], full_antenna_pair=True)
    _client(stub, scenario_yaml).fetch(req)
    _, ue_lists, _ = stub.allocate_calls[0]
    assert ue_lists == [[0, 1, 2]]


def test_no_path_link_yields_zero_cfr_and_sentinel_tau(scenario_yaml):
    # A candidate link without valid paths is not an error: zero CFR,
    # the legacy 1.0 s no-path sentinel for tau, zero valid-path count.
    values = np.zeros((1, 1, 1, 2, 2, 2, 1, 2, TAPS), dtype=np.complex64)
    delays = np.full((1, 1, 1, 2, 2, 1, TAPS), VALID_DELAY_SENTINEL_S,
                     dtype=np.float32)
    stub = StubCirClient(values, delays)
    chan = _client(stub, scenario_yaml).fetch(_request())
    assert np.abs(chan.cfr_tensors[0]).max() == 0
    assert chan.tau_mins[0][0] == VALID_DELAY_SENTINEL_S
    assert chan.valid_path_counts[0][0] == 0


def test_remote_transport_accepted(scenario_yaml):
    # REMOTE works too: to_numpy pulls the buffers over gRPC.
    values, delays = _synthetic_cir()
    stub = StubCirClient(values, delays)

    class RemoteAlloc(StubAllocation):
        def __init__(self):
            super().__init__()
            self.transport_mode = "REMOTE"

    stub.allocate_cirs_memory = lambda *a, **kw: RemoteAlloc()
    chan = _client(stub, scenario_yaml).fetch(_request())
    assert chan.valid_path_counts[0][0] == 1


def test_allocation_failure_wrapped(scenario_yaml):
    values, delays = _synthetic_cir()
    stub = StubCirClient(values, delays)

    def boom(*a):
        raise RuntimeError("server refused")

    stub.allocate_cirs_memory = boom
    with pytest.raises(TransportError, match="AllocateCIRResultsMemory"):
        _client(stub, scenario_yaml).fetch(_request())


def test_first_symbol_cfrs_narrows_served_slot(scenario_yaml):
    """Association consumers take a contiguous first-symbol copy."""
    # Association serving collapses to the first location pair: pol dims only.
    nu, ns = 2, 14
    values = np.zeros((nu, ns, 1, 1, 2, 1, 1, 2, TAPS), dtype=np.complex64)
    delays = np.full((nu, ns, 1, 1, 1, 1, TAPS), VALID_DELAY_SENTINEL_S,
                     dtype=np.float32)
    values[:, :, 0, 0, 0, 0, 0, 0, 0] = 1.0
    delays[:, :, 0, 0, 0, 0, 0] = 25e-9
    stub = StubCirClient(values, delays)
    client = _client(stub, scenario_yaml)

    chan = client.fetch(_request(full=False))
    # Reconstruction covers the full served slot...
    assert chan.cfr_tensors[0].shape[:2] == (2, 14)
    # ...and single-symbol consumers narrow via the contiguous helper.
    narrowed = chan.first_symbol_cfrs()
    assert narrowed[0].shape[:2] == (2, 1)
    assert narrowed[0].flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(narrowed[0][:, 0], chan.cfr_tensors[0][:, 0])

