# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CIR fetch, CFR reconstruction, and tau_min derivation for the RAN engine.

ChannelClient is the live implementation of ChannelProvider.  One call to
fetch() covers the full per-slot cycle: allocate server-side CIR buffers,
trigger channel computation for the requested batch and slot, copy results
locally, reconstruct the frequency-domain channel (CFR) via a DFT sum over
valid CIR taps, derive the minimum path delay per UE link, then release the
buffers.  The math functions (reconstruct_cfr_dft, valid_path_mask,
tau_min_from_paths) are backend-agnostic — CuPy on GPU, NumPy in tests.

Output tensors follow the section-14 layout:
  cfr_tensors: complex64  [num_ues, symbols_per_slot, fft_size, ue_ants, gnb_ants]
  tau_mins:    float32    [num_ues]

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Protocol

import numpy as np

from src.errors import ChannelError, TransportError

try:
    from aodt_client import SlotIndex
except ImportError:  # aodt_client not installed (unit tests)
    SlotIndex = None

if TYPE_CHECKING:
    from aodt_client import CIRAllocation

log = logging.getLogger(__name__)

# Valid-path sentinel: delays >= 1.0 s mark unfilled CIR entries.
VALID_DELAY_SENTINEL_S = 1.0


def get_array_module(prefer_gpu: bool = True) -> object:
    """Return the array module to use for numeric work.

    Returns cupy when it is importable and prefer_gpu is True, otherwise
    falls back to numpy.  All array-producing functions in this module accept
    an xp argument so callers can override the backend for testing.

    Args:
        prefer_gpu: When True, attempt to import cupy before falling back to
            numpy.  Set to False to force numpy (e.g. in unit tests).

    Returns:
        The cupy module if available and requested, otherwise numpy.
    """
    if prefer_gpu:
        try:
            import cupy

            return cupy
        except ImportError:
            pass
    return np


# --------------------------------------------------------------------------
# Engine-facing DTOs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelRequest:
    """Parameters for one CIR fetch cycle, covering a single batch and slot.

    Attributes:
        batch: Batch index within the loaded scenario.
        slot: Slot index within the batch.
        selected_rus: RU indices to compute CIRs for.
        selected_ues: Per-RU list of UE indices; selected_ues[i] corresponds
            to selected_rus[i].
        full_antenna_pair: True for data phases (all antenna pairs); False for
            association phases (single pair).
    """

    batch: int
    slot: int
    selected_rus: List[int]
    selected_ues: List[List[int]]
    full_antenna_pair: bool


@dataclass
class SlotChannel:
    """Reconstructed channel tensors produced by one fetch() call.

    Attributes:
        request: The ChannelRequest that produced this result.
        cfr_tensors: One complex64 array per RU, each shaped
            [num_ues, symbols_per_slot, fft_size, ue_ants, gnb_ants], where
            symbols_per_slot is the scenario's full slot (sim_samples_per_slot)
            (the server always computes every symbol).
        tau_mins: One float32 array per RU, shaped [num_ues], holding the
            minimum valid path delay per UE link reduced across all antenna
            pairs and symbols.  Links without a derived value (no valid
            paths, or association fetches) carry the legacy 1.0 s no-path
            sentinel.
        valid_path_counts: One int32 array per RU, shaped [num_ues], counting
            valid CIR taps per UE across all antenna pairs and symbols.
            Diagnostic only — not consumed by the engine.
    """

    request: ChannelRequest
    cfr_tensors: list
    tau_mins: list
    valid_path_counts: list

    def first_symbol_cfrs(self) -> list:
        """Return per-RU CFR tensors narrowed to the first symbol.

        For consumers that operate on a single symbol (init_cell_association,
        periodic_association, periodic_cqi_update).  The narrowed tensors are
        materialised contiguously: consumers read raw device pointers with a
        [num_ues, 1, fft_size, ue_ants, gnb_ants] stride, and the pointer of
        a sliced view would silently interleave symbols into UE rows.

        Returns:
            One contiguous complex64 array per RU, shaped
            [num_ues, 1, fft_size, ue_ants, gnb_ants].
        """
        out = []
        for tensor in self.cfr_tensors:
            xp = np if isinstance(tensor, np.ndarray) else get_array_module()
            out.append(xp.ascontiguousarray(tensor[:, :1]))
        return out


class ChannelProvider(Protocol):
    """Protocol satisfied by ChannelClient and test stubs.

    Any object that implements fetch() with this signature can be passed to
    RanEngine as its channel provider.
    """

    def fetch(self, req: ChannelRequest) -> SlotChannel: ...


# --------------------------------------------------------------------------
# Reference math (pure functions)
# --------------------------------------------------------------------------


def reconstruct_cfr_dft(gains, delays, fft_size: int, scs_hz: float, xp=np) -> object:
    """Reconstruct a single CFR vector from valid CIR taps via a DFT sum.

    Computes the normalised DFT sum:
        dfn[n] = (n - N/2) * scs_hz
        H[n]   = (1/sqrt(N)) * sum_p gains_p * exp(-j*2*pi * dfn[n] * delays_p)

    Runs entirely on the GPU when the cupy backend is in use (see
    get_array_module) — under LOCAL_IPC transport the input taps are
    zero-copy views of the server's buffers (see _fetch_array).  With the
    numpy backend it runs on the CPU.  Intermediates are
    float64/complex128.

    Args:
        gains: Complex array of shape [P] containing valid path gains.  Must
            already be compacted (sentinel and zero-tap entries removed).
        delays: Float array of shape [P] containing valid path delays in
            seconds.  Must match the shape of gains.
        fft_size: Number of subcarriers (output length N).
        scs_hz: Subcarrier spacing in Hz.
        xp: Array module to use (numpy or cupy).

    Returns:
        Complex64 array of shape [fft_size] containing the reconstructed CFR.

    Raises:
        ChannelError: If gains and delays have different shapes.
    """
    gains = xp.asarray(gains, dtype=xp.complex64)
    delays = xp.asarray(delays, dtype=xp.float32)
    if gains.shape != delays.shape:
        raise ChannelError(
            "gains/delays shape mismatch", gains=gains.shape, delays=delays.shape
        )
    n = xp.arange(fft_size, dtype=xp.float64)
    dfn = (n - fft_size / 2.0) * float(scs_hz)  # [N]
    # [N, P] phase matrix; P << N so this is fine for the reference path.
    phase = xp.exp(-2j * xp.pi * xp.outer(dfn, delays.astype(xp.float64)))
    h = phase @ gains.astype(xp.complex128)
    return (h / xp.sqrt(xp.asarray(float(fft_size)))).astype(xp.complex64)


def valid_path_mask(gains, delays, xp=np) -> object:
    """Return a boolean mask selecting valid CIR paths.

    A path is valid when its delay is strictly below VALID_DELAY_SENTINEL_S
    (unfilled buffer entries are marked with 1.0 s) and its gain is nonzero.

    Args:
        gains: Complex array of any shape containing CIR tap amplitudes.
        delays: Float array of the same shape containing CIR tap delays in
            seconds.
        xp: Array module to use (numpy or cupy).

    Returns:
        Bool array of the same shape as gains and delays.  True where a tap
        is valid.
    """
    gains = xp.asarray(gains)
    delays = xp.asarray(delays)
    return (delays < VALID_DELAY_SENTINEL_S) & (xp.abs(gains) > 0)


def tau_min_from_paths(gains_per_pair, delays_per_pair, xp=np) -> float:
    """Return the minimum valid delay across all antenna pairs for one UE link.

    Reduces over all leading dimensions (symbols, antenna pairs) to find the
    smallest delay among taps that pass valid_path_mask.  Sentinel-marked and
    zero-gain taps are excluded.

    Args:
        gains_per_pair: Complex array of shape [..., P] covering every antenna
            pair of the link.  Any number of leading dimensions is accepted.
        delays_per_pair: Float array of the same shape as gains_per_pair
            containing path delays in seconds.
        xp: Array module to use (numpy or cupy).

    Returns:
        Minimum valid delay in seconds as a Python float.

    Raises:
        ChannelError: If no valid CIR tap exists across the entire link.
            This is treated as invalid input; the caller must not retry.
    """
    mask = valid_path_mask(gains_per_pair, delays_per_pair, xp=xp)
    if not bool(mask.any()):
        raise ChannelError("whole-link no-path: no valid CIR taps for link")
    delays = xp.asarray(delays_per_pair)
    return float(delays[mask].min())


# --------------------------------------------------------------------------
# ChannelClient
# --------------------------------------------------------------------------


class ChannelClient:
    """Live gRPC/IPC implementation of ChannelProvider.

    Thin wrapper around the aodt_client Python binding.  The RPC calls
    (_allocate, _get_cirs, _deallocate) are separated from the local GPU
    work (_reconstruct) so each layer can be tested
    independently.
    """

    def __init__(self, aodt_client, session, settings) -> None:
        """Initialise the client for a single simulation session.

        Args:
            aodt_client: Connected DigitalTwinClient instance from the
                aodt_client Python binding.
            session: SessionInfo populated by RanOrchestrator after a
                successful Start call.  Provides server-authoritative
                scenario metadata and the server GPU UUID.
            settings: RanSettings built from the scenario and the
                server-authoritative scenario status.  Provides antenna
                geometry and RF parameters needed for CFR reconstruction.
        """
        self._aodt_client = aodt_client
        self._session = session
        self._settings = settings
        self._xp = get_array_module()
        self._transport_logged = False

    # -- ChannelProvider -----------------------------------------------------

    def fetch(self, req: ChannelRequest) -> SlotChannel:
        """Run one complete CIR fetch and CFR reconstruction cycle.

        Executes the full per-slot lifecycle in order: allocate server-side
        CIR buffers, trigger CIR computation, reconstruct the CFR and
        tau_min locally, then release the buffers.  Deallocation always runs via the finally
        block even when an earlier step raises.

        Args:
            req: Parameters identifying the batch, slot, RU/UE selection, and
                antenna configuration for this fetch.

        Returns:
            SlotChannel containing per-RU CFR tensors, tau_min arrays, and
            valid path counts for the requested slot.

        Raises:
            TransportError: If CIR allocation or the get_cirs RPC fails.
            ChannelError: If no valid CIR paths exist for a UE link, or the
                requested slot is absent from the server's computed indices.
        """
        self._release_unused_gpu_memory()
        alloc = self._allocate(req)
        try:
            if not self._transport_logged:
                self._log_transport(alloc)
                self._transport_logged = True
            raw = self._get_cirs(alloc, req)
            return self._reconstruct(req, raw)
        finally:
            self._deallocate(alloc)

    # -- local GPU work -------------------------------------------------------

    def _release_unused_gpu_memory(self) -> None:
        """Return freed CuPy blocks of earlier fetches to the GPU."""
        if self._xp.__name__ == "cupy":
            self._xp.get_default_memory_pool().free_all_blocks()

    def _reconstruct(self, req: ChannelRequest, raw: CIRAllocation) -> SlotChannel:
        """Reconstruct CFR tensors and tau_min arrays from raw CIR data.

        For each RU, fetches the values and delays tensors from the filled
        CIRAllocation, reshapes them to separate antenna location and
        polarisation dimensions, computes tau_min per UE link via
        tau_min_from_paths, then runs reconstruct_cfr_dft for every
        (symbol, UE antenna, gNB antenna) combination.

        Args:
            req: The originating ChannelRequest, used for slot/RU indexing
                and antenna dimension sizes.
            raw: Filled CIRAllocation returned by _get_cirs.  Values and
                delays are read via self._aodt_client.to_numpy(raw, slot, ru).

        Returns:
            SlotChannel with per-RU cfr_tensors, tau_mins, and
            valid_path_counts populated.
        """
        xp = self._xp
        s = self._settings
        fft_size: int = s.fft_size
        scs_hz: float = float(s.subcarrier_spacing)
        ue_pol: int = s.ue_panel_nv    # rx_p (polarisations)
        gnb_pol: int = s.gnb_panel_nv
        if req.full_antenna_pair:
            # Full panels: all spatial locations x polarisations.
            ue_loc: int = s.ue_panel_nh
            gnb_loc: int = s.gnb_panel_nh
        else:
            # Association phases compute only the first antenna location on
            # each side; the served buffer collapses to the polarisation pair.
            ue_loc = 1
            gnb_loc = 1
        ue_ants: int = ue_loc * ue_pol
        gnb_ants: int = gnb_loc * gnb_pol

        cfr_tensors = []
        tau_mins = []
        valid_path_counts = []

        for ru_idx in req.selected_rus:
            # Shape from aodt_client:
            #   values: [nu, ns, rx_h, rx_v, rx_p, tx_h, tx_v, tx_p, taps]
            #   delays: [nu, ns, rx_h, rx_v,        tx_h, tx_v,       taps]
            vals = self._fetch_array(raw, req.slot, ru_idx, "values")
            dels = self._fetch_array(raw, req.slot, ru_idx, "delays")

            nu, ns = int(vals.shape[0]), int(vals.shape[1])
            n_paths = int(vals.shape[-1])

            # Flatten antenna dimensions.
            # vals_flat: [nu, ns, ue_ants, gnb_ants, P]
            # dels_flat: [nu, ns, ue_loc,  gnb_loc,  P]
            vals_flat = vals.reshape(nu, ns, ue_ants, gnb_ants, n_paths)
            dels_flat = dels.reshape(nu, ns, ue_loc, gnb_loc, n_paths)

            # Sum |gains| over polarisation axes → [nu, ns, ue_loc, gnb_loc, P]
            # Used for valid_path_mask at the location-antenna level (delays
            # have no polarisation dimension, so we need a matching shape).
            vals_shaped = vals_flat.reshape(
                nu, ns, ue_loc, ue_pol, gnb_loc, gnb_pol, n_paths
            )
            gains_loc = xp.abs(vals_shaped).sum(axis=(3, 5))

            cfr_ru = xp.zeros(
                (nu, ns, fft_size, ue_ants, gnb_ants), dtype=xp.complex64
            )
            # Links without a derived tau keep the 1.0 s sentinel — the
            # same value the legacy taus_min_kernel assigns to no-path links
            # (LARGE_DELAY_S).  The time-advance rotation only ever applies
            # it to a zero CFR.
            tau_min_ru = xp.full(nu, VALID_DELAY_SENTINEL_S, dtype=xp.float32)
            count_ru = xp.zeros(nu, dtype=xp.int32)

            for ue in range(nu):
                vmask = valid_path_mask(gains_loc[ue], dels_flat[ue], xp=xp)
                count_ru[ue] = int(vmask.sum())
                # A link without valid paths is legitimate: candidate links
                # are fetched before scheduling, and an unreachable candidate
                # simply keeps a zero CFR and is never scheduled.
                if count_ru[ue] == 0:
                    log.debug(
                        "no valid CIR taps: batch=%d slot=%d ru=%d ue_row=%d",
                        req.batch, req.slot, ru_idx, ue,
                    )
                elif req.full_antenna_pair:
                    tau_min_ru[ue] = tau_min_from_paths(
                        gains_loc[ue], dels_flat[ue], xp=xp
                    )

                for sym in range(ns):
                    for ua in range(ue_ants):
                        ue_loc_idx = ua // ue_pol
                        for ga in range(gnb_ants):
                            gnb_loc_idx = ga // gnb_pol
                            g = vals_flat[ue, sym, ua, ga, :]
                            d = dels_flat[ue, sym, ue_loc_idx, gnb_loc_idx, :]
                            mask = valid_path_mask(g, d, xp=xp)
                            if bool(mask.any()):
                                cfr_ru[ue, sym, :, ua, ga] = reconstruct_cfr_dft(
                                    g[mask], d[mask], fft_size, scs_hz, xp=xp
                                )

            cfr_tensors.append(cfr_ru)
            tau_mins.append(tau_min_ru)
            valid_path_counts.append(count_ru)

        return SlotChannel(
            request=req,
            cfr_tensors=cfr_tensors,
            tau_mins=tau_mins,
            valid_path_counts=valid_path_counts,
        )

    def _fetch_array(self, alloc: CIRAllocation, slot: int,
                     ru_idx: int, data_type: str) -> object:
        """Fetch one CIR tensor slice as an xp array on the compute device.

        Uses aodt_client.gpu_view — a zero-copy view that cupy wraps via the
        CUDA Array Interface — only when all three hold: the compute backend
        is cupy, the client exposes gpu_view (CUDA-enabled build), and the
        allocation's negotiated transport is LOCAL_IPC (the buffers actually
        live on this GPU).  Everything else — numpy backend (tests), older
        clients, REMOTE transport — goes through to_numpy + asarray.

        The returned array may alias the allocation's buffers; it is only
        read, and only before the allocation is deallocated.

        Args:
            alloc: Filled CIRAllocation.
            slot: Temporal index within the allocation.
            ru_idx: RU index within the allocation.
            data_type: "values" or "delays".

        Returns:
            xp array with the aodt_client per-(slot, RU) shape.
        """
        xp = self._xp
        if (xp is not np
                and hasattr(self._aodt_client, "gpu_view")
                and str(getattr(alloc, "transport_mode", "")) == "LOCAL_IPC"):
            view = self._aodt_client.gpu_view(alloc, slot, ru_idx, data_type)
            return xp.asarray(view)
        return xp.asarray(
            self._aodt_client.to_numpy(alloc, slot, ru_idx, data_type))

    def _log_transport(self, alloc: CIRAllocation) -> None:
        """Log the negotiated transport mode once per session.

        Both modes work: LOCAL_IPC serves the CIR buffers zero-copy on the
        shared GPU; REMOTE pulls them over gRPC (slower, no co-location
        requirement).

        Args:
            alloc: CIRAllocation returned by _allocate.
        """
        log.info("CIR transport mode: %s", alloc.transport_mode)

    # -- aodt_client RPC layer --------------------------------------------------

    def _allocate(self, req: ChannelRequest) -> CIRAllocation:
        """Allocate server-side CIR result buffers for the given request.

        Calls aodt_client.allocate_cirs_memory in broadcast mode so that
        the same RU and UE lists are used for all time steps.  CIR angle
        buffers are not allocated: the CFR reconstruction only consumes
        values and delays.

        Args:
            req: ChannelRequest whose selected_rus, selected_ues, and
                full_antenna_pair fields are forwarded to the allocator.

        Returns:
            CIRAllocation object holding buffer metadata, IPC handles, and
            per-time-step shape information.

        Raises:
            TransportError: If the aodt_client call fails for any reason.
        """
        # UE lists must be ascending: the returned CIR rows follow the request
        # order, and the downstream _ran binding requires sorted UE indices,
        # so sorting here keeps data rows and index lists aligned.
        sorted_ues = [sorted(ues) for ues in req.selected_ues]
        try:
            alloc = self._aodt_client.allocate_cirs_memory(
                list(req.selected_rus),
                sorted_ues,
                write_cir_angles=False,
                is_full_antenna_pair=req.full_antenna_pair,
            )
        except Exception as exc:
            raise TransportError(
                "AllocateCIRResultsMemory failed",
                batch=req.batch, slot=req.slot,
            ) from exc
        return alloc

    def _get_cirs(self, alloc: CIRAllocation,
                  req: ChannelRequest) -> CIRAllocation:
        """Trigger server-side CIR computation and return the filled allocation.

        Calls aodt_client.get_cirs, which blocks until the server writes results
        into the pre-allocated buffers and updates alloc.temporal_indices.
        Aborts immediately with no retry if the requested slot is absent from
        temporal_indices after the call.

        Args:
            alloc: CIRAllocation returned by _allocate into which results will
                be written.
            req: ChannelRequest providing the batch and slot indices.

        Returns:
            The same alloc object, now populated with CIR data readable via
            aodt_client.to_numpy(alloc, slot, ru).

        Raises:
            TransportError: If the aodt_client module is unavailable or the
                get_cirs RPC fails.
            ChannelError: If the requested slot is absent from
                alloc.temporal_indices after the call.
        """
        if SlotIndex is None:
            raise TransportError("aodt_client module not available")
        try:
            self._aodt_client.get_cirs(alloc, req.batch, SlotIndex(req.slot))
        except Exception as exc:
            raise TransportError(
                "get_cirs failed", batch=req.batch, slot=req.slot,
            ) from exc
        if req.slot not in alloc.temporal_indices:
            raise ChannelError(
                "get_cirs: requested slot absent from computed_temporal_indices",
                slot=req.slot,
                computed=list(alloc.temporal_indices),
            )
        return alloc

    def _deallocate(self, alloc: CIRAllocation) -> None:
        """Release server-side CIR buffers for alloc.

        Always called from a finally block so exceptions are suppressed to
        avoid masking an earlier error.  A None alloc (when _allocate never
        completed) is silently ignored.

        Args:
            alloc: CIRAllocation to release, or None.
        """
        if alloc is None:
            return
        try:
            self._aodt_client.deallocate_cirs_memory(alloc)
        except Exception:
            pass  # best-effort; called from finally so must not raise
