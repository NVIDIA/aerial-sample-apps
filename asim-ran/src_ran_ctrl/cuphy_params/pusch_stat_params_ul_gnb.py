# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from src_ran_ctrl.cuphy_params.asim_cuphy_types import T_CellStatPrm, T_PuschRxStatPrms, T_PuschEqCoefAlgoType, T_PuschRxStatDbgPrms, T_CuPHYTracker, T_PuschChEstAlgoType
from src_ran_ctrl.cuphy_params.chest_filters import ( 
    w_freq_array, w_freq4_array, w_freq_small_array, shift_seq_array,
    unshift_seq_array, shift_seq4_array, unshift_seq4_array
)
from src_ran_ctrl.cuphy_params.cuphy_common import get_pinned_numpy_array, release_pinned_numpy_array


def get_pusch_stat_prms(max_cells: int, cell_ids: int, nRxAnt: int):
    
    cellStatPrm = []
    for i in range(max_cells):
        cellStatPrm.append(T_CellStatPrm(
            phyCellId = cell_ids[i],
            nRxAnt = int(nRxAnt),
            nTxAnt = int(nRxAnt),
            nPrbUlBwp = 273,
            nPrbDlBwp = 273,
            mu = 1))
        
    cuphy_tracker = T_CuPHYTracker(
        memoryFootprint=[]
    )

    puschRxStatPrms = T_PuschRxStatPrms(
        outInfo=[cuphy_tracker],
        cellStatPrms = cellStatPrm,
        enableCfoCorrection = np.uint8(0),
        enableToEstimation = np.uint8(0),
        enablePuschTdi = np.uint8(1),
        enableDftSOfdm = np.uint8(0),  # disable this feature now
        enableTbSizeCheck = np.uint8(1),
        stream_priority = 0,
        ldpcEarlyTermination = np.uint8(0),
        ldpcUseHalf = np.uint8(1),
        ldpcAlgoIndex = np.uint8(0),
        ldpcFlags = np.uint32(2),
        ldpcKernelLaunch = np.uint32(1),
        enableEqIrc = np.uint8(0),
        eqCoeffAlgo = T_PuschEqCoefAlgoType.PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW,
        chEstAlgo = T_PuschChEstAlgoType.PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST,
        ldpcClampValue = np.float32(128),
        enablePerPrgChEst = np.uint8(0),
        enableRssiMeasurement = np.uint8(1),
        enableSinrMeasurement = np.uint8(1),
        nCells = np.uint16(max_cells),
        nMaxCells = np.uint16(max_cells),
        nMaxCellsPerSlot = np.uint16(max_cells),
        nMaxTbs = np.uint32(0),
        # New in cuBB 26-1; sizes the LDPC decode descriptors (the
        # constructor asserts > 0).  32 is pyaerial's own default.
        nMaxTbPerNode = np.uint8(32),
        nMaxCbsPerTb = np.uint32(0),
        nMaxTotCbs = np.uint32(0),
        nMaxRx = np.uint32(16),
        nMaxPrb = np.uint32(273),
        WFreq = get_pinned_numpy_array(w_freq_array),
        WFreq4 = get_pinned_numpy_array(w_freq4_array),
        WFreqSmall = get_pinned_numpy_array(w_freq_small_array),
        ShiftSeq = get_pinned_numpy_array(shift_seq_array),
        UnShiftSeq = get_pinned_numpy_array(unshift_seq_array),
        ShiftSeq4 = get_pinned_numpy_array(shift_seq4_array),
        UnShiftSeq4 = get_pinned_numpy_array(unshift_seq4_array),
        dbg = T_PuschRxStatDbgPrms(
            outFileName = None,
            descrmOn = 1,
            enableApiLogging = 0),
        )
   
    return puschRxStatPrms

def release_pusch_stat_prms(puschRxStatPrms):
    release_pinned_numpy_array(puschRxStatPrms.WFreq)
    release_pinned_numpy_array(puschRxStatPrms.WFreq4)
    release_pinned_numpy_array(puschRxStatPrms.WFreqSmall)
    release_pinned_numpy_array(puschRxStatPrms.ShiftSeq)
    release_pinned_numpy_array(puschRxStatPrms.UnShiftSeq)
    release_pinned_numpy_array(puschRxStatPrms.ShiftSeq4)
    release_pinned_numpy_array(puschRxStatPrms.UnShiftSeq4)