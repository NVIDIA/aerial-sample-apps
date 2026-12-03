# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from enum import Enum
from typing import List, NamedTuple, NewType

import numpy

class T_CUDADataType(Enum):
    """Provides CudaDataType_t.

    """

    CUDA_R_16F  =  2, 'real as a half'
    CUDA_C_16F  =  6, 'complex as a pair of half numbers'
    CUDA_R_16BF = 14, 'real as a nv_bfloat16'
    CUDA_C_16BF = 15, 'complex as a pair of nv_bfloat16 numbers'
    CUDA_R_32F  =  0, 'real as a float'
    CUDA_C_32F  =  4, 'complex as a pair of float numbers'
    CUDA_R_64F  =  1, 'real as a double'
    CUDA_C_64F  =  5, 'complex as a pair of double numbers'
    CUDA_R_4I   = 16, 'real as a signed 4-bit int'
    CUDA_C_4I   = 17, 'complex as a pair of signed 4-bit int numbers'
    CUDA_R_4U   = 18, 'real as a unsigned 4-bit int'
    CUDA_C_4U   = 19, 'complex as a pair of unsigned 4-bit int numbers'
    CUDA_R_8I   =  3, 'real as a signed 8-bit int'
    CUDA_C_8I   =  7, 'complex as a pair of signed 8-bit int numbers'
    CUDA_R_8U   =  8, 'real as a unsigned 8-bit int'
    CUDA_C_8U   =  9, 'complex as a pair of unsigned 8-bit int numbers'
    CUDA_R_16I  = 20, 'real as a signed 16-bit int'
    CUDA_C_16I  = 21, 'complex as a pair of signed 16-bit int numbers'
    CUDA_R_16U  = 22, 'real as a unsigned 16-bit int'
    CUDA_C_16U  = 23, 'complex as a pair of unsigned 16-bit int numbers'
    CUDA_R_32I  = 10, 'real as a signed 32-bit int'
    CUDA_C_32I  = 11, 'complex as a pair of signed 32-bit int numbers'
    CUDA_R_32U  = 12, 'real as a unsigned 32-bit int'
    CUDA_C_32U  = 13, 'complex as a pair of unsigned 32-bit int numbers'
    CUDA_R_64I  = 24, 'real as a signed 64-bit int'
    CUDA_C_64I  = 25, 'complex as a pair of signed 64-bit int numbers'
    CUDA_R_64U  = 26, 'real as a unsigned 64-bit int'
    CUDA_C_64U  = 27, 'complex as a pair of unsigned 64-bit int numbers'


class T_CuPHYDataType(Enum):
    """Provides T_CuPHYDataType."""
    CUPHY_VOID  = -1,                        'uninitialized type'
    CUPHY_BIT   = 20,                        '1-bit value'
    CUPHY_R_8I  = T_CUDADataType.CUDA_R_8I,  '8-bit signed integer real values'
    CUPHY_C_8I  = T_CUDADataType.CUDA_C_8I,  '8-bit signed integer complex values'
    CUPHY_R_8U  = T_CUDADataType.CUDA_R_8U,  '8-bit unsigned integer real values'
    CUPHY_C_8U  = T_CUDADataType.CUDA_C_8U,  '8-bit unsigned integer complex values'
    CUPHY_R_16I = 21,                        '16-bit signed integer real values'
    CUPHY_C_16I = 22,                        '16-bit signed integer complex values'
    CUPHY_R_16U = 23,                        '16-bit unsigned integer real values'
    CUPHY_C_16U = 24,                        '16-bit unsigned integer complex values'
    CUPHY_R_32I = T_CUDADataType.CUDA_R_32I, '32-bit signed integer real values'
    CUPHY_C_32I = T_CUDADataType.CUDA_C_32I, '32-bit signed integer complex values'
    CUPHY_R_32U = T_CUDADataType.CUDA_R_32U, '32-bit unsigned integer real values'
    CUPHY_C_32U = T_CUDADataType.CUDA_C_32U, '32-bit unsigned integer complex values'
    CUPHY_R_16F = T_CUDADataType.CUDA_R_16F, 'half precision (16-bit) real values'
    CUPHY_C_16F = T_CUDADataType.CUDA_C_16F, 'half precision (16-bit) complex values'
    CUPHY_R_32F = T_CUDADataType.CUDA_R_32F, 'single precision (32-bit) real values'
    CUPHY_C_32F = T_CUDADataType.CUDA_C_32F, 'single precision (32-bit) complex values'
    CUPHY_R_64F = T_CUDADataType.CUDA_R_64F, 'single precision (64-bit) real values'
    CUPHY_C_64F = T_CUDADataType.CUDA_C_64F, 'double precision (64-bit) complex values'

class T_CuPHYTracker(NamedTuple):
    """Implements cuPHY Tracker type.

    Args:
        memoryFootprint List[numpy_uint64]: A single element list with a pointer to a cuphyMemoryFootprint object
    """
    memoryFootprint : List[numpy.uint64]

class T_CuPHYTensor(NamedTuple):
    """Implements cuPHY Tensor.

    Args:
        dimensions (List[int]): Logical dimensions of the tensor.
        strides (List[int]): Physical stride dimensions of the tensor.
        dataType (T_CuPHYDataType): Defines the type of each element.
        pAddr (numpy.uint64): Raw pointer to the tensor buffer.
    """
    dimensions : List[int]
    strides : List[int]
    dataType : T_CuPHYDataType
    pAddr : numpy.uint64

class T_PuschEqCoefAlgoType(Enum):
    """Provides equalizer algorithm enumeration"""

    PUSCH_EQ_ALGO_TYPE_RZF             = 0, 'rZf'
    PUSCH_EQ_ALGO_TYPE_NOISE_DIAG_MMSE = 1, 'noiseDiagMmse'
    PUSCH_EQ_ALGO_TYPE_MMSE_IRC        = 2, 'mmseIrc'
    PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_RBLW = 3, 'mmseIrcShrinkRblw'
    PUSCH_EQ_ALGO_TYPE_MMSE_IRC_SHRINK_OAS  = 4, 'mmseIrcShrinkOas'

class T_PuschChEstAlgoType(Enum):
    """Provides channel estimation algorithm enumeration"""

    PUSCH_CH_EST_ALGO_TYPE_LEGACY_MMSE = 0, 'MMSE'
    PUSCH_CH_EST_ALGO_TYPE_MULTISTAGE_MMSE_WITH_DELAY_EST = 1, 'MMSE with delay estimation'
    PUSCH_CH_EST_ALGO_TYPE_RKHS = 2, 'RKHS'

class T_PuschRxStatDbgPrms(NamedTuple):
    """Implements cuPHY PUSCH Rx Static Debug Parameters.

    Args:
        outFileName (str): Output file capturing pipeline intermediate states. No capture if None.
        descrmOn (numpy.uint8) : Descrambling enable/disable.
        enableApiLogging numpy.uint8: Control the API logging of PUSCH static parameters.
    """
    outFileName : str
    descrmOn : numpy.uint8
    enableApiLogging : numpy.uint8

class T_CellStatPrm(NamedTuple):
    """Implements cuPHY Cell Static Parameters common to all channels.

    Args:
        phyCellId (numpy.uint16): Physical cell ID.
        nRxAnt (numpy.uint16): Number of receiving antennas.
        nTxAnt (numpy.uint16): Number of transmitting antennas.
        nPrbUlBwp (numpy.uint16): Number of PRBs (Physical Resource Blocks) allocated in
            UL BWP (bandwidth part).
        nPrbDlBwp (numpy.uint16): Number of PRBs allocated in DL BWP.
        mu (numpy.uint8): Numerology [0, 3].
    """
    phyCellId : numpy.uint16
    nRxAnt : numpy.uint16
    nTxAnt : numpy.uint16
    nPrbUlBwp : numpy.uint16
    nPrbDlBwp : numpy.uint16
    mu : numpy.uint8

class T_PuschRxStatPrms(NamedTuple):
    """Implements cuPHY PUSCH Rx Cell Static Parameters.

    Args:
        WFreq (numpy.ndarray): Channel estimation filter for wide bandwidth.
        WFreq4 (numpy.ndarray): Channel estimation filter for medium bandwidth.
        WFreqSmall (numpy.ndarray): Channel estimation filter for small bandwidth.
        ShiftSeq (numpy.ndarray): Channel estimation shift sequence for nominal bandwidth.
        UnShiftSeq (numpy.ndarray): Channel estimation unshift sequence for nominal bandwidth.
        ShiftSeq4 (numpy.ndarray): Channel estimation shift sequence for medium bandwidth.
        UnShiftSeq4 (numpy.ndarray): Channel estimation unshift sequence for medium bandwidth.
        enableCfoCorrection (numpy.uint8): Carrier frequency offset estimation/correction flag.
            0 - Disable.
            1 - Enable.
        enablePuschTdi (numpy.uint8): Time domain interpolation flag.
            0 - Disable.
            1 - Enable.
        enableDftSOfdm (numpy.uint8): Global DFT-s-OFDM enabling flag.
            0 - Disable.
            1 - Enable.
        enableTbSizeCheck (numpy.uint8): Global PUSCH tbSizeCheck enabling flag.
            0 - Disable.
            1 - Enable.
        stream_priority (int): CUDA stream priority for internal PUSCH streams-pool.
            Should match the priority of CUDA stream passed in `cuphyCreatePuschRx()`.
        ldpcEarlyTermination (numpy.uint8): LDPC decoder early termination flag.
            0 - Run `ldpcnInterations` always.
            1 - Terminate early on passing CRC.
        ldpcUseHalf (numpy.uint8): LDPC use FP16 flag.
            0 - Use FP32 LLRs.
            1 - Use FP16 LLRs.
        ldpcAlgoIndex (numpy.uint8): LDPC Decoder algorithm index. See cuPHY documentation for
            a list of algorithms.
        ldpcFlags (numpy.uint8): LDPC decoder configuration flags. See cuPHY documentation for
            flags.
        ldpcKernelLaunch (numpy.uint32): LDPC launch configuration flag. See cuPHY documentation
            for kernel launch.
        enableEqIrc (numpy.uint8): Flag for MMSE-IRC equalizer.
            0 - Disabled.
            1 - Enabled.
        eqCoeffAlgo (T_PuschEqCoefAlgoType): PUSCH equalizer algorithm.
            0, rZf
            1, noiseDiagMmse
            2, mmseIrc
        chEstAlgo (T_PuschChEstAlgoType): PUSCH channel estimation algorithm.
            0, MMSE
            1, MMSE with delay spread
            2, RKHS
        ldpcClampValue (float): LDPC clamp value.
        enablePerPrgChEst (numpy.uint8): Flag for per PRBG channel estimation.
            0 - Disabled.
            1 - Enabled.
        enableRssiMeasurement (numpy.uint8): Flag for RSSI measurement.
            0 - Disabled.
            1 - Enabled.
        enableSinrMeasurement (numpy.uint8): Flag for SINR measurement.
            0 - Disabled.
            1 - Enabled.
        nCells (numpy.uint16): Number of active cells.
        nMaxCells (numpy.uint16): Total # of cell configurations supported by the pipeline during
            its lifetime. Maximum # of cells scheduled in a slot. Out of `nMaxCells`, the
            `nMaxCellsPerSlot` most resource hungry cells are used for resource provisioning
            purposes.
        nMaxCellsPerSlot (numpy.uint16): Must be <= `nMaxCells`.
        cellStatPrms (List[T_CellStatPrm]): Static cell parameters common to all channels.
        nMaxTbs (numpy.uint32): Maximum number of transport blocks that will be supported by
            PuschRx object.
        nMaxTbPerNode (numpy.uint8): Maximum number of transport blocks per node. Sizes the
            LDPC decode descriptors and must be > 0.
        nMaxCbsPerTb (numpy.uint32) : Maximum number of code blocks per transport block that
            will be supported by PuschRx object.
        nMaxTotCbs (numpy.uint32): Total number of code blocks (sum of # code blocks across all
            transport blocks) that will be supported by PuschRx object.
        nMaxRx (numpy.uint32): Maximum number of Rx antennas that will be supported by PuschRx
            object.
        nMaxPrb (numpy.uint32): Maximum number of PRBs that will be supported by PuschRx object.
        dbg (T_PuschRxStatDbgPrms): Debug parameters.
        outInfo (List[T_cuPHYTracker]): pointer to cuPHY tracker
    """
    WFreq : numpy.ndarray
    WFreq4 : numpy.ndarray
    WFreqSmall : numpy.ndarray
    ShiftSeq : numpy.ndarray
    UnShiftSeq : numpy.ndarray
    ShiftSeq4 : numpy.ndarray
    UnShiftSeq4 : numpy.ndarray
    enableCfoCorrection : numpy.uint8
    enableToEstimation : numpy.uint8
    enablePuschTdi : numpy.uint8
    enableDftSOfdm : numpy.uint8
    enableTbSizeCheck: numpy.uint8
    stream_priority : int
    ldpcEarlyTermination : numpy.uint8
    ldpcUseHalf : numpy.uint8
    ldpcAlgoIndex : numpy.uint8
    ldpcFlags : numpy.uint8
    ldpcKernelLaunch : numpy.uint32
    enableEqIrc : numpy.uint8
    eqCoeffAlgo : T_PuschEqCoefAlgoType
    chEstAlgo : T_PuschChEstAlgoType
    ldpcClampValue : float
    enablePerPrgChEst : numpy.uint8
    enableRssiMeasurement : numpy.uint8
    enableSinrMeasurement : numpy.uint8
    nCells : numpy.uint16
    nMaxCells : numpy.uint16
    nMaxCellsPerSlot : numpy.uint16
    cellStatPrms : List[T_CellStatPrm]
    nMaxTbs : numpy.uint32
    nMaxTbPerNode : numpy.uint8
    nMaxCbsPerTb : numpy.uint32
    nMaxTotCbs : numpy.uint32
    nMaxRx : numpy.uint32
    nMaxPrb : numpy.uint32
    dbg : T_PuschRxStatDbgPrms
    outInfo : List[T_CuPHYTracker]
