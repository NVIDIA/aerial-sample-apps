# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as C
import numpy as np
from cuda import cudart

def checkCudaErrors(result):
    if result[0].value:
        raise RuntimeError(f"CUDA error code={result[0].value}")
    if len(result) == 1:
        return None
    elif len(result) == 2:
        return result[1]
    else:
        return result[1:]

def get_pinned_numpy_array(array):

    data_pointer = checkCudaErrors(cudart.cudaMallocHost(array.size * array.itemsize))
    if array.dtype == 'int':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_int))
    elif array.dtype == 'uint8':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_uint8))
    elif array.dtype == 'uint16':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_uint16))
    elif array.dtype == 'uint32':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_uint32))
    elif array.dtype == 'uint16':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_uint16))
    elif array.dtype == 'float':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_float))
    elif array.dtype == 'float32':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_float))
    elif array.dtype == 'complex64':
        data_pointer = C.cast(data_pointer,C.POINTER(C.c_float))
    else:
        print(f'Type {array.dtype} not supported')

    if array.dtype != 'complex64':
        new_array = np.ctypeslib.as_array(data_pointer,shape=array.shape)
    else:
        new_array = np.ctypeslib.as_array(data_pointer, shape=(*array.shape, 2)).view('complex64').reshape(array.shape)
        

    new_array[:] = array[:]

    # del new_array somewhere

    return new_array

def release_pinned_numpy_array(array):
    checkCudaErrors(cudart.cudaFreeHost(array.ctypes.data))
