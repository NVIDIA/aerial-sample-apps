// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef AERIALSIM_RINGBUFFER_API__
#define AERIALSIM_RINGBUFFER_API__

#include <cstdint>
#include <cstddef>

#include <string>
#include <vector>
#include <array>
#include <chrono>

namespace aerialsim {
using RingBufferHandle = void *;

/**
 * \defgroup Buffer Thread-safe ring buffer
 *
 * API to manipulate a multi-producer, multi-consumer, fixed-size FIFO
 *
 * @{
 */

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Ring
                                                                      * buffer
                                                                      * information
                                                                      */
#define AERIAL_SOCKET_ID_ANY (-1)
struct RingBufferInfo {
  const char *name; //!< Name of the buffer
  size_t count;     //!< Size of the buffer
};

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Create a
                                                                      * ring
                                                                      * buffer
                                                                      * of given
                                                                      * size
                                                                      *
                                                                      * \param
                                                                      * fronthaul
                                                                      * -
                                                                      * Fronthaul
                                                                      * driver
                                                                      * handle
                                                                      * \param
                                                                      * info -
                                                                      * Ring
                                                                      * buffer
                                                                      * information
                                                                      * \param
                                                                      * ring -
                                                                      * Output
                                                                      * ring
                                                                      * buffer
                                                                      * handle
                                                                      *
                                                                      * \return
                                                                      * \p 0 on
                                                                      * success,
                                                                      * Linux
                                                                      * error
                                                                      * code
                                                                      * otherwise
                                                                      */
int ring_create(RingBufferInfo const *info, RingBufferHandle *ring);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Destroy
                                                                      * a ring
                                                                      * buffer
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * ring
                                                                      * buffer
                                                                      * handle
                                                                      *
                                                                      * \return
                                                                      * \p 0 on
                                                                      * success,
                                                                      * Linux
                                                                      * error
                                                                      * code
                                                                      * otherwise
                                                                      */
int ring_destroy(RingBufferHandle ring);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Enqueue
                                                                      * one
                                                                      * object
                                                                      * on a
                                                                      * ring
                                                                      * buffer
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * Ring
                                                                      * buffer
                                                                      * handle
                                                                      * \param
                                                                      * obj -
                                                                      * Object
                                                                      * to
                                                                      * enqueue
                                                                      *
                                                                      * \return
                                                                      * \p 0 on
                                                                      * success,
                                                                      * Linux
                                                                      * error
                                                                      * code
                                                                      * otherwise
                                                                      */
int ring_enqueue(RingBufferHandle ring, void *obj);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Dequeue
                                                                      * one
                                                                      * object
                                                                      * from a
                                                                      * ring
                                                                      * buffer
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * Ring
                                                                      * buffer
                                                                      * handle
                                                                      * \param
                                                                      * obj -
                                                                      * Pointer
                                                                      * to an
                                                                      * object
                                                                      * that
                                                                      * will be
                                                                      * filled.
                                                                      *
                                                                      * \return
                                                                      * \p 0 on
                                                                      * success,
                                                                      * Linux
                                                                      * error
                                                                      * code
                                                                      * otherwise
                                                                      */
int ring_dequeue(RingBufferHandle ring, void **obj);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Return
                                                                      * the
                                                                      * number
                                                                      * of free
                                                                      * entries
                                                                      * in a
                                                                      * ring
                                                                      * buffer.
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * Ring
                                                                      * buffer
                                                                      * handle
                                                                      *
                                                                      * \return
                                                                      * The
                                                                      * number
                                                                      * of free
                                                                      * entries
                                                                      */
size_t ring_free_count(RingBufferHandle ring);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Test if
                                                                      * a ring
                                                                      * buffer
                                                                      * is full.
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * Ring
                                                                      * buffer
                                                                      * handle
                                                                      *
                                                                      * \return
                                                                      * \p true
                                                                      * if ring
                                                                      * buffer
                                                                      * is full,
                                                                      * \p false
                                                                      * otherwise
                                                                      */
bool ring_full(RingBufferHandle ring);

/******************************************************************/ /**
                                                                      * \brief
                                                                      * Test if
                                                                      * a ring
                                                                      * buffer
                                                                      * is
                                                                      * empty.
                                                                      *
                                                                      * \param
                                                                      * ring -
                                                                      * Ring
                                                                      * buffer
                                                                      * handle
                                                                      *
                                                                      * \return
                                                                      * \p true
                                                                      * if ring
                                                                      * buffer
                                                                      * is
                                                                      * empty,
                                                                      * \p false
                                                                      * otherwise
                                                                      */
bool ring_empty(RingBufferHandle ring);

/** @} */ /* END Thread-safe ring buffer */

} // namespace aerialsim

#endif // ifndef AERIALSIM_RINGBUFFER_API__
