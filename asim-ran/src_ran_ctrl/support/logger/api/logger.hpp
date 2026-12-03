// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <functional>
#include <iostream>
#include <sstream>

#ifndef ASIM_EXPORT
#define ASIM_EXPORT __attribute__((visibility("default")))
#endif

enum LOGLEVEL { ERROR = 0, WARNING = 1, INFO = 2, DEBUG = 3, VERBOSE = 4 };

#define LOG(level) asim::logger(level, __func__, __LINE__)

namespace asim {
using log_callback = std::function<void(const LOGLEVEL, const std::string &)>;
struct log_settings {
  bool show_func_line = false;
  bool log_to_stdout = true;
  LOGLEVEL min_log_level = INFO;
  LOGLEVEL min_callback_level = WARNING;
  log_callback callback_func = nullptr;
};

ASIM_EXPORT void register_log_settings(const asim::log_settings &settings);
ASIM_EXPORT void deregister_log_settings();
ASIM_EXPORT std::string log_level_to_string(const LOGLEVEL level);

/**
 * Given a loglevel Enum, return true if the queried log level is enabled, false
 * otherwise. The function returns true if (enabled_enums <= provided_loglevel)
 * holds.
 * @param loglevel of enum LOGLEVEL
 * @return true if provided loglevel is enabled, false otherwise.
 */
[[nodiscard]] ASIM_EXPORT bool is_loglevel_enabled(LOGLEVEL loglevel);

class logger {
public:
  ASIM_EXPORT logger(LOGLEVEL level, const char *file, int line);
  ASIM_EXPORT virtual ~logger() noexcept;

  // rule of 5
  logger(const logger &) = delete;
  logger(logger &&) = delete;
  logger &operator=(const logger) = delete;
  logger &operator=(logger &&) = delete;

  template <typename T> ASIM_EXPORT std::ostream &operator<<(T &rhs);

  template <typename T> ASIM_EXPORT std::ostream &operator<<(const T &rhs);

private:
  LOGLEVEL m_level{};
  std::stringstream ss{};
  const char *m_func{};
  int m_line = 0;
};

template <typename T> std::ostream &logger::operator<<(T &rhs) {
  ss << rhs;
  return ss;
}

template <typename T> std::ostream &logger::operator<<(const T &rhs) {
  ss << rhs;
  return ss;
}

} // namespace asim
