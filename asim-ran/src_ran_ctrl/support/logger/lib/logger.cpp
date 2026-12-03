// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "logger.hpp"

namespace {
asim::log_settings _settings{};
int count{};
} // namespace

namespace asim {
bool is_loglevel_enabled(const LOGLEVEL loglevel) {
  return loglevel <= _settings.min_log_level;
}

void register_log_settings(const asim::log_settings &settings) {
  _settings = settings;
}

void deregister_log_settings() { _settings = {}; }

std::string log_level_to_string(const LOGLEVEL level) {
  switch (level) {
  case DEBUG:
    return "[DEBUG]";
  case INFO:
    return "[INFO]";
  case VERBOSE:
    return "[VERBOSE]";
  case WARNING:
    return "[WARN]";
  case ERROR:
    return "[ERROR]";
  default:
    return "[UNKNOWN]";
  }
}
logger::logger(LOGLEVEL level, const char *func, int line)
    : m_level(level), m_func(func), m_line(line) {}

logger::~logger() noexcept {
  try {
    if (m_level > _settings.min_log_level) {
      return;
    }

    const auto log_header = log_level_to_string(m_level);

    std::stringstream body;
    if (_settings.show_func_line) {
      body << log_header << "\t" << m_func << ":" << m_line << "\t" << ss.str();
    } else {
      body << log_header << " " << ss.str();
    }

    if (_settings.log_to_stdout) {
      std::cout << body.str() << "\n" << std::flush;
    }

    if (_settings.callback_func && m_level <= _settings.min_callback_level) {
      _settings.callback_func(m_level, ss.str());
    }

  } catch (...) {
  }
}

} // namespace asim
