// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Leveled logging, ASIM_MC_LOG_LEVEL=debug|info|error (default info); error to
// stderr, others to stdout. Each MOM_LOG_*() message is buffered and emitted
// as one tagged line on destruction.

#include <cctype>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace mom_log {

enum class Level { Debug = 0, Info = 1, Error = 2 };

inline Level parse_level(const char *text) {
  if (text == nullptr)
    return Level::Info;
  std::string value(text);
  for (char &c : value)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (value == "debug")
    return Level::Debug;
  if (value == "error")
    return Level::Error;
  if (value == "info")
    return Level::Info;
  // Unrecognized value: warn once, fall back to the default.
  std::cerr << "[ERROR] mom_log: unrecognized ASIM_MC_LOG_LEVEL=\"" << text
            << "\"; expected debug|info|error. Using info." << std::endl;
  return Level::Info;
}

// getenv paid once, on first use.
inline Level current_level() {
  static const Level level = parse_level(std::getenv("ASIM_MC_LOG_LEVEL"));
  return level;
}

class Message final {
public:
  Message(Level level, const char *tag)
      : level_(level), tag_(tag), enabled_(level >= current_level()) {}

  Message(const Message &) = delete;
  Message &operator=(const Message &) = delete;

  ~Message() {
    if (!enabled_)
      return;
    std::ostream &sink = (level_ == Level::Error) ? std::cerr : std::cout;
    sink << tag_ << buffer_.str() << std::endl;
  }

  // Values and stream manipulators alike resolve through the ostringstream.
  template <typename T> Message &operator<<(const T &value) {
    if (enabled_)
      buffer_ << value;
    return *this;
  }

private:
  Level level_;
  const char *tag_;
  bool enabled_;
  std::ostringstream buffer_;
};

} // namespace mom_log

#define MOM_LOG_DEBUG() ::mom_log::Message(::mom_log::Level::Debug, "[DEBUG] ")
#define MOM_LOG_INFO() ::mom_log::Message(::mom_log::Level::Info, "[INFO] ")
#define MOM_LOG_ERROR() ::mom_log::Message(::mom_log::Level::Error, "[ERROR] ")
