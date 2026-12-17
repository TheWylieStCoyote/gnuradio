/* -*- c++ -*- */
/*
 * Copyright 2026 Wylie Standage-Beier
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <gnuradio/exceptions.h>

namespace gr {

// The constructors and destructors are defined here, out of line, so that the
// vtable and the typeinfo of each class are emitted once, in the runtime
// library, and are the same objects for every module that throws or catches
// these types.

invalid_port::invalid_port(const std::string& msg) : std::invalid_argument(msg) {}
invalid_port::~invalid_port() = default;

itemsize_mismatch::itemsize_mismatch(const std::string& msg) : std::invalid_argument(msg)
{
}
itemsize_mismatch::~itemsize_mismatch() = default;

already_connected::already_connected(const std::string& msg) : std::invalid_argument(msg)
{
}
already_connected::~already_connected() = default;

not_connected::not_connected(const std::string& msg) : std::invalid_argument(msg) {}
not_connected::~not_connected() = default;

flowgraph_invalid::flowgraph_invalid(const std::string& msg) : std::runtime_error(msg) {}
flowgraph_invalid::~flowgraph_invalid() = default;

top_block_state_error::top_block_state_error(const std::string& msg)
    : std::runtime_error(msg)
{
}
top_block_state_error::~top_block_state_error() = default;

} /* namespace gr */
