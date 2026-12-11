/* -*- c++ -*- */
/*
 * Copyright 2026 Wylie Standage-Beier
 *
 * This file is part of GNU Radio
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 */

#ifndef INCLUDED_GR_RUNTIME_EXCEPTIONS_H
#define INCLUDED_GR_RUNTIME_EXCEPTIONS_H

#include <gnuradio/api.h>
#include <stdexcept>
#include <string>

namespace gr {

/*
 * Exception classes for errors in building and running a flow graph.
 *
 * Each class derives from the standard exception type that was thrown for
 * the same condition before the class existed, and carries the same message.
 * Code that catches std::invalid_argument, std::runtime_error or
 * std::exception therefore keeps working unchanged; code that wants to react
 * to one particular condition can catch the more specific type.
 */

/*!
 * \brief Thrown when a connection or disconnection names a port that does not
 * exist: a negative stream port number, a stream port number beyond what the
 * block's io_signature allows, or an unknown message port.
 * \ingroup internal
 *
 * Derives from std::invalid_argument, which was thrown for this condition
 * before this class was introduced.
 */
class GR_RUNTIME_API invalid_port : public std::invalid_argument
{
public:
    explicit invalid_port(const std::string& msg);
    ~invalid_port() override;
};

/*!
 * \brief Thrown when a stream connection is requested between two ports whose
 * item sizes differ.
 * \ingroup internal
 *
 * Derives from std::invalid_argument, which was thrown for this condition
 * before this class was introduced.
 */
class GR_RUNTIME_API itemsize_mismatch : public std::invalid_argument
{
public:
    explicit itemsize_mismatch(const std::string& msg);
    ~itemsize_mismatch() override;
};

/*!
 * \brief Thrown when a stream connection cannot be made because it already
 * exists or its destination is taken: the input port is already fed by
 * another edge, the port of a hierarchical block is already wired internally,
 * or a block was already added to the hierarchical block on its own.
 * \ingroup internal
 *
 * Derives from std::invalid_argument, which was thrown for this condition
 * before this class was introduced. Connecting a message edge twice is not
 * reported with this class; it throws a plain std::runtime_error as before.
 */
class GR_RUNTIME_API already_connected : public std::invalid_argument
{
public:
    explicit already_connected(const std::string& msg);
    ~already_connected() override;
};

/*!
 * \brief Thrown when a stream disconnection names an edge or a block that is
 * not connected.
 * \ingroup internal
 *
 * Derives from std::invalid_argument, which was thrown for this condition
 * before this class was introduced. Disconnecting a message edge that does
 * not exist is not reported with this class; it throws a plain
 * std::runtime_error as before.
 */
class GR_RUNTIME_API not_connected : public std::invalid_argument
{
public:
    explicit not_connected(const std::string& msg);
    ~not_connected() override;
};

/*!
 * \brief Thrown when a flow graph is found to be invalid as it is flattened
 * and validated, that is when it is started or reconfigured: a block has too
 * few or too many connected ports, a port in the middle is left unconnected,
 * a block rejects its topology, a port of a hierarchical block is not
 * connected internally, or the graph has a loop.
 * \ingroup internal
 *
 * Derives from std::runtime_error, which was thrown for these conditions
 * before this class was introduced.
 */
class GR_RUNTIME_API flowgraph_invalid : public std::runtime_error
{
public:
    explicit flowgraph_invalid(const std::string& msg);
    ~flowgraph_invalid() override;
};

/*!
 * \brief Thrown when a top block is asked to do something its current state
 * does not allow: start() while it is running or locked, or unlock() without
 * a matching lock().
 * \ingroup internal
 *
 * Derives from std::runtime_error, which was thrown for these conditions
 * before this class was introduced.
 */
class GR_RUNTIME_API top_block_state_error : public std::runtime_error
{
public:
    explicit top_block_state_error(const std::string& msg);
    ~top_block_state_error() override;
};

} /* namespace gr */

#endif /* INCLUDED_GR_RUNTIME_EXCEPTIONS_H */
