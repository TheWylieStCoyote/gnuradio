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
#include <config.h>
#endif

#include <gnuradio/exceptions.h>
#include <gnuradio/hier_block2.h>
#include <gnuradio/io_signature.h>
#include <gnuradio/sync_block.h>
#include <gnuradio/top_block.h>
#include <pmt/pmt.h>
#include <type_traits>
#include <boost/test/unit_test.hpp>
#include <stdexcept>
#include <string>

// Checks that the flow graph errors are thrown as the classes of
// gnuradio/exceptions.h, that each can still be caught as the standard
// exception type that was thrown before, and that the messages are unchanged.

namespace {

// A block with any number of float (or other) inputs and outputs. It keeps
// producing until the flow graph is stopped.
class test_block : public gr::sync_block
{
public:
    typedef std::shared_ptr<test_block> sptr;
    static sptr make(const std::string& name,
                     int min_in,
                     int max_in,
                     int min_out,
                     int max_out,
                     size_t itemsize = sizeof(float),
                     bool topology_ok = true)
    {
        return gnuradio::make_block_sptr<test_block>(
            name, min_in, max_in, min_out, max_out, itemsize, topology_ok);
    }

    test_block(const std::string& name,
               int min_in,
               int max_in,
               int min_out,
               int max_out,
               size_t itemsize,
               bool topology_ok)
        : sync_block(name,
                     gr::io_signature::make(min_in, max_in, itemsize),
                     gr::io_signature::make(min_out, max_out, itemsize)),
          d_topology_ok(topology_ok)
    {
        message_port_register_in(pmt::mp("in"));
        message_port_register_out(pmt::mp("out"));
    }

    bool check_topology(int, int) override { return d_topology_ok; }

    int work(int noutput_items, gr_vector_const_void_star&, gr_vector_void_star&) override
    {
        return noutput_items;
    }

private:
    const bool d_topology_ok;
};

test_block::sptr source(size_t itemsize = sizeof(float))
{
    return test_block::make("source", 0, 0, 1, 1, itemsize);
}

test_block::sptr sink(size_t itemsize = sizeof(float))
{
    return test_block::make("sink", 1, 1, 0, 0, itemsize);
}

gr::hier_block2_sptr hier(int ninputs, int noutputs)
{
    return gr::make_hier_block2(
        "hier",
        gr::io_signature::make(ninputs, ninputs, sizeof(float)),
        gr::io_signature::make(noutputs, noutputs, sizeof(float)));
}

// Calls f, which must fail, three times, and checks that the failure can be
// caught as E, as Base (the type thrown before E existed) and as
// std::exception, each time with the message `what`.
template <class E, class Base, class F>
void check_throws(F f, const std::string& what)
{
    static_assert(std::is_base_of<Base, E>::value, "E must derive from Base");
    static_assert(std::is_convertible<E*, Base*>::value, "Base must be public");

    try {
        f();
        BOOST_ERROR("no exception thrown, expected: " + what);
    } catch (const E& e) {
        BOOST_CHECK_EQUAL(std::string(e.what()), what);
    }

    try {
        f();
        BOOST_ERROR("no exception thrown, expected: " + what);
    } catch (const Base& e) {
        BOOST_CHECK_EQUAL(std::string(e.what()), what);
    }

    try {
        f();
        BOOST_ERROR("no exception thrown, expected: " + what);
    } catch (const std::exception& e) {
        BOOST_CHECK_EQUAL(std::string(e.what()), what);
        BOOST_CHECK(dynamic_cast<const E*>(&e) != nullptr);
    }
}

// Calls f, which must fail with exactly Base and not with a class derived
// from it in gnuradio/exceptions.h.
template <class Base, class F>
void check_throws_plain(F f, const std::string& what)
{
    try {
        f();
        BOOST_ERROR("no exception thrown, expected: " + what);
    } catch (const Base& e) {
        BOOST_CHECK_EQUAL(std::string(e.what()), what);
        BOOST_CHECK(typeid(e) == typeid(Base));
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(t0_classes_derive_from_previous_types)
{
    BOOST_CHECK((std::is_base_of<std::invalid_argument, gr::invalid_port>::value));
    BOOST_CHECK((std::is_base_of<std::invalid_argument, gr::itemsize_mismatch>::value));
    BOOST_CHECK((std::is_base_of<std::invalid_argument, gr::already_connected>::value));
    BOOST_CHECK((std::is_base_of<std::invalid_argument, gr::not_connected>::value));
    BOOST_CHECK((std::is_base_of<std::runtime_error, gr::flowgraph_invalid>::value));
    BOOST_CHECK((std::is_base_of<std::runtime_error, gr::top_block_state_error>::value));

    // The two families stay apart, as std::invalid_argument and
    // std::runtime_error do.
    BOOST_CHECK(!(std::is_base_of<std::runtime_error, gr::invalid_port>::value));
    BOOST_CHECK(!(std::is_base_of<std::logic_error, gr::flowgraph_invalid>::value));

    const gr::invalid_port e("some text");
    BOOST_CHECK_EQUAL(std::string(e.what()), "some text");
    const gr::invalid_port copy(e);
    BOOST_CHECK_EQUAL(std::string(copy.what()), "some text");
}

BOOST_AUTO_TEST_CASE(t1_invalid_port)
{
    auto tb = gr::make_top_block("top");
    auto src = source();
    auto snk = sink();

    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->connect(src, 1, snk, 0); }, "port number 1 exceeds max of 0");
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->connect(src, 0, snk, 3); }, "port number 3 exceeds max of 0");
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->connect(snk, 0, src, 0); }, "port number 0 exceeds max of (none)");
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->connect(src, -1, snk, 0); }, "negative port number -1 is invalid");
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->msg_connect(src, "nope", snk, "in"); },
        "invalid msg port in connect() or disconnect()");
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { tb->msg_disconnect(src, "out", snk, "nope"); },
        "invalid msg port in connect() or disconnect()");
}

BOOST_AUTO_TEST_CASE(t2_invalid_port_of_hier_block)
{
    auto hb = hier(1, 1);
    auto src = source();
    auto snk = sink();

    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { hb->connect(hb, 1, snk, 0); },
        "source port 1 out of range for " + hb->identifier());
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { hb->connect(src, 0, hb, -1); },
        "destination port -1 out of range for " + hb->identifier());
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { hb->disconnect(hb, 1, snk, 0); },
        "input port number 1 out of range for " + snk->identifier());
    check_throws<gr::invalid_port, std::invalid_argument>(
        [&] { hb->disconnect(src, 0, hb, 1); },
        "output port number 1 out of range for " + src->identifier());
}

BOOST_AUTO_TEST_CASE(t3_itemsize_mismatch)
{
    auto tb = gr::make_top_block("top");
    auto src = source(sizeof(gr_complex));
    auto snk = sink(sizeof(float));

    check_throws<gr::itemsize_mismatch, std::invalid_argument>(
        [&] { tb->connect(src, 0, snk, 0); },
        "itemsize mismatch: " + src->alias() + ":0 using 8, " + snk->alias() +
            ":0 using 4");
}

BOOST_AUTO_TEST_CASE(t4_already_connected)
{
    auto tb = gr::make_top_block("top");
    auto src = source();
    auto other = source();
    auto snk = sink();
    tb->connect(src, 0, snk, 0);

    check_throws<gr::already_connected, std::invalid_argument>(
        [&] { tb->connect(other, 0, snk, 0); },
        "destination already in use by edge " + src->alias() + ":0->" + snk->alias() +
            ":0");

    auto lone = hier(0, 0);
    tb->connect(lone);
    check_throws<gr::already_connected, std::invalid_argument>(
        [&] { tb->connect(lone); },
        "Block " + lone->identifier() + " already connected.");

    auto hb = hier(1, 1);
    auto inner_snk = sink();
    auto inner_src = source();
    hb->connect(hb, 0, inner_snk, 0);
    hb->connect(inner_src, 0, hb, 0);
    check_throws<gr::already_connected, std::invalid_argument>(
        [&] { hb->connect(hb, 0, inner_snk, 0); },
        "external input port 0 already wired to " + inner_snk->alias() + ":0");
    check_throws<gr::already_connected, std::invalid_argument>(
        [&] { hb->connect(other, 0, hb, 0); },
        "external output port 0 already connected from " + inner_src->alias() + ":0");
}

BOOST_AUTO_TEST_CASE(t5_not_connected)
{
    auto tb = gr::make_top_block("top");
    auto src = source();
    auto snk = sink();

    check_throws<gr::not_connected, std::invalid_argument>(
        [&] { tb->disconnect(src, 0, snk, 0); },
        "cannot disconnect edge " + src->alias() + ":0->" + snk->alias() +
            ":0, not found");
    check_throws<gr::not_connected, std::invalid_argument>(
        [&] { tb->disconnect(src); },
        "cannot disconnect block " + src->identifier() + ", not found");

    auto hb = hier(1, 1);
    check_throws<gr::not_connected, std::invalid_argument>(
        [&] { hb->disconnect(hb, 0, snk, 0); },
        "external input port 0 not connected to " + snk->alias() + ":0");
    check_throws<gr::not_connected, std::invalid_argument>(
        [&] { hb->disconnect(src, 0, hb, 0); },
        "block " + src->identifier() + " not assigned to output 0, can't disconnect");
}

BOOST_AUTO_TEST_CASE(t6_flowgraph_invalid_port_counts)
{
    {
        auto tb = gr::make_top_block("top");
        auto src = source();
        auto thru = test_block::make("thru", 1, 1, 1, 1);
        tb->connect(src, 0, thru, 0);
        check_throws<gr::flowgraph_invalid, std::runtime_error>(
            [&] { tb->start(); },
            thru->identifier() +
                ": insufficient connected output ports (1 needed, 0 connected)");
    }
    {
        auto tb = gr::make_top_block("top");
        auto src = test_block::make("source", 0, 0, 1, 3);
        auto snk0 = sink();
        auto snk2 = sink();
        tb->connect(src, 0, snk0, 0);
        tb->connect(src, 2, snk2, 0);
        check_throws<gr::flowgraph_invalid, std::runtime_error>(
            [&] { tb->start(); },
            src->identifier() + ": missing connection from output port 1");
    }
    {
        auto tb = gr::make_top_block("top");
        auto src = source();
        auto snk = test_block::make("sink", 1, 1, 0, 0, sizeof(float), false);
        tb->connect(src, 0, snk, 0);
        check_throws<gr::flowgraph_invalid, std::runtime_error>(
            [&] { tb->start(); },
            "check topology failed on " + snk->identifier() +
                " using ninputs=1, noutputs=0");
    }
}

BOOST_AUTO_TEST_CASE(t7_flowgraph_invalid_hier_block_not_wired)
{
    {
        auto tb = gr::make_top_block("top");
        auto src = source();
        auto hb = hier(1, 0);
        tb->connect(src, 0, hb, 0);
        check_throws<gr::flowgraph_invalid, std::runtime_error>(
            [&] { tb->start(); },
            "resolve_port: hierarchical block 'hier': input 0 is not connected "
            "internally");
    }
    {
        auto tb = gr::make_top_block("top");
        auto hb = hier(0, 1);
        auto snk = sink();
        tb->connect(hb, 0, snk, 0);
        check_throws<gr::flowgraph_invalid, std::runtime_error>(
            [&] { tb->start(); },
            "resolve_port: hierarchical block 'hier': output 0 is not connected "
            "internally");
    }
}

BOOST_AUTO_TEST_CASE(t8_top_block_state_error)
{
    auto tb = gr::make_top_block("top");
    auto src = source();
    auto snk = sink();
    tb->connect(src, 0, snk, 0);

    check_throws<gr::top_block_state_error, std::runtime_error>([&] { tb->unlock(); },
                                                                "unpaired unlock() call");

    tb->lock();
    check_throws<gr::top_block_state_error, std::runtime_error>(
        [&] { tb->start(); }, "top_block::start: can't start with flow graph locked");
    tb->unlock();

    tb->start();
    check_throws<gr::top_block_state_error, std::runtime_error>(
        [&] { tb->start(); },
        "top_block::start: top block already running or wait() not called after "
        "previous stop()");
    tb->stop();
    tb->wait();

    // A flow graph that failed in these ways is still usable.
    tb->start();
    tb->stop();
    tb->wait();
}

// Errors found when a running flow graph is reconfigured come out of unlock().
BOOST_AUTO_TEST_CASE(t9_flowgraph_invalid_on_reconfigure)
{
    auto tb = gr::make_top_block("top");
    auto src = source();
    auto snk = sink();
    auto thru = test_block::make("thru", 1, 1, 1, 1);
    tb->connect(src, 0, snk, 0);
    tb->start();

    tb->lock();
    tb->disconnect(src, 0, snk, 0);
    tb->connect(src, 0, thru, 0);
    try {
        tb->unlock();
        BOOST_ERROR("no exception thrown by unlock()");
    } catch (const gr::flowgraph_invalid& e) {
        BOOST_CHECK_EQUAL(std::string(e.what()),
                          thru->identifier() + ": insufficient connected output ports "
                                               "(1 needed, 0 connected)");
    }

    tb->stop();
    tb->wait();
}

// Sites that were not given a class keep throwing the plain std type.
BOOST_AUTO_TEST_CASE(t10_other_errors_stay_generic)
{
    auto tb = gr::make_top_block("top");
    auto a = test_block::make("thru", 1, 1, 1, 1);
    auto b = test_block::make("thru", 1, 1, 1, 1);

    check_throws_plain<std::invalid_argument>(
        [&] { tb->connect(a, 0, a, 0); },
        "connect: src and destination blocks cannot be the same");

    tb->msg_connect(a, "out", b, "in");
    check_throws_plain<std::runtime_error>([&] { tb->msg_connect(a, "out", b, "in"); },
                                           "connect called on already connected edge!");
    tb->msg_disconnect(a, "out", b, "in");
    check_throws_plain<std::runtime_error>([&] { tb->msg_disconnect(a, "out", b, "in"); },
                                           "disconnect called on non-connected edge!");
}
