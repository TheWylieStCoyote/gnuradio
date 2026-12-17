#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import time

import numpy
import pmt

from gnuradio import gr, gr_unittest

IN = pmt.intern("in")
OUT = pmt.intern("out")

# Upper bound for a message to cross the flowgraph; only reached on failure.
TIMEOUT = 10.0


class msg_source(gr.msg_block):
    """Has one message output; the test publishes on it directly."""

    def __init__(self):
        super().__init__()
        self.message_port_register_out(OUT)

    def send(self, value):
        self.message_port_pub(OUT, pmt.from_long(value))


class msg_sink(gr.msg_block):
    """Stores the long values it receives."""

    def __init__(self):
        super().__init__()
        self.values = []
        self.message_port_register_in(IN)
        self.set_msg_handler(IN, self.handle)

    def handle(self, msg):
        self.values.append(pmt.to_long(msg))


class msg_add(gr.msg_block):
    """Adds a constant to every message and publishes the result."""

    def __init__(self, k, name=None):
        super().__init__(name)
        self.k = k
        self.message_port_register_in(IN)
        self.message_port_register_out(OUT)
        self.set_msg_handler(IN, self.handle)

    def handle(self, msg):
        self.message_port_pub(OUT, pmt.from_long(pmt.to_long(msg) + self.k))


class old_msg_add(gr.basic_block):
    """The same block written the way it had to be before gr.msg_block."""

    def __init__(self, k):
        gr.basic_block.__init__(self, name="old_msg_add", in_sig=None, out_sig=None)
        self.k = k
        self.message_port_register_in(IN)
        self.message_port_register_out(OUT)
        self.set_msg_handler(IN, self.handle)

    def handle(self, msg):
        self.message_port_pub(OUT, pmt.from_long(pmt.to_long(msg) + self.k))


class msg_add_with_work(msg_add):
    """Defines the stream callbacks, which must never be called."""

    def __init__(self, k):
        super().__init__(k)
        self.calls = []

    def forecast(self, noutput_items, ninputs):
        self.calls.append("forecast")
        return [0] * ninputs

    def general_work(self, input_items, output_items):
        self.calls.append("general_work")
        return 0

    def work(self, input_items, output_items):
        self.calls.append("work")
        return 0


class hier_msg_add(gr.hier_block2):
    """A msg_block behind hier message ports."""

    def __init__(self, k):
        gr.hier_block2.__init__(self, "hier_msg_add",
                                gr.io_signature(0, 0, 0),
                                gr.io_signature(0, 0, 0))
        self.message_port_register_hier_in("in")
        self.message_port_register_hier_out("out")
        self.add = msg_add(k)
        self.msg_connect(self, "in", self.add, "in")
        self.msg_connect(self.add, "out", self, "out")


class test_msg_block(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def run_chain(self, blocks, values):
        """
        Connect source -> blocks... -> sink, send values, and return what
        the sink received. A flowgraph of message blocks never finishes
        by itself, so wait for the expected number of messages and then
        stop it.
        """
        src = msg_source()
        snk = msg_sink()
        chain = [src] + list(blocks) + [snk]
        for a, b in zip(chain, chain[1:]):
            self.tb.msg_connect(a, "out", b, "in")

        # msg_connect takes effect when the flowgraph is started, so
        # publish only after start()
        self.tb.start()
        try:
            for v in values:
                src.send(v)
            deadline = time.monotonic() + TIMEOUT
            while len(snk.values) < len(values) and time.monotonic() < deadline:
                time.sleep(0.001)
        finally:
            self.tb.stop()
            self.tb.wait()
        return list(snk.values)

    def test_001_default_name(self):
        blk = gr.msg_block()
        self.assertEqual(blk.name(), "msg_block")

    def test_002_explicit_name(self):
        self.assertEqual(gr.msg_block("fred").name(), "fred")
        self.assertEqual(gr.msg_block(name="wilma").name(), "wilma")

    def test_003_empty_name(self):
        self.assertEqual(gr.msg_block("").name(), "")

    def test_004_subclass_name(self):
        self.assertEqual(msg_sink().name(), "msg_sink")
        self.assertEqual(msg_add(1).name(), "msg_add")
        self.assertEqual(msg_add(1, "plus one").name(), "plus one")
        self.assertEqual(msg_add_with_work(1).name(), "msg_add_with_work")

    def test_005_non_string_name(self):
        for name in (5, 1.5, b"bytes", ["a"], pmt.intern("a")):
            with self.assertRaises(TypeError):
                gr.msg_block(name)

    def test_006_no_stream_signatures(self):
        with self.assertRaises(TypeError):
            gr.msg_block("x", [numpy.float32])
        with self.assertRaises(TypeError):
            gr.msg_block("x", None, None)
        with self.assertRaises(TypeError):
            gr.msg_block("x", in_sig=[numpy.float32])

    def test_007_no_stream_ports(self):
        blk = gr.msg_block()
        for sig in (blk.input_signature(), blk.output_signature()):
            self.assertEqual(sig.min_streams(), 0)
            self.assertEqual(sig.max_streams(), 0)
        self.assertEqual(tuple(blk.in_sig()), ())
        self.assertEqual(tuple(blk.out_sig()), ())

    def test_008_type(self):
        blk = msg_sink()
        self.assertIsInstance(blk, gr.msg_block)
        for stream_class in (gr.basic_block, gr.sync_block, gr.decim_block, gr.interp_block):
            self.assertNotIsInstance(blk, stream_class)
            self.assertFalse(issubclass(stream_class, gr.msg_block))
        self.assertNotIsInstance(old_msg_add(1), gr.msg_block)
        self.assertNotIsInstance(gr.sync_block("s", [numpy.float32], [numpy.float32]), gr.msg_block)

    def test_009_message_ports(self):
        blk = msg_add(1)
        self.assertEqual(pmt.to_python(blk.message_ports_out()), ["out"])
        # A block always has the "system" input port as well
        self.assertIn("in", pmt.to_python(blk.message_ports_in()))
        with self.assertRaises(RuntimeError):
            blk.set_msg_handler(pmt.intern("no such port"), blk.handle)

    def test_010_handler_called(self):
        src = msg_source()
        snk = msg_sink()
        self.tb.msg_connect(src, "out", snk, "in")
        # Messages posted before start are queued and delivered in order
        snk.to_basic_block()._post(IN, pmt.from_long(1))
        snk.to_basic_block()._post(IN, pmt.from_long(2))
        self.tb.start()
        try:
            snk.to_basic_block()._post(IN, pmt.from_long(3))
            src.send(4)
            deadline = time.monotonic() + TIMEOUT
            while len(snk.values) < 4 and time.monotonic() < deadline:
                time.sleep(0.001)
        finally:
            self.tb.stop()
            self.tb.wait()
        self.assertEqual(snk.values, [1, 2, 3, 4])

    def test_011_handler_publishes(self):
        self.assertEqual(self.run_chain([msg_add(10)], range(20)),
                         [v + 10 for v in range(20)])

    def test_012_chain(self):
        self.assertEqual(self.run_chain([msg_add(1), msg_add(100)], range(20)),
                         [v + 101 for v in range(20)])

    def test_013_same_as_basic_block(self):
        new = self.run_chain([msg_add(7)], range(20))
        self.tb = gr.top_block()
        old = self.run_chain([old_msg_add(7)], range(20))
        self.assertEqual(new, old)
        self.assertEqual(new, [v + 7 for v in range(20)])
        # Both forms can be mixed in one flowgraph
        self.tb = gr.top_block()
        self.assertEqual(self.run_chain([old_msg_add(1), msg_add(2), old_msg_add(3)], [0, 1]), [6, 7])

    def test_014_hier_block(self):
        self.assertEqual(self.run_chain([hier_msg_add(5), hier_msg_add(50)], range(20)),
                         [v + 55 for v in range(20)])

    def test_015_work_never_called(self):
        blk = msg_add_with_work(3)
        self.assertEqual(self.run_chain([blk], range(20)), [v + 3 for v in range(20)])
        self.assertEqual(blk.calls, [])

    def test_016_start_stop(self):
        class counting(gr.msg_block):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.message_port_register_in(IN)

            def start(self):
                self.calls.append("start")
                return True

            def stop(self):
                self.calls.append("stop")
                return True

        src = msg_source()
        blk = counting()
        self.tb.msg_connect(src, "out", blk, "in")
        self.tb.start()
        self.tb.stop()
        self.tb.wait()
        self.assertEqual(blk.calls, ["start", "stop"])


if __name__ == '__main__':
    gr_unittest.run(test_msg_block)
