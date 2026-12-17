#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import numpy

from gnuradio import gr, gr_unittest
from gnuradio.gr.hier_block2 import _multiple_endpoints


def _reference_multiple_endpoints(func):
    """
    The decorator as it was before lists could denote a fan. Calls that
    worked with it have to produce the very same primitive calls now.
    """

    def wrapped(self, *points):
        if not points:
            raise ValueError("At least one block required for " + func.__name__)
        elif len(points) == 1:
            try:
                block = points[0].to_basic_block()
            except AttributeError:
                raise ValueError("At least two endpoints required for " + func.__name__)
            func(self, block)
        else:
            try:
                endp = [
                    (p.to_basic_block(), 0) if hasattr(p, "to_basic_block") else (p[0].to_basic_block(), p[1])
                    for p in points
                ]
            except (ValueError, TypeError, AttributeError) as err:
                raise ValueError("Unable to coerce endpoints: " + str(err))

            for (src, src_port), (dst, dst_port) in zip(endp, endp[1:]):
                func(self, src, src_port, dst, dst_port)

    return wrapped


class test_connect_fan_endpoints(gr_unittest.TestCase):
    """The decorator on its own, with a mock that records the primitive calls"""

    def setUp(self):
        self.call_log = []
        self.fail_at = None
        self.Block = type("Block", (), {"to_basic_block": lambda bl: bl})

    def primitive(self, *args):
        if self.fail_at is not None and len(self.call_log) == self.fail_at:
            raise self.error
        self.call_log.append(args)

    multi = _multiple_endpoints(primitive)
    reference = _reference_multiple_endpoints(primitive)

    def blocks(self, n):
        return [self.Block() for _ in range(n)]

    def assert_same_as_before(self, *points):
        self.call_log = []
        self.reference(*points)
        expected, self.call_log = self.call_log, []
        self.assertIsNone(self.multi(*points))
        self.assertEqual(expected, self.call_log)
        self.assertTrue(expected)
        return expected

    def assert_refused(self, *points, error=ValueError, text=""):
        self.call_log = []
        with self.assertRaises(error) as caught:
            self.multi(*points)
        self.assertEqual([], self.call_log)
        self.assertIn(text, str(caught.exception))

    def test_001_fan_out(self):
        src, a, b, c = self.blocks(4)
        self.assertIsNone(self.multi(src, [a, b, c]))
        self.assertEqual([(src, 0, a, 0), (src, 0, b, 0), (src, 0, c, 0)], self.call_log)
        # two blocks in a list are a fan, and so is one
        self.call_log = []
        self.multi(src, [a, b])
        self.multi(a, [b], c)
        self.assertEqual([(src, 0, a, 0), (src, 0, b, 0), (a, 0, b, 0), (b, 0, c, 0)], self.call_log)
        self.assertEqual("primitive", self.multi.__name__)
        for method in (gr.hier_block2.connect, gr.hier_block2.disconnect):
            self.assertIn("fan", method.__doc__)

    def test_002_ports_of_fan_elements(self):
        src, a, b, c, adder = self.blocks(5)
        self.multi((src, 3), [(a, 1), b, [c, 2]])
        self.assertEqual([(src, 3, a, 1), (src, 3, b, 0), (src, 3, c, 2)], self.call_log)
        self.call_log = []
        self.multi([(a, 1), b, [c, 4]], adder)
        self.assertEqual([(a, 1, adder, 0), (b, 0, adder, 1), (c, 4, adder, 2)], self.call_log)

    def test_003_fan_in(self):
        a, b, c, adder = self.blocks(4)
        self.multi([a, b, c], adder)
        self.assertEqual([(a, 0, adder, 0), (b, 0, adder, 1), (c, 0, adder, 2)], self.call_log)

    def test_004_fan_in_port_offset(self):
        a, b, adder = self.blocks(3)
        self.multi([a, b], (adder, 2))
        self.assertEqual([(a, 0, adder, 2), (b, 0, adder, 3)], self.call_log)

    def test_005_chain(self):
        src, f1, f2, adder, sink = self.blocks(5)
        self.multi(src, [f1, f2], adder, sink)
        expected = [
            (src, 0, f1, 0),
            (src, 0, f2, 0),
            (f1, 0, adder, 0),
            (f2, 0, adder, 1),
            (adder, 0, sink, 0),
        ]
        self.assertEqual(expected, self.call_log)

    def test_006_chain_ports(self):
        # the port of a fan element is used on both of its sides, as it is
        # for a (block, port) endpoint in the middle of a chain
        a, b, f1, f2, adder = self.blocks(5)
        self.multi(a, (b, 1), [f1, (f2, 2)], (adder, 1))
        expected = [
            (a, 0, b, 1),
            (b, 1, f1, 0),
            (b, 1, f2, 2),
            (f1, 0, adder, 1),
            (f2, 2, adder, 2),
        ]
        self.assertEqual(expected, self.call_log)

    def test_007_list_endpoint_is_still_an_endpoint(self):
        a, b, c = self.blocks(3)
        self.assertEqual([(a, 0, b, 0)], self.assert_same_as_before(a, [b, 0]))
        self.assertEqual([(a, 1, b, 2)], self.assert_same_as_before([a, 1], [b, 2]))
        self.assertEqual([(a, 0, b, 1), (b, 1, c, 0)], self.assert_same_as_before(a, [b, 1], c))
        # only the first two elements of an endpoint were ever looked at
        self.assertEqual([(a, 0, b, 1)], self.assert_same_as_before(a, [b, 1, 0]))
        self.assertEqual([(b, 2, a, 0)], self.assert_same_as_before([b, 2, c], a))

    def test_008_list_endpoint_integer_types(self):
        a, b = self.blocks(2)
        for port in (numpy.int64(1), numpy.uint8(1), numpy.int32(1), True):
            (call,) = self.assert_same_as_before(a, [b, port])
            # the port object is handed on as it is, not converted
            self.assertIs(call[3], port)
        # not an integer, so not an endpoint, and not a fan either
        self.assert_refused(a, [b, 1.0], text="fan")
        self.assert_refused(a, [b, "1"], text="fan")
        self.assert_refused(a, [b, None], text="fan")

    def test_009_adjacent_fans(self):
        a, b, c, d, e = self.blocks(5)
        self.assert_refused([a, b], [c, d], text="separate")
        self.assert_refused([a], [b], text="separate")
        # nothing of the call is connected, the valid links in front included
        self.assert_refused(a, b, [c, d], [e], text="separate")
        self.assert_refused(a, [b, c], [d], e, text="separate")

    def test_010_empty_fan(self):
        a, b, c = self.blocks(3)
        self.assert_refused(a, [], text="empty")
        self.assert_refused([], a, text="empty")
        self.assert_refused(a, b, [], c, text="empty")

    def test_011_fan_with_a_non_endpoint(self):
        a, b, c = self.blocks(3)
        for bad in (5, "x", None, (5, 5), (b,), [b, c], [], {}):
            self.assert_refused(a, [b, c, bad], text="fan")
            self.assert_refused([bad, b, c], a, text="fan")
            self.assert_refused(a, b, c, [bad], text="fan")

    def test_012_single_fan_argument(self):
        a, b = self.blocks(2)
        self.assert_refused([a, b], text="two endpoints")
        self.assert_refused([a, 0], text="two endpoints")
        self.assert_refused([], text="two endpoints")
        self.assert_refused(text="one block")

    def test_013_existing_calls_unchanged(self):
        a, b, c, d = self.blocks(4)
        self.assertEqual([(a,)], self.assert_same_as_before(a))
        self.assertEqual([(a, 0, b, 0)], self.assert_same_as_before(a, b))
        self.assertEqual([(a, 1, b, 2)], self.assert_same_as_before((a, 1), (b, 2)))
        self.assertEqual(
            [(a, 0, b, 5), (b, 5, c, 0), (c, 0, d, 0)],
            self.assert_same_as_before(a, (b, 5), c, (d, 0)))
        self.assertEqual([(a, 0, a, 0), (a, 0, a, 0)], self.assert_same_as_before(a, a, a))
        # anything indexable but a list is an endpoint as it always was
        self.assertEqual([(a, 0, b, 7)], self.assert_same_as_before(a, (b, 7, "ignored")))
        self.assertEqual([(a, 0, b, 1)], self.assert_same_as_before(a, {0: b, 1: 1}))
        # a str port is the name of a stream port now (see qa_named_ports.py) and no longer handed on
        # as it is; these blocks have no port names
        self.assert_refused(a, (b, "x"), text="have no names")
        self.assertEqual([(a, 0, b, c)], self.assert_same_as_before(a, (b, c)))

    def test_014_existing_errors_unchanged(self):
        a, b = self.blocks(2)
        for points in ((), ((a, 5),), (a, 5), (a, (5, 5)), (a, None), (a, "b"), (5, a), (a, b, 5)):
            with self.assertRaises(ValueError) as before:
                self.reference(*points)
            self.assert_refused(*points, text=str(before.exception))
        # an error the old code let through is let through still
        with self.assertRaises(IndexError):
            self.reference(a, (b,))
        self.assert_refused(a, (b,), error=IndexError)

    def test_015_failure_part_way(self):
        src, a, b, c, d = self.blocks(5)
        self.error = RuntimeError("refused by the flowgraph")
        self.fail_at = 2
        with self.assertRaises(RuntimeError) as caught:
            self.multi(src, [a, b, c], d)
        self.assertIs(caught.exception, self.error)
        # what was connected before the failure stays, nothing follows it
        self.assertEqual([(src, 0, a, 0), (src, 0, b, 0)], self.call_log)


class _source(gr.sync_block):
    def __init__(self, data):
        gr.sync_block.__init__(self, "fan_source", None, [numpy.float32])
        self.data = numpy.array(data, dtype=numpy.float32)
        self.sent = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.sent)
        if n == 0:
            return -1
        out[:n] = self.data[self.sent:self.sent + n]
        self.sent += n
        return n


class _scale(gr.sync_block):
    def __init__(self, factor):
        gr.sync_block.__init__(self, "fan_scale", [numpy.float32], [numpy.float32])
        self.factor = factor

    def work(self, input_items, output_items):
        output_items[0][:] = self.factor * input_items[0]
        return len(output_items[0])


class _adder(gr.sync_block):
    def __init__(self, n_inputs=2):
        gr.sync_block.__init__(self, "fan_adder", n_inputs * [numpy.float32], [numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = sum(input_items)
        return len(output_items[0])


class _sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "fan_sink", [numpy.float32], None)
        self.items = []

    def work(self, input_items, output_items):
        self.items.extend(input_items[0].tolist())
        return len(input_items[0])


class _two_way(gr.hier_block2):
    """One input, scaled by 2 on output 0 and by 3 on output 1"""

    def __init__(self):
        gr.hier_block2.__init__(
            self, "fan_two_way",
            gr.io_signature(1, 1, gr.sizeof_float),
            gr.io_signature(2, 2, gr.sizeof_float))
        self.scalers = [_scale(2), _scale(3)]
        self.connect(self, self.scalers)
        self.connect(self.scalers, self)


class test_connect_fan_flowgraph(gr_unittest.TestCase):
    """Small finite flowgraphs of Python blocks: the data really flows"""

    def setUp(self):
        self.tb = gr.top_block()
        self.data = [float(i) for i in range(1, 101)]
        self.src = _source(self.data)

    def tearDown(self):
        self.tb = None

    def test_101_fan_out(self):
        sink_a, sink_b = _sink(), _sink()
        # refused arguments connect nothing: the output of the source stays free
        with self.assertRaises(ValueError):
            self.tb.connect(self.src, sink_a, [sink_b], [])
        with self.assertRaises(ValueError):
            self.tb.connect([self.src], [sink_a, sink_b])
        self.assertIsNone(self.tb.connect(self.src, [sink_a, sink_b]))
        self.tb.run()
        self.assertEqual(self.data, sink_a.items)
        self.assertEqual(self.data, sink_b.items)

    def test_102_fan_in(self):
        other = _source([10 * x for x in self.data])
        adder, sink = _adder(), _sink()
        self.assertIsNone(self.tb.connect([self.src, other], adder))
        self.tb.connect(adder, sink)
        self.tb.run()
        self.assertEqual([11 * x for x in self.data], sink.items)

    def test_103_chain(self):
        f1, f2, adder, sink = _scale(2), _scale(5), _adder(), _sink()
        self.tb.connect(self.src, [f1, f2], adder, sink)
        self.tb.run()
        self.assertEqual([7 * x for x in self.data], sink.items)

    def test_104_fan_in_port_offset(self):
        others = [_source([10 * x for x in self.data]), _source([100 * x for x in self.data])]
        adder, sink = _adder(3), _sink()
        self.tb.connect(self.src, adder, sink)
        self.tb.connect(others, (adder, 1))
        self.tb.run()
        self.assertEqual([111 * x for x in self.data], sink.items)

    def test_105_disconnect_and_reconnect(self):
        f1, f2, adder, sink = _scale(2), _scale(5), _adder(), _sink()
        points = (self.src, [f1, f2], adder, sink)
        self.tb.connect(*points)
        self.assertIsNone(self.tb.disconnect(*points))
        # all of it is gone: there is nothing left to disconnect
        with self.assertRaises(Exception):
            self.tb.disconnect(f1, adder)
        with self.assertRaises(Exception):
            self.tb.disconnect(self.src, f2)
        self.tb.connect(*points)
        self.tb.run()
        self.assertEqual([7 * x for x in self.data], sink.items)

    def test_106_hier_block_with_self(self):
        two_way, sink_a, sink_b = _two_way(), _sink(), _sink()
        self.tb.connect(self.src, two_way)
        self.tb.connect((two_way, 0), sink_a)
        self.tb.connect((two_way, 1), sink_b)
        self.tb.run()
        self.assertEqual([2 * x for x in self.data], sink_a.items)
        self.assertEqual([3 * x for x in self.data], sink_b.items)

    def test_107_refused_connection_keeps_the_earlier_ones(self):
        sources = [self.src, _source(self.data), _source(self.data)]
        adder, sink = _adder(2), _sink()
        # the adder has no third input
        with self.assertRaises(Exception):
            self.tb.connect(sources, adder)
        # the first two connections were made and are in use
        self.tb.connect(adder, sink)
        self.tb.run()
        self.assertEqual([2 * x for x in self.data], sink.items)


if __name__ == '__main__':
    gr_unittest.run(test_connect_fan_endpoints)
