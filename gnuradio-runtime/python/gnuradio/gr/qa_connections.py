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
import pmt

from gnuradio import gr, gr_unittest


class vector_source(gr.sync_block):
    """Emit the given floats once, then finish"""

    def __init__(self, data=()):
        gr.sync_block.__init__(self, "vector_source", in_sig=[], out_sig=[numpy.float32])
        self.data = numpy.array(data, dtype=numpy.float32)
        self.offset = 0

    def work(self, _, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.offset)
        if n == 0:
            return -1
        out[:n] = self.data[self.offset:self.offset + n]
        self.offset += n
        return n


class multiply_const(gr.sync_block):
    def __init__(self, factor=1.0):
        gr.sync_block.__init__(self, "multiply_const", in_sig=[numpy.float32], out_sig=[numpy.float32])
        self.factor = factor

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.factor
        return len(output_items[0])


class add(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "add", in_sig=[numpy.float32] * 2, out_sig=[numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] + input_items[1]
        return len(output_items[0])


class vector_sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "vector_sink", in_sig=[numpy.float32], out_sig=[])
        self.data = []

    def work(self, input_items, _):
        self.data.extend(float(x) for x in input_items[0])
        return len(input_items[0])


class msg_block(gr.basic_block):
    """A block without stream ports, with message ports "in", "in2" and "out" """

    def __init__(self):
        gr.basic_block.__init__(self, "msg_block", in_sig=None, out_sig=None)
        self.message_port_register_in(pmt.intern("in"))
        self.message_port_register_in(pmt.intern("in2"))
        self.message_port_register_out(pmt.intern("out"))


class msg_multiply_const(multiply_const):
    """A stream block that also has message ports "in" and "out" """

    def __init__(self):
        multiply_const.__init__(self)
        self.message_port_register_in(pmt.intern("in"))
        self.message_port_register_out(pmt.intern("out"))


class scale_hier(gr.hier_block2):
    """self -> multiply_const -> multiply_const -> self, and a message port "msg_in" """

    def __init__(self, factor=2.0):
        gr.hier_block2.__init__(self, "scale_hier",
                                gr.io_signature(1, 1, gr.sizeof_float),
                                gr.io_signature(1, 1, gr.sizeof_float))
        self.message_port_register_hier_in("msg_in")
        self.first = multiply_const(factor)
        self.second = multiply_const(1.0)
        self.msg = msg_block()
        self.connect(self, self.first, self.second, self)
        self.msg_connect(self, "msg_in", self.msg, "in")


class counting_top_block(gr.top_block):
    """A top block that overrides connect and calls the base implementation"""

    def __init__(self):
        gr.top_block.__init__(self, "counting_top_block")
        self.connect_calls = 0
        self.src = vector_source()
        self.snk = vector_sink()
        self.connect(self.src, self.snk)

    def connect(self, *points):
        self.connect_calls += 1
        return gr.top_block.connect(self, *points)


class test_connections(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()
        self.src = vector_source()
        self.src2 = vector_source()
        self.mul = multiply_const()
        self.add = add()
        self.snk = vector_sink()
        self.snk2 = vector_sink()
        self.msg_a = msg_block()
        self.msg_b = msg_block()
        self.msg_c = msg_block()

    def tearDown(self):
        self.tb = None

    def assert_same_objects(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for exp, act in zip(expected, actual):
            self.assertIs(exp, act)

    def test_000_empty(self):
        self.assertEqual([], self.tb.connections())
        self.assertEqual([], self.tb.msg_connections())
        self.assertEqual([], self.tb.blocks())
        # no container protocol was added: an empty top block is still truthy
        self.assertTrue(self.tb)
        self.assertFalse(hasattr(self.tb, "__len__"))
        # block[port] sets __iter__ to None, which is how Python spells "not iterable"
        self.assertIsNone(getattr(self.tb, "__iter__", None))
        with self.assertRaises(TypeError):
            iter(self.tb)

    def test_001_chain(self):
        self.assertIsNone(self.tb.connect(self.src, self.mul, self.snk))
        conns = self.tb.connections()
        self.assertEqual(2, len(conns))
        self.assertEqual((self.src, 0, self.mul, 0), conns[0])
        self.assertEqual((self.mul, 0, self.snk, 0), conns[1])
        self.assertIs(self.src, conns[0].src)
        self.assertIs(self.mul, conns[0].dst)
        self.assert_same_objects([self.src, self.mul, self.snk], self.tb.blocks())

    def test_002_endpoints_with_ports(self):
        self.tb.connect(self.src, (self.add, 0))
        self.tb.connect((self.src2, 0), (self.add, 1))
        self.tb.connect([self.add, 0], self.snk)
        self.assertEqual([(self.src, 0, self.add, 0),
                          (self.src2, 0, self.add, 1),
                          (self.add, 0, self.snk, 0)], self.tb.connections())
        for conn in self.tb.connections():
            self.assertIs(int, type(conn.src_port))
            self.assertIs(int, type(conn.dst_port))
        self.assert_same_objects([self.src, self.add, self.src2, self.snk], self.tb.blocks())

    def test_003_named_tuple(self):
        self.tb.connect(self.src, (self.add, 1))
        conn = self.tb.connections()[0]
        self.assertIsInstance(conn, gr.stream_connection)
        self.assertIsInstance(conn, tuple)
        self.assertEqual(("src", "src_port", "dst", "dst_port"), conn._fields)
        self.assertIs(self.src, conn.src)
        self.assertEqual(0, conn.src_port)
        self.assertIs(self.add, conn.dst)
        self.assertEqual(1, conn.dst_port)
        for src, src_port, dst, dst_port in self.tb.connections():
            self.assertIs(self.src, src)
            self.assertEqual((0, 1), (src_port, dst_port))
            self.assertIs(self.add, dst)

        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        conn = self.tb.msg_connections()[0]
        self.assertIsInstance(conn, gr.msg_connection)
        self.assertEqual(("src", "src_port", "dst", "dst_port"), conn._fields)
        src, src_port, dst, dst_port = conn
        self.assertIs(self.msg_a, src)
        self.assertIs(self.msg_b, dst)
        self.assertEqual(("out", "in"), (src_port, dst_port))

    def test_004_single_block(self):
        self.assertIsNone(self.tb.connect(self.msg_a))
        self.assertEqual([], self.tb.connections())
        self.assertEqual([], self.tb.msg_connections())
        self.assert_same_objects([self.msg_a], self.tb.blocks())
        # the C++ flowgraph refuses to add it twice; the record must not grow either
        with self.assertRaises(ValueError):
            self.tb.connect(self.msg_a)
        self.assert_same_objects([self.msg_a], self.tb.blocks())

        self.assertIsNone(self.tb.disconnect(self.msg_a))
        self.assertEqual([], self.tb.blocks())
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.msg_a)

    def test_005_order_and_uniqueness_of_blocks(self):
        self.tb.connect(self.msg_c)
        self.tb.msg_connect(self.msg_b, "out", self.msg_a, "in")
        self.tb.connect(self.src2, (self.add, 1))
        self.tb.connect(self.src, self.add, self.snk)
        self.tb.msg_connect(self.msg_a, "out", self.msg_c, "in")
        self.assert_same_objects(
            [self.msg_c, self.msg_b, self.msg_a, self.src2, self.add, self.src, self.snk],
            self.tb.blocks())
        self.assertEqual([(self.src2, 0, self.add, 1),
                          (self.src, 0, self.add, 0),
                          (self.add, 0, self.snk, 0)], self.tb.connections())

    def test_006_copies_are_returned(self):
        self.tb.connect(self.src, self.mul, self.snk)
        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        for getter in (self.tb.connections, self.tb.msg_connections, self.tb.blocks):
            first = getter()
            expected = list(first)
            self.assertIsNot(first, getter())
            first.clear()
            self.assertEqual(expected, getter())
        # the flowgraph is untouched as well: both connections can still be disconnected
        self.tb.disconnect(self.src, self.mul, self.snk)
        self.assertEqual([], self.tb.connections())

    def test_007_disconnect_connection(self):
        self.tb.connect(self.src, (self.add, 0))
        self.tb.connect(self.src2, (self.add, 1))
        self.tb.connect(self.add, self.snk)
        self.assertIsNone(self.tb.disconnect(self.src2, (self.add, 1)))
        self.assertEqual([(self.src, 0, self.add, 0), (self.add, 0, self.snk, 0)], self.tb.connections())
        self.assert_same_objects([self.src, self.add, self.snk], self.tb.blocks())
        # chained form
        self.tb.disconnect(self.src, self.add, self.snk)
        self.assertEqual([], self.tb.connections())
        self.assertEqual([], self.tb.blocks())

    def test_008_disconnect_through_another_handle(self):
        self.tb.connect(self.src, self.mul, self.snk)
        self.tb.disconnect(self.src.to_basic_block(), (self.mul.to_basic_block(), 0))
        self.assertEqual([(self.mul, 0, self.snk, 0)], self.tb.connections())
        # the record holds the object that was passed to connect
        self.tb.connect(self.src.to_basic_block(), self.mul)
        self.assertIsNot(self.src, self.tb.connections()[1].src)
        self.assertEqual(self.src.unique_id(), self.tb.connections()[1].src.unique_id())
        self.assertEqual(3, len(self.tb.blocks()))
        self.tb.disconnect(self.src, self.mul)
        self.assertEqual([(self.mul, 0, self.snk, 0)], self.tb.connections())

    def test_009_disconnect_block(self):
        self.tb.connect(self.src, (self.add, 0))
        self.tb.connect(self.src2, (self.add, 1))
        self.tb.connect(self.add, self.mul, self.snk)
        # removes every stream connection of the block
        self.assertIsNone(self.tb.disconnect(self.add))
        self.assertEqual([(self.mul, 0, self.snk, 0)], self.tb.connections())
        self.assert_same_objects([self.mul, self.snk], self.tb.blocks())
        # ... which the flowgraph agrees with: these are free to be connected again
        self.tb.connect(self.src, (self.add, 0))
        self.tb.connect(self.add, self.snk2)
        self.assertEqual(3, len(self.tb.connections()))

    def test_010_disconnect_not_connected(self):
        self.tb.connect(self.src, self.mul, self.snk)
        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        conns, msg_conns, blocks = self.tb.connections(), self.tb.msg_connections(), self.tb.blocks()
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.src, self.snk)
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.src, (self.mul, 1))
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.src2)
        with self.assertRaises(RuntimeError):
            self.tb.msg_disconnect(self.msg_a, "out", self.msg_b, "in2")
        with self.assertRaises(RuntimeError):
            self.tb.msg_disconnect(self.msg_b, "out", self.msg_a, "in")
        self.assertEqual(conns, self.tb.connections())
        self.assertEqual(msg_conns, self.tb.msg_connections())
        self.assert_same_objects(blocks, self.tb.blocks())

    def test_011_failed_connect(self):
        self.tb.connect(self.src, self.snk)
        with self.assertRaises(ValueError):
            # input of the sink is taken
            self.tb.connect(self.src2, self.snk)
        with self.assertRaises(ValueError):
            # no such port
            self.tb.connect(self.src2, (self.mul, 3))
        with self.assertRaises(ValueError):
            self.tb.connect(self.src2, self.src2)
        with self.assertRaises(ValueError):
            # stream blocks cannot be connected alone
            self.tb.connect(self.mul)
        with self.assertRaises(ValueError):
            self.tb.connect()
        with self.assertRaises(ValueError):
            self.tb.connect((self.src2, 0))
        with self.assertRaises(ValueError):
            self.tb.connect(self.src2, 5)
        with self.assertRaises(ValueError):
            self.tb.msg_connect(self.msg_a, "nonexistent", self.msg_b, "in")
        with self.assertRaises(ValueError):
            self.tb.msg_connect(self.msg_a, "out")
        with self.assertRaises(TypeError):
            self.tb.msg_connect(self.msg_a, "out", self.msg_b, pmt.intern("in"))
        self.assertEqual([(self.src, 0, self.snk, 0)], self.tb.connections())
        self.assertEqual([], self.tb.msg_connections())
        self.assert_same_objects([self.src, self.snk], self.tb.blocks())

    def test_012_partly_failed_chain(self):
        with self.assertRaises(ValueError):
            self.tb.connect(self.src, self.mul, (self.add, 2), self.snk)
        # the first link was made, and is known
        self.assertEqual([(self.src, 0, self.mul, 0)], self.tb.connections())
        self.assert_same_objects([self.src, self.mul], self.tb.blocks())
        self.tb.disconnect(self.src, self.mul)
        self.assertEqual([], self.tb.connections())

    def test_013_disconnect_all(self):
        self.tb.connect(self.src, self.mul, self.snk)
        self.tb.connect(self.msg_c)
        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        self.assertIsNone(self.tb.disconnect_all())
        self.assertEqual([], self.tb.connections())
        # as in the C++ flowgraph, message connections stay
        self.assertEqual([(self.msg_a, "out", self.msg_b, "in")], self.tb.msg_connections())
        self.assert_same_objects([self.msg_a, self.msg_b], self.tb.blocks())
        with self.assertRaises(RuntimeError):
            self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.src, self.mul)
        # everything can be connected anew
        self.tb.connect(self.src, self.mul, self.snk)
        self.tb.connect(self.msg_c)
        self.assertEqual(2, len(self.tb.connections()))
        self.tb.msg_disconnect(self.msg_a, "out", self.msg_b, "in")
        self.assert_same_objects([self.src, self.mul, self.snk, self.msg_c], self.tb.blocks())

    def test_014_msg_connect_both_forms(self):
        self.assertIsNone(self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in"))
        self.assertIsNone(self.tb.msg_connect((self.msg_b, "out"), (self.msg_c, "in")))
        self.tb.msg_connect(self.msg_a, pmt.intern("out"), self.msg_c, pmt.intern("in2"))
        conns = self.tb.msg_connections()
        self.assertEqual(3, len(conns))
        self.assertEqual((self.msg_a, "out", self.msg_b, "in"), conns[0])
        self.assertEqual((self.msg_b, "out", self.msg_c, "in"), conns[1])
        self.assertIs(self.msg_a, conns[2].src)
        self.assertIs(self.msg_c, conns[2].dst)
        # ports are kept as they were passed
        self.assertTrue(pmt.equal(pmt.intern("out"), conns[2].src_port))
        self.assertTrue(pmt.equal(pmt.intern("in2"), conns[2].dst_port))
        self.assertEqual([], self.tb.connections())
        self.assert_same_objects([self.msg_a, self.msg_b, self.msg_c], self.tb.blocks())

        self.assertIsNone(self.tb.msg_disconnect((self.msg_a, "out"), (self.msg_b, "in")))
        self.assertIsNone(self.tb.msg_disconnect(self.msg_b, "out", self.msg_c, "in"))
        self.assertEqual(1, len(self.tb.msg_connections()))
        self.assert_same_objects([self.msg_a, self.msg_c], self.tb.blocks())

    def test_015_msg_disconnect_string_or_pmt(self):
        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in")
        self.tb.msg_connect(self.msg_a, "out", self.msg_b, "in2")
        self.tb.msg_connect(self.msg_b, pmt.intern("out"), self.msg_c, pmt.intern("in"))
        self.tb.msg_disconnect(self.msg_a, pmt.intern("out"), self.msg_b.to_basic_block(), pmt.intern("in2"))
        self.assertEqual(2, len(self.tb.msg_connections()))
        self.assertEqual((self.msg_a, "out", self.msg_b, "in"), self.tb.msg_connections()[0])
        self.tb.msg_disconnect(self.msg_b, "out", self.msg_c, "in")
        self.assertEqual([(self.msg_a, "out", self.msg_b, "in")], self.tb.msg_connections())
        self.assert_same_objects([self.msg_a, self.msg_b], self.tb.blocks())

    def test_016_disconnect_block_with_message_connection(self):
        # msg_connect also puts its blocks on the C++ list that connect(block) uses. For such a block,
        # disconnect(block) only takes it off that list, and leaves the stream connections alone.
        blk = msg_multiply_const()
        self.tb.msg_connect(self.msg_a, "out", blk, "in")
        self.tb.connect(self.src, blk, self.snk)
        self.tb.disconnect(blk)
        self.assertEqual([(self.src, 0, blk, 0), (blk, 0, self.snk, 0)], self.tb.connections())
        self.assertEqual(1, len(self.tb.msg_connections()))
        # now it is off the list, so this removes its stream connections
        self.tb.disconnect(blk)
        self.assertEqual([], self.tb.connections())
        self.assert_same_objects([self.msg_a, blk], self.tb.blocks())
        with self.assertRaises(ValueError):
            self.tb.disconnect(self.src, blk)
        with self.assertRaises(ValueError):
            self.tb.disconnect(blk, self.snk)

        # a msg_connect that fails on its ports has put the blocks on that list all the same
        blk2 = msg_multiply_const()
        with self.assertRaises(ValueError):
            self.tb.msg_connect(self.msg_b, "nonexistent", blk2, "in")
        self.tb.connect(self.src, blk2, self.snk)
        self.tb.disconnect(blk2)
        self.assertEqual([(self.src, 0, blk2, 0), (blk2, 0, self.snk, 0)], self.tb.connections())
        self.tb.disconnect(self.src, blk2, self.snk)
        self.assertEqual([], self.tb.connections())

    def test_017_hier_block(self):
        hier = scale_hier()
        self.assertEqual([(hier, 0, hier.first, 0),
                          (hier.first, 0, hier.second, 0),
                          (hier.second, 0, hier, 0)], hier.connections())
        self.assertIs(hier, hier.connections()[0].src)
        self.assertIs(hier, hier.connections()[2].dst)
        self.assertEqual([(hier, "msg_in", hier.msg, "in")], hier.msg_connections())
        self.assertIs(hier, hier.msg_connections()[0].src)
        # the hier block itself is not one of its blocks
        self.assert_same_objects([hier.first, hier.second, hier.msg], hier.blocks())

        # disconnect(block) leaves the connections to the external ports
        hier.disconnect(hier.first)
        self.assertEqual([(hier, 0, hier.first, 0), (hier.second, 0, hier, 0)], hier.connections())
        hier.disconnect(hier, hier.first)
        hier.disconnect(hier.second, hier)
        self.assertEqual([], hier.connections())
        self.assert_same_objects([hier.msg], hier.blocks())
        hier.connect(hier, hier.first, hier)
        hier.disconnect_all()
        self.assertEqual([], hier.connections())
        self.assertEqual(1, len(hier.msg_connections()))
        hier.connect(hier, hier.second, hier)
        self.assertEqual([(hier, 0, hier.second, 0), (hier.second, 0, hier, 0)], hier.connections())

    def test_018_nested_hier_block_is_one_block(self):
        hier = scale_hier()
        self.tb.connect(self.src, hier, self.snk)
        self.tb.msg_connect(self.msg_a, "out", hier, "msg_in")
        self.assertEqual([(self.src, 0, hier, 0), (hier, 0, self.snk, 0)], self.tb.connections())
        self.assertEqual([(self.msg_a, "out", hier, "msg_in")], self.tb.msg_connections())
        self.assert_same_objects([self.src, hier, self.snk, self.msg_a], self.tb.blocks())
        # the inside of the hier block is its own business
        self.assertEqual(3, len(hier.connections()))
        self.assertEqual(3, len(hier.blocks()))

    def test_019_top_block_subclass(self):
        tb = counting_top_block()
        self.assertEqual(1, tb.connect_calls)
        self.assertEqual([(tb.src, 0, tb.snk, 0)], tb.connections())
        self.assert_same_objects([tb.src, tb.snk], tb.blocks())
        tb.disconnect(tb.src, tb.snk)
        self.assertIsNone(tb.connect(tb.src, self.mul, tb.snk))
        self.assertEqual(2, tb.connect_calls)
        self.assertEqual([(tb.src, 0, self.mul, 0), (self.mul, 0, tb.snk, 0)], tb.connections())

    def test_020_references(self):
        import sys
        blk = msg_block()
        before = sys.getrefcount(blk)
        self.tb.connect(blk)
        self.tb.msg_connect(self.msg_a, "out", blk, "in")
        self.assertGreater(sys.getrefcount(blk), before)
        self.tb.msg_disconnect(self.msg_a, "out", blk, "in")
        self.tb.disconnect(blk)
        self.assertEqual(before, sys.getrefcount(blk))

    def test_021_run_after_reconnect(self):
        data = [float(x) for x in range(1000)]
        src = vector_source(data)
        hier = scale_hier(2.0)
        self.tb.connect(src, self.mul, self.snk)
        self.tb.disconnect(self.mul, self.snk)
        self.tb.disconnect(src, self.mul)
        self.tb.connect(src, hier, self.snk2)
        self.assertEqual([(src, 0, hier, 0), (hier, 0, self.snk2, 0)], self.tb.connections())
        self.assert_same_objects([src, hier, self.snk2], self.tb.blocks())
        self.tb.run()
        self.assertEqual([], self.snk.data)
        self.assertEqual([2.0 * x for x in data], self.snk2.data)
        self.assertEqual(2, len(self.tb.connections()))

    def test_022_error_messages_name_the_method(self):
        # The messages of connect() and disconnect() are the same as before connections were recorded
        with self.assertRaises(ValueError) as ctx:
            self.tb.connect()
        self.assertEqual(str(ctx.exception), "At least one block required for connect")
        with self.assertRaises(ValueError) as ctx:
            self.tb.disconnect()
        self.assertEqual(str(ctx.exception), "At least one block required for disconnect")
        with self.assertRaises(ValueError) as ctx:
            self.tb.connect((5, 0))
        self.assertEqual(str(ctx.exception), "At least two endpoints required for connect")
        with self.assertRaises(ValueError) as ctx:
            self.tb.disconnect((5, 0))
        self.assertEqual(str(ctx.exception), "At least two endpoints required for disconnect")


if __name__ == '__main__':
    gr_unittest.run(test_connections)
