#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import gc

import numpy
import pmt

from gnuradio import gr, gr_unittest


class source(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "source", None, [numpy.float32, numpy.float32])
        self.message_port_register_out(pmt.intern("out"))
        self.message_port_register_out(pmt.intern("other"))

    def work(self, input_items, output_items):
        return -1


class sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "sink", [numpy.float32, numpy.float32], None)
        self.message_port_register_in(pmt.intern("in"))

    def work(self, input_items, output_items):
        return len(input_items[0])


class test_edge_equality(gr_unittest.TestCase):

    def setUp(self):
        # The Python blocks are kept alive for the whole test
        self.py_src, self.py_snk, self.py_snk2 = source(), sink(), sink()
        self.src = self.py_src.to_basic_block()
        self.snk = self.py_snk.to_basic_block()
        self.snk2 = self.py_snk2.to_basic_block()

    def tearDown(self):
        self.src = self.snk = self.snk2 = None
        self.py_src = self.py_snk = self.py_snk2 = None

    def assert_equal_pair(self, a, b):
        self.assertIsNot(a, b)
        self.assertTrue(a == b)
        self.assertTrue(b == a)
        self.assertFalse(a != b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b}), 1)
        self.assertEqual({a: 1}[b], 1)

    def assert_different(self, a, b):
        self.assertFalse(a == b)
        self.assertFalse(b == a)
        self.assertTrue(a != b)
        self.assertEqual(len({a, b}), 2)

    def assert_other_types(self, a):
        for other in (5, None, "x", (self.src, 0), self.src, object()):
            self.assertIs(a.__eq__(other), NotImplemented)
            self.assertIs(a.__ne__(other), NotImplemented)
            self.assertFalse(a == other)
            self.assertFalse(other == a)
            self.assertTrue(a != other)
            self.assertNotIn(a, [other])
        with self.assertRaises(TypeError):
            a < a
        self.assertTrue(a == a)
        self.assertEqual(hash(a), hash(a))

    def test_001_endpoint(self):
        a = gr.endpoint(self.src, 0)
        self.assert_equal_pair(a, gr.endpoint(self.src, 0))
        self.assert_equal_pair(a, gr.endpoint(a))
        self.assert_different(a, gr.endpoint(self.src, 1))
        self.assert_different(a, gr.endpoint(self.snk, 0))
        # Two blocks of the same class and name are still two blocks
        self.assert_different(gr.endpoint(self.snk, 0), gr.endpoint(self.snk2, 0))
        self.assert_other_types(a)

    def test_002_msg_endpoint(self):
        a = gr.msg_endpoint(self.src, pmt.intern("out"))
        self.assert_equal_pair(a, gr.msg_endpoint(self.src, pmt.intern("out")))
        # Another symbol object with the same name is the same port
        self.assert_equal_pair(a, gr.msg_endpoint(self.src, pmt.string_to_symbol("out")))
        self.assert_equal_pair(a, gr.msg_endpoint(a))
        self.assert_different(a, gr.msg_endpoint(self.src, pmt.intern("other")))
        self.assert_different(a, gr.msg_endpoint(self.snk, pmt.intern("out")))
        self.assert_other_types(a)

    def test_003_msg_endpoint_is_hier_not_compared(self):
        # msg_endpoint::operator== in C++ ignores the is_hier flag
        a = gr.msg_endpoint(self.src, pmt.intern("out"), False)
        b = gr.msg_endpoint(self.src, pmt.intern("out"), True)
        self.assert_equal_pair(a, b)
        before = hash(a)
        a.set_hier(True)
        self.assertEqual(hash(a), before)
        self.assert_equal_pair(a, b)

    def test_004_endpoint_kinds_do_not_mix(self):
        a = gr.endpoint(self.src, 0)
        m = gr.msg_endpoint(self.src, pmt.intern("out"))
        self.assertFalse(a == m)
        self.assertTrue(a != m)
        self.assertFalse(gr.edge(a, gr.endpoint(self.snk, 0)) == a)
        self.assertFalse(gr.edge() == gr.msg_edge())

    def test_005_edge(self):
        a, b = gr.endpoint(self.src, 0), gr.endpoint(self.snk, 0)
        e = gr.edge(a, b)
        self.assert_equal_pair(e, gr.edge(gr.endpoint(self.src, 0), gr.endpoint(self.snk, 0)))
        self.assert_equal_pair(e, gr.edge(e))
        self.assert_different(e, gr.edge(b, a))
        self.assert_different(e, gr.edge(a, gr.endpoint(self.snk, 1)))
        self.assert_different(e, gr.edge(gr.endpoint(self.src, 1), b))
        self.assert_different(e, gr.edge(a, gr.endpoint(self.snk2, 0)))
        self.assert_other_types(e)

    def test_006_msg_edge(self):
        a = gr.msg_endpoint(self.src, pmt.intern("out"))
        b = gr.msg_endpoint(self.snk, pmt.intern("in"))
        e = gr.msg_edge(a, b)
        self.assert_equal_pair(e, gr.msg_edge(gr.msg_endpoint(self.src, pmt.intern("out")),
                                              gr.msg_endpoint(self.snk, pmt.intern("in"))))
        self.assert_equal_pair(e, gr.msg_edge(e))
        self.assert_different(e, gr.msg_edge(b, a))
        self.assert_different(e, gr.msg_edge(gr.msg_endpoint(self.src, pmt.intern("other")), b))
        self.assert_different(e, gr.msg_edge(a, gr.msg_endpoint(self.snk2, pmt.intern("in"))))
        self.assert_other_types(e)

    def test_007_edges_of_a_flowgraph(self):
        fg = gr.make_flowgraph()
        fg.connect(self.src, 0, self.snk, 0)
        fg.connect(self.src, 1, self.snk, 1)
        fg.connect(gr.msg_endpoint(self.src, pmt.intern("out")),
                   gr.msg_endpoint(self.snk, pmt.intern("in")))

        e = gr.edge(gr.endpoint(self.src, 0), gr.endpoint(self.snk, 0))
        self.assertIn(e, fg.edges())
        self.assertEqual(fg.edges().index(e), 0)
        self.assertNotIn(gr.edge(gr.endpoint(self.src, 0), gr.endpoint(self.snk, 1)), fg.edges())
        self.assertEqual(fg.edges(), fg.edges())
        self.assertEqual(set(fg.edges()), {e, gr.edge(gr.endpoint(self.src, 1), gr.endpoint(self.snk, 1))})
        # Every call makes new Python objects for the same connections
        self.assertEqual(len(set(fg.edges() + fg.edges())), 2)

        m = gr.msg_edge(gr.msg_endpoint(self.src, pmt.intern("out")),
                        gr.msg_endpoint(self.snk, pmt.intern("in")))
        self.assertIn(m, fg.msg_edges())
        self.assertEqual(set(fg.msg_edges()), {m})
        self.assertIn(gr.endpoint(self.src, 1), {x.src() for x in fg.edges()})

    def test_008_new_wrappers_of_the_same_block(self):
        a = gr.endpoint(self.src, 0)
        self.assert_equal_pair(a, gr.endpoint(a.block(), 0))
        self.assert_equal_pair(a, gr.endpoint(self.py_src.to_basic_block(), 0))
        # The gateway object and the basic_block it converts to are one block
        self.assert_equal_pair(a, gr.endpoint(self.py_src.gateway, 0))

        # The hash depends on the C++ block, not on the Python object that
        # wraps it: it is the same after that wrapper has been replaced
        before = hash(a)
        self.src = None
        gc.collect()
        self.src = self.py_src.to_basic_block()
        self.assertEqual(hash(gr.endpoint(self.src, 0)), before)
        self.assert_equal_pair(a, gr.endpoint(self.src, 0))

    def test_009_default_constructed(self):
        for cls in (gr.endpoint, gr.msg_endpoint, gr.edge, gr.msg_edge):
            self.assert_equal_pair(cls(), cls())
        self.assert_different(gr.endpoint(), gr.endpoint(self.src, 0))
        self.assert_different(gr.msg_endpoint(), gr.msg_endpoint(self.src, pmt.intern("out")))
        self.assert_different(gr.edge(), gr.edge(gr.endpoint(self.src, 0), gr.endpoint(self.snk, 0)))

    def test_010_port_that_is_not_a_symbol(self):
        # Not usable in a flowgraph, but comparing and hashing must not fail
        none_port = gr.msg_endpoint(self.src, None)
        self.assert_equal_pair(none_port, gr.msg_endpoint(self.src, None))
        self.assert_different(none_port, gr.msg_endpoint(self.src, pmt.intern("out")))
        self.assert_different(gr.msg_endpoint(self.src, pmt.intern("out")), none_port)
        self.assert_equal_pair(gr.msg_endpoint(self.src, pmt.from_long(3)),
                               gr.msg_endpoint(self.src, pmt.from_long(3)))
        self.assert_different(gr.msg_endpoint(self.src, pmt.from_long(3)),
                              gr.msg_endpoint(self.src, pmt.from_long(4)))


if __name__ == '__main__':
    gr_unittest.run(test_edge_equality)
