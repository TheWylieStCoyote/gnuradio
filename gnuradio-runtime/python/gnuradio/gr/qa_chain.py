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
import sys

import numpy

from gnuradio import gr, gr_unittest

N_ITEMS = 1000


class ramp_source(gr.sync_block):
    """Produce 0, 1, ..., nitems - 1, then finish."""

    def __init__(self, nitems=N_ITEMS, dtype=numpy.float32):
        gr.sync_block.__init__(self, "ramp_source", None, [dtype])
        self.nitems = nitems
        self.sent = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), self.nitems - self.sent)
        if n == 0:
            return -1
        out[:n] = numpy.arange(self.sent, self.sent + n).reshape((n,) + out.shape[1:])
        self.sent += n
        return n


class vector_ramp_source(gr.sync_block):
    """Produce nitems vectors of length vlen; vector k holds k in all elements."""

    def __init__(self, vlen, nitems=N_ITEMS):
        gr.sync_block.__init__(self, "vector_ramp_source", None, [(numpy.float32, vlen)])
        self.nitems = nitems
        self.sent = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), self.nitems - self.sent)
        if n == 0:
            return -1
        out[:n] = numpy.arange(self.sent, self.sent + n)[:, numpy.newaxis]
        self.sent += n
        return n


class scale(gr.sync_block):
    """Multiply by a constant."""

    def __init__(self, factor, dtype=numpy.float32):
        gr.sync_block.__init__(self, "scale", [dtype], [dtype])
        self.factor = factor

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.factor
        return len(output_items[0])


class add2(gr.sync_block):
    """Add two inputs."""

    def __init__(self):
        gr.sync_block.__init__(self, "add2", [numpy.float32, numpy.float32], [numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] + input_items[1]
        return len(output_items[0])


class split2(gr.sync_block):
    """Copy the input to the first output and its negative to the second."""

    def __init__(self):
        gr.sync_block.__init__(self, "split2", [numpy.float32], [numpy.float32, numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        output_items[1][:] = -input_items[0]
        return len(output_items[0])


class vector_sum(gr.sync_block):
    """Sum the elements of each input vector."""

    def __init__(self, vlen):
        gr.sync_block.__init__(self, "vector_sum", [(numpy.float32, vlen)], [numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0].sum(axis=1)
        return len(output_items[0])


class float_to_complex(gr.sync_block):
    """Convert float to complex with the same value in both parts."""

    def __init__(self):
        gr.sync_block.__init__(self, "float_to_complex", [numpy.float32], [numpy.complex64])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * (1 + 1j)
        return len(output_items[0])


class variable_ports(gr.sync_block):
    """A block with min_ports to unlimited inputs and outputs; copies port 0."""

    def __init__(self, min_ports):
        gr.sync_block.__init__(self, "variable_ports",
                               gr.py_io_signature(min_ports, -1, [numpy.float32]),
                               gr.py_io_signature(min_ports, -1, [numpy.float32]))

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class collect_sink(gr.sync_block):
    """Append everything received to the list `data`."""

    def __init__(self, dtype=numpy.float32, data=None):
        gr.sync_block.__init__(self, "collect_sink", [dtype], None)
        self.data = [] if data is None else data

    def work(self, input_items, output_items):
        self.data.extend(input_items[0].tolist())
        return len(input_items[0])


def signature(sig):
    """Return (min_streams, max_streams, [item sizes]) of an io_signature."""
    return (sig.min_streams(), sig.max_streams(),
            [sig.sizeof_stream_item(i) for i in range(sig.min_streams())])


RAMP = list(range(N_ITEMS))


class test_chain(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def test_001_type_and_name(self):
        a, b = scale(2), scale(3)
        c = gr.chain("my_chain", a, b)
        self.assertIs(type(c), gr.hier_block2)
        self.assertEqual(c.name(), "my_chain")

    def test_002_signature_one_in_one_out(self):
        a, b = scale(2), scale(3)
        c = gr.chain("c", a, b)
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))

    def test_003_blocks_attribute(self):
        a, b, c = scale(2), scale(3), scale(4)
        ch = gr.chain("c", a, b, c)
        self.assertIsInstance(ch._chain_blocks, tuple)
        self.assertEqual(len(ch._chain_blocks), 3)
        for got, expected in zip(ch._chain_blocks, (a, b, c)):
            self.assertIs(got, expected)

    def test_004_two_blocks(self):
        src, a, b, snk = ramp_source(), scale(2), scale(3), collect_sink()
        c = gr.chain("c", a, b)
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [6.0 * x for x in RAMP])

    def test_005_three_blocks(self):
        src, a, b, c, snk = ramp_source(), scale(2), scale(3), scale(0.5), collect_sink()
        ch = gr.chain("c", a, b, c)
        self.tb.connect(src, ch, snk)
        self.tb.run()
        self.assertEqual(snk.data, [3.0 * x for x in RAMP])

    def test_006_one_block(self):
        src, a, snk = ramp_source(), scale(2), collect_sink()
        c = gr.chain("c", a)
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * x for x in RAMP])

    def test_007_starts_with_source(self):
        src, a, snk = ramp_source(), scale(2), collect_sink()
        c = gr.chain("c", src, a)
        self.assertEqual(signature(c.input_signature()), (0, 0, []))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * x for x in RAMP])

    def test_008_ends_with_sink(self):
        src, a, snk = ramp_source(), scale(2), collect_sink()
        c = gr.chain("c", a, snk)
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (0, 0, []))
        self.tb.connect(src, c)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * x for x in RAMP])

    def test_009_source_to_sink(self):
        # No external ports at all, also with a single block that has none.
        src, a, snk = ramp_source(), scale(2), collect_sink()
        c = gr.chain("c", src, a, snk)
        self.assertEqual(signature(c.input_signature()), (0, 0, []))
        self.assertEqual(signature(c.output_signature()), (0, 0, []))
        self.tb.connect(c)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * x for x in RAMP])

    def test_010_two_inputs(self):
        src0, src1, add, a, snk = ramp_source(), ramp_source(), add2(), scale(2), collect_sink()
        c = gr.chain("c", add, a)
        self.assertEqual(signature(c.input_signature()), (2, 2, [gr.sizeof_float] * 2))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src0, (c, 0))
        self.tb.connect(src1, (c, 1))
        self.tb.connect(c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [4.0 * x for x in RAMP])

    def test_011_two_outputs(self):
        src, a, split, snk0, snk1 = ramp_source(), scale(2), split2(), collect_sink(), collect_sink()
        c = gr.chain("c", a, split)
        self.assertEqual(signature(c.output_signature()), (2, 2, [gr.sizeof_float] * 2))
        self.tb.connect(src, c, snk0)
        self.tb.connect((c, 1), snk1)
        self.tb.run()
        self.assertEqual(snk0.data, [2.0 * x for x in RAMP])
        self.assertEqual(snk1.data, [-2.0 * x for x in RAMP])

    def test_012_vector_port(self):
        vlen = 4
        src, vsum, a, snk = vector_ramp_source(vlen), vector_sum(vlen), scale(2), collect_sink()
        c = gr.chain("c", vsum, a)
        self.assertEqual(signature(c.input_signature()), (1, 1, [vlen * gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * vlen * x for x in RAMP])

    def test_013_different_item_types(self):
        src, a, conv, b = ramp_source(), scale(2), float_to_complex(), scale(1j, numpy.complex64)
        snk = collect_sink(numpy.complex64)
        c = gr.chain("c", a, conv, b)
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_gr_complex]))
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [complex(-2 * x, 2 * x) for x in RAMP])

    def test_014_variable_ports(self):
        # 1 to unlimited ports: the chain exposes the minimum, one port.
        src, var, snk = ramp_source(), variable_ports(1), collect_sink()
        c = gr.chain("c", var)
        self.assertEqual(signature(var.input_signature())[:2], (1, -1))
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, RAMP)

    def test_015_optional_ports(self):
        # 0 to unlimited ports: a port is allowed, so the chain exposes one.
        src, var, snk = ramp_source(), variable_ports(0), collect_sink()
        c = gr.chain("c", var)
        self.assertEqual(signature(var.input_signature())[:2], (0, -1))
        self.assertEqual(signature(c.input_signature()), (1, 1, [gr.sizeof_float]))
        self.assertEqual(signature(c.output_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, RAMP)

    def test_016_nested_chain(self):
        src, a, b, c, snk = ramp_source(), scale(2), scale(3), scale(5), collect_sink()
        inner = gr.chain("inner", a, b)
        outer = gr.chain("outer", inner, c)
        self.assertIs(outer._chain_blocks[0], inner)
        self.assertEqual(signature(outer.input_signature()), (1, 1, [gr.sizeof_float]))
        self.tb.connect(src, outer, snk)
        self.tb.run()
        self.assertEqual(snk.data, [30.0 * x for x in RAMP])

    def test_017_hier_block_in_chain(self):
        class doubler(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "doubler",
                                        gr.io_signature(1, 1, gr.sizeof_float),
                                        gr.io_signature(1, 1, gr.sizeof_float))
                self.scale = scale(2)
                self.connect(self, self.scale, self)

        src, a, hier, snk = ramp_source(), scale(3), doubler(), collect_sink()
        c = gr.chain("c", a, hier)
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [6.0 * x for x in RAMP])

    def test_018_keeps_blocks_alive(self):
        data = []

        def make():
            return gr.chain("c", ramp_source(), gr.chain("inner", scale(2), scale(3)),
                            collect_sink(data=data))

        c = make()
        gc.collect()
        self.tb.connect(c)
        self.tb.run()
        self.assertEqual(data, [6.0 * x for x in RAMP])

    def test_019_invalid_arguments(self):
        a = scale(2)
        with self.assertRaises(ValueError):
            gr.chain("c")
        with self.assertRaises(TypeError):
            gr.chain(a, a)
        with self.assertRaises(TypeError):
            gr.chain(None, a)
        with self.assertRaises(TypeError):
            gr.chain("c", a, "not a block")
        with self.assertRaises(TypeError):
            gr.chain("c", a, (a, 0))
        # Nothing was built: the block is still free to be used.
        src, snk = ramp_source(), collect_sink()
        c = gr.chain("c", a)
        self.tb.connect(src, c, snk)
        self.tb.run()
        self.assertEqual(snk.data, [2.0 * x for x in RAMP])

    def test_020_exported_names(self):
        # gr.hier_block2 is the class, so get the module from sys.modules.
        module = sys.modules["gnuradio.gr.hier_block2"]
        self.assertIs(gr.chain, module.chain)
        public = {name for name in vars(module) if not name.startswith("_")}
        self.assertIn("chain", public)
        self.assertNotIn("io_signature", public)
        self.assertFalse(hasattr(gr, "_chain_port_sizes"))
        self.assertFalse(hasattr(gr, "_io_signature"))


if __name__ == '__main__':
    gr_unittest.run(test_chain)
