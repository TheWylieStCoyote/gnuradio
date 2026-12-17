#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# gr.to_vector and gr.to_stream in connect(), with the gr-blocks blocks
# they stand for. What needs no gr-blocks is tested in the runtime,
# qa_adapters.py.

import gc

import numpy as np

from gnuradio import gr, gr_unittest, blocks


class py_vector_source(gr.sync_block):
    """A Python block: the type of its items is known to connect()."""

    def __init__(self, rows, item=(np.complex64, 4)):
        gr.sync_block.__init__(self, 'py_vector_source', in_sig=None, out_sig=[item])
        self.rows = rows

    def work(self, input_items, output_items):
        if self.rows is None:
            return -1
        output_items[0][:len(self.rows)] = self.rows
        produced, self.rows = len(self.rows), None
        return produced


class test_connect_adapters(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def raises(self, exception, text, func, *args):
        with self.assertRaises(exception) as caught:
            func(*args)
        self.assertIs(type(caught.exception), exception)
        self.assertIn(text, str(caught.exception))

    def connected(self, src, dst):
        try:
            self.tb.disconnect(src, dst)
        except ValueError:
            return False
        self.tb.connect(src, dst)
        return True

    def test_001_to_vector(self):
        data = [complex(i, -i) for i in range(32)]
        src = blocks.vector_source_c(data, False)
        snk = blocks.vector_sink_c(8)
        adapter = gr.to_vector(8)
        self.tb.connect(src, adapter, snk)
        self.assertIsInstance(adapter.block, blocks.stream_to_vector)
        self.assertEqual(repr(adapter), "<gr.to_vector(8), resolved: blocks.stream_to_vector(8, 8)>")
        self.assertEqual(adapter.output_signature().sizeof_stream_item(0), 64)
        self.tb.run()
        self.assertEqual(snk.data(), data)
        self.assertEqual(snk.nitems_read(0), 4)

    def test_002_to_stream_from_the_input_after_it(self):
        # C++ blocks on both sides: only item sizes are known
        data = [float(i) for i in range(40)]
        src = blocks.vector_source_f(data, False, 8)
        snk = blocks.vector_sink_f()
        adapter = gr.to_stream()
        self.tb.connect(src, adapter, snk)
        self.assertIsInstance(adapter.block, blocks.vector_to_stream)
        self.assertEqual(repr(adapter), "<gr.to_stream(), resolved: blocks.vector_to_stream(4, 8)>")
        self.tb.run()
        self.assertEqual(snk.data(), data)
        self.assertEqual(snk.nitems_read(0), 40)

    def test_003_chain_with_both(self):
        # as in connect(src, gr.to_vector(1024), fft, gr.to_stream(), sink);
        # the adapters are not kept by the caller
        data = [complex(i, 1) for i in range(64)]
        scale = [1, 2, 3, 4, 5, 6, 7, 8]
        src = blocks.vector_source_c(data, False)
        mult = blocks.multiply_const_vcc(scale)
        snk = blocks.vector_sink_c()
        self.tb.connect(src, gr.to_vector(8), mult, gr.to_stream(), snk)
        gc.collect()
        self.tb.run()
        self.assertEqual(snk.data(), [x * scale[i % 8] for i, x in enumerate(data)])

    def test_004_to_stream_from_the_type_before_it(self):
        rows = np.arange(12, dtype=np.complex64).reshape(3, 4)
        src = py_vector_source(rows)
        snk = blocks.vector_sink_c()
        adapter = gr.to_stream()
        self.tb.connect(src, adapter, snk)
        self.assertEqual(repr(adapter), "<gr.to_stream(), resolved: blocks.vector_to_stream(8, 4)>")
        self.tb.run()
        self.assertEqual(snk.data(), [complex(i) for i in range(12)])

    def test_005_to_stream_into_shorter_vectors(self):
        data = [float(i) for i in range(48)]
        # between C++ blocks the size of the next input is the element
        src = blocks.vector_source_f(data, False, 8)
        snk = blocks.vector_sink_f(2)
        adapter = gr.to_stream()
        self.tb.connect(src, adapter, snk)
        self.assertEqual(repr(adapter), "<gr.to_stream(), resolved: blocks.vector_to_stream(8, 4)>")
        # after a Python block an element is one sample, unless it is given
        rows = np.arange(16, dtype=np.complex64).reshape(2, 8)
        py_src = py_vector_source(rows, (np.complex64, 8))
        py_snk = blocks.vector_sink_c(2)
        self.raises(ValueError, "makes items of 8 bytes (one complex64), but input 0 of vector_sink_c "
                    "'vector_sink' expects 16 bytes per item. To split each item into pieces of 16 bytes, give "
                    "the size: gr.to_stream(16)", self.tb.connect, py_src, gr.to_stream(), py_snk)
        self.assertFalse(self.connected(py_src, py_snk))
        self.tb.connect(py_src, gr.to_stream((np.complex64, 2)), py_snk)
        self.tb.run()
        self.assertEqual(snk.data(), data)
        self.assertEqual(snk.nitems_read(0), 24)
        self.assertEqual(py_snk.data(), [complex(i) for i in range(16)])
        self.assertEqual(py_snk.nitems_read(0), 8)

    def test_006_to_vector_joins_vectors(self):
        data = [i % 256 for i in range(60)]
        src = blocks.vector_source_b(data, False, 2)
        snk = blocks.vector_sink_b(6)
        adapter = gr.to_vector(3)
        self.tb.connect(src, adapter, snk)
        self.assertEqual(repr(adapter), "<gr.to_vector(3), resolved: blocks.stream_to_vector(2, 3)>")
        self.tb.run()
        self.assertEqual(snk.data(), data)
        self.assertEqual(snk.nitems_read(0), 10)

    def test_007_given_items(self):
        data = [i for i in range(24)]
        src = blocks.vector_source_s(data, False)
        mid = blocks.vector_to_stream(gr.sizeof_short, 4)
        snk = blocks.vector_sink_s(2)
        self.tb.connect(src, gr.to_vector(4, np.int16), mid, gr.to_vector(2, gr.sizeof_short), snk)
        self.tb.run()
        self.assertEqual(snk.data(), data)
        self.raises(ValueError, "connect: gr.to_vector(4, numpy.int32) was given items of 4 bytes, but it "
                    "follows output 0 of vector_source_s 'vector_source', which is 2 bytes per item",
                    self.tb.connect, blocks.vector_source_s(data, False), gr.to_vector(4, np.int32),
                    blocks.vector_sink_i(2))

    def test_008_one(self):
        data = [float(i) for i in range(10)]
        src = blocks.vector_source_f(data, False)
        mid = blocks.multiply_const_vff([3])
        snk = blocks.vector_sink_f()
        self.tb.connect(src, gr.to_vector(1), mid, gr.to_stream(np.float32), snk)
        self.tb.run()
        self.assertEqual(snk.data(), [3 * x for x in data])

    def test_009_errors_before_anything_is_connected(self):
        src = blocks.vector_source_c([0] * 8, False)
        mult = blocks.multiply_const_vcc([1] * 4)
        snk = blocks.vector_sink_f(3)
        a, b = gr.to_vector(4), gr.to_stream()
        self.raises(ValueError, "connect: gr.to_stream() is between output 0 of multiply_const_vcc "
                    "'multiply_const_vcc', which is 32 bytes per item, and input 0 of vector_sink_f "
                    "'vector_sink', which expects 12 bytes per item: 32 bytes are not a whole number of items "
                    "of 12 bytes", self.tb.connect, src, a, mult, b, snk)
        self.assertFalse(a.resolved)
        self.assertFalse(b.resolved)
        self.assertIsNone(a.block)
        self.assertFalse(self.connected(src, mult))
        self.raises(ValueError, "connect: gr.to_vector(3) after output 0 of vector_source_c 'vector_source', "
                    "which is 8 bytes per item, makes items of 24 bytes (3 x 8), but input 0 of "
                    "multiply_const_vcc 'multiply_const_vcc' expects 32 bytes per item",
                    self.tb.connect, src, gr.to_vector(3), mult)

    def test_010_adapter_is_its_block(self):
        data = [complex(i) for i in range(16)]
        src = blocks.vector_source_c(data, False)
        snk = blocks.vector_sink_c(4)
        other = blocks.vector_sink_c(4)
        adapter = gr.to_vector(4)
        self.tb.connect(src, adapter, snk)
        block = adapter.block
        self.assertEqual(adapter.to_basic_block().unique_id(), block.to_basic_block().unique_id())
        self.assertEqual(adapter.name(), 'stream_to_vector')
        self.assertEqual(gr.stream_port_of((adapter, 0), 'output').itemsize, 32)

        # later calls with the same object mean the same block
        self.tb.disconnect(src, adapter, snk)
        self.assertFalse(self.connected(src, block))
        self.assertFalse(self.connected(block, snk))
        self.tb.connect(src, (adapter, 0))
        self.tb.connect(adapter, other)
        self.assertIs(adapter.block, block)
        self.assertTrue(self.connected(src, block))
        self.assertTrue(self.connected(block, other))
        self.tb.run()
        self.assertEqual(other.data(), data)
        self.assertEqual(snk.data(), [])

        self.tb.disconnect_all()
        self.assertFalse(self.connected(src, adapter))
        src2 = blocks.vector_source_c(data[:8], False)
        self.tb.connect(src2, adapter, snk)
        self.tb.run()
        self.assertEqual(snk.data(), data[:8])
        # it has the sizes it was made with
        self.raises(gr.ItemsizeMismatchError, "itemsize mismatch", self.tb.connect, adapter, blocks.vector_sink_c(8))

    def test_011_in_a_hier_block(self):
        class scale_frames(gr.hier_block2):
            def __init__(self, scale):
                gr.hier_block2.__init__(self, 'scale_frames', gr.io_signature(1, 1, gr.sizeof_gr_complex),
                                        gr.io_signature(1, 1, gr.sizeof_gr_complex))
                self.mult = blocks.multiply_const_vcc(scale)
                self.to_vector = gr.to_vector(len(scale))
                self.connect(self, self.to_vector, self.mult, gr.to_stream(), self)

        data = [complex(i, 1) for i in range(32)]
        scale = [1, -1, 2, -2]
        src = blocks.vector_source_c(data, False)
        hier = scale_frames(scale)
        snk = blocks.vector_sink_c()
        self.assertEqual(repr(hier.to_vector), "<gr.to_vector(4), resolved: blocks.stream_to_vector(8, 4)>")
        self.tb.connect(src, hier, snk)
        self.tb.run()
        self.assertEqual(snk.data(), [x * scale[i % 4] for i, x in enumerate(data)])

    def test_012_around_a_hier_block(self):
        # a hier block as neighbour: its signature gives the sizes
        class frames(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'frames', gr.io_signature(1, 1, 4 * gr.sizeof_float),
                                        gr.io_signature(1, 1, 4 * gr.sizeof_float))
                self.mult = blocks.multiply_const_vff([2, 2, 2, 2])
                self.connect(self, self.mult, self)

        data = [float(i) for i in range(20)]
        src = blocks.vector_source_f(data, False)
        snk = blocks.vector_sink_f()
        self.tb.connect(src, gr.to_vector(4), frames(), gr.to_stream(), snk)
        self.tb.run()
        self.assertEqual(snk.data(), [2 * x for x in data])


if __name__ == '__main__':
    gr_unittest.run(test_connect_adapters)
