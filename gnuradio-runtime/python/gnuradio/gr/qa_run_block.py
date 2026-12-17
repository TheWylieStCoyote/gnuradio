#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import importlib.util
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

HAVE_PYTEST = importlib.util.find_spec("pytest") is not None


class scale(gr.sync_block):
    """Multiplies by a factor that a message on "factor" can set."""

    def __init__(self, factor=1.0):
        gr.sync_block.__init__(self, "scale", [np.float32], [np.float32])
        self.factor = factor
        self.message_port_register_in(pmt.intern("factor"))
        self.set_msg_handler(pmt.intern("factor"), self.set_factor)

    def set_factor(self, msg):
        self.factor = pmt.to_python(msg)

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.factor
        return len(output_items[0])


class adder(gr.sync_block):
    """Adds its inputs, of which there can be any number."""

    def __init__(self, dtype=np.complex64):
        gr.sync_block.__init__(self, "adder", gr.py_io_signature(1, -1, [dtype]), [dtype])

    def work(self, input_items, output_items):
        output_items[0][:] = sum(input_items)
        return len(output_items[0])


class keep_one_in(gr.decim_block):
    def __init__(self, n):
        gr.decim_block.__init__(self, "keep_one_in", [np.int32], [np.int32], n)
        self.n = n

    def work(self, input_items, output_items):
        nout = len(output_items[0])
        output_items[0][:] = input_items[0][:nout * self.n:self.n]
        return nout


class repeat(gr.interp_block):
    def __init__(self, n):
        gr.interp_block.__init__(self, "repeat", [np.int32], [np.int32], n)
        self.n = n

    def work(self, input_items, output_items):
        nin = len(output_items[0]) // self.n
        output_items[0][:nin * self.n] = np.repeat(input_items[0][:nin], self.n)
        return nin * self.n


class drop_negative(gr.basic_block):
    """A general block: the output is shorter than the input."""

    def __init__(self):
        gr.basic_block.__init__(self, "drop_negative", [np.float32], [np.float32])

    def general_work(self, input_items, output_items):
        n = min(len(input_items[0]), len(output_items[0]))
        kept = input_items[0][:n][input_items[0][:n] >= 0]
        output_items[0][:len(kept)] = kept
        self.consume(0, n)
        return len(kept)


class vector_sum(gr.sync_block):
    """Vectors of 4 floats in; their sum and the reversed vector out."""

    def __init__(self):
        gr.sync_block.__init__(self, "vector_sum", [(np.float32, 4)], [np.float32, (np.float32, 4)])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0].sum(axis=1)
        output_items[1][:] = input_items[0][:, ::-1]
        return len(output_items[0])


class fanout(gr.sync_block):
    """Copies its input to each of its outputs, of which there can be any number."""

    def __init__(self):
        gr.sync_block.__init__(self, "fanout", [np.int8], gr.py_io_signature(1, -1, [np.int8]))

    def work(self, input_items, output_items):
        for out in output_items:
            out[:] = input_items[0]
        return len(input_items[0])


class counter(gr.sync_block):
    """A source that never ends."""

    def __init__(self):
        gr.sync_block.__init__(self, "counter", None, [np.int32, np.int32])
        self.count = 0

    def work(self, input_items, output_items):
        n = len(output_items[0])
        output_items[0][:] = np.arange(self.count, self.count + n)
        output_items[1][:] = -output_items[0]
        self.count += n
        return n


class total(gr.sync_block):
    """A sink that publishes one message per tag it sees."""

    def __init__(self):
        gr.sync_block.__init__(self, "total", [np.float32], None)
        self.total = 0.0
        self.message_port_register_out(pmt.intern("tags"))

    def work(self, input_items, output_items):
        self.total += float(input_items[0].sum())
        for tag in self.get_tags_in_window(0, 0, len(input_items[0])):
            self.message_port_pub(pmt.intern("tags"), pmt.cons(tag.key, pmt.from_uint64(tag.offset)))
        return len(input_items[0])


class tagger(gr.sync_block):
    """Copies, and tags every item that is negative."""

    def __init__(self):
        gr.sync_block.__init__(self, "tagger", [np.float32], [np.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        for index in np.flatnonzero(input_items[0] < 0):
            self.add_item_tag(0, self.nitems_written(0) + int(index), pmt.intern("neg"), pmt.PMT_T)
        return len(output_items[0])


class doubler(gr.basic_block):
    """Message only: "in" times two on "out", "other" unchanged on "copy"."""

    def __init__(self):
        gr.basic_block.__init__(self, "doubler", None, None)
        self.message_port_register_in(pmt.intern("in"))
        self.message_port_register_in(pmt.intern("other"))
        self.message_port_register_out(pmt.intern("out"))
        self.message_port_register_out(pmt.intern("copy"))
        self.set_msg_handler(pmt.intern("in"), self.handle_in)
        self.set_msg_handler(pmt.intern("other"), self.handle_other)

    def handle_in(self, msg):
        self.message_port_pub(pmt.intern("out"), pmt.from_long(2 * pmt.to_long(msg)))

    def handle_other(self, msg):
        self.message_port_pub(pmt.intern("copy"), msg)


class message_to_stream(gr.sync_block):
    """Outputs the numbers of the u8 vectors it gets as messages."""

    def __init__(self):
        gr.sync_block.__init__(self, "message_to_stream", None, [np.uint8])
        self.pending = np.zeros(0, np.uint8)
        self.message_port_register_in(pmt.intern("pdus"))
        self.set_msg_handler(pmt.intern("pdus"), self.handle)

    def handle(self, msg):
        self.pending = np.concatenate([self.pending, np.array(pmt.u8vector_elements(msg), np.uint8)])

    def work(self, input_items, output_items):
        n = min(len(output_items[0]), len(self.pending))
        output_items[0][:n] = self.pending[:n]
        self.pending = self.pending[n:]
        return n


class recorder(gr.basic_block):
    """Message-only block with an input port and nothing else."""

    def __init__(self):
        gr.basic_block.__init__(self, "recorder", None, None)
        self.received = []
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)

    def handle(self, msg):
        self.received.append(pmt.to_python(msg))


class silent(gr.basic_block):
    """Message only, no input: nothing can end it."""

    def __init__(self):
        gr.basic_block.__init__(self, "silent", None, None)
        self.message_port_register_out(pmt.intern("out"))

    def start(self):
        self.message_port_pub(pmt.intern("out"), pmt.intern("started"))
        return True


class stuck(gr.basic_block):
    """Never consumes and never produces."""

    def __init__(self):
        gr.basic_block.__init__(self, "stuck", [np.float32], [np.float32])

    def general_work(self, input_items, output_items):
        time.sleep(0.001)
        return 0


class broken(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "broken", [np.float32], [np.float32])
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)

    def handle(self, msg):
        raise KeyError("handler")

    def work(self, input_items, output_items):
        raise ZeroDivisionError("work")


class scale_hier(gr.hier_block2):
    def __init__(self, factor):
        gr.hier_block2.__init__(self, "scale_hier",
                                gr.io_signature(1, 1, gr.sizeof_float),
                                gr.io_signature(1, 1, gr.sizeof_float))
        self.message_port_register_hier_in("factor")
        self.scale = scale(factor)
        self.connect(self, self.scale, self)
        self.msg_connect(self, "factor", self.scale, "factor")


PYTEST_FILE = """
import numpy as np
from gnuradio import gr, gr_unittest

pytest_plugins = ['gnuradio.gr_pytest']


class zeros(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, 'zeros', None, [np.int32])

    def work(self, input_items, output_items):
        output_items[0][:] = 0
        return len(output_items[0])


def test_run_block(run_block):
    assert run_block is gr_unittest.run_block
    np.testing.assert_array_equal(run_block(zeros(), max_items=3), [0, 0, 0])


def test_tb(tb):
    assert isinstance(tb, gr.top_block)
    src = gr_unittest.array_source(np.arange(4.0))
    snk = gr_unittest.array_sink(np.float64)
    tb.connect(src, snk)
    tb.run()
    assert list(snk.data()) == [0, 1, 2, 3]


keep = []    # Python blocks must outlive the running flowgraph


def test_tb_left_running(tb):
    keep.extend([zeros(), gr_unittest.array_sink(np.int32)])
    tb.connect(*keep)
    tb.start()


def test_tb_unused(tb):
    pass
"""


def floats(*values):
    return np.array(values, dtype=np.float32)


class test_run_block(gr_unittest.TestCase):

    # Python blocks of each kind

    def test_001_sync(self):
        out = gr_unittest.run_block(scale(2.0), [1, 2, 3])
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.float32)
        self.assertFloatTuplesAlmostEqual(out, [2, 4, 6])

    def test_002_several_inputs(self):
        a = np.array([1, 2, 3]) + 1j
        b = [10, 20, 30]
        np.testing.assert_array_equal(gr_unittest.run_block(adder(), [a, b]), [11 + 1j, 22 + 1j, 33 + 1j])
        np.testing.assert_array_equal(gr_unittest.run_block(adder(), [a]), a)
        np.testing.assert_array_equal(gr_unittest.run_block(adder(np.int16), [b, b, b]), [30, 60, 90])

    def test_003_decim_interp_general(self):
        data = np.arange(12)
        np.testing.assert_array_equal(gr_unittest.run_block(keep_one_in(3), data), [0, 3, 6, 9])
        np.testing.assert_array_equal(gr_unittest.run_block(repeat(2), [1, 2]), [1, 1, 2, 2])
        np.testing.assert_array_equal(gr_unittest.run_block(drop_negative(), [1, -1, 2, -2, 3]), [1, 2, 3])

    def test_004_vectors_and_several_outputs(self):
        data = np.arange(12).reshape(3, 4)
        sums, reverse = gr_unittest.run_block(vector_sum(), data)
        np.testing.assert_array_equal(sums, [6, 22, 38])
        self.assertEqual(reverse.shape, (3, 4))
        np.testing.assert_array_equal(reverse, data[:, ::-1])
        # A flat array is cut into vectors.
        sums, reverse = gr_unittest.run_block(vector_sum(), np.arange(12))
        np.testing.assert_array_equal(sums, [6, 22, 38])

    def test_011_number_of_outputs(self):
        data = np.arange(4)
        # no maximum: one output unless told otherwise, and then one array
        np.testing.assert_array_equal(gr_unittest.run_block(fanout(), data), data)
        first, second, third = gr_unittest.run_block(fanout(), data, outputs=3)
        np.testing.assert_array_equal(third, data)

    def test_005_source(self):
        up, down = gr_unittest.run_block(counter(), max_items=1000)
        np.testing.assert_array_equal(up, np.arange(1000))
        np.testing.assert_array_equal(down, -np.arange(1000))

    def test_006_sink(self):
        blk = total()
        self.assertIsNone(gr_unittest.run_block(blk, [1, 2, 3.5]))
        self.assertEqual(blk.total, 6.5)

    def test_007_empty_input(self):
        out = gr_unittest.run_block(scale(2.0), [])
        self.assertEqual(out.shape, (0,))
        self.assertEqual(out.dtype, np.float32)

    def test_008_max_items_with_input(self):
        out = gr_unittest.run_block(scale(2.0), np.arange(100000), max_items=10)
        np.testing.assert_array_equal(out, 2 * np.arange(10))

    def test_009_block_can_be_run_again(self):
        blk = scale(3.0)
        np.testing.assert_array_equal(gr_unittest.run_block(blk, [1, 2]), [3, 6])
        np.testing.assert_array_equal(gr_unittest.run_block(blk, [3]), [9])
        blk = doubler()
        for _ in range(3):
            result = gr_unittest.run_block(blk, messages={"in": [1, 2]})
            self.assertEqual([pmt.to_long(msg) for msg in result.messages["out"]], [2, 4])
        # and nothing of run_block is left on it
        self.assertNotIn("handle_general_work", vars(blk))
        self.assertNotIn("handle_in", vars(blk))

    def test_010_hier_block(self):
        # As for a C++ block, only the item sizes of a hierarchical block are known.
        np.testing.assert_array_equal(
            gr_unittest.run_block(scale_hier(2.0), [1, 2], in_types=np.float32, out_types=np.float32), [2, 4])
        np.testing.assert_array_equal(
            gr_unittest.run_block(scale_hier(2.0), floats(1, 2), out_types=np.float32), [2, 4])

    # C++ blocks: only the item sizes are known. The gateway of a Python
    # block is the one C++ block that the runtime alone can make.

    def test_020_cpp_block_types_given(self):
        blk = scale(2.0)
        out = gr_unittest.run_block(blk.gateway, [1, 2, 3], in_types=np.float32, out_types=np.float32)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out, [2, 4, 6])
        out = gr_unittest.run_block(blk.gateway, [1, 2, 3], in_types=[np.float32], out_types=["f4"])
        np.testing.assert_array_equal(out, [2, 4, 6])

    def test_021_cpp_block_input_type_from_array(self):
        blk = scale(2.0)
        out = gr_unittest.run_block(blk.gateway, floats(1, 2, 3), out_types=np.float32)
        np.testing.assert_array_equal(out, [2, 4, 6])

    def test_022_cpp_block_vectors(self):
        blk = vector_sum()
        data = np.arange(8, dtype=np.float32).reshape(2, 4)
        # a scalar dtype on a port of 16 bytes: vectors of 4
        sums, reverse = gr_unittest.run_block(blk.gateway, data, out_types=np.float32)
        np.testing.assert_array_equal(sums, [6, 22])
        np.testing.assert_array_equal(reverse, data[:, ::-1])
        sums, reverse = gr_unittest.run_block(blk.gateway, data.ravel(), in_types=np.float32,
                                              out_types=[np.float32, (np.float32, 4)])
        np.testing.assert_array_equal(reverse, data[:, ::-1])

    def test_023_cpp_block_type_errors(self):
        blk = scale(2.0)
        with self.assertRaisesRegex(TypeError, "input 0: the item type is not known: give in_types"):
            gr_unittest.run_block(blk.gateway, [1, 2, 3], out_types=np.float32)
        with self.assertRaisesRegex(TypeError, "output 0: the item type is not known: give out_types"):
            gr_unittest.run_block(blk.gateway, floats(1, 2, 3))
        with self.assertRaisesRegex(TypeError, "input 0: items are 4 bytes, which dtype float64"):
            gr_unittest.run_block(blk.gateway, np.array([1.0, 2.0]), out_types=np.float32)
        with self.assertRaisesRegex(TypeError, "output 0: items are 4 bytes, which dtype complex64"):
            gr_unittest.run_block(blk.gateway, floats(1), out_types=np.complex64)
        with self.assertRaisesRegex(ValueError, "out_types has 2 entries for 1 ports"):
            gr_unittest.run_block(blk.gateway, floats(1), out_types=[np.float32, np.float32])

    # Tags

    def test_030_tags_out(self):
        result = gr_unittest.run_block(tagger(), [1, -1, 2, -2], tags=True)
        self.assertIsInstance(result, gr_unittest.block_result)
        np.testing.assert_array_equal(result.data, [1, -1, 2, -2])
        self.assertEqual([(tag.offset, pmt.symbol_to_string(tag.key)) for tag in result.tags],
                         [(1, "neg"), (3, "neg")])
        self.assertIsNone(result.messages)
        data, tags, messages = result
        self.assertIs(tags, result.tags)

    def test_031_tags_in(self):
        tag = gr.tag_t()
        tag.offset = 2
        tag.key = pmt.intern("c")
        tag.value = pmt.from_long(7)
        in_tags = [(0, 3, "d", 1.5), (0, "a", None), tag, (0, 1, pmt.intern("b"), pmt.PMT_T)]
        result = gr_unittest.run_block(scale(1.0), [0, 1, 2, 3], in_tags=in_tags, tags=True)
        got = [gr.tag_to_python(tag) for tag in result.tags]
        self.assertEqual([(tag.offset, tag.key, tag.value) for tag in got],
                         [(0, "a", None), (1, "b", True), (2, "c", 7), (3, "d", 1.5)])

    def test_032_tags_per_port(self):
        data = np.zeros(4)
        tags = gr_unittest.run_block(adder(), [data, data], in_tags=[(1, 2, "second", 0), (1, "first", 0)],
                                     tags=True).tags
        self.assertEqual(sorted((tag.offset, pmt.symbol_to_string(tag.key)) for tag in tags),
                         [(1, "first"), (2, "second")])
        outputs = gr_unittest.run_block(vector_sum(), np.zeros((2, 4)), in_tags=[(1, "k", 0)], tags=True)
        self.assertEqual([len(tags) for tags in outputs.tags], [1, 1])
        self.assertIsNone(gr_unittest.run_block(total(), [1], tags=True).tags)

    def test_033_tag_errors(self):
        with self.assertRaisesRegex(ValueError, "a tag for input 2 of a block run with 2 inputs"):
            gr_unittest.run_block(adder(), [[1], [2]], in_tags=[(2, 0, "k", 0)])
        with self.assertRaisesRegex(ValueError, "tag offsets must be within the 3 items"):
            gr_unittest.run_block(scale(), [1, 2, 3], in_tags=[(3, "k", 0)])
        with self.assertRaisesRegex(TypeError, "a tag is a gr.tag_t or"):
            gr_unittest.run_block(scale(), [1, 2, 3], in_tags=[(1, "k")])

    # Messages

    def test_040_message_only_block(self):
        for _ in range(20):
            messages = {"in": [pmt.from_long(n) for n in range(50)], "other": ["a", {"k": 1}]}
            result = gr_unittest.run_block(doubler(), messages=messages)
            self.assertIsNone(result.data)
            self.assertIsNone(result.tags)
            self.assertEqual(sorted(result.messages), ["copy", "out"])
            self.assertEqual([pmt.to_long(msg) for msg in result.messages["out"]], list(range(0, 100, 2)))
            self.assertEqual([pmt.to_python(msg) for msg in result.messages["copy"]], ["a", {"k": 1}])

    def test_041_message_only_block_nothing_sent(self):
        self.assertEqual(gr_unittest.run_block(doubler(), messages=True).messages, {"out": [], "copy": []})
        self.assertIsNone(gr_unittest.run_block(doubler()))

    def test_046_message_sink(self):
        # No stream ports and no output message port: nothing to connect
        # the block to, but it is run and handles what it was sent.
        for _ in range(20):
            blk = recorder()
            result = gr_unittest.run_block(blk, messages={"in": list(range(30))})
            self.assertEqual(blk.received, list(range(30)))
            self.assertEqual(result, gr_unittest.block_result(None, None, {}))
        blk = recorder()
        self.assertEqual(gr_unittest.run_block(blk, messages=True).messages, {})
        self.assertEqual(blk.received, [])
        # ... and it can be run again
        gr_unittest.run_block(blk, messages={"in": ["again"]})
        self.assertEqual(blk.received, ["again"])

    def test_042_messages_are_handled_before_work(self):
        out = gr_unittest.run_block(scale(1.0), np.ones(5000), messages={"factor": [2.0, 3.0]})
        np.testing.assert_array_equal(out.data, 3 * np.ones(5000))
        self.assertEqual(out.messages, {})

    def test_043_messages_out_of_a_stream_block(self):
        for _ in range(20):
            result = gr_unittest.run_block(total(), np.zeros(3000), messages=True,
                                           in_tags=[(n, "k%d" % n, 0) for n in range(0, 3000, 100)])
            self.assertEqual([pmt.to_python(msg) for msg in result.messages["tags"]],
                             [("k%d" % n, n) for n in range(0, 3000, 100)])

    def test_044_messages_to_stream(self):
        pdus = [pmt.init_u8vector(3, [1, 2, 3]), pmt.init_u8vector(2, [4, 5])]
        out = gr_unittest.run_block(message_to_stream(), messages={"pdus": pdus}).data
        np.testing.assert_array_equal(out, [1, 2, 3, 4, 5])
        self.assertEqual(out.dtype, np.uint8)

    def test_045_message_errors(self):
        with self.assertRaisesRegex(ValueError, "no input message port 'nope' .it has: in, other."):
            gr_unittest.run_block(doubler(), messages={"nope": []})
        with self.assertRaisesRegex(TypeError, "messages is a dict"):
            gr_unittest.run_block(doubler(), messages=[pmt.PMT_T])
        with self.assertRaisesRegex(NotImplementedError, "hierarchical"):
            gr_unittest.run_block(scale_hier(1.0), floats(1), out_types="f4", messages={"factor": [2.0]})

    # Ending

    def test_050_timeout(self):
        start = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "run_block: stuck did not finish within 0.2 s") as caught:
            gr_unittest.run_block(stuck(), [1, 2, 3], timeout=0.2)
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(len(caught.exception.result.data), 0)

    def test_051_timeout_not_reached(self):
        np.testing.assert_array_equal(gr_unittest.run_block(scale(2.0), [1], timeout=60), [2])

    def test_052_block_without_input_ends_by_timeout(self):
        with self.assertRaisesRegex(ValueError, "can only end by timeout: give timeout"):
            gr_unittest.run_block(silent(), messages=True)
        with self.assertRaises(TimeoutError) as caught:
            gr_unittest.run_block(silent(), messages=True, timeout=0.2)
        self.assertEqual([pmt.symbol_to_string(msg) for msg in caught.exception.result.messages["out"]],
                         ["started"])

    def test_053_exception_in_block(self):
        with self.assertRaisesRegex(ZeroDivisionError, "work"):
            gr_unittest.run_block(broken(), [1, 2, 3])
        with self.assertRaisesRegex(KeyError, "handler"):
            gr_unittest.run_block(broken(), [1, 2, 3], messages={"in": [1]})

    # Errors in the call

    def test_060_argument_errors(self):
        with self.assertRaisesRegex(TypeError, "is not a block"):
            gr_unittest.run_block(object(), [1])
        with self.assertRaisesRegex(ValueError, "the block has an input, give its data"):
            gr_unittest.run_block(scale())
        with self.assertRaisesRegex(ValueError, "the block is a source: give max_items"):
            gr_unittest.run_block(counter())
        with self.assertRaisesRegex(ValueError, "no stream input, but data was given"):
            gr_unittest.run_block(counter(), [1, 2])
        with self.assertRaisesRegex(TypeError, "give a list with one array per input port"):
            gr_unittest.run_block(adder(), np.zeros(3))
        with self.assertRaisesRegex(TypeError, "input 0: expected an array of items, got 1"):
            gr_unittest.run_block(adder(), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "takes 1 to any number of inputs, not 0"):
            gr_unittest.run_block(adder(), [])
        with self.assertRaisesRegex(ValueError, "takes 2 to 2 outputs, not 3"):
            gr_unittest.run_block(counter(), max_items=1, outputs=3)
        with self.assertRaisesRegex(ValueError, "shape .2, 3. is not a whole number of items of shape .4,."):
            gr_unittest.run_block(vector_sum(), np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "shape .2, 2. is not a whole number of items of shape ."):
            gr_unittest.run_block(scale(), np.zeros((2, 2)))
        with self.assertRaises(TypeError):
            gr_unittest.run_block(scale(), [1], np.float32)     # options are keyword only

    # The source and the sink on their own

    def test_070_source_and_sink(self):
        src = gr_unittest.array_source(np.arange(6, dtype=np.int16).reshape(3, 2), tags=[(1, "k", "v")])
        snk = gr_unittest.array_sink((np.int16, 2))
        tb = gr.top_block()
        tb.connect(src, snk)
        tb.run()
        self.assertEqual(snk.data().dtype, np.int16)
        np.testing.assert_array_equal(snk.data(), [[0, 1], [2, 3], [4, 5]])
        self.assertEqual([(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value)) for tag in snk.tags()],
                         [(1, "k", "v")])
        snk.reset()
        self.assertEqual(snk.data().shape, (0, 2))
        self.assertEqual(snk.tags(), [])

    def test_071_sink_max_items_ends_the_flowgraph(self):
        src = counter()
        snk = gr_unittest.array_sink(np.int32, max_items=10)
        other = gr_unittest.array_sink(np.int32, max_items=10)
        tb = gr.top_block()
        tb.connect((src, 0), snk)
        tb.connect((src, 1), other)
        tb.run()
        np.testing.assert_array_equal(snk.data(), np.arange(10))

    def test_072_source_dtype(self):
        self.assertEqual(gr_unittest.array_source([1, 2], np.complex64).out_sig().port_types(1)[0], np.complex64)
        self.assertEqual(gr_unittest.array_source(np.zeros((2, 3), "f4")).output_signature().sizeof_stream_item(0),
                         12)
        with self.assertRaises(TypeError):
            gr_unittest.array_source(3)

    # gr_unittest itself

    def test_080_names_are_loaded_on_use(self):
        code = ("import sys; from gnuradio import gr_unittest; "
                "assert 'gnuradio.gr' not in sys.modules; "
                "assert 'run_block' in dir(gr_unittest); "
                "gr_unittest.run_block; assert 'gnuradio.gr' in sys.modules; "
                "assert 'pytest' not in sys.modules")
        subprocess.check_call([sys.executable, "-B", "-c", code])
        self.assertEqual(gr_unittest.run_block.__module__, "gnuradio.gr._test_helpers")
        with self.assertRaisesRegex(AttributeError, "module 'gnuradio.gr_unittest' has no attribute 'nope'"):
            gr_unittest.nope

    @gr_unittest.skipIf(not HAVE_PYTEST, "pytest is not installed")
    def test_090_pytest_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "test_fixtures.py")
            with open(path, "w") as file:
                file.write(PYTEST_FILE)
            done = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", directory, path],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, cwd=directory)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn("4 passed", done.stdout)


if __name__ == '__main__':
    gr_unittest.main()
