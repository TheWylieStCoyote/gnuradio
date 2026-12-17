#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
The ways of writing and connecting Python blocks, used together: blocks
from functions, per_item, named ports, gr.vector, stream port objects,
adapters, fans, gr.chain, raise_block_errors, run_block, the checks
made when a block class is defined, hier blocks declared with numpy
types, tagged stream blocks, block[port] and >>, path-like file
names, gr.matrix and gr.tensor, the shape check and the shape adapters
of connect, sliding windows, port shapes that depend on parameters, and
batched function blocks. Each has its own QA file; here they meet.
"""

import contextlib
import os
import pathlib
import sys
import tempfile
import types
import warnings

import numpy as np
import pmt

from gnuradio import gr, gr_unittest
from gnuradio.gr.pubsub import pubsub

F32 = np.float32
C64 = np.complex64
VEC4 = gr.vector(F32, 4)


# ----------------------------------------------------------------------
# Blocks from functions
# ----------------------------------------------------------------------
@gr.sync_function
def scale(x: F32, *, gain=2.0) -> F32:
    return gain * x


@gr.sync_function
def add(a: F32, b: F32) -> F32:
    return a + b


@gr.sync_function
def add_one(x: F32, *, out: F32):
    out[:] = x + 1


@gr.sync_function
def row_sum(x: VEC4) -> F32:
    return x.sum(axis=1)


@gr.sync_function(per_item=True)
def reverse(x: VEC4) -> VEC4:
    return x[::-1]


@gr.sync_function(per_item=True)
def limit(x: F32) -> F32:
    if x > 2:
        raise RuntimeError("limit: %g is too much" % x)
    return x


@gr.sync_function
def fails(x: F32) -> F32:
    raise KeyError("fails")


@gr.message_function("in", "out")
def increment(msg):
    return pmt.from_long(pmt.to_long(msg) + 1)


# ----------------------------------------------------------------------
# Blocks from classes
# ----------------------------------------------------------------------
class ramp(gr.sync_block):
    """n items counting from 0; its output is called "out"."""

    def __init__(self, n=16, item=F32):
        gr.sync_block.__init__(self, "ramp", None, {"out": item})
        self.left = n
        self.value = 0

    def work(self, input_items, output_items):
        out = output_items.out
        n = min(self.left, len(out))
        if n == 0:
            return -1
        out[:n] = np.arange(self.value, self.value + n)
        self.value += n
        self.left -= n
        return n


class keep(gr.sync_block):
    """Sink; its input is called "inp"."""

    def __init__(self, item=F32):
        gr.sync_block.__init__(self, "keep", {"inp": item}, None)
        self.items = []

    def work(self, input_items, output_items):
        self.items.extend(input_items.inp.tolist())
        return len(input_items.inp)


class power(gr.sync_block):
    """Mapping signatures with gr.vector, and the default block name."""

    def __init__(self):
        gr.sync_block.__init__(self, in_sig={"iq": gr.vector(C64, 4)}, out_sig={"power": F32})

    def work(self, inp, out):
        out.power[:] = (np.abs(inp.iq) ** 2).sum(axis=1)
        return len(out.power)


class in_place(gr.sync_block):
    def __init__(self):
        super().__init__()

    @gr.ports
    def work(self, x: F32, *, doubled: F32):
        np.multiply(x, 2, out=doubled)


class item_limit(gr.sync_block):
    def __init__(self):
        super().__init__()

    @gr.ports(per_item=True)
    def work(self, x: F32) -> F32:
        if x > 2:
            raise RuntimeError("item_limit: %g is too much" % x)
        return x


class returns_nothing(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, in_sig=[F32], out_sig=[F32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]


# ----------------------------------------------------------------------
# In place of gr-blocks, which this build may not have
# ----------------------------------------------------------------------
class stream_to_vector(gr.decim_block):
    def __init__(self, itemsize, n):
        gr.decim_block.__init__(self, "stream_to_vector", [(np.uint8, itemsize)], [(np.uint8, itemsize * n)],
                                decim=n)

    def work(self, input_items, output_items):
        n = len(output_items[0])
        output_items[0][:] = input_items[0][:n * self._decim].reshape(n, -1)
        return n


class vector_to_stream(gr.interp_block):
    def __init__(self, itemsize, n):
        gr.interp_block.__init__(self, "vector_to_stream", [(np.uint8, itemsize * n)], [(np.uint8, itemsize)],
                                 interp=n)

    def work(self, input_items, output_items):
        n = len(output_items[0]) // self._interp
        output_items[0][:n * self._interp] = input_items[0][:n].reshape(n * self._interp, -1)
        return n * self._interp


# ----------------------------------------------------------------------
# Items with a shape: matrices, windows, shapes from parameters, batches
# ----------------------------------------------------------------------
class numbered(gr.sync_block):
    """n items of any item type, whose elements count from 0 through all the items."""

    def __init__(self, n, item=F32):
        gr.sync_block.__init__(self, "numbered", None, [item])
        dtype = np.dtype(item)
        self.data = numbers(n, dtype.shape, dtype.base)
        self.sent = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(self.data) - self.sent, len(out))
        if n == 0:
            return -1
        out[:n] = self.data[self.sent:self.sent + n]
        self.sent += n
        return n


def numbers(n, shape=(), dtype=F32):
    """What numbered(n, item) sends, as one array."""
    return np.arange(n * int(np.prod(shape, dtype=np.int64)), dtype=dtype).reshape((n,) + tuple(shape))


def frames_of(x, window, hop):
    """The frames of window=, hop= in plain numpy: frame j ends with item (j + 1) * hop - 1 of x."""
    overlap = max(window - hop, 0)
    padded = np.concatenate([np.zeros((overlap,) + x.shape[1:], x.dtype), x])
    return np.array([padded[j * hop:j * hop + window] for j in range(len(x) // hop)])


@gr.sync_function
def row_sums(x: gr.matrix(F32, "m", "n"), *, m=2, n=4) -> gr.vector(F32, "m"):
    return x.sum(axis=-1)


@gr.sync_function
def pairs_summed(x: gr.tensor(F32, ("c", "n", 2)), *, c=2, n=4) -> gr.matrix(F32, "c", lambda n: n // 2):
    return x.sum(axis=-1)[..., ::2]


@gr.sync_function
def same_matrix(x: gr.matrix(F32, "m", "n"), *, m=2, n=3) -> gr.matrix(F32, "m", "n"):
    return x


@gr.sync_function(window="w", hop="w")
def blocks_of(x: F32, *, w=6) -> gr.vector(F32, "w"):
    return x


@gr.sync_function(window="w", hop="h")
def window_sums(x: gr.matrix(F32, "m", 2), *, w=4, h=2, m=2) -> gr.vector(F32, "m"):
    return x.sum(axis=(1, 3))


@gr.sync_function(batched=True)
def solve(a: gr.matrix(C64, "n", "n"), b: gr.vector(C64, "n"), *, n=4) -> gr.vector(C64, "n"):
    return np.linalg.solve(a, b[..., None])[..., 0]


@gr.sync_function(batched=True)
def gram(x: gr.matrix(F32, "m", "n"), *, m=2, n=3) -> gr.matrix(F32, "m", "m"):
    return x @ np.swapaxes(x, -1, -2)


@gr.sync_function(batched=True, window=4, hop=2)
def frame_power(x: gr.matrix(F32, 2, 2)) -> F32:
    return (x ** 2).sum(axis=(-1, -2, -3))


@gr.sync_function(batched=True)
def too_much(x: gr.matrix(F32, "m", "n"), *, m=2, n=3, most=1e9) -> gr.vector(F32, "m"):
    if x.max() > most:
        raise OverflowError("too_much: %g" % x.max())
    return x.sum(axis=-1)


class newest_matrix(gr.decim_block):
    """A window in a class: the last matrix of every frame."""

    def __init__(self, fail=False):
        gr.decim_block.__init__(self)
        self.fail = fail

    @gr.ports(window=3, hop=2)
    def work(self, x: gr.matrix(F32, 2, 3)) -> gr.matrix(F32, 2, 3):
        if self.fail:
            raise LookupError("newest_matrix")
        return x[:, -1]


# ----------------------------------------------------------------------
# Hier blocks declared with numpy types
# ----------------------------------------------------------------------
class typed_pair(gr.hier_block2):
    """A function block and a gr.ports block behind named, typed ports."""

    def __init__(self):
        gr.hier_block2.__init__(self, "typed_pair", in_sig={"samples": F32},
                                out_sig={"scaled": F32, "doubled": F32})
        self.scale, self.in_place = scale(gain=3.0), in_place()
        self.connect((self, "samples"), [(self.scale, "x"), self.in_place])
        self.connect(self.scale, (self, "scaled"))
        self.connect((self.in_place, "doubled"), (self, "doubled"))


class typed_rows(gr.hier_block2):
    """Vectors of 4 in, their reversed sums out; signatures as given."""

    def __init__(self, in_sig, out_sig):
        gr.hier_block2.__init__(self, "typed_rows", in_sig=in_sig, out_sig=out_sig)
        self.reverse, self.row_sum = reverse(), row_sum()
        self.connect(self, self.reverse, self.row_sum, self)


class reversed_rows(gr.hier_block2):
    """Vectors of 4 in and out, declared with numpy types or with sizes."""

    def __init__(self, typed=True):
        if typed:
            gr.hier_block2.__init__(self, "reversed_rows", in_sig=[VEC4], out_sig=[VEC4])
        else:
            gr.hier_block2.__init__(self, "reversed_rows", gr.io_signature(1, 1, 16), gr.io_signature(1, 1, 16))
        self.reverse = reverse()
        self.connect(self, self.reverse, self)


class typed_limit(gr.hier_block2):
    """Fails inside, at the fourth item."""

    def __init__(self):
        gr.hier_block2.__init__(self, "typed_limit", in_sig=[F32], out_sig={"limited": F32})
        self.limit = limit()
        self.connect(self, self.limit, (self, "limited"))


# ----------------------------------------------------------------------
# Tagged stream blocks
# ----------------------------------------------------------------------
U8 = np.uint8
KEY = "packet_len"


class reverse_packet(gr.tagged_stream_block):
    """Mapping signatures and the default block name."""

    def __init__(self):
        super().__init__(in_sig={"packet": U8}, out_sig={"reversed": U8}, length_tag_key=KEY)

    def work(self, input_items, output_items):
        packet = input_items.packet
        output_items.reversed[:len(packet)] = packet[::-1]
        return len(packet)


class double_packet(gr.tagged_stream_block):
    """Ports from gr.ports; the output packet is what work returns."""

    def __init__(self):
        super().__init__(length_tag_key=KEY)

    def calculate_output_stream_length(self, ninput_items):
        return 2 * ninput_items[0]

    @gr.ports
    def work(self, packet: U8) -> U8:
        return np.concatenate([packet, packet])


class failing_packet(gr.tagged_stream_block):
    def __init__(self):
        gr.tagged_stream_block.__init__(self, "failing_packet", [U8], [U8], KEY)

    def work(self, input_items, output_items):
        if len(input_items[0]) > 2:
            raise OverflowError("failing_packet: a packet of %d items" % len(input_items[0]))
        output_items[0][:len(input_items[0])] = input_items[0]
        return len(input_items[0])


def packets(*lengths):
    """Items 0, 1, 2, ... cut into packets of these lengths: (data, in_tags) for run_block."""
    data = np.arange(sum(lengths), dtype=U8)
    offsets = np.cumsum((0,) + lengths[:-1]).tolist()
    return data, [(offset, KEY, length) for offset, length in zip(offsets, lengths)]


def length_tags(tags):
    return [(tag.offset, pmt.to_python(tag.value)) for tag in tags if pmt.symbol_to_string(tag.key) == KEY]


# ----------------------------------------------------------------------
# Flowgraphs that are also containers
# ----------------------------------------------------------------------
class settings_top(gr.top_block, pubsub):
    def __init__(self, **kwargs):
        gr.top_block.__init__(self, "settings_top", **kwargs)
        pubsub.__init__(self)


@contextlib.contextmanager
def conversion_blocks():
    """Have gr.to_vector and gr.to_stream make the two blocks above."""
    module = types.ModuleType('gnuradio.blocks')
    module.stream_to_vector = stream_to_vector
    module.vector_to_stream = vector_to_stream
    missing = object()
    before = sys.modules.get('gnuradio.blocks', missing)
    sys.modules['gnuradio.blocks'] = module
    try:
        # the stand-ins are blocks of bytes, which is not what their neighbours carry
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.PortTypeWarning)
            yield
    finally:
        if before is missing:
            del sys.modules['gnuradio.blocks']
        else:
            sys.modules['gnuradio.blocks'] = before


@contextlib.contextmanager
def recorded_warnings(category):
    """The warnings of that category issued in the with block, as a list."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        found = []
        yield found
        found.extend(w for w in caught if issubclass(w.category, category))


def ports_of(connections):
    return [(c.src_port, c.dst_port) for c in connections]


class test_combined_blocks(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    # ------------------------------------------------------------------
    # Function blocks and names
    # ------------------------------------------------------------------
    def test_001_function_block_names(self):
        # the block is called like the function, as a class block like its class
        self.assertEqual(scale().name(), "scale")
        self.assertEqual(scale(name="other").name(), "other")
        self.assertEqual(increment().name(), "increment")
        self.assertEqual(power().name(), "power")
        self.assertEqual(in_place().name(), "in_place")
        # the parameters of the function are the names of the input ports
        self.assertEqual(scale().input_names(), ("x",))
        self.assertEqual(add().input_names(), ("a", "b"))
        # a function that returns its items has no name for them; one that fills them has
        self.assertEqual(add().output_names(), (None,))
        self.assertEqual(add_one().output_names(), ("out",))
        self.assertEqual(reverse().input_names(), ("x",))
        # a message block has no stream ports
        self.assertEqual(increment().input_names(), ())
        self.assertEqual(increment().inputs, ())

    def test_002_connect_function_block_by_name(self):
        a, b, adder, snk = ramp(8), ramp(8), add(), keep()
        self.tb.connect((a, "out"), (adder, "a"))
        self.tb.connect((b, "out"), (adder, "b"))
        self.tb.connect((adder, 0), (snk, "inp"))
        # what is listed has port numbers and the objects that were passed
        self.assertEqual(ports_of(self.tb.connections()), [(0, 0), (0, 1), (0, 0)])
        self.assertEqual(self.tb.blocks(), [a, adder, b, snk])
        self.tb.run()
        self.assertEqual(snk.items, [2.0 * i for i in range(8)])
        # and disconnect takes the names as well
        self.tb.disconnect((b, "out"), (adder, "b"))
        self.assertEqual(ports_of(self.tb.connections()), [(0, 0), (0, 0)])

    def test_003_unknown_name_of_function_block(self):
        with self.assertRaisesRegex(ValueError, "connect: add 'add' has no input port named 'c'.*"
                                                "its input ports are: a, b"):
            self.tb.connect(ramp(), (add(), "c"))
        # the returned output has no name
        with self.assertRaisesRegex(ValueError, "has no output port named 'a'"):
            self.tb.connect((add(), "a"), keep())
        self.assertEqual(self.tb.connections(), [])

    def test_004_function_decorator_signature_is_a_list(self):
        # A mapping is not taken by the decorators: the names are those of the parameters.
        with self.assertRaisesRegex(TypeError, "gr.sync_function: .*entry 0 of in_sig"):
            @gr.sync_function(in_sig={"x": F32}, out_sig=[F32])
            def named(x):
                return x

    # ------------------------------------------------------------------
    # gr.vector
    # ------------------------------------------------------------------
    def test_010_vector_in_function_blocks(self):
        blk = row_sum()
        port = blk.inputs[0]
        self.assertEqual((port.name, port.dtype, port.vlen, port.shape, port.itemsize),
                         ("x", np.dtype(F32), 4, (4,), 16))
        self.assertEqual((blk.outputs[0].dtype, blk.outputs[0].vlen), (np.dtype(F32), 1))
        data = np.arange(12, dtype=F32).reshape(3, 4)
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data.sum(axis=1))

    def test_011_vector_per_item(self):
        blk = reverse()
        self.assertTrue(type(blk).work.__gr_ports__.per_item)
        self.assertEqual((blk.inputs[0].vlen, blk.outputs[0].vlen, blk.outputs[0].shape), (4, 4, (4,)))
        data = np.arange(12, dtype=F32).reshape(3, 4)
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data[:, ::-1])

    def test_012_vector_in_mapping_signature(self):
        blk = power()
        self.assertEqual(blk.input_names(), ("iq",))
        self.assertEqual(blk.output_names(), ("power",))
        port = gr.stream_port_of((blk, "iq"), 'input')
        self.assertEqual((port.dtype, port.vlen, port.itemsize, port.index), (np.dtype(C64), 4, 32, 0))
        self.assertEqual(repr(blk.outputs[0]), "<gr.stream_port output 0 'power' of power 'power': float32>")
        out = gr_unittest.run_block(blk, np.ones((3, 4), dtype=C64))
        np.testing.assert_array_equal(out, np.full(3, 4, dtype=F32))

    def test_013_no_type_warning_for_vector_and_tuple(self):
        # gr.vector is the tuple (type, length): no "same size, other type" between the two
        class vectors(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "vectors", None, [gr.vector(F32, 4)])

            def work(self, input_items, output_items):
                return -1

        class tuples(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "tuples", {"v": (F32, 4)}, None)

            def work(self, input_items, output_items):
                return len(input_items[0])

        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(vectors(), tuples())
            self.tb.connect(vectors(), row_sum())
            self.tb.connect(vectors(), (reverse(), "x"))
        self.assertEqual(found, [])
        # the warning is still there for another type of the same size, and names the function's port
        with recorded_warnings(gr.PortTypeWarning) as found:
            gr.top_block().connect(ramp(item=np.int32), scale())
        self.assertEqual(len(found), 1)
        self.assertIn("input 0 'x' of scale 'scale' expects float32", str(found[0].message))
        self.assertEqual(found[0].filename, __file__)

    def test_014_explained_mismatch_keeps_its_class(self):
        with self.assertRaises(gr.ItemsizeMismatchError) as caught:
            self.tb.connect(ramp(), (row_sum(), "x"))
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn("output 0 'out' of ramp 'ramp' is float32 (a stream), input 0 'x' of row_sum 'row_sum' "
                      "expects float32 x 4. Insert a stream-to-vector conversion", str(caught.exception))

    # ------------------------------------------------------------------
    # Fans, chains and adapters
    # ------------------------------------------------------------------
    def test_020_fans_with_names(self):
        a, b, adder, one, two = ramp(8), ramp(8), add(), keep(), keep()
        # fan-in: the elements go to the named input and the ones after it
        self.tb.connect([(a, "out"), b], (adder, "a"))
        # fan-out to named inputs
        self.tb.connect(adder, [(one, "inp"), two])
        self.assertEqual(ports_of(self.tb.connections()), [(0, 0), (0, 1), (0, 0), (0, 0)])
        self.tb.run()
        self.assertEqual(one.items, [2.0 * i for i in range(8)])
        self.assertEqual(two.items, one.items)
        # the same arguments undo it
        self.tb.disconnect(adder, [(one, "inp"), two])
        self.tb.disconnect([(a, "out"), b], (adder, "a"))
        self.assertEqual(self.tb.connections(), [])

    def test_021_fan_names_are_checked_first(self):
        a, b, adder = ramp(), ramp(), add()
        with self.assertRaisesRegex(ValueError, "connect: ramp 'ramp' has no output port named 'nope'"):
            self.tb.connect([a, (b, "nope")], adder)
        with self.assertRaisesRegex(ValueError, "connect: keep 'keep' has no input port named 'out'"):
            self.tb.connect(a, [keep(), (keep(), "out")])
        self.assertEqual(self.tb.connections(), [])
        # [block, "name"] is a list of endpoints with a str in it, not the endpoint (block, "name")
        with self.assertRaisesRegex(ValueError, "fan"):
            self.tb.connect(a, [adder, "a"])

    def test_022_chain_between_named_endpoints(self):
        src, snk = ramp(8), keep()
        both = gr.chain("both", scale(gain=3.0), add_one())
        self.tb.connect((src, "out"), both, (snk, "inp"))
        self.tb.run()
        self.assertEqual(snk.items, [3.0 * i + 1 for i in range(8)])
        # the chain is a hier block made without port names
        self.assertEqual(both.input_names(), (None,))
        with self.assertRaisesRegex(ValueError, "the ports of hier_block2 'both' have no names"):
            gr.top_block().connect(ramp(), (both, "x"))

    def test_023_hier_block_with_names_around_function_blocks(self):
        class doubler(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "doubler", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4),
                                        input_names=["samples"], output_names=["doubled"])
                self.inner = scale()
                self.connect((self, "samples"), (self.inner, "x"))
                self.connect(self.inner, (self, "doubled"))

        src, hier, one, two = ramp(8), doubler(), keep(), keep()
        self.tb.connect((src, "out"), (hier, "samples"))
        self.tb.connect((hier, "doubled"), [one, (two, "inp")])
        self.tb.run()
        self.assertEqual(one.items, [2.0 * i for i in range(8)])
        self.assertEqual(two.items, one.items)

    def test_024_adapters_next_to_named_ports(self):
        src, rev, snk = ramp(16), reverse(), keep()
        to_vector, to_stream = gr.to_vector(4), gr.to_stream()
        with conversion_blocks():
            self.tb.connect((src, "out"), to_vector, (rev, "x"))
            self.tb.connect(rev, to_stream, (snk, "inp"))
        self.assertTrue(to_vector.resolved and to_stream.resolved)
        # connections() and blocks() list the adapters, which is what was passed
        self.assertEqual(self.tb.blocks(), [src, to_vector, rev, to_stream, snk])
        self.assertIs(self.tb.connections()[0].dst, to_vector)
        self.assertIs(self.tb.connections()[3].src, to_stream)
        self.tb.run()
        self.assertEqual(snk.items, [float(4 * (i // 4) + 3 - i % 4) for i in range(16)])
        self.tb.disconnect((src, "out"), to_vector, (rev, "x"))
        self.assertEqual(self.tb.blocks(), [rev, to_stream, snk])

    def test_025_adapter_and_fan(self):
        src = ramp(16)
        with conversion_blocks():
            # An adapter that is not a block yet takes its size from one endpoint on each side: it
            # is neither an element of a fan nor the neighbour of one. These are errors, and nothing
            # is connected or made.
            for points in ((src, [gr.to_vector(4), keep(VEC4)]),
                           (src, [keep(), gr.to_vector(4)]),
                           (src, [keep(), (gr.to_vector(4), 0)])):
                with self.assertRaisesRegex(ValueError, r"connect: gr.to_vector\(4\) cannot be an element of a "
                                                        r"list of endpoints \(fan\) before it is a block"):
                    self.tb.connect(*points)
            adapter = gr.to_vector(4)
            with self.assertRaisesRegex(ValueError, r"gr.to_vector\(4\) takes its item size from the endpoint "
                                                    r"after it, which is a list of endpoints \(fan\)"):
                self.tb.connect(src, adapter, [keep(VEC4), keep(VEC4)])
            with self.assertRaisesRegex(ValueError, r"from the endpoint before it, which is a list"):
                self.tb.connect([src, ramp()], adapter, keep(VEC4))
            self.assertFalse(adapter.resolved)
            self.assertEqual(self.tb.connections(), [])

            # Once it is a block it is an element like any other.
            one, two, three = keep(VEC4), keep(VEC4), keep(VEC4)
            self.tb.connect(src, adapter, one)
            self.tb.connect(adapter, [two, (three, "inp")])
        self.assertEqual([c.src for c in self.tb.connections()], [src, adapter, adapter, adapter])
        self.tb.run()
        self.assertEqual(len(one.items), 4)
        self.assertEqual(two.items, one.items)
        self.assertEqual(three.items, one.items)

    def test_026_adapter_in_a_chain(self):
        with conversion_blocks():
            # in the middle it has its two neighbours
            vectors = gr.chain("vectors", ramp(16), gr.to_vector(4), reverse())
            # at an end it has not: it is not a block yet
            with self.assertRaisesRegex(RuntimeError, "is not a block yet"):
                gr.chain("ends", gr.to_vector(4), reverse())
        snk = keep(VEC4)
        self.tb.connect(vectors, (snk, "inp"))
        self.tb.run()
        self.assertEqual(snk.items[0], [3.0, 2.0, 1.0, 0.0])
        self.assertEqual(len(snk.items), 4)

    # ------------------------------------------------------------------
    # raise_block_errors
    # ------------------------------------------------------------------
    def run_guarded(self, blk, n=16):
        tb = gr.top_block(raise_block_errors=True)
        src, snk = ramp(n), keep()
        tb.connect(src, blk, snk)
        try:
            tb.run()
        finally:
            tb.disconnect_all()
        return snk.items

    def test_030_raise_block_errors_function_block(self):
        blk = fails()
        with self.assertRaises(KeyError) as caught:
            self.run_guarded(blk)
        self.assertIs(caught.exception.block, blk)
        # a function block that does not fail runs as ever
        self.assertEqual(self.run_guarded(scale()), [2.0 * i for i in range(16)])

    def test_031_raise_block_errors_per_item(self):
        for blk in (item_limit(), limit()):
            with self.assertRaisesRegex(RuntimeError, "3 is too much") as caught:
                self.run_guarded(blk)
            self.assertIs(caught.exception.block, blk)
        self.assertEqual(self.run_guarded(item_limit(), 3), [0.0, 1.0, 2.0])

    def test_032_raise_block_errors_message_function(self):
        @gr.message_function("in")
        def refuse(msg):
            raise ValueError("refused")

        blk = refuse()
        tb = gr.top_block(raise_block_errors=True)
        tb.connect(ramp(4), keep())
        tb.msg_connect(increment(), "out", blk, "in")
        blk.to_basic_block()._post(pmt.intern("in"), pmt.PMT_T)
        with self.assertRaisesRegex(ValueError, "refused") as caught:
            tb.start()
            tb.wait(10)
        self.assertIs(caught.exception.block, blk)
        tb.stop()
        tb.wait()

    def test_033_raise_block_errors_bad_result_of_named_block(self):
        class forgot_return(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, in_sig={"x": F32}, out_sig={"y": F32})

            def work(self, inp, out):
                out.y[:] = inp.x

        with self.assertRaisesRegex(TypeError, r"work\(\) returned None; it must return the number of output"):
            self.run_guarded(forgot_return())

    # ------------------------------------------------------------------
    # run_block
    # ------------------------------------------------------------------
    def test_040_run_block_function_blocks(self):
        data = np.arange(10, dtype=F32)
        np.testing.assert_array_equal(gr_unittest.run_block(scale(gain=3.0), data), 3 * data)
        np.testing.assert_array_equal(gr_unittest.run_block(add(), [data, data]), 2 * data)
        np.testing.assert_array_equal(gr_unittest.run_block(add_one(), data), data + 1)
        # a list is enough: the block knows its type
        np.testing.assert_array_equal(gr_unittest.run_block(scale(), [1, 2, 3]), np.array([2, 4, 6], dtype=F32))

        @gr.source_function
        def ones(n) -> F32:
            return np.ones(n, dtype=F32)

        np.testing.assert_array_equal(gr_unittest.run_block(ones(), max_items=7), np.ones(7, dtype=F32))

    def test_041_run_block_in_place_and_named(self):
        data = np.arange(10, dtype=F32)
        np.testing.assert_array_equal(gr_unittest.run_block(in_place(), data), 2 * data)
        self.assertEqual(in_place().output_names(), ("doubled",))
        out = gr_unittest.run_block(power(), np.full((5, 4), 1j, dtype=C64))
        np.testing.assert_array_equal(out, np.full(5, 4, dtype=F32))

    def test_042_run_block_messages_of_function_block(self):
        result = gr_unittest.run_block(increment(), messages={"in": [1, 41]})
        self.assertEqual([pmt.to_long(msg) for msg in result.messages["out"]], [2, 42])

    def test_043_run_block_raises_what_the_block_raised(self):
        data = np.arange(10, dtype=F32)
        # run_block has its own way of catching, which hands on the exception as it was raised:
        # it does not go through a top block made with raise_block_errors
        for blk, error in ((fails(), KeyError), (limit(), RuntimeError), (item_limit(), RuntimeError)):
            with self.assertRaises(error) as caught:
                gr_unittest.run_block(blk, data)
            self.assertFalse(hasattr(caught.exception, "block"))
        # the check of what work returned is raised the same way
        with self.assertRaisesRegex(TypeError, r"work\(\) returned None"):
            gr_unittest.run_block(returns_nothing(), data)
        # and so is the exception of a message function

        @gr.message_function("in", "out")
        def refuse(msg):
            raise ValueError("refused")

        with self.assertRaisesRegex(ValueError, "refused"):
            gr_unittest.run_block(refuse(), messages={"in": [1]}, timeout=10)

    def test_044_run_block_leaves_the_block_usable(self):
        blk = limit()
        data = np.arange(3, dtype=F32)
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data)
        with self.assertRaises(RuntimeError):
            gr_unittest.run_block(blk, data + 1)
        # no wrapper is left behind, and the block can go into a guarded flowgraph afterwards
        self.assertNotIn("handle_general_work", vars(blk))
        self.assertEqual(self.run_guarded(blk, 3), [0.0, 1.0, 2.0])
        with self.assertRaises(RuntimeError) as caught:
            self.run_guarded(blk, 8)
        self.assertIs(caught.exception.block, blk)

    # ------------------------------------------------------------------
    # Checks when a class is defined and when a block is made
    # ------------------------------------------------------------------
    def test_050_no_definition_warning_for_generated_classes(self):
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            @gr.sync_function
            def one(x: F32) -> F32:
                return x

            @gr.sync_function(per_item=True)
            def two(x: VEC4, y: VEC4) -> F32:
                return x[0] + y[0]

            @gr.sync_function
            def three(x: F32, *, out: F32, offset=1.0):
                out[:] = x + offset

            @gr.decim_function(decim=2)
            def four(x: F32) -> F32:
                return x[::2]

            @gr.interp_function(interp=2, in_sig=[F32], out_sig=[F32])
            def five(x):
                return np.repeat(x, 2)

            @gr.source_function
            def six(n) -> F32:
                return np.zeros(n, dtype=F32)

            @gr.sink_function
            def seven(x: F32):
                pass

            @gr.message_function("in")
            def eight(msg):
                pass

            for cls in (one, two, three, four, five, six, seven, eight):
                cls()
        self.assertEqual([str(w.message) for w in found], [])

    def test_051_no_definition_warning_for_mapping_and_ports(self):
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class mapping(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, in_sig={"a": F32, "b": VEC4}, out_sig={"c": F32})

                def work(self, inp, out):
                    return 0

            class general(gr.basic_block):
                def __init__(self):
                    gr.basic_block.__init__(self, in_sig={"a": F32}, out_sig={"c": F32})

                def general_work(self, inp, out):
                    return 0

            class per_item(gr.decim_block):
                def __init__(self):
                    super().__init__(decim=2)

                @gr.ports(per_item=True)
                def work(self, x: F32) -> F32:
                    return x[0]

            mapping(), general(), per_item(), power(), in_place(), item_limit()
        self.assertEqual([str(w.message) for w in found], [])

    def test_052_definition_warning_still_made(self):
        # a mapping signature does not hide a block without work
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class no_work(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, in_sig={"a": F32}, out_sig={"c": F32})

            no_work()
        self.assertEqual(len(found), 1)
        self.assertIn("no_work defines neither work", str(found[0].message))

    def test_053_signatures_left_out(self):
        # an own work that is not decorated needs its signatures
        class plain(gr.sync_block):
            def __init__(self):
                super().__init__()

            def work(self, input_items, output_items):
                return 0

        with self.assertRaisesRegex(TypeError, "in_sig and out_sig are missing"):
            plain()
        # function blocks and decorated work methods never give them
        for cls in (scale, add_one, reverse, limit, in_place, item_limit, increment):
            self.assertEqual(cls().name(), cls.__name__)
        # given, they have to agree with the function: types, and names where it has them
        with self.assertRaisesRegex(ValueError, "names its ports y, but the parameters of .* name them x"):
            class renamed(gr.sync_block):
                def __init__(self):
                    super().__init__(in_sig={"y": F32})

                @gr.ports(per_item=True)
                def work(self, x: F32) -> F32:
                    return x

            renamed()

    def test_054_mapping_names_the_returned_output(self):
        class named_output(gr.sync_block):
            def __init__(self):
                super().__init__(out_sig={"halved": VEC4})

            @gr.ports(per_item=True)
            def work(self, x: VEC4) -> VEC4:
                return x / 2

        blk = named_output()
        self.assertEqual((blk.input_names(), blk.output_names()), (("x",), ("halved",)))
        snk = keep(VEC4)
        self.tb.connect(ramp(4, VEC4), (blk, "x"))
        self.tb.connect((blk, "halved"), (snk, "inp"))
        self.tb.run()
        self.assertEqual(snk.items, [[0.0, 0.5, 1.0, 1.5]] * 4)

    # ------------------------------------------------------------------
    # Hier blocks declared with numpy types
    # ------------------------------------------------------------------
    def test_060_typed_hier_around_function_and_ports_blocks(self):
        with recorded_warnings(Warning) as found:
            hier = typed_pair()
            src, one, two, three = ramp(8), keep(), keep(), keep()
            self.tb.connect((src, "out"), (hier, "samples"))
            # fan-out from a named output of the hier block, and its other output
            self.tb.connect((hier, "scaled"), [one, (two, "inp")])
            self.tb.connect((hier, "doubled"), three)
        self.assertEqual([str(w.message) for w in found], [])
        inputs, outputs = gr.stream_ports(hier)
        self.assertEqual([(p.name, p.dtype, p.vlen) for p in inputs + outputs],
                         [("samples", F32, 1), ("scaled", F32, 1), ("doubled", F32, 1)])
        # what was passed is what is listed, outside and inside
        self.assertEqual(self.tb.blocks(), [src, hier, one, two, three])
        self.assertEqual([(c.src, c.src_port, c.dst, c.dst_port) for c in self.tb.connections()],
                         [(src, 0, hier, 0), (hier, 0, one, 0), (hier, 0, two, 0), (hier, 1, three, 0)])
        self.assertEqual(hier.blocks(), [hier.scale, hier.in_place])
        self.assertEqual([(c.src, c.src_port, c.dst, c.dst_port) for c in hier.connections()],
                         [(hier, 0, hier.scale, 0), (hier, 0, hier.in_place, 0),
                          (hier.scale, 0, hier, 0), (hier.in_place, 0, hier, 1)])
        with self.tb:
            self.tb.wait()
        self.assertEqual(one.items, [3.0 * i for i in range(8)])
        self.assertEqual(two.items, one.items)
        self.assertEqual(three.items, [2.0 * i for i in range(8)])
        # the arguments of connect undo it, names included
        self.tb.disconnect((hier, "scaled"), [one, (two, "inp")])
        self.assertEqual(ports_of(self.tb.connections()), [(0, 0), (1, 0)])
        with self.assertRaisesRegex(ValueError, "typed_pair 'typed_pair' has no output port named 'samples'"):
            self.tb.connect((hier, "samples"), one)

    def test_061_vector_in_hier_signature(self):
        for in_sig, out_sig, names in (([VEC4], [F32], (None, None)),
                                       ({"rows": VEC4}, {"sums": F32}, ("rows", "sums"))):
            hier = typed_rows(in_sig, out_sig)
            (inp,), (out,) = gr.stream_ports(hier)
            self.assertEqual((inp.name, inp.dtype, inp.shape, inp.vlen, inp.itemsize), (names[0], F32, (4,), 4, 16))
            self.assertEqual((out.name, out.dtype, out.shape, out.vlen, out.itemsize), (names[1], F32, (), 1, 4))
            src, snk = ramp(4, VEC4), keep()
            tb = gr.top_block()
            with recorded_warnings(gr.PortTypeWarning) as found:
                tb.connect(src, hier, snk)
            self.assertEqual(found, [])
            tb.run()
            self.assertEqual(snk.items, [6.0] * 4)
            # a stream into the vectors: the error says what the hier block takes
            with self.assertRaisesRegex(gr.ItemsizeMismatchError,
                                        r"is float32 \(a stream\), input 0 .*of typed_rows 'typed_rows' expects "
                                        r"float32 x 4. Insert a stream-to-vector conversion"):
                gr.top_block().connect(ramp(), typed_rows(in_sig, out_sig))

    def test_062_chain_does_not_know_types(self):
        # A chain is made from the io signatures of its ends: it has their item sizes, and neither
        # the types nor the names of a typed hier block at an end.
        first, last = typed_rows({"rows": VEC4}, {"sums": F32}), typed_pair()
        both = gr.chain("both", first, last)
        inputs, outputs = gr.stream_ports(both)
        self.assertEqual([(p.name, p.dtype, p.itemsize) for p in inputs], [(None, None, 16)])
        self.assertEqual([(p.name, p.dtype, p.itemsize) for p in outputs], [(None, None, 4)] * 2)
        self.assertEqual((both.input_names(), both.output_names()), ((None,), (None, None)))
        with self.assertRaisesRegex(ValueError, "the ports of hier_block2 'both' have no names"):
            self.tb.connect((both, "scaled"), keep())
        scaled, doubled, as_ints = keep(), keep(), keep(np.int32)
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(ramp(4, VEC4), both, scaled)
            self.tb.connect((both, 1), doubled)
            # nor is there a warning for another type of the same size
            self.tb.connect((both, 1), as_ints)
        self.assertEqual(found, [])
        self.tb.run()
        self.assertEqual((scaled.items, doubled.items), ([18.0] * 4, [12.0] * 4))
        # and run_block needs its types
        with self.assertRaisesRegex(TypeError, "the item type is not known: give out_types"):
            gr_unittest.run_block(gr.chain("again", typed_pair()), np.zeros(2, F32))

    def test_063_run_block_knows_the_types_of_a_typed_hier(self):
        scaled, doubled = gr_unittest.run_block(typed_pair(), [1, 2, 3])
        self.assertEqual((scaled.dtype, scaled.tolist()), (F32, [3.0, 6.0, 9.0]))
        self.assertEqual((doubled.dtype, doubled.tolist()), (F32, [2.0, 4.0, 6.0]))
        for in_sig, out_sig in (([VEC4], [F32]), ({"rows": VEC4}, {"sums": F32})):
            out = gr_unittest.run_block(typed_rows(in_sig, out_sig), [[0, 1, 2, 3], [4, 5, 6, 7]])
            self.assertEqual(out.tolist(), [6.0, 22.0])
        out = gr_unittest.run_block(reversed_rows(), list(range(8)))
        self.assertEqual((out.dtype, out.tolist()), (F32, [[3.0, 2.0, 1.0, 0.0], [7.0, 6.0, 5.0, 4.0]]))
        # types that are given are used, and compared with the declared ones as for a Python block
        with recorded_warnings(gr.PortTypeWarning) as found:
            out = gr_unittest.run_block(reversed_rows(), list(range(8)), in_types=F32, out_types=np.int32)
        self.assertEqual((out.dtype, out.shape), (np.int32, (2, 4)))
        self.assertEqual(len(found), 1)
        self.assertIn("output 0 of reversed_rows 'reversed_rows' is float32 x 4 and", str(found[0].message))
        # each side for itself; without types it is as it was
        half = typed_rows([VEC4], gr.io_signature(1, 1, 4))
        with self.assertRaisesRegex(TypeError, "output 0: the item type is not known: give out_types"):
            gr_unittest.run_block(half, [[0, 1, 2, 3]])
        self.assertEqual(gr_unittest.run_block(half, [[0, 1, 2, 3]], out_types=F32).tolist(), [6.0])
        with self.assertRaisesRegex(TypeError, "input 0: the item type is not known: give in_types"):
            gr_unittest.run_block(reversed_rows(typed=False), list(range(8)), out_types=F32)

    def test_064_typed_hier_in_fans(self):
        this_file = __file__

        class wrong_inside(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "wrong_inside", in_sig=[F32], out_sig=[F32, F32])
                self.sinks, self.sources = [keep(C64), keep(C64)], [ramp(4, C64), ramp(4, C64)]
                self.lines = []
                self.lines.append(sys._getframe().f_lineno + 1)
                self.connect(self, self.sinks)
                self.lines.append(sys._getframe().f_lineno + 1)
                self.connect(self.sources, self)

        # inside: the C++ connect takes these, so each edge of a fan gets the warning, at the caller
        with recorded_warnings(Warning) as found:
            hier = wrong_inside()
        self.assertEqual([w.category for w in found], [gr.PortTypeWarning] * 4)
        self.assertEqual([(w.filename, w.lineno) for w in found],
                         [(this_file, hier.lines[0])] * 2 + [(this_file, hier.lines[1])] * 2)
        texts = [str(w.message) for w in found]
        self.assertTrue(all(text.startswith("connect: inside wrong_inside 'wrong_inside', ") and
                            "the item sizes differ" in text for text in texts), texts)
        self.assertIn("input 0 of wrong_inside 'wrong_inside' is float32 (a stream) and is connected to "
                      "input 0 'inp' of keep 'keep', which expects complex64 (a stream)", texts[0])
        self.assertIn("is connected to output 0 of wrong_inside", texts[2])
        self.assertIn("is connected to output 1 of wrong_inside", texts[3])
        self.assertEqual(len(hier.connections()), 4)

        # outside: the same size and another type is a warning for that element of the fan only
        pair, as_ints = typed_pair(), keep(np.int32)
        self.lines = [sys._getframe().f_lineno + 2]
        with recorded_warnings(Warning) as found:
            self.tb.connect((pair, "doubled"), [keep(), (as_ints, "inp"), keep()])
        self.assertEqual([(w.category, w.filename, w.lineno) for w in found],
                         [(gr.PortTypeWarning, this_file, self.lines[0])])
        self.assertIn("output 1 'doubled' of typed_pair 'typed_pair' is float32 (a stream) and input 0 'inp' of "
                      "keep 'keep' expects int32 (a stream): both are 4 bytes per item", str(found[0].message))
        # and another size is the explained error of its class, with the elements before it connected
        with self.assertRaises(gr.ItemsizeMismatchError) as caught:
            self.tb.connect([ramp(), ramp(4, C64)], gr.hier_block2("two", in_sig=[F32, F32], out_sig=None))
        self.assertIn("is complex64 (a stream), input 1 of hier_block2 'two' expects float32 (a stream)",
                      str(caught.exception))
        self.assertEqual(ports_of(self.tb.connections()), [(1, 0)] * 3 + [(0, 0)])

    def test_065_adapters_next_to_typed_hier(self):
        with conversion_blocks():
            # The element of gr.to_stream() is the sample type of the output before it, where that
            # is known. A hier block made with sizes does not know it, so the input after it decides.
            adapter = gr.to_stream()
            gr.top_block().connect(reversed_rows(typed=False), adapter, keep(C64))
            self.assertEqual(adapter._made, (8, 2))
            adapter = gr.to_stream()
            with self.assertRaisesRegex(ValueError, r"gr.to_stream\(\) after output 0 of reversed_rows "
                                                    r"'reversed_rows', which is float32 x 4 .*makes items of 4 "
                                                    r"bytes \(one float32\)"):
                gr.top_block().connect(reversed_rows(), adapter, keep(C64))
            self.assertFalse(adapter.resolved)

            src, hier, snk = ramp(8), reversed_rows(), keep()
            to_vector, to_stream = gr.to_vector(4), gr.to_stream()
            self.tb.connect((src, "out"), to_vector, hier, to_stream, (snk, "inp"))
            self.assertEqual((to_vector._made, to_stream._made), ((4, 4), (4, 4)))
            self.assertEqual(self.tb.blocks(), [src, to_vector, hier, to_stream, snk])

            # inside, next to the hier block's own typed ports
            class in_streams(gr.hier_block2):
                def __init__(self):
                    gr.hier_block2.__init__(self, "in_streams", in_sig={"x": F32}, out_sig={"y": F32})
                    self.to_vector, self.to_stream, self.reverse = gr.to_vector(4), gr.to_stream(), reverse()
                    self.connect((self, "x"), self.to_vector, self.reverse, self.to_stream, (self, "y"))

            inner = in_streams()
            self.assertEqual((inner.to_vector._made, inner.to_stream._made), ((4, 4), (4, 4)))
            self.assertEqual(inner.blocks(), [inner.to_vector, inner.reverse, inner.to_stream])
            out = gr_unittest.run_block(inner, list(range(8)))
        self.tb.run()
        self.assertEqual(snk.items, [3.0, 2.0, 1.0, 0.0, 7.0, 6.0, 5.0, 4.0])
        self.assertEqual(out.tolist(), snk.items)

    def test_066_raise_block_errors_inside_typed_hier(self):
        hier = typed_limit()
        with self.assertRaisesRegex(RuntimeError, "3 is too much") as caught:
            self.run_guarded(hier)
        self.assertIs(caught.exception.block, hier.limit)
        # by name, in a fan, and without an error
        tb = gr.top_block(raise_block_errors=True)
        src, hier, one, two = ramp(3), typed_limit(), keep(), keep()
        tb.connect(src, hier)
        tb.connect((hier, "limited"), [one, two])
        tb.run()
        self.assertEqual((one.items, two.items), ([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]))

    def test_067_no_definition_warning_for_typed_hier(self):
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class around(gr.hier_block2):
                def __init__(self):
                    gr.hier_block2.__init__(self, "around", in_sig={"iq": gr.vector(C64, 4)}, out_sig=[F32, F32])
                    self.power, self.item_limit, self.add_one = power(), item_limit(), add_one()
                    self.connect((self, "iq"), (self.power, "iq"))
                    self.connect((self.power, "power"), [self.item_limit, self.add_one])
                    self.connect([self.item_limit, self.add_one], self)

            around(), typed_pair(), typed_rows({"rows": VEC4}, [F32]), reversed_rows(), typed_limit()
            gr.chain("both", typed_pair(), scale())
            gr.hier_block2("empty", in_sig=None, out_sig=[])
        self.assertEqual([str(w.message) for w in found], [])

    # ------------------------------------------------------------------
    # Tagged stream blocks
    # ------------------------------------------------------------------
    def test_070_tagged_stream_name_names_and_ports(self):
        blk = reverse_packet()
        self.assertEqual(blk.name(), "reverse_packet")
        self.assertEqual((blk.input_names(), blk.output_names()), (("packet",), ("reversed",)))
        inputs, outputs = gr.stream_ports(blk)
        self.assertEqual([(p.name, p.dtype, p.vlen) for p in inputs + outputs],
                         [("packet", np.dtype(U8), 1), ("reversed", np.dtype(U8), 1)])
        self.assertEqual(blk.inputs[0], gr.stream_port_of(blk["packet"], 'input'))
        self.assertEqual(blk.length_tag_key, KEY)
        # gr.ports: the names are those of the parameters, and the name is still the default
        blk = double_packet()
        self.assertEqual((blk.name(), blk.input_names(), blk.output_names()), ("double_packet", ("packet",), (None,)))
        self.assertEqual(gr.stream_ports(blk)[1][0].dtype, np.dtype(U8))
        # the length tag key stays required
        with self.assertRaisesRegex(TypeError, "missing 1 required positional argument: 'length_tag_key'"):
            gr.tagged_stream_block("x", [U8], [U8])
        with self.assertRaisesRegex(TypeError, "length_tag_key must be a str or a PMT symbol, not NoneType"):
            gr.tagged_stream_block("x", [U8], [U8], None)

    def test_071_tagged_stream_run_block(self):
        data, in_tags = packets(3, 1, 4)
        result = gr_unittest.run_block(reverse_packet(), data, in_tags=in_tags, tags=True)
        self.assertEqual(result.data.tolist(), [2, 1, 0, 3, 7, 6, 5, 4])
        self.assertEqual(length_tags(result.tags), [(0, 3), (3, 1), (4, 4)])
        result = gr_unittest.run_block(double_packet(), data, in_tags=in_tags, tags=True)
        self.assertEqual(result.data.tolist(), [0, 1, 2, 0, 1, 2, 3, 3, 4, 5, 6, 7, 4, 5, 6, 7])
        self.assertEqual(length_tags(result.tags), [(0, 6), (6, 2), (8, 8)])
        # another tag on the first item of a packet follows the packet
        result = gr_unittest.run_block(double_packet(), data, in_tags=in_tags + [(3, "burst", 7)], tags=True)
        self.assertEqual([(tag.offset, pmt.to_python(tag.value)) for tag in result.tags
                          if pmt.symbol_to_string(tag.key) == "burst"], [(6, 7)])

    def test_072_tagged_stream_connected_by_name_and_in_a_chain(self):
        data, in_tags = packets(2, 3)
        src = gr_unittest.array_source(data, tags=in_tags)
        first, second, snk = reverse_packet(), double_packet(), gr_unittest.array_sink(U8)
        self.tb.connect(src >> first["packet"])
        self.tb.connect((first, "reversed"), (second, "packet"))
        self.tb.connect(gr.chain("last", second) >> snk)
        self.tb.run()
        self.assertEqual(snk.data().tolist(), [1, 0, 1, 0, 4, 3, 2, 4, 3, 2])
        self.assertEqual(length_tags(snk.tags()), [(0, 4), (4, 6)])
        with self.assertRaisesRegex(ValueError, "reverse_packet 'reverse_packet' has no input port named 'reversed'"):
            self.tb.connect(src >> first["reversed"])

    def test_073_tagged_stream_raise_block_errors(self):
        data, in_tags = packets(2, 3, 1)
        # run_block raises what work raised
        with self.assertRaisesRegex(OverflowError, "a packet of 3 items"):
            gr_unittest.run_block(failing_packet(), data, in_tags=in_tags)
        # and what the packet handling of the base class raised
        with self.assertRaisesRegex(RuntimeError, "reverse_packet: missing length tag 'packet_len' on input 0: "
                                    "a packet has to start at item 2"):
            gr_unittest.run_block(reverse_packet(), data, in_tags=in_tags[:1])
        # in a flowgraph of one's own: both reach the caller of run(), and say which block it was
        for blk, tags, error in ((failing_packet(), in_tags, OverflowError),
                                 (reverse_packet(), in_tags[:1], RuntimeError)):
            tb = gr.top_block(raise_block_errors=True)
            src, snk = gr_unittest.array_source(data, tags=tags), gr_unittest.array_sink(U8)
            tb.connect(src >> blk >> snk)
            with self.assertRaises(error) as caught:
                tb.run()
            self.assertIs(caught.exception.block, blk)
            # The error stops the flowgraph, which may be before the sink
            # was given the packet that got through.
            self.assertIn(sorted(snk.data().tolist()), ([], [0, 1]))
        # a block that does not fail runs as ever with the option
        self.assertEqual(gr_unittest.run_block(failing_packet(), *packets(2, 1)[:1],
                                               in_tags=packets(2, 1)[1]).tolist(), [0, 1, 2])

    def test_074_tagged_stream_bad_results(self):
        class returns(gr.tagged_stream_block):
            def __init__(self, value):
                gr.tagged_stream_block.__init__(self, "returns", [U8], [U8], KEY)
                self.value = value

            def work(self, input_items, output_items):
                return self.value

        data, in_tags = packets(2)
        for value, error, text in (
                (None, TypeError, "returns: work\\(\\) must return the number of items in the output packet, not None"),
                (1.0, TypeError, "returns \\(tagged_stream_block 'returns'\\): work\\(\\) returned 1.0 \\(of type "
                                 "float\\); it must return the number of items in the output packet as an int"),
                ("two", ValueError, "work\\(\\) returned 'two' \\(of type str\\)")):
            with self.assertRaisesRegex(error, text):
                gr_unittest.run_block(returns(value), data, in_tags=in_tags)
        # a numpy integer is a number of items
        self.assertEqual(len(gr_unittest.run_block(returns(np.int64(2)), data, in_tags=in_tags)), 2)

    def test_075_tagged_stream_definition_checks(self):
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class only_work(gr.tagged_stream_block):
                def __init__(self):
                    super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key=KEY)

                def work(self, input_items, output_items):
                    return 0

            class with_length(only_work):
                def calculate_output_stream_length(self, ninput_items):
                    return ninput_items[0]

                def parse_length_tags(self, tags):
                    return super().parse_length_tags(tags)

            class sink(gr.tagged_stream_block):
                def __init__(self):
                    super().__init__(in_sig=[U8], out_sig=None, length_tag_key=KEY)

                def work(self, input_items, output_items):
                    return 0

            only_work(), with_length(), sink(), reverse_packet(), double_packet(), failing_packet()
        self.assertEqual([str(w.message) for w in found], [])

        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class general(gr.tagged_stream_block):
                def __init__(self):
                    super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key=KEY)

                def general_work(self, input_items, output_items):
                    return 0

            class one_argument(gr.tagged_stream_block):
                def work(self, input_items):
                    return 0

            class no_work(gr.tagged_stream_block):
                def __init__(self):
                    super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key=KEY)

            no_work()
        texts = [str(w.message) for w in found]
        self.assertEqual(len(texts), 3, texts)
        self.assertIn("general defines general_work() but no work(): a gr.tagged_stream_block only calls work(",
                      texts[0])
        self.assertIn("one_argument.work(self, input_items) cannot be called the way GNU Radio calls it", texts[1])
        self.assertIn("no_work defines neither work(self, input_items, output_items) itself nor inherits it from "
                      "a base class, but it is a gr.tagged_stream_block with stream ports", texts[2])
        # leaving out both signatures with a classic work is the TypeError of the other blocks
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.BlockDefinitionWarning)

            class no_signatures(gr.tagged_stream_block):
                def __init__(self):
                    super().__init__(length_tag_key=KEY)

                def work(self, input_items, output_items):
                    return 0

        with self.assertRaisesRegex(TypeError, "no_signatures 'no_signatures': in_sig and out_sig are missing, "
                                    "and work\\(\\) is not decorated with gr.ports"):
            no_signatures()

    # ------------------------------------------------------------------
    # block[port] and >>
    # ------------------------------------------------------------------
    def test_080_chain_of_function_and_named_blocks(self):
        src, blk, plus, snk = ramp(4), scale(), add_one(), keep()
        self.assertIsInstance(blk["x"], gr.block_port)
        chain = src["out"] >> blk >> plus[0] >> snk["inp"]
        self.assertIsInstance(chain, gr.port_chain)
        self.assertEqual(repr(chain), "<gr.port_chain ramp['out'] >> scale >> add_one[0] >> keep['inp']>")
        self.tb.connect(chain)
        # what was passed is what is listed
        self.assertEqual(self.tb.blocks(), [src, blk, plus, snk])
        self.assertEqual(self.tb.connections(), [(src, 0, blk, 0), (blk, 0, plus, 0), (plus, 0, snk, 0)])
        self.assertTrue(all(c.src is a and c.dst is b for c, a, b in zip(
            self.tb.connections(), (src, blk, plus), (blk, plus, snk))))
        self.tb.run()
        self.assertEqual(snk.items, [1.0, 3.0, 5.0, 7.0])
        self.tb.disconnect(chain)
        self.assertEqual((self.tb.blocks(), self.tb.connections()), ([], []))
        # names are looked up by connect, before anything is connected: in the middle of a chain a
        # name is needed in both directions
        with self.assertRaisesRegex(ValueError, "scale 'scale' has no output port named 'x'"):
            self.tb.connect(src >> plus >> blk["x"] >> snk)
        self.assertEqual(self.tb.connections(), [])
        self.tb.connect(src >> blk["x"])
        self.assertEqual(self.tb.connections(), [(src, 0, blk, 0)])

    def test_081_fans_and_chains(self):
        src, one, two, both, snk = ramp(4), scale(), scale(gain=3.0), add(), keep()
        # the elements of a fan are endpoints, so block[port] is one
        self.tb.connect(src["out"], [one["x"], two[0]])
        self.tb.connect([one, two[0]], both["a"])
        self.tb.connect(both >> snk)
        self.assertEqual(ports_of(self.tb.connections()), [(0, 0), (0, 0), (0, 0), (0, 1), (0, 0)])
        self.tb.run()
        self.assertEqual(snk.items, [0.0, 5.0, 10.0, 15.0])
        # >> takes single endpoints: a fan is an argument of connect, not a side of >>
        for make in (lambda: src >> [one, two], lambda: [one, two] >> both, lambda: (src >> one) >> [two, both],
                     lambda: gr.port_chain(src, [one, two], both)):
            with self.assertRaises(TypeError):
                make()
        # and a chain is not an element of a fan, nor an endpoint next to one
        with self.assertRaisesRegex(ValueError, "Unable to coerce .* in a list of endpoints"):
            self.tb.connect(src, [one >> both, two])
        with self.assertRaisesRegex(ValueError, "a chain made with >> must be the only argument"):
            self.tb.connect(src >> one, [two, both])

    def test_082_adapters_in_a_chain(self):
        with conversion_blocks():
            src, to_vec, rows, to_str, snk = ramp(16), gr.to_vector(4), reverse(), gr.to_stream(), keep()
            chain = src >> to_vec >> rows >> to_str >> snk
            self.assertEqual(chain.endpoints, (src, to_vec, rows, to_str, snk))
            self.assertFalse(to_vec.resolved)
            self.tb.connect(chain)
            self.assertTrue(to_vec.resolved and to_str.resolved)
            # the adapters are listed as they were passed
            self.assertEqual(self.tb.blocks(), [src, to_vec, rows, to_str, snk])
            self.tb.run()
            self.assertEqual(snk.items[:8], [3.0, 2.0, 1.0, 0.0, 7.0, 6.0, 5.0, 4.0])
            self.tb.disconnect(chain)
            self.assertEqual(self.tb.connections(), [])

            # an adapter on the left of >>, next to a tuple and next to block[port]
            tb, src, snk = gr.top_block(), ramp(8), keep(VEC4)
            tb.connect((src, "out") >> gr.to_vector(4) >> (snk, "inp"))
            tb.connect(src["out"] >> gr.to_vector(4) >> keep(VEC4)["inp"])
            self.assertEqual(len(tb.connections()), 4)
            tb.run()
            self.assertEqual(snk.items, [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])

            # the rules of adapters are those of connect: checked before anything is connected
            tb = gr.top_block()
            with self.assertRaisesRegex(ValueError, "cannot be the last endpoint"):
                tb.connect(ramp() >> gr.to_vector(4))
            with self.assertRaisesRegex(ValueError, "are next to each other"):
                tb.connect(ramp() >> gr.to_vector(4) >> gr.to_stream() >> keep())
            with self.assertRaisesRegex(ValueError, "is not a block yet"):
                tb.disconnect(ramp() >> gr.to_vector(4) >> keep(VEC4))
            self.assertEqual(tb.connections(), [])
        # >> only lists: no gr-blocks is needed before connect
        self.assertIsInstance(gr.to_vector(4) >> gr.to_stream(), gr.port_chain)
        self.assertIsInstance((ramp(), 0) >> gr.to_vector(4), gr.port_chain)
        self.assertIsInstance(gr.to_vector(4) >> (keep(VEC4), "inp"), gr.port_chain)

    def test_083_typed_hier_blocks(self):
        this_file = __file__

        class inside(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "inside", in_sig={"samples": F32}, out_sig={"scaled": F32, "more": F32})
                self.scale, self.add_one = scale(), add_one()
                self.connect(self["samples"] >> self.scale["x"])
                self.connect(self.scale >> self["scaled"])
                self.connect(self.scale >> self.add_one >> self["more"])

        src, hier, scaled, more = ramp(4), inside(), keep(), keep()
        self.assertEqual(len(hier.connections()), 4)
        self.tb.connect(src >> hier["samples"])
        self.tb.connect(hier["scaled"] >> scaled)
        self.tb.connect(hier["more"] >> more["inp"])
        self.tb.run()
        self.assertEqual((scaled.items, more.items), ([0.0, 2.0, 4.0, 6.0], [1.0, 3.0, 5.0, 7.0]))
        self.assertEqual(gr.stream_port_of(hier["more"], 'output').dtype, np.dtype(F32))
        self.assertEqual(gr.stream_port_of(hier["more"], 'output'), gr.stream_ports(hier)[1][1])

        # the warning for another type of the same size is located at the caller of connect
        as_ints = keep(np.int32)
        line = sys._getframe().f_lineno + 2
        with recorded_warnings(Warning) as found:
            self.tb.connect(hier["more"] >> as_ints)
        self.assertEqual([(w.category, w.filename, w.lineno) for w in found], [(gr.PortTypeWarning, this_file, line)])
        # and another size is explained
        with self.assertRaises(gr.ItemsizeMismatchError) as caught:
            self.tb.connect(ramp(4, C64) >> inside()["samples"])
        self.assertIn("is complex64 (a stream), input 0 'samples' of inside 'inside' expects float32 (a stream)",
                      str(caught.exception))
        with self.assertRaisesRegex(ValueError, "inside 'inside' has no output port named 'samples'"):
            self.tb.connect(hier["samples"] >> keep())

    def test_084_chain_and_port_chain_are_two_things(self):
        self.assertIsNot(gr.chain, gr.port_chain)
        src, snk = ramp(4), keep()
        series = gr.chain("series", scale(), add_one())
        self.assertIsInstance(series, gr.hier_block2)
        chain = src >> series >> snk
        self.assertIsInstance(chain, gr.port_chain)
        self.assertIsInstance(series[0], gr.block_port)
        self.tb.connect(chain)
        self.tb.run()
        self.assertEqual(snk.items, [1.0, 3.0, 5.0, 7.0])
        self.assertEqual(self.tb.blocks(), [src, series, snk])
        # gr.chain takes blocks; what >> and block[port] make are not blocks
        with self.assertRaisesRegex(TypeError, "chain element 0 is not a block"):
            gr.chain("wrong", scale() >> add_one())
        with self.assertRaisesRegex(TypeError, "chain element 1 is not a block"):
            gr.chain("wrong", scale(), add_one()[0])

    def test_085_with_statement_and_raise_block_errors(self):
        src, blk, snk = ramp(4), scale(), keep()
        with gr.top_block() as tb:
            # connecting needs the lock in a flowgraph that runs
            with tb.locked():
                tb.connect(src["out"] >> blk >> snk["inp"])
            tb.wait()
        self.assertEqual(snk.items, [0.0, 2.0, 4.0, 6.0])

        tb = gr.top_block(raise_block_errors=True)
        blk, snk = fails(), keep()
        tb.connect(ramp(4) >> blk["x"])
        tb.connect(blk >> snk)
        with self.assertRaises(KeyError) as caught:
            tb.run()
        self.assertIs(caught.exception.block, blk)

    def test_086_stream_port_of_block_port(self):
        blk = power()
        port = gr.stream_port_of(blk["iq"], 'input')
        self.assertEqual((port.name, port.index, port.vlen, port.dtype.base), ("iq", 0, 4, np.dtype(C64)))
        self.assertEqual(port, gr.stream_port_of((blk, "iq"), 'input'))
        self.assertEqual(gr.stream_port_of(blk[0], 'output'), blk.outputs[0])
        self.assertEqual(gr.stream_port_of(scale()["x"], 'input').name, "x")
        with self.assertRaisesRegex(ValueError, "has no output port named 'iq'"):
            gr.stream_port_of(blk["iq"], 'output')
        with self.assertRaises(IndexError):
            gr.stream_port_of(blk[3], 'input')
        # a chain is not an endpoint
        with self.assertRaisesRegex(TypeError, "an endpoint is a block or a \\(block, port\\) pair"):
            gr.stream_port_of(blk >> keep(), 'output')

    def test_087_pubsub_top_block(self):
        tb = settings_top(raise_block_errors=True)
        self.assertIs(type(tb).__getitem__, pubsub.__getitem__)
        seen = []
        only_here = []
        tb.subscribe("gain", seen.append)

        @tb.subscribe("gain")
        def doubled(value):
            seen.append(2 * value)

        @tb.publish("rate")
        def rate():
            return 32000

        tb["gain"] = 3
        self.assertEqual((seen, tb["gain"], tb["rate"], tb["nothing"]), ([3, 6], 3, 32000, None))
        self.assertTrue("gain" in tb and "nope" not in tb)
        with tb.subscribed("gain", only_here.append):
            tb["gain"] = 4
        tb["gain"] = 5
        self.assertEqual((seen, only_here), ([3, 6, 4, 8, 5, 10], [4]))
        self.assertEqual(sorted(tb), ["gain", "nothing", "rate"])
        self.assertNotIsInstance(tb[0], gr.block_port)
        # and it is the flowgraph it was: chains, names, the with statement
        src, blk, snk = ramp(4), scale(), keep()
        tb.connect(src >> blk >> snk)
        with tb:
            tb.wait()
        self.assertEqual(snk.items, [0.0, 2.0, 4.0, 6.0])
        self.assertEqual(tb.blocks(), [src, blk, snk])

    def test_088_both_class_hooks_run(self):
        # A class that is a block and a container: the container keeps self[key], and the mistakes in
        # the block are still reported when the class is defined
        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class settings_block(gr.sync_block, pubsub):
                def __init__(self):
                    gr.sync_block.__init__(self, in_sig=[F32], out_sig=[F32])
                    pubsub.__init__(self)

                def work(self, input_items):
                    return 0

        self.assertEqual(len(found), 1)
        self.assertIn("settings_block.work(self, input_items) cannot be called", str(found[0].message))
        self.assertIs(settings_block.__getitem__, pubsub.__getitem__)

        # the error of gr.ports on the work of a basic_block comes first, as before
        with self.assertRaisesRegex(TypeError, "gr.ports is on work, but a gr.basic_block calls general_work"):
            class wrong(gr.basic_block, pubsub):
                @gr.ports
                def work(self, x: F32) -> F32:
                    return x

        with recorded_warnings(gr.BlockDefinitionWarning) as found:
            class general(gr.basic_block, pubsub):
                def __init__(self):
                    gr.basic_block.__init__(self, in_sig=[F32], out_sig=[F32])
                    pubsub.__init__(self)

                def general_work(self, input_items, output_items):
                    return 0

            class packet_settings(gr.tagged_stream_block, pubsub):
                def __init__(self):
                    gr.tagged_stream_block.__init__(self, in_sig=[U8], out_sig=[U8], length_tag_key=KEY)
                    pubsub.__init__(self)

                def work(self, input_items, output_items):
                    return 0

        self.assertEqual(found, [])
        for cls in (general, packet_settings):
            blk = cls()
            blk["key"] = 1
            self.assertEqual((blk["key"], list(blk)), (1, ["key"]))
        # a block without a container has block[port], with or without the checks
        self.assertIsInstance(reverse_packet()["packet"], gr.block_port)
        self.assertIsInstance(gr.msg_block()[0], gr.block_port)
        self.assertIsInstance(increment()[0], gr.block_port)

    # ------------------------------------------------------------------
    # Matrices and tensors whose dimensions are parameters
    # ------------------------------------------------------------------
    def shapes(self, blk):
        inputs, outputs = gr.stream_ports(blk)
        return [port.shape for port in inputs], [port.shape for port in outputs]

    def run_shaped(self, *points, **options):
        """Connect the points, the last of which is a keep, run, and return what arrived."""
        tb = gr.top_block(**options)
        tb.connect(*points)
        try:
            tb.run()
        finally:
            tb.disconnect_all()
        return np.array(points[-1].items, dtype=F32)

    def test_100_matrix_and_tensor_of_parameters(self):
        described = gr.matrix(F32, "m", "n")
        self.assertEqual(repr(described), "gr.matrix(float32, 'm', 'n')")
        self.assertEqual(repr(gr.matrix(C64, 4, "n")), "gr.matrix(complex64, 4, 'n')")
        self.assertEqual(repr(gr.matrix(F32, rows="m", cols=lambda m: 2 * m)), "gr.matrix(float32, 'm', <lambda>(m))")
        self.assertEqual(repr(gr.tensor(F32, ("c", "n"))), "gr.tensor(float32, ('c', 'n'))")
        self.assertEqual(repr(gr.tensor("int16", ["c", 8, lambda n: n // 2])),
                         "gr.tensor(int16, ('c', 8, <lambda>(n)))")
        self.assertEqual(repr(gr.vector(F32, ("m", "n"))), "gr.vector(float32, ('m', 'n'))")
        # not item types yet, and not the types they describe
        for item in (described, gr.tensor(F32, ("c", "n"))):
            self.assertNotIsInstance(item, gr.vector)
            self.assertNotIsInstance(item, tuple)
        self.assertEqual(described.parameters, ("m", "n"))
        self.assertEqual(gr.tensor(F32, ("c", lambda n, c: n * c, "k")).parameters, ("c", "n", "k"))
        # they become the type that was written
        made = described.resolve({"m": 2, "n": 3}, "here")
        self.assertIs(type(made), gr.matrix)
        self.assertEqual((repr(made), made.rows, made.cols), ("gr.matrix(float32, 2, 3)", 2, 3))
        made = gr.tensor(F32, ["c", 8, lambda n: n // 2]).resolve({"c": 3, "n": 4}, "here")
        self.assertIs(type(made), gr.tensor)
        self.assertEqual((repr(made), made.ndim), ("gr.tensor(float32, (3, 8, 2))", 3))
        self.assertIs(type(gr.vector(F32, ("m", "n")).resolve({"m": 2, "n": 3}, "here")), gr.vector)
        # with numbers only they are what they were
        self.assertIs(type(gr.matrix(F32, 2, 3)), gr.matrix)
        self.assertIs(type(gr.tensor(F32, (2, 3))), gr.tensor)

    def test_101_matrix_and_tensor_errors(self):
        # the numbers next to a name are checked at once, in the words of the type
        for args, error, message in (
                ((F32, "n", 0), ValueError, "gr.matrix: cols must be at least 1, not 0"),
                ((F32, 2.5, "n"), TypeError, "gr.matrix: rows must be an integer, not 2.5"),
                ((F32, "class", 2), TypeError, "gr.matrix: rows must be an integer, not 'class'"),
                ((F32, "4", "n"), TypeError, "gr.matrix: rows must be an integer, not '4'"),
                ((None, "m", "n"), TypeError, "gr.vector: the element type must be a numpy data type, not None")):
            with self.assertRaises(error) as caught:
                gr.matrix(*args)
            self.assertEqual(str(caught.exception), message)
        for args, error, message in (
                ((F32, ("n", 0)), ValueError, "gr.tensor: every dimension of the shape must be at least 1, not 0"),
                ((F32, ("n", "4")), TypeError, "gr.tensor: every dimension of the shape must be an integer, not '4'"),
                ((F32, "n"), TypeError, "gr.tensor: the shape must be a tuple of ints, as in (3, 224, 224), not 'n'")):
            with self.assertRaises(error) as caught:
                gr.tensor(*args)
            self.assertEqual(str(caught.exception), message)
        # the value of a parameter: the port and the parameter are named
        with self.assertRaises(ValueError) as caught:
            row_sums(m=0)
        self.assertEqual(str(caught.exception), "row_sums(): parameter 'x' (gr.matrix(float32, 'm', 'n')): m=0 is "
                                                "less than 1; it must be an integer of at least 1")
        with self.assertRaises(TypeError) as caught:
            row_sums(n=2.5)
        self.assertEqual(str(caught.exception), "row_sums(): parameter 'x' (gr.matrix(float32, 'm', 'n')): n=2.5 "
                                                "is not an integer; it must be an integer of at least 1")
        with self.assertRaisesRegex(ValueError, r"pairs_summed\(\): the return annotation \(gr.matrix\(float32, "
                                                r"'c', <lambda>\(n\)\)\): <lambda>\(n\) returned 0 for n=1"):
            pairs_summed(n=1)
        with self.assertRaisesRegex(ValueError, r"parameter 'x' \(gr.tensor\(float32, \('c', 'n', 2\)\)\): c=-1 is"):
            pairs_summed(c=-1)
        # a name that is not a parameter of the block, when the function is decorated
        with self.assertRaisesRegex(TypeError, r"gr.sync_function: .*parameter 'x' \(gr.matrix\(float32, 'm', "
                                               r"'k'\)\) depends on 'k', which is not a parameter of the block"):
            @gr.sync_function
            def unknown(x: gr.matrix(F32, "m", "k"), *, m=2) -> F32:
                return x
        # only function blocks give them their values
        with self.assertRaisesRegex(TypeError, r"is annotated gr.tensor\(float32, \('c', 2\)\), whose shape "
                                               r"depends on a parameter"):
            class in_a_class(gr.sync_block):
                @gr.ports
                def work(self, x: gr.tensor(F32, ("c", 2))) -> F32:
                    return x
        with self.assertRaises(TypeError):
            gr.sync_block("refused", [gr.matrix(F32, "m", 2)], None)

    def test_102_blocks_with_matrix_and_tensor_parameters(self):
        self.assertEqual(self.shapes(row_sums()), ([(2, 4)], [(2,)]))
        blk = row_sums(m=3, n=5)
        self.assertEqual(self.shapes(blk), ([(3, 5)], [(3,)]))
        self.assertEqual(blk.inputs[0].name, "x")
        self.assertIsInstance(blk, row_sums)
        data = numbers(7, (3, 5))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data.sum(axis=2))
        # the parameter is fixed with the port
        with self.assertRaisesRegex(AttributeError, "the parameter 'm' gives a port its shape"):
            blk.m = 4
        blk.m = 3
        # a tensor in, a matrix with a computed dimension out
        blk = pairs_summed(c=3, n=6)
        self.assertEqual(self.shapes(blk), ([(3, 6, 2)], [(3, 3)]))
        data = numbers(4, (3, 6, 2))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data.sum(axis=3)[:, :, ::2])

        # in_sig and out_sig of the decorator, and several outputs
        @gr.sync_function(in_sig=[gr.matrix(F32, "m", "n")], out_sig=[gr.tensor(F32, ("n", "m"))])
        def turned(x, *, m=2, n=3):
            return x.transpose(0, 2, 1)

        self.assertEqual(self.shapes(turned(m=4)), ([(4, 3)], [(3, 4)]))
        data = numbers(5, (4, 3))
        np.testing.assert_array_equal(gr_unittest.run_block(turned(m=4), data), data.transpose(0, 2, 1))

        @gr.sync_function
        def split(x: gr.matrix(F32, "m", "n"), *, m=2, n=3) -> gr.function_blocks._output_ports(
                (gr.vector(F32, "n"), gr.matrix(F32, "n", "m"))):
            return x[:, 0], x.transpose(0, 2, 1)

        self.assertEqual(self.shapes(split(n=5)), ([(2, 5)], [(5,), (5, 2)]))
        data = numbers(3, (2, 5))
        first, second = gr_unittest.run_block(split(n=5), data)
        np.testing.assert_array_equal(first, data[:, 0])
        np.testing.assert_array_equal(second, data.transpose(0, 2, 1))

        # the rate and the shape from parameters
        @gr.decim_function(decim="d")
        def every(x: gr.matrix(F32, "m", 2), *, d=2, m=2) -> gr.matrix(F32, "m", 2):
            return x[::d]

        data = numbers(12, (3, 2))
        np.testing.assert_array_equal(gr_unittest.run_block(every(d=4, m=3), data), data[::4])

    # ------------------------------------------------------------------
    # Windows of shaped items
    # ------------------------------------------------------------------
    def test_110_window_of_matrices(self):
        seen = set()

        @gr.sync_function(window=3, hop=2)
        def newest_and_sum(x: gr.matrix(F32, 2, 3)) -> gr.function_blocks._output_ports(
                (gr.matrix(F32, 2, 3), gr.tensor(F32, (2, 3)))):
            seen.add(x.shape[1:])
            return x[:, -1], x.sum(axis=1)

        data = numbers(40, (2, 3))
        frames = frames_of(data, 3, 2)
        newest, total = gr_unittest.run_block(newest_and_sum(), data)
        self.assertEqual(seen, {(3, 2, 3)})
        np.testing.assert_array_equal(newest, frames[:, -1])
        np.testing.assert_array_equal(total, frames.sum(axis=1))
        self.assertEqual(self.shapes(newest_and_sum()), ([(2, 3)], [(2, 3), (2, 3)]))
        # one frame per call
        seen.clear()

        @gr.sync_function(window=3, hop=2, per_item=True)
        def one_frame(x: gr.matrix(F32, 2, 3)) -> gr.matrix(F32, 2, 3):
            seen.add(x.shape)
            return x[-1]

        np.testing.assert_array_equal(gr_unittest.run_block(one_frame(), data), frames[:, -1])
        self.assertEqual(seen, {(3, 2, 3)})
        # and in a class
        blk = newest_matrix()
        self.assertEqual(self.shapes(blk), ([(2, 3)], [(2, 3)]))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), frames[:, -1])

    def test_111_window_and_shape_of_parameters(self):
        self.assertEqual(self.shapes(window_sums()), ([(2, 2)], [(2,)]))
        blk = window_sums(w=6, h=3, m=5)
        self.assertEqual(self.shapes(blk), ([(5, 2)], [(5,)]))
        info = type(blk).work.__gr_ports__
        self.assertEqual((info.window, info.hop, blk.history(), blk.relative_rate()), (6, 3, 4, 1 / 3))
        self.assertIsInstance(blk, window_sums)
        self.assertIsInstance(blk, gr.decim_block)
        data = numbers(30, (5, 2))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), frames_of(data, 6, 3).sum(axis=(1, 3)))
        for name in ("w", "h", "m"):
            with self.assertRaisesRegex(AttributeError, "the parameter '%s' gives a port its shape or the block "
                                                        "its rate" % name):
                setattr(blk, name, 7)
        with self.assertRaisesRegex(ValueError, r"window_sums\(\): hop: h=0 is less than 1"):
            window_sums(h=0)
        # the window is the length of the vectors that leave
        blk = blocks_of(w=5)
        self.assertEqual(self.shapes(blk), ([()], [(5,)]))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, numbers(20)), numbers(4, (5,)))

    # ------------------------------------------------------------------
    # Batched function blocks with matrices
    # ------------------------------------------------------------------
    def test_120_batched_with_matrices(self):
        for n in (4, 3):
            blk = solve(n=n)
            self.assertEqual(self.shapes(blk), ([(n, n), (n,)], [(n,)]))
            a = (np.eye(n) * np.arange(2, 52)[:, None, None]).astype(C64)
            b = numbers(50, (n,), C64) + 1j
            with recorded_warnings(RuntimeWarning) as found:
                out = gr_unittest.run_block(blk, [a, b])
            self.assertEqual(found, [])
            np.testing.assert_allclose(out, b / np.arange(2, 52)[:, None], rtol=1e-6)
            # called with whole batches from the first call on that could tell
            self.assertIs(blk.__dict__.get('_gr_batched'), True)

        blk = gram(m=3, n=2)
        data = numbers(30, (3, 2))
        with recorded_warnings(RuntimeWarning) as found:
            out = gr_unittest.run_block(blk, data)
        self.assertEqual(found, [])
        np.testing.assert_array_equal(out, data @ data.transpose(0, 2, 1))

        # a function that does not keep the promise is called per item, and says so
        @gr.sync_function(batched=True)
        def normalised(x: gr.matrix(F32, "m", "n"), *, m=2, n=2) -> gr.matrix(F32, "m", "n"):
            return x / x.max()

        data = numbers(20, (2, 2)) + 1
        with recorded_warnings(RuntimeWarning) as found:
            out = gr_unittest.run_block(normalised(), data)
        self.assertEqual(len(found), 1)
        self.assertIn("normalised 'normalised': batched=True, but", str(found[0].message))
        np.testing.assert_array_equal(out, data / data.max(axis=(1, 2), keepdims=True))

    def test_121_batched_with_window(self):
        blk = frame_power()
        self.assertEqual(self.shapes(blk), ([(2, 2)], [()]))
        data = numbers(60, (2, 2))
        with recorded_warnings(RuntimeWarning) as found:
            out = gr_unittest.run_block(blk, data)
        self.assertEqual(found, [])
        np.testing.assert_array_equal(out, (frames_of(data, 4, 2) ** 2).sum(axis=(1, 2, 3)))
        self.assertIs(blk.__dict__.get('_gr_batched'), True)

        # window and shape of parameters, batched
        @gr.sync_function(batched=True, window="w", hop=lambda w: w // 2)
        def spans(x: gr.matrix(F32, "m", 2), *, w=4, m=2) -> gr.vector(F32, "m"):
            return x.max(axis=(-3, -1)) - x.min(axis=(-3, -1))

        blk = spans(w=6, m=3)
        self.assertEqual(self.shapes(blk), ([(3, 2)], [(3,)]))
        data = numbers(48, (3, 2))
        frames = frames_of(data, 6, 3)
        with recorded_warnings(RuntimeWarning) as found:
            out = gr_unittest.run_block(blk, data)
        self.assertEqual(found, [])
        np.testing.assert_array_equal(out, frames.max(axis=(1, 3)) - frames.min(axis=(1, 3)))

    # ------------------------------------------------------------------
    # The shape check and the shape adapters between such blocks
    # ------------------------------------------------------------------
    def test_130_shape_warning_reads_the_block(self):
        # the class of a function block has the ports of the default values; connect asks the block
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(numbered(4, gr.matrix(F32, 2, 3)), same_matrix(), row_sums(m=2, n=3),
                            keep(gr.vector(F32, 2)))
            self.tb.connect(numbered(4, gr.matrix(F32, 3, 2)), same_matrix(m=3, n=2), gram(m=3, n=2),
                            keep(gr.matrix(F32, 3, 3)))
        self.assertEqual(found, [])
        self.tb.disconnect_all()
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(same_matrix(m=3, n=2), same_matrix(name="other"))
        self.assertEqual(len(found), 1)
        self.assertIn("output 0 of same_matrix 'same_matrix' is float32 x (3, 2) and input 0 'x' of same_matrix "
                      "'other' expects float32 x (2, 3)", str(found[0].message))
        self.assertIn("gr.reshape((2, 3))", str(found[0].message))
        self.tb.disconnect_all()
        # a windowed block and a batched block are checked like any other
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(numbered(4, gr.matrix(F32, 2, 2)), frame_power(), keep())
            self.tb.connect(same_matrix(m=3, n=2), newest_matrix())
            self.tb.connect(same_matrix(m=4, n=1), frame_power(name="power"))
            self.tb.connect(newest_matrix(), gram(m=3, n=2))
        self.assertEqual(len(found), 3)
        self.assertIn("input 0 'x' of newest_matrix 'newest_matrix' expects float32 x (2, 3)", str(found[0].message))
        self.assertIn("is float32 x (4, 1) and input 0 'x' of frame_power 'power' expects float32 x (2, 2)",
                      str(found[1].message))
        self.assertIn("output 0 of newest_matrix 'newest_matrix' is float32 x (2, 3)", str(found[2].message))
        self.tb.disconnect_all()
        # a vector does not say how its samples are arranged
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(blocks_of(w=6), same_matrix())
            self.tb.connect(row_sums(m=6, n=1), same_matrix(name="other"))
        self.assertEqual(found, [])
        self.tb.disconnect_all()
        # another size is an error that names both shapes
        with self.assertRaisesRegex(gr.ItemsizeMismatchError, r"is float32 x \(4, 2\), input 0 'x' of same_matrix "
                                                              r"'same_matrix' expects float32 x \(2, 3\)"):
            self.tb.connect(same_matrix(m=4, n=2), same_matrix())

    def test_131_shape_adapters_between_blocks_with_parameters(self):
        data = numbers(10, (3, 2))
        with recorded_warnings(gr.PortTypeWarning) as found:
            # the samples in the same order under the other shape
            reshaped = self.run_shaped(numbered(10, gr.matrix(F32, 3, 2)), same_matrix(m=3, n=2), gr.reshape((2, 3)),
                                       same_matrix(), keep(gr.matrix(F32, 2, 3)))
            # the axes exchanged
            turned = self.run_shaped(numbered(10, gr.matrix(F32, 3, 2)), same_matrix(m=3, n=2), gr.transpose(),
                                     same_matrix(), keep(gr.matrix(F32, 2, 3)))
            # into a vector, and a vector into a matrix
            flat = self.run_shaped(numbered(10, gr.matrix(F32, 3, 2)), same_matrix(m=3, n=2), gr.flatten(),
                                   keep(gr.vector(F32, 6)))
            sums = self.run_shaped(numbered(60), blocks_of(), gr.reshape((3, 2)), row_sums(m=3, n=2),
                                   keep(gr.vector(F32, 3)))
        self.assertEqual(found, [])
        np.testing.assert_array_equal(reshaped, data.reshape(10, 2, 3))
        np.testing.assert_array_equal(turned, data.transpose(0, 2, 1))
        np.testing.assert_array_equal(flat, data.reshape(10, 6))
        np.testing.assert_array_equal(sums, data.sum(axis=2))
        # an adapter is checked against the shapes of the blocks, not of their classes
        with self.assertRaisesRegex(ValueError, r"gr.reshape\(\(2, 3\)\)"):
            self.tb.connect(same_matrix(m=3, n=2), gr.reshape((2, 3)), same_matrix(m=3, n=2, name="other"))
        self.assertEqual(self.tb.connections(), [])
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(same_matrix(m=3, n=2), gr.transpose(), same_matrix(m=3, n=2, name="other"))
        self.assertEqual(len(found), 1)
        self.assertIn("is float32 x (2, 3) and input 0 'x' of same_matrix 'other' expects float32 x (3, 2)",
                      str(found[0].message))

    def test_132_windows_adapters_and_batches_in_a_chain(self):
        data = numbers(10, (2, 3))
        expected = data.transpose(0, 2, 1) @ data
        # frames of 6 samples, read as 2 x 3, transposed, into a batched block of 3 x 2
        src, snk = numbered(60), keep(gr.matrix(F32, 3, 3))
        with recorded_warnings(Warning) as found:
            self.tb.connect(src >> blocks_of() >> gr.reshape((2, 3)) >> gr.transpose() >> gram(m=3, n=2) >> snk)
        self.assertEqual(found, [])
        self.tb.run()
        np.testing.assert_array_equal(np.array(snk.items, dtype=F32), expected)
        self.tb.disconnect_all()
        # >> warns as connect does
        with recorded_warnings(gr.PortTypeWarning) as found:
            self.tb.connect(same_matrix() >> gram(m=3, n=2))
        self.assertEqual(len(found), 1)
        self.assertIn("is float32 x (2, 3) and input 0 'x' of gram 'gram' expects float32 x (3, 2)",
                      str(found[0].message))
        self.tb.disconnect_all()
        # a hier block from blocks in series, and the adapters of gr-blocks next to shapes
        series = gr.chain("series", blocks_of(), gr.reshape((2, 3)), gr.transpose(), gram(m=3, n=2))
        out = self.run_shaped(numbered(60), series, gr.flatten(), keep(gr.vector(F32, 9)))
        np.testing.assert_array_equal(out, expected.reshape(10, 9))
        with conversion_blocks():
            out = self.run_shaped(numbered(60), gr.to_vector((3, 2)), gram(m=3, n=2), gr.to_stream(), keep())
            with self.assertRaisesRegex(ValueError, r"gr.to_vector\(\(2, 3\)\) .* makes items of shape \(2, 3\), "
                                                    r"but input 0 'x' of gram 'gram' expects float32 x \(3, 2\)"):
                self.tb.connect(numbered(60), gr.to_vector((2, 3)), gram(m=3, n=2))
        flat = numbers(10, (3, 2))
        np.testing.assert_array_equal(out, (flat @ flat.transpose(0, 2, 1)).ravel())

    def test_133_run_block_with_shapes_of_parameters(self):
        # run_block takes the shape of the items from the block it is given
        blk = same_matrix(m=3, n=2)
        data = numbers(4, (3, 2))
        np.testing.assert_array_equal(gr_unittest.run_block(blk, data), data)
        with self.assertRaisesRegex(ValueError, r"input 0: an array of shape \(4, 2, 3\) is not a whole number of "
                                                r"items of shape \(3, 2\)"):
            gr_unittest.run_block(blk, data.reshape(4, 2, 3))
        np.testing.assert_array_equal(gr_unittest.run_block(same_matrix(), data.reshape(4, 2, 3)),
                                      data.reshape(4, 2, 3))
        # the items of the output have the shape of the block
        out = gr_unittest.run_block(gram(m=3, n=2), data)
        self.assertEqual(out.shape, (4, 3, 3))
        out = gr_unittest.run_block(window_sums(w=2, h=2, m=3), data)
        np.testing.assert_array_equal(out, data.reshape(2, 2, 3, 2).sum(axis=(1, 3)))

    # ------------------------------------------------------------------
    # Windowed and batched blocks under raise_block_errors
    # ------------------------------------------------------------------
    def raised_by(self, blk, src, snk=None):
        tb = gr.top_block(raise_block_errors=True)
        tb.connect(src, blk)
        if snk is not None:
            tb.connect(blk, snk)
        try:
            with self.assertRaises(Exception) as caught:
                tb.run()
        finally:
            tb.disconnect_all()
        self.assertIs(caught.exception.block, blk)
        return caught.exception

    def test_140_raise_block_errors_windowed(self):
        @gr.sync_function(window="w", hop=2)
        def window_fails(x: gr.matrix(F32, 2, "n"), *, w=4, n=3) -> gr.vector(F32, "n"):
            raise KeyError("window_fails")

        @gr.sync_function(window=4, hop=2, per_item=True)
        def frame_fails(x: F32) -> F32:
            if x[-1] > 100:
                raise KeyError("frame_fails")
            return x[-1]

        @gr.sink_function(window=4, hop=2)
        def sink_fails(x: F32):
            raise KeyError("sink_fails")

        @gr.sync_function(window=4, hop=2)
        def wrong_shape(x: F32) -> F32:
            return x

        error = self.raised_by(window_fails(n=2), numbered(64, gr.matrix(F32, 2, 2)), keep(gr.vector(F32, 2)))
        self.assertEqual((type(error), error.args), (KeyError, ("window_fails",)))
        error = self.raised_by(frame_fails(), numbered(4000), keep())
        self.assertEqual((type(error), error.args), (KeyError, ("frame_fails",)))
        error = self.raised_by(sink_fails(), numbered(64))
        self.assertEqual((type(error), error.args), (KeyError, ("sink_fails",)))
        error = self.raised_by(wrong_shape(), numbered(64), keep())
        self.assertIsInstance(error, ValueError)
        self.assertIn("wrong_shape 'wrong_shape': output port 0: work() returned items of shape (4,)", str(error))
        # a window in a class
        error = self.raised_by(newest_matrix(fail=True), numbered(64, gr.matrix(F32, 2, 3)),
                               keep(gr.matrix(F32, 2, 3)))
        self.assertEqual((type(error), error.args), (LookupError, ("newest_matrix",)))
        # and without an exception such a flowgraph ends as any other
        out = self.run_shaped(numbered(64, gr.matrix(F32, 2, 3)), newest_matrix(), keep(gr.matrix(F32, 2, 3)),
                              raise_block_errors=True)
        np.testing.assert_array_equal(out, frames_of(numbers(64, (2, 3)), 3, 2)[:, -1])

    def test_141_raise_block_errors_batched(self):
        @gr.sync_function(batched=True)
        def batch_fails(x: gr.matrix(F32, "m", "n"), *, m=2, n=3) -> gr.vector(F32, "m"):
            raise KeyError("batch_fails")

        @gr.sync_function(batched=True, window=4, hop=2)
        def batched_window_fails(x: F32) -> F32:
            raise KeyError("batched_window_fails")

        # the function fails for every item: the exception is that of the first call, without a warning
        with recorded_warnings(RuntimeWarning) as found:
            error = self.raised_by(batch_fails(m=3, n=2), numbered(64, gr.matrix(F32, 3, 2)), keep(gr.vector(F32, 3)))
            self.assertEqual((type(error), error.args), (KeyError, ("batch_fails",)))
            error = self.raised_by(batched_window_fails(), numbered(64), keep())
            self.assertEqual((type(error), error.args), (KeyError, ("batched_window_fails",)))
        self.assertEqual(found, [])
        # the function fails once the block calls it with batches: the block goes back to one call
        # per item, says so, and the exception of the item reaches the caller
        blk, snk = too_much(most=6 * 3000), keep(gr.vector(F32, 2))
        with recorded_warnings(RuntimeWarning) as found:
            error = self.raised_by(blk, numbered(4000, gr.matrix(F32, 2, 3)), snk)
        self.assertEqual(type(error), OverflowError)
        self.assertEqual(len(found), 1)
        self.assertIn("called with all items at once the function raised OverflowError", str(found[0].message))
        # every item before the one that failed arrived
        items = np.array(snk.items, dtype=F32)
        np.testing.assert_array_equal(items, numbers(4000, (2, 3)).sum(axis=2)[:len(items)])
        self.assertLessEqual(len(items), 3000)
        # and without an exception such a flowgraph ends as any other
        with recorded_warnings(RuntimeWarning) as found:
            out = self.run_shaped(numbered(4000, gr.matrix(F32, 2, 3)), too_much(), keep(gr.vector(F32, 2)),
                                  raise_block_errors=True)
        self.assertEqual(found, [])
        np.testing.assert_array_equal(out, numbers(4000, (2, 3)).sum(axis=2))

    # ------------------------------------------------------------------
    # gr.stream_ports of such blocks
    # ------------------------------------------------------------------
    def test_150_stream_ports_report_the_shapes_of_the_block(self):
        inputs, outputs = gr.stream_ports(window_sums(w=6, h=3, m=5))
        self.assertEqual(repr(inputs[0]), "<gr.stream_port input 0 'x' of window_sums 'window_sums': float32 x (5, 2)>")
        self.assertEqual(repr(outputs[0]), "<gr.stream_port output 0 of window_sums 'window_sums': float32 x 5>")
        self.assertEqual((inputs[0].shape, inputs[0].vlen, inputs[0].itemsize), ((5, 2), 10, 40))
        # the window is not part of the item: it is what the function sees of the stream
        inputs, outputs = gr.stream_ports(blocks_of(w=5))
        self.assertEqual((inputs[0].shape, inputs[0].itemsize, outputs[0].shape), ((), 4, (5,)))
        inputs, outputs = gr.stream_ports(frame_power())
        self.assertEqual((inputs[0].shape, outputs[0].shape), ((2, 2), ()))
        inputs, outputs = gr.stream_ports(newest_matrix())
        self.assertEqual((inputs[0].name, inputs[0].shape, outputs[0].shape), ("x", (2, 3), (2, 3)))
        # one class, blocks of several shapes
        self.assertEqual([gr.stream_ports(solve(n=n))[0][0].shape for n in (2, 4, 3)], [(2, 2), (4, 4), (3, 3)])
        blk = solve(n=3)
        self.assertEqual([port.name for port in blk.inputs], ["a", "b"])
        self.assertEqual(blk.inputs[0], gr.stream_port_of(blk["a"], 'input'))
        self.assertEqual(gr.stream_port_of((blk, "b"), 'input').shape, (3,))
        self.assertEqual(pairs_summed(c=3, n=6).outputs[0].shape, (3, 3))

    # ------------------------------------------------------------------
    # Path-like file names
    # ------------------------------------------------------------------
    def test_090_prefs_with_pathlib(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            name = os.path.join(tmpdir, "combined.conf")
            with open(name, "w", encoding="utf-8") as conf:
                conf.write("[COMBINED]\nanswer=42\nlevel=debug\n")
            for given in (pathlib.Path(name), name, os.fsencode(name)):
                prefs = gr.prefs()
                self.assertEqual(prefs.get_long("COMBINED", "answer", 0), 0)
                self.assertIsNone(prefs.add_config_file(given))
                self.assertEqual(prefs.get_long("COMBINED", "answer", 0), 42)
                self.assertTrue(prefs.has_option("COMBINED", "level"))
                self.assertEqual(prefs.get_string("COMBINED", "level", ""), "debug")
        # the prefs object is the one it was, and the logger that reads it still works
        self.assertEqual(gr.prefs().get_string("NO_SECTION", "nothing", "default"), "default")
        gr.logger("combined").set_level("info")
        with self.assertRaises(TypeError):
            gr.prefs().add_config_file(42)


if __name__ == '__main__':
    gr_unittest.run(test_combined_blocks)
