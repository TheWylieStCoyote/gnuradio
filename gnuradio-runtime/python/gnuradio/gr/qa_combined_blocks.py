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
adapters, fans, gr.chain, raise_block_errors, run_block and the checks
made when a block class is defined. Each has its own QA file; here they
meet.
"""

import contextlib
import sys
import types
import warnings

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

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


if __name__ == '__main__':
    gr_unittest.run(test_combined_blocks)
