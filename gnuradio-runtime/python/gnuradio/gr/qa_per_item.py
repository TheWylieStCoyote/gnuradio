#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import collections
import faulthandler
import sys

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr import function_blocks, gateway

F32 = np.float32
C64 = np.complex64
I32 = np.int32
VEC4 = (np.float32, 4)

# A tuple subclass in the place of (type, length)
vector_type = collections.namedtuple('vector_type', 'dtype length')


def outputs(*types):
    """
    tuple[A, B] as a return annotation. With a vector port among them,
    typing.Tuple refuses it and tuple[...] needs Python 3.9.
    """
    if sys.version_info >= (3, 9):
        return tuple[types]
    return function_blocks._output_ports(types)


########################################################################
# Classic blocks around the blocks under test
########################################################################
class vec_source(gr.sync_block):
    """Finite source: emits data once, then ends the flowgraph."""

    def __init__(self, data, dtype):
        gr.sync_block.__init__(self, "vec_source", None, [dtype])
        self.data = data
        self.pos = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.pos)
        if n == 0:
            return -1
        out[:n] = self.data[self.pos:self.pos + n]
        self.pos += n
        return n


class vec_sink(gr.sync_block):
    def __init__(self, dtype):
        gr.sync_block.__init__(self, "vec_sink", [dtype], None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


def run_block(blk, inputs, out_types):
    """
    Run blk between classic sources (one per (data, dtype) in inputs) and
    classic sinks (one per entry of out_types); return what the sinks got.
    """
    tb = gr.top_block()
    # Every block is kept in a variable until the flowgraph has run.
    sources = [vec_source(data, dtype) for data, dtype in inputs]
    sinks = [vec_sink(dtype) for dtype in out_types]
    for port, src in enumerate(sources):
        tb.connect((src, 0), (blk, port))
    for port, snk in enumerate(sinks):
        tb.connect((blk, port), (snk, 0))
    tb.run()
    del tb
    return [snk.data() for snk in sinks]


def ramp(n, dtype=F32):
    return np.arange(n).astype(dtype)


def vectors(n, length=4):
    return np.arange(n * length).astype(F32).reshape(n, length)


########################################################################
# Blocks under test
########################################################################
class normalise(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "normalise")
        self.seen = set()

    @gr.ports(per_item=True)
    def work(self, x: (np.complex64, 64)) -> (np.complex64, 64):
        self.seen.add((type(x), x.shape))
        return x / np.abs(x).max()       # one vector in, one vector out


class returns(gr.sync_block):
    """work is the function given: a float stream in, a float stream out."""

    def __init__(self, fn):
        gr.sync_block.__init__(self, "returns")
        self.fn = fn
        self.calls = 0

    @gr.ports(per_item=True)
    def work(self, x: F32) -> F32:
        self.calls += 1
        return self.fn(x)


class vector_returns(gr.sync_block):
    def __init__(self, fn):
        gr.sync_block.__init__(self, "vector_returns")
        self.fn = fn

    @gr.ports(per_item=True)
    def work(self, x: VEC4) -> VEC4:
        return self.fn(x)


class sum_and_peak(gr.sync_block):
    """Two inputs (a vector and a stream port), two outputs."""

    def __init__(self, fn=None):
        gr.sync_block.__init__(self, "sum_and_peak")
        self.fn = fn

    @gr.ports(per_item=True)
    def work(self, v: VEC4, gain: F32) -> outputs(VEC4, I32):
        if self.fn is not None:
            return self.fn(v, gain)
        return gain * v, np.argmax(v)


class collector(gr.sync_block):
    def __init__(self, fn=None):
        gr.sync_block.__init__(self, "collector")
        self.fn = fn
        self.items = []

    @gr.ports(per_item=True)
    def work(self, v: VEC4):
        self.items.append(v.copy())
        if self.fn is not None:
            return self.fn(v)


class mean_of_3(gr.decim_block):
    def __init__(self):
        gr.decim_block.__init__(self, "mean_of_3", decim=3)
        self.shapes = set()

    @gr.ports(per_item=True)
    def work(self, x: F32, v: VEC4) -> outputs(F32, VEC4):
        self.shapes.add((x.shape, v.shape))
        return x.mean(), v.sum(axis=0)


class spread(gr.interp_block):
    def __init__(self, fn=None):
        gr.interp_block.__init__(self, "spread", interp=3)
        self.fn = fn

    @gr.ports(per_item=True)
    def work(self, x: F32) -> F32:
        if self.fn is not None:
            return self.fn(x)
        return [x, x + 0.25, x + 0.5]


class first_items(gr.sync_block):
    """Passes its input until an item reaches limit, then finishes."""

    def __init__(self, limit):
        gr.sync_block.__init__(self, "first_items")
        self.limit = limit

    @gr.ports(per_item=True)
    def work(self, x: F32) -> F32:
        if x >= self.limit:
            return gr.WORK_DONE
        return x


@gr.sync_function(per_item=True)
def peak_bin(x: (np.float32, 1024)) -> np.int32:
    """the index of the largest entry"""
    return np.argmax(x)                  # x.shape == (1024,): one vector; returns one scalar


@gr.sync_function(per_item=True)
def scale(x: VEC4, *, gain=1.0) -> VEC4:
    return gain * x


@gr.sync_function(per_item=True, in_sig=[F32, F32], out_sig=[F32, F32])
def sum_and_difference(a, b):
    return a + b, a - b


@gr.decim_function(decim=4, per_item=True)
def largest_of_4(x: F32) -> F32:
    return x.max()


@gr.interp_function(interp=2, per_item=True)
def twice(v: VEC4) -> VEC4:
    return np.stack([v, -v])


received = []


@gr.sink_function(per_item=True)
def receive(v: VEC4, x: F32):
    received.append((v.copy(), x))


class test_per_item(gr_unittest.TestCase):

    def setUp(self):
        # A flowgraph that does not end would hang the test run.
        faulthandler.dump_traceback_later(60, exit=True)

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()

    def assertRaisesWith(self, exc, *fragments):
        """assertRaises that also wants every fragment in the message."""
        outer = self

        class context(object):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, tb):
                if exc_type is None:
                    outer.fail("{} not raised".format(exc.__name__))
                if exc_type is not exc:
                    return False
                for fragment in fragments:
                    outer.assertIn(fragment, str(exc_value))
                return True
        return context()

    # ------------------------------------------------------------------
    # The decorator
    # ------------------------------------------------------------------
    def test_001_spellings(self):
        class bare(gr.sync_block):
            @gr.ports
            def work(self, a: F32) -> F32:
                return a

        class empty(gr.sync_block):
            @gr.ports()
            def work(self, a: F32) -> F32:
                return a

        class off(gr.sync_block):
            @gr.ports(per_item=False)
            def work(self, a: F32) -> F32:
                return a

        class on(gr.sync_block):
            @gr.ports(per_item=True)
            def work(self, a: F32) -> F32:
                return a

        class called(gr.sync_block):
            def work(self, a: F32) -> F32:
                return a
            work = gr.ports(work, per_item=True)

        for cls, per_item in ((bare, False), (empty, False), (off, False), (on, True), (called, True)):
            info = cls.work.__gr_ports__
            self.assertIs(info.per_item, per_item)
            self.assertEqual(info.in_names, ('a',))
            self.assertEqual(info.out_types, (np.dtype(F32),))
            self.assertFalse(info.in_place)
            self.assertEqual('per item' in repr(info), per_item)
            self.assertEqual(cls.work.__name__, 'work')

    def test_002_per_item_must_be_a_bool(self):
        for value in (1, 0, None, 'yes'):
            with self.assertRaisesWith(TypeError, 'per_item must be True or False'):
                gr.ports(per_item=value)
            with self.assertRaisesWith(TypeError, 'per_item must be True or False'):
                gr.ports(lambda self, a: a, per_item=value)
            with self.assertRaisesWith(TypeError, 'gr.sync_function', 'per_item must be True or False'):
                gr.sync_function(lambda a: a, in_sig=[F32], out_sig=[F32], per_item=value)
        # per_item is keyword-only
        with self.assertRaisesWith(TypeError, 'work method'):
            gr.ports(True)
        with self.assertRaises(TypeError):
            gr.sync_function(lambda a: a, [F32], [F32], True)

    def test_003_signatures(self):
        blk = normalise()
        self.assertEqual(blk.in_sig().port_types(1), (np.dtype((C64, 64)),))
        self.assertEqual(blk.out_sig().port_types(1), (np.dtype((C64, 64)),))
        blk = sum_and_peak()
        self.assertEqual(blk.in_sig().port_types(2), (np.dtype(VEC4), np.dtype(F32)))
        self.assertEqual(blk.out_sig().port_types(2), (np.dtype(VEC4), np.dtype(I32)))
        self.assertTrue(issubclass(peak_bin, gr.sync_block))
        self.assertTrue(peak_bin.work.__gr_ports__.per_item)
        self.assertEqual(peak_bin.__doc__, "the index of the largest entry")
        self.assertTrue(issubclass(largest_of_4, gr.decim_block))
        self.assertTrue(issubclass(twice, gr.interp_block))

    def test_004_tuple_subclass_is_a_vector_port(self):
        class blk(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "blk")

            @gr.ports(per_item=True)
            def work(self, x: vector_type(np.float32, 4)) -> vector_type(np.float32, 2):
                return x[:2]

        @gr.sync_function(per_item=True)
        def head2(x: vector_type(np.float32, 4)) -> vector_type(np.float32, 2):
            return x[:2]

        @gr.sync_function(per_item=True, in_sig=[vector_type(np.float32, 4)],
                          out_sig=[vector_type(np.float32, 2)])
        def head2_explicit(x):
            return x[:2]

        for b in (blk(), head2(), head2_explicit()):
            self.assertEqual(b.in_sig().port_types(1), (np.dtype(VEC4),))
            out = np.zeros((5, 2), F32)
            self.assertEqual(b.work([vectors(5)], [out]), 5)
            self.assertTrue(np.array_equal(out, vectors(5)[:, :2]))

    # ------------------------------------------------------------------
    # What every call gets and returns (work called directly)
    # ------------------------------------------------------------------
    def test_010_one_vector_per_call(self):
        blk = normalise()
        x = (np.random.rand(7, 64) + 1j * np.random.rand(7, 64)).astype(C64)
        out = np.zeros((7, 64), C64)
        self.assertEqual(blk.work([x], [out]), 7)
        self.assertEqual(blk.seen, {(np.ndarray, (64,))})
        self.assertTrue(np.array_equal(out, x / np.abs(x).max(axis=1)[:, None]))

    def test_011_argument_is_a_view_of_the_input(self):
        x = vectors(3)
        got = []
        blk = vector_returns(lambda v: got.append(v) or v)
        blk.work([x], [np.zeros((3, 4), F32)])
        for i, v in enumerate(got):
            self.assertTrue(np.shares_memory(v, x[i]))

    def test_012_stream_port_gets_scalars(self):
        types = set()

        def fn(x):
            types.add(type(x))
            return 2 * x

        blk = returns(fn)
        out = np.zeros(100, F32)
        self.assertEqual(blk.work([ramp(100)], [out]), 100)
        self.assertEqual(blk.calls, 100)
        self.assertEqual(types, {np.float32})
        self.assertTrue(np.array_equal(out, 2 * ramp(100)))

    def test_013_scalar_results(self):
        # What a stream output takes: numpy scalars, Python numbers and
        # 0-d arrays, cast with the same_kind rule.
        for value in (np.float32(3), np.float64(3), 3.0, 3, True, np.int16(3), np.array(3.0)):
            out = np.zeros(4, F32)
            self.assertEqual(returns(lambda x: value).work([ramp(4)], [out]), 4)
            self.assertTrue(np.array_equal(out, np.full(4, float(value), F32)), repr(value))

    def test_014_vector_results(self):
        for fn in (lambda v: v[::-1], lambda v: list(v), lambda v: v.astype(np.float64),
                   lambda v: v.astype(np.int16), lambda v: tuple(float(e) for e in v)):
            out = np.zeros((6, 4), F32)
            self.assertEqual(vector_returns(fn).work([vectors(6)], [out]), 6)
            self.assertTrue(np.array_equal(out, np.array([fn(v) for v in vectors(6)], F32)))

    def test_015_several_inputs_and_outputs(self):
        blk = sum_and_peak()
        v = vectors(5)[:, ::-1].copy()
        gain = ramp(5) + 1
        out, peak = np.zeros((5, 4), F32), np.full(5, -1, I32)
        self.assertEqual(blk.work([v, gain], [out, peak]), 5)
        self.assertTrue(np.array_equal(out, v * gain[:, None]))
        self.assertTrue(np.array_equal(peak, np.zeros(5, I32)))
        # a list is as good as a tuple
        blk = sum_and_peak(lambda v, gain: [v, 7])
        self.assertEqual(blk.work([v, gain], [out, peak]), 5)
        self.assertTrue(np.array_equal(peak, np.full(5, 7, I32)))

    def test_016_items_of_several_dimensions(self):
        class transpose(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "transpose")
                self.shapes = set()

            @gr.ports(per_item=True)
            def work(self, m: (np.float32, (2, 3))) -> (np.float32, (3, 2)):
                self.shapes.add(m.shape)
                return m.T

        blk = transpose()
        x = np.arange(24).astype(F32).reshape(4, 2, 3)
        out = np.zeros((4, 3, 2), F32)
        self.assertEqual(blk.work([x], [out]), 4)
        self.assertEqual(blk.shapes, {(2, 3)})
        self.assertTrue(np.array_equal(out, x.transpose(0, 2, 1)))

    def test_017_sink(self):
        blk = collector()
        self.assertEqual(blk.work([vectors(9)], []), 9)
        self.assertTrue(np.array_equal(np.array(blk.items), vectors(9)))
        received.clear()
        self.assertEqual(receive().work([vectors(3), ramp(3)], []), 3)
        self.assertEqual(len(received), 3)
        self.assertTrue(np.array_equal(received[2][0], vectors(3)[2]))
        self.assertEqual(received[2][1], 2.0)
        self.assertIs(type(received[2][1]), np.float32)

    def test_018_no_items(self):
        blk = returns(lambda x: x)
        self.assertEqual(blk.work([ramp(0)], [np.zeros(0, F32)]), 0)
        self.assertEqual(blk.calls, 0)
        self.assertEqual(collector().work([vectors(0)], []), 0)

    def test_019_function_parameters(self):
        blk = scale(gain=2.0)
        out = np.zeros((3, 4), F32)
        self.assertEqual(blk.work([vectors(3)], [out]), 3)
        self.assertTrue(np.array_equal(out, 2 * vectors(3)))
        blk.gain = 3.0
        blk.work([vectors(3)], [out])
        self.assertTrue(np.array_equal(out, 3 * vectors(3)))
        self.assertTrue(np.array_equal(scale.function(vectors(1)[0], gain=2.0), 2 * vectors(1)[0]))

    def test_020_explicit_signatures(self):
        blk = sum_and_difference()
        a, b = ramp(10), 3 * ramp(10)
        s, d = np.zeros(10, F32), np.zeros(10, F32)
        self.assertEqual(blk.work([a, b], [s, d]), 10)
        self.assertTrue(np.array_equal(s, a + b))
        self.assertTrue(np.array_equal(d, a - b))

    # ------------------------------------------------------------------
    # Decimators and interpolators
    # ------------------------------------------------------------------
    def test_030_decim_gets_decim_items(self):
        blk = mean_of_3()
        x, v = ramp(12), vectors(12)
        mean, total = np.zeros(4, F32), np.zeros((4, 4), F32)
        self.assertEqual(blk.work([x, v], [mean, total]), 4)
        self.assertEqual(blk.shapes, {((3,), (3, 4))})
        self.assertTrue(np.array_equal(mean, x.reshape(4, 3).mean(axis=1)))
        self.assertTrue(np.array_equal(total, v.reshape(4, 3, 4).sum(axis=1)))

        out = np.zeros(5, F32)
        self.assertEqual(largest_of_4().work([ramp(20)], [out]), 5)
        self.assertTrue(np.array_equal(out, ramp(20)[3::4]))

    def test_031_decim_sink(self):
        class pairs(gr.decim_block):
            def __init__(self):
                gr.decim_block.__init__(self, "pairs", decim=2)
                self.items = []

            @gr.ports(per_item=True)
            def work(self, x: F32) -> None:
                self.items.append(x.copy())

        blk = pairs()
        self.assertEqual(blk.work([ramp(10)], []), 5)
        self.assertTrue(np.array_equal(np.array(blk.items), ramp(10).reshape(5, 2)))

    def test_032_interp_returns_interp_items(self):
        blk = spread()
        out = np.zeros(15, F32)
        self.assertEqual(blk.work([ramp(5)], [out]), 15)
        self.assertTrue(np.array_equal(out, np.arange(15) // 3 + (np.arange(15) % 3) * 0.25))

        out = np.zeros((6, 4), F32)
        self.assertEqual(twice().work([vectors(3)], [out]), 6)
        self.assertTrue(np.array_equal(out[0::2], vectors(3)))
        self.assertTrue(np.array_equal(out[1::2], -vectors(3)))

    def test_033_interp_result_errors(self):
        out = np.zeros(15, F32)
        with self.assertRaisesWith(ValueError, "spread 'spread'", 'output port 0', 'shape ()', 'item 0 of this call',
                                   'must return 3 items of shape ()', 'shape (3,)'):
            spread(lambda x: x).work([ramp(5)], [out])
        with self.assertRaisesWith(ValueError, 'shape (2,)', 'item 2 of this call'):
            spread(lambda x: [x] * 3 if x < 2 else [x] * 2).work([ramp(5)], [out])

    # ------------------------------------------------------------------
    # gr.WORK_DONE
    # ------------------------------------------------------------------
    def test_040_work_done_keeps_the_items_before_it(self):
        blk = first_items(5)
        out = np.full(20, -1, F32)
        self.assertEqual(blk.work([ramp(20)], [out]), 5)
        self.assertTrue(np.array_equal(out[:5], ramp(5)))
        self.assertTrue(np.array_equal(out[5:], np.full(15, -1, F32)))
        # The next call ends the block without calling the function.
        blk.limit = 100
        self.assertEqual(blk.work([ramp(20)], [out]), -1)
        self.assertTrue(np.array_equal(out[5:], np.full(15, -1, F32)))
        # After that the block works again, as a block restarted would.
        self.assertEqual(blk.work([ramp(20)], [out]), 20)

    def test_041_work_done_on_the_first_item(self):
        blk = first_items(0)
        self.assertEqual(blk.work([ramp(20)], [np.zeros(20, F32)]), -1)
        blk.limit = 100
        self.assertEqual(blk.work([ramp(20)], [np.zeros(20, F32)]), 20)

    def test_042_work_done_other_kinds(self):
        blk = collector(lambda v: gr.WORK_DONE if v[0] >= 8 else None)
        self.assertEqual(blk.work([vectors(9)], []), 2)
        self.assertEqual(len(blk.items), 3)
        self.assertEqual(blk.work([vectors(9)], []), -1)

        blk = sum_and_peak(lambda v, gain: gr.WORK_DONE if gain == 3 else (v, 0))
        out, peak = np.zeros((5, 4), F32), np.zeros(5, I32)
        self.assertEqual(blk.work([vectors(5), ramp(5)], [out, peak]), 3)
        self.assertEqual(blk.work([vectors(5), ramp(5)], [out, peak]), -1)

        # An interpolator: interp items for every call before it
        blk = spread(lambda x: gr.WORK_DONE if x == 2 else [x] * 3)
        out = np.zeros(15, F32)
        self.assertEqual(blk.work([ramp(5)], [out]), 6)
        self.assertEqual(blk.work([ramp(5)], [out]), -1)

    def test_043_minus_one_is_an_item(self):
        # Only gr.WORK_DONE itself finishes: -1 may well be an item.
        class sign(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "sign")

            @gr.ports(per_item=True)
            def work(self, x: F32) -> I32:
                return -1 if x < 2 else 1

        out = np.zeros(4, I32)
        self.assertEqual(sign().work([ramp(4)], [out]), 4)
        self.assertTrue(np.array_equal(out, [-1, -1, 1, 1]))
        with self.assertRaisesWith(TypeError, 'no output ports', 'None or gr.WORK_DONE', '-1', 'item 0 of this call'):
            collector(lambda v: -1).work([vectors(2)], [])

    # ------------------------------------------------------------------
    # What a call must not return
    # ------------------------------------------------------------------
    def test_050_none(self):
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'returned None for item 3 of this call',
                                   'per_item=True', 'gr.WORK_DONE'):
            returns(lambda x: None if x == 3 else x).work([ramp(8)], [np.zeros(8, F32)])

    def test_051_wrong_shape(self):
        out = np.zeros((8, 4), F32)
        # A scalar is not broadcast over a vector item.
        with self.assertRaisesWith(ValueError, "vector_returns 'vector_returns'", 'output port 0', 'shape ()',
                                   'item 0 of this call', 'shape (4,)'):
            vector_returns(lambda v: v.max()).work([vectors(8)], [out])
        with self.assertRaisesWith(ValueError, 'shape (3,)', 'item 5 of this call', 'shape (4,)'):
            vector_returns(lambda v: v if v[0] < 20 else v[:3]).work([vectors(8)], [out])
        with self.assertRaisesWith(ValueError, 'shape (1, 4)', 'item 0 of this call'):
            vector_returns(lambda v: v[None, :]).work([vectors(8)], [out])
        # The whole batch where one item is wanted
        with self.assertRaisesWith(ValueError, 'shape (2,)', 'item 0 of this call', 'shape ()'):
            returns(lambda x: np.zeros(2, F32)).work([ramp(8)], [np.zeros(8, F32)])

    def test_052_wrong_type(self):
        with self.assertRaisesWith(TypeError, 'output port 0', 'complex128', 'item 2 of this call', 'float32',
                                   'convert explicitly'):
            returns(lambda x: x if x < 2 else 1j).work([ramp(8)], [np.zeros(8, F32)])
        with self.assertRaisesWith(TypeError, 'complex64', 'item 0 of this call'):
            vector_returns(lambda v: v.astype(C64)).work([vectors(8)], [np.zeros((8, 4), F32)])
        # A type that was fine for one item says nothing about another.
        with self.assertRaisesWith(TypeError, 'complex128', 'item 3 of this call'):
            returns(lambda x: (2.0, 2, np.float64(2), 2j)[int(x)]).work([ramp(8)], [np.zeros(8, F32)])
        with self.assertRaisesWith(TypeError, 'complex128', 'item 2 of this call'):
            vector_returns(lambda v: v.astype((np.float64, np.int8, np.complex128)[int(v[0]) // 4])).work(
                [vectors(8)], [np.zeros((8, 4), F32)])
        with self.assertRaisesWith(TypeError, 'float64', 'int32'):
            sum_and_peak(lambda v, gain: (v, 0.5)).work(
                [vectors(2), ramp(2)], [np.zeros((2, 4), F32), np.zeros(2, I32)])

    def test_053_several_outputs(self):
        args = [vectors(4), ramp(4)], [np.zeros((4, 4), F32), np.zeros(4, I32)]
        with self.assertRaisesWith(TypeError, 'a tuple of 2 items', 'ndarray', 'item 0 of this call'):
            sum_and_peak(lambda v, gain: v).work(*args)
        with self.assertRaisesWith(TypeError, 'a tuple of 2 items', '3 of them', 'item 1 of this call'):
            sum_and_peak(lambda v, gain: (v, 0) if gain < 1 else (v, 0, 0)).work(*args)
        with self.assertRaisesWith(ValueError, 'output port 1', 'shape (4,)', 'item 0 of this call', 'shape ()'):
            sum_and_peak(lambda v, gain: (v, v)).work(*args)
        with self.assertRaisesWith(TypeError, 'returned None for item 2 of this call', 'output ports'):
            sum_and_peak(lambda v, gain: (v, 0) if gain < 2 else None).work(*args)

    def test_054_sink(self):
        with self.assertRaisesWith(TypeError, "collector 'collector'", 'no output ports', 'item 1 of this call'):
            collector(lambda v: None if v[0] == 0 else v).work([vectors(4)], [])

    def test_055_buffer_counts(self):
        with self.assertRaisesWith(ValueError, '2 input buffers for its 1 input ports'):
            returns(lambda x: x).work([ramp(4), ramp(4)], [np.zeros(4, F32)])
        with self.assertRaisesWith(ValueError, '0 output buffers for its 1 output ports'):
            returns(lambda x: x).work([ramp(4)], [])

    # ------------------------------------------------------------------
    # What per_item is not for
    # ------------------------------------------------------------------
    def test_060_in_place_form(self):
        with self.assertRaisesWith(TypeError, 'gr.ports', 'blk.work()', 'per_item=True needs the returning form',
                                   "'out'", 'batched form'):
            class blk(gr.sync_block):
                @gr.ports(per_item=True)
                def work(self, x: VEC4, *, out: VEC4):
                    out[:] = x
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'per_item=True needs the returning form', "'out'"):
            @gr.sync_function(per_item=True)
            def fill(x: VEC4, *, out: VEC4, gain=1.0):
                out[:] = x
        # ... also when the annotations cannot be read yet
        with self.assertRaisesWith(TypeError, 'per_item=True needs the returning form'):
            class blk2(gr.sync_block):
                @gr.ports(per_item=True)
                def work(self, x: "not_yet_defined", *, out: "not_yet_defined"):
                    out[:] = x

    def test_061_general_work(self):
        with self.assertRaisesWith(TypeError, 'per_item=True is not available for general_work'):
            class blk(gr.basic_block):
                @gr.ports(per_item=True)
                def general_work(self, x: F32, *, out: F32):
                    return 0
        with self.assertRaisesWith(TypeError, 'per_item=True is not available for general_work'):
            class blk2(gr.basic_block):
                @gr.ports(per_item=True)
                def general_work(self, x: F32):
                    return 0
        with self.assertRaisesWith(TypeError, 'gr.basic_block calls general_work'):
            class blk3(gr.basic_block):
                @gr.ports(per_item=True)
                def work(self, x: F32) -> F32:
                    return x

    def test_062_sources(self):
        with self.assertRaisesWith(TypeError, 'blk.work()', 'per_item=True needs at least one input port',
                                   'batched form'):
            class blk(gr.sync_block):
                @gr.ports(per_item=True)
                def work(self, n: int) -> F32:
                    return np.zeros(n, F32)
        with self.assertRaisesWith(TypeError, 'per_item=True needs at least one input port'):
            class blk2(gr.sync_block):
                @gr.ports(per_item=True)
                def work(self) -> F32:
                    return 0.0
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'per_item=True needs at least one input port'):
            @gr.sync_function(per_item=True, in_sig=[], out_sig=[F32])
            def ones(n):
                return np.ones(n, F32)
        with self.assertRaisesWith(TypeError, 'per_item'):
            gr.source_function(per_item=True)

    def test_063_checked_when_annotations_resolve_late(self):
        class late(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "late")

            @gr.ports(per_item=True)
            def work(self, n: "late_count") -> "late_item":
                return 0.0

        self.assertTrue(late.work.__gr_ports__.per_item)
        globals()['late_count'] = int
        globals()['late_item'] = F32
        try:
            with self.assertRaisesWith(TypeError, 'per_item=True needs at least one input port'):
                late()
            globals()['late_count'] = F32
            blk = late()
            out = np.ones(3, F32)
            self.assertEqual(blk.work([ramp(3)], [out]), 3)
            self.assertTrue(np.array_equal(out, np.zeros(3, F32)))
        finally:
            del globals()['late_count']
            del globals()['late_item']

    def test_064_history(self):
        class with_history(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "with_history")
                self.set_history(3)

            @gr.ports(per_item=True)
            def work(self, x: F32) -> F32:
                return x

        with self.assertRaisesWith(ValueError, "with_history 'with_history'", 'per_item=True', 'history (3)',
                                   'batched form'):
            with_history().work([ramp(10)], [np.zeros(8, F32)])

    def test_065_batched_form_is_untouched(self):
        # Without per_item a vector port still delivers the whole batch.
        class flip(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "flip")
                self.shapes = set()

            @gr.ports(per_item=False)
            def work(self, v: VEC4) -> VEC4:
                self.shapes.add(v.shape)
                return v[:, ::-1]

        blk = flip()
        out = np.zeros((6, 4), F32)
        self.assertEqual(blk.work([vectors(6)], [out]), 6)
        self.assertEqual(blk.shapes, {(6, 4)})
        self.assertTrue(np.array_equal(out, vectors(6)[:, ::-1]))
        self.assertFalse(flip.work.__gr_ports__.per_item)
        self.assertNotIn('_per_item_done', blk.__dict__)

    # ------------------------------------------------------------------
    # In running flowgraphs
    # ------------------------------------------------------------------
    def test_080_fg_class_with_vectors(self):
        x = (np.random.rand(300, 64) + 1j * np.random.rand(300, 64)).astype(C64)
        blk = normalise()
        out, = run_block(blk, [(x, (C64, 64))], [(C64, 64)])
        self.assertEqual(blk.seen, {(np.ndarray, (64,))})
        self.assertTrue(np.array_equal(out, x / np.abs(x).max(axis=1)[:, None]))

    def test_081_fg_function_with_vectors(self):
        x = np.random.rand(200, 1024).astype(F32)
        out, = run_block(peak_bin(), [(x, (F32, 1024))], [I32])
        self.assertTrue(np.array_equal(out, np.argmax(x, axis=1)))

    def test_082_fg_stream_ports(self):
        blk = returns(lambda x: 2 * x + 1)
        out, = run_block(blk, [(ramp(5000), F32)], [F32])
        self.assertEqual(blk.calls, 5000)
        self.assertTrue(np.array_equal(out, 2 * ramp(5000) + 1))

    def test_083_fg_several_ports(self):
        v = np.random.rand(500, 4).astype(F32)
        gain = ramp(500)
        out, peak = run_block(sum_and_peak(), [(v, VEC4), (gain, F32)], [VEC4, I32])
        self.assertTrue(np.array_equal(out, v * gain[:, None]))
        self.assertTrue(np.array_equal(peak, np.argmax(v, axis=1)))

        s, d = run_block(sum_and_difference(), [(ramp(3000), F32), (2 * ramp(3000), F32)], [F32, F32])
        self.assertTrue(np.array_equal(s, 3 * ramp(3000)))
        self.assertTrue(np.array_equal(d, -ramp(3000)))

    def test_084_fg_sinks(self):
        tb = gr.top_block()
        src = vec_source(vectors(700), VEC4)
        snk = collector()
        tb.connect(src, snk)
        tb.run()
        del tb
        self.assertTrue(np.array_equal(np.array(snk.items), vectors(700)))

        received.clear()
        tb = gr.top_block()
        src = vec_source(vectors(700), VEC4)
        src2 = vec_source(ramp(700), F32)
        snk = receive()
        tb.connect(src, (snk, 0))
        tb.connect(src2, (snk, 1))
        tb.run()
        del tb
        self.assertTrue(np.array_equal(np.array([v for v, x in received]), vectors(700)))
        self.assertTrue(np.array_equal(np.array([x for v, x in received]), ramp(700)))

    def test_085_fg_decim(self):
        blk = mean_of_3()
        x, v = ramp(3000), vectors(3000)
        mean, total = run_block(blk, [(x, F32), (v, VEC4)], [F32, VEC4])
        self.assertEqual(blk.shapes, {((3,), (3, 4))})
        self.assertTrue(np.array_equal(mean, x.reshape(1000, 3).mean(axis=1)))
        self.assertTrue(np.array_equal(total, v.reshape(1000, 3, 4).sum(axis=1)))

        out, = run_block(largest_of_4(), [(ramp(4000), F32)], [F32])
        self.assertTrue(np.array_equal(out, ramp(4000)[3::4]))

    def test_086_fg_interp(self):
        out, = run_block(spread(), [(ramp(1000), F32)], [F32])
        self.assertTrue(np.array_equal(out, np.arange(3000) // 3 + (np.arange(3000) % 3) * 0.25))

        out, = run_block(twice(), [(vectors(600), VEC4)], [VEC4])
        self.assertTrue(np.array_equal(out[0::2], vectors(600)))
        self.assertTrue(np.array_equal(out[1::2], -vectors(600)))

    def test_087_fg_work_done(self):
        # The block ends the flowgraph in the middle of its input; the
        # items before the one that returned gr.WORK_DONE arrive.
        out, = run_block(first_items(1234), [(ramp(200000), F32)], [F32])
        self.assertTrue(np.array_equal(out, ramp(1234)))

    def test_088_fg_parameters(self):
        out, = run_block(scale(gain=0.5), [(vectors(400), VEC4)], [VEC4])
        self.assertTrue(np.array_equal(out, 0.5 * vectors(400)))

    # ------------------------------------------------------------------
    # The namespace
    # ------------------------------------------------------------------
    def test_100_namespace(self):
        for name in ('_per_item_work', '_per_item_store', '_check_per_item', '_PY_SCALARS'):
            self.assertTrue(hasattr(gateway, name), name)
            self.assertFalse(hasattr(gr, name), name)
        for doc in (gr.ports.__doc__, gr.sync_function.__doc__, gr.decim_function.__doc__,
                    gr.interp_function.__doc__, gr.sink_function.__doc__):
            self.assertIn('per_item', doc)
        self.assertIn('slow', gr.ports.__doc__)
        self.assertIn('slow', gr.sync_function.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_per_item)
