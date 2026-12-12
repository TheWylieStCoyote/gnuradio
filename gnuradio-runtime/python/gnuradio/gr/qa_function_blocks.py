#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import inspect
import time
import typing

import numpy as np
import pmt

from gnuradio import gr, gr_unittest
from gnuradio.gr import function_blocks, gateway

F32 = np.float32
C64 = np.complex64
VEC4 = (np.float32, 4)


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


########################################################################
# Function blocks under test
########################################################################
@gr.sync_function
def mag_squared(x: np.complex64) -> np.float32:
    """the squared magnitude"""
    return np.abs(x) ** 2


@gr.sync_function(in_sig=[np.complex64], out_sig=[np.float32])
def mag2(x):
    return np.abs(x) ** 2


@gr.sync_function()
def scale(x: F32, *, gain=1.0, offset=0.0) -> F32:
    return gain * x + offset


@gr.sync_function
def sum_and_difference(a: F32, b: F32) -> typing.Tuple[F32, F32]:
    return a + b, a - b


@gr.sync_function
def scale_in_place(x: F32, *, out: F32, gain=2.0):
    np.multiply(x, gain, out=out)


@gr.decim_function(decim=4)
def take_every_fourth(x: np.complex64) -> np.complex64:
    return x[::4]


@gr.interp_function(interp=2)
def repeat(x: np.float32) -> np.float32:
    return np.repeat(x, 2)


class test_function_blocks(gr_unittest.TestCase):

    def assertRaisesWith(self, exc, *fragments):
        """assertRaises that also wants every fragment in the message."""
        test = self

        class context(object):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, tb):
                test.assertIsNotNone(exc_type, "{} not raised".format(exc.__name__))
                if not issubclass(exc_type, exc):
                    return False
                for fragment in fragments:
                    test.assertIn(fragment, str(exc_value))
                return True

        return context()

    # ------------------------------------------------------------------
    # The class that the decorator makes
    # ------------------------------------------------------------------
    def test_001_is_a_block_class(self):
        self.assertTrue(inspect.isclass(mag_squared))
        self.assertTrue(issubclass(mag_squared, gr.sync_block))
        self.assertTrue(issubclass(take_every_fourth, gr.decim_block))
        self.assertTrue(issubclass(repeat, gr.interp_block))
        self.assertEqual(mag_squared.__name__, 'mag_squared')
        self.assertEqual(mag_squared.__qualname__, 'mag_squared')
        self.assertEqual(mag_squared.__module__, __name__)
        self.assertEqual(mag_squared.__doc__, 'the squared magnitude')
        self.assertIsNone(mag2.__doc__)
        blk = mag_squared()
        self.assertIsInstance(blk, gr.sync_block)
        self.assertIsInstance(blk, mag_squared)
        self.assertEqual(blk.name(), 'mag_squared')
        self.assertEqual(mag_squared(name='power').name(), 'power')
        self.assertIsNot(mag_squared(), blk)

    def test_002_function_stays_reachable(self):
        self.assertTrue(inspect.isfunction(mag_squared.function))
        self.assertEqual(mag_squared.function.__name__, 'mag_squared')
        x = np.array([3 + 4j], dtype=C64)
        self.assertEqual(mag_squared.function(x)[0], 25)
        self.assertEqual(mag_squared().function(x)[0], 25)
        self.assertEqual(scale.function(ramp(3), gain=2)[2], 4)

    def test_003_ports_information(self):
        info = mag_squared.work.__gr_ports__
        self.assertIsInstance(info, gateway._ports_info)
        self.assertEqual(info.in_names, ('x',))
        self.assertEqual(info.in_types, (np.dtype(C64),))
        self.assertEqual(info.out_types, (np.dtype(F32),))
        self.assertFalse(info.in_place)
        # explicit signatures end up in the same place
        info = mag2.work.__gr_ports__
        self.assertEqual((info.in_names, info.in_types, info.out_types),
                         (('x',), (np.dtype(C64),), (np.dtype(F32),)))
        # parameters are not ports
        info = scale.work.__gr_ports__
        self.assertEqual((info.in_names, info.out_names), (('x',), ()))
        info = scale_in_place.work.__gr_ports__
        self.assertEqual((info.in_names, info.out_names, info.in_place), (('x',), ('out',), True))
        self.assertEqual(info.out_types, (np.dtype(F32),))
        self.assertIn('mag_squared.work', repr(mag_squared.work.__gr_ports__))
        blk = mag_squared()
        self.assertEqual(tuple(blk.in_sig()), (np.dtype(C64),))
        self.assertEqual(tuple(blk.out_sig()), (np.dtype(F32),))

    def test_004_class_signature(self):
        self.assertEqual(str(inspect.signature(scale)), '(*, gain=1.0, offset=0.0, name=None)')
        self.assertEqual(str(inspect.signature(mag_squared)), '(*, name=None)')

    def test_005_classic_work_call(self):
        blk = mag_squared()
        out = np.zeros(2, dtype=F32)
        self.assertEqual(blk.work([np.array([1j, 2], dtype=C64)], [out]), 2)
        self.assertEqual(list(out), [1, 4])

    # ------------------------------------------------------------------
    # Flowgraphs, one per kind
    # ------------------------------------------------------------------
    def test_010_sync(self):
        data = (ramp(5000) + 1j * ramp(5000)).astype(C64)
        for cls in (mag_squared, mag2):
            blk = cls()
            out, = run_block(blk, [(data, C64)], [F32])
            self.assertTrue(np.array_equal(out, (np.abs(data) ** 2).astype(F32)), cls.__name__)

    def test_011_sync_several_ports(self):
        a, b = ramp(3000), 2 * ramp(3000)
        blk = sum_and_difference()
        s, d = run_block(blk, [(a, F32), (b, F32)], [F32, F32])
        self.assertTrue(np.array_equal(s, a + b))
        self.assertTrue(np.array_equal(d, a - b))

    def test_012_sync_explicit_several_ports(self):
        @gr.sync_function(in_sig=[F32, 'float32'], out_sig=[F32, np.dtype(F32)])
        def both(a, b):
            return a + b, a - b

        info = both.work.__gr_ports__
        self.assertEqual((info.in_names, info.in_types), (('a', 'b'), (np.dtype(F32),) * 2))
        self.assertEqual(info.out_types, (np.dtype(F32),) * 2)
        a, b = ramp(3000), 2 * ramp(3000)
        blk = both()
        s, d = run_block(blk, [(a, F32), (b, F32)], [F32, F32])
        self.assertTrue(np.array_equal(s, a + b))
        self.assertTrue(np.array_equal(d, a - b))

    def test_013_sync_vectors(self):
        @gr.sync_function
        def row_sums(x: VEC4) -> F32:
            return x.sum(axis=1)

        @gr.sync_function(in_sig=[VEC4], out_sig=[VEC4])
        def reverse(x):
            return x[:, ::-1]

        data = ramp(4000).reshape(-1, 4)
        blk = row_sums()
        out, = run_block(blk, [(data, VEC4)], [F32])
        self.assertTrue(np.array_equal(out, data.sum(axis=1)))
        blk = reverse()
        out, = run_block(blk, [(data, VEC4)], [VEC4])
        self.assertTrue(np.array_equal(out, data[:, ::-1]))

    def test_014_sync_in_place(self):
        blk = scale_in_place(gain=3.0)
        out, = run_block(blk, [(ramp(4000), F32)], [F32])
        self.assertTrue(np.array_equal(out, 3 * ramp(4000)))

        @gr.sync_function(in_sig=[F32], out_sig=[F32, F32])
        def split(x, *, low, high):
            low[:] = np.minimum(x, 10)
            high[:] = np.maximum(x, 10)

        self.assertEqual(split.work.__gr_ports__.out_names, ('low', 'high'))
        blk = split()
        low, high = run_block(blk, [(ramp(100), F32)], [F32, F32])
        self.assertTrue(np.array_equal(low, np.minimum(ramp(100), 10)))
        self.assertTrue(np.array_equal(high, np.maximum(ramp(100), 10)))

    def test_015_decim(self):
        data = ramp(4000, C64)
        blk = take_every_fourth()
        self.assertIsInstance(blk, gr.decim_block)
        out, = run_block(blk, [(data, C64)], [C64])
        self.assertTrue(np.array_equal(out, data[::4]))

        @gr.decim_function(decim=np.int64(2), in_sig=[F32], out_sig=[F32])
        def pair_sums(x, *, weight=1.0):
            return weight * (x[0::2] + x[1::2])

        blk = pair_sums(weight=2.0)
        out, = run_block(blk, [(ramp(1000), F32)], [F32])
        self.assertTrue(np.array_equal(out, 2 * (ramp(1000)[0::2] + ramp(1000)[1::2])))

    def test_016_interp(self):
        blk = repeat()
        self.assertIsInstance(blk, gr.interp_block)
        out, = run_block(blk, [(ramp(3000), F32)], [F32])
        self.assertTrue(np.array_equal(out, np.repeat(ramp(3000), 2)))

        @gr.interp_function(interp=3)
        def hold(x: F32, *, out: F32):
            out[:] = np.repeat(x[:len(out) // 3], 3)

        blk = hold()
        out, = run_block(blk, [(ramp(1000), F32)], [F32])
        self.assertTrue(np.array_equal(out, np.repeat(ramp(1000), 3)))

    def test_017_source(self):
        sent = []

        @gr.source_function
        def count(n) -> np.float32:
            start = sum(sent)
            if start >= 5000:
                return gr.WORK_DONE
            n = min(n, 5000 - start)
            sent.append(n)
            return np.arange(start, start + n, dtype=np.float32)

        self.assertTrue(issubclass(count, gr.sync_block))
        self.assertEqual(count.work.__gr_ports__.size_param, 'n')
        blk = count()
        out, = run_block(blk, [], [F32])
        self.assertTrue(np.array_equal(out, ramp(5000)))

    def test_018_source_variants(self):
        left = [3000]

        def produce(n):
            if not left[0]:
                return gr.WORK_DONE
            n = min(n, left[0])
            left[0] -= n
            return np.ones(n, dtype=F32)

        @gr.source_function
        def annotated(n: int) -> F32:
            return produce(n)

        @gr.source_function(out_sig=[F32])
        def explicit(count):
            return produce(count)

        @gr.source_function
        def in_place(*, out: F32):
            ones = produce(len(out))
            if ones is gr.WORK_DONE:
                return gr.WORK_DONE
            out[:len(ones)] = ones
            return len(ones)

        @gr.sync_function(in_sig=None, out_sig=[F32])
        def as_sync(n):
            return produce(n)

        for cls in (annotated, explicit, in_place, as_sync):
            left[0] = 3000
            blk = cls()
            out, = run_block(blk, [], [F32])
            self.assertTrue(np.array_equal(out, np.ones(3000, dtype=F32)), cls.__name__)

    def test_019_sink(self):
        chunks = []

        @gr.sink_function
        def collect(x: np.uint8):
            chunks.append(x.copy())

        @gr.sink_function(in_sig=[np.uint8, np.uint8])
        def collect2(a, b):
            chunks.append(a + b)

        self.assertEqual(collect.work.__gr_ports__.out_types, ())
        data = (np.arange(3000) % 100).astype(np.uint8)
        blk = collect()
        run_block(blk, [(data, np.uint8)], [])
        self.assertTrue(np.array_equal(np.concatenate(chunks), data))
        del chunks[:]
        blk = collect2()
        run_block(blk, [(data, np.uint8), (data, np.uint8)], [])
        self.assertTrue(np.array_equal(np.concatenate(chunks), 2 * data))

    def test_020_chain_of_function_blocks(self):
        @gr.source_function
        def numbers(n) -> F32:
            if numbers_left[0] == 0:
                return gr.WORK_DONE
            n = min(n, numbers_left[0])
            numbers_left[0] -= n
            return np.full(n, 2, dtype=F32)

        got = []

        @gr.sink_function
        def keep(x: F32):
            got.append(x.copy())

        numbers_left = [2000]
        tb = gr.top_block()
        src, a, b, snk = numbers(), scale(gain=3.0), scale(offset=1.0, name='plus_one'), keep()
        tb.connect(src, a, b, snk)
        tb.run()
        del tb
        self.assertTrue(np.array_equal(np.concatenate(got), np.full(2000, 7, dtype=F32)))

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def test_030_parameters(self):
        blk = scale()
        self.assertEqual((blk.gain, blk.offset), (1.0, 0.0))
        blk = scale(gain=2.0)
        other = scale(offset=5.0)
        self.assertEqual((blk.gain, blk.offset), (2.0, 0.0))
        self.assertEqual((other.gain, other.offset), (1.0, 5.0))
        out = np.zeros(3, dtype=F32)
        blk.work([ramp(3)], [out])
        self.assertEqual(list(out), [0, 2, 4])
        blk.gain = 3
        blk.offset = 1
        blk.work([ramp(3)], [out])
        self.assertEqual(list(out), [1, 4, 7])
        other.work([ramp(3)], [out])
        self.assertEqual(list(out), [5, 6, 7])

    def test_031_parameters_in_a_flowgraph(self):
        blk = scale(gain=2.0, offset=1.0)
        out, = run_block(blk, [(ramp(3000), F32)], [F32])
        self.assertTrue(np.array_equal(out, 2 * ramp(3000) + 1))

    def test_032_construction_errors(self):
        with self.assertRaisesWith(TypeError, 'scale()', "'gian'", 'gain, offset, name'):
            scale(gian=2)
        with self.assertRaisesWith(TypeError, 'scale()', 'keyword', 'gain, offset, name'):
            scale(2.0)
        with self.assertRaisesWith(TypeError, 'scale()', 'name', 'str'):
            scale(name=3)
        with self.assertRaisesWith(TypeError, 'mag_squared()', "'gain'"):
            mag_squared(gain=2)

    def test_033_parameter_names(self):
        for bad in ('name', 'history', 'work', 'gateway', '_hidden', 'function'):
            with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', "'{}'".format(bad), 'rename'):
                exec("@gr.sync_function\ndef f(x: F32, *, {}=1) -> F32:\n    return x\n".format(bad),
                     {'gr': gr, 'F32': F32})

    # ------------------------------------------------------------------
    # Errors when decorating
    # ------------------------------------------------------------------
    def test_040_missing_types(self):
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', "'x'", 'annotation', 'in_sig'):
            @gr.sync_function
            def f(x):
                return x
        with self.assertRaisesWith(TypeError, 'gr.decim_function', 'f()', "'b'", 'annotation', 'in_sig'):
            @gr.decim_function(decim=2)
            def f(a: F32, b) -> F32:
                return a
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', 'neither'):
            @gr.sync_function
            def f():
                return None
        # the messages of gr.ports, under the name of the decorator used
        with self.assertRaisesWith(TypeError, 'gr.sync_function: ', 'f()', "'x'", 'not an item type'):
            @gr.sync_function
            def f(x: None) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', 'mixes the two forms'):
            @gr.sync_function
            def f(x: F32, *, out: F32) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', 'nowhere'):
            @gr.sync_function
            def f(x: 'nowhere.float32') -> F32:
                return x

    def test_041_keyword_only_parameters(self):
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', "'gain'", 'default', 'output buffer'):
            @gr.sync_function
            def f(x: F32, *, gain) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', "'gain'", 'keyword-only', 'gain=2.0'):
            @gr.sync_function
            def f(x: F32, gain=2.0) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'f()', "'*inputs'"):
            @gr.sync_function
            def f(*inputs) -> F32:
                return inputs[0]
        with self.assertRaisesWith(TypeError, 'f()', "'**params'"):
            @gr.sync_function
            def f(x: F32, **params) -> F32:
                return x

    def test_042_explicit_signature_errors(self):
        with self.assertRaisesWith(TypeError, 'f()', 'in_sig has 2 entries', "1 positional parameter ('x')"):
            @gr.sync_function(in_sig=[F32, F32], out_sig=[F32])
            def f(x):
                return x
        with self.assertRaisesWith(TypeError, 'f()', 'out_sig has 1 entries', "'a', 'b'"):
            @gr.sync_function(in_sig=[F32], out_sig=[F32])
            def f(x, *, a, b):
                return None
        with self.assertRaisesWith(TypeError, 'f()', 'entry 0 of in_sig', 'nonsense'):
            @gr.sync_function(in_sig=['nonsense'], out_sig=[F32])
            def f(x):
                return x
        with self.assertRaisesWith(TypeError, 'f()', 'in_sig must be a list'):
            @gr.sync_function(in_sig=F32, out_sig=[F32])
            def f(x):
                return x

    def test_043_explicit_signatures_win(self):
        @gr.sync_function(in_sig=[F32], out_sig=[F32])
        def f(x: C64) -> C64:
            return x

        info = f.work.__gr_ports__
        self.assertEqual((info.in_types, info.out_types), ((np.dtype(F32),), (np.dtype(F32),)))

        # one of them given: the other one comes from the annotations
        @gr.sync_function(in_sig=[F32])
        def g(x) -> C64:
            return x

        info = g.work.__gr_ports__
        self.assertEqual((info.in_types, info.out_types), ((np.dtype(F32),), (np.dtype(C64),)))

    def test_044_not_a_plain_function(self):
        class with_call(object):
            def __call__(self, x: F32) -> F32:
                return x

        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'class', 'gr.ports'):
            gr.sync_function(with_call)
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'must decorate a function', 'gr.ports'):
            gr.sync_function(with_call())
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'must decorate a function'):
            gr.sync_function(np.abs)
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'f()', 'generator'):
            @gr.sync_function
            def f(x: F32) -> F32:
                yield x
        with self.assertRaisesWith(TypeError, 'gr.sync_function', 'work()', 'self', 'gr.ports'):
            class blk(object):
                @gr.sync_function
                def work(self, x: F32) -> F32:
                    return x

    def test_045_rates(self):
        with self.assertRaisesWith(TypeError, 'gr.decim_function', 'decim='):
            @gr.decim_function
            def f(x: F32) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'gr.interp_function', 'interp='):
            @gr.interp_function()
            def f(x: F32) -> F32:
                return x
        for bad in (0, -1, 2.0, True, '2'):
            with self.assertRaisesWith(TypeError, 'gr.decim_function', 'decim', repr(bad)):
                gr.decim_function(decim=bad)(lambda x: x)
        with self.assertRaises(TypeError):
            gr.sync_function(decim=2)

    def test_046_source_and_sink_checks(self):
        with self.assertRaisesWith(TypeError, 'gr.source_function', 'f()', 'input ports (x)', 'gr.sync_function'):
            @gr.source_function
            def f(x: F32) -> F32:
                return x
        with self.assertRaisesWith(TypeError, 'gr.source_function', 'f()', 'no output port'):
            @gr.source_function
            def f(n):
                return None
        with self.assertRaisesWith(TypeError, 'gr.sink_function', 'f()', 'output ports (float32)'):
            @gr.sink_function
            def f(x: F32) -> F32:
                return x
        with self.assertRaises(TypeError):
            gr.source_function(in_sig=[F32])
        with self.assertRaises(TypeError):
            gr.sink_function(out_sig=[F32])

    def test_047_options_are_keyword_only(self):
        # Room for later options: nothing but the function is positional,
        # and what is not an option yet is refused.
        with self.assertRaises(TypeError):
            gr.sync_function(lambda x: x, [F32], [F32])
        with self.assertRaises(TypeError):
            gr.sync_function(per_vector=True)
        # per_item is an option now (qa_per_item.py), but not of a source.
        with self.assertRaises(TypeError):
            gr.source_function(per_item=True)

    def test_048_lambda(self):
        double = gr.sync_function(lambda x: 2 * x, in_sig=[F32], out_sig=[F32])
        blk = double()
        self.assertEqual(blk.name(), '<lambda>')
        out, = run_block(blk, [(ramp(1000), F32)], [F32])
        self.assertTrue(np.array_equal(out, 2 * ramp(1000)))

    # ------------------------------------------------------------------
    # What the function returns: the checks of gr.ports
    # ------------------------------------------------------------------
    def test_050_result_checks(self):
        @gr.sync_function
        def returns(x: F32, *, result=None) -> F32:
            return result

        blk = returns()
        x, out = ramp(4), np.zeros(4, dtype=F32)
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'returned None'):
            blk.work([x], [out])
        blk.result = np.zeros(5, dtype=F32)
        with self.assertRaisesWith(ValueError, "returns 'returns'", 'returned 5 items', 'at most 4'):
            blk.work([x], [out])
        blk.result = np.zeros(4, dtype=C64)
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'complex64', 'float32'):
            blk.work([x], [out])
        blk.result = np.zeros((4, 2), dtype=F32)
        with self.assertRaisesWith(ValueError, "returns 'returns'", 'shape'):
            blk.work([x], [out])
        blk.result = 1.0
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'single value'):
            blk.work([x], [out])
        blk.result = [1.0, 2.0]     # fewer items, float64
        self.assertEqual(blk.work([x], [out]), 2)
        self.assertEqual(list(out), [1, 2, 0, 0])
        blk.result = gr.WORK_DONE
        self.assertEqual(blk.work([x], [out]), -1)

    def test_051_result_checks_of_other_kinds(self):
        blk = repeat()
        out = np.zeros(4, dtype=F32)
        self.assertEqual(blk.work([ramp(2)], [out]), 4)
        self.assertEqual(list(out), [0, 0, 1, 1])

        @gr.interp_function(interp=2)
        def odd(x: F32) -> F32:
            return x[:1]

        blk = odd()
        with self.assertRaisesWith(ValueError, "odd 'odd'", 'multiple'):
            blk.work([ramp(2)], [out])

        @gr.sink_function
        def talkative(x: F32):
            return x

        blk = talkative()
        with self.assertRaisesWith(TypeError, "talkative 'talkative'", 'no output ports'):
            blk.work([ramp(2)], [])

        @gr.sync_function
        def too_many(x: F32, *, out: F32):
            return len(out) + 1

        blk = too_many()
        with self.assertRaisesWith(ValueError, "too_many 'too_many'", 'returned 5'):
            blk.work([ramp(4)], [out])

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------
    def test_060_message_function(self):
        @gr.message_function("in", "out")
        def add(msg, *, amount=1):
            """adds"""
            if pmt.to_long(msg) < 0:
                return None
            return pmt.from_long(pmt.to_long(msg) + amount)

        got = []

        @gr.message_function("in")
        def collect(msg):
            got.append(pmt.to_long(msg))

        self.assertTrue(issubclass(add, gr.basic_block))
        self.assertEqual((add.__name__, add.__doc__), ('add', 'adds'))
        blk = add(amount=10)
        snk = collect(name='collector')
        self.assertEqual(blk.name(), 'add')
        self.assertEqual(snk.name(), 'collector')
        self.assertIn('in', pmt.to_python(blk.message_ports_in()))
        self.assertEqual(list(pmt.to_python(blk.message_ports_out())), ['out'])
        self.assertEqual(pmt.length(snk.message_ports_out()), 0)
        self.assertEqual(pmt.to_long(add.function(pmt.from_long(1))), 2)

        tb = gr.top_block()
        tb.msg_connect(blk, "out", snk, "in")
        tb.start()
        for value in (1, -5, 2):
            blk.to_basic_block()._post(pmt.intern("in"), pmt.from_long(value))
        deadline = time.time() + 10
        while len(got) < 2 and time.time() < deadline:
            time.sleep(0.01)
        tb.stop()
        tb.wait()
        del tb
        self.assertEqual(got, [11, 12])

    def test_061_message_function_errors(self):
        with self.assertRaisesWith(TypeError, 'gr.message_function', 'names of its message ports'):
            @gr.message_function
            def f(msg):
                return msg
        with self.assertRaisesWith(TypeError, 'gr.message_function', 'names of its message ports'):
            gr.message_function("in", 3)
        with self.assertRaisesWith(TypeError, 'gr.message_function', 'f()', 'one positional parameter'):
            @gr.message_function("in")
            def f(msg, other):
                return msg
        with self.assertRaisesWith(TypeError, 'gr.message_function', 'f()', 'one positional parameter'):
            @gr.message_function("in")
            def f(msg, *, out):
                return msg

        @gr.message_function("in", "out")
        def not_a_pmt(msg):
            return 5

        @gr.message_function("in")
        def no_port(msg):
            return msg

        with self.assertRaisesWith(TypeError, "not_a_pmt 'not_a_pmt'", 'PMT', "'out'"):
            not_a_pmt().handle_message(pmt.PMT_NIL)
        with self.assertRaisesWith(TypeError, "no_port 'no_port'", 'must return None'):
            no_port().handle_message(pmt.PMT_NIL)

    # ------------------------------------------------------------------
    # The namespace
    # ------------------------------------------------------------------
    def test_100_namespace(self):
        for name in ('sync_function', 'decim_function', 'interp_function', 'source_function',
                     'sink_function', 'message_function'):
            self.assertIs(getattr(gr, name), getattr(function_blocks, name))
            self.assertIn('@gr.' + name, getattr(gr, name).__doc__)
        for name in ('inspect', 'numpy', 'sys', '_gateway', '_block_class', '_work_method'):
            self.assertFalse(hasattr(gr, name), name)
        self.assertIn('gr.ports', function_blocks.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_function_blocks)
