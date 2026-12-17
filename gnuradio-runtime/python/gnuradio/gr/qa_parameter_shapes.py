#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import pickle

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr import function_blocks
from gnuradio.gr_unittest import run_block

F32 = np.float32
C64 = np.complex64


def shapes(blk):
    """The item shapes of the input and of the output ports of a block."""
    return (tuple(t.shape for t in blk.in_sig().port_types(len(blk.input_names()))),
            tuple(t.shape for t in blk.out_sig().port_types(len(blk.output_names()))))


def noise(shape, dtype=F32, seed=1):
    return np.random.RandomState(seed).randint(-100, 100, shape).astype(dtype)


@gr.sync_function
def spectrum(x: gr.vector(C64, "n"), *, n=1024) -> gr.vector(F32, "n"):
    return np.abs(np.fft.fft(x)) ** 2


@gr.sync_function
def half_spectrum(x: gr.vector(F32, "n"), *, n=16, scale=1.0) -> gr.vector(C64, lambda n: n // 2 + 1):
    return scale * np.fft.rfft(x)


class test_parameter_shapes(gr_unittest.TestCase):

    def test_named_dimension(self):
        blk = spectrum(n=4096)
        self.assertEqual(shapes(blk), (((4096,),), ((4096,),)))
        self.assertEqual(blk.n, 4096)
        self.assertEqual(shapes(spectrum()), (((1024,),), ((1024,),)))
        for n in (2, 8, 64):
            x = noise((20, n)).astype(C64)
            out = run_block(spectrum(n=n), x)
            self.assertEqual(out.shape, (20, n))
            np.testing.assert_allclose(out, np.abs(np.fft.fft(x)) ** 2, rtol=1e-5)

    def test_function_of_parameters(self):
        for n in (2, 8, 9, 64):
            blk = half_spectrum(n=n, scale=2.0)
            self.assertEqual(shapes(blk), (((n,),), ((n // 2 + 1,),)))
            x = noise((10, n))
            np.testing.assert_allclose(run_block(blk, x), 2 * np.fft.rfft(x), rtol=1e-5)

        @gr.sync_function
        def flat(x: gr.vector(F32, ("rows", "cols")), *, rows=2, cols=3, unused=0
                 ) -> gr.vector(F32, lambda rows, cols, extra=5: rows * cols):
            return x.reshape(len(x), -1)

        self.assertEqual(shapes(flat()), (((2, 3),), ((6,),)))
        blk = flat(rows=4, cols=5)
        self.assertEqual(shapes(blk), (((4, 5),), ((20,),)))
        x = noise((7, 4, 5))
        np.testing.assert_array_equal(run_block(blk, x), x.reshape(7, 20))

    def test_mixed_shape_and_several_ports(self):
        @gr.sync_function
        def split(m: gr.vector(F32, ("n", 2)), w: gr.vector(F32, 2), *, n=3
                  ) -> function_blocks._output_ports((gr.vector(F32, "n"), F32, gr.vector(F32, (2, "n")))):
            return np.einsum('kij,kj->ki', m, w), m.sum(axis=(1, 2)), np.swapaxes(m, 1, 2)

        blk = split(n=5)
        self.assertEqual(shapes(blk), (((5, 2), (2,)), ((5,), (), (2, 5))))
        m, w = noise((6, 5, 2)), noise((6, 2), seed=2)
        a, b, c = run_block(blk, [m, w])
        np.testing.assert_array_equal(a, np.einsum('kij,kj->ki', m, w))
        np.testing.assert_array_equal(b, m.sum(axis=(1, 2)))
        np.testing.assert_array_equal(c, np.swapaxes(m, 1, 2))

    def test_explicit_signatures_and_in_place(self):
        @gr.sync_function(in_sig=[gr.vector(F32, "n")], out_sig=[gr.vector(F32, lambda n: 2 * n)])
        def twice(x, *, n=2):
            return np.concatenate([x, x], axis=1)

        self.assertEqual(shapes(twice(n=3)), (((3,),), ((6,),)))
        x = noise((4, 3))
        np.testing.assert_array_equal(run_block(twice(n=3), x), np.concatenate([x, x], axis=1))

        @gr.sync_function
        def fill(x: gr.vector(F32, "n"), *, out: gr.vector(F32, "n"), n=4):
            out[:] = x[:, ::-1]

        blk = fill(n=6)
        self.assertEqual(blk.output_names(), ('out',))
        x = noise((9, 6))
        np.testing.assert_array_equal(run_block(blk, x), x[:, ::-1])

    def test_source_sink_per_item(self):
        @gr.source_function
        def ramps(count, *, n=4) -> gr.vector(F32, "n"):
            return np.tile(np.arange(n, dtype=F32), (count, 1))

        out = run_block(ramps(n=7), max_items=5)
        np.testing.assert_array_equal(out, np.tile(np.arange(7, dtype=F32), (5, 1)))

        got = []

        @gr.sink_function(per_item=True)
        def keep(x: gr.vector(F32, "n"), *, n=4):
            got.append(x.copy())

        x = noise((6, 3))
        run_block(keep(n=3), x)
        np.testing.assert_array_equal(np.array(got), x)

        @gr.sync_function(per_item=True)
        def peak(x: gr.vector(F32, "n"), *, n=4) -> np.int32:
            return np.argmax(x)

        x = noise((30, 12))
        np.testing.assert_array_equal(run_block(peak(n=12), x), np.argmax(x, axis=1))

    def test_rates_and_windows(self):
        @gr.decim_function(decim="factor")
        def keep_first(x: F32, *, factor=4) -> F32:
            return x[::factor]

        @gr.interp_function(interp=lambda times: 2 * times)
        def repeat(x: F32, *, times=1) -> F32:
            return np.repeat(x, 2 * times)

        @gr.sync_function(window=lambda taps: len(taps), hop="hop")
        def fir(x: F32, *, taps=(1.0, 1.0), hop=1) -> F32:
            return x @ np.asarray(taps, dtype=F32)[::-1]

        x = np.arange(120, dtype=F32)
        self.assertEqual(keep_first().relative_rate(), 0.25)
        self.assertEqual(keep_first(factor=3).relative_rate_d(), 3)
        np.testing.assert_array_equal(run_block(keep_first(factor=3), x), x[::3])
        self.assertEqual(repeat(times=2).relative_rate(), 4.0)
        np.testing.assert_array_equal(run_block(repeat(times=2), x), np.repeat(x, 4))

        taps = (1.0, 2.0, 3.0, 4.0)
        blk = fir(taps=taps, hop=2)
        self.assertEqual((blk.history(), blk.relative_rate()), (3, 0.5))
        self.assertEqual(fir().history(), 2)
        want = np.convolve(x, taps)[:len(x)][1::2]
        np.testing.assert_array_equal(run_block(blk, x), want)

        # other taps of the same length may be set, another length not
        blk.taps = (4.0, 3.0, 2.0, 1.0)
        np.testing.assert_array_equal(run_block(blk, x), np.convolve(x, blk.taps)[:len(x)][1::2])
        with self.assertRaisesRegex(AttributeError, "fir 'fir': the parameter 'taps' gives a port its shape"):
            blk.taps = (1.0, 1.0)
        with self.assertRaisesRegex(AttributeError, "make a new block: fir\\(hop=1\\)"):
            blk.hop = 1
        self.assertEqual(blk.hop, 2)

    def test_classes(self):
        default, small = spectrum(), spectrum(n=8)
        self.assertIs(type(default), spectrum)
        self.assertIsNot(type(small), spectrum)
        self.assertIsInstance(small, spectrum)
        self.assertIs(type(spectrum(n=8)), type(small))
        self.assertIs(type(spectrum(n=1024)), spectrum)
        self.assertIs(type(spectrum(n=np.int64(8))), type(small))
        self.assertEqual((type(small).__name__, small.name()), ('spectrum', 'spectrum'))
        self.assertEqual(spectrum(n=8, name='other').name(), 'other')
        self.assertEqual(type(small).__qualname__, spectrum.__qualname__)
        self.assertEqual(type(small).__module__, spectrum.__module__)
        self.assertEqual(spectrum.work.__gr_ports__.in_types[0].shape, (1024,))
        self.assertEqual(type(small).work.__gr_ports__.in_types[0].shape, (8,))
        self.assertIs(type(small).function, spectrum.function)
        x = noise((2, 4)).astype(C64)
        np.testing.assert_allclose(spectrum.function(x), np.abs(np.fft.fft(x)) ** 2)
        # blocks of different sizes side by side
        a, b = spectrum(n=4), spectrum(n=16)
        self.assertEqual((shapes(a), shapes(b)), ((((4,),), ((4,),)), (((16,),), ((16,),))))
        self.assertEqual((a.n, b.n), (4, 16))
        # the class of one size does not make blocks of another
        self.assertEqual(type(small)(n=8).n, 8)
        with self.assertRaisesRegex(TypeError, "cannot make a block for others \\(n=16\\); call spectrum\\(\\)"):
            type(small)(n=16)

    def test_parameters_stay_attributes(self):
        blk = half_spectrum(n=8)
        blk.scale = 3.0
        blk.n = 8
        x = noise((5, 8))
        np.testing.assert_allclose(run_block(blk, x), 3 * np.fft.rfft(x), rtol=1e-5)
        with self.assertRaisesRegex(AttributeError, "cannot become 16; make a new block: half_spectrum\\(n=16\\)"):
            blk.n = 16
        self.assertEqual(blk.n, 8)
        with self.assertRaises(ValueError):
            blk.n = 0

    def test_value_errors_name_the_parameter(self):
        for value, error, text in ((0, ValueError, "n=0 is less than 1"), (-4, ValueError, "n=-4 is less than 1"),
                                   (2.0, TypeError, "n=2.0 is not an integer"),
                                   ('8', TypeError, "n='8' is not an integer"),
                                   (None, TypeError, "n=None is not an integer"),
                                   (True, TypeError, "n=True is not an integer")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                        error, r"spectrum\(\): parameter 'x' \(gr.vector\(complex64, 'n'\)\): " + text):
                    spectrum(n=value)
        with self.assertRaisesRegex(
                ValueError, r"the return annotation \(gr.vector\(complex64, <lambda>\(n\)\)\): <lambda>\(n\) "
                            r"returned 0 for n=1, which is less than 1"):
            @gr.sync_function
            def shrinks(x: gr.vector(F32, "n"), *, n=4) -> gr.vector(C64, lambda n: n - 1):
                return x
            shrinks(n=1)

        @gr.decim_function(decim="factor")
        def keep_first(x: F32, *, factor=4) -> F32:
            return x[::factor]

        with self.assertRaisesRegex(ValueError, r"keep_first\(\): decim: factor=0 is less than 1"):
            keep_first(factor=0)
        # the usual argument errors come from __init__, as before
        with self.assertRaisesRegex(TypeError, "spectrum\\(\\) got an unexpected keyword argument 'm'; it takes "
                                               "n, name"):
            spectrum(m=3)
        with self.assertRaisesRegex(TypeError, "takes its arguments by keyword only"):
            spectrum(8)

    def test_decoration_errors(self):
        with self.assertRaisesRegex(
                TypeError, r"gr.sync_function: .*f\(\): parameter 'x' \(gr.vector\(float32, 'm'\)\) depends on "
                           r"'m', which is not a parameter of the block: .*f\(\) has the parameter 'n'"):
            @gr.sync_function
            def f(x: gr.vector(F32, "m"), *, n=4) -> F32:
                return x[:, 0]
        with self.assertRaisesRegex(TypeError, r"the return annotation .* depends on 'k'.* has none"):
            @gr.sync_function
            def g(x: F32) -> gr.vector(F32, lambda k: k):
                return x
        with self.assertRaisesRegex(TypeError, r"gr.decim_function: .*h\(\): decim \('d'\) depends on 'd'"):
            @gr.decim_function(decim="d")
            def h(x: F32) -> F32:
                return x
        with self.assertRaisesRegex(TypeError, r"gr.sync_function: .*w\(\): hop .* depends on 'h'"):
            @gr.sync_function(window=4, hop=lambda h: h)
            def w(x: F32) -> F32:
                return x[:, 0]
        with self.assertRaisesRegex(ValueError, r"n=0 is less than 1.*That is the default value"):
            @gr.sync_function
            def d(x: gr.vector(F32, "n"), *, n=0) -> F32:
                return x[:, 0]
        with self.assertRaisesRegex(TypeError, "must be a plain named parameter"):
            gr.vector(F32, lambda *sizes: 4)

    def test_vector_is_unchanged(self):
        v = gr.vector(F32, 4)
        self.assertEqual((v, hash(v), repr(v)), ((F32, 4), hash((F32, 4)), 'gr.vector(float32, 4)'))
        self.assertIs(type(v), gr.vector)
        self.assertIs(type(gr.vector(F32, (4, 8))), gr.vector)
        self.assertEqual(pickle.loads(pickle.dumps(v)), v)
        # what is not a name is refused as before
        for bad in ("4", "", "not a name", "class", 2.0, None, int, [4], (4, "4")):
            with self.assertRaisesRegex(TypeError, "gr.vector: the length must be an integer", msg=repr(bad)):
                gr.vector(F32, bad)
        with self.assertRaisesRegex(ValueError, "gr.vector: the length must be at least 1"):
            gr.vector(F32, ("n", 0))
        with self.assertRaisesRegex(TypeError, "gr.vector: .* is not a numpy data type"):
            gr.vector("no type", "n")

    def test_unresolved_type(self):
        t = gr.vector(C64, "n")
        self.assertNotIsInstance(t, (gr.vector, tuple))
        self.assertEqual(repr(t), "gr.vector(complex64, 'n')")
        self.assertEqual(repr(gr.vector(F32, (4, "n"))), "gr.vector(float32, (4, 'n'))")
        self.assertEqual(t.parameters, ('n',))
        self.assertEqual(gr.vector(F32, ("a", lambda b, a: a * b, 3)).parameters, ('a', 'b'))
        resolved = t.resolve({'n': 16}, "here")
        self.assertIs(type(resolved), gr.vector)
        self.assertEqual(resolved, (C64, 16))
        self.assertEqual(gr.vector(F32, (4, "n")).resolve({'n': 2}, "here"), (F32, (4, 2)))
        # it is not an item type anywhere else
        with self.assertRaises(TypeError):
            np.dtype(t)
        with self.assertRaisesRegex(TypeError, r"in_sig\[0\]=gr.vector\(complex64, 'n'\) is not a numpy type"):
            class classic(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, "classic", [t], None)

                def work(self, input_items, output_items):
                    return len(input_items[0])
            classic()
        with self.assertRaisesRegex(TypeError, "gr.ports: .*whose shape depends on a parameter. Only a "
                                               "function block"):
            class with_ports(gr.sync_block):
                @gr.ports
                def work(self, x: t) -> F32:
                    return x[:, 0]
        with self.assertRaises(TypeError):
            gr.py_io_signature(1, 1, [t])

    def test_blocks_without_named_sizes_are_plain(self):
        @gr.sync_function
        def scale(x: gr.vector(F32, 4), *, gain=2.0) -> gr.vector(F32, 4):
            return gain * x

        blk = scale(gain=3.0)
        self.assertIs(type(blk), scale)
        self.assertNotIn('__new__', vars(scale))
        self.assertNotIsInstance(vars(scale).get('gain'), property)
        blk.gain = 4.0
        x = noise((5, 4))
        np.testing.assert_array_equal(run_block(blk, x), 4 * x)

        # a str that is no name is refused as a rate, as before
        with self.assertRaisesRegex(TypeError, "gr.decim_function: decim must be an integer of at least 1, "
                                               "not '4'"):
            gr.decim_function(decim='4')(lambda x: x)

    def test_documented(self):
        self.assertIn('lambda n: n // 2 + 1', gr.vector.__doc__)
        self.assertIn('"n"', gr.sync_function.__doc__)
        self.assertIn('AttributeError', function_blocks.__doc__)
        self.assertIn('parameter', gr.decim_function.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_parameter_shapes)
