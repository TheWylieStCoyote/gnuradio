#!/usr/bin/env python
#
# Copyright 2006,2007,2010,2015 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


from gnuradio import gr, gr_unittest
import numpy as np
import time


class test_random(gr_unittest.TestCase):
    # NOTE: For tests on the output distribution of the random numbers, see
    # gnuradio-runtime/apps/evaluation_random_numbers.py.

    # Check for range [0,1) of uniform distributed random numbers
    def test_1(self):
        num_tests = 10000
        values = np.zeros(num_tests)
        rndm = gr.random()
        for k in range(num_tests):
            values[k] = rndm.ran1()
        for value in values:
            self.assertLess(value, 1)
            self.assertGreaterEqual(value, 0)

    # Same seed should yield same random values.
    def test_2_same_seed(self):
        num = 5
        # Init with fixed seed.
        rndm0 = gr.random(42)
        rndm1 = gr.random(42)
        for k in range(num):
            x = rndm0.ran1()
            y = rndm1.ran1()
            self.assertEqual(x, y)

    # reseed should yield same numbers.
    def test_003_reseed(self):
        num = 5
        x = np.zeros(num)
        y = np.zeros(num)
        rndm = gr.random(43)  # init with fix seed 1
        for k in range(num):
            x[k] = rndm.ran1()
        rndm.reseed(43)  # init with fix seed 2
        for k in range(num):
            y[k] = rndm.ran1()
        self.assertFloatTuplesAlmostEqual(x, y)

    def test_004_integer(self):
        nitems = 100000
        minimum = 2
        maximum = 42
        rng = gr.random(1, minimum, maximum)
        rnd_vals = np.zeros(nitems, dtype=int)
        for i in range(nitems):
            rnd_vals[i] = rng.ran_int()
        self.assertGreaterEqual(minimum, np.min(rnd_vals))
        self.assertLess(np.max(rnd_vals), maximum)

    def test_005_xoroshiro128p_seed_stability(self):
        """
        Test that seeding is stable.
        It's basically an API break if it isn't.

        We simply check for the first value of a sequence
        being the same as it was when the module was integrated.
        """
        rng = gr.xoroshiro128p_prng(42)
        self.assertEqual(3520422898491873512, rng())

    def test_006_xoroshiro128p_reproducibility(self):
        """
        Make sure two RNGs with the same seed yield the same
        sequence
        """
        seed = 123456
        N = 10000
        rng1 = gr.xoroshiro128p_prng(123456)
        rng2 = gr.xoroshiro128p_prng(123456)
        self.assertSequenceEqual(
            tuple(rng1() for _ in range(N)),
            tuple(rng2() for _ in range(N)))

    def test_007_xoroshiro128p_range(self):
        """
        Check bounds.
        Check whether a long sequence of values are within that bounds.
        """
        N = 10**6

        self.assertEqual(gr.xoroshiro128p_prng.min(), 0)
        self.assertEqual(gr.xoroshiro128p_prng.max(), 2**64 - 1)
        rng = gr.xoroshiro128p_prng(42)
        arr = all((0 <= rng() <= 2**64 - 1 for _ in range(N)))
        self.assertTrue(arr)

    # The methods of gr.random that take the keyword argument "size", as
    # (name, positional arguments, dtype of the array).
    sized_methods = (
        ('ran_int', (), np.int64),
        ('ran1', (), np.float32),
        ('gasdev', (), np.float32),
        ('laplacian', (), np.float32),
        ('rayleigh', (), np.float32),
        ('impulse', (1.5,), np.float32),
        ('rayleigh_complex', (), np.complex64),
    )

    def test_008_size_equals_single_calls(self):
        """
        An array holds the values of repeated single calls, bit for bit.
        The odd length leaves gasdev with a stored second value.
        """
        num = 1001
        for name, args, dtype in self.sized_methods:
            with self.subTest(method=name):
                rng0 = gr.random(42, -1000, 1000)
                rng1 = gr.random(42, -1000, 1000)
                single = np.array([getattr(rng0, name)(*args) for _ in range(num)], dtype=dtype)
                values = getattr(rng1, name)(*args, size=num)
                self.assertEqual(values.tobytes(), single.tobytes())
                # Both generators are left in the same state.
                self.assertEqual(getattr(rng1, name)(*args), getattr(rng0, name)(*args))
                self.assertEqual(rng1.gasdev(), rng0.gasdev())

    def test_009_size_mixed_with_single_calls(self):
        """
        Arrays and single calls draw from one sequence, whatever the split.
        """
        for name, args, dtype in self.sized_methods:
            with self.subTest(method=name):
                rng0 = gr.random(7)
                rng1 = gr.random(7)
                expected = getattr(rng0, name)(*args, size=30)
                method = getattr(rng1, name)
                parts = [method(*args, size=3), [method(*args)], method(*args, size=(2, 5)).ravel(),
                         method(*args, size=0), [method(*args, size=())], method(*args, size=15)]
                self.assertEqual(np.concatenate(parts).astype(dtype).tobytes(), expected.tobytes())

    def test_010_size_dtype_and_shape(self):
        for name, args, dtype in self.sized_methods:
            with self.subTest(method=name):
                rng = gr.random(3)
                method = getattr(rng, name)
                for size, shape in ((5, (5,)), (np.int64(5), (5,)), ((5,), (5,)), ((4, 8), (4, 8)),
                                    ([2, 3, 4], (2, 3, 4)), (np.array([2, 3]), (2, 3)), ((3, 0), (3, 0))):
                    values = method(*args, size=size)
                    self.assertIsInstance(values, np.ndarray)
                    self.assertEqual(values.dtype, dtype)
                    self.assertEqual(values.shape, shape)
                    self.assertTrue(values.flags.c_contiguous)
                    self.assertTrue(values.flags.writeable)

    def test_011_size_tuple_is_c_order(self):
        rng0 = gr.random(11)
        rng1 = gr.random(11)
        flat = rng0.gasdev(size=24)
        values = rng1.gasdev(size=(2, 3, 4))
        self.assertTrue(np.array_equal(values, flat.reshape((2, 3, 4))))
        self.assertEqual(values[1, 2, 3], flat[23])
        self.assertEqual(values[0, 1, 0], flat[4])

    def test_012_size_zero(self):
        """
        An empty array draws nothing.
        """
        for name, args, dtype in self.sized_methods:
            with self.subTest(method=name):
                rng0 = gr.random(5)
                rng1 = gr.random(5)
                values = getattr(rng1, name)(*args, size=0)
                self.assertEqual(values.shape, (0,))
                self.assertEqual(values.dtype, dtype)
                self.assertEqual(getattr(rng1, name)(*args), getattr(rng0, name)(*args))

    def test_013_size_empty_tuple(self):
        """
        As in numpy.random, size=() gives a 0-d array with one value.
        """
        for name, args, dtype in self.sized_methods:
            with self.subTest(method=name):
                rng0 = gr.random(5)
                rng1 = gr.random(5)
                values = getattr(rng1, name)(*args, size=())
                self.assertIsInstance(values, np.ndarray)
                self.assertEqual(values.shape, ())
                self.assertEqual(values.dtype, dtype)
                self.assertEqual(values[()], dtype(getattr(rng0, name)(*args)))

    def test_014_size_none(self):
        """
        size=None is a call without size: same type, same value.
        """
        for name, args, _ in self.sized_methods:
            with self.subTest(method=name):
                rng0 = gr.random(9)
                rng1 = gr.random(9)
                without = getattr(rng0, name)(*args)
                with_none = getattr(rng1, name)(*args, size=None)
                self.assertIs(type(with_none), type(without))
                self.assertEqual(with_none, without)
        rng = gr.random(9)
        self.assertIs(type(rng.ran_int()), int)
        self.assertIs(type(rng.gasdev()), float)
        self.assertIs(type(rng.rayleigh_complex()), complex)

    def test_015_impulse_factor_and_size(self):
        rng0 = gr.random(21)
        rng1 = gr.random(21)
        rng2 = gr.random(21)
        single = np.array([rng0.impulse(2.0) for _ in range(100)], dtype=np.float32)
        self.assertTrue(np.array_equal(rng1.impulse(2.0, size=100), single))
        self.assertTrue(np.array_equal(rng2.impulse(factor=2.0, size=100), single))
        # Values not above the factor are replaced with zero.
        self.assertTrue(np.any(single == 0))
        self.assertTrue(np.all((single == 0) | (single > 2.0)))
        # size is keyword-only and factor stays required.
        with self.assertRaises(TypeError):
            rng1.impulse(2.0, 100)
        with self.assertRaises(TypeError):
            rng1.impulse(size=100)

    def test_016_size_is_keyword_only(self):
        rng = gr.random(1)
        for name in ('ran_int', 'ran1', 'gasdev', 'laplacian', 'rayleigh', 'rayleigh_complex'):
            with self.subTest(method=name):
                with self.assertRaises(TypeError):
                    getattr(rng, name)(4)

    def test_017_size_invalid(self):
        for name, args, _ in self.sized_methods:
            method = getattr(gr.random(1), name)
            for size in (-1, (2, -1), [-3], 2**70, (2**40, 2**40)):
                with self.subTest(method=name, size=size):
                    with self.assertRaises(ValueError):
                        method(*args, size=size)
            for size in (1.0, 2.5, '3', b'3', (2, 1.0), (2, '3'), ((2, 3),), True, (2, False), {}, object()):
                with self.subTest(method=name, size=size):
                    with self.assertRaises(TypeError):
                        method(*args, size=size)

    def test_018_size_integer_limits(self):
        minimum = -7
        maximum = 5
        rng = gr.random(1, minimum, maximum)
        values = rng.ran_int(size=100000)
        self.assertEqual(values.dtype, np.int64)
        self.assertEqual(np.min(values), minimum)
        self.assertEqual(np.max(values), maximum - 1)
        # The limits may exceed 32 bits and may change between calls.
        rng.set_integer_limits(2**40, 2**40 + 10)
        values = rng.ran_int(size=(10, 100))
        self.assertGreaterEqual(np.min(values), 2**40)
        self.assertLess(np.max(values), 2**40 + 10)

    def test_019_size_large(self):
        num = 10**6
        rng = gr.random(42)
        start = time.perf_counter()
        values = rng.gasdev(size=num)
        elapsed = time.perf_counter() - start
        self.assertEqual(values.shape, (num,))
        # A loose bound: this takes a few milliseconds, the Python loop far longer.
        self.assertLess(elapsed, 5.0)
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertAlmostEqual(float(np.mean(values)), 0.0, delta=0.01)
        self.assertAlmostEqual(float(np.std(values)), 1.0, delta=0.01)
        uniform = rng.ran1(size=num)
        self.assertGreaterEqual(np.min(uniform), 0)
        self.assertLess(np.max(uniform), 1)

    def test_020_size_reseed(self):
        rng = gr.random(43)
        first = rng.rayleigh_complex(size=(3, 5))
        rng.reseed(43)
        self.assertTrue(np.array_equal(rng.rayleigh_complex(size=(3, 5)), first))


if __name__ == '__main__':
    gr_unittest.run(test_random)
