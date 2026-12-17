#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import time

from gnuradio import gr, gr_unittest


class fake_clock(object):
    """A tick counter that only moves when told to."""

    def __init__(self, ticks=1000):
        self.ticks = ticks

    def __call__(self):
        return self.ticks

    def advance(self, ticks):
        self.ticks += ticks


class test_timer(gr_unittest.TestCase):

    def setUp(self):
        # 1000 ticks per second: one tick is a millisecond
        self.clock = fake_clock()
        self.t = gr.timer(now=self.clock, tps=1000)

    def test_001_initial_state(self):
        self.assertEqual(self.t.elapsed, 0.0)
        self.assertEqual(self.t.total, 0.0)
        self.assertEqual(self.t.count, 0)
        self.assertFalse(self.t.running)

    def test_002_with_block(self):
        with self.t as t:
            self.assertIs(t, self.t)
            self.assertTrue(t.running)
            self.clock.advance(250)
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.elapsed, 0.25)
        self.assertEqual(self.t.count, 1)

    def test_003_elapsed_live_then_fixed(self):
        with self.t:
            self.assertEqual(self.t.elapsed, 0.0)
            self.clock.advance(100)
            self.assertEqual(self.t.elapsed, 0.1)
            self.clock.advance(400)
            self.assertEqual(self.t.elapsed, 0.5)
        self.clock.advance(5000)
        self.assertEqual(self.t.elapsed, 0.5)

    def test_004_exception_stops_and_propagates(self):
        with self.assertRaises(ValueError):
            with self.t:
                self.clock.advance(30)
                raise ValueError("body failed")
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.elapsed, 0.03)
        self.assertEqual(self.t.count, 1)

    def test_005_reuse_total_count(self):
        with self.t:
            self.clock.advance(100)
        self.clock.advance(7000)    # time between measurements is not counted
        with self.t:
            self.assertEqual(self.t.elapsed, 0.0)
            self.assertEqual(self.t.total, 0.1)
            self.assertEqual(self.t.count, 1)
            self.clock.advance(300)
        self.assertEqual(self.t.elapsed, 0.3)
        self.assertEqual(self.t.total, 0.4)
        self.assertEqual(self.t.count, 2)

    def test_006_start_stop(self):
        self.assertIs(self.t.start(), self.t)
        self.assertTrue(self.t.running)
        self.clock.advance(1500)
        self.assertEqual(self.t.stop(), 1.5)
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.elapsed, 1.5)
        self.assertEqual(self.t.count, 1)

    def test_007_stop_without_start(self):
        with self.assertRaises(RuntimeError):
            self.t.stop()
        with self.t:
            pass
        with self.assertRaises(RuntimeError):
            self.t.stop()
        self.assertEqual(self.t.count, 1)
        self.assertFalse(self.t.running)

    def test_008_decorator(self):
        @self.t
        def add(a, b=0):
            """Add two numbers."""
            self.clock.advance(20)
            return a + b

        self.assertEqual(add.__name__, "add")
        self.assertEqual(add.__doc__, "Add two numbers.")
        self.assertEqual(self.t.count, 0)
        self.assertEqual(add(1, b=2), 3)
        self.assertEqual(add(4), 4)
        self.assertEqual(self.t.count, 2)
        self.assertEqual(self.t.elapsed, 0.02)
        self.assertEqual(self.t.total, 0.04)
        self.assertFalse(self.t.running)

    def test_009_decorator_exception(self):
        @self.t
        def fail():
            self.clock.advance(10)
            raise KeyError("nope")

        with self.assertRaises(KeyError):
            fail()
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.count, 1)
        self.assertEqual(self.t.total, 0.01)

    def test_010_nested_with(self):
        # only the outermost entry is a measurement
        with self.t:
            self.clock.advance(100)
            with self.t:
                self.assertEqual(self.t.elapsed, 0.1)   # not restarted
                self.clock.advance(100)
            self.assertTrue(self.t.running)
            self.assertEqual(self.t.count, 0)
            self.clock.advance(100)
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.count, 1)
        self.assertEqual(self.t.elapsed, 0.3)
        self.assertEqual(self.t.total, 0.3)

    def test_011_recursive_decorator(self):
        @self.t
        def factorial(n):
            self.clock.advance(10)
            return 1 if n <= 1 else n * factorial(n - 1)

        self.assertEqual(factorial(5), 120)
        self.assertEqual(self.t.count, 1)
        self.assertEqual(self.t.elapsed, 0.05)
        self.assertEqual(self.t.total, 0.05)
        self.assertEqual(factorial(3), 6)
        self.assertEqual(self.t.count, 2)
        self.assertEqual(self.t.total, 0.08)

    def test_012_nested_exception_unwinds(self):
        with self.assertRaises(ValueError):
            with self.t:
                with self.t:
                    self.clock.advance(40)
                    raise ValueError
        self.assertFalse(self.t.running)
        self.assertEqual(self.t.count, 1)
        self.assertEqual(self.t.elapsed, 0.04)

    def test_013_repr(self):
        self.assertEqual(repr(self.t),
                         "<gr.timer elapsed=0 s, count=0, total=0 s>")
        with self.t:
            self.clock.advance(123)
            self.assertEqual(repr(self.t), "<gr.timer elapsed=0.123 s, running>")
        with self.t:
            self.clock.advance(377)
        self.assertEqual(repr(self.t),
                         "<gr.timer elapsed=0.377 s, count=2, total=0.5 s>")
        self.assertNotIn("\n", repr(gr.timer()))

    def test_014_repr_cannot_raise(self):
        def broken():
            raise OSError("no clock")

        t = gr.timer(now=fake_clock(), tps=1000).start()
        t._now = broken
        self.assertEqual(repr(t), "<gr.timer>")
        self.assertEqual(repr(gr.timer(now=fake_clock(), tps=0)), "<gr.timer>")

    def test_015_types(self):
        for t in (self.t, gr.timer()):
            for _ in range(2):
                self.assertIsInstance(t.elapsed, float)
                self.assertIsInstance(t.total, float)
                self.assertIsInstance(t.count, int)
                self.assertIsInstance(t.running, bool)
                with t:
                    self.assertIsInstance(t.elapsed, float)
                    self.assertIsInstance(t.running, bool)
            self.assertIsInstance(t.start().stop(), float)

    def test_016_integer_ticks(self):
        # ticks are summed as integers: no rounding error builds up
        t = gr.timer(now=self.clock, tps=10)
        for _ in range(10):
            with t:
                self.clock.advance(1)
        self.assertEqual(t.elapsed, 0.1)
        self.assertEqual(t.total, 1.0)

    def test_017_real_clock(self):
        slept = 0.05
        tps = gr.high_res_timer_tps()
        before = gr.high_res_timer_now()
        with gr.timer() as t:
            time.sleep(slept)
            live = t.elapsed
        after = gr.high_res_timer_now()

        # same clock and units as gr.high_res_timer_now(): the measurement
        # lies inside the interval taken around it. Only lower bounds and
        # that enclosing interval are used, so a loaded machine cannot fail.
        self.assertGreaterEqual(t.elapsed, slept - 0.005)
        self.assertLessEqual(t.elapsed, (after - before) / tps)
        self.assertGreaterEqual(live, slept - 0.005)
        self.assertLessEqual(live, t.elapsed)
        self.assertEqual(t.total, t.elapsed)
        self.assertEqual(t.count, 1)

    def test_018_independent_instances(self):
        other = gr.timer(now=self.clock, tps=1000)
        with self.t:
            self.clock.advance(10)
            with other:
                self.clock.advance(5)
        self.assertEqual(self.t.elapsed, 0.015)
        self.assertEqual(other.elapsed, 0.005)
        self.assertEqual((self.t.count, other.count), (1, 1))


if __name__ == '__main__':
    gr_unittest.run(test_timer)
