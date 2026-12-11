#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import _thread
import signal
import threading
import time

import numpy

from gnuradio import gr, gr_unittest

# Upper bound for anything that is expected to happen "right away". It is
# only reached when something hangs, so it is generous on purpose.
LONG = 30.0


class py_source(gr.sync_block):
    """Produce zeros: `nitems` of them, or without end if `nitems` is None."""

    def __init__(self, nitems=None):
        gr.sync_block.__init__(self, name="py_source", in_sig=None, out_sig=[numpy.float32])
        self.nitems = nitems
        self.produced = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = len(out)
        if self.nitems is None:
            # Endless, but no need to keep a core busy
            time.sleep(0.001)
        else:
            n = min(n, self.nitems - self.produced)
            if n == 0:
                return -1
        out[:n] = 0
        self.produced += n
        return n


class py_sink(gr.sync_block):
    """Count the items that arrive."""

    def __init__(self):
        gr.sync_block.__init__(self, name="py_sink", in_sig=[numpy.float32], out_sig=None)
        self.consumed = 0

    def work(self, input_items, output_items):
        n = len(input_items[0])
        self.consumed += n
        return n


class my_top_block(gr.top_block):
    """The way most applications use gr.top_block: as a base class."""

    def __init__(self, nitems=None):
        gr.top_block.__init__(self, "my_top_block")
        self.src = py_source(nitems)
        self.snk = py_sink()
        self.connect(self.src, self.snk)


def waiter_threads():
    return [t for t in threading.enumerate() if type(t).__name__ == "_top_block_waiter"]


class test_top_block_wait(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()
        self.src = None
        self.snk = None
        self.started = False

    def tearDown(self):
        if self.started:
            self.tb.stop()
            self.tb.wait()
        self.wait_for_no_waiter_threads()
        self.tb = None
        self.src = None
        self.snk = None

    def make(self, nitems=None):
        # The blocks are kept as members: the flowgraph does not keep the
        # Python objects alive.
        self.src = py_source(nitems)
        self.snk = py_sink()
        self.tb.connect(self.src, self.snk)

    def start(self):
        self.tb.start()
        self.started = True

    def wait_for_no_waiter_threads(self):
        deadline = time.monotonic() + LONG
        while waiter_threads() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(waiter_threads(), [])

    def wait_for_progress(self):
        before = self.snk.consumed
        deadline = time.monotonic() + LONG
        while self.snk.consumed == before and time.monotonic() < deadline:
            time.sleep(0.01)
        return self.snk.consumed > before

    def test_001_wait_without_timeout(self):
        self.make(10000)
        self.start()
        self.assertIsNone(self.tb.wait())
        self.assertEqual(self.snk.consumed, 10000)
        # Waiting once more for a finished flowgraph returns right away
        self.assertIsNone(self.tb.wait())

    def test_002_wait_never_started(self):
        self.make(10000)
        self.assertIsNone(self.tb.wait())
        self.assertTrue(self.tb.wait(timeout=LONG))
        self.assertEqual(self.snk.consumed, 0)

    def test_003_wait_timeout_finite(self):
        self.make(10000)
        self.start()
        self.assertIs(self.tb.wait(timeout=LONG), True)
        self.assertEqual(self.snk.consumed, 10000)
        self.assertIs(self.tb.wait(LONG), True)

    def test_004_wait_timeout_endless(self):
        self.make()
        self.start()
        begin = time.monotonic()
        self.assertIs(self.tb.wait(timeout=0.2), False)
        elapsed = time.monotonic() - begin
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertLess(elapsed, 10.0)
        # It was left running ...
        self.assertTrue(self.wait_for_progress())
        # ... and is ended in the usual way
        self.tb.stop()
        self.assertIsNone(self.tb.wait())
        self.assertIs(self.tb.wait(timeout=LONG), True)

    def test_005_short_timeout(self):
        # A timeout below the 0.1 s poll interval is not rounded up to it.
        # Take the best of a few to be independent of the machine's load.
        self.make()
        self.start()
        elapsed = []
        for _ in range(5):
            begin = time.monotonic()
            self.assertIs(self.tb.wait(timeout=0.01), False)
            elapsed.append(time.monotonic() - begin)
        self.assertGreaterEqual(min(elapsed), 0.01)
        self.assertLess(min(elapsed), 0.09)

    def test_006_poll(self):
        self.make()
        self.start()
        for timeout in (0, 0.0):
            begin = time.monotonic()
            self.assertIs(self.tb.wait(timeout=timeout), False)
            self.assertLess(time.monotonic() - begin, 5.0)
        self.tb.stop()
        deadline = time.monotonic() + LONG
        while not self.tb.wait(timeout=0) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIs(self.tb.wait(timeout=0), True)

    def test_007_polling_does_not_add_threads(self):
        self.make()
        self.assertEqual(waiter_threads(), [])
        self.start()
        self.assertIs(self.tb.wait(timeout=0.01), False)
        self.assertEqual(len(waiter_threads()), 1)
        nthreads = threading.active_count()
        for _ in range(50):
            self.assertIs(self.tb.wait(timeout=0.001), False)
        self.assertEqual(len(waiter_threads()), 1)
        self.assertEqual(threading.active_count(), nthreads)
        # A wait without timeout uses the same thread, which then ends
        self.tb.stop()
        self.assertIsNone(self.tb.wait())
        self.wait_for_no_waiter_threads()

    def test_008_run_timeout_endless(self):
        self.make()
        begin = time.monotonic()
        self.assertIs(self.tb.run(timeout=0.2), False)
        elapsed = time.monotonic() - begin
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertLess(elapsed, 10.0)
        self.assertGreater(self.snk.consumed, 0)
        # The flowgraph is stopped: nothing moves, and it has finished
        consumed = self.snk.consumed
        self.assertIs(self.tb.wait(timeout=0.1), True)
        self.assertEqual(self.snk.consumed, consumed)
        self.wait_for_no_waiter_threads()

    def test_009_run_timeout_finite(self):
        self.make(10000)
        self.assertIs(self.tb.run(timeout=LONG), True)
        self.assertEqual(self.snk.consumed, 10000)

    def test_010_run_without_timeout(self):
        self.make(10000)
        self.assertIsNone(self.tb.run())
        self.assertEqual(self.snk.consumed, 10000)
        # The first positional argument still is max_noutput_items
        self.src.produced = 0
        self.assertIsNone(self.tb.run(1000))
        self.assertEqual(self.tb.max_noutput_items(), 1000)
        self.assertEqual(self.snk.consumed, 20000)
        self.src.produced = 0
        self.assertIs(self.tb.run(500, 30.0), True)
        self.assertEqual(self.tb.max_noutput_items(), 500)
        self.assertEqual(self.snk.consumed, 30000)

    def test_011_invalid_timeout(self):
        self.make(10000)
        for timeout in (-1, -0.001, float("nan"), float("-inf")):
            with self.assertRaises(ValueError):
                self.tb.wait(timeout=timeout)
            with self.assertRaises(ValueError):
                self.tb.run(timeout=timeout)
        for timeout in ("1", [1.0], 1j, True):
            with self.assertRaises(TypeError):
                self.tb.wait(timeout=timeout)
            with self.assertRaises(TypeError):
                self.tb.run(timeout=timeout)
        # Nothing was started by any of these
        self.assertEqual(self.src.produced, 0)
        self.assertEqual(waiter_threads(), [])
        # Integers and numpy numbers are fine
        self.assertIs(self.tb.run(timeout=30), True)
        self.assertIs(self.tb.wait(timeout=numpy.float32(30)), True)
        self.assertEqual(self.snk.consumed, 10000)

    def test_012_restart(self):
        self.make(10000)
        self.start()
        self.assertIs(self.tb.wait(timeout=LONG), True)
        self.assertEqual(self.snk.consumed, 10000)
        # Once finished, it can be started and waited for again
        self.src.produced = 0
        self.tb.start()
        self.assertIs(self.tb.wait(timeout=LONG), True)
        self.assertEqual(self.snk.consumed, 20000)
        self.src.produced = 0
        self.tb.start()
        self.assertIsNone(self.tb.wait())
        self.assertEqual(self.snk.consumed, 30000)

    def test_013_restart_after_timed_out_wait(self):
        # stop() and start() with a waiter thread still around
        self.make()
        self.start()
        for _ in range(3):
            self.assertIs(self.tb.wait(timeout=0.01), False)
            self.tb.stop()
            self.tb.start()
            self.assertTrue(self.wait_for_progress())
            self.assertLessEqual(len(waiter_threads()), 1)
        self.assertIs(self.tb.wait(timeout=0.01), False)
        self.assertEqual(len(waiter_threads()), 1)

    def test_014_subclass(self):
        tb = my_top_block(10000)
        self.assertIs(tb.run(timeout=LONG), True)
        self.assertEqual(tb.snk.consumed, 10000)

        tb = my_top_block()
        tb.start()
        try:
            self.assertIs(tb.wait(timeout=0.05), False)
            self.assertIs(tb.wait(0), False)
        finally:
            tb.stop()
        self.assertIsNone(tb.wait())
        self.assertIs(tb.wait(timeout=LONG), True)

    def test_015_keyboard_interrupt(self):
        # Make sure ^C raises KeyboardInterrupt, however the test was started
        old_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, old_handler)
        self.make()
        self.start()

        # Not handled: passed on, and the flowgraph keeps running
        self.tb.handle_sigint = False
        timer = threading.Timer(0.1, _thread.interrupt_main)
        timer.start()
        with self.assertRaises(KeyboardInterrupt):
            self.tb.wait(timeout=LONG)
        timer.join()
        self.assertTrue(self.wait_for_progress())

        # Handled: the flowgraph is stopped and has finished on return
        self.tb.handle_sigint = True
        timer = threading.Timer(0.1, _thread.interrupt_main)
        timer.start()
        begin = time.monotonic()
        self.assertIs(self.tb.wait(timeout=LONG), True)
        self.assertLess(time.monotonic() - begin, LONG / 2)
        timer.join()
        consumed = self.snk.consumed
        self.assertIs(self.tb.wait(timeout=0.1), True)
        self.assertEqual(self.snk.consumed, consumed)


if __name__ == '__main__':
    gr_unittest.run(test_top_block_wait)
