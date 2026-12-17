#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


from gnuradio import gr, gr_unittest
import numpy
import time

TIMEOUT = 10.0


class ramp_source(gr.sync_block):
    """
    Produces 0, 1, 2, …; finishes after `limit` items, or runs until stopped if `limit` is None
    """

    def __init__(self, limit=None):
        gr.sync_block.__init__(self, "ramp source", in_sig=[], out_sig=[numpy.float32])
        self.limit = limit
        self.n_started = 0
        self.n_stopped = 0

    def start(self):
        self.n_started += 1
        return True

    def stop(self):
        self.n_stopped += 1
        return True

    def work(self, _, output_items):
        written = self.nitems_written(0)
        nout = len(output_items[0])
        if self.limit is not None:
            nout = min(nout, self.limit - written)
            if nout <= 0:
                return -1
        output_items[0][:nout] = numpy.arange(written, written + nout, dtype=numpy.float32)
        return nout


class counting_sink(gr.sync_block):
    """
    Counts the items it gets, and keeps the first `keep` of them
    """

    def __init__(self, keep=0):
        gr.sync_block.__init__(self, "counting sink", in_sig=[numpy.float32], out_sig=[])
        self.keep = keep
        self.count = 0
        self.data = []

    def work(self, input_items, _):
        nin = len(input_items[0])
        missing = self.keep - len(self.data)
        if missing > 0:
            self.data.extend(input_items[0][:missing].tolist())
        self.count += nin
        return nin


class recording_top_block(gr.top_block):
    """
    A top block subclass that keeps track of the calls made to it
    """

    def __init__(self):
        gr.top_block.__init__(self, "recording top block")
        self.calls = []

    def start(self, max_noutput_items=10000000):
        self.calls.append("start")
        gr.top_block.start(self, max_noutput_items)

    def stop(self):
        self.calls.append("stop")
        gr.top_block.stop(self)

    def wait(self):
        self.calls.append("wait")
        gr.top_block.wait(self)

    def lock(self):
        self.calls.append("lock")
        self._impl.lock()

    def unlock(self):
        self.calls.append("unlock")
        gr.top_block.unlock(self)


class body_error(Exception):
    pass


def wait_until(predicate, timeout=TIMEOUT):
    """
    Poll until predicate() is true; returns whether that happened before the timeout
    """
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


class test_top_block_context(gr_unittest.TestCase):
    def setUp(self):
        self.tb = gr.top_block()
        self.src = ramp_source()
        self.sink = counting_sink()
        self.tb.connect(self.src, self.sink)

    def tearDown(self):
        self.tb = None

    def assertStopped(self):
        """
        Check that nothing is running anymore
        """
        self.assertEqual(self.src.n_started, self.src.n_stopped)
        count = self.sink.count
        time.sleep(0.05)
        self.assertEqual(count, self.sink.count, "sink still got data after the flowgraph was stopped")
        # start() refuses to work on a flowgraph that is still running, or hasn't been waited for
        self.tb.start()
        self.tb.stop()
        self.tb.wait()

    def test_000_start_and_stop(self):
        self.assertEqual(self.src.n_started, 0)
        with self.tb:
            self.assertEqual(self.src.n_started, 1)
            self.assertEqual(self.src.n_stopped, 0)
            self.assertTrue(wait_until(lambda: self.sink.count > 0), "flowgraph not running within with block")
        self.assertEqual(self.src.n_started, 1)
        self.assertEqual(self.src.n_stopped, 1)
        self.assertGreater(self.sink.count, 0)
        self.assertStopped()

    def test_001_returns_self(self):
        with self.tb as entered:
            self.assertIs(entered, self.tb)
        self.assertStopped()

    def test_002_exception_in_body(self):
        error = body_error("something went wrong")
        with self.assertRaises(body_error) as caught:
            with self.tb:
                self.assertTrue(wait_until(lambda: self.sink.count > 0))
                raise error
        self.assertIs(caught.exception, error)
        self.assertEqual(self.src.n_started, 1)
        self.assertStopped()

    def test_003_exit_does_not_suppress(self):
        self.assertIs(self.tb.__enter__(), self.tb)
        self.assertFalse(self.tb.__exit__(body_error, body_error(), None))
        self.assertStopped()

    def test_004_wait_in_body(self):
        nitems = 20000
        tb = gr.top_block()
        src = ramp_source(limit=nitems)
        sink = counting_sink(keep=nitems)
        tb.connect(src, sink)
        with tb:
            tb.wait()
            # the flowgraph is done by itself, and all data has arrived, before the with block is left
            self.assertEqual(sink.count, nitems)
        self.assertEqual(sink.count, nitems)
        self.assertEqual(src.n_started, 1)
        self.assertEqual(src.n_stopped, 1)
        self.assertFloatTuplesAlmostEqual(sink.data, numpy.arange(nitems, dtype=numpy.float32))

    def test_005_reusable(self):
        for run in range(1, 4):
            with self.tb:
                self.assertEqual(self.src.n_started, run)
            self.assertEqual(self.src.n_stopped, run)
        self.assertStopped()

    def test_006_start_fails(self):
        body_entered = False
        self.tb.start()
        with self.assertRaises(RuntimeError):
            with self.tb:
                body_entered = True
        self.assertFalse(body_entered)
        # the failed with statement did not stop what was already running
        count = self.sink.count
        self.assertTrue(wait_until(lambda: self.sink.count > count))
        self.tb.stop()
        self.tb.wait()
        self.assertStopped()

    def test_007_existing_calls_unchanged(self):
        self.assertIsNone(self.tb.start())
        self.assertIsNone(self.tb.lock())
        self.assertIsNone(self.tb.unlock())
        self.assertIsNone(self.tb.stop())
        self.assertIsNone(self.tb.wait())
        tb = gr.top_block()
        src = ramp_source(limit=1000)
        sink = counting_sink()
        tb.connect(src, sink)
        self.assertIsNone(tb.run())
        self.assertEqual(sink.count, 1000)
        self.assertStopped()


class test_top_block_locked(gr_unittest.TestCase):
    def setUp(self):
        self.tb = gr.top_block()
        self.src = ramp_source()
        self.sink = counting_sink()
        self.other_sink = counting_sink()
        self.tb.connect(self.src, self.sink)

    def tearDown(self):
        self.tb = None

    def assertNotLocked(self, tb):
        """
        Check that all calls to lock() have been matched by a call to unlock()
        """
        with self.assertRaisesRegex(RuntimeError, "unpaired unlock"):
            tb.unlock()

    def assertLocked(self, tb):
        """
        Check that there is exactly one call to lock() that has not been matched by a call to unlock() yet
        """
        tb.unlock()
        self.assertNotLocked(tb)
        tb.lock()

    def test_000_lock_and_unlock(self):
        self.assertNotLocked(self.tb)
        with self.tb.locked():
            self.assertLocked(self.tb)
        self.assertNotLocked(self.tb)

    def test_001_returns_top_block(self):
        with self.tb.locked() as locked:
            self.assertIs(locked, self.tb)

    def test_002_exception_in_body(self):
        error = body_error("something went wrong")
        with self.assertRaises(body_error) as caught:
            with self.tb.locked():
                self.assertLocked(self.tb)
                raise error
        self.assertIs(caught.exception, error)
        self.assertNotLocked(self.tb)

    def test_003_nested(self):
        with self.tb.locked():
            with self.tb.locked():
                pass
            self.assertLocked(self.tb)
        self.assertNotLocked(self.tb)

    def test_004_reconfigure_running(self):
        with self.tb:
            self.assertTrue(wait_until(lambda: self.sink.count > 0), "flowgraph not running")
            with self.tb.locked():
                self.tb.disconnect(self.src, self.sink)
                self.tb.connect(self.src, self.other_sink)
            self.assertNotLocked(self.tb)
            self.assertTrue(wait_until(lambda: self.other_sink.count > 0), "flowgraph not running after unlocking")
            # the old sink is not part of the flowgraph anymore
            count = self.sink.count
            other_count = self.other_sink.count
            self.assertTrue(wait_until(lambda: self.other_sink.count > other_count))
            self.assertEqual(count, self.sink.count)
        self.assertEqual(self.src.n_started, self.src.n_stopped)

    def test_005_exception_while_running(self):
        with self.tb:
            self.assertTrue(wait_until(lambda: self.sink.count > 0), "flowgraph not running")
            with self.assertRaises(body_error):
                with self.tb.locked():
                    raise body_error()
            self.assertNotLocked(self.tb)
            # unlocking restarted the flowgraph
            count = self.sink.count
            self.assertTrue(wait_until(lambda: self.sink.count > count), "flowgraph not running after unlocking")
        self.assertEqual(self.src.n_started, self.src.n_stopped)


class test_top_block_subclass(gr_unittest.TestCase):
    def setUp(self):
        self.tb = recording_top_block()
        self.src = ramp_source()
        self.sink = counting_sink()
        self.other_sink = counting_sink()
        self.tb.connect(self.src, self.sink)

    def tearDown(self):
        self.tb = None

    def test_000_context(self):
        with self.tb as entered:
            self.assertIs(entered, self.tb)
            self.assertEqual(self.tb.calls, ["start"])
            self.assertTrue(wait_until(lambda: self.sink.count > 0), "flowgraph not running within with block")
        self.assertEqual(self.tb.calls, ["start", "stop", "wait"])
        self.assertEqual(self.src.n_started, 1)
        self.assertEqual(self.src.n_stopped, 1)

    def test_001_exception_in_body(self):
        with self.assertRaises(body_error):
            with self.tb:
                raise body_error()
        self.assertEqual(self.tb.calls, ["start", "stop", "wait"])
        self.assertEqual(self.src.n_started, self.src.n_stopped)

    def test_002_locked(self):
        with self.tb.locked():
            self.assertEqual(self.tb.calls, ["lock"])
        self.assertEqual(self.tb.calls, ["lock", "unlock"])

    def test_003_locked_exception_in_body(self):
        with self.assertRaises(body_error):
            with self.tb.locked():
                raise body_error()
        self.assertEqual(self.tb.calls, ["lock", "unlock"])

    def test_004_reconfigure_running(self):
        with self.tb:
            self.assertTrue(wait_until(lambda: self.sink.count > 0), "flowgraph not running")
            with self.tb.locked():
                self.tb.disconnect(self.src, self.sink)
                self.tb.connect(self.src, self.other_sink)
            self.assertTrue(wait_until(lambda: self.other_sink.count > 0), "flowgraph not running after unlocking")
        self.assertEqual(self.tb.calls, ["start", "lock", "unlock", "stop", "wait"])


class test_hier_block2_locked(gr_unittest.TestCase):
    def setUp(self):
        self.hier = gr.hier_block2("hier", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
        self.calls = []
        # hier_block2 forwards these from the underlying C++ object to each instance, so they can be replaced there
        self.impl_lock = self.hier.lock
        self.impl_unlock = self.hier.unlock
        self.hier.lock = self.lock
        self.hier.unlock = self.unlock

    def tearDown(self):
        self.hier = None

    def lock(self):
        self.calls.append("lock")
        self.impl_lock()

    def unlock(self):
        self.calls.append("unlock")
        self.impl_unlock()

    def test_000_lock_and_unlock(self):
        with self.hier.locked() as locked:
            self.assertIs(locked, self.hier)
            self.assertEqual(self.calls, ["lock"])
        self.assertEqual(self.calls, ["lock", "unlock"])

    def test_001_exception_in_body(self):
        error = body_error("something went wrong")
        with self.assertRaises(body_error) as caught:
            with self.hier.locked():
                raise error
        self.assertIs(caught.exception, error)
        self.assertEqual(self.calls, ["lock", "unlock"])

    def test_002_locks_top_block(self):
        tb = gr.top_block()
        tb.connect(self.hier)
        with self.hier.locked():
            # the top block the hier block is part of is locked: its lock count is exactly one
            tb.unlock()
            with self.assertRaisesRegex(RuntimeError, "unpaired unlock"):
                tb.unlock()
            tb.lock()
        with self.assertRaisesRegex(RuntimeError, "unpaired unlock"):
            tb.unlock()

    def test_003_forwarding_intact(self):
        hier = gr.hier_block2("hier", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
        tb = gr.top_block()
        # locked comes from the Python class, lock and unlock are still what they were
        self.assertIs(type(hier).locked, gr.hier_block2.locked)
        self.assertIs(type(tb).locked, gr.hier_block2.locked)
        self.assertNotIn("locked", vars(hier))
        self.assertNotIn("locked", vars(tb))
        self.assertIn("lock", vars(hier))
        self.assertIn("unlock", vars(hier))
        self.assertIn("lock", vars(tb))
        self.assertNotIn("unlock", vars(tb))
        self.assertIs(type(tb).unlock, gr.top_block.unlock)


if __name__ == "__main__":
    gr_unittest.run(test_top_block_context)
