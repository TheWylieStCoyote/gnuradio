#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import faulthandler
import gc
import threading
import time
import traceback
import weakref

import numpy

from gnuradio import gr, gr_unittest

# A test that deadlocks must fail, not hang the suite: the process dumps
# the stacks of all threads and exits when one test takes this long.
TEST_TIMEOUT = 60.0


class source(gr.sync_block):
    """Produce `total` items (endless if None); optionally fail in the nth call of work."""

    def __init__(self, total=None, fail_in_call=None):
        gr.sync_block.__init__(self, "source", None, [numpy.float32])
        self.total = total
        self.fail_in_call = fail_in_call
        self.reset()

    def reset(self):
        self.produced = 0
        self.calls = 0

    def work(self, input_items, output_items):
        self.calls += 1
        if self.calls == self.fail_in_call:
            raise OSError("source failed")
        n = len(output_items[0])
        if self.total is not None:
            n = min(n, self.total - self.produced)
            if n == 0:
                return -1
        output_items[0][:n] = 1.0
        self.produced += n
        return n


class passthrough(gr.sync_block):
    """Copy input to output; raise `error` once `fail_after` items were seen."""

    def __init__(self, fail_after=None, error=None, name="passthrough"):
        gr.sync_block.__init__(self, name, [numpy.float32], [numpy.float32])
        self.fail_after = fail_after
        self.error = error or ValueError("unexpected sample")
        self.seen = 0
        self.armed_in_work = None
        self.before_raise = None

    def work(self, input_items, output_items):
        self.armed_in_work = self._block_error_sink is not None
        n = len(output_items[0])
        output_items[0][:] = input_items[0]
        self.seen += n
        if self.fail_after is not None and self.seen >= self.fail_after:
            if self.before_raise is not None:
                self.before_raise()
            raise self.error
        return n


class general_passthrough(gr.basic_block):
    """A general block that fails in its first general_work."""

    def __init__(self):
        gr.basic_block.__init__(self, "general_passthrough", [numpy.float32], [numpy.float32])

    def general_work(self, input_items, output_items):
        raise LookupError("general_work failed")


class sink(gr.sync_block):
    """Count items; optionally fail in the nth call of work."""

    def __init__(self, fail_in_call=None):
        gr.sync_block.__init__(self, "sink", [numpy.float32], None)
        self.fail_in_call = fail_in_call
        self.seen = 0
        self.calls = 0

    def work(self, input_items, output_items):
        self.calls += 1
        if self.calls == self.fail_in_call:
            raise RuntimeError("sink failed")
        self.seen += len(input_items[0])
        return len(input_items[0])


class hier_passthrough(gr.hier_block2):
    """A Python hier block around any block with one float input and output."""

    def __init__(self, inner):
        gr.hier_block2.__init__(self, "hier_passthrough",
                                gr.io_signature(1, 1, gr.sizeof_float),
                                gr.io_signature(1, 1, gr.sizeof_float))
        self.inner = inner
        self.connect(self, inner, self)


class test_raise_block_errors(gr_unittest.TestCase):

    def setUp(self):
        faulthandler.dump_traceback_later(TEST_TIMEOUT, exit=True)

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()

    def make(self, blk=None, src=None, snk=None, **kwargs):
        """A top block src -> blk -> snk, raise_block_errors=True unless told otherwise."""
        kwargs.setdefault("raise_block_errors", True)
        self.tb = gr.top_block(**kwargs)
        self.src = src or source()
        self.blk = blk or passthrough(fail_after=10000)
        self.snk = snk or sink()
        self.tb.connect(self.src, self.blk, self.snk)
        return self.tb

    def run_and_extract_tb(self, tb, expected):
        """Run, and return the traceback of the exception. (assertRaises drops the traceback.)"""
        try:
            tb.run()
        except expected as exc:
            return traceback.extract_tb(exc.__traceback__)
        self.fail("run() did not raise")

    def test_001_run_raises_original_exception(self):
        error = ValueError("unexpected sample")
        tb = self.make(passthrough(fail_after=10000, error=error))
        with self.assertRaises(ValueError) as caught:
            tb.run()
        self.assertIs(caught.exception, error)
        self.assertEqual(str(caught.exception), "unexpected sample")
        self.assertTrue(self.blk.armed_in_work)

    def test_002_traceback_shows_work(self):
        frames = self.run_and_extract_tb(self.make(), ValueError)
        self.assertEqual(frames[-1].name, "work")
        self.assertEqual(frames[-1].line, "raise self.error")
        self.assertIn("run", [frame.name for frame in frames])

    def test_003_exception_names_block(self):
        tb = self.make(passthrough(fail_after=1, name="culprit"))
        with self.assertRaises(ValueError) as caught:
            tb.run()
        self.assertIs(caught.exception.block, self.blk)
        self.assertEqual(caught.exception.other_block_errors, [])
        if hasattr(BaseException, "add_note"):
            self.assertEqual(
                caught.exception.__notes__,
                [f"raised in work() of block 'culprit' (id {self.blk.unique_id()})"])

    def test_004_endless_source_is_stopped(self):
        tb = self.make()
        started = time.monotonic()
        with self.assertRaises(ValueError):
            tb.run()
        self.assertLess(time.monotonic() - started, 10.0)
        # the whole flowgraph was stopped, not only the failed block
        calls = self.src.calls
        time.sleep(0.2)
        self.assertEqual(self.src.calls, calls)

    def test_005_start_then_wait(self):
        tb = self.make()
        tb.start()
        with self.assertRaises(ValueError):
            tb.wait()
        # raising forgets the exception
        tb.wait()

    def test_006_start_stop_without_wait(self):
        failed = threading.Event()
        tb = self.make()
        self.blk.before_raise = failed.set
        tb.start()
        self.assertTrue(failed.wait(TEST_TIMEOUT / 2))
        tb.stop()  # does not raise
        with self.assertRaises(ValueError):
            tb.wait()
        tb.wait()

    def test_007_error_in_source(self):
        tb = self.make(blk=passthrough(), src=source(fail_in_call=3))
        with self.assertRaises(OSError) as caught:
            tb.run()
        self.assertIs(caught.exception.block, self.src)

    def test_008_error_in_sink(self):
        tb = self.make(blk=passthrough(), snk=sink(fail_in_call=3))
        with self.assertRaises(RuntimeError) as caught:
            tb.run()
        self.assertIs(caught.exception.block, self.snk)

    def test_009_error_in_general_work(self):
        frames = self.run_and_extract_tb(self.make(general_passthrough()), LookupError)
        self.assertEqual(frames[-1].name, "general_work")

    def test_010_error_in_nested_hier_block(self):
        bad = passthrough(fail_after=10000)
        inner = hier_passthrough(bad)
        outer = hier_passthrough(inner)
        tb = self.make(outer)
        with self.assertRaises(ValueError) as caught:
            tb.run()
        self.assertIs(caught.exception.block, bad)

    def test_011_block_connected_while_locked(self):
        tb = self.make(passthrough())
        bad = passthrough(fail_after=1)
        snk = sink()
        tb.start()
        tb.lock()
        tb.connect(self.src, bad, snk)
        tb.unlock()
        with self.assertRaises(ValueError) as caught:
            tb.wait()
        self.assertIs(caught.exception.block, bad)

    def test_012_run_again_after_error(self):
        tb = self.make(src=source(total=50000))
        with self.assertRaises(ValueError):
            tb.run()
        # the same failure again: a new run, the same result
        self.src.reset()
        self.blk.seen = 0
        with self.assertRaises(ValueError) as caught:
            tb.run()
        self.assertEqual(caught.exception.other_block_errors, [])
        # and without the failure the flowgraph runs to its end
        self.src.reset()
        self.blk.fail_after = None
        seen = self.snk.seen
        tb.run()
        self.assertEqual(self.snk.seen - seen, 50000)

    def test_013_no_error(self):
        tb = self.make(blk=passthrough(), src=source(total=50000))
        tb.run()
        self.assertEqual(self.snk.seen, 50000)
        self.assertTrue(self.blk.armed_in_work)
        self.assertIsNone(self.blk._block_error_sink)

    def test_014_two_failing_blocks(self):
        # Both blocks are inside work() before either raises, so that both
        # exceptions are raised before the flowgraph can be stopped.
        entered = [threading.Event(), threading.Event()]
        blks = [passthrough(fail_after=1, error=KeyError("first")),
                passthrough(fail_after=1, error=IndexError("second"))]
        snks = [sink(), sink()]
        src = source()
        tb = gr.top_block(raise_block_errors=True)
        for n in (0, 1):
            def meet(mine=entered[n], other=entered[1 - n]):
                mine.set()
                other.wait(TEST_TIMEOUT / 2)
            blks[n].before_raise = meet
            tb.connect(src, blks[n], snks[n])
        with self.assertRaises((KeyError, IndexError)) as caught:
            tb.run()
        errors = [caught.exception] + caught.exception.other_block_errors
        self.assertCountEqual(errors, [blk.error for blk in blks])
        self.assertCountEqual([error.block for error in errors], blks)

    def test_015_option_off_is_default_behaviour(self):
        # The failing block is the sink and the source is short, so that the
        # flowgraph ends although a block's thread died. An ERROR line from
        # the scheduler thread is expected in the output of this test.
        tb = self.make(blk=passthrough(), src=source(total=1000), snk=sink(fail_in_call=1),
                       raise_block_errors=False)
        tb.run()
        self.assertEqual(self.snk.calls, 1)
        self.assertIs(self.blk.armed_in_work, False)

    def test_016_block_reused_without_option(self):
        tb = self.make(blk=passthrough(), src=source(total=1000), snk=sink(fail_in_call=1))
        with self.assertRaises(RuntimeError):
            tb.run()
        tb.disconnect_all()
        self.assertIsNone(self.snk._block_error_sink)
        # as in test_015: an ERROR line is expected, and no exception
        self.src.reset()
        self.snk.calls = 0
        other = gr.top_block()
        other.connect(self.src, self.blk, self.snk)
        other.run()
        self.assertEqual(self.snk.calls, 1)
        self.assertIs(self.blk.armed_in_work, False)

    def test_017_constructor_arguments(self):
        self.assertIs(gr.top_block()._raise_block_errors, False)
        self.assertIs(gr.top_block("name", True)._raise_block_errors, False)
        self.assertIs(gr.top_block("name", True, True)._raise_block_errors, True)
        self.assertIs(gr.top_block("name", raise_block_errors=True)._raise_block_errors, True)
        tb = gr.top_block(name="name", catch_exceptions=False, raise_block_errors=True)
        self.assertIs(tb._raise_block_errors, True)
        self.assertEqual(tb.name(), "name")

    def test_018_only_weak_references(self):
        tb = self.make(blk=passthrough(), src=source(total=1000))
        tb.run()
        self.assertEqual(len(tb._python_gateway_blocks()), 3)
        # the top block does not keep a block alive
        blk_ref = weakref.ref(self.blk)
        tb.disconnect_all()
        del self.blk
        gc.collect()
        self.assertIsNone(blk_ref())
        self.assertCountEqual(tb._python_gateway_blocks(), [self.src, self.snk])
        # and a block that was left armed does not keep the top block alive
        tb_ref = weakref.ref(tb)
        tb._arm_python_blocks()
        del tb, self.tb
        gc.collect()
        self.assertIsNone(tb_ref())
        self.assertFalse(self.src._hand_over_work_error(ValueError()))

    def test_019_no_new_public_names(self):
        for name in ("weakref", "traceback", "gateway_block"):
            self.assertFalse(hasattr(gr, name), name)
        for name in dir(gr.top_block) + dir(gr.hier_block2):
            self.assertFalse("block_error" in name and not name.startswith("_"), name)


if __name__ == '__main__':
    gr_unittest.run(test_raise_block_errors)
