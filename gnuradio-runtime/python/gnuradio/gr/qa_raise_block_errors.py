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
import warnings
import weakref

import numpy
import pmt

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


class callbacks(gr.basic_block):
    """A general block that copies; the callbacks named in `fail` raise."""

    def __init__(self, fail=()):
        gr.basic_block.__init__(self, "callbacks", [numpy.float32], [numpy.float32])
        self.fail = set(fail)
        self.started = 0
        self.stopped = 0
        self.work_calls = 0
        self.in_work = threading.Event()

    def forecast(self, noutput_items, ninputs):
        if "forecast" in self.fail:
            raise ArithmeticError("forecast failed")
        return [noutput_items] * ninputs

    def general_work(self, input_items, output_items):
        self.work_calls += 1
        self.in_work.set()
        if "work" in self.fail:
            raise ValueError("work failed")
        n = min(len(input_items[0]), len(output_items[0]))
        output_items[0][:n] = input_items[0][:n]
        self.consume_each(n)
        return n

    def start(self):
        self.started += 1
        if "start" in self.fail:
            raise ConnectionError("start failed")
        return True

    def stop(self):
        self.stopped += 1
        if "stop" in self.fail:
            raise TimeoutError("stop failed")
        return True


class sync_with_forecast(passthrough):
    """A sync block with its own forecast, which fails."""

    def forecast(self, noutput_items, ninputs):
        raise ArithmeticError("forecast failed")


PORT = pmt.intern("in")


def post(block, msg=pmt.PMT_T):
    block.to_basic_block()._post(PORT, msg)


class messages(gr.basic_block):
    """A block with message ports only; its handler fails if `fail`."""

    def __init__(self, fail=False):
        gr.basic_block.__init__(self, "messages", None, None)
        self.fail = fail
        self.handled = 0
        self.message_port_register_in(PORT)
        self.message_port_register_out(pmt.intern("out"))
        self.set_msg_handler(PORT, self.handle)

    def handle(self, msg):
        self.handled += 1
        if self.fail:
            raise PermissionError("handler failed")


class message_sink(sink):
    """A stream sink with a message handler that fails."""

    def __init__(self, handler_at_start=False):
        sink.__init__(self)
        self.handled = 0
        self.caught = None
        self.message_port_register_in(PORT)
        if not handler_at_start:
            self.set_msg_handler(PORT, self.handle)
        self.handler_at_start = handler_at_start

    def start(self):
        if self.handler_at_start:
            self.set_msg_handler(PORT, self.handle)
        return True

    def handle(self, msg):
        self.handled += 1
        raise PermissionError("handler failed")


class calls_own_handler(message_sink):
    """Calls its failing handler from work, and deals with the exception itself."""

    def work(self, input_items, output_items):
        try:
            self.handle(pmt.PMT_NIL)
        except PermissionError as exc:
            self.caught = exc
        return -1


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
        self.assertFalse(self.src._hand_over_block_error(ValueError(), "work"))

    def test_019_no_new_public_names(self):
        for name in ("weakref", "traceback", "gateway_block"):
            self.assertFalse(hasattr(gr, name), name)
        for name in dir(gr.top_block) + dir(gr.hier_block2):
            self.assertFalse("block_error" in name and not name.startswith("_"), name)

    def assertNote(self, exc, what, block):
        self.assertIs(exc.block, block)
        if hasattr(BaseException, "add_note"):
            self.assertEqual(
                exc.__notes__, [f"raised in {what}() of block '{block.name()}' (id {block.unique_id()})"])

    def assertNotGuarded(self, *blocks):
        for block in blocks:
            self.assertIsNone(block._block_error_sink)
            self.assertEqual([name for name in vars(block) if name in ("start", "stop", "handle")], [])

    def test_020_error_in_forecast(self):
        tb = self.make(callbacks(fail=["forecast"]))
        try:
            tb.run()
        except ArithmeticError as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            self.assertEqual(frames[-1].name, "forecast")
            self.assertNote(exc, "forecast", self.blk)
            self.assertEqual(exc.other_block_errors, [])
        else:
            self.fail("run() did not raise")
        # general_work is not called after a forecast that failed
        self.assertEqual(self.blk.work_calls, 0)
        self.assertEqual(self.blk.stopped, 1)

    def test_021_error_in_forecast_of_sync_block(self):
        tb = self.make(sync_with_forecast())
        with self.assertRaises(ArithmeticError) as caught:
            tb.run()
        self.assertNote(caught.exception, "forecast", self.blk)
        self.assertEqual(self.blk.seen, 0)

    def test_022_error_in_handler_of_message_only_block(self):
        tb = gr.top_block(raise_block_errors=True)
        first, second = messages(), messages(fail=True)
        tb.msg_connect(first, "out", second, "in")
        tb.start()
        post(second)
        post(second)
        # no stop(): the error ends a flowgraph that would run forever
        try:
            tb.wait()
        except PermissionError as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            self.assertEqual(frames[-1].name, "handle")
            self.assertNote(exc, "message handler handle", second)
            self.assertEqual(exc.other_block_errors, [])
        else:
            self.fail("wait() did not raise")
        # a block that failed takes no more messages
        self.assertEqual(second.handled, 1)
        self.assertNotGuarded(first, second)

    def test_023_error_in_handler_of_stream_block(self):
        tb = self.make(blk=passthrough(), snk=message_sink())
        post(self.snk)
        with self.assertRaises(PermissionError) as caught:
            tb.run()
        self.assertNote(caught.exception, "message handler handle", self.snk)
        self.assertEqual(self.snk.handled, 1)

    def test_024_handler_set_in_start(self):
        tb = self.make(blk=passthrough(), snk=message_sink(handler_at_start=True))
        tb.start()
        post(self.snk)
        with self.assertRaises(PermissionError):
            tb.wait()
        self.assertNotGuarded(self.snk)

    def test_025_start_raises_error_in_start(self):
        tb = self.make(callbacks(fail=["start"]), src=source(total=50000))
        try:
            tb.start()
        except ConnectionError as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            self.assertEqual(frames[-1].name, "start")
            self.assertNote(exc, "start", self.blk)
        else:
            self.fail("start() did not raise")
        # The flowgraph was stopped, and has ended. The scheduler calls stop() of a block even when its start()
        # failed; its general_work is not called.
        self.assertEqual((self.blk.started, self.blk.stopped, self.blk.work_calls), (1, 1, 0))
        self.assertNotGuarded(self.src, self.blk, self.snk)
        tb.wait()
        with self.assertRaises(ConnectionError):
            tb.run()
        # without the failure the same flowgraph runs to its end
        self.blk.fail.clear()
        self.src.reset()
        self.snk.seen = 0
        tb.run()
        self.assertEqual(self.snk.seen, 50000)
        self.assertEqual((self.blk.started, self.blk.stopped), (3, 3))

    def test_026_error_in_start_after_unlock(self):
        tb = self.make(passthrough())
        bad = callbacks(fail=["start"])
        snk = sink()
        tb.start()
        tb.lock()
        tb.connect(self.src, bad, snk)
        tb.unlock()  # does not raise
        with self.assertRaises(ConnectionError) as caught:
            tb.wait()
        self.assertIs(caught.exception.block, bad)

    def test_027_error_in_stop_at_the_end(self):
        tb = self.make(callbacks(fail=["stop"]), src=source(total=50000))
        try:
            tb.run()
        except TimeoutError as exc:
            frames = traceback.extract_tb(exc.__traceback__)
            self.assertEqual(frames[-1].name, "stop")
            self.assertNote(exc, "stop", self.blk)
        else:
            self.fail("run() did not raise")
        # the error stops the flowgraph: the sink need not have seen everything
        self.assertEqual(self.blk.stopped, 1)
        self.assertNotGuarded(self.blk)

    def test_028_error_in_stop_after_stop(self):
        tb = self.make(callbacks(fail=["stop"]))
        tb.start()
        self.assertTrue(self.blk.in_work.wait(TEST_TIMEOUT / 2))
        tb.stop()  # does not raise
        with self.assertRaises(TimeoutError):
            tb.wait()
        tb.wait()
        self.assertEqual(self.blk.stopped, 1)

    def test_029_error_in_work_then_in_stop(self):
        tb = self.make(callbacks(fail=["work", "stop"]))
        with self.assertRaises(ValueError) as caught:
            tb.run()
        others = caught.exception.other_block_errors
        self.assertEqual([type(other) for other in others], [TimeoutError])
        self.assertNote(caught.exception, "work", self.blk)
        self.assertNote(others[0], "stop", self.blk)

    def test_030_calls_from_python_are_not_guarded(self):
        # the block calls its handler itself, and gets the exception itself
        tb = self.make(blk=passthrough(), snk=calls_own_handler())
        tb.run()
        self.assertIsInstance(self.snk.caught, PermissionError)
        self.assertFalse(hasattr(self.snk.caught, "block"))
        # the same holds while the block is armed and the flowgraph is not running
        tb._arm_python_blocks()
        self.assertEqual(self.snk.handle.__name__, "handle")
        with self.assertRaises(PermissionError):
            self.snk.handle(pmt.PMT_NIL)
        failing = callbacks(fail=["start", "stop"])
        tb.connect(self.src, failing, sink())
        tb._arm_python_blocks()
        with self.assertRaises(ConnectionError):
            failing.start()
        with self.assertRaises(TimeoutError):
            failing.stop()
        tb._disarm_python_blocks()
        self.assertNotGuarded(self.snk, failing)
        self.assertEqual(tb._block_errors, [])

    def test_031_own_attributes_are_kept(self):
        # a block that has start and stop as attributes of its own
        calls = []
        blk = passthrough()

        def start():
            calls.append("start")
            return True

        def stop():
            calls.append("stop")
            raise TimeoutError("stop failed")

        blk.start, blk.stop = start, stop
        tb = self.make(blk, src=source(total=1000))
        with self.assertRaises(TimeoutError):
            tb.run()
        self.assertEqual(calls, ["start", "stop"])
        self.assertIs(blk.start, start)
        self.assertIs(blk.stop, stop)

    def test_032_option_off_guards_nothing(self):
        tb = self.make(callbacks(), src=source(total=1000), snk=message_sink(), raise_block_errors=False)
        tb.start()
        self.assertNotGuarded(self.src, self.blk, self.snk)
        tb.wait()
        self.assertEqual((self.blk.started, self.blk.stopped), (1, 1))

    def test_033_no_reference_cycles(self):
        tb = self.make(callbacks(), src=source(total=1000))
        tb.run()
        tb._arm_python_blocks()
        self.assertEqual(type(vars(self.blk)["start"]).__name__, "_guarded_callback")
        tb_ref, blk_ref = weakref.ref(tb), weakref.ref(self.blk)
        gc.collect()
        gc.disable()
        try:
            tb.disconnect_all()
            del tb, self.tb, self.blk
            alive = (tb_ref(), blk_ref())
        finally:
            gc.enable()
        self.assertEqual(alive, (None, None))

    # Together with the other additions to Python blocks

    def test_040_forecast_result_is_explained(self):
        class bad_forecast(callbacks):
            def forecast(self, noutput_items, ninputs):
                return None

        tb = self.make(bad_forecast())
        with self.assertRaises(TypeError) as caught:
            tb.run()
        self.assertIn("forecast() returned None", str(caught.exception))
        self.assertIn("bad_forecast", str(caught.exception))
        self.assertNote(caught.exception, "forecast", self.blk)
        self.assertEqual(self.blk.work_calls, 0)
        self.assertNotGuarded(self.src, self.blk, self.snk)

    def test_046_work_result_is_explained(self):
        class no_count(passthrough):
            def work(self, input_items, output_items):
                output_items[0][:] = input_items[0]

        class general_no_count(callbacks):
            def general_work(self, input_items, output_items):
                self.consume_each(len(input_items[0]))

        for blk, method in ((no_count(), "work"), (general_no_count(), "general_work")):
            tb = self.make(blk)
            with self.assertRaises(TypeError) as caught:
                tb.run()
            self.assertIn("{}() returned None".format(method), str(caught.exception))
            self.assertIn(type(blk).__name__, str(caught.exception))
            self.assertNote(caught.exception, "work", blk)
            self.assertNotGuarded(self.src, self.blk, self.snk)

    def test_041_handler_of_msg_block(self):
        class control(gr.msg_block):
            def __init__(self):
                super().__init__()
                self.handled = 0
                self.message_port_register_in(PORT)
                self.message_port_register_out(pmt.intern("out"))
                self.set_msg_handler(PORT, self.handle)

            def start(self):
                self.started = True
                return True

            def handle(self, msg):
                self.handled += 1
                raise KeyError("no such command")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tb = gr.top_block(raise_block_errors=True)
            first, second = messages(), control()
            tb.msg_connect(first, "out", second, "in")
            tb.start()
            self.assertEqual(type(vars(second)["handle"]).__name__, "_guarded_callback")
            post(second)
            post(second)
            try:
                tb.wait()
            except KeyError as exc:
                self.assertEqual(traceback.extract_tb(exc.__traceback__)[-1].name, "handle")
                self.assertNote(exc, "message handler handle", second)
                self.assertIs(exc.block, second)
            else:
                self.fail("wait() did not raise")
        # the stand-ins for start(), stop() and the handler are no mistakes in the class
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertEqual((second.name(), second.handled, second.started), ("control", 1, True))
        self.assertNotGuarded(first, second)

    def test_042_wait_with_timeout(self):
        tb = gr.top_block(raise_block_errors=True)
        first, second = messages(), messages(fail=True)
        tb.msg_connect(first, "out", second, "in")
        tb.start()
        # nothing failed yet: the wait times out, and the blocks stay tied to the top block
        self.assertIs(tb.wait(timeout=0.05), False)
        self.assertEqual(type(vars(second)["handle"]).__name__, "_guarded_callback")
        post(second)
        deadline = time.monotonic() + 30
        with self.assertRaises(PermissionError) as caught:
            while time.monotonic() < deadline:
                tb.wait(timeout=0.05)
        self.assertNote(caught.exception, "message handler handle", second)
        self.assertNotGuarded(first, second)
        # raised once: the flowgraph has finished, and nothing is stored any more
        self.assertIs(tb.wait(timeout=0), True)
        tb.wait()

    def test_043_run_with_timeout(self):
        tb = self.make(callbacks(fail=["stop"]))
        with self.assertRaises(TimeoutError) as caught:
            tb.run(timeout=0.2)
        self.assertNote(caught.exception, "stop", self.blk)
        self.assertNotGuarded(self.src, self.blk, self.snk)

    def test_044_context_manager(self):
        tb = self.make(callbacks(fail=["start"]), src=source(total=50000))
        entered = False
        with self.assertRaises(ConnectionError) as caught:
            with tb:
                entered = True
        self.assertFalse(entered)
        self.assertNote(caught.exception, "start", self.blk)
        self.assertEqual((self.blk.started, self.blk.stopped, self.blk.work_calls), (1, 1, 0))
        self.assertNotGuarded(self.src, self.blk, self.snk)
        self.blk.fail.clear()
        self.src.reset()
        with tb:
            tb.wait()
        self.assertEqual(self.snk.seen, 50000)

    def test_045_gr_ports_general_work(self):
        class general(gr.basic_block):
            def __init__(self, fail):
                super().__init__()
                self.fail = fail
                self.work_calls = 0

            def forecast(self, noutput_items, ninputs):
                if self.fail == "forecast":
                    raise ArithmeticError("forecast failed")
                return [noutput_items] * ninputs

            @gr.ports
            def general_work(self, x: numpy.float32, *, out: numpy.float32):
                self.work_calls += 1
                if self.fail == "work":
                    raise ValueError("work failed")
                n = min(len(x), len(out))
                out[:n] = x[:n]
                self.consume_each(n)
                return n

            def stop(self):
                if self.fail == "stop":
                    raise TimeoutError("stop failed")
                return True

        for fail, error, what in (("forecast", ArithmeticError, "forecast"), ("work", ValueError, "work"),
                                  ("stop", TimeoutError, "stop")):
            tb = self.make(general(fail), src=source(total=50000))
            with self.assertRaises(error) as caught:
                tb.run()
            self.assertNote(caught.exception, what, self.blk)
            self.assertEqual(self.blk.work_calls > 0, fail != "forecast")
            self.assertNotGuarded(self.src, self.blk, self.snk)
        tb = self.make(general(None), src=source(total=50000))
        tb.run()
        self.assertEqual(self.snk.seen, 50000)


if __name__ == '__main__':
    gr_unittest.run(test_raise_block_errors)
