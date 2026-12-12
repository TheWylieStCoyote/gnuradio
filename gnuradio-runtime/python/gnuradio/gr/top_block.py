#
# Copyright 2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


from .gr_python import (top_block_pb,
                        top_block_wait_unlocked, top_block_run_unlocked,
                        top_block_start_unlocked, top_block_stop_unlocked,
                        top_block_unlock_unlocked, logger)  # , dot_graph_tb)

from .hier_block2 import hier_block2
from . import connect_syntax as _connect_syntax
import math as _math
import numbers as _numbers
import threading
import time as _time
import weakref as _weakref


def _check_timeout(timeout):
    """
    Validate a timeout given in seconds and return it as a float.

    Raises TypeError for anything that is not a real number (booleans are
    rejected, too) and ValueError for negative values and NaN.
    """
    if isinstance(timeout, bool) or not isinstance(timeout, _numbers.Real):
        raise TypeError(f"timeout must be None or a number of seconds, not {type(timeout).__name__}")
    timeout = float(timeout)
    if _math.isnan(timeout) or timeout < 0:
        raise ValueError(f"timeout must be a non-negative number of seconds, not {timeout}")
    return timeout


class _top_block_waiter(threading.Thread):
    """
    This kludge allows ^C to interrupt top_block.run and top_block.wait

    The problem that we are working around is that Python only services
    signals (e.g., KeyboardInterrupt) in its main thread.  If the main
    thread is blocked in our C++ version of wait, even though Python's
    SIGINT handler fires, and even though there may be other python
    threads running, no one will know.  Thus instead of directly waiting
    in the thread that calls wait (which is likely to be the Python main
    thread), we create a separate thread that does the blocking wait,
    and then use the thread that called wait to do a slow poll of an
    event queue.  That thread, which is executing "wait" below is
    interruptible, and if it sees a KeyboardInterrupt, executes a stop
    on the top_block, then goes back to waiting for it to complete.
    This ensures that the unlocked wait that was in progress (in the
    _top_block_waiter thread) can complete, release its mutex and back
    out.  If we don't do that, we are never able to clean up, and nasty
    things occur like leaving the USRP transmitter sending a carrier.

    See also top_block.wait (below), which uses this class to implement
    the interruptible wait.

    A wait with a timeout (wait_for) may return before the flowgraph has
    finished.  The thread then stays blocked in the C++ wait, so the top
    block keeps the waiter and uses it again for its next wait instead of
    starting one more thread; see top_block._get_waiter.
    """

    def __init__(self, tb):
        threading.Thread.__init__(self)
        self.daemon = True
        self.tb = tb
        self.event = threading.Event()
        self.start()

    def run(self):
        top_block_wait_unlocked(self.tb)
        self.event.set()

    def wait(self, handle_sigint=True):
        try:
            while not self.event.wait(0.1):
                pass
        except KeyboardInterrupt:
            if not handle_sigint:
                raise
            self.tb.stop()
            self.wait()

    def wait_for(self, timeout, handle_sigint=True):
        """
        Wait at most `timeout` seconds; return whether the flowgraph finished.

        A KeyboardInterrupt is handled like in wait: the flowgraph is stopped
        and waited for without a time limit, so that it can be cleaned up.
        It has finished after that, hence True is returned.
        """
        deadline = _time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - _time.monotonic()
                if self.event.wait(max(0.0, min(0.1, remaining))):
                    return True
                if remaining <= 0:
                    return False
        except KeyboardInterrupt:
            if not handle_sigint:
                raise
            self.tb.stop()
            self.wait()
            return True


#
# This makes a 'has-a' relationship to look like an 'is-a' one.
#
# It allows Python classes to subclass this one, while passing through
# method calls to the C++ class shared pointer from SWIG.
#
# It also allows us to intercept method calls if needed.
#
# This allows the 'run_locked' methods, which are defined in gr_top_block.i,
# to release the Python global interpreter lock before calling the actual
# method in gr_top_block
#
class top_block(hier_block2):
    """
    Top-level hierarchical block representing a flow-graph.

    This is a python wrapper around the C++ implementation to allow
    python subclassing.

    Exceptions in Python blocks
    ---------------------------
    By default an exception raised in a Python block (gr.sync_block, gr.basic_block, ...) while the flowgraph runs
    never reaches the caller. In `work`, `forecast` or a message handler: with `catch_exceptions=True` it is logged
    and only that block's thread ends, so that `run()` and `wait()` raise nothing and the flowgraph may stall or keep
    running; with `catch_exceptions=False` the process is terminated. In a block's `start()`, the `start()` of the
    top block never returns; in a block's `stop()`, the process is terminated.

    With `raise_block_errors=True` such an exception stops the whole flowgraph and is raised in the thread of the
    caller. Covered are these methods of Python blocks, when the scheduler calls them:

    - `work` and `general_work`: raised from `run()` or `wait()`.
    - `forecast`: raised from `run()` or `wait()`. `general_work` is not called again.
    - Message handlers set with `set_msg_handler`, also in blocks that have message ports only: raised from `run()`
      or `wait()`. The block handles no further messages.
    - `start()` of a block: raised from `start()` or `run()` of the top block, after the flowgraph has been stopped
      and has ended. The top block can be started again. The scheduler calls a block's `stop()` even when its
      `start()` failed. If the block is started by `unlock()`, the exception is raised from `wait()` instead.
    - `stop()` of a block, which the scheduler calls when the block's thread ends: raised from `run()` or `wait()`.

    What is raised:

    - It is the original exception object: same type, and its traceback still ends in the failing line of the
      block. The block is named in a note (`exc.__notes__`, Python >= 3.11): "raised in work() of block '<name>'
      (id <n>)", with `forecast()`, `start()`, `stop()` or `message handler <method>()` in place of `work()`; and
      `exc.block` is the Python block, if the exception type accepts attributes.
    - It is also logged at once, with its traceback, through a logger named like the block. A block that failed in
      `work`, `forecast`, `start()` or a message handler does no more work: its thread ends as if `work` had
      returned WORK_DONE. The flowgraph is stopped from a helper thread. C++ is told that a `start()` or `stop()`
      that raised returned False, which the scheduler ignores.
    - If several exceptions are raised before the flowgraph has stopped, by one block or by several, the first is
      raised and `exc.other_block_errors` lists the others, in order.
    - `stop()` of the top block never raises. If `wait()` or `run()` is not called, the exception stays stored, and
      the next `wait()` raises it, even if the flowgraph was started again in between. Raising it forgets it: a
      later `run()` starts fresh.

    Limits:

    - Only Python blocks are covered. Exceptions in C++ blocks are handled as before, as described for
      `catch_exceptions`.
    - Only `Exception` is covered. KeyboardInterrupt, SystemExit and other BaseExceptions are handled as before.
    - Only the calls made by the scheduler are covered. When the code of a block calls its own `start()`, `stop()`
      or message handler, the exception goes to that code, as always.
    - While a block is tied to this top block, `block.start`, `block.stop` and its message handlers are stand-in
      objects that call the block's methods; they are attributes of the block object itself.
    - A message handler is covered if it is a method of the block, or an attribute of it, under the handler's
      `__name__`: that is how handlers of Python blocks are called.
    - The Python blocks are found through the `connect` and `msg_connect` calls made on this top block and on its
      nested Python hierarchical blocks, when the flowgraph is started and at every `unlock()`. They are held by
      weak reference only. A Python hier block that the program keeps no reference to cannot be searched.
    - A block stays tied to this top block until `wait()` returns, or the top block is deleted. Do not run it in
      another top block before that.

    `catch_exceptions` keeps its meaning, and applies to everything `raise_block_errors` does not cover.
    """

    _raise_block_errors = False

    def __init__(self, name: str = "top_block", catch_exceptions: bool = True, raise_block_errors: bool = False):
        """
        Create a top block with a given name.

        Wrap the methods of the underlying C++ `top_block_pb` in an impl object, and add the methods of that to this
        object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        `raise_block_errors`: raise the exceptions of Python blocks (`work`, `forecast`, message handlers, `start()`,
        `stop()`) from `run()`/`wait()`/`start()`; see the class documentation for what that covers.
        """
        hier_block2.__init__(self, name, None, None, top_block_pb(name, catch_exceptions))
        self.logger = logger(f"Python Top Blk {name}")
        self.handle_sigint = True
        # The waiter thread of a wait that timed out is kept and used again
        self._waiter = None
        self._waiter_lock = threading.Lock()
        # True unless start() was called since the last stop()
        self._stopped = True
        self._raise_block_errors = bool(raise_block_errors)
        if self._raise_block_errors:
            self._block_error_lock = threading.Lock()
            self._block_errors = []
            self._block_error_stopper = None
            self._block_error_in_start = False
            self._block_error_ref = _weakref.ref(self)

    # A top block has no stream ports: tb[0] is the TypeError it always was.
    __getitem__ = _connect_syntax._unsubscriptable

    def __repr__(self):
        """
        Return a representation of the block useful for debugging
        """
        return f"<python top block {self.name()} wrapping GNU Radio top_block_pb object {id(self._impl):x}>"

    def __str__(self):
        """
        Return a string representation useful for human-aimed printing
        """
        return f"Python top block {self.name()}"

    def start(self, max_noutput_items=10000000):
        """
        Start the flowgraph with the given number of output items and return.

        With `raise_block_errors=True`, raise the exception that the `start()` of a Python block raised, if any.
        """
        if self._raise_block_errors:
            self._join_block_error_stopper()
            self._block_error_in_start = False
            self._arm_python_blocks(reset=True)
        waiter = self._waiter
        if self._stopped and waiter is not None and not waiter.event.is_set():
            # A wait that timed out left its thread waiting for a flowgraph
            # that has been stopped since. That thread is about to finish;
            # let it, so it is not still looking at the old scheduler when
            # the start below replaces it.
            waiter.wait(self.handle_sigint)
        top_block_start_unlocked(self._impl, max_noutput_items)
        self._stopped = False
        # Whatever waiter is left belongs to the previous run
        self._waiter = None
        if self._raise_block_errors and self._block_error_in_start:
            # The start() of every block has returned by now. That of a Python block raised: the flowgraph is
            # being stopped; wait for that, and raise here.
            top_block.wait(self)

    def stop(self):
        """
        Stop the flowgraph
        """
        top_block_stop_unlocked(self._impl)
        self._stopped = True
        if self._raise_block_errors:
            # The blocks stay armed: their threads, and with them their stop(), may still be running.
            self._join_block_error_stopper()

    def run(self, max_noutput_items=10000000, timeout=None):
        """
        Start the flowgraph with the given number of output items and wait.

        Without a timeout, this returns None once the flowgraph has finished.

        With a timeout (in seconds, 0 or more), the flowgraph gets at most
        that long: if it has not finished by then, it is stopped and waited
        for. Returns True if the flowgraph finished within the timeout, and
        False if it had to be stopped. An invalid timeout raises TypeError or
        ValueError before the flowgraph is started.

        If ^C interrupts the wait and handle_sigint is set, the flowgraph is
        stopped and waited for, as without a timeout, and True is returned.

        Example, capturing for at most two seconds:

            finished = tb.run(timeout=2.0)
            if not finished:
                print("stopped after 2 s")
        """
        if timeout is None:
            self.start(max_noutput_items)
            self.wait()
            return None
        timeout = _check_timeout(timeout)
        self.start(max_noutput_items)
        if self.wait(timeout):
            return True
        self.stop()
        self.wait()
        return False

    def unlock(self):
        """
        Release lock and continue execution of flow-graph.
        """
        if self._raise_block_errors:
            # blocks that were connected while the flowgraph was locked
            self._arm_python_blocks()
        top_block_unlock_unlocked(self._impl)

    def _get_waiter(self, reuse_finished=False):
        """
        Return the waiter thread to wait on.

        This is the waiter of an earlier wait that timed out, as long as it
        is still waiting, and a new one otherwise. Repeated waits with a
        timeout hence share a single thread.

        With reuse_finished, a waiter that has seen the flowgraph finish is
        returned as well. It stays valid until the next start(), and lets
        waits with a timeout keep reporting a finished flowgraph as such
        right away.
        """
        with self._waiter_lock:
            waiter = self._waiter
            if waiter is None or (waiter.event.is_set() and not reuse_finished):
                waiter = self._waiter = _top_block_waiter(self._impl)
            return waiter

    def wait(self, timeout=None):
        """
        Wait for the flowgraph to finish running

        Without a timeout, this returns None once the flowgraph has finished.

        With a timeout (in seconds, 0 or more), wait at most that long.
        Returns True if the flowgraph has finished and False if the timeout
        expired first. In the latter case the flowgraph is left running;
        call stop() and then wait() to end it. An invalid timeout raises
        TypeError or ValueError.

        A timeout of 0 only checks, without blocking. As the check is done
        by a helper thread, the first such call may still return False for a
        flowgraph that has already finished. Once True was returned, it is
        returned every time until the flowgraph is started again.

        If ^C interrupts the wait and handle_sigint is set, the flowgraph is
        stopped and waited for without a time limit, as without a timeout.
        True is returned then, since the flowgraph has finished.

        Example, reporting progress while the flowgraph runs:

            tb.start()
            while not tb.wait(timeout=0.5):
                print("still running")

        With `raise_block_errors=True`, raise the exception that made a Python block fail, if any, once the
        flowgraph has finished.
        """
        if timeout is None:
            self._get_waiter().wait(self.handle_sigint)
            finished = None
        else:
            timeout = _check_timeout(timeout)
            finished = self._get_waiter(reuse_finished=True).wait_for(timeout, self.handle_sigint)
        if self._raise_block_errors and finished is not False:
            self._join_block_error_stopper()
            self._disarm_python_blocks()
            self._raise_block_error()
        return finished

    def __enter__(self):
        """
        Start the flowgraph on entering a `with` block, and return the top block itself.

        The flowgraph runs while the body of the `with` block executes; when the body is left, be it normally or
        through an exception, the flowgraph is stopped and waited for (see `__exit__`):

            with tb:
                time.sleep(1)

        A flowgraph that finishes on its own can be given the chance to run to completion by calling `wait()` within
        the body:

            with tb:
                tb.wait()

        If starting the flowgraph fails, the exception is passed on, and the body is not executed.
        """
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Stop the flowgraph and wait for it to finish on leaving a `with` block.

        This happens no matter whether the body raised an exception; an exception from the body is never suppressed.
        """
        self.stop()
        self.wait()

    #
    # raise_block_errors: none of this runs unless the option is on
    #
    def _arm_python_blocks(self, reset=False):
        """
        Make the Python blocks of this flowgraph hand the exceptions of their callbacks to this top block.
        """
        for block in self._python_gateway_blocks():
            block._arm_block_errors(self._block_error_ref, reset)

    def _disarm_python_blocks(self):
        """
        Give the Python blocks their default behaviour back, unless another top block has taken them over.
        """
        for block in self._python_gateway_blocks():
            block._disarm_block_errors(self._block_error_ref)

    def _block_failed(self, block, exc, in_start=False):
        """
        Called by a Python block, in its scheduler thread, when one of its callbacks raised `exc`.

        That thread cannot stop the flowgraph, as stopping joins it; a helper thread does.
        """
        with self._block_error_lock:
            self._block_errors.append(exc)
            if in_start:
                self._block_error_in_start = True
            if self._block_error_stopper is None:
                self._block_error_stopper = threading.Thread(
                    target=top_block_stop_unlocked, args=(self._impl,), daemon=True)
                self._block_error_stopper.start()

    def _join_block_error_stopper(self):
        """
        Let a stop that a failed block asked for finish, so that it cannot hit the next start.
        """
        with self._block_error_lock:
            stopper, self._block_error_stopper = self._block_error_stopper, None
        if stopper is not None:
            stopper.join()

    def _raise_block_error(self):
        """
        Raise, and forget, the first exception the Python blocks handed over.
        """
        with self._block_error_lock:
            errors, self._block_errors = self._block_errors, []
            self._block_error_in_start = False
        if errors:
            try:
                errors[0].other_block_errors = errors[1:]
            except Exception:
                pass
            raise errors[0]

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph_tb(self._impl)
