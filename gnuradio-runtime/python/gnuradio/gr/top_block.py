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
import math as _math
import numbers as _numbers
import threading
import time as _time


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
    """

    def __init__(self, name: str = "top_block", catch_exceptions: bool = True):
        """
        Create a top block with a given name.

        Wrap the methods of the underlying C++ `top_block_pb` in an impl object, and add the methods of that to this
        object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.
        """
        hier_block2.__init__(self, name, None, None, top_block_pb(name, catch_exceptions))
        self.logger = logger(f"Python Top Blk {name}")
        self.handle_sigint = True
        # The waiter thread of a wait that timed out is kept and used again
        self._waiter = None
        self._waiter_lock = threading.Lock()
        # True unless start() was called since the last stop()
        self._stopped = True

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
        """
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

    def stop(self):
        """
        Stop the flowgraph
        """
        top_block_stop_unlocked(self._impl)
        self._stopped = True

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
        """
        if timeout is None:
            self._get_waiter().wait(self.handle_sigint)
            return None
        timeout = _check_timeout(timeout)
        return self._get_waiter(reuse_finished=True).wait_for(timeout, self.handle_sigint)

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

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph_tb(self._impl)
