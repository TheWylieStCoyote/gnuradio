#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
A small timer, usable as a context manager or as a decorator, built on
GNU Radio's high resolution timer.
"""

import functools

from .gr_python import high_res_timer_now, high_res_timer_tps

__all__ = ['timer']


class timer(object):
    """
    Measure elapsed time with GNU Radio's high resolution timer.

    The clock is ``gr.high_res_timer_now()``, the monotonic clock that
    GNU Radio's own performance counters are based on; it is not affected
    by changes of the system time. Ticks are kept as integers and only
    converted to seconds, using ``gr.high_res_timer_tps()``, when read.

    As a context manager::

        with gr.timer() as t:
            tb.run()
        print(t.elapsed)        # seconds, float

    As a decorator, an instance times every call of a function::

        fft_time = gr.timer()

        @fft_time
        def do_fft(x): ...

        do_fft(x); do_fft(x)
        print(fft_time.count, fft_time.total, fft_time.elapsed)

    Attributes (all read-only):

    * ``elapsed``: seconds as a float. While the timer is running, the time
      since it was started; afterwards the duration of the last completed
      measurement; ``0.0`` before the first use.
    * ``running``: True while a measurement is in progress.
    * ``total``: sum of all completed measurements, in seconds.
    * ``count``: number of completed measurements.

    A timer can be reused: starting it again begins a new measurement, and
    ``elapsed`` then refers to that one, while ``total`` and ``count`` keep
    accumulating.

    Nesting: starting a timer that is already running does not restart it.
    Only the outermost start/stop pair (``with`` block, decorated call or
    ``start()``/``stop()``) forms a measurement, so a recursive decorated
    function is counted once per outermost call and its time is not counted
    twice.

    Decorating a generator or coroutine function times only the creation
    of the generator or coroutine object, not its execution.

    A timer is not thread-safe: do not share one instance between threads
    without locking.

    The keyword arguments ``now`` (a callable returning integer ticks) and
    ``tps`` (ticks per second) replace the clock; they exist for testing.
    Here the clock is a list of tick counts, 1000 ticks to the second:

        >>> ticks = iter([0, 250, 1000, 1500])
        >>> t = gr.timer(now=lambda: next(ticks), tps=1000)
        >>> with t:
        ...     pass
        >>> t.elapsed, t.count
        (0.25, 1)
        >>> with t:
        ...     pass
        >>> t.elapsed, t.total, t.count
        (0.5, 0.75, 2)
        >>> t
        <gr.timer elapsed=0.5 s, count=2, total=0.75 s>
    """

    def __init__(self, *, now=None, tps=None):
        """
        Make a timer that is not running. now and tps replace the clock,
        see the docstring of the class.

            >>> t = gr.timer()
            >>> t.running, t.elapsed, t.count
            (False, 0.0, 0)
        """
        self._now = high_res_timer_now if now is None else now
        self._tps = high_res_timer_tps() if tps is None else tps
        self._depth = 0         # nesting level, 0 when not running
        self._start = 0         # tick count at the outermost start
        self._last = 0          # ticks of the last completed measurement
        self._total = 0         # ticks of all completed measurements
        self._count = 0         # number of completed measurements

    def start(self):
        """
        Start a measurement and return the timer.

        If the timer is already running this only increases the nesting
        level; the measurement in progress continues.
        """
        if self._depth == 0:
            self._start = self._now()
        self._depth += 1
        return self

    def stop(self):
        """
        Stop the timer and return ``elapsed`` in seconds.

        Each ``stop()`` matches one ``start()``; the measurement is
        completed by the outermost one, until then the timer keeps running.
        Raises RuntimeError if the timer is not running.
        """
        if self._depth == 0:
            raise RuntimeError("timer is not running")
        if self._depth == 1:
            self._last = self._now() - self._start
            self._total += self._last
            self._count += 1
        self._depth -= 1
        return self.elapsed

    @property
    def running(self):
        """True while a measurement is in progress."""
        return self._depth > 0

    @property
    def elapsed(self):
        """
        Seconds since the start while running, otherwise the duration of
        the last completed measurement (0.0 if there is none).
        """
        if self._depth > 0:
            return (self._now() - self._start) / self._tps
        return self._last / self._tps

    @property
    def total(self):
        """Sum of all completed measurements in seconds."""
        return self._total / self._tps

    @property
    def count(self):
        """Number of completed measurements."""
        return self._count

    def __enter__(self):
        """Start the timer on entering a with block; returns the timer."""
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        """Stop the timer on leaving the with block; an exception of the body is passed on."""
        self.stop()
        return False            # never suppress an exception

    def __call__(self, func):
        """
        Decorate ``func`` so that every call is timed by this timer::

            fft_time = gr.timer()

            @fft_time
            def do_fft(x): ...

        The return value and exceptions of ``func`` pass through unchanged.
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        return wrapper

    def __repr__(self):
        """The elapsed time and, when not running, the count and the total."""
        try:
            if self.running:
                return "<gr.timer elapsed=%.6g s, running>" % (self.elapsed,)
            return "<gr.timer elapsed=%.6g s, count=%d, total=%.6g s>" % (
                self.elapsed, self.count, self.total)
        except Exception:
            return "<gr.timer>"
