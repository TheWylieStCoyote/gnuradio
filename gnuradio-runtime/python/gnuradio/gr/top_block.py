#
# Copyright 2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
The top block: the flowgraph that an application runs.

top_block is available as gr.top_block; see its docstring for examples.
"""

from .gr_python import (top_block_pb,
                        top_block_wait_unlocked, top_block_run_unlocked,
                        top_block_start_unlocked, top_block_stop_unlocked,
                        top_block_unlock_unlocked, logger)  # , dot_graph_tb)

from .hier_block2 import hier_block2
import threading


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

    Blocks are put into the flowgraph by connecting them, see
    hier_block2.connect(). run() executes the flowgraph and returns when it
    has finished, which it does when its blocks are done. A source written in
    Python says that it is done by returning -1 from work():

        >>> class source(gr.sync_block):
        ...     def __init__(self, data):
        ...         gr.sync_block.__init__(self, "source", None, [numpy.float32])
        ...         self.data = list(data)
        ...     def work(self, input_items, output_items):
        ...         n = min(len(self.data), len(output_items[0]))
        ...         output_items[0][:n] = self.data[:n]
        ...         del self.data[:n]
        ...         return n or -1
        >>> class sink(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
        ...         self.data = []
        ...     def work(self, input_items, output_items):
        ...         self.data.extend(input_items[0].tolist())
        ...         return len(input_items[0])
        >>> tb = gr.top_block("demo")
        >>> src, snk = source([1, 2, 3]), sink()
        >>> tb.connect(src, snk)
        >>> tb.run()
        >>> snk.data
        [1.0, 2.0, 3.0]
        >>> print(tb)
        Python top block demo

    A flowgraph can be run again after it has finished:

        >>> src.data = [4, 5]
        >>> tb.run()
        >>> snk.data
        [1.0, 2.0, 3.0, 4.0, 5.0]

    A flowgraph that does not finish by itself is run with start(), which
    returns at once, and ended with stop() followed by wait(). Applications
    usually subclass top_block and make and connect their blocks in
    __init__():

        >>> class my_flowgraph(gr.top_block):
        ...     def __init__(self, data):
        ...         gr.top_block.__init__(self, "my_flowgraph")
        ...         self.src = source(data)
        ...         self.snk = sink()
        ...         self.connect(self.src, self.snk)
        >>> tb = my_flowgraph([1, 2])
        >>> tb.start()
        >>> tb.wait()
        >>> tb.snk.data
        [1.0, 2.0]

    Besides the methods defined here, a top block has those of hier_block2
    and, forwarded to the C++ top block, among others:

    lock(): prepare for changing the connections of a flowgraph that may be
    running, see unlock().

    name(): the name given to the constructor.

    max_noutput_items(), set_max_noutput_items(n): the limit that start()
    and run() set.

    Attributes:

    handle_sigint (bool): True, the default, makes wait() and run() stop
    the flowgraph when Ctrl-C is pressed, see wait().

    logger (gr.logger): a logger named after the top block.
    """

    def __init__(self, name: str = "top_block", catch_exceptions: bool = True):
        """
        Create a top block with a given name.

        Wrap the methods of the underlying C++ `top_block_pb` in an impl object, and add the methods of that to this
        object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        Args:

        name (str): name of the flowgraph, returned by name().

        catch_exceptions (bool): with True, the default, an exception
        raised in the work function of a block ends the thread of that
        block. It is not raised in the caller of run() or wait(), and the
        other blocks keep running. With False such an exception terminates
        the program.

            >>> gr.top_block().name()
            'top_block'
            >>> gr.top_block("receiver").name()
            'receiver'
        """
        hier_block2.__init__(self, name, None, None, top_block_pb(name, catch_exceptions))
        self.logger = logger(f"Python Top Blk {name}")
        self.handle_sigint = True

    def __repr__(self):
        """
        Return a representation of the block useful for debugging

        It has the name and the address of the wrapped C++ object:

            >>> repr(gr.top_block("demo")).split(" object ")[0]
            '<python top block demo wrapping GNU Radio top_block_pb'
        """
        return f"<python top block {self.name()} wrapping GNU Radio top_block_pb object {id(self._impl):x}>"

    def __str__(self):
        """
        Return a string representation useful for human-aimed printing

            >>> str(gr.top_block("demo"))
            'Python top block demo'
        """
        return f"Python top block {self.name()}"

    def start(self, max_noutput_items=10000000):
        """
        Start the flowgraph with the given number of output items and return.

        The blocks are checked and their threads started; the flowgraph then
        runs in the background until its blocks are done or stop() is
        called. Call wait() afterwards in both cases.

        Args:

        max_noutput_items (int): the largest number of output items any
        block is asked to produce in one call of its work function. Smaller
        values lower the latency of the flowgraph.

        Raises a RuntimeError if the flowgraph is already running, or was
        not waited for after it was stopped, and if a block has an input or
        output that is not connected.

            >>> class counter(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "counter", None, [numpy.float32])
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = self.nitems_written(0) + numpy.arange(len(output_items[0]))
            ...         return len(output_items[0])
            >>> class last(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "last", [numpy.float32], None)
            ...         self.value = None
            ...     def work(self, input_items, output_items):
            ...         self.value = float(input_items[0][-1])
            ...         return len(input_items[0])
            >>> tb = gr.top_block()
            >>> src, snk = counter(), last()
            >>> tb.connect(src, snk)
            >>> tb.start()
            >>> while snk.value is None:    # the flowgraph runs in its own threads
            ...     time.sleep(0.01)
            >>> tb.start()
            Traceback (most recent call last):
                ...
            RuntimeError: top_block::start: top block already running or wait() not called after previous stop()
            >>> tb.stop()
            >>> tb.wait()
            >>> snk.value >= 0
            True
        """
        top_block_start_unlocked(self._impl, max_noutput_items)

    def stop(self):
        """
        Stop the flowgraph

        Tells the threads of the blocks to end, and returns without waiting
        for them: call wait() after stop(). Stopping a flowgraph that is not
        running is not an error.

            >>> tb = gr.top_block()
            >>> tb.stop()
            >>> tb.wait()

        See start() for an example with a running flowgraph.
        """
        top_block_stop_unlocked(self._impl)

    def run(self, max_noutput_items=10000000):
        """
        Start the flowgraph with the given number of output items and wait.

        The same as start(max_noutput_items) followed by wait(): it returns
        when all blocks are done, or after another thread or Ctrl-C has
        stopped the flowgraph. See the example in the docstring of the
        class.

        Args:

        max_noutput_items (int): the largest number of output items any
        block is asked to produce in one call of its work function.

            >>> class ramp(gr.sync_block):
            ...     def __init__(self, n):
            ...         gr.sync_block.__init__(self, "ramp", None, [numpy.float32])
            ...         self.n = n
            ...         self.sizes = []
            ...     def work(self, input_items, output_items):
            ...         n = min(self.n - self.nitems_written(0), len(output_items[0]))
            ...         self.sizes.append(n)
            ...         output_items[0][:n] = 1
            ...         return n or -1
            >>> class sink(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
            ...     def work(self, input_items, output_items):
            ...         return len(input_items[0])
            >>> tb = gr.top_block()
            >>> src, snk = ramp(20), sink()
            >>> tb.connect(src, snk)
            >>> tb.run(8)
            >>> max(src.sizes)
            8
        """
        self.start(max_noutput_items)
        self.wait()

    def unlock(self):
        """
        Release lock and continue execution of flow-graph.

        The connections of a flowgraph can be changed while it runs:
        call lock(), then disconnect() and connect(), then unlock(). The
        changes take effect, and the flowgraph continues, when unlock() has
        been called as often as lock(). Both must not be called from the
        work function or a message handler of a block. An unlock() without
        a lock() raises a RuntimeError.

            >>> class ones(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "ones", None, [numpy.float32])
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = 1
            ...         return len(output_items[0])
            >>> class scale(gr.sync_block):
            ...     def __init__(self, factor):
            ...         gr.sync_block.__init__(self, "scale", [numpy.float32], [numpy.float32])
            ...         self.factor = factor
            ...     def work(self, input_items, output_items):
            ...         output_items[0][:] = self.factor * input_items[0]
            ...         return len(output_items[0])
            >>> class last(gr.sync_block):
            ...     def __init__(self):
            ...         gr.sync_block.__init__(self, "last", [numpy.float32], None)
            ...         self.value = None
            ...     def work(self, input_items, output_items):
            ...         self.value = float(input_items[0][-1])
            ...         return len(input_items[0])
            >>> tb = gr.top_block()
            >>> src, double, triple, snk = ones(), scale(2), scale(3), last()
            >>> tb.connect(src, double, snk)
            >>> tb.start()
            >>> while snk.value != 2.0:
            ...     time.sleep(0.01)
            >>> tb.lock()
            >>> tb.disconnect(src, double, snk)
            >>> tb.connect(src, triple, snk)
            >>> tb.unlock()
            >>> while snk.value != 3.0:
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> tb.unlock()
            Traceback (most recent call last):
                ...
            RuntimeError: unpaired unlock() call
        """
        top_block_unlock_unlocked(self._impl)

    def wait(self):
        """
        Wait for the flowgraph to finish running

        Returns when all blocks are done, or when the flowgraph has been
        stopped. It returns at once if the flowgraph is not running.

        While waiting, Ctrl-C (a KeyboardInterrupt) stops the flowgraph,
        and wait() returns normally when it has ended. With the attribute
        handle_sigint set to False, the KeyboardInterrupt is raised in the
        caller instead, and the flowgraph keeps running:

            >>> tb = gr.top_block()
            >>> tb.handle_sigint
            True
            >>> tb.handle_sigint = False
            >>> try:                             # doctest: +SKIP
            ...     tb.wait()
            ... except KeyboardInterrupt:
            ...     tb.stop()
            ...     tb.wait()

        See start() for an example.
        """
        _top_block_waiter(self._impl).wait(self.handle_sigint)

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph_tb(self._impl)
