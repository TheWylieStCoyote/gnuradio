#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
Helpers to test one block without building a flowgraph by hand.

The public names are array_source, array_sink, block_result and run_block.
Use them through gnuradio.gr_unittest, which loads this module on first
use: gr_unittest.run_block(...), gr_unittest.array_source(...).

Nothing here needs gr-blocks: the source and the sink are small Python
blocks, which is fine for test vectors and too slow for anything else.

    >>> import numpy
    >>> from gnuradio import gr, gr_unittest
    >>> class scale(gr.sync_block):
    ...     def __init__(self, gain):
    ...         gr.sync_block.__init__(self, in_sig=[numpy.float32], out_sig=[numpy.float32])
    ...         self.gain = gain
    ...     def work(self, input_items, output_items):
    ...         output_items[0][:] = self.gain * input_items[0]
    ...         return len(output_items[0])
    >>> out = gr_unittest.run_block(scale(2.0), numpy.array([1, 2, 3], dtype=numpy.float32))
    >>> out.dtype, out.tolist()
    (dtype('float32'), [2.0, 4.0, 6.0])

By hand, with a tag on the second item:

    >>> src = gr_unittest.array_source([1, 2, 3], numpy.float32, tags=[(1, "mark", 7)])
    >>> snk = gr_unittest.array_sink(numpy.float32)
    >>> tb = gr.top_block()
    >>> tb.connect(src, scale(3.0), snk)
    >>> tb.run()
    >>> snk.data().tolist()
    [3.0, 6.0, 9.0]
    >>> [(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value)) for tag in snk.tags()]
    [(1, 'mark', 7)]
"""

import collections
import threading

import numpy
import pmt

from .gateway import basic_block, sync_block, stream_ports
from .gr_python import tag_t, top_block_wait_unlocked
from .tag_keys import tag_key as _tag_key
from .top_block import top_block

__all__ = ["array_source", "array_sink", "block_result", "run_block"]


########################################################################
# Conversions
########################################################################
def _item_dtype(dtype, itemsize=None, what="port"):
    """
    Return the numpy dtype of one item. A scalar dtype given for a port
    whose items are a whole number of scalars becomes a vector dtype.
    """
    dtype = numpy.dtype(dtype)
    if itemsize is None or dtype.itemsize == itemsize:
        return dtype
    if dtype.shape == () and dtype.itemsize and itemsize % dtype.itemsize == 0:
        return numpy.dtype((dtype, (itemsize // dtype.itemsize,)))
    raise TypeError("%s: items are %d bytes, which dtype %s (%d bytes) does not fit"
                    % (what, itemsize, dtype, dtype.itemsize))


def _as_items(data, dtype=None, what="data"):
    """
    Return (array, dtype): the items as an array of shape
    (nitems,) + dtype.shape. Without a dtype, a 1-D array is a stream of
    scalars and an N-D array is a stream of vectors.
    """
    if dtype is None:
        arr = numpy.asarray(data)
        if arr.ndim == 0:
            raise TypeError("%s: expected an array of items, got %r" % (what, data))
        dtype = numpy.dtype((arr.dtype, arr.shape[1:]))
    else:
        dtype = numpy.dtype(dtype)
        arr = numpy.asarray(data, dtype=dtype.base)
        if arr.ndim == 0:
            raise TypeError("%s: expected an array of items, got %r" % (what, data))
        if arr.shape[1:] != dtype.shape:
            if arr.ndim != 1 or arr.size % max(dtype.itemsize // dtype.base.itemsize, 1):
                raise ValueError("%s: an array of shape %s is not a whole number of items of shape %s"
                                 % (what, arr.shape, dtype.shape))
            arr = arr.reshape((-1,) + dtype.shape)
    return numpy.ascontiguousarray(arr), dtype


def _as_pmt(value):
    return value if isinstance(value, pmt.pmt_base) else pmt.to_pmt(value)


def _as_tag(tag):
    """Return a gr.tag_t from a gr.tag_t or from (offset, key, value)."""
    if isinstance(tag, tag_t):
        return tag
    try:
        offset, key, value = tag
    except (TypeError, ValueError):
        raise TypeError("a tag is a gr.tag_t or (offset, key, value), got %r" % (tag,)) from None
    new = tag_t()
    new.offset = int(offset)
    if isinstance(key, _tag_key):
        # a key that says what the value is: a TypeError for another
        value = key.to_pmt(value)
        key = key.symbol
    new.key = pmt.intern(key) if isinstance(key, str) else key
    new.value = _as_pmt(value)
    return new


def _port_names(ports):
    """Names in a pmt vector of port symbols, without the system port."""
    names = [pmt.symbol_to_string(pmt.vector_ref(ports, i)) for i in range(pmt.length(ports))]
    return sorted(name for name in names if name != "system")


########################################################################
# Blocks
########################################################################
class array_source(sync_block):
    """
    Source that outputs the items of an array once, then finishes.

    Args:
        data: the items. A 1-D array-like is a stream of scalars; a 2-D
            one is a stream of vectors, one row per item.
        dtype: numpy dtype of one item. Defaults to the dtype of data,
            so pass it when data is a Python list.
        tags: tags to attach, each a gr.tag_t or (offset, key, value).
            key may be a str and value any Python value pmt.to_pmt takes.
            With a gr.tag_key as key, the value has to be of its type.

    It is named for what it takes, a numpy array, and so that it is not
    mistaken for blocks.vector_source_*, which this is not a replacement
    for outside tests.
    """

    def __init__(self, data, dtype=None, tags=None):
        """Make the source; see the docstring of the class for the arguments."""
        self._data, dtype = _as_items(data, dtype, "array_source")
        sync_block.__init__(self, "array_source", None, [dtype])
        self._tags = sorted((_as_tag(tag) for tag in tags or ()), key=lambda tag: tag.offset)
        if self._tags and not 0 <= self._tags[0].offset <= self._tags[-1].offset < len(self._data):
            raise ValueError("array_source: tag offsets must be within the %d items" % len(self._data))
        self._pos = 0
        self._next_tag = 0

    def work(self, input_items, output_items):
        """Output the next items with their tags; -1 (done) after the last item."""
        out = output_items[0]
        n = min(len(out), len(self._data) - self._pos)
        if n == 0:
            return -1
        end = self._pos + n
        out[:n] = self._data[self._pos:end]
        while self._next_tag < len(self._tags) and self._tags[self._next_tag].offset < end:
            self.add_item_tag(0, self._tags[self._next_tag])
            self._next_tag += 1
        self._pos = end
        return n


class array_sink(sync_block):
    """
    Sink that keeps the items and the tags it receives.

    Args:
        dtype: numpy dtype of one item, e.g. numpy.float32 or
            (numpy.float32, 4) for vectors of 4 floats.
        max_items: stop after this many items: the sink then says it is
            done, which ends a flowgraph whose source would not.

    data() returns the items as one array of shape (nitems,) and, for
    vectors, (nitems, vlen). tags() returns the list of gr.tag_t.
    """

    def __init__(self, dtype, max_items=None):
        """Make the sink; see the docstring of the class for the arguments."""
        self._dtype = numpy.dtype(dtype)
        sync_block.__init__(self, "array_sink", [self._dtype], None)
        self._max_items = max_items
        self._full_callback = None
        self.reset()

    def reset(self):
        """Forget the items and tags received so far."""
        self._chunks = []
        self._tags = []
        self._count = 0

    def work(self, input_items, output_items):
        """Keep a copy of the items and their tags, up to max_items."""
        items = input_items[0]
        take = len(items)
        if self._max_items is not None:
            take = min(take, self._max_items - self._count)
        if take > 0:
            self._chunks.append(items[:take].copy())
            self._tags.extend(self.get_tags_in_window(0, 0, take))
            self._count += take
        if self._max_items is not None and self._count >= self._max_items:
            if self._full_callback is None:
                return -1
            # run_block() stops the flowgraph once every sink is full; until
            # then keep consuming, so that the other outputs are not blocked.
            self._full_callback()
        return len(items)

    def data(self):
        """Return the received items as a numpy array."""
        if not self._chunks:
            return numpy.empty((0,) + self._dtype.shape, self._dtype.base)
        return numpy.concatenate(self._chunks)

    def tags(self):
        """Return the received tags, a list of gr.tag_t ordered by offset."""
        return sorted(self._tags, key=lambda tag: tag.offset)


class _message_feeder(basic_block):
    """
    Message-only block with one output port per name, which publishes
    nothing. Connecting it to the input message ports of a block that has
    no other connection makes that block part of the flowgraph, so that it
    is started and handles the messages queued for it.
    """

    def __init__(self, ports):
        basic_block.__init__(self, "message_feeder", None, None)
        self.ports = list(ports)
        for port in self.ports:
            self.message_port_register_out(pmt.intern(port))


class _message_collector(basic_block):
    """Message-only block that keeps what arrives on each of its ports."""

    def __init__(self, ports):
        basic_block.__init__(self, "message_collector", None, None)
        self.messages = {}
        for index, port in enumerate(ports):
            self.messages[port] = []
            handler = self.messages[port].append
            # The gateway calls handlers by attribute name.
            name = "_collect_%d" % index
            setattr(self, name, handler)
            self.message_port_register_in(pmt.intern(port))
            self.gateway.set_msg_handler_pybind(pmt.intern(port), name)

    def drain(self):
        """
        Take what is still queued. The block is told to finish when its
        upstream block finishes, which can be before it has handled the
        last messages; they are still in the queues, in order.
        """
        for port, received in self.messages.items():
            which = pmt.intern(port)
            for _ in range(self.nmsgs(which)):
                received.append(self.delete_head_nowait(which))
        return self.messages


########################################################################
# Running a block
########################################################################
block_result = collections.namedtuple("block_result", ["data", "tags", "messages"])
block_result.__doc__ = """
What run_block() returns when tags or messages are asked for.

data: what run_block() returns otherwise: an array for one output, a
    tuple of arrays for several, None for none.
tags: the output tags, in the same shape: a list of gr.tag_t for one
    output, a tuple of lists for several, None for none.
messages: {port name: [pmt, ...]} for every output message port, or
    None when messages were not asked for.
"""


def _shape(per_port):
    """None, the one element, or a tuple: the shape of a result."""
    if len(per_port) <= 1:
        return per_port[0] if per_port else None
    return tuple(per_port)


def _port_types(given, block, sig_name, count, name):
    """
    Dtypes as given by the caller, else by a Python block, else by a
    Python hier block declared with numpy types, else None.
    """
    if given is not None:
        if not isinstance(given, list):
            given = [given] * count
        if len(given) != count:
            raise ValueError("run_block: %s has %d entries for %d ports" % (name, len(given), count))
        return list(given)
    py_sig = getattr(block, sig_name, None)
    if callable(py_sig):
        return list(py_sig().port_types(count))
    types = [None] * count
    try:
        # What gr.stream_ports knows: the types of a Python hier block
        # that was declared with them, nothing for a C++ block
        ports = stream_ports(block)[0 if sig_name == "in_sig" else 1]
        for port in ports[:count]:
            if port.dtype is not None:
                types[port.index] = numpy.dtype((port.dtype, port.shape)) if port.shape else port.dtype
    except Exception:
        return [None] * count
    return types


def _count_ports(signature, count, what):
    low, high = signature.min_streams(), signature.max_streams()
    if count < low or (high != -1 and count > high):
        raise ValueError("run_block: the block takes %d to %s %s, not %d"
                         % (low, "any number of" if high == -1 else high, what, count))
    return count


class _catch_errors(object):
    """
    While active, remember the first exception a Python block raises in
    work or in a message handler, and call wake. Without this the
    scheduler logs the exception, the thread of the block ends and the
    flowgraph never finishes.
    """

    def __init__(self, block, wake):
        self.block = block
        self.wake = wake
        self.error = None
        # name -> the attribute of the block's own that the wrapper replaced
        self.replaced = {}

    def _wrap(self, function):
        def wrapper(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except BaseException as error:
                if self.error is None:
                    self.error = error
                self.wake()
                raise
        return wrapper

    def __enter__(self):
        if callable(getattr(self.block, "handle_general_work", None)):
            names = ["handle_general_work"]
            names += [handler.__name__ for handler in getattr(self.block, "msg_handlers", {}).values()]
            # The handlers declared with @gr.msg_handler, under the names that
            # the scheduler calls, which need not be their __name__. One that
            # converts its message is an attribute of the block itself, which
            # is put back afterwards.
            declared = vars(self.block).get("_declared_handler_names", {})
            names += list(declared)
            for name in names:
                if name in self.replaced or not callable(getattr(self.block, name, None)):
                    continue
                own = vars(self.block)
                if name in own and name not in declared:
                    continue
                self.replaced[name] = (own[name],) if name in own else ()
                setattr(self.block, name, self._wrap(getattr(self.block, name)))
        return self

    def __exit__(self, *exc_info):
        for name, saved in self.replaced.items():
            if saved:
                setattr(self.block, name, saved[0])
            else:
                delattr(self.block, name)
        return False


def run_block(block, data=None, *, in_types=None, out_types=None, outputs=None, max_items=None,
              in_tags=None, tags=False, messages=None, timeout=None):
    """
    Run one block on the given input and return what it outputs.

    This builds the flowgraph a test would build by hand: one
    array_source per input, one array_sink per output, a top block, and
    runs it to the end.

        out = gr_unittest.run_block(scale(2.0), [1, 2, 3])
        out = gr_unittest.run_block(add(), [a, b])
        out = gr_unittest.run_block(noise(), max_items=1000)

    Args:
        block: a Python block, a C++ block or a hierarchical block:
            anything with to_basic_block(). It is left disconnected and
            can be run again.
        data: for a block with exactly one input port, the items, as for
            array_source (2-D for vectors). For any other block, a list
            with one such array per input port. None for a source.
        in_types, out_types: numpy dtype of the items of each input and
            output: one dtype for all ports, or a list with one per
            port. A scalar dtype on a vector port means vectors of it.
            Python blocks know their types, and so do Python
            hierarchical blocks declared with numpy types
            (gr.hier_block2("name", in_sig=[numpy.float32], ...)), so
            these are for C++ blocks and other hierarchical blocks, of
            which only the item sizes are known.
            Without in_types the dtype of data is used if data is a
            numpy array (never if it is a list). out_types has no such
            fallback.
        outputs: how many output ports to connect, for a block that
            takes a variable number. Default: all, or the minimum (at
            least one) if there is no maximum.
        max_items: stop when every output has this many items, and
            return exactly that many. Required for a source.
        in_tags: tags to put on the input: each a gr.tag_t or
            (offset, key, value) for input 0, or (port, offset, key,
            value). A key that is a gr.tag_key checks the value: one
            of another type is a TypeError.
        tags: True to also return the output tags.
        messages: {port name: [message, ...]} to send to input message
            ports (a message that is not a pmt goes through
            pmt.to_pmt), or True to send nothing. Either also returns
            the messages published on the output message ports.
        timeout: seconds after which the flowgraph is stopped and
            TimeoutError is raised. The error has what was collected so
            far in its result attribute. Default: wait for ever.

    Returns:
        The data: a numpy array if one output is connected, a tuple of
        arrays if several, None if none. With tags=True or with
        messages, a block_result (data, tags, messages) instead.

    How it ends. A block with stream inputs ends when its input does:
    each source finishes after its last item. Messages are put in the
    queues of the block before the flowgraph starts, so they are all
    handled, in order per port, before the first call of work. A block
    without stream inputs but with message inputs is also told to finish
    (a "done" message on its system port, queued with the others): the
    scheduler handles every queued message and then ends the block; if
    it has stream outputs it ends the first time work produces nothing.
    Output messages are complete when this returns: they are queued at
    the collector when published, and what the collector has not handled
    when it is told to finish is read from its queues. A block with
    neither inputs nor stream outputs can only end by timeout.

    An exception raised by a Python block in work or in a message
    handler is raised here. Not supported: the message ports of a
    hierarchical block (its own ports cannot be listed, so nothing is
    sent to them or collected from them), and sending messages while
    the flowgraph runs.

    To compare the result, numpy.testing has what is needed and works in
    any test framework: assert_array_equal, assert_allclose.
    """
    if not callable(getattr(block, "to_basic_block", None)):
        raise TypeError("run_block: %r is not a block" % (block,))
    in_sig = block.input_signature()
    out_sig = block.output_signature()

    # Inputs
    if in_sig.min_streams() == 1 and in_sig.max_streams() == 1:
        if data is None:
            raise ValueError("run_block: the block has an input, give its data")
        data = [data]
    elif data is None:
        data = []
    elif in_sig.max_streams() == 0:
        raise ValueError("run_block: the block has no stream input, but data was given")
    elif not isinstance(data, (list, tuple)):
        raise TypeError("run_block: the block does not have exactly one input: "
                        "give a list with one array per input port")
    ninputs = _count_ports(in_sig, len(data), "inputs")
    types = _port_types(in_types, block, "in_sig", ninputs, "in_types")
    port_tags = [[] for _ in data]
    for tag in in_tags or ():
        port = 0
        if not isinstance(tag, tag_t) and len(tag) == 4:
            port, tag = tag[0], tag[1:]
        if not 0 <= port < ninputs:
            raise ValueError("run_block: a tag for input %d of a block run with %d inputs" % (port, ninputs))
        port_tags[port].append(tag)
    sources = []
    for port, items in enumerate(data):
        what = "run_block: input %d" % port
        dtype = types[port]
        if dtype is None:
            if not isinstance(items, numpy.ndarray):
                raise TypeError("%s: the item type is not known: give in_types or pass a numpy array" % what)
            if items.ndim == 0:
                raise TypeError("%s: expected an array of items, got %r" % (what, items))
            dtype = items.dtype
        dtype = _item_dtype(dtype, in_sig.sizeof_stream_item(port), what)
        sources.append(array_source(_as_items(items, dtype, what)[0], dtype, port_tags[port]))

    # Outputs
    if outputs is None:
        outputs = out_sig.max_streams()
        if outputs == -1:
            outputs = max(out_sig.min_streams(), 1)
    noutputs = _count_ports(out_sig, outputs, "outputs")
    types = _port_types(out_types, block, "out_sig", noutputs, "out_types")
    sinks = []
    for port, dtype in enumerate(types):
        what = "run_block: output %d" % port
        if dtype is None:
            raise TypeError("%s: the item type is not known: give out_types" % what)
        sinks.append(array_sink(_item_dtype(dtype, out_sig.sizeof_stream_item(port), what), max_items))

    # Messages
    basic = block.to_basic_block()
    msg_inputs = _port_names(basic.message_ports_in())
    collect = messages is not None
    to_send = messages if isinstance(messages, dict) else {}
    if collect and not isinstance(messages, dict) and messages is not True:
        raise TypeError("run_block: messages is a dict {port name: [message, ...]} or True")
    for port in to_send:
        if basic.message_port_is_hier_in(pmt.intern(port)):
            raise NotImplementedError("run_block: cannot send messages into a hierarchical block")
        if port not in msg_inputs:
            raise ValueError("run_block: the block has no input message port %r (it has: %s)"
                             % (port, ", ".join(msg_inputs) or "none"))
    finish_by_message = ninputs == 0 and bool(msg_inputs)
    if ninputs == 0 and not finish_by_message:
        if noutputs and max_items is None:
            raise ValueError("run_block: the block is a source: give max_items")
        if not noutputs and timeout is None:
            raise ValueError("run_block: the block has no input, so it can only end by timeout: give timeout")

    tb = top_block("run_block")
    for port, source in enumerate(sources):
        tb.connect(source, (block, port))
    for port, sink in enumerate(sinks):
        tb.connect((block, port), sink)
    if not sources and not sinks:
        tb.connect(block)
    collector = None
    if collect:
        collector = _message_collector(_port_names(basic.message_ports_out()))
        for port in collector.messages:
            tb.msg_connect(block, port, collector, port)
    feeder = None
    if finish_by_message and not sinks and not (collector and collector.messages):
        # Nothing else is connected to the block: without an edge it would
        # not be part of the flowgraph, and would never be started.
        feeder = _message_feeder(port for port in msg_inputs if not basic.message_port_is_hier_in(pmt.intern(port)))
        for port in feeder.ports:
            tb.msg_connect(feeder, port, block, port)
        feeder.to_basic_block()._post(pmt.intern("system"), pmt.cons(pmt.intern("done"), pmt.from_long(1)))
    for port, to_port in to_send.items():
        for message in to_port:
            basic._post(pmt.intern(port), _as_pmt(message))
    if finish_by_message:
        basic._post(pmt.intern("system"), pmt.cons(pmt.intern("done"), pmt.from_long(1)))

    # Run. The flowgraph is waited for in another thread, so that this one
    # can also be woken by the timeout, by the sinks being full and by an
    # exception in the block.
    wake = threading.Event()
    finished = threading.Event()
    full = set()

    def sink_full(sink):
        full.add(sink)
        if len(full) == len(sinks):
            wake.set()

    if max_items is not None:
        for sink in sinks:
            sink._full_callback = (lambda sink=sink: sink_full(sink))

    def wait():
        top_block_wait_unlocked(tb._impl)
        finished.set()
        wake.set()

    waiter = threading.Thread(target=wait, name="run_block", daemon=True)
    with _catch_errors(block, wake.set) as caught:
        try:
            tb.start()
            waiter.start()
            try:
                wake.wait(timeout)
            finally:
                timed_out = not wake.is_set()
                if not finished.is_set():
                    tb.stop()
                waiter.join()
        finally:
            tb.disconnect_all()
    if caught.error is not None:
        raise caught.error

    result = block_result(_shape([sink.data() for sink in sinks]),
                          _shape([sink.tags() for sink in sinks]),
                          collector.drain() if collect else None)
    if timed_out:
        error = TimeoutError("run_block: %s did not finish within %g s" % (basic.name(), timeout))
        error.result = result
        raise error
    return result if tags or collect else result.data
