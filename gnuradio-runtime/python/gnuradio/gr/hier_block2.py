#
# Copyright 2006,2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Hierarchical blocks: blocks made by connecting other blocks.

hier_block2 is available as gr.hier_block2; see its docstring and that of
its connect() method for examples.
"""

import functools

from .gr_python import hier_block2_pb
from .gr_python import logger

import pmt


def _multiple_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, *points):
        if not points:
            raise ValueError("At least one block required for " + func.__name__)
        elif len(points) == 1:
            try:
                block = points[0].to_basic_block()
            except AttributeError:
                raise ValueError("At least two endpoints required for " + func.__name__)
            func(self, block)
        else:
            try:
                endp = [
                    (p.to_basic_block(), 0) if hasattr(p, "to_basic_block") else (p[0].to_basic_block(), p[1])
                    for p in points
                ]
            except (ValueError, TypeError, AttributeError) as err:
                raise ValueError("Unable to coerce endpoints: " + str(err))

            for (src, src_port), (dst, dst_port) in zip(endp, endp[1:]):
                func(self, src, src_port, dst, dst_port)

    return wrapped


def _optional_endpoints(func):
    @functools.wraps(func)
    def wrapped(self, src, srcport, dst=None, dstport=None):
        if dst is None and dstport is None:
            try:
                (src, srcport), (dst, dstport) = src, srcport
            except (ValueError, TypeError) as err:
                raise ValueError("Unable to coerce endpoints: " + str(err))
        func(self, src.to_basic_block(), srcport, dst.to_basic_block(), dstport)

    return wrapped


# This makes a 'has-a' relationship to look like an 'is-a' one.
#
# It allows Python classes to subclass this one, while passing through
# method calls to the C++ class shared pointer from SWIG.
#
# It also allows us to intercept method calls if needed
#
class hier_block2(object):
    """
    Subclass this to create a python hierarchical block.

    This is a python wrapper around the C++ hierarchical block implementation.
    Provides convenience functions and allows proper Python subclassing.

    A hierarchical block is a block made of other blocks. Its constructor
    makes the inner blocks and connects them, to each other and, with
    'self' as an endpoint, to the inputs and outputs of the hierarchical
    block itself. The block is then used like any other block:

        >>> class scale(gr.sync_block):
        ...     def __init__(self, factor):
        ...         gr.sync_block.__init__(self, "scale", [numpy.float32], [numpy.float32])
        ...         self.factor = factor
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = self.factor * input_items[0]
        ...         return len(output_items[0])
        >>> class scale_twice(gr.hier_block2):
        ...     def __init__(self, factor):
        ...         gr.hier_block2.__init__(self, "scale_twice",
        ...                                 gr.io_signature(1, 1, gr.sizeof_float),
        ...                                 gr.io_signature(1, 1, gr.sizeof_float))
        ...         self.first = scale(factor)
        ...         self.second = scale(factor)
        ...         self.connect(self, self.first, self.second, self)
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
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, 2, 3]), scale_twice(3), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [9.0, 18.0, 27.0]
        >>> print(blk)
        Python hierarchical block scale_twice

    The public methods of the C++ hierarchical block are made attributes of
    the object when it is created, so they can be called on it: name(),
    symbol_name(), unique_id(), input_signature(), output_signature(),
    to_basic_block(), disconnect_all(), lock(), unlock(),
    message_port_register_in() and the other message port methods,
    set_processor_affinity(), set_min_output_buffer(),
    set_max_output_buffer(), set_log_level() and more. A method that a
    subclass defines under one of these names is kept.

        >>> blk.name()
        'scale_twice'
        >>> blk.input_signature().sizeof_stream_item(0)
        4

    connect(), disconnect(), msg_connect() and msg_disconnect() are defined
    here; they take Python blocks and the endpoint forms described in their
    docstrings.

    Attributes:

    logger (gr.logger): a logger named after the block.
    """

    def __init__(self, name: str, input_signature, output_signature, underlying_impl=None):
        """
        Create a hierarchical block with a given name and I/O signatures.

        Wrap the methods of the underlying C++ `hier_block_pb` in an impl
        object, and add the methods of that to this object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        Args:

        name (str): block name, returned by name().

        input_signature (gr.io_signature): number and item sizes of the
        stream inputs.

        output_signature (gr.io_signature): number and item sizes of the
        stream outputs.

        underlying_impl: the C++ block to wrap in place of a new
        hierarchical block; top_block uses it, and then the signatures are
        not used.

        The signatures are gr.io_signature objects, made from the minimum
        and maximum number of ports and the size of an item in bytes. None,
        gr.py_io_signature objects and lists of numpy types are not
        accepted here. A block without stream inputs or outputs is given
        gr.io_signature(0, 0, 0):

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0),
            ...                      gr.io_signature(2, 2, gr.sizeof_gr_complex))
            >>> blk.output_signature().max_streams()
            2
            >>> blk.output_signature().sizeof_stream_item(0)
            8
        """
        self._impl = underlying_impl or hier_block2_pb(name, input_signature, output_signature)
        self.logger = logger(f"Py Hier Blk {name}")
        self._forward_impl_members()

    def _forward_impl_members(self):
        """
        Make all public-facing function of the underlying hier block implementation available as members.

        Does not take the __getattr__ route, as that doesn't permit autocompletion to work.
        """
        for member in dir(self._impl):
            # can't necessarily use hasattr on an object that hasn't finished going through the __init__ chain
            if member.startswith("_") or member in dir(self):
                continue
            setattr(self, member, getattr(self._impl, member))

    def __repr__(self):
        """
        Return a representation of the block useful for debugging

        It has the name and the address of the wrapped C++ object:

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            >>> repr(blk).split(" object ")[0]
            '<python hier block demo wrapping GNU Radio hier_block2_pb'
        """
        return f"<python hier block {self.name()} wrapping GNU Radio hier_block2_pb object {id(self._impl):x}>"

    def __str__(self):
        """
        Return a string representation useful for human-aimed printing

            >>> str(gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0)))
            'Python hierarchical block demo'
        """
        return f"Python hierarchical block {self.name()}"

    # FIXME: these should really be implemented
    # in the original C++ class (gr_hier_block2), then they would all be inherited here

    @_multiple_endpoints
    def connect(self, *args):
        """
        Connect two or more block endpoints.  An endpoint is either a (block, port)
        tuple or a block instance.  In the latter case, the port number is assumed
        to be zero.

        To connect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If multiple arguments are provided, connect will attempt to wire them in series,
        interpreting the endpoints as inputs or outputs as appropriate.

        The blocks of these examples only have ports, they do no work:

            >>> src = gr.sync_block("src", None, [numpy.float32])
            >>> split = gr.sync_block("split", [numpy.float32], [numpy.float32, numpy.float32])
            >>> add = gr.sync_block("add", [numpy.float32, numpy.float32], [numpy.float32])
            >>> dst = gr.sync_block("dst", [numpy.float32], None)
            >>> tb = gr.top_block()

        Two blocks: output 0 of the first is connected to input 0 of the
        second. The second line says the same with (block, port) tuples.

            >>> tb.connect(src, split)
            >>> tb.disconnect((src, 0), (split, 0))

        A chain of blocks is connected in series, here src to split, split
        to add and add to dst:

            >>> tb.connect(src, split, add, dst)

        Other ports than 0 are given as (block, port) tuples. In a chain,
        the port number of an endpoint that has a block before and after
        it is used for its input and for its output.

            >>> tb.connect((split, 1), (add, 1))

        An output can be connected to several inputs, an input to one
        output only. With a single argument, a block that has no stream
        ports is added to the flowgraph without connecting it:

            >>> control = gr.basic_block("control", None, None)
            >>> tb.connect(control)

        A ValueError is raised if there are no arguments, if the arguments
        cannot be used as endpoints, if a port number is too large, if the
        item sizes of the two ports differ and if the input is already
        connected. That every port of a block is connected is checked when
        the flowgraph is started.

            >>> tb.connect()
            Traceback (most recent call last):
                ...
            ValueError: At least one block required for connect
            >>> tb.connect("src", "dst")
            Traceback (most recent call last):
                ...
            ValueError: Unable to coerce endpoints: 'str' object has no attribute 'to_basic_block'
            >>> tb.connect(add, (dst, 1))
            Traceback (most recent call last):
                ...
            ValueError: port number 1 exceeds max of 0

        Connecting a block written in Python does not keep its Python
        object alive: keep a reference to it, in a variable or an attribute,
        for as long as the flowgraph is used.

        See the docstring of the class for a flowgraph that runs, and for
        connections to 'self' in a hierarchical block.
        """
        self.primitive_connect(*args)

    @_multiple_endpoints
    def disconnect(self, *args):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.

        The arguments are those of connect(): blocks, (block, port) tuples,
        a chain of them, or a single block that was added on its own. A
        ValueError is raised for a connection that does not exist.

            >>> src = gr.sync_block("src", None, [numpy.float32])
            >>> mid = gr.sync_block("mid", [numpy.float32], [numpy.float32])
            >>> dst = gr.sync_block("dst", [numpy.float32], None)
            >>> tb = gr.top_block()
            >>> tb.connect(src, mid, dst)
            >>> tb.disconnect(mid, dst)
            >>> tb.disconnect((src, 0), (mid, 0))
            >>> tb.connect(src, mid, dst)
            >>> tb.disconnect(src, mid, dst)
            >>> tb.disconnect()
            Traceback (most recent call last):
                ...
            ValueError: At least one block required for disconnect

        disconnect_all() removes all connections at once. To change the
        connections of a flowgraph that is running, see top_block.unlock().
        """
        self.primitive_disconnect(*args)

    @_optional_endpoints
    def msg_connect(self, *args):
        """
        Connect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)

        The call forms are msg_connect(src, srcport, dst, dstport) and
        msg_connect((src, srcport), (dst, dstport)), where src is the block
        with the message output port and dst the one with the message input
        port. The two port names are given both as str, or both as PMT
        symbols. An output port can be connected to several input ports,
        and an input port to several output ports.

            >>> class receiver(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "receiver", None, None)
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle)
            ...         self.messages = []
            ...     def handle(self, msg):
            ...         self.messages.append(pmt.to_python(msg))
            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> rx = receiver()
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", rx, "in")
            >>> tb.start()
            >>> tx.message_port_pub(pmt.intern("out"), pmt.to_pmt("hello"))
            >>> while not rx.messages:      # the handler runs in the thread of the block
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> rx.messages
            ['hello']

        The two-argument form, and what is raised for a port that a block
        does not have:

            >>> other = receiver()
            >>> tb.msg_connect((tx, "out"), (other, "in"))
            >>> tb.msg_connect(tx, "nope", other, "in")
            Traceback (most recent call last):
                ...
            ValueError: invalid msg port in connect() or disconnect()

        In a hierarchical block, 'self' with a port registered by
        message_port_register_hier_in() or message_port_register_hier_out()
        connects a message port of the hierarchical block to one of an
        inner block; see message_port_register_hier_in().
        """
        self.primitive_msg_connect(*args)

    @_optional_endpoints
    def msg_disconnect(self, *args):
        """
        Disconnect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)

        The arguments are those of msg_connect(). A RuntimeError is raised
        for a connection that does not exist.

            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> rx = gr.basic_block("receiver", None, None)
            >>> rx.message_port_register_in(pmt.intern("in"))
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", rx, "in")
            >>> tb.msg_disconnect(tx, "out", rx, "in")
            >>> tb.msg_connect((tx, "out"), (rx, "in"))
            >>> tb.msg_disconnect((tx, "out"), (rx, "in"))
            >>> tb.msg_disconnect(tx, "out", rx, "in")
            Traceback (most recent call last):
                ...
            RuntimeError: disconnect called on non-connected edge!
        """
        self.primitive_msg_disconnect(*args)

    def message_port_register_hier_in(self, portname):
        """
        Register a message port for this hier block

        This makes a message input port of the hierarchical block. It
        is connected to the message input ports of inner blocks with
        msg_connect(self, portname, block, port). The name is a str; a
        ValueError is raised if the port is already registered.

            >>> class counter(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "counter", None, None)
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.message_port_register_out(pmt.intern("out"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle)
            ...         self.count = 0
            ...     def handle(self, msg):
            ...         self.count += 1
            ...         self.message_port_pub(pmt.intern("out"), pmt.to_pmt(self.count))
            >>> class counting(gr.hier_block2):
            ...     def __init__(self):
            ...         gr.hier_block2.__init__(self, "counting", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            ...         self.message_port_register_hier_in("in")
            ...         self.message_port_register_hier_out("count")
            ...         self.inner = counter()
            ...         self.msg_connect(self, "in", self.inner, "in")
            ...         self.msg_connect(self.inner, "out", self, "count")
            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> blk, last = counting(), counter()
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", blk, "in")
            >>> tb.msg_connect(blk, "count", last, "in")
            >>> tb.start()
            >>> tx.message_port_pub(pmt.intern("out"), pmt.intern("a message"))
            >>> while last.count == 0:
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> blk.inner.count, last.count
            (1, 1)
            >>> blk.message_port_register_hier_in("in")
            Traceback (most recent call last):
                ...
            ValueError: hier msg in port by this name already registered
        """
        self.primitive_message_port_register_hier_in(pmt.intern(portname))

    def message_port_register_hier_out(self, portname):
        """
        Register a message port for this hier block

        This makes a message output port of the hierarchical block. The
        message output ports of inner blocks are connected to it with
        msg_connect(block, port, self, portname). The name is a str. See
        message_port_register_hier_in() for an example.

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            >>> blk.message_port_register_hier_out("out")
            >>> blk.message_port_is_hier_out(pmt.intern("out"))
            True
        """
        self.primitive_message_port_register_hier_out(pmt.intern(portname))

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph(self._impl)
