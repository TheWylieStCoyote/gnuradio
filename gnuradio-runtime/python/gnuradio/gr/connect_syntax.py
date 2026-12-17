#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#
"""
block[port] and >>: a shorter way to write the endpoints given to
connect() and disconnect() of a hier or top block.

    tb.connect(src >> filt >> sink)
    tb.connect(src[1] >> (adder, 1))
    tb.connect(src["iq"] >> det["samples"] >> snk)
    tb.disconnect(src >> filt)

block[n] and block["name"] make a block_port, which is the tuple
(block, n); a >> b makes a chain, which only lists endpoints.

Neither connects anything. A chain that is not passed to connect() has
no effect, so a line reading only `src >> sink` does nothing.

A complete flowgraph, with a source whose output is called "out":

    >>> import numpy
    >>> from gnuradio import gr
    >>> class ramp(gr.sync_block):
    ...     def __init__(self, n):
    ...         gr.sync_block.__init__(self, "ramp", None, {"out": numpy.float32})
    ...         self.left = n
    ...     def work(self, input_items, output_items):
    ...         n = min(self.left, len(output_items[0]))
    ...         output_items[0][:n] = self.nitems_written(0) + numpy.arange(n)
    ...         self.left -= n
    ...         return n or -1
    >>> class double(gr.sync_block):
    ...     def __init__(self):
    ...         gr.sync_block.__init__(self, "double", [numpy.float32], [numpy.float32])
    ...     def work(self, input_items, output_items):
    ...         output_items[0][:] = 2 * input_items[0]
    ...         return len(output_items[0])
    >>> class keep(gr.sync_block):
    ...     def __init__(self):
    ...         gr.sync_block.__init__(self, "keep", [numpy.float32], None)
    ...         self.data = []
    ...     def work(self, input_items, output_items):
    ...         self.data.extend(input_items[0].tolist())
    ...         return len(input_items[0])
    >>> tb = gr.top_block()
    >>> src, blk, snk = ramp(4), double(), keep()
    >>> src["out"]
    <gr.block_port ramp['out']>
    >>> chain = src["out"] >> blk >> snk
    >>> chain
    <gr.port_chain ramp['out'] >> double >> keep>
    >>> tb.connections()            # the chain connected nothing
    []
    >>> tb.connect(chain)
    >>> tb.run()
    >>> snk.data
    [0.0, 2.0, 4.0, 6.0]
    >>> tb.disconnect(chain)
"""

import operator as _operator

from .gr_python import basic_block as _cpp_basic_block


def _describe(point):
    """A short text for an endpoint: name, name[1] or name['iq']."""
    if isinstance(point, tuple):
        try:
            return "{}[{!r}]".format(_describe(point[0]), point[1])
        except IndexError:
            return repr(point)
    try:
        return str(point.name())
    except Exception:
        return type(point).__name__


class block_port(tuple):
    """
    One stream port of a block: what block[n] and block["name"] return.

    It is the tuple (block, port), so it can be used wherever connect()
    and disconnect() take a (block, port) tuple, and code that unpacks
    or indexes such a tuple works with it. The block and the port are
    also available as .block and .port.

    The port is a number, or the name of a stream port if the block has
    port names. Whether the block has that port is checked by connect(),
    which also decides if it is an input or an output: the source of a
    connection is an output, the destination an input. Slices and
    negative numbers are reserved and refused.

    Making a block_port connects nothing.

        >>> blk = gr.msg_block("demo")      # any block will do
        >>> port = blk[1]
        >>> port
        <gr.block_port demo[1]>
        >>> port == (blk, 1), port.block is blk, port.port
        (True, True, 1)
        >>> blk["iq"].port
        'iq'
        >>> blk[-1]
        Traceback (most recent call last):
            ...
        IndexError: demo[-1]: a port number cannot be negative
    """

    __slots__ = ()

    def __new__(cls, block, port):
        if not hasattr(block, 'to_basic_block'):
            raise TypeError("block_port: expected a block, got {}".format(type(block).__name__))
        if isinstance(port, slice):
            raise TypeError("{}[...]: a slice of ports is not supported; use one port number or port name".format(
                _describe(block)))
        if not isinstance(port, str):
            try:
                port = _operator.index(port)
            except TypeError:
                raise TypeError("{}[...]: a port is a number or a port name (str), not {}".format(
                    _describe(block), type(port).__name__)) from None
            if port < 0:
                raise IndexError("{}[{}]: a port number cannot be negative".format(_describe(block), port))
        return tuple.__new__(cls, (block, port))

    def __getnewargs__(self):
        """The arguments that make an equal block_port, for copy."""
        return tuple(self)

    block = property(_operator.itemgetter(0), doc="The block.")
    port = property(_operator.itemgetter(1), doc="The port: a number, or the name of a stream port.")

    def __repr__(self):
        """The name of the block and the port, as in <gr.block_port src[1]>."""
        return "<gr.block_port {}>".format(_describe(self))

    def __rshift__(self, other):
        """self >> other: the gr.port_chain of this port followed by other."""
        return _join(self, other)

    def __rrshift__(self, other):
        """other >> self, for an other without >> of its own, such as a (block, port) tuple."""
        return _join(other, self)


class port_chain(object):
    """
    A list of endpoints to connect in series: what a >> b returns.

        tb.connect(src >> filt >> sink)     # the same as tb.connect(src, filt, sink)
        tb.disconnect(src >> filt)

    Each side of >> is a block (its port 0), block[port], a (block,
    port) tuple or another chain. One side at least must be a block,
    block[port] or a chain: Python has no >> for two plain tuples. An
    adapter (gr.to_vector, gr.to_stream) counts as a block. A list is
    not an endpoint here: a list of endpoints is a fan (see connect())
    and is given to connect() as an argument, not to >>.

    A CHAIN CONNECTS NOTHING. It has an effect only when it is passed to
    connect() or disconnect() of a hier or top block, which read its
    endpoints as if they had been given one by one. A statement such as
    `src >> sink` on its own is valid Python and does nothing.

    A chain is not changed by >>, which makes a new one, so it can be
    kept and used again, for instance to disconnect what it connected.
    endpoints is the tuple of its endpoints.

        >>> a, b, c = gr.msg_block("a"), gr.msg_block("b"), gr.msg_block("c")
        >>> chain = a >> b[1] >> (c, 2)
        >>> chain
        <gr.port_chain a >> b[1] >> c[2]>
        >>> chain.endpoints == (a, (b, 1), (c, 2))
        True
        >>> (a >> b) >> c
        <gr.port_chain a >> b >> c>
        >>> a >> [b, c]
        Traceback (most recent call last):
            ...
        TypeError: unsupported operand type(s) for >>: 'msg_block' and 'list'
    """

    __slots__ = ('_endpoints',)

    def __init__(self, *endpoints):
        """
        Make a chain from two or more endpoints, each a block,
        block[port], a (block, port) tuple or a chain, whose endpoints
        are taken. This is what >> does.

            >>> a, b, c = gr.msg_block("a"), gr.msg_block("b"), gr.msg_block("c")
            >>> gr.port_chain(a, b >> c)
            <gr.port_chain a >> b >> c>
        """
        points = ()
        for point in endpoints:
            found = _endpoints_of(point)
            if found is None:
                raise TypeError("port_chain: {} is not a block, block[port], (block, port) or chain".format(
                    type(point).__name__))
            points += found
        if len(points) < 2:
            raise ValueError("port_chain: at least two endpoints are needed")
        self._endpoints = points

    @property
    def endpoints(self):
        """The endpoints, in order: blocks and (block, port) tuples."""
        return self._endpoints

    def __repr__(self):
        """The endpoints as they would be written with >>."""
        return "<gr.port_chain {}>".format(' >> '.join(_describe(point) for point in self._endpoints))

    def __rshift__(self, other):
        """self >> other: a new chain, this one followed by other."""
        return _join(self, other)

    def __rrshift__(self, other):
        """other >> self, for an other without >> of its own, such as a (block, port) tuple."""
        return _join(other, self)


def _endpoints_of(obj):
    """The endpoints that obj stands for as a tuple, or None if it is not something to connect."""
    if type(obj) is port_chain:
        return obj._endpoints
    if isinstance(obj, tuple):
        if len(obj) != 2 or not hasattr(obj[0], 'to_basic_block'):
            raise TypeError(">>: a tuple endpoint is (block, port), not {!r}".format(obj))
        return (obj,)
    if hasattr(obj, 'to_basic_block'):
        return (obj,)
    return None


def _join(left, right):
    left = _endpoints_of(left)
    right = _endpoints_of(right)
    if left is None or right is None:
        return NotImplemented
    joined = port_chain.__new__(port_chain)
    joined._endpoints = left + right
    return joined


def _getitem(self, port):
    """
    block[n] or block["name"]: stream port n, or the stream port called
    name, of this block, to give to connect() or disconnect() of a hier
    or top block. It is the tuple (block, port); see gr.block_port.

        tb.connect(src[1] >> (adder, 1))
        tb.connect(src["iq"], det["samples"])

    Nothing is connected or checked here: connect() tells whether the
    block has such a port.
    """
    return block_port(self, port)


def _rshift(self, other):
    """
    a >> b: a chain of endpoints to give to connect() or disconnect() of
    a hier or top block. It connects nothing by itself; see gr.port_chain.

        tb.connect(src >> filt >> sink)
    """
    return _join(self, other)


def _rrshift(self, other):
    """(block, port) >> self; see gr.port_chain."""
    return _join(other, self)


_getitem.__name__ = _getitem.__qualname__ = '__getitem__'
_rshift.__name__ = _rshift.__qualname__ = '__rshift__'
_rrshift.__name__ = _rrshift.__qualname__ = '__rrshift__'

# What the block classes get: the C++ blocks below, the Python blocks
# in gateway.py and the hier blocks in hier_block2.py. __getitem__
# without __iter__ would make iter(block) fall back to calling block[0],
# block[1], ... for ever, so iteration is switched off explicitly: a
# block stays not iterable.
_BLOCK_METHODS = {
    '__getitem__': _getitem,
    '__iter__': None,
    '__rshift__': _rshift,
    '__rrshift__': _rrshift,
}


class _sequence_view(object):
    __slots__ = ('_sequence',)

    def __init__(self, sequence):
        self._sequence = sequence

    def __getitem__(self, index):
        return self._sequence[index]


def _sequence_iter(self):
    # What iter() does for a class with __getitem__ and no __iter__.
    return iter(_sequence_view(self))


_sequence_iter.__name__ = _sequence_iter.__qualname__ = '__iter__'


def _keep_mixin_methods(cls):
    """
    Called for every new subclass of the Python block classes. Flowgraph
    classes are combined with containers, as in

        class app(gr.top_block, gr.pubsub.pubsub):    # pubsub is a dict

    where self["key"] and iteration belong to the dict. The methods
    above come first in the method resolution order, so where a class
    listed after the block class has its own, that one is put on the new
    class and the class behaves as if the block had none.
    """
    classes = [klass for klass in cls.__mro__ if klass is not object]
    shadowed = {}
    for name, ours in _BLOCK_METHODS.items():
        found = [klass.__dict__[name] for klass in classes if name in klass.__dict__]
        if name in cls.__dict__ or not found or not (found[0] is ours or found[0] is _unsubscriptable):
            continue
        theirs = [value for value in found if value is not ours and value is not _unsubscriptable]
        shadowed[name] = theirs[0] if theirs else None
    if shadowed.get('__getitem__') is not None and shadowed.get('__iter__', False) is None:
        # A sequence that iterates through its __getitem__ alone.
        shadowed['__iter__'] = _sequence_iter
    for name, value in shadowed.items():
        if value is not None:
            setattr(cls, name, value)


def _unsubscriptable(self, port):
    """A top block has no stream ports: tb[port] is the TypeError it always was."""
    raise TypeError("'{}' object is not subscriptable".format(type(self).__name__))


_unsubscriptable.__name__ = _unsubscriptable.__qualname__ = '__getitem__'

# C++ blocks: every block class of the bindings derives from this one.
for _name, _value in _BLOCK_METHODS.items():
    setattr(_cpp_basic_block, _name, _value)
del _name, _value
