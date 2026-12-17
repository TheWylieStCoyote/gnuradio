#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Adapters for connect(): gr.to_vector(n) and gr.to_stream(), gr.reshape(
shape) and gr.flatten(), gr.transpose(*axes) and gr.moveaxis(source,
destination).

An adapter is written between two endpoints of a connect() chain and
takes what it needs to know from its neighbours when the connection is
made. gr.to_vector and gr.to_stream become one gr-blocks conversion
block; gr-blocks is imported at that moment, not when this package is
loaded. gr.transpose and gr.moveaxis become a small Python block of the
runtime that copies every item with its axes in another order.
gr.reshape and gr.flatten become nothing: they say with what shape the
items are read, which moves no data, and their two neighbours are
connected to each other.

    >>> gr.to_vector(1024), gr.transpose(1, 0)
    (<gr.to_vector(1024), unresolved: not used in connect() yet>, \
<gr.transpose(1, 0), unresolved: not used in connect() yet>)
    >>> gr.reshape((4, 8))
    <gr.reshape((4, 8)): declares the shape of the items in connect(), no block>
"""

import importlib as _importlib

import numpy as _numpy

from . import connect_syntax as _connect_syntax
from .gateway import sync_block as _sync_block


def _index(value):
    """value as an int if it is an integer number, else None."""
    if isinstance(value, (bool, type)) or not hasattr(value, '__index__'):
        return None
    try:
        return int(value)
    except Exception:
        return None


def _item_size(item, what):
    """
    The explicit item argument of an adapter as (bytes, text); (None,
    None) if it was not given. An int is a size in bytes, anything else
    is taken as a numpy type.
    """
    if item is None:
        return None, None
    if isinstance(item, bool):
        raise TypeError("{}: the item is a numpy type or a size in bytes, not {!r}".format(what, item))
    size = _index(item)
    if size is not None:
        if size < 1:
            raise ValueError("{}: the item size in bytes must be at least 1, not {}".format(what, size))
        return size, str(size)
    try:
        dtype = _numpy.dtype(item)
    except Exception:
        raise TypeError("{}: the item is a numpy type or a size in bytes, not {!r}".format(what, item)) from None
    if dtype.hasobject or dtype.itemsize < 1:
        raise ValueError("{}: {!r} cannot be the item of a stream".format(what, item))
    if dtype.names is None and not dtype.shape:
        text = 'numpy.' + dtype.name
    else:
        text = repr(dtype)
    return dtype.itemsize, text


class _adapter(object):
    """
    Common part of gr.to_vector and gr.to_stream: a place holder in a
    connect() chain that becomes one block when the connection is made.
    """
    # the gr-blocks block this adapter stands for, and how it reads
    _blocks_name = None
    _block = None
    _made = None
    # what it takes from its neighbours, for the error messages
    _takes = 'item size'

    @property
    def block(self):
        """
        The gr-blocks block this adapter became when it was used in
        connect(); None before that.
        """
        return self._block

    @property
    def resolved(self):
        """True once the adapter was used in connect() and is a block."""
        return self._block is not None

    def _call_text(self):
        raise NotImplementedError

    def _not_yet(self):
        return ("{} is not a block yet: it becomes one when it is used between two endpoints in connect(), "
                "as in tb.connect(src, {}, dst)".format(self._call_text(), self._call_text()))

    def to_basic_block(self):
        """
        The basic_block of the block this adapter became, so that the
        adapter is accepted where a block is. RuntimeError before the
        adapter was used in connect().
        """
        if self._block is None:
            raise RuntimeError(self._not_yet())
        return self._block.to_basic_block()

    def __getattr__(self, name):
        # Only reached for names this object does not have: once it is
        # a block, the public members of that block (name(), alias(),
        # input_signature(), ...)
        if name.startswith('_'):
            raise AttributeError("'{}' object has no attribute '{}'".format(type(self).__name__, name))
        block = self._block
        if block is None:
            raise AttributeError("'{}' object has no attribute '{}': {}".format(
                type(self).__name__, name, self._not_yet()))
        return getattr(block, name)

    # An adapter can be written in a chain made with >>, as in
    # tb.connect(src >> gr.to_vector(1024) >> fft); see connect_syntax.py.
    __rshift__ = _connect_syntax._rshift
    __rrshift__ = _connect_syntax._rrshift

    def __repr__(self):
        if self._block is None:
            return '<{}, unresolved: not used in connect() yet>'.format(self._call_text())
        return '<{}, resolved: blocks.{}({}, {})>'.format(self._call_text(), self._blocks_name, *self._made)

    def _sizes(self, func_name, upstream, downstream):
        """
        The (itemsize, n) of the gr-blocks block for this adapter
        between the two given gr.stream_port objects. ValueError if the
        sizes do not fit.
        """
        raise NotImplementedError

    def _make(self, func_name, upstream, downstream, made):
        """
        The gr-blocks block for this adapter between the two given
        gr.stream_port objects; made is the (itemsize, n) that _sizes
        gave for them. Nothing is changed in the adapter. ImportError
        without gr-blocks.
        """
        try:
            blocks = _importlib.import_module('gnuradio.blocks')
        except ImportError as err:
            raise ImportError(
                "{}: {} needs gr-blocks (the Python module gnuradio.blocks, for blocks.{}), which cannot be "
                "imported: {}. It was to connect {} to {}".format(
                    func_name, self._call_text(), self._blocks_name, err, upstream._port_text(),
                    downstream._port_text()), name='gnuradio.blocks') from err
        return getattr(blocks, self._blocks_name)(*made)


def _is_text(port):
    return port._type_text(True, True)


class to_vector(_adapter):
    """
    In a connect() chain: join every n items of the output before it
    into one vector for the input after it.

        tb.connect(src, gr.to_vector(1024), fft, gr.to_stream(), sink)

    gr.to_vector(n) stands for blocks.stream_to_vector(itemsize, n), with
    the item size of the output it is connected to. That size is always
    known, so nothing else is needed. item, a numpy type or a size in
    bytes, may be given to state what one input item is; it must then be
    the size of the upstream items. If the upstream items are vectors
    themselves, n of them are joined into a longer one.

    n may be a shape of two or more dimensions, gr.to_vector((4, 8)):
    4 * 8 items of the stream become one item, of which the input after
    it sees 4 rows of 8 (C order, see gr.vector). The block is the same
    as for gr.to_vector(32); the shape says what is meant and is
    compared with the shape that the input after it declares, if it is a
    Python block with a shape of more than one dimension (ValueError if
    they differ). A shape of one dimension is the number itself.

    Nothing is inserted automatically: the adapter is written where the
    conversion is wanted, between two endpoints. When connect() is
    called the adapter becomes one block, made by gr-blocks, which is
    imported at that moment (ImportError if it is not installed). The
    sizes are checked against both neighbours and all errors are raised
    before anything is connected.

    Afterwards the adapter stands for that block: `block` is the
    blocks.stream_to_vector, `resolved` is True, and the same adapter
    object may be given wherever a block is accepted, as in
    `tb.disconnect(src, adapter, fft)`. One adapter is one block: it
    cannot be used at two places before it is resolved. An adapter
    cannot be the first or the last endpoint, two new adapters cannot be
    neighbours, and (adapter, 0) is the only tuple form. Inside a hier
    block `self.connect(self, gr.to_vector(64), blk)` takes the size
    from the signature of the hier block.

    An adapter can also be an element of a chain made with >>:
    `tb.connect(src >> gr.to_vector(1024) >> fft)`.

    Before it is used in connect() the adapter is not a block yet:

        >>> adapter = gr.to_vector(1024)
        >>> adapter
        <gr.to_vector(1024), unresolved: not used in connect() yet>
        >>> adapter.n, adapter.resolved, adapter.block
        (1024, False, None)
        >>> gr.to_vector(1024, numpy.complex64)
        <gr.to_vector(1024, numpy.complex64), unresolved: not used in connect() yet>
        >>> adapter = gr.to_vector((4, 8))
        >>> adapter.n, adapter.shape
        (32, (4, 8))
    """
    _blocks_name = 'stream_to_vector'

    def __init__(self, n, item=None):
        """
        n (int): the number of upstream items in one vector, at least 1;
        or a tuple of two or more ints, the shape of one vector.
        item: optional, a numpy type or a size in bytes: what one
        upstream item is.

            >>> gr.to_vector(0)
            Traceback (most recent call last):
                ...
            ValueError: gr.to_vector(n): n must be at least 1, not 0
        """
        self._n = _index(n)
        self._shape = None
        if self._n is None and isinstance(n, tuple) and len(n) > 1:
            self._shape = _shape_of(n, 'gr.to_vector(n)')
            self._n = _count(self._shape)
        if self._n is None:
            raise TypeError("gr.to_vector(n): n is the number of items in one vector, an int, not {!r}".format(n))
        if self._n < 1:
            raise ValueError("gr.to_vector(n): n must be at least 1, not {}".format(self._n))
        self._itemsize, self._item_text = _item_size(item, 'gr.to_vector(n, item)')

    n = property(lambda self: self._n, doc="The number of upstream items in one vector.")
    shape = property(lambda self: (self._n,) if self._shape is None else self._shape,
                     doc="The shape that was given for one vector, a tuple; (n,) if a number was given.")

    def _call_text(self):
        n = self._n if self._shape is None else self._shape
        if self._item_text is None:
            return 'gr.to_vector({})'.format(n)
        return 'gr.to_vector({}, {})'.format(n, self._item_text)

    def _sizes(self, func_name, upstream, downstream):
        itemsize = upstream.itemsize
        if self._itemsize is not None and self._itemsize != itemsize:
            raise ValueError("{}: {} was given items of {} bytes, but it follows {}, which is {}".format(
                func_name, self._call_text(), self._itemsize, upstream._port_text(), _is_text(upstream)))
        if downstream.itemsize != itemsize * self._n:
            raise ValueError(
                "{}: {} after {}, which is {}, makes items of {} bytes ({} x {}), but {} expects {}".format(
                    func_name, self._call_text(), upstream._port_text(), _is_text(upstream), itemsize * self._n,
                    self._n, itemsize, downstream._port_text(), _is_text(downstream)))
        if self._shape is not None and downstream.dtype is not None and len(downstream.shape) > 1:
            # A shape was given, and the input declares one: of as many
            # samples, or it is not a shape of the upstream items
            shape = self._shape + (upstream.shape if upstream.dtype is not None else ())
            if shape != downstream.shape and _count(shape) == downstream.vlen:
                raise ValueError("{}: {} after {}, which is {}, makes items of shape {}, but {} expects {}".format(
                    func_name, self._call_text(), upstream._port_text(), _is_text(upstream), shape,
                    downstream._port_text(), _is_text(downstream)))
        return itemsize, self._n


class to_stream(_adapter):
    """
    In a connect() chain: split every vector of the output before it
    into its elements for the input after it.

        tb.connect(src, gr.to_vector(1024), fft, gr.to_stream(), sink)

    gr.to_stream() stands for blocks.vector_to_stream(element_size, n).
    The upstream item is the whole vector. The size of one element is,
    in this order: item, if given (a numpy type or a size in bytes); the
    sample type of the upstream output if that is known, which it is for
    Python blocks; otherwise the item size of the input after it. n is
    the vector size divided by the element size, which must divide
    evenly. To split into shorter vectors instead of single samples,
    give the size of one piece: gr.to_stream(8 * 64).

    See gr.to_vector for how an adapter becomes a block in connect(),
    what `block` and `resolved` are, and where an adapter may be used.

        >>> adapter = gr.to_stream()
        >>> adapter
        <gr.to_stream(), unresolved: not used in connect() yet>
        >>> adapter.resolved
        False
    """
    _blocks_name = 'vector_to_stream'

    def __init__(self, item=None):
        """
        item: optional, a numpy type or a size in bytes: what one element
        of the upstream vector is.

            >>> gr.to_stream(numpy.float32)
            <gr.to_stream(numpy.float32), unresolved: not used in connect() yet>
        """
        self._itemsize, self._item_text = _item_size(item, 'gr.to_stream(item)')

    def _call_text(self):
        return 'gr.to_stream({})'.format('' if self._item_text is None else self._item_text)

    def _sizes(self, func_name, upstream, downstream):
        total = upstream.itemsize
        if self._itemsize is not None:
            element, source = self._itemsize, 'as given'
        elif upstream.dtype is not None:
            element, source = upstream.dtype.itemsize, 'one {}'.format(upstream._type_text().split(' x ')[0])
        else:
            element, source = downstream.itemsize, None
        if total % element:
            if source is None:
                raise ValueError(
                    "{}: {} is between {}, which is {}, and {}, which expects {}: {} bytes are not a whole "
                    "number of items of {} bytes. If the sizes are right, the element type or size must be "
                    "given, as in gr.to_stream(numpy.complex64) or gr.to_stream(8)".format(
                        func_name, self._call_text(), upstream._port_text(), _is_text(upstream),
                        downstream._port_text(), _is_text(downstream), total, element))
            raise ValueError(
                "{}: {} follows {}, which is {}: {} bytes are not a whole number of elements of {} "
                "bytes".format(func_name, self._call_text(), upstream._port_text(), _is_text(upstream), total,
                               element))
        if downstream.itemsize != element:
            hint = ''
            if self._itemsize is None and total % downstream.itemsize == 0:
                hint = ". To split each item into pieces of {0} bytes, give the size: gr.to_stream({0})".format(
                    downstream.itemsize)
            raise ValueError(
                "{}: {} after {}, which is {}, makes items of {} bytes ({}), but {} expects {}{}".format(
                    func_name, self._call_text(), upstream._port_text(), _is_text(upstream), element, source,
                    downstream._port_text(), _is_text(downstream), hint))
        return element, total // element


def _shape_of(value, what, inferred=False):
    """
    A shape given to an adapter as a tuple of ints: a tuple or list of
    dimensions, or one int. Every dimension is at least 1; with
    inferred, one of them may be -1.
    """
    dims = (value,) if _index(value) is not None else value
    if not isinstance(dims, (tuple, list)):
        raise TypeError("{}: the shape is a tuple of ints, as in (4, 8), not {!r}".format(what, value))
    if not dims:
        raise ValueError("{}: the shape must have at least one dimension".format(what))
    shape = tuple(_index(n) for n in dims)
    for n, given in zip(shape, dims):
        if n is None:
            raise TypeError("{}: every dimension of the shape is an int, not {!r}".format(what, given))
        if n < 1 and not (inferred and n == -1):
            raise ValueError("{}: every dimension of the shape must be at least 1{}, not {}".format(
                what, ' (or -1 for the one to work out)' if inferred else '', n))
    if shape.count(-1) > 1:
        raise ValueError("{}: only one dimension of the shape can be -1, not {} of {!r}".format(
            what, shape.count(-1), shape))
    return shape


def _count(shape):
    """The number of elements of a shape, without a dimension of -1."""
    count = 1
    for n in shape:
        if n != -1:
            count *= n
    return count


class _declaration(_adapter):
    """
    Common part of gr.reshape and gr.flatten: an adapter that says what
    shape the items between its two neighbours have. It never becomes a
    block: connect() checks it, leaves it out and connects the two
    neighbours to each other.
    """

    def _not_yet(self):
        return ("{0} is not a block and does not become one: it only says, between two endpoints in connect(), "
                "what shape the items have, as in tb.connect(src, {0}, dst), where src is connected to "
                "dst".format(self._call_text()))

    def __repr__(self):
        return '<{}: declares the shape of the items in connect(), no block>'.format(self._call_text())

    def _declare(self, func_name, upstream, downstream):
        """
        Check this declaration between the two given gr.stream_port
        objects (downstream is None if what follows takes its items as
        they are declared here) and return the upstream port as it is
        to be seen from now on: with the declared shape. ValueError if
        the shape does not fit.
        """
        text = self._call_text()
        if downstream is not None and downstream.itemsize != upstream.itemsize:
            raise ValueError(
                "{}: {} changes the shape of the items, not their size, but {} is {} and {} expects {}".format(
                    func_name, text, upstream._port_text(), _is_text(upstream), downstream._port_text(),
                    _is_text(downstream)))
        # What one element is: known from a Python block on either side
        if upstream.dtype is not None:
            element, count = upstream.dtype, upstream.vlen
        elif downstream is not None and downstream.dtype is not None:
            element, count = downstream.dtype, downstream.vlen
        else:
            element, count = None, None
        shape, known = self._shape, _count(self._shape)
        if count is not None:
            if -1 in shape:
                if count % known:
                    raise ValueError(
                        "{}: {} does not fit {}, which is {}: the {} elements of an item of shape {} cannot be "
                        "arranged as {}".format(func_name, text, upstream._port_text(), _is_text(upstream), count,
                                                upstream.shape if upstream.dtype is not None else downstream.shape,
                                                shape))
                shape = tuple(count // known if n == -1 else n for n in shape)
            elif known != count:
                raise ValueError(
                    "{}: {} does not fit {}, which is {}: an item of shape {} has {} elements, one of shape {} "
                    "has {}".format(func_name, text, upstream._port_text(), _is_text(upstream),
                                    upstream.shape if upstream.dtype is not None else downstream.shape, count,
                                    shape, known))
        elif upstream.itemsize % known:
            raise ValueError(
                "{}: {} does not fit {}, which is {}: that is not a whole number of bytes for each of the {} "
                "elements of the shape".format(func_name, text, upstream._port_text(), _is_text(upstream), known))
        elif -1 in shape:
            # Bytes only on both sides, and a dimension to work out:
            # nothing says how large an element is
            if downstream is None:
                raise ValueError(
                    "{}: {} cannot work out the dimension given as -1: of {} only the size of an item is known "
                    "({} bytes), not that of one element. Give the whole shape".format(
                        func_name, text, upstream._port_text(), upstream.itemsize))
            shape = None
        else:
            element = _numpy.dtype('V{}'.format(upstream.itemsize // known))
        if shape is not None and downstream is not None and downstream.dtype is not None:
            expected = downstream.shape or (1,)
            if shape != expected:
                raise ValueError(
                    "{}: {} after {}, which is {}, declares items of shape {}, but {} expects {}{}".format(
                        func_name, text, upstream._port_text(), _is_text(upstream), shape,
                        downstream._port_text(), _is_text(downstream),
                        ". For that, the adapter is {}".format(
                            'gr.flatten()' if len(expected) == 1 else 'gr.reshape({})'.format(expected))))
        return type(upstream)(upstream.block, upstream.direction, upstream.index, upstream.name, upstream.itemsize,
                              None if shape is None else _numpy.dtype((element, shape)))


class reshape(_declaration):
    """
    In a connect() chain: say that the items of the output before it are
    to be read with the given shape by the input after it.

        tb.connect(src, gr.reshape((4, 8)), blk)

    The stream carries the bytes of an item; its shape is what a Python
    block declares for a port (gr.vector, gr.matrix, gr.tensor). Reading
    an item with another shape of as many elements moves nothing: the
    elements keep their order (C order, the last axis varies fastest,
    see gr.vector). So gr.reshape INSERTS NO BLOCK and costs nothing
    when the flowgraph runs. connect() checks it, leaves it out and
    connects the two neighbours to each other, which is what
    connections() and blocks() then list, and what
    `tb.disconnect(src, blk)` undoes. disconnect() also takes what
    connect() was given, `tb.disconnect(src, gr.reshape((4, 8)), blk)`.
    The adapter is not an endpoint and never stands for a block: its
    `block` is None and `resolved` is False, before and after.

    What it is for: connect() warns (gr.PortTypeWarning) when two Python
    blocks are connected that both declare a shape of more than one
    dimension, and not the same one. gr.reshape says that this is
    meant, for that one connection, and is checked instead:

    - the number of elements must be that of the upstream item;
    - the shape must be the one the input after it declares.

    Both are a ValueError that names the two shapes, raised before
    anything is connected. One dimension may be -1 and is then worked
    out from the number of elements, as in numpy. Where a side is a C++
    block, of which only the item size is known, the check is made with
    what is known, and never fails for the lack of it.

    A reshape goes between two endpoints, not first or last, and not in
    a list of endpoints. It can stand next to an adapter that becomes a
    block, to say what that one is given or what it makes:
    `tb.connect(cpp_src, gr.reshape((4, 8)), gr.transpose(1, 0), blk)`,
    where the transpose gets its shape from the reshape. It can be an
    element of a chain made with >>, and one object can be used in any
    number of connections.

    It only changes how the items are read. To move the elements, use
    gr.transpose; to join items of a stream into vectors, gr.to_vector.

        >>> class ports(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> src = ports("src", None, [gr.vector(numpy.float32, 32)])
        >>> rows = ports("rows", [gr.matrix(numpy.float32, 4, 8)], [gr.matrix(numpy.float32, 4, 8)])
        >>> cols = ports("cols", [gr.matrix(numpy.float32, 8, 4)], None)
        >>> tb = gr.top_block()
        >>> tb.connect(src, gr.reshape((4, 8)), rows, gr.reshape((8, -1)), cols)
        >>> tb.blocks() == [src, rows, cols]
        True
        >>> gr.reshape((4, 8))
        <gr.reshape((4, 8)): declares the shape of the items in connect(), no block>
        >>> tb.disconnect(rows, cols)
        >>> tb.connect(rows, gr.reshape((2, 8)), cols)
        Traceback (most recent call last):
            ...
        ValueError: connect: gr.reshape((2, 8)) does not fit output 0 of ports 'rows', which is float32 x (4, 8) \
(128 bytes per item): an item of shape (4, 8) has 32 elements, one of shape (2, 8) has 16
    """

    def __init__(self, *shape):
        """
        shape: the shape of one item, a tuple of ints as in
        gr.reshape((4, 8)), or the ints themselves, gr.reshape(4, 8).
        Each is at least 1; one may be -1.

            >>> gr.reshape(4, -1).shape
            (4, -1)
            >>> gr.reshape((4, 0))
            Traceback (most recent call last):
                ...
            ValueError: gr.reshape(shape): every dimension of the shape must be at least 1 (or -1 for the one \
to work out), not 0
        """
        if not shape:
            raise TypeError("gr.reshape(shape): the shape is missing, as in gr.reshape((4, 8))")
        self._shape = _shape_of(shape[0] if len(shape) == 1 else shape, 'gr.reshape(shape)', True)

    shape = property(lambda self: self._shape, doc="The shape as given, a tuple; -1 for a dimension to work out.")

    def _call_text(self):
        return 'gr.reshape({})'.format(self._shape)


class flatten(_declaration):
    """
    In a connect() chain: say that the items of the output before it,
    of any shape, are to be read as plain vectors by the input after it.

        tb.connect(blk, gr.flatten(), sink)

    This is gr.reshape((-1,)): no block is inserted and nothing is
    moved; the elements of an item are in C order (the last axis varies
    fastest, see gr.vector), which is the order of the vector. See
    gr.reshape for how connect() treats it. connect() does not warn
    about a shape that is connected to a plain vector, so gr.flatten is
    not needed to silence anything: it is written to say what is meant,
    and it is checked: the input after it must take a plain vector (or,
    for items of one element, a stream) of the same size.

        >>> class ports(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> blk = ports("blk", None, [gr.matrix(numpy.float32, 4, 8)])
        >>> sink = ports("sink", [gr.vector(numpy.float32, 32)], None)
        >>> tb = gr.top_block()
        >>> tb.connect(blk, gr.flatten(), sink)
        >>> tb.connections() == [(blk, 0, sink, 0)]
        True
        >>> gr.flatten()
        <gr.flatten(): declares the shape of the items in connect(), no block>
    """
    _shape = (-1,)

    def _call_text(self):
        return 'gr.flatten()'


class _transpose_block(_sync_block):
    """
    The block of gr.transpose and gr.moveaxis: items of dtype and shape
    in, the same items with their axes in the order axes out.
    """

    def __init__(self, dtype, shape, axes):
        _sync_block.__init__(self, 'transpose', in_sig=[_numpy.dtype((dtype, shape))],
                             out_sig=[_numpy.dtype((dtype, tuple(shape[axis] for axis in axes)))])
        # axis 0 of what work gets is the items
        self._gr_axes = (0,) + tuple(axis + 1 for axis in axes)

    def work(self, input_items, output_items):
        output_items[0][...] = input_items[0].transpose(self._gr_axes)
        return len(output_items[0])


# how it reads in messages that name the block by its class
_transpose_block.__name__ = _transpose_block.__qualname__ = 'transpose_block'


class _axes_adapter(_adapter):
    """
    Common part of gr.transpose and gr.moveaxis: an adapter that becomes
    the block that copies every item with its axes in another order.
    """
    _takes = 'item shape'

    @property
    def order(self):
        """
        The order of the axes of one item that was worked out for the
        items in connect(), a tuple as numpy.transpose takes it; None
        before the adapter was used.
        """
        return None if self._made is None else self._made[2]

    def __repr__(self):
        if self._block is None:
            return '<{}, unresolved: not used in connect() yet>'.format(self._call_text())
        return '<{}, resolved: a block from {} to {}>'.format(
            self._call_text(), self._block.inputs[0]._type_text(), self._block.outputs[0]._type_text())

    def _order(self, ndim):
        """The order of the axes for items of ndim dimensions; ValueError if there is none."""
        raise NotImplementedError

    def _sizes(self, func_name, upstream, downstream):
        text = self._call_text()
        if upstream.dtype is not None:
            dtype, shape, side = upstream.dtype, upstream.shape, upstream
            if dtype.kind == 'V' and dtype.names is None and downstream.dtype is not None and \
                    downstream.dtype.itemsize == dtype.itemsize:
                # A gr.reshape after a C++ block gave the shape, of
                # elements that are so many bytes: the input after
                # this adapter knows what they are
                dtype = downstream.dtype
        elif downstream.dtype is not None:
            dtype, shape, side = downstream.dtype, downstream.shape, downstream
        else:
            raise ValueError(
                "{0}: {1} needs the shape of the items, and of {2} and {3} only the size of an item is known "
                "({4} and {5} bytes). Say the shape with a gr.reshape in front of it, as in "
                "connect(src, gr.reshape((4, 8)), {1}, dst)".format(
                    func_name, text, upstream._port_text(), downstream._port_text(), upstream.itemsize,
                    downstream.itemsize))
        try:
            order = self._order(len(shape))
        except ValueError as err:
            raise ValueError("{}: {} does not fit {}, which {} {}: {}".format(
                func_name, text, side._port_text(), 'is' if side is upstream else 'expects', _is_text(side),
                err)) from None
        if side is downstream:
            # what goes in is what comes out with the axes put back
            turned = [0] * len(order)
            for position, axis in enumerate(order):
                turned[axis] = shape[position]
            shape = tuple(turned)
        if downstream.itemsize != upstream.itemsize:
            raise ValueError(
                "{}: {} changes the order of the axes of the items, not their size, but {} is {} and {} "
                "expects {}".format(func_name, text, upstream._port_text(), _is_text(upstream),
                                    downstream._port_text(), _is_text(downstream)))
        return dtype, shape, order

    def _make(self, func_name, upstream, downstream, made):
        return _transpose_block(*made)


class transpose(_axes_adapter):
    """
    In a connect() chain: change the order of the axes of every item of
    the output before it, as numpy.transpose does, for the input after
    it.

        tb.connect(blk, gr.transpose(1, 0), sink)       # (4, 8) items become (8, 4)

    axes is a permutation of the axes of one item: axis i of the result
    is axis axes[i] of the input, so gr.transpose(1, 0) swaps rows and
    columns of a matrix and gr.transpose(2, 0, 1) makes (224, 224, 3)
    items into (3, 224, 224). Negative numbers count from the last axis.
    Without arguments the order of the axes is reversed. The axis of the
    items of the stream is not one of them.

    Unlike gr.reshape this MOVES THE ELEMENTS, so it is a block: when
    connect() is called the adapter becomes one small block, written in
    Python in the runtime (no gr-blocks needed), that copies every item
    with its axes reordered. See gr.to_vector for what holds for every
    adapter that becomes a block: `block` and `resolved`, the adapter
    standing for its block afterwards, as in connections() and
    `tb.disconnect(blk, adapter, sink)`, where it may be written, and
    that all errors are raised before anything is connected.

    The shape and the type of the items are those of the output before
    it if that is a Python block, else what the input after it expects.
    Between two C++ blocks, of which only the item size is known, put a
    gr.reshape in front to say the shape:
    `tb.connect(cpp_src, gr.reshape((4, 8)), gr.transpose(1, 0), cpp_dst)`.
    The result is checked against the input after it like any
    connection: another size is an error, another shape of more than
    one dimension a gr.PortTypeWarning.

    Cost: one call of numpy per call of work, which copies all the
    items it was given in the new order. Measured with float32 items
    (Python 3.12, numpy 1.26, x86-64) as the time a flowgraph of a
    Python source and a Python sink takes longer per item with the
    adapter between them than without:

        (4, 8), axes (1, 0)                 0.12 us  (254 items per call)
        (64, 64), axes (1, 0)              20 us     (1.5 items per call)
        (224, 224, 3), axes (2, 0, 1)      29 us     (1.5 items per call)
        (3, 224, 224), axes (1, 2, 0)     114 us     (1.5 items per call)

    Two things add up. The copy itself takes 0.2 to 0.8 ns per element
    (0.02 us for a (4, 8) item, 1 us for (64, 64), 30 and 110 us for the
    two image shapes; a plain copy of such an image takes 7 us). And
    every call of work of a Python block costs about 20 to 30 us,
    whatever it does: a Python block that only copies costs the same
    there. The buffers hold few large items, so for those every item or
    two is a call. A C++ block in gr-blocks would save that cost per
    call and would not take the interpreter lock, which is nearly all of
    the cost for items up to (64, 64); the copy in the other order would
    cost what it costs here.

        >>> class ramp(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "ramp", None, [gr.matrix(numpy.float32, 2, 3)])
        ...         self.done = False
        ...     def work(self, input_items, output_items):
        ...         if self.done:
        ...             return -1
        ...         self.done = True
        ...         output_items[0][0] = [[0, 1, 2], [3, 4, 5]]
        ...         return 1
        >>> class keep(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "keep", [gr.matrix(numpy.float32, 3, 2)], None)
        ...         self.items = []
        ...     def work(self, input_items, output_items):
        ...         self.items.extend(input_items[0].tolist())
        ...         return len(input_items[0])
        >>> tb = gr.top_block()
        >>> src, adapter, snk = ramp(), gr.transpose(1, 0), keep()
        >>> adapter
        <gr.transpose(1, 0), unresolved: not used in connect() yet>
        >>> tb.connect(src, adapter, snk)
        >>> adapter
        <gr.transpose(1, 0), resolved: a block from float32 x (2, 3) to float32 x (3, 2)>
        >>> tb.run()
        >>> snk.items
        [[[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]]
    """

    def __init__(self, *axes):
        """
        axes: the new order of the axes of one item, as ints or as one
        tuple of them: gr.transpose(1, 0) or gr.transpose((1, 0)). None
        to reverse the order.

            >>> gr.transpose((2, 0, 1)).axes
            (2, 0, 1)
            >>> gr.transpose(1, 1)
            Traceback (most recent call last):
                ...
            ValueError: gr.transpose(*axes): the axes must be different ones, not (1, 1)
        """
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        given = axes
        axes = tuple(_index(axis) for axis in given)
        if None in axes:
            raise TypeError("gr.transpose(*axes): the axes are ints, as in gr.transpose(1, 0), not {!r}".format(
                given[axes.index(None)]))
        if len(set(axes)) != len(axes):
            raise ValueError("gr.transpose(*axes): the axes must be different ones, not {!r}".format(axes))
        self._axes = axes or None

    axes = property(lambda self: self._axes,
                    doc="The order of the axes as given, a tuple; None for the reversed order.")

    def _call_text(self):
        return 'gr.transpose({})'.format('' if self._axes is None else ', '.join(str(axis) for axis in self._axes))

    def _order(self, ndim):
        if self._axes is None:
            return tuple(reversed(range(ndim)))
        order = tuple(axis + ndim if axis < 0 else axis for axis in self._axes)
        if sorted(order) != list(range(ndim)):
            if not ndim:
                raise ValueError("a stream has no axes to put in another order")
            raise ValueError("the axes must be those of such an item, {}, in a new order".format(
                ', '.join(str(axis) for axis in range(ndim))))
        return order


class moveaxis(_axes_adapter):
    """
    In a connect() chain: move axes of every item of the output before
    it to other positions, as numpy.moveaxis does; the other axes keep
    their order.

        tb.connect(camera, gr.moveaxis(-1, 0), model)   # (224, 224, 3) items become (3, 224, 224)

    source and destination are the positions of the axes to move, before
    and after: an int each, or two tuples of the same length. Negative
    numbers count from the last axis. The axis of the items of the
    stream is not one of them.

    This is gr.transpose with the order of the axes worked out from the
    shape of the items when connect() is called: it becomes the same
    block, with the same cost. See gr.transpose.

        >>> adapter = gr.moveaxis(-1, 0)
        >>> adapter
        <gr.moveaxis(-1, 0), unresolved: not used in connect() yet>
        >>> adapter.source, adapter.destination
        ((-1,), (0,))
        >>> class ports(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> camera = ports("camera", None, [gr.tensor(numpy.uint8, (224, 224, 3))])
        >>> model = ports("model", [gr.tensor(numpy.uint8, (3, 224, 224))], None)
        >>> tb = gr.top_block()
        >>> tb.connect(camera, adapter, model)
        >>> adapter
        <gr.moveaxis(-1, 0), resolved: a block from uint8 x (224, 224, 3) to uint8 x (3, 224, 224)>
    """

    def __init__(self, source, destination):
        """
        source, destination: the positions of the axes to move and where
        they go: two ints, or two tuples of ints of the same length.

            >>> gr.moveaxis((0, 1), (1, 2))
            <gr.moveaxis((0, 1), (1, 2)), unresolved: not used in connect() yet>
            >>> gr.moveaxis((0, 1), 0)
            Traceback (most recent call last):
                ...
            ValueError: gr.moveaxis(source, destination): as many axes are needed in source as in destination, \
not (0, 1) and (0,)
        """
        moves = []
        for given in (source, destination):
            axes = given if isinstance(given, (tuple, list)) else (given,)
            moves.append(tuple(_index(axis) for axis in axes))
            if None in moves[-1]:
                raise TypeError("gr.moveaxis(source, destination): the axes are ints, or tuples of ints, not "
                                "{!r}".format(given))
        self._source, self._destination = moves
        if len(self._source) != len(self._destination):
            raise ValueError("gr.moveaxis(source, destination): as many axes are needed in source as in "
                             "destination, not {} and {}".format(self._source, self._destination))
        self._text = 'gr.moveaxis({!r}, {!r})'.format(source, destination)

    source = property(lambda self: self._source, doc="The positions of the axes to move, a tuple.")
    destination = property(lambda self: self._destination, doc="The positions they are moved to, a tuple.")

    def _call_text(self):
        return self._text

    def _order(self, ndim):
        moves = []
        for axes in (self._source, self._destination):
            moves.append([axis + ndim if axis < 0 else axis for axis in axes])
            if any(not 0 <= axis < ndim for axis in moves[-1]) or len(set(moves[-1])) != len(axes):
                raise ValueError("the axes to move, {} to {}, must be different ones of the {} of such an "
                                 "item{}".format(self._source, self._destination, ndim,
                                                 ', 0 to {}'.format(ndim - 1) if ndim > 1 else ''))
        source, destination = moves
        order = [axis for axis in range(ndim) if axis not in source]
        for position, axis in sorted(zip(destination, source)):
            order.insert(position, axis)
        return tuple(order)
