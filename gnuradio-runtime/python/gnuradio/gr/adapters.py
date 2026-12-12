#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Adapters for connect(): gr.to_vector(n) and gr.to_stream().

An adapter is written between two endpoints of a connect() chain and
becomes one gr-blocks conversion block whose item size is taken from its
neighbours. gr-blocks is imported when the connection is made, not when
this package is loaded.
"""

import importlib as _importlib

import numpy as _numpy

from . import connect_syntax as _connect_syntax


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
    """
    _blocks_name = 'stream_to_vector'

    def __init__(self, n, item=None):
        """
        n (int): the number of upstream items in one vector, at least 1.
        item: optional, a numpy type or a size in bytes: what one
        upstream item is.

            >>> gr.to_vector(0)
            Traceback (most recent call last):
                ...
            ValueError: gr.to_vector(n): n must be at least 1, not 0
        """
        self._n = _index(n)
        if self._n is None:
            raise TypeError("gr.to_vector(n): n is the number of items in one vector, an int, not {!r}".format(n))
        if self._n < 1:
            raise ValueError("gr.to_vector(n): n must be at least 1, not {}".format(self._n))
        self._itemsize, self._item_text = _item_size(item, 'gr.to_vector(n, item)')

    n = property(lambda self: self._n, doc="The number of upstream items in one vector.")

    def _call_text(self):
        if self._item_text is None:
            return 'gr.to_vector({})'.format(self._n)
        return 'gr.to_vector({}, {})'.format(self._n, self._item_text)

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
