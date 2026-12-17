#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
The types that message ports of Python blocks are declared with.

This module is private: blocks name the types (float, typing.Optional[str],
gr.PDU[numpy.uint8], ...) and gnuradio.gr does the rest with what is here.
It has three jobs:

- describe a declared type in a few words (``spec.text``),
- check a value against it, in both directions: ``spec.from_pmt(msg)`` and
  ``spec.decode(value)`` for a message that arrived, ``spec.encode(value)``
  for one that is about to be sent,
- tell whether a port declared with one type can be connected to a port
  declared with another: ``compatible(source, destination)``.

A declared type is compiled once, by ``compile_type()``, to a spec object
that does these. The types are:

==============================  ==========================================
declared type                   values accepted
==============================  ==========================================
float                           float and int (not bool)
int                             int (not bool)
complex                         complex, float and int (not bool)
bool                            bool
str                             str
bytes                           bytes; arrives as a u8vector, handed over
                                as bytes
None                            None, the null PMT
dict, Dict[K, V]                dict (an empty dict PMT is the null PMT:
                                None is taken as {})
list, List[T]                   list (a PMT vector)
tuple, Tuple[A, B],             tuple (a PMT tuple)
Tuple[T, ...]
numpy.float32 and the other     as float, int, complex or bool; handed
numpy scalar types              over as that numpy type
numpy.ndarray,                  a numpy array, of that dtype if one is
numpy.typing.NDArray[T],        named (a uniform vector)
gr.Array[T]
gr.Array[T, shape]              a numpy array of that shape; travels as a
                                uniform vector, without the shape
gr.PDU, gr.PDU[T],              a PDU: metadata and a uniform vector, of
gr.PDU[T, Meta]                 that dtype and metadata type if named
gr.PDU[T, shape],               a PDU whose data is an array of that
gr.PDU[T, Meta, shape]          shape; the shape travels in the metadata
a class made with               an instance of the class; travels as a
gr.message_class                dict PMT with the fields as keys
a typing.TypedDict              a dict with the keys of the TypedDict
typing.Union, Optional          what any member accepts
typing.Literal                  exactly the values listed
typing.Any, object              anything: the type is unknown
pmt.pmt_base                    anything, and as a PMT: unknown
==============================  ==========================================

The rules for numbers are those of type checkers (PEP 484): an int is a
valid float and a valid complex, a bool is not a valid int. numpy scalars
count as the Python type they correspond to. No value is changed to fit,
with the exceptions the table names.

A type that is unknown is compatible with every other type and nothing is
checked for it. That is the state of every port without a declaration, and
of every port of a block written in C++.

What is public of it is in gr: gr.MessageTypeError, gr.Array, gr.PDU,
gr.message_class, gr.message_port and gr.message_ports. A block with a
typed input and a typed output, run by gr_unittest.run_block():

    >>> from gnuradio import gr, gr_unittest
    >>> class doubler(gr.msg_block):
    ...     msg_outputs = {"out": float}
    ...     @gr.msg_handler("in")
    ...     def handle(self, value: float):
    ...         self.publish("out", 2 * value)
    >>> blk = doubler()
    >>> gr.message_ports(blk).inputs["in"]
    <gr.message_port input 'in' of doubler 'doubler': float>
    >>> gr.message_ports(blk).outputs["out"]
    <gr.message_port output 'out' of doubler 'doubler': float>
    >>> gr_unittest.run_block(blk, messages={"in": [1, 2.5]}).messages
    {'out': [2, 5]}
    >>> gr_unittest.run_block(doubler(), messages={"in": ["high"]})     # doctest: +ELLIPSIS +NORMALIZE_WHITESPACE
    Traceback (most recent call last):
        ...
    gnuradio.gr._msg_types.MessageTypeError: doubler(...): message port 'in', handler handle:
    expected float, received str ('high')
"""

import collections
import dataclasses
import sys
import threading
import types
import typing

import numpy
import pmt

_NoneType = type(None)
_BOOLS = (bool, numpy.bool_)
_UnionType = getattr(types, 'UnionType', None)   # "A | B"; Python 3.10
_Literal = getattr(typing, 'Literal', None)                    # Python 3.8
_to_python = pmt.to_python
_pmt_base = pmt.pmt_base

#: stands for "no annotation"
EMPTY = type('_empty', (object,), {'__repr__': lambda self: '<no annotation>'})()


def describe_value(value):
    """ A value in a few words, for an error: its type and, if short, itself """
    if value is None:
        return 'None'
    if isinstance(value, _pmt_base):
        return 'a PMT %s' % value.type_name()
    if isinstance(value, numpy.ndarray):
        if value.ndim == 1:
            return 'a numpy array of %s' % value.dtype.name
        return 'a numpy array of %s with %d dimensions' % (value.dtype.name, value.ndim)
    if isinstance(value, dict):
        keys = ', '.join(repr(key) for key in list(value)[:6])
        if len(value) > 6:
            keys += ', ...'
        return 'a dict with %s' % ('the keys ' + keys if value else 'no keys')
    try:
        text = repr(value)
    except Exception:
        return type(value).__name__
    if len(text) > 40:
        text = text[:37] + '...'
    return '%s (%s)' % (type(value).__name__, text)


class MessageTypeError(TypeError):
    """
    A message is not of the type its message port is declared with, or two
    message ports that are to be connected are declared with types that
    have no value in common.

    Attributes:

    expected: the declared type, as text ('float', 'list[int]'); for a
    connection the type of the input port.

    received: what was there instead, as text ("str ('abc')"); for a
    connection the type of the output port.

    where: the place in a nested message, as 'Tune.freq' or '[2]', else ''.

    It is a TypeError.

        >>> class status(gr.msg_block):
        ...     msg_outputs = {"status": str}
        >>> blk = status()
        >>> try:
        ...     blk.publish("status", 3)
        ... except gr.MessageTypeError as error:
        ...     print(error)
        ...     print(error.expected, '/', error.received, '/', isinstance(error, TypeError))
        publish(): status, message port 'status': expected str, received int (3)
        str / int (3) / True
    """

    #: the name of the message class that where starts with, if it does
    prefixed = None

    def __init__(self, expected, received, where='', context='', problem=None):
        """
        expected, received, where: see the class. context: what the text
        of the error starts with, the block and the port. problem: the
        text in place of 'expected ..., received ...'.
        """
        self.expected = expected
        self.received = received
        self.where = where
        self.context = context
        self.problem = problem
        TypeError.__init__(self, '%s%s%s' % (
            context, where + ': ' if where else '',
            problem or 'expected %s, received %s' % (expected, received)))

    def within(self, where):
        """ The same error, at a place inside of where """
        if self.where:
            where += self.where if self.where.startswith('[') else '.' + self.where
        return type(self)(self.expected, self.received, where, self.context, self.problem)

    def with_context(self, context):
        """ The same error, with context in front of its text """
        return type(self)(self.expected, self.received, self.where, context, self.problem)


########################################################################
# gr.Array and gr.PDU
########################################################################


def _dtype_name(dtype):
    return 'any' if dtype is None else dtype.name


#: the key of the metadata of a PDU that holds the shape of its data
SHAPE_KEY = 'shape'
#: the shape of gr.PDU[dtype, ...]: any shape
ANY_SHAPE = Ellipsis


def _is_shape(shape):
    """ Whether shape is written as the shape of an array is: 4, (4, 4), (None, 4) """
    if isinstance(shape, tuple):
        return all(dim is None or (isinstance(dim, int) and not isinstance(dim, bool)) for dim in shape)
    return isinstance(shape, int) and not isinstance(shape, bool)


def _as_shape(what, shape, unknown=None):
    """
    The shape of a declaration as a tuple of dimensions, each an int or
    None for any; an int is a shape of one dimension. unknown: how many
    of them may be None, None for any number.
    """
    if not _is_shape(shape) or shape == ():
        raise TypeError("%s[...]: a shape is a tuple of dimensions, each an int or None for any, as (4, 4) or "
                        "(None, 4), or an int for one dimension, not %r" % (what, shape))
    shape = (shape,) if isinstance(shape, int) else shape
    for dim in shape:
        if dim is not None and dim < 1:
            raise TypeError("%s[...]: the dimensions of a shape are 1 or more, not %d" % (what, dim))
    if unknown is not None and sum(dim is None for dim in shape) > unknown:
        raise TypeError("%s[...]: the shape %s leaves more than one dimension open, which a message can't "
                        "tell: it carries the elements, not their shape. A PDU has the shape in its "
                        "metadata: gr.PDU[dtype, %r]" % (what, _shape_text(shape), shape))
    return shape


def _shape_text(shape):
    """ (4, 4), (any, 4), (16,) """
    if shape is ANY_SHAPE:
        return 'any'
    dims = ', '.join('any' if dim is None else str(dim) for dim in shape)
    return '(%s%s)' % (dims, ',' if len(shape) == 1 else '')


def _shape_matches(shape, declared):
    """ Whether an array of shape is one of the declared shape """
    if declared is ANY_SHAPE:
        return True
    if len(shape) != len(declared):
        return False
    for dim, wanted in zip(shape, declared):
        if wanted is not None and dim != wanted:
            return False
    return True


def _shape_for(count, declared):
    """ The declared shape for count elements: None if there is none, or more than one """
    fixed = 1
    unknown = 0
    for dim in declared:
        if dim is None:
            unknown += 1
        else:
            fixed *= dim
    if unknown == 0:
        return declared if count == fixed else None
    if unknown > 1 or count % fixed:
        return None
    return tuple(count // fixed if dim is None else dim for dim in declared)


class _array_alias(object):
    """ gr.Array[dtype] and gr.Array[dtype, shape] """
    __slots__ = ('dtype', 'shape')

    def __init__(self, dtype, shape=None):
        self.dtype = dtype
        self.shape = shape

    def __repr__(self):
        if self.shape is None:
            return 'gr.Array[%s]' % _dtype_name(self.dtype)
        return 'gr.Array[%s, %s]' % (_dtype_name(self.dtype), _shape_text(self.shape))

    def __eq__(self, other):
        return isinstance(other, _array_alias) and self.dtype == other.dtype and self.shape == other.shape

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(('gr.Array', self.dtype, self.shape))


def _as_dtype(what, dtype):
    if dtype is typing.Any or dtype is None:
        return None
    try:
        return numpy.dtype(dtype)
    except TypeError:
        raise TypeError("%s[...] takes a numpy dtype, not %r" % (what, dtype)) from None


class Array(object):
    """
    A numpy array as the type of a message: gr.Array[numpy.float32] is a
    one-dimensional array of float32, which travels as a uniform vector
    PMT (an f32vector). gr.Array alone is an array of any dtype.

        @gr.msg_handler("taps")
        def set_taps(self, taps: gr.Array[np.float32]):
            ...

    It is a name for declarations only and has no instances; the values
    are numpy arrays. numpy.typing.NDArray[numpy.float32], which needs
    numpy 1.20, and numpy.ndarray say the same.

        >>> from gnuradio import gr_unittest
        >>> class scale(gr.msg_block):
        ...     msg_outputs = {"out": gr.Array[numpy.float32]}
        ...     @gr.msg_handler("in")
        ...     def handle(self, taps: gr.Array[numpy.float32]):
        ...         self.publish("out", 2 * taps)
        >>> gr.message_ports(scale()).inputs["in"]
        <gr.message_port input 'in' of scale 'scale': array of float32>
        >>> gr_unittest.run_block(scale(), messages={"in": [numpy.array([1, 2], dtype=numpy.float32)]}).messages
        {'out': [#[2.000000 4.000000]]}
        >>> try:
        ...     gr_unittest.run_block(scale(), messages={"in": [numpy.array([1, 2], dtype=numpy.int16)]})
        ... except gr.MessageTypeError as error:
        ...     print(error.expected, '/', error.received)
        array of float32 / a numpy array of int16

    With a shape, gr.Array[numpy.complex64, (4, 4)], it is an array of
    that shape, a matrix:

        class weights(gr.msg_block):
            msg_outputs = {"weights": gr.Array[np.complex64, (4, 4)]}
            ...
                self.publish("weights", w)          # w.shape == (4, 4)

        class beamformer(gr.sync_block):
            @gr.msg_handler("weights")
            def set_weights(self, w: gr.Array[np.complex64, (4, 4)]):
                ...                                 # w.shape == (4, 4)

    - A uniform vector PMT has one dimension, and that is what travels:
      the 16 elements in C order, the last index varying fastest, as
      w.reshape(-1) gives them. The shape is not sent. The handler gets
      the elements in the shape its own declaration names, as
      v.reshape((4, 4)) gives it, without a copy. A block written in C++,
      and a handler without such a type, sees the c32vector it would see
      for a flat array.
    - publish() takes an array of exactly the declared shape, and the
      handler accepts a message with as many elements as its shape has.
      Anything else is a gr.MessageTypeError that names the port, the
      shape expected and what was there.
    - One dimension may be None, for any size: gr.Array[np.float32,
      (None, 4)] is rows of 4, and a message of 12 elements arrives with
      the shape (3, 4). More than one can't be told from the number of
      elements and is a TypeError: send a PDU, whose metadata has the
      shape, see gr.PDU.
    - An int is a shape of one dimension: gr.Array[np.float32, 16] is an
      array of 16 elements.
    - In msg_connect(), two ports that both declare a shape must agree:
      (4, 4) goes with (4, 4) and with (None, 4), not with (2, 8). A
      port without shape goes with every shape, and a shape of one
      dimension with every shape of as many elements, (16,) with (4, 4),
      as for the items of stream ports.
    - A field of a message class can be such an array.
    - gr.Array without shape is as it was: an array of any shape is
      accepted by publish() and sent flat, and arrives with one dimension.
    - The stream item types gr.vector, gr.matrix and gr.tensor are not
      types of messages.

        >>> class transposer(gr.msg_block):
        ...     msg_outputs = {"out": gr.Array[numpy.float32, (3, 2)]}
        ...     @gr.msg_handler("in")
        ...     def handle(self, m: gr.Array[numpy.float32, (2, 3)]):
        ...         self.publish("out", m.T)
        >>> gr.message_ports(transposer()).inputs["in"]
        <gr.message_port input 'in' of transposer 'transposer': array of float32 with shape (2, 3)>
        >>> m = numpy.arange(6, dtype=numpy.float32).reshape(2, 3)
        >>> gr_unittest.run_block(transposer(), messages={"in": [m]}).messages
        {'out': [#[0.000000 3.000000 1.000000 4.000000 2.000000 5.000000]]}
        >>> transposer().publish("out", m)       # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        gnuradio.gr._msg_types.MessageTypeError: publish(): transposer, message port 'out':
        expected array of float32 with shape (3, 2), received a numpy array of float32 with shape (2, 3)
    """

    def __new__(cls, *args, **kwargs):
        """ A TypeError: gr.Array has no instances. """
        raise TypeError("gr.Array is a type for declarations (gr.Array[numpy.float32]); "
                        "the values are numpy arrays")

    def __class_getitem__(cls, dtype):
        """
        gr.Array[dtype]: the type of an array of that dtype.
        gr.Array[dtype, shape]: of an array of that dtype and shape.
        """
        if isinstance(dtype, tuple) and len(dtype) == 2:
            dtype, shape = dtype
            return _array_alias(_as_dtype('gr.Array', dtype), _as_shape('gr.Array', shape, unknown=1))
        return _array_alias(_as_dtype('gr.Array', dtype))


class _pdu_alias(object):
    """ gr.PDU[dtype], gr.PDU[dtype, meta] and the two with a shape """
    __slots__ = ('dtype', 'meta', 'shape')

    def __init__(self, dtype, meta, shape=None):
        self.dtype = dtype
        self.meta = meta
        self.shape = shape

    def __repr__(self):
        shape = '' if self.shape is None else ', ' + ('...' if self.shape is ANY_SHAPE else _shape_text(self.shape))
        if self.meta is EMPTY:
            return 'gr.PDU[%s%s]' % (_dtype_name(self.dtype), shape)
        return 'gr.PDU[%s, %s%s]' % (_dtype_name(self.dtype), type_text(self.meta), shape)

    def __eq__(self, other):
        return (isinstance(other, _pdu_alias) and self.dtype == other.dtype and self.meta == other.meta and
                self.shape == other.shape)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(('gr.PDU', self.dtype, self.meta, self.shape))


class PDU(collections.namedtuple('PDU', ('meta', 'data'))):
    """
    A PDU as a Python value: the pair of its metadata, a dict, and its
    data, a numpy array. As the type of a message port it stands for the
    message being a PDU:

        gr.PDU                      any PDU
        gr.PDU[np.uint8]            the data is a u8vector
        gr.PDU[np.uint8, Meta]      and the metadata is of the type Meta
        gr.PDU[typing.Any, Meta]    any data, metadata of the type Meta

    A handler declared with one of these gets a gr.PDU, which is a tuple
    and can be taken apart:

        @gr.msg_handler("pdus")
        def on_pdu(self, pdu: gr.PDU[np.uint8]):
            meta, data = pdu            # or pdu.meta, pdu.data

    (``@gr.pdu_handler`` gives the two parts as two arguments.) To send
    one, publish a gr.PDU; pmt.to_pmt() converts it as pmt.make_pdu()
    does:

        self.publish("pdus", gr.PDU({"seq": 1}, np.zeros(4, np.uint8)))

    meta defaults to an empty dict and data to an empty array of uint8.

        >>> from gnuradio import gr_unittest
        >>> class count_bytes(gr.msg_block):
        ...     msg_outputs = {"out": gr.PDU[numpy.uint8]}
        ...     @gr.msg_handler("pdus")
        ...     def on_pdu(self, pdu: gr.PDU[numpy.uint8]):
        ...         meta, data = pdu
        ...         self.publish("out", gr.PDU({"seq": meta["seq"], "len": len(data)}, data[:1]))
        >>> gr.message_ports(count_bytes()).inputs["pdus"]
        <gr.message_port input 'pdus' of count_bytes 'count_bytes': PDU[uint8]>
        >>> pdu = gr.PDU({"seq": 1}, numpy.array([7, 8, 9], dtype=numpy.uint8))
        >>> pdu.meta, pdu.data
        ({'seq': 1}, array([7, 8, 9], dtype=uint8))
        >>> result = gr_unittest.run_block(count_bytes(), messages={"pdus": [pdu]})
        >>> pmt.to_python(result.messages["out"][0])
        ({'len': 3, 'seq': 1}, array([7], dtype=uint8))
        >>> gr.PDU()
        PDU(meta={}, data=array([], dtype=uint8))

    The data of a PDU is a uniform vector, which has one dimension. A
    shape as the last parameter declares PDUs whose data is an array of
    more dimensions:

        gr.PDU[np.float32, (4, 8)]          the data is a 4 by 8 matrix
        gr.PDU[np.float32, Meta, (4, 8)]    and the metadata is a Meta
        gr.PDU[np.float32, (None, 8)]       any number of rows of 8
        gr.PDU[np.float32, (None, None)]    any matrix
        gr.PDU[np.float32, ...]             any shape

    The shape is a tuple, also for one dimension, (32,), or the ellipsis.

    The shape travels in the metadata, under the key "shape", as a PMT
    tuple of integers, and the data as the flat uniform vector, in C
    order (the last index varies fastest): the message is an ordinary PDU
    for every block that does not know of this.

    - publish() of such a port takes a gr.PDU with an array of the
      declared shape as data, sends its elements flat and adds "shape" to
      a copy of the metadata. Metadata that has a "shape" already, and
      another one, is an error.
    - A handler declared with such a type gets the data in the shape that
      the metadata names, which has to be one of those declared, and the
      metadata without "shape". A PDU without "shape", as one from a C++
      block is, is taken to have the declared shape if that leaves at
      most one dimension open (see gr.Array); else it is an error.
    - The errors are gr.MessageTypeError and name the port, the shape
      expected and the one received.
    - ``@gr.pdu_handler`` declares the shape with the annotation of the
      data: ``def handle(self, meta, data: gr.Array[np.float32, (4, 8)])``.
    - In msg_connect(), two PDU ports that both declare a shape must
      agree in the number of dimensions and in every dimension that both
      name. A PDU port without shape goes with all.
    - A PDU type without shape is as it was: data of more than one
      dimension is an error in publish(), and "shape" in the metadata is
      a key like any other.

        >>> class first_columns(gr.msg_block):
        ...     msg_outputs = {"out": gr.PDU[numpy.float32, (None, 2)]}
        ...     @gr.msg_handler("in")
        ...     def handle(self, pdu: gr.PDU[numpy.float32, (None, None)]):
        ...         self.seen = pdu.meta, pdu.data.shape
        ...         self.publish("out", gr.PDU(pdu.meta, pdu.data[:, :2]))
        >>> blk = first_columns()
        >>> gr.message_ports(blk).inputs["in"]
        <gr.message_port input 'in' of first_columns 'first_columns': PDU[float32, shape (any, any)]>
        >>> flat = numpy.arange(6, dtype=numpy.float32)
        >>> result = gr_unittest.run_block(blk, messages={"in": [gr.PDU({"seq": 1, "shape": (2, 3)}, flat)]})
        >>> blk.seen
        ({'seq': 1}, (2, 3))
        >>> meta, data = pmt.to_python(result.messages["out"][0])
        >>> sorted(meta.items()), data
        ([('seq', 1), ('shape', (2, 2))], array([0., 1., 3., 4.], dtype=float32))
    """
    __slots__ = ()

    def __new__(cls, meta=None, data=None):
        """ meta: the metadata, a dict; data: a numpy array. """
        if meta is None:
            meta = {}
        if data is None:
            data = numpy.empty(0, dtype=numpy.uint8)
        return super().__new__(cls, meta, data)

    def __class_getitem__(cls, params):
        """ gr.PDU[dtype] and gr.PDU[dtype, Meta]: the type of such a PDU. """
        if not isinstance(params, tuple):
            params = (params,)
        shape = None
        if 2 <= len(params) <= 3 and (params[-1] is ANY_SHAPE or isinstance(params[-1], tuple)):
            # the last one is a shape: a tuple is no type for the metadata
            shape = params[-1] if params[-1] is ANY_SHAPE else _as_shape('gr.PDU', params[-1])
            params = params[:-1]
        if not 1 <= len(params) <= 2:
            raise TypeError("gr.PDU[...] takes a dtype and optionally a type for the metadata: "
                            "gr.PDU[numpy.uint8] or gr.PDU[numpy.uint8, Meta]")
        return _pdu_alias(_as_dtype('gr.PDU', params[0]), params[1] if len(params) == 2 else EMPTY, shape)

    def __pmt__(self):
        """ What pmt.to_pmt(pdu) gives: the PDU as pmt.make_pdu() makes it. """
        meta = self.meta
        if not isinstance(meta, (dict, _pmt_base)) and meta is not None:
            meta = pmt.to_pmt(meta)     # a message class
        return pmt.make_pdu(meta, self.data)


########################################################################
# Specs: declared types, compiled
########################################################################


class _spec(object):
    """
    A declared type, ready for use.

    declared: the type as it was written.
    text: the type in a few words.
    unknown: True if anything is accepted, and nothing is to be checked.
    raw: True if the message is wanted as the PMT it is.
    identity: True if decode() returns the value it is given.
    """
    __slots__ = ('declared', 'text')
    unknown = False
    raw = False
    identity = True

    def mismatch(self, value):
        return MessageTypeError(self.text, describe_value(value))

    def decode(self, value):
        """
        The value for the handler of a message that pmt.to_python() made
        value of. Raises MessageTypeError if it is not of this type.
        """
        raise NotImplementedError

    def encode(self, value):
        """
        What pmt.to_pmt() is to convert to send value, which may be a PMT
        already. Raises MessageTypeError if value is not of this type.
        """
        return self.decode(value)

    def from_pmt(self, msg):
        """ decode() for the PMT itself. ValueError if it can't be converted. """
        return self.decode(_to_python(msg))

    def __repr__(self):
        return '<message type %s>' % self.text


class _any_spec(_spec):
    __slots__ = ()
    unknown = True

    def decode(self, value):
        return value


class _raw_spec(_any_spec):
    __slots__ = ()
    raw = True

    def from_pmt(self, msg):
        return msg


class _scalar_spec(_spec):
    __slots__ = ('kind', 'exact', 'accepted', 'no_bool')

    #: kind -> (types accepted without a further look, all types accepted,
    #: whether a bool, which is an int, is refused)
    KINDS = {
        'bool': (frozenset((bool,)), (bool, numpy.bool_), False),
        'int': (frozenset((int,)), (int, numpy.integer), True),
        'float': (frozenset((float, int)), (float, int, numpy.floating, numpy.integer), True),
        'complex': (frozenset((complex, float, int)),
                    (complex, float, int, numpy.complexfloating, numpy.floating, numpy.integer), True),
        'str': (frozenset((str,)), (str,), False),
    }
    #: kind -> the kinds whose values it accepts
    ACCEPTS = {'bool': ('bool',), 'int': ('int',), 'float': ('float', 'int'),
               'complex': ('complex', 'float', 'int'), 'str': ('str',)}

    def __init__(self, kind):
        self.kind = kind
        self.exact, self.accepted, self.no_bool = self.KINDS[kind]

    def decode(self, value):
        if type(value) in self.exact:
            return value
        if isinstance(value, self.accepted) and not (self.no_bool and isinstance(value, _BOOLS)):
            return value
        raise self.mismatch(value)


class _numpy_scalar_spec(_scalar_spec):
    """ numpy.float32 and the like: checked as the Python type, handed over as declared """
    __slots__ = ('cast', 'least', 'greatest')
    identity = False

    def __init__(self, kind, cast):
        _scalar_spec.__init__(self, kind)
        self.cast = cast
        if kind == 'int':
            limits = numpy.iinfo(cast)
            self.least, self.greatest = int(limits.min), int(limits.max)

    def encode(self, value):
        value = _scalar_spec.decode(self, value)
        if self.kind == 'int' and not self.least <= value <= self.greatest:
            raise self.mismatch(value)
        return value

    def decode(self, value):
        value = self.encode(value)
        if type(value) is self.cast:
            return value
        try:
            with numpy.errstate(over='raise'):
                return self.cast(value)
        except (OverflowError, ValueError, FloatingPointError):
            raise self.mismatch(value) from None


class _none_spec(_spec):
    __slots__ = ()

    def decode(self, value):
        if value is None:
            return None
        raise self.mismatch(value)

    def encode(self, value):
        if value is None or (isinstance(value, _pmt_base) and pmt.is_null(value)):
            return pmt.PMT_NIL
        raise self.mismatch(value)


class _bytes_spec(_spec):
    __slots__ = ()
    identity = False

    def decode(self, value):
        if type(value) is numpy.ndarray and value.dtype == numpy.uint8 and value.ndim == 1:
            return value.tobytes()
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        raise self.mismatch(value)

    def encode(self, value):
        if isinstance(value, (bytes, bytearray)):
            return value
        raise self.mismatch(value)


class _array_spec(_spec):
    __slots__ = ('dtype',)

    def __init__(self, dtype):
        self.dtype = dtype

    def decode(self, value):
        if isinstance(value, numpy.ndarray) and (self.dtype is None or value.dtype == self.dtype):
            return value
        raise self.mismatch(value)


def _shaped(value):
    """ An array in a few words, with its shape or, if it has one dimension, its size """
    if value.ndim == 1:
        return 'a numpy array of %s with %d element%s' % (value.dtype.name, value.size, '' if value.size == 1 else 's')
    return 'a numpy array of %s with shape %s' % (value.dtype.name, _shape_text(value.shape))


class _shaped_array_spec(_array_spec):
    """
    gr.Array[dtype, shape]: sent as the flat uniform vector, in C order,
    and received in the declared shape
    """
    __slots__ = ('shape',)
    identity = False

    def __init__(self, dtype, shape):
        _array_spec.__init__(self, dtype)
        self.shape = shape

    def decode(self, value):
        value = _array_spec.decode(self, value)
        if value.ndim == 1:
            shape = _shape_for(value.size, self.shape)
            if shape is not None:
                return value.reshape(shape)
        elif _shape_matches(value.shape, self.shape):
            return value    # not from a PMT: a Python value that has the shape
        raise MessageTypeError(self.text, _shaped(value))

    def encode(self, value):
        value = _array_spec.decode(self, value)
        if not _shape_matches(value.shape, self.shape):
            raise MessageTypeError(self.text, _shaped(value))
        return value if value.ndim == 1 else value.reshape(-1)


def _decode_items(spec, values, method):
    """ The items of a list or tuple through decode() or encode() of spec """
    convert = getattr(spec, method)
    result = []
    for i, value in enumerate(values):
        try:
            result.append(convert(value))
        except MessageTypeError as error:
            raise error.within('[%d]' % i) from error.__cause__
    return result


class _list_spec(_spec):
    __slots__ = ('item',)

    def __init__(self, item):
        self.item = item    # a spec, or None for any

    def _convert(self, value, method):
        if type(value) is not list:
            raise self.mismatch(value)
        if self.item is None:
            return value
        items = _decode_items(self.item, value, method)
        return value if self.item.identity and method == 'decode' else items

    def decode(self, value):
        return self._convert(value, 'decode')

    def encode(self, value):
        return self._convert(value, 'encode')


class _tuple_spec(_spec):
    __slots__ = ('items', 'item')

    def __init__(self, items=None, item=None):
        self.items = items  # a spec for each element, or None
        self.item = item    # the spec of all elements (Tuple[T, ...]), or None

    def _convert(self, value, method):
        if not isinstance(value, tuple):
            raise self.mismatch(value)
        if self.item is not None:
            return tuple(_decode_items(self.item, value, method))
        if self.items is None:
            return value
        if len(value) != len(self.items):
            raise self.mismatch(value)
        result = []
        for i, (spec, item) in enumerate(zip(self.items, value)):
            try:
                result.append(getattr(spec, method)(item))
            except MessageTypeError as error:
                raise error.within('[%d]' % i) from error.__cause__
        return tuple(result)

    def decode(self, value):
        return self._convert(value, 'decode')

    def encode(self, value):
        return self._convert(value, 'encode')


class _dict_spec(_spec):
    __slots__ = ('key', 'value')

    def __init__(self, key=None, value=None):
        self.key = key      # specs, or None for any
        self.value = value

    def _convert(self, value, method):
        if value is None and method == 'decode':
            return {}       # the empty dict PMT is the null PMT
        if type(value) is not dict and not isinstance(value, dict):
            raise self.mismatch(value)
        if self.key is None and self.value is None:
            return value
        unchanged = method == 'decode' and (self.key is None or self.key.identity) and (
            self.value is None or self.value.identity)
        result = {}
        for key, item in value.items():
            try:
                if self.key is not None:
                    key = getattr(self.key, method)(key)
                if self.value is not None:
                    item = getattr(self.value, method)(item)
            except MessageTypeError as error:
                raise error.within('[%r]' % (key,)) from error.__cause__
            result[key] = item
        return value if unchanged else result

    def decode(self, value):
        return self._convert(value, 'decode')

    def encode(self, value):
        return self._convert(value, 'encode')


class _union_spec(_spec):
    __slots__ = ('members', 'identity')

    def __init__(self, members):
        self.members = members
        self.identity = all(member.identity for member in members)

    def _convert(self, value, method):
        inside = []
        for member in self.members:
            try:
                return getattr(member, method)(value)
            except MessageTypeError as error:
                if error.where or error.problem:
                    inside.append(error)
        if len(inside) == 1:
            # the one member that value is of, but for something inside of it
            raise inside[0]
        raise self.mismatch(value)

    def decode(self, value):
        return self._convert(value, 'decode')

    def encode(self, value):
        return self._convert(value, 'encode')


class _literal_spec(_spec):
    __slots__ = ('values', 'pairs')

    def __init__(self, values):
        self.values = values
        # with the type: True == 1, and a bool is no int here
        self.pairs = frozenset((type(value), value) for value in values)

    def decode(self, value):
        try:
            if (type(value), value) in self.pairs:
                return value
        except TypeError:   # not hashable
            pass
        raise self.mismatch(value)


class _pdu_spec(_spec):
    __slots__ = ('dtype', 'meta')
    identity = False

    def __init__(self, dtype, meta):
        self.dtype = dtype  # a numpy.dtype, or None for any
        self.meta = meta    # a spec, or None for any

    def parts(self, meta, data, method, whole):
        """ The checked (meta, data) of a PDU, of which whole is said in errors """
        if not isinstance(data, numpy.ndarray) or (self.dtype is not None and data.dtype != self.dtype):
            raise MessageTypeError(self.text, 'a PDU with %s as data' % describe_value(data))
        if meta is None:
            meta = {}
        if self.meta is not None:
            try:
                meta = getattr(self.meta, method)(meta)
            except MessageTypeError as error:
                raise error.within('metadata') from error.__cause__
        elif not isinstance(meta, dict):
            raise self.mismatch(whole)
        return meta, data

    def from_pmt(self, msg):
        if not pmt.is_pdu(msg):
            raise self.mismatch(msg)
        meta, data = pmt.split_pdu(msg)
        return PDU(*self.parts(meta, data, 'decode', msg))

    def decode(self, value):
        # a PDU inside of another message, which pmt.to_python() made a tuple
        if not (isinstance(value, tuple) and len(value) == 2):
            raise self.mismatch(value)
        return PDU(*self.parts(value[0], value[1], 'decode', value))

    def encode(self, value):
        if isinstance(value, _pmt_base):
            self.from_pmt(value)
            return value
        if not (isinstance(value, (tuple, list)) and len(value) == 2):
            raise self.mismatch(value)
        meta, data = value
        if isinstance(data, (bytes, bytearray)):
            data = numpy.frombuffer(data, dtype=numpy.uint8)
        meta, data = self.parts(meta, data, 'encode', value)
        try:
            return pmt.make_pdu(meta, data)
        except (TypeError, ValueError) as error:
            raise MessageTypeError(self.text, describe_value(value), problem=str(error)) from None


class _shaped_pdu_spec(_pdu_spec):
    """
    gr.PDU[dtype, shape] and gr.PDU[dtype, Meta, shape]: the data is sent
    flat, in C order, and its shape under SHAPE_KEY in the metadata
    """
    __slots__ = ('shape',)

    def __init__(self, dtype, meta, shape):
        _pdu_spec.__init__(self, dtype, meta)
        self.shape = shape

    def _problem(self, whole, text):
        return MessageTypeError(self.text, describe_value(whole), problem=text)

    def _received_shape(self, meta, data, whole):
        """ (the metadata without the shape, the shape of the data) of a PDU that arrived """
        if data.ndim != 1:
            return meta, data.shape     # not from a PMT: Python values
        if isinstance(meta, dict) and SHAPE_KEY in meta:
            meta = dict(meta)
            shape = meta.pop(SHAPE_KEY)
            try:
                shape = tuple(int(dim) for dim in shape)
                size = 1
                for dim in shape:
                    size *= dim
            except (TypeError, ValueError):
                raise self._problem(whole, "the '%s' in the metadata of the PDU is no shape: %s" % (
                    SHAPE_KEY, describe_value(shape))) from None
            if size != data.size or any(dim < 0 for dim in shape):
                raise self._problem(whole, "the metadata of the PDU says that the shape is %s, and the data has "
                                           "%d element%s" % (_shape_text(shape), data.size,
                                                             '' if data.size == 1 else 's'))
            return meta, shape
        shape = None if self.shape is ANY_SHAPE else _shape_for(data.size, self.shape)
        if shape is None:
            raise self._problem(whole, "expected %s, received a PDU with %s as data and no '%s' in its "
                                       "metadata" % (self.text, _shaped(data), SHAPE_KEY))
        return meta, shape

    def parts(self, meta, data, method, whole):
        if not isinstance(data, numpy.ndarray) or (self.dtype is not None and data.dtype != self.dtype):
            raise MessageTypeError(self.text, 'a PDU with %s as data' % describe_value(data))
        if method == 'decode':
            meta, shape = self._received_shape(meta, data, whole)
        else:
            shape = data.shape
        if not _shape_matches(shape, self.shape):
            raise MessageTypeError(self.text, 'a PDU with a numpy array of %s with shape %s as data' % (
                data.dtype.name, _shape_text(shape)))
        meta, data = _pdu_spec.parts(self, meta, data.reshape(-1), method, whole)
        if method == 'decode':
            return meta, data.reshape(shape)
        if not isinstance(meta, dict):
            raise self.mismatch(whole)
        shape = tuple(int(dim) for dim in shape)
        if SHAPE_KEY in meta:
            try:
                same = tuple(meta[SHAPE_KEY]) == shape
            except TypeError:
                same = False
            if not same:
                raise self._problem(whole, "the metadata has '%s': %r, and the data has the shape %s" % (
                    SHAPE_KEY, meta[SHAPE_KEY], _shape_text(shape)))
        meta = dict(meta)
        meta[SHAPE_KEY] = shape
        return meta, data


########################################################################
# Message classes and TypedDicts
########################################################################

#: the attribute of a message class that holds its spec
_MESSAGE_ATTRIBUTE = '__gr_message__'
#: held while the fields of a class are looked at for the first time
_fields_lock = threading.RLock()


def _field_type(cls, name, annotation):
    """ The spec of the field name of cls, None if unknown; its annotation may be a str """
    module = sys.modules.get(cls.__module__)
    names = _class_names(cls)
    names.setdefault(cls.__name__, cls)
    names_met = getattr(_context, 'names_met', 0)
    try:
        return _compile_in(annotation, vars(module) if module is not None else {}, names, _inner)
    except TypeError as error:
        raise TypeError("%s.%s: %s" % (_type_name(cls), name, error)) from None
    finally:
        # the names in the fields of a class mean the same wherever the class is used
        _context.names_met = names_met


class _fields_spec(_spec):
    """ What a message class and a TypedDict have in common: a dict PMT with known keys """
    __slots__ = ('cls', 'forbid_extra', '_fields', '_busy')
    identity = False

    def __init__(self, cls, forbid_extra=False):
        self.cls = cls
        self.forbid_extra = forbid_extra
        self._fields = None
        self._busy = False

    @property
    def fields(self):
        """ (name, spec or None for any type, whether it has to be there) of each field """
        if self._fields is None:
            with _fields_lock:
                if self._fields is None:
                    if self._busy:      # a class that refers to itself, while its fields are looked at
                        return ()
                    self._busy = True
                    try:
                        self._fields = tuple(self._make_fields())
                    finally:
                        self._busy = False
        return self._fields

    def problem(self, value, text):
        return MessageTypeError(self.text, describe_value(value), problem=text)

    def items(self, value, method, get):
        """
        The fields that value has, through decode() or encode() of their
        specs: a list of (name, value). get(value, name, default) reads one.
        """
        found = []
        for name, spec, required in self.fields:
            item = get(value, name, EMPTY)
            if item is EMPTY:
                if required:
                    raise self.problem(value, "the field '%s' is missing in %s" % (name, describe_value(value)))
                continue
            if spec is not None:
                try:
                    if isinstance(spec, _fields_spec):
                        item = getattr(spec, '_' + method)(item)
                    else:
                        item = getattr(spec, method)(item)
                except MessageTypeError as error:
                    inner = error.prefixed
                    if inner and (error.where == inner or error.where.startswith(inner + '.')):
                        # Tune.freq inside of Burst.tune is Burst.tune.freq
                        error = MessageTypeError(error.expected, error.received, error.where[len(inner) + 1:],
                                                 error.context, error.problem)
                    raise error.within(name) from error.__cause__
            found.append((name, item))
        return found

    def _named_error(self, error):
        """ An error of _decode() or _encode() with the name of the class in front """
        if not error.where and not error.problem:
            return error    # the value is nothing of the kind: there is no place in it to name
        named = error.within(self.text)
        named.prefixed = self.text
        return named

    def decode(self, value):
        try:
            return self._decode(value)
        except MessageTypeError as error:
            raise self._named_error(error) from error.__cause__

    def encode(self, value):
        try:
            return self._encode(value)
        except MessageTypeError as error:
            raise self._named_error(error) from error.__cause__


class _message_spec(_fields_spec):
    __slots__ = ()

    def _make_fields(self):
        for field in dataclasses.fields(self.cls):
            if not field.init:
                continue    # not given to the class when it is made: not part of the message
            required = field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
            yield field.name, _field_type(self.cls, field.name, field.type), required

    def _decode(self, value):
        if isinstance(value, self.cls):
            return value
        if value is None:
            value = {}      # the empty dict PMT is the null PMT
        if not isinstance(value, dict):
            raise MessageTypeError(self.text, describe_value(value))
        fields = dict(self.items(value, 'decode', dict.get))
        if self.forbid_extra and len(fields) != len(value):
            names = set(name for name, _, _ in self.fields)
            raise self.problem(value, "%s not a field of %s: %s" % (
                "these are" if len(value) - len(fields) > 1 else "this is", self.text,
                ', '.join(repr(key) for key in value if key not in names)))
        try:
            return self.cls(**fields)
        except Exception as error:
            raise self.problem(value, "%s: %s" % (type(error).__name__, error)) from error

    def _encode(self, value):
        if isinstance(value, dict):
            value = self._decode(value)
        elif not isinstance(value, self.cls):
            raise MessageTypeError(self.text, describe_value(value))
        if type(value) is not self.cls:
            # an instance of a subclass is sent as what it is
            spec = compile_type(type(value))
            if spec is not self and isinstance(spec, _message_spec):
                return spec._encode(value)
        return dict(self.items(value, 'encode', getattr))


class _typeddict_spec(_fields_spec):
    __slots__ = ()

    def _make_fields(self):
        required = getattr(self.cls, '__required_keys__', None)
        if required is None:
            required = self.cls.__annotations__ if getattr(self.cls, '__total__', True) else ()
        for name, annotation in self.cls.__annotations__.items():
            yield name, _field_type(self.cls, name, annotation), name in required

    def _convert(self, value, method):
        if value is None and method == 'decode':
            value = {}
        if not isinstance(value, dict):
            raise MessageTypeError(self.text, describe_value(value))
        result = dict(value)
        result.update(self.items(value, method, dict.get))
        return result

    def _decode(self, value):
        return self._convert(value, 'decode')

    def _encode(self, value):
        return self._convert(value, 'encode')


_FIELD_SPECS = (_fields_spec,)


def _message_to_pmt(self):
    """
    This message as a PMT: a dict with the names of the fields as keys,
    which is what a block gets that is sent the message. Raises
    gr.MessageTypeError if a field holds a value that is not of its type.
    """
    return pmt.to_pmt(compile_type(type(self)).encode(self))


def _message_pmt_hook(self):
    """ What pmt.to_pmt() converts in place of this object: a dict of its fields """
    return compile_type(type(self)).encode(self)


def _message_from_pmt(cls, msg):
    """
    The message that a PMT holds, as an instance of this class: the dict
    PMT that to_pmt() makes, or one that another block made with the same
    keys. A Python dict is taken as well. Raises gr.MessageTypeError if a
    field is missing or of another type.
    """
    spec = compile_type(cls)
    return spec.decode(msg) if not isinstance(msg, _pmt_base) else spec.from_pmt(msg)


def message_class(cls=None, *, forbid_extra=False, **options):
    """
    Make a class a message: a dataclass whose instances are sent and
    received as dict PMTs, and which is a type for message ports.

        @gr.message_class
        class Tune:
            freq: float
            gain: float = 0.0

        class controller(gr.basic_block):
            msg_outputs = {"cmd": Tune}
            ...
                self.publish("cmd", Tune(freq=915e6))

        class radio(gr.basic_block):
            @gr.msg_handler("cmd")
            def retune(self, cmd: Tune):
                self.freq, self.gain = cmd.freq, cmd.gain

    The message travels as the dict PMT ((gain . 0) (freq . 9.15e+08)):
    a block written in C++, and a handler that takes the PMT, sees an
    ordinary dict. The handler annotated with the class gets an instance,
    made from whatever dict arrives, also one from a C++ block.

    The decorator applies dataclasses.dataclass, with the options given
    (frozen=True, order=True, ...), unless the class is a dataclass
    already. It adds:

        tune.to_pmt()           the dict PMT
        Tune.from_pmt(msg)      the instance for a dict PMT, or a dict
        pmt.to_pmt(tune)        the same as tune.to_pmt(), also nested in
                                other values, through __pmt__()

    and nothing else: the instances are those of the dataclass.

    - The fields have the types that ports have, see gr.msg_handler():
      float, int, str, bool, complex, bytes, lists, tuples, dicts, numpy
      arrays and scalars, Optional, Union, Literal, typing.Any, and other
      message classes, which nest as dicts. Values are checked when the
      message is sent and when it is received, not when an instance is
      made.
    - Receiving: a key that is missing takes the default of its field, and
      is an error if the field has none. A field of the wrong type is an
      error. Keys that are no fields are ignored, or, with
      forbid_extra=True, an error. The errors are gr.MessageTypeError
      (a TypeError) and say where: "Tune.freq: expected float, received
      str ('fast')". An error that the class raises when the instance is
      made (__post_init__) is reported as one, too.
    - The keys of the dict PMT are symbols, the names of the fields.
    - A field with the value None (Optional[float] = None) is sent as the
      null PMT. Fields made with field(init=False) are not part of the
      message.
    - In msg_connect(), a message class is compatible with dict, and with
      another message class or TypedDict if that finds its required
      fields, with compatible types.
    - A plain dataclasses.dataclass is no message type: a TypeError says
      to add this decorator. A typing.TypedDict is one without it: the
      handler gets the dict, checked against the keys.
    - A subclass of a message class is a message class with the same
      options; decorate it if it adds fields.

    A controller and a radio as above, connected and run:

        >>> @gr.message_class
        ... class Tune:
        ...     freq: float
        ...     gain: float = 0.0
        >>> Tune(915e6).to_pmt()
        ((gain . 0) (freq . 9.15e+08))
        >>> Tune.from_pmt(pmt.to_pmt({"freq": 100e6, "gain": 3}))
        Tune(freq=100000000.0, gain=3)
        >>> class controller(gr.msg_block):
        ...     msg_outputs = {"cmd": Tune}
        >>> class radio(gr.msg_block):
        ...     tuned = None
        ...     @gr.msg_handler("cmd")
        ...     def retune(self, cmd: Tune):
        ...         self.tuned = cmd
        >>> ctl, rx = controller(), radio()
        >>> tb = gr.top_block()
        >>> tb.msg_connect(ctl, "cmd", rx, "cmd")
        >>> tb.start()
        >>> ctl.publish("cmd", Tune(freq=915e6))
        >>> while rx.tuned is None:
        ...     time.sleep(0.01)
        >>> tb.stop()
        >>> tb.wait()
        >>> rx.tuned
        Tune(freq=915000000.0, gain=0.0)
        >>> ctl.publish("cmd", Tune(freq="fast"))       # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        gnuradio.gr._msg_types.MessageTypeError: publish(): controller, message port 'cmd':
        Tune.freq: expected float, received str ('fast')
    """
    def decorate(cls):
        if not isinstance(cls, type):
            raise TypeError("gr.message_class decorates a class, not %s" % type(cls).__name__)
        if '__dataclass_fields__' in vars(cls):
            if options:
                raise TypeError("%s is a dataclass already: give %s to dataclasses.dataclass()" % (
                    cls.__name__, ', '.join(sorted(options))))
        else:
            cls = dataclasses.dataclass(**options)(cls)
        setattr(cls, _MESSAGE_ATTRIBUTE, _named(_message_spec(cls, forbid_extra), cls, _type_name(cls)))
        for name, method in (('to_pmt', _message_to_pmt), ('__pmt__', _message_pmt_hook),
                             ('from_pmt', classmethod(_message_from_pmt))):
            if getattr(cls, name, None) is None:
                setattr(cls, name, method)
        return cls

    if not isinstance(forbid_extra, bool):
        raise TypeError("gr.message_class: forbid_extra must be True or False, not %s" %
                        type(forbid_extra).__name__)
    if cls is None:
        return decorate
    return decorate(cls)


########################################################################
# From a declared type to its spec
########################################################################

_SCALARS = {bool: 'bool', int: 'int', float: 'float', complex: 'complex', str: 'str'}
_cache = {}


def _named(spec, declared, text):
    spec.declared = declared
    spec.text = text
    return spec


def _type_name(tp):
    module = getattr(tp, '__module__', '')
    name = getattr(tp, '__qualname__', None) or getattr(tp, '__name__', None) or repr(tp)
    return 'numpy.' + name if module == 'numpy' else name


def _unsupported(tp, why=None):
    return TypeError("%s can't be the type of a message%s. The types are float, int, complex, bool, str, "
                     "bytes, None, dict, list, tuple, numpy scalar types, numpy.ndarray, gr.Array[dtype], "
                     "gr.PDU[dtype], classes made with gr.message_class, typing.TypedDict, typing.Union, "
                     "Optional and Literal of these, and typing.Any or "
                     "pmt.pmt_base for any message" % (
                         tp if isinstance(tp, str) else _type_name(tp), ': ' + why if why else ''))


def _args(tp):
    """ The parameters of List[int] and the like, () for List alone """
    args = getattr(tp, '__args__', None) or ()
    if any(isinstance(arg, typing.TypeVar) for arg in args):
        return ()
    return args


def _inner(tp):
    """ The spec of a type inside of another one; None if it is unknown """
    spec = compile_type(tp)
    if spec.raw:
        raise _unsupported(tp, "inside of another type, where the values are Python values, "
                               "use typing.Any")
    return None if spec.unknown else spec


def _inner_text(spec):
    return 'any' if spec is None else spec.text


def _compile_class(tp):
    """ The spec of a message class or of a TypedDict, None for other classes """
    if getattr(tp, _MESSAGE_ATTRIBUTE, None) is not None:
        spec = vars(tp).get(_MESSAGE_ATTRIBUTE)
        if spec is None:
            # a subclass that was not decorated: the same message, as that class
            spec = _named(_message_spec(tp, getattr(tp, _MESSAGE_ATTRIBUTE).forbid_extra), tp, _type_name(tp))
        spec.fields     # now, for the errors
        return spec
    if dict in getattr(tp, '__mro__', ()) and hasattr(tp, '__total__'):
        spec = _named(_typeddict_spec(tp), tp, _type_name(tp))
        spec.fields
        return spec
    if dataclasses.is_dataclass(tp):
        raise TypeError("%s is a dataclass and no message class: decorate it with @gr.message_class, above "
                        "@dataclasses.dataclass or in place of it" % _type_name(tp))
    return None


def _compile(tp):
    if tp is None or tp is _NoneType:
        return _named(_none_spec(), None, 'None')
    if tp is typing.Any or tp is object:
        return _named(_any_spec(), tp, 'any')
    if isinstance(tp, str) or isinstance(tp, getattr(typing, 'ForwardRef', ())):
        # what a name means depends on where it is written: see compile_type()
        _context.names_met = getattr(_context, 'names_met', 0) + 1
        return compile_type(_resolve_name(getattr(tp, '__forward_arg__', tp)))
    if isinstance(tp, _array_alias):
        if tp.shape is not None:
            return _named(_shaped_array_spec(tp.dtype, tp.shape), tp, 'array of %s with shape %s' % (
                _dtype_name(tp.dtype), _shape_text(tp.shape)))
        return _named(_array_spec(tp.dtype), tp, 'array of %s' % _dtype_name(tp.dtype))
    if isinstance(tp, _pdu_alias):
        meta = None if tp.meta is EMPTY else _inner(tp.meta)
        if tp.shape is not None:
            return _named(_shaped_pdu_spec(tp.dtype, meta, tp.shape), tp, 'PDU[%s%s, shape %s]' % (
                _dtype_name(tp.dtype), '' if meta is None else ', ' + meta.text, _shape_text(tp.shape)))
        text = 'PDU' if tp.dtype is None and meta is None else 'PDU[%s%s]' % (
            _dtype_name(tp.dtype), '' if meta is None else ', ' + meta.text)
        return _named(_pdu_spec(tp.dtype, meta), tp, text)
    if hasattr(tp, '__metadata__') and hasattr(tp, '__origin__'):
        return compile_type(tp.__origin__)      # typing.Annotated[T, ...]
    if hasattr(tp, '__supertype__'):
        return compile_type(tp.__supertype__)   # typing.NewType

    origin = getattr(tp, '__origin__', None)
    if origin is not None and origin in (getattr(typing, 'Required', EMPTY), getattr(typing, 'NotRequired', EMPTY)):
        return compile_type(tp.__args__[0])     # of a key of a TypedDict
    if origin is typing.Union or (_UnionType is not None and isinstance(tp, _UnionType)):
        members = [compile_type(arg) for arg in tp.__args__]
        if any(member.raw for member in members):
            raise _unsupported(pmt.pmt_base, "inside of a Union, where the values are Python values, "
                                             "use typing.Any")
        if any(member.unknown for member in members):
            return _named(_any_spec(), tp, 'any')
        return _named(_union_spec(tuple(members)), tp, ' | '.join(member.text for member in members))
    if origin is not None and (origin is _Literal or getattr(origin, '_name', None) == 'Literal'):
        values = tuple(tp.__args__)
        for value in values:
            if not isinstance(value, (str, int, bool, _NoneType)):
                raise _unsupported(tp, "the values of a Literal are str, int, bool or None")
        return _named(_literal_spec(values), tp, 'Literal[%s]' % ', '.join(repr(value) for value in values))

    args = _args(tp)
    if origin is not None:
        base = origin
    elif isinstance(tp, type):
        base = tp
    else:
        raise _unsupported(tp)

    if base in _SCALARS:
        return _named(_scalar_spec(_SCALARS[base]), tp, base.__name__)
    if base is bytes or base is bytearray:
        return _named(_bytes_spec(), tp, 'bytes')
    if base is list:
        item = _inner(args[0]) if args else None
        return _named(_list_spec(item), tp, 'list' if item is None else 'list[%s]' % item.text)
    if base is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            item = _inner(args[0])
            if item is None:
                return _named(_tuple_spec(), tp, 'tuple')
            return _named(_tuple_spec(item=item), tp, 'tuple[%s, ...]' % item.text)
        if not args:
            return _named(_tuple_spec(), tp, 'tuple')
        if args == ((),):
            args = ()
        items = [_inner(arg) for arg in args]
        return _named(_tuple_spec(items=tuple(item if item is not None else _named(_any_spec(), typing.Any, 'any')
                                              for item in items)),
                      tp, 'tuple[%s]' % ', '.join(_inner_text(item) for item in items))
    if base is dict:
        if not args:
            return _named(_dict_spec(), tp, 'dict')
        key, value = (_inner(arg) for arg in args)
        if key is None and value is None:
            return _named(_dict_spec(), tp, 'dict')
        return _named(_dict_spec(key, value), tp, 'dict[%s, %s]' % (_inner_text(key), _inner_text(value)))
    if base is numpy.ndarray:
        dtype = None
        if len(args) == 2:      # numpy.ndarray[shape, numpy.dtype[scalar]]
            scalar = _args(args[1])
            if scalar and scalar[0] is not typing.Any:
                dtype = _as_dtype('numpy.typing.NDArray', scalar[0])
        return _named(_array_spec(dtype), tp, 'array of %s' % _dtype_name(dtype))
    if not isinstance(base, type) or origin is not None:
        raise _unsupported(tp)
    if base is Array:
        return _named(_array_spec(None), tp, 'array of any')
    if base is PDU:
        return _named(_pdu_spec(None, None), tp, 'PDU')
    spec = _compile_class(base)
    if spec is not None:
        return spec
    if issubclass(base, _pmt_base):
        return _named(_raw_spec(), tp, 'any')
    if issubclass(base, numpy.generic):
        for kind, numpy_type in (('bool', numpy.bool_), ('int', numpy.integer), ('float', numpy.floating),
                                 ('complex', numpy.complexfloating)):
            if issubclass(base, numpy_type):
                if base is numpy_type and base is not numpy.bool_:
                    raise _unsupported(tp, "name a type with a size, as numpy.float32")
                return _named(_numpy_scalar_spec(kind, base), tp, _type_name(base))
    raise _unsupported(tp)


#: where the names in annotations are looked up, and how many were
_context = threading.local()


def _resolve_name(name):
    """ What a name in an annotation means, in the namespaces of _compile_in() """
    names = getattr(_context, 'names', None)
    if names is None:
        raise _unsupported(name, "it is a name that was not resolved")
    try:
        return eval(name, names[0], names[1])
    except Exception as error:
        raise TypeError(
            "can't tell what the annotation %r means (%s: %s). An annotation written as a str, as all are "
            "under `from __future__ import annotations`, has to name a type that is defined in the module, "
            "not inside of a function" % (name, type(error).__name__, error)) from None


def _class_names(cls):
    """ The names defined in the body of cls and of its bases """
    names = {}
    for klass in reversed(getattr(cls, '__mro__', ())):
        names.update(vars(klass))
    return names


def _compile_in(tp, global_names, local_names, compiler=None):
    """ compile_type(), or compiler, for a type in which names are looked up in these namespaces """
    previous = getattr(_context, 'names', None)
    _context.names = (global_names, local_names)
    try:
        return (compiler or compile_type)(tp)
    finally:
        _context.names = previous


def compile_type(tp):
    """
    The spec of a declared type. Raises TypeError if it is none of the
    types a message can be declared with.
    """
    try:
        return _cache[tp]
    except KeyError:
        pass
    except TypeError:   # not hashable
        return _compile(tp)
    names_met = getattr(_context, 'names_met', 0)
    spec = _compile(tp)
    if getattr(_context, 'names_met', 0) == names_met:
        # a type with a name in it is not kept: the name may mean something else elsewhere
        _cache[tp] = spec
    return spec


def port_spec(tp):
    """ The spec to keep for a port declared with tp: None if tp is unknown """
    spec = compile_type(tp)
    return None if spec.unknown else spec


def type_text(tp):
    """ A declared type in a few words; what it is called if it is none """
    try:
        return compile_type(tp).text
    except TypeError:
        return tp if isinstance(tp, str) else _type_name(tp)


########################################################################
# Can a port of one type be connected to a port of another
########################################################################


def _both(a, b, check):
    return a is None or b is None or check(a, b)


def _accepts_some(source_values, destination):
    for value in source_values:
        try:
            destination.decode(value)
            return True
        except MessageTypeError:
            pass
    return False


def _fits(src, dst):
    """ compatible() for two specs that are neither unknown nor unions """
    if isinstance(src, _literal_spec):
        return _accepts_some(src.values, dst)
    if isinstance(dst, _literal_spec):
        return _accepts_some(dst.values, src)
    if isinstance(src, _none_spec):
        return _accepts_some((None,), dst)
    if isinstance(src, _scalar_spec):
        return isinstance(dst, _scalar_spec) and src.kind in dst.ACCEPTS[dst.kind]
    if isinstance(src, _bytes_spec):
        return isinstance(dst, _bytes_spec) or (
            isinstance(dst, _array_spec) and dst.dtype in (None, numpy.dtype(numpy.uint8)))
    if isinstance(src, _array_spec):
        if isinstance(dst, _bytes_spec):
            return src.dtype in (None, numpy.dtype(numpy.uint8))
        return (isinstance(dst, _array_spec) and _both(src.dtype, dst.dtype, lambda a, b: a == b) and
                _both(getattr(src, 'shape', None), getattr(dst, 'shape', None), _shapes_fit))
    if isinstance(src, _list_spec):
        return isinstance(dst, _list_spec) and _both(src.item, dst.item, compatible)
    if isinstance(src, _tuple_spec):
        if not isinstance(dst, _tuple_spec):
            return False
        if src.items is not None and dst.items is not None:
            return len(src.items) == len(dst.items) and all(
                compatible(a, b) for a, b in zip(src.items, dst.items))
        if src.item is not None and dst.item is not None:
            return compatible(src.item, dst.item)
        for one, each in ((src.item, dst.items), (dst.item, src.items)):
            if one is not None and each is not None:
                return all(compatible(one, other) if one is src.item else compatible(other, one)
                           for other in each)
        return True
    if isinstance(src, _dict_spec):
        if isinstance(dst, _dict_spec):
            return _both(src.key, dst.key, compatible) and _both(src.value, dst.value, compatible)
        return _fits_dict(src, dst)
    if isinstance(src, _pdu_spec):
        return (isinstance(dst, _pdu_spec) and _both(src.dtype, dst.dtype, lambda a, b: a == b) and
                _both(src.meta, dst.meta, compatible) and
                _both(getattr(src, 'shape', None), getattr(dst, 'shape', None), _same_dimensions))
    return _fits_class(src, dst)


def _same_dimensions(a, b):
    """ Whether some array has both of two declared shapes, which travel with it """
    if a is ANY_SHAPE or b is ANY_SHAPE:
        return True
    return len(a) == len(b) and all(m is None or n is None or m == n for m, n in zip(a, b))


def _shapes_fit(a, b):
    """
    Whether elements sent with the declared shape a may arrive as the
    declared shape b: the two are the same where both name a dimension,
    or one of them is flat and has a size that the other can have.
    """
    if len(a) == len(b):
        return _same_dimensions(a, b)
    flat, other = (a, b) if len(a) == 1 else (b, a)
    if len(flat) != 1:
        return False
    return flat[0] is None or _shape_for(flat[0], other) is not None


def _fits_dict(src, dst):
    """ _fits() for a dict and what is no dict: a message class or a TypedDict is one """
    return isinstance(dst, _FIELD_SPECS)


def _fits_class(src, dst):
    """ _fits() for a message class or a TypedDict as the source """
    if not isinstance(src, _FIELD_SPECS):
        return False
    if isinstance(dst, _dict_spec):
        # the keys are the names of the fields, and what must be there must fit
        return _both(_named(_scalar_spec('str'), str, 'str'), dst.key, compatible) and all(
            _both(spec, dst.value, compatible) for _, spec, required in src.fields if required)
    if not isinstance(dst, _FIELD_SPECS):
        return False
    # classes that refer to themselves come by here again: that pair is then taken to fit
    comparing = _context.__dict__.setdefault('comparing', set())
    pair = (id(src), id(dst))
    if pair in comparing:
        return True
    comparing.add(pair)
    try:
        sent = {name: (spec, required) for name, spec, required in src.fields}
        for name, spec, required in dst.fields:
            if name not in sent:
                if required:
                    return False
            elif not _both(sent[name][0], spec, compatible):
                return False
        if dst.forbid_extra:
            taken = set(name for name, _, _ in dst.fields)
            return all(name in taken for name, (_, required) in sent.items() if required)
        return True
    finally:
        comparing.discard(pair)


def compatible(source, destination):
    """
    Whether an output message port declared with the spec source may be
    connected to an input message port declared with the spec destination.
    None stands for an unknown type.

    False only if no message that the output is allowed to send would be
    accepted by the input: float and str, list[int] and list[str]. An
    output that may send what the input refuses among other things is
    compatible: Optional[float] and float, float and int (a float that is
    sent is refused when it arrives). An unknown type is compatible with
    every type.
    """
    if source is None or destination is None or source.unknown or destination.unknown:
        return True
    if source is destination:
        return True
    if isinstance(source, _union_spec):
        return any(compatible(member, destination) for member in source.members)
    if isinstance(destination, _union_spec):
        return any(compatible(source, member) for member in destination.members)
    return _fits(source, destination)


########################################################################
# The types of the ports of a block
########################################################################

#: the attributes of a block that hold the specs of its typed ports, by name
_ATTRIBUTES = {'input': '_msg_input_types', 'output': '_msg_output_types'}


def set_port_type(block, direction, name, spec):
    """ Note the spec of a message port of block; None makes it unknown """
    types = block.__dict__.get(_ATTRIBUTES[direction])
    if spec is None:
        if types:
            types.pop(name, None)
        return
    if types is None:
        types = block.__dict__[_ATTRIBUTES[direction]] = {}
    types[name] = spec


def port_type(block, direction, name):
    """ The spec of a message port of a block, None if unknown """
    types = getattr(block, '__dict__', {}).get(_ATTRIBUTES[direction])
    return types.get(name) if types else None


def _port_name(port):
    """ The name of a message port given as a str or as a symbol PMT, or None """
    if isinstance(port, str):
        return port
    if isinstance(port, _pmt_base) and pmt.is_symbol(port):
        try:
            return pmt.symbol_to_string(port)
        except Exception:
            return None
    return None


def _block_text(block):
    try:
        return "%s '%s'" % (type(block).__name__, block.name())
    except Exception:
        return type(block).__name__


class message_port(object):
    """
    One message port of a block: its name, its direction and the type of
    the messages it carries, if the block declares one. Read-only; obtained
    from gr.message_ports(block).

    Attributes:

    block: the block, as it was given.

    direction: 'input' or 'output'.

    name: the name of the port (str), as used by msg_connect().

    type: the declared type of the messages, as it was written: float,
    typing.Optional[str], gr.PDU[numpy.uint8], a message class. None if
    the type is unknown, which is the case for a port without declaration
    and for every port of a C++ block.

    Two ports are equal if they are the same port of the same block.

        >>> class tuner(gr.msg_block):
        ...     msg_outputs = {"status": str}
        ...     @gr.msg_handler("freq")
        ...     def set_freq(self, freq: float):
        ...         pass
        >>> blk = tuner()
        >>> port = gr.message_ports(blk).inputs["freq"]
        >>> port
        <gr.message_port input 'freq' of tuner 'tuner': float>
        >>> port.block is blk, port.direction, port.name, port.type
        (True, 'input', 'freq', <class 'float'>)
        >>> port == gr.message_ports(blk)[0][0], port == gr.message_ports(blk).outputs["status"]
        (True, False)
        >>> gr.message_ports(blk).inputs["system"].type is None
        True
    """
    __slots__ = ('_block', '_direction', '_name', '_spec')

    def __init__(self, block, direction, name, spec=None):
        """ Made by gr.message_ports(), not by user code. """
        self._block = block
        self._direction = direction
        self._name = name
        self._spec = spec

    block = property(lambda self: self._block, doc="The block of this port.")
    direction = property(lambda self: self._direction, doc="'input' or 'output'.")
    name = property(lambda self: self._name, doc="The name of the port.")
    type = property(lambda self: None if self._spec is None else self._spec.declared,
                    doc="The declared type of the messages, or None if unknown.")

    def _type_text(self):
        return 'unknown' if self._spec is None else self._spec.text

    def _port_text(self):
        # "output 'status' of detector 'detector'"
        return "%s '%s' of %s" % (self._direction, self._name, _block_text(self._block))

    def __repr__(self):
        """ The direction, the name, the block and the type; 'unknown' for no type. """
        return '<gr.message_port %s: %s>' % (self._port_text(), self._type_text())

    def __eq__(self, other):
        """ Equal if it is the same port of the same block. """
        if not isinstance(other, message_port):
            return NotImplemented
        return (self._block is other._block and self._direction == other._direction and
                self._name == other._name)

    def __ne__(self, other):
        """ The opposite of ==. """
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        """ By block, direction and name, as ==. """
        return hash((id(self._block), self._direction, self._name))


class _message_port_tuple(tuple):
    """
    The message ports of one side of a block: a tuple of gr.message_port
    that also finds a port by its name: ports['freq'].
    """
    __slots__ = ()

    def __getitem__(self, index):
        if isinstance(index, str):
            for port in self:
                if port.name == index:
                    return port
            raise KeyError(index)
        return tuple.__getitem__(self, index)

    def names(self):
        """ The names of the ports """
        return tuple(port.name for port in self)


class _message_ports(tuple):
    """ What gr.message_ports() returns: the pair (inputs, outputs) """
    __slots__ = ()
    inputs = property(lambda self: self[0], doc="The input message ports: a tuple of gr.message_port.")
    outputs = property(lambda self: self[1], doc="The output message ports: a tuple of gr.message_port.")


def _make_message_ports(block, direction):
    try:
        ports = block.message_ports_in() if direction == 'input' else block.message_ports_out()
    except AttributeError:
        raise TypeError("%r is not a block: it has no message ports" % (block,)) from None
    names = [pmt.symbol_to_string(pmt.vector_ref(ports, i)) for i in range(pmt.length(ports))]
    # those of a hier block written in Python, which C++ does not list
    hier = getattr(block, '__dict__', {}).get(_HIER_ATTRIBUTE)
    if hier:
        names += [name for name in hier[direction] if name not in names]
    return _message_port_tuple(message_port(block, direction, name, port_type(block, direction, name))
                               for name in sorted(names))


def message_ports(block):
    """
    The message ports of any block as a pair (inputs, outputs), which also
    has them as attributes. Each is a tuple of gr.message_port objects in
    the order of their names, and gives a port by its name as well:

        inputs, outputs = gr.message_ports(blk)
        ports = gr.message_ports(blk)
        ports.inputs["freq"].type       # float, or None if unknown
        ports.outputs.names()           # ('detections', 'status')
        ports.outputs[0]
        # <gr.message_port output 'detections' of detector 'detector': dict>

    The type of a port is known where a Python block declares it: with the
    annotation of a gr.msg_handler() or gr.pdu_handler(), with a mapping in
    msg_outputs, with gr.MessageIn and gr.MessageOut as attributes of the
    class, or with message_port_register_out(port, type=...) and, in
    a hier block, message_port_register_hier_in/out(port, type=...). Every
    other port has the type None, unknown: those of C++ blocks, and those
    that Python blocks register without type.

    The ports are those that message_ports_in() and message_ports_out()
    of the block list, which includes the port 'system' that every block
    has. For a hier block written in Python they are the ports registered
    with message_port_register_hier_in/out(); a hier block of the C++
    library does not tell its message ports, and has none here.

    Stream ports are not included: see gr.stream_ports(). Raises TypeError
    for what is no block.

        >>> class detector(gr.msg_block):
        ...     msg_outputs = {"detections": dict, "status": str}
        ...     @gr.msg_handler("threshold")
        ...     def set_threshold(self, threshold: float):
        ...         pass
        >>> det = detector()
        >>> inputs, outputs = gr.message_ports(det)
        >>> inputs.names(), outputs.names()
        (('system', 'threshold'), ('detections', 'status'))
        >>> outputs[0]
        <gr.message_port output 'detections' of detector 'detector': dict>
        >>> gr.message_ports(det).inputs["threshold"].type
        <class 'float'>
        >>> class tuner(gr.msg_block):
        ...     @gr.msg_handler("freq")
        ...     def set_freq(self, freq: float):
        ...         pass
        >>> tb = gr.top_block()
        >>> tb.msg_connect(det, "status", tuner(), "freq")       # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        gnuradio.gr._msg_types.MessageTypeError: msg_connect: the message port 'status' of
        detector 'detector' sends str, and the message port 'freq' of tuner 'tuner' takes float
    """
    return _message_ports((_make_message_ports(block, 'input'), _make_message_ports(block, 'output')))


#: the attribute of a Python hier block with the names of its message
#: ports: {'input': [...], 'output': [...]}
_HIER_ATTRIBUTE = '_hier_msg_ports'


def add_hier_port(block, direction, name, declared_type):
    """ Note a message port that a Python hier block has registered, and its type """
    ports = block.__dict__.get(_HIER_ATTRIBUTE)
    if ports is None:
        ports = block.__dict__[_HIER_ATTRIBUTE] = {'input': [], 'output': []}
    if name not in ports[direction]:
        ports[direction].append(name)
    set_port_type(block, direction, name, port_spec(declared_type))


def _endpoint(block, port, direction, parent):
    """
    The spec of a port of block that msg_connect() of parent is given as
    the source ('output') or the destination ('input'), None if unknown.
    """
    attributes = getattr(block, '__dict__', None)
    name = _port_name(port)
    if name is None or not isinstance(attributes, dict):
        return None
    types = attributes.get(_ATTRIBUTES[direction])
    spec = types.get(name) if types else None
    if spec is None and block is parent:
        # inside of a hier block, its own input port is where messages come from
        types = attributes.get(_ATTRIBUTES['input' if direction == 'output' else 'output'])
        spec = types.get(name) if types else None
    return spec


def check_connection(parent, src, srcport, dst, dstport):
    """
    Raise MessageTypeError if the two message ports that parent is about to
    connect are declared with types that have no value in common. Does
    nothing if the type of either is unknown, whatever it is given.
    """
    source = _endpoint(src, srcport, 'output', parent)
    if source is None:
        return
    destination = _endpoint(dst, dstport, 'input', parent)
    if destination is None or compatible(source, destination):
        return
    raise MessageTypeError(
        destination.text, source.text,
        problem="msg_connect: the message port '%s' of %s sends %s, and the message port '%s' of %s takes %s" % (
            _port_name(srcport), _block_text(src), source.text,
            _port_name(dstport), _block_text(dst), destination.text))


########################################################################
# The annotations of handlers
########################################################################


def annotations(function, count=1):
    """
    The annotations of the count parameters that follow the first one
    (self) of function, as they are written: EMPTY for each that has none.
    """
    code = getattr(function, '__code__', None)
    declared = getattr(function, '__annotations__', None)
    if code is None or not declared:
        return (EMPTY,) * count
    names = code.co_varnames[1:code.co_argcount][:count]
    found = tuple(declared.get(name, EMPTY) for name in names)
    return found + (EMPTY,) * (count - len(found))


def _function_name(function):
    return getattr(function, '__qualname__', None) or getattr(function, '__name__', repr(function))


def handler_spec(function, cls=None, count=1):
    """
    The specs for the count parameters after self of a handler, from its
    annotations: a tuple with None for each parameter without annotation.
    Raises TypeError for an annotation that is no message type.
    """
    specs = []
    for annotation in annotations(function, count):
        if annotation is EMPTY:
            specs.append(None)
            continue
        try:
            specs.append(_compile_in(annotation, getattr(function, '__globals__', {}), _class_names(cls)))
        except TypeError as error:
            raise TypeError("%s: %s" % (_function_name(function), error)) from None
    return tuple(specs)


#: the specs that the data and the metadata of a PDU can be declared with
ARRAY_SPECS = (_array_spec,)
DICT_SPECS = (_dict_spec, _fields_spec)
