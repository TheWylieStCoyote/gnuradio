#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
The types that the value of a stream tag can be declared to have, and the
checked conversion between a Python value of such a type and its PMT. This
is what gr.tag_key is made of; it is not meant to be used directly.

    codec = _tag_types.codec(int)
    codec.name             # 'int', for messages
    codec.encode(64)       # the PMT; raises Mismatch for '64'
    codec.decode(p)        # the Python value; raises Mismatch if p is no integer

==========================  ==============================================
type                        PMT
==========================  ==============================================
int                         integer, or uint64 (not bool)
float                       real; an int is taken, and an integer PMT read
complex                     complex; int and float are taken and read
bool                        bool
str                         symbol
bytes                       u8vector
None                        the null PMT: a tag that only marks an item
numpy.uint64, numpy.int8..  integer of that range, read as int; numpy.uint64
                            is written as a uint64 PMT
numpy.ndarray               uniform vector of any dtype
numpy.typing.NDArray[T]     uniform vector of dtype T
typing.Tuple[A, B]          tuple with these items
typing.Tuple[A, ...]        tuple with any number of items of one type
a typing.NamedTuple         tuple with its fields, read as the NamedTuple
typing.Any, object          anything, as pmt.to_pmt() and pmt.to_python()
pmt.pmt_base                the PMT itself, not converted
==========================  ==============================================

Other types get their codec with register().
"""

import typing

import numpy
import pmt

_pmt_base = pmt.pmt_base
_UINT64_MAX = (1 << 64) - 1
# every C long holds these, so that pmt.from_long() can be called directly
_LONG_MIN, _LONG_MAX = -(1 << 31), (1 << 31) - 1


class Mismatch(TypeError):
    """ A value is not of the type asked for. It has no message: see describe(). """


class Codec(object):
    """
    A type for the value of a tag.

      type    --> the type as it was given
      name    --> how to write the type in a message
      encode  --> encode(value) is the PMT for a Python value of the type
      decode  --> decode(p) is the Python value of the PMT p

    encode and decode raise Mismatch for what is not of the type.
    """

    __slots__ = ('type', 'name', 'encode', 'decode')

    def __init__(self, type, name, encode, decode):
        self.type = type
        self.name = name
        self.encode = encode
        self.decode = decode

    def __repr__(self):
        return "<tag value type %s>" % self.name


_codecs = {}


def register(tp, name, encode, decode):
    """ Have codec(tp) be Codec(tp, name, encode, decode) """
    _codecs[tp] = Codec(tp, name, encode, decode)


def codec(tp):
    """
    The Codec of a type of the table above, or of a registered one. Raises a
    TypeError for a type there is none for.
    """
    try:
        found = _codecs.get(tp)
    except TypeError:
        # not hashable, so no type
        found = None
        tp = _Unhashable(tp)
    if found is None:
        found = _make(tp)
        _codecs[tp] = found
    return found


class _Unhashable(object):
    def __init__(self, value):
        self.value = value


def describe(value):
    """ What a value that was no match is, for a message: a PMT or a Python value """
    if isinstance(value, _pmt_base):
        text = str(value)
        if len(text) > 60:
            text = text[:57] + '...'
        return "the %s PMT %s" % (_pmt_kind(value), text)
    text = repr(value)
    if len(text) > 60:
        text = text[:57] + '...'
    return "%s %s" % (type(value).__name__, text)


_PMT_KINDS = (
    ('null', pmt.is_null), ('bool', pmt.is_bool), ('symbol', pmt.is_symbol),
    ('integer', pmt.is_integer), ('uint64', pmt.is_uint64), ('real', pmt.is_real),
    ('complex', pmt.is_complex), ('tuple', pmt.is_tuple),
    ('uniform vector', pmt.is_uniform_vector), ('vector', pmt.is_vector),
    ('dict', pmt.is_dict), ('pair', pmt.is_pair))


def _pmt_kind(p):
    for name, is_kind in _PMT_KINDS:
        if is_kind(p):
            return name
    return 'opaque'


# ---------------------------------------------------------------------------
# scalars
# ---------------------------------------------------------------------------

_INTS = (int, numpy.integer)
_REALS = (float, int, numpy.floating, numpy.integer)
_COMPLEXES = (complex, numpy.complexfloating) + _REALS
_BOOLS = (bool, numpy.bool_)

_is_integer = pmt.is_integer
_is_uint64 = pmt.is_uint64
_is_real = pmt.is_real
_to_long = pmt.to_long
_to_uint64 = pmt.to_uint64
_to_double = pmt.to_double
_from_long = pmt.from_long
_from_double = pmt.from_double


def _encode_int(value):
    if type(value) is not int:
        if not isinstance(value, _INTS) or isinstance(value, _BOOLS):
            raise Mismatch
        value = int(value)
    if _LONG_MIN <= value <= _LONG_MAX:
        return _from_long(value)
    try:
        # a long of 64 bits, or a uint64
        return pmt.to_pmt(value)
    except (ValueError, TypeError, OverflowError):
        raise Mismatch from None


def _decode_int(p):
    if _is_integer(p):
        return _to_long(p)
    if _is_uint64(p):
        return _to_uint64(p)
    raise Mismatch


def _encode_float(value):
    if type(value) is not float:
        if not isinstance(value, _REALS) or isinstance(value, _BOOLS):
            raise Mismatch
        value = float(value)
    return _from_double(value)


def _decode_float(p):
    if _is_real(p):
        return _to_double(p)
    return float(_decode_int(p))


def _encode_complex(value):
    if not isinstance(value, _COMPLEXES) or isinstance(value, _BOOLS):
        raise Mismatch
    return pmt.from_complex(complex(value))


def _decode_complex(p):
    if pmt.is_complex(p):
        return pmt.to_complex(p)
    return complex(_decode_float(p))


def _encode_bool(value):
    if value is True:
        return pmt.PMT_T
    if value is False:
        return pmt.PMT_F
    if isinstance(value, numpy.bool_):
        return pmt.PMT_T if value else pmt.PMT_F
    raise Mismatch


def _decode_bool(p):
    if pmt.is_bool(p):
        return pmt.to_bool(p)
    raise Mismatch


def _encode_str(value):
    if not isinstance(value, str):
        raise Mismatch
    return pmt.intern(value)


def _decode_str(p):
    if pmt.is_symbol(p):
        return pmt.symbol_to_string(p)
    raise Mismatch


def _encode_bytes(value):
    if not isinstance(value, (bytes, bytearray)):
        raise Mismatch
    return pmt.init_u8vector(len(value), list(value))


def _decode_bytes(p):
    if pmt.is_u8vector(p):
        return bytes(pmt.u8vector_elements(p))
    raise Mismatch


def _encode_none(value):
    if value is None:
        return pmt.PMT_NIL
    raise Mismatch


def _decode_none(p):
    if pmt.is_null(p):
        return None
    raise Mismatch


def _encode_any(value):
    # None is no PMT for a tag elsewhere either: it is pmt.PMT_NIL, or the type None
    if value is None:
        raise Mismatch
    try:
        return pmt.to_pmt(value)
    except (ValueError, TypeError, OverflowError):
        raise Mismatch from None


def _decode_any(p):
    try:
        return pmt.to_python(p)
    except ValueError:
        raise Mismatch from None


def _encode_pmt(value):
    if isinstance(value, _pmt_base):
        return value
    raise Mismatch


def _decode_pmt(p):
    return p


def _sized_int(tp):
    """ A numpy integer type: an int of its range; numpy.uint64 is a uint64 PMT """
    info = numpy.iinfo(tp)
    low, high = int(info.min), int(info.max)
    make = pmt.from_uint64 if tp is numpy.uint64 else _encode_int

    def encode(value):
        if type(value) is not int:
            if not isinstance(value, _INTS) or isinstance(value, _BOOLS):
                raise Mismatch
            value = int(value)
        if not low <= value <= high:
            raise Mismatch
        return make(value)

    def decode(p):
        value = _decode_int(p)
        if not low <= value <= high:
            raise Mismatch
        return value

    return Codec(tp, 'numpy.' + tp.__name__, encode, decode)


# ---------------------------------------------------------------------------
# arrays and tuples
# ---------------------------------------------------------------------------

def _array(tp, dtype):
    """ A uniform vector: of the dtype, or of any if None """

    def encode(value):
        if not isinstance(value, numpy.ndarray) or value.ndim != 1 or (
                dtype is not None and value.dtype != dtype):
            raise Mismatch
        try:
            p = pmt.to_pmt(value)
        except (ValueError, TypeError, OverflowError):
            raise Mismatch from None
        if not pmt.is_uniform_vector(p):
            raise Mismatch
        return p

    def decode(p):
        if not pmt.is_uniform_vector(p):
            raise Mismatch
        value = pmt.to_python(p)
        if dtype is not None and value.dtype != dtype:
            raise Mismatch
        return value

    name = 'numpy.ndarray' if dtype is None else 'numpy.ndarray of %s' % dtype
    return Codec(tp, name, encode, decode)


def _make_tuple(items):
    try:
        return pmt.make_tuple(*items)
    except TypeError:
        # a PMT tuple has at most 10 items
        raise Mismatch from None


def _tuple(tp, name, items, make=tuple):
    """ A PMT tuple of len(items) items; make() is given the list of values """
    encoders = [item.encode for item in items]
    decoders = [item.decode for item in items]
    length = len(items)
    tuple_ref = pmt.tuple_ref

    def encode(value):
        if not isinstance(value, tuple) or len(value) != length:
            raise Mismatch
        return _make_tuple([enc(v) for enc, v in zip(encoders, value)])

    def decode(p):
        if not pmt.is_tuple(p) or pmt.length(p) != length:
            raise Mismatch
        return make([dec(tuple_ref(p, i)) for i, dec in enumerate(decoders)])

    return Codec(tp, name, encode, decode)


def _homogeneous_tuple(tp, item):
    tuple_ref = pmt.tuple_ref

    def encode(value):
        if not isinstance(value, tuple):
            raise Mismatch
        return _make_tuple([item.encode(v) for v in value])

    def decode(p):
        if not pmt.is_tuple(p):
            raise Mismatch
        return tuple([item.decode(tuple_ref(p, i)) for i in range(pmt.length(p))])

    return Codec(tp, 'Tuple[%s, ...]' % item.name, encode, decode)


def _is_namedtuple(tp):
    return isinstance(tp, type) and issubclass(tp, tuple) and hasattr(tp, '_fields')


# ---------------------------------------------------------------------------
# type -> codec
# ---------------------------------------------------------------------------

for _tp, _name, _encode, _decode in (
        (int, 'int', _encode_int, _decode_int),
        (float, 'float', _encode_float, _decode_float),
        (complex, 'complex', _encode_complex, _decode_complex),
        (bool, 'bool', _encode_bool, _decode_bool),
        (str, 'str', _encode_str, _decode_str),
        (bytes, 'bytes', _encode_bytes, _decode_bytes),
        (None, 'None', _encode_none, _decode_none),
        (typing.Any, 'Any', _encode_any, _decode_any),
        (_pmt_base, 'a PMT', _encode_pmt, _decode_pmt)):
    register(_tp, _name, _encode, _decode)
# other ways to write these two; one codec, so that the keys are equal
_codecs[type(None)] = _codecs[None]
_codecs[object] = _codecs[typing.Any]


def _make(tp):
    if isinstance(tp, _Unhashable):
        raise _no_type(tp.value)
    if _is_namedtuple(tp):
        hints = getattr(tp, '__annotations__', {})
        items = [codec(hints.get(field, typing.Any)) for field in tp._fields]
        return _tuple(tp, tp.__name__, items, make=lambda values: tp(*values))
    if isinstance(tp, type):
        if issubclass(tp, numpy.integer):
            return _sized_int(tp)
        if issubclass(tp, numpy.floating):
            return Codec(tp, 'float', _encode_float, _decode_float)
        if issubclass(tp, numpy.complexfloating):
            return Codec(tp, 'complex', _encode_complex, _decode_complex)
        if tp is numpy.ndarray:
            return _array(tp, None)
        raise _no_type(tp)
    # typing.Tuple[...] and numpy.typing.NDArray[...]; typing.get_origin() is
    # of Python 3.8
    origin = getattr(tp, '__origin__', None)
    args = getattr(tp, '__args__', None) or ()
    if origin in (tuple, typing.Tuple) and args:
        if len(args) == 2 and args[1] is Ellipsis:
            return _homogeneous_tuple(tp, codec(args[0]))
        if args == ((),):
            args = ()
        items = [codec(arg) for arg in args]
        return _tuple(tp, 'Tuple[%s]' % ', '.join(item.name for item in items), items)
    if origin is numpy.ndarray:
        dtype = None
        if len(args) == 2:
            scalar = getattr(args[1], '__args__', None) or (None,)
            if isinstance(scalar[0], type) and issubclass(scalar[0], numpy.generic):
                dtype = numpy.dtype(scalar[0])
        return _array(tp, dtype)
    raise _no_type(tp)


def _no_type(tp):
    return TypeError(
        "%r is no type for the value of a tag: use int, float, complex, bool, str, bytes, "
        "None, a numpy integer type, numpy.ndarray, numpy.typing.NDArray[...], "
        "typing.Tuple[...], a typing.NamedTuple, typing.Any or pmt.pmt_base" % (tp,))
