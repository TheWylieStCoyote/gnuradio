#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Mapping between dataclasses and dict PMTs.

``pmt.from_dataclass(obj)`` turns a dataclass instance into a dict PMT with
one item per field, keyed by the field name as a symbol.
``p.to_dataclass(Cls)`` turns such a dict PMT back into an instance.

    >>> @dataclasses.dataclass
    ... class Tune:
    ...     freq: float
    ...     gain: int = 10
    >>> p = pmt.from_dataclass(Tune(freq=915e6))
    >>> p
    ((freq . 9.15e+08) (gain . 10))
    >>> p.to_dataclass(Tune)
    Tune(freq=915000000.0, gain=10)
    >>> pmt.to_pmt({'freq': 915}).to_dataclass(Tune)
    Traceback (most recent call last):
        ...
    pmt.pmt_dataclass.DataclassError: Tune.freq: expected a real PMT for float, got PMT integer

Both directions are driven by the type annotations of the fields:

==========================  ===============================================
field type                  PMT
==========================  ===============================================
bool                        bool
int, numpy integer types    integer (uint64 if it doesn't fit a long)
float, numpy float types    real
complex, numpy complex      complex
str                         symbol
bytes                       u8vector
numpy.ndarray               uniform vector of the array's dtype
list[T]                     vector
tuple[T, ...], tuple[A, B]  tuple
dict[K, V]                  dict
a dataclass                 dict
Optional[T], T | None       the null PMT for None, else as T
Union[A, B]                 the first of A, B that fits
pmt.pmt_base                the PMT itself
typing.Any                  whatever pmt.to_pmt() / pmt.to_python() make
==========================  ===============================================

Reading is strict: a PMT has to be of the type the field asks for. An
integer PMT is not accepted for a float field, and a dict PMT has to have
exactly the keys the dataclass has fields (fields with a default may be
missing). Problems are reported as a DataclassError that names the place,
e.g. ``Config.radio.gains[2]: expected a real PMT for float, got PMT symbol``.

Note that the null PMT is the empty dict: for a field of type
``Optional[dict]``, an empty dict is read back as None.
"""

import ctypes
import dataclasses
import types
import typing

import numpy

from . import pmt_python as pmt
from . import pmt_extensions
from .pmt_to_python import python_to_pmt, pmt_to_python

pmt_base = pmt.pmt_base
_NoneType = type(None)
_UnionType = getattr(types, 'UnionType', None)  # the type of "A | B"; Python 3.10
# pmt.from_long() takes a C long, which is 32 bits wide on some platforms
_LONG_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_long) - 1)) - 1
_LONG_MIN = -_LONG_MAX - 1


class DataclassError(pmt.error, ValueError):
    """
    A PMT doesn't fit the dataclass it is to be read into, or a dataclass
    holds a value that doesn't fit its field's type.

    Attributes:
        path:    where the problem is, e.g. ``Config.radio.gains[2]``
        problem: what the problem is

    It is a ``pmt.error``, as all exceptions of the PMT library are, and a
    ValueError.
    """

    def __init__(self, path, problem):
        super().__init__("%s: %s" % (path, problem))
        self.path = path
        self.problem = problem


def _type_repr(tp):
    # Spelled out here, as str() of a typing construct differs between Python
    # versions (Union[int, float] became int | float in Python 3.14).
    if tp is type(None):
        return 'None'
    if tp is Ellipsis:
        return '...'
    args = typing.get_args(tp)
    if isinstance(tp, type) and not args:
        return tp.__name__
    if not args:
        return str(tp).replace('typing.', '')
    if _union_members(tp) is not None:
        return ' | '.join(_type_repr(arg) for arg in args)
    origin = typing.get_origin(tp)
    name = getattr(tp, '_name', None) or getattr(origin, '__name__', None) or str(origin)
    return '%s[%s]' % (name, ', '.join(_type_repr(arg) for arg in args))


def _describe(value):
    if isinstance(value, pmt_base):
        return "PMT %s" % value.type_name()
    return type(value).__name__


def _is_dataclass_type(tp):
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _fields(cls):
    """ The (field, type) pairs of the fields the constructor takes """
    hints = typing.get_type_hints(cls)
    return [(f, hints[f.name]) for f in dataclasses.fields(cls) if f.init]


def _union_members(tp):
    """ The member types if tp is a Union / Optional / A | B, else None """
    origin = typing.get_origin(tp)
    if origin is typing.Union or (_UnionType is not None and origin is _UnionType):
        return typing.get_args(tp)
    return None


def _array_dtype(tp):
    """ The dtype asked for by numpy.typing.NDArray[...], or None for any """
    args = typing.get_args(tp)
    if len(args) == 2:
        dtype_args = typing.get_args(args[1])
        if dtype_args and isinstance(dtype_args[0], type) and issubclass(dtype_args[0], numpy.generic):
            return numpy.dtype(dtype_args[0])
    return None


def _is_int(value):
    return isinstance(value, (int, numpy.integer)) and not isinstance(value, (bool, numpy.bool_))


def _is_float(value):
    return isinstance(value, (float, numpy.floating)) or _is_int(value)


def _is_complex(value):
    return isinstance(value, (complex, numpy.complexfloating)) or _is_float(value)


# ---------------------------------------------------------------------------
# Python -> PMT
# ---------------------------------------------------------------------------

def _encode(value, tp, path):
    def mismatch(expected):
        return DataclassError(path, "expected %s, got %s" % (expected, _describe(value)))

    if tp is typing.Any:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return _encode(value, type(value), path)
        try:
            return python_to_pmt(value)
        except ValueError as e:
            raise DataclassError(path, str(e)) from None

    members = _union_members(tp)
    if members is not None:
        if value is None and _NoneType in members:
            return pmt.get_PMT_NIL()
        members = [member for member in members if member is not _NoneType]
        if len(members) == 1:
            # Optional[T]: report what is wrong with the value as a T
            return _encode(value, members[0], path)
        for member in members:
            try:
                return _encode(value, member, path)
            except DataclassError:
                pass
        raise mismatch(_type_repr(tp))

    if tp is _NoneType:
        if value is not None:
            raise mismatch("None")
        return pmt.get_PMT_NIL()

    if tp is pmt_base:
        if not isinstance(value, pmt_base):
            raise mismatch("a PMT")
        return value

    if _is_dataclass_type(tp):
        if not isinstance(value, tp):
            raise mismatch(tp.__name__)
        d = pmt.make_dict()
        # dict_add() puts new items in front; add in reverse to keep the
        # order of the fields
        for field, field_type in reversed(_fields(tp)):
            item = _encode(getattr(value, field.name), field_type, "%s.%s" % (path, field.name))
            d = pmt.dict_add(d, pmt.intern(field.name), item)
        return d

    origin = typing.get_origin(tp) or tp
    args = typing.get_args(tp)

    if origin is bool:
        if not isinstance(value, (bool, numpy.bool_)):
            raise mismatch("bool")
        return pmt.from_bool(bool(value))

    if origin is int or (isinstance(origin, type) and issubclass(origin, numpy.integer)):
        if not _is_int(value):
            raise mismatch(_type_repr(tp))
        value = int(value)
        if _LONG_MIN <= value <= _LONG_MAX:
            return pmt.from_long(value)
        if 0 <= value < (1 << 64):
            return pmt.from_uint64(value)
        raise DataclassError(path, "integer %d is out of range for a PMT" % value)

    if origin is float or (isinstance(origin, type) and issubclass(origin, numpy.floating)):
        if not _is_float(value):
            raise mismatch(_type_repr(tp))
        return pmt.from_double(float(value))

    if origin is complex or (isinstance(origin, type) and issubclass(origin, numpy.complexfloating)):
        if not _is_complex(value):
            raise mismatch(_type_repr(tp))
        return pmt.from_complex(complex(value))

    if origin is str:
        if not isinstance(value, str):
            raise mismatch("str")
        return pmt.intern(value)

    if origin is bytes:
        if not isinstance(value, (bytes, bytearray)):
            raise mismatch("bytes")
        return pmt_extensions.from_numpy(numpy.frombuffer(bytes(value), dtype=numpy.uint8))

    if origin is numpy.ndarray:
        if not isinstance(value, numpy.ndarray):
            raise mismatch("a numpy array")
        dtype = _array_dtype(tp)
        if dtype is not None and value.dtype != dtype:
            raise DataclassError(path, "expected a numpy array of dtype %s, got dtype %s" %
                                 (dtype, value.dtype))
        try:
            return pmt_extensions.from_numpy(value)
        except TypeError as e:
            raise DataclassError(path, str(e)) from None

    if origin is list:
        if not isinstance(value, list):
            raise mismatch("list")
        item_type = args[0] if args else typing.Any
        v = pmt.make_vector(len(value), pmt.get_PMT_NIL())
        for i, item in enumerate(value):
            pmt.vector_set(v, i, _encode(item, item_type, "%s[%d]" % (path, i)))
        return v

    if origin is tuple:
        if not isinstance(value, tuple):
            raise mismatch("tuple")
        item_types = _tuple_item_types(args, len(value), path)
        items = [_encode(item, item_type, "%s[%d]" % (path, i))
                 for i, (item, item_type) in enumerate(zip(value, item_types))]
        return pmt.to_tuple(_pmt_list(items)) if items else pmt.make_tuple()

    if origin is dict:
        if not isinstance(value, dict):
            raise mismatch("dict")
        key_type, value_type = args if args else (typing.Any, typing.Any)
        d = pmt.make_dict()
        for k, item in reversed(list(value.items())):
            item_path = "%s[%r]" % (path, k)
            d = pmt.dict_add(d, _encode(k, key_type, item_path + " (key)"),
                             _encode(item, value_type, item_path))
        return d

    raise TypeError("%s: fields of type %s are not supported" % (path, _type_repr(tp)))


def _pmt_list(items):
    lst = pmt.get_PMT_NIL()
    for item in reversed(items):
        lst = pmt.cons(item, lst)
    return lst


def _tuple_item_types(args, length, path):
    """ The types of the items of a tuple of the given length """
    if not args:
        return [typing.Any] * length
    if len(args) == 2 and args[1] is Ellipsis:
        return [args[0]] * length
    if args == ((),):  # tuple[()] on old Pythons
        args = ()
    if len(args) != length:
        raise DataclassError(path, "expected a tuple of %d items, got %d" % (len(args), length))
    return list(args)


def from_dataclass(obj):
    """
    Convert a dataclass instance to a dict PMT, with one item per field.
    Nested dataclasses become nested dicts. See the module documentation of
    pmt.pmt_dataclass for how field types map to PMT types.

    Raises a DataclassError if a field holds a value that doesn't fit its
    annotated type, and a TypeError for anything that is not a dataclass
    instance.

        >>> @dataclasses.dataclass
        ... class Burst:
        ...     name: str
        ...     samples: numpy.ndarray
        >>> pmt.from_dataclass(Burst('a', numpy.array([1, 2], dtype=numpy.uint8)))
        ((name . a) (samples . #[1 2]))
    """
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError("from_dataclass() needs a dataclass instance, not %s" %
                        (obj.__name__ if isinstance(obj, type) else type(obj).__name__))
    return _encode(obj, type(obj), type(obj).__name__)


# ---------------------------------------------------------------------------
# PMT -> Python
# ---------------------------------------------------------------------------

def _decode(p, tp, path):
    def mismatch(expected):
        return DataclassError(path, "expected %s, got %s" % (expected, _describe(p)))

    if tp is typing.Any:
        try:
            return pmt_to_python(p)
        except ValueError as e:
            raise DataclassError(path, str(e)) from None

    members = _union_members(tp)
    if members is not None:
        if pmt.is_null(p) and _NoneType in members:
            return None
        members = [member for member in members if member is not _NoneType]
        if len(members) == 1:
            # Optional[T]: report what is wrong with the PMT as a T
            return _decode(p, members[0], path)
        for member in members:
            try:
                return _decode(p, member, path)
            except DataclassError:
                pass
        raise mismatch("a PMT for %s" % _type_repr(tp))

    if tp is _NoneType:
        if not pmt.is_null(p):
            raise mismatch("the null PMT")
        return None

    if tp is pmt_base:
        return p

    if _is_dataclass_type(tp):
        return _decode_dataclass(p, tp, path)

    origin = typing.get_origin(tp) or tp
    args = typing.get_args(tp)

    if origin is bool:
        if not pmt.is_bool(p):
            raise mismatch("a bool PMT")
        return pmt.to_bool(p)

    if origin is int or (isinstance(origin, type) and issubclass(origin, numpy.integer)):
        if not (pmt.is_integer(p) or pmt.is_uint64(p)):
            raise mismatch("an integer PMT for %s" % _type_repr(tp))
        value = int(p)
        if origin is int:
            return value
        info = numpy.iinfo(origin)
        if not info.min <= value <= info.max:
            raise DataclassError(path, "%d is out of range for %s" % (value, _type_repr(tp)))
        return origin(value)

    if origin is float or (isinstance(origin, type) and issubclass(origin, numpy.floating)):
        if not pmt.is_real(p):
            raise mismatch("a real PMT for %s" % _type_repr(tp))
        return origin(pmt.to_double(p))

    if origin is complex or (isinstance(origin, type) and issubclass(origin, numpy.complexfloating)):
        if not pmt.is_complex(p):
            raise mismatch("a complex PMT for %s" % _type_repr(tp))
        return origin(pmt.to_complex(p))

    if origin is str:
        if not pmt.is_symbol(p):
            raise mismatch("a symbol PMT for str")
        return pmt.symbol_to_string(p)

    if origin is bytes:
        if not pmt.is_u8vector(p):
            raise mismatch("a u8vector PMT for bytes")
        return p.view().tobytes()

    if origin is numpy.ndarray:
        if not pmt.is_uniform_vector(p):
            raise mismatch("a uniform vector PMT for a numpy array")
        dtype = _array_dtype(tp)
        if dtype is not None and p.dtype != dtype:
            raise mismatch("a uniform vector PMT of dtype %s" % dtype)
        return p.to_numpy()

    if origin is list:
        if not pmt.is_vector(p):
            raise mismatch("a vector PMT for list")
        item_type = args[0] if args else typing.Any
        return [_decode(item, item_type, "%s[%d]" % (path, i)) for i, item in enumerate(p)]

    if origin is tuple:
        if not pmt.is_tuple(p):
            raise mismatch("a tuple PMT")
        item_types = _tuple_item_types(args, len(p), path)
        return tuple(_decode(item, item_type, "%s[%d]" % (path, i))
                     for i, (item, item_type) in enumerate(zip(p, item_types)))

    if origin is dict:
        if not pmt.is_dict(p):
            raise mismatch("a dict PMT")
        key_type, value_type = args if args else (typing.Any, typing.Any)
        result = {}
        for k, item in p.items():
            key = _decode(k, key_type, "%s[%s] (key)" % (path, k))
            result[key] = _decode(item, value_type, "%s[%r]" % (path, key))
        return result

    raise TypeError("%s: fields of type %s are not supported" % (path, _type_repr(tp)))


def _decode_dataclass(p, cls, path):
    if not pmt.is_dict(p):
        raise DataclassError(path, "expected a dict PMT for %s, got %s" %
                             (cls.__name__, _describe(p)))
    items = {}
    for k, item in p.items():
        if not pmt.is_symbol(k):
            raise DataclassError(path, "key %s is a %s, expected a symbol PMT" % (k, _describe(k)))
        items[pmt.symbol_to_string(k)] = item

    fields = _fields(cls)
    names = [field.name for field, _ in fields]
    unexpected = [name for name in items if name not in names]
    if unexpected:
        raise DataclassError(path, "unexpected key%s %s; %s has the fields %s" % (
            "s" if len(unexpected) > 1 else "",
            ", ".join(repr(name) for name in sorted(unexpected)), cls.__name__,
            ", ".join(repr(name) for name in names)))
    missing = [field.name for field, _ in fields
               if field.name not in items and
               field.default is dataclasses.MISSING and
               field.default_factory is dataclasses.MISSING]
    if missing:
        raise DataclassError(path, "missing key%s %s" % (
            "s" if len(missing) > 1 else "", ", ".join(repr(name) for name in missing)))

    kwargs = {}
    for field, field_type in fields:
        if field.name in items:
            kwargs[field.name] = _decode(items[field.name], field_type,
                                         "%s.%s" % (path, field.name))
    return cls(**kwargs)


def to_dataclass(p, cls):
    """
    Read a dict PMT into an instance of the dataclass cls; the reverse of
    ``pmt.from_dataclass()``. Also available as ``p.to_dataclass(cls)``.

    Reading is strict. The dict has to have a key for every field without a
    default and no keys that are not fields, and every value has to be of
    the PMT type matching the type of its field (an integer PMT is not
    accepted for a float field). Otherwise a DataclassError is raised,
    naming the problem and where it is.

        >>> @dataclasses.dataclass
        ... class Tune:
        ...     freq: float
        ...     gain: int = 10
        >>> pmt.to_pmt({'freq': 915e6}).to_dataclass(Tune)
        Tune(freq=915000000.0, gain=10)
    """
    if not _is_dataclass_type(cls):
        raise TypeError("to_dataclass() needs a dataclass, not %r" % (cls,))
    if not isinstance(p, pmt_base):
        raise TypeError("to_dataclass() needs a PMT, not %s" % type(p).__name__)
    return _decode(p, cls, cls.__name__)


def _to_dataclass_method(self, cls):
    return to_dataclass(self, cls)


_to_dataclass_method.__name__ = 'to_dataclass'
_to_dataclass_method.__qualname__ = 'pmt_base.to_dataclass'
_to_dataclass_method.__doc__ = to_dataclass.__doc__
pmt_base.to_dataclass = _to_dataclass_method
