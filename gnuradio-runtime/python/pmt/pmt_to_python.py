# Copyright 2012,2013 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#

"""
Conversion between Python objects and PMTs.

The two functions that matter are available from the package, as
``pmt.to_pmt()`` (``python_to_pmt`` here) and ``pmt.to_python()``
(``pmt_to_python`` here):

    >>> p = pmt.to_pmt({'freq': 915e6})
    >>> p
    ((freq . 9.15e+08))
    >>> pmt.to_python(p)
    {'freq': 915000000.0}

The other functions convert one kind of object each, and are what the two
are made of.
"""

from . import pmt_python as pmt
import array
import collections
import collections.abc
import ctypes
import numpy
import threading
import types
import warnings

# SWIG isn't taking in the #define PMT_NIL;
# getting the singleton locally.
PMT_NIL = pmt.get_PMT_NIL()

# define missing


def pmt_to_tuple(p):
    """ A tuple PMT as a Python tuple, its elements converted with pmt_to_python() """
    elems = list()
    for i in range(pmt.length(p)):
        elem = pmt.tuple_ref(p, i)
        elems.append(pmt_to_python(elem))
    return tuple(elems)


def pmt_from_tuple(p):
    """
    A tuple PMT from a Python tuple (or other sequence), its elements
    converted with python_to_pmt().
    """
    return tuple_from_pmts(list(map(python_to_pmt, p)))


def tuple_from_pmts(elements):
    """
    A tuple PMT of the given PMTs, however many there are; the make_tuple()
    of the C++ library takes ten at most.
    """
    if len(elements) <= 10:
        return pmt.make_tuple(*elements)
    as_list = pmt.get_PMT_NIL()
    for element in reversed(elements):
        as_list = pmt.cons(element, as_list)
    return pmt.to_tuple(as_list)


def pmt_to_vector(p):
    """ A vector PMT as a Python list, its elements converted with pmt_to_python() """
    v = list()
    for i in range(pmt.length(p)):
        elem = pmt.vector_ref(p, i)
        v.append(pmt_to_python(elem))
    return v


def pmt_from_vector(p):
    """
    A vector PMT from a Python list (or other sequence), its elements
    converted with python_to_pmt().
    """
    v = pmt.make_vector(len(p), PMT_NIL)
    for i, elem in enumerate(p):
        pmt.vector_set(v, i, python_to_pmt(elem))
    return v


def pmt_to_dict(p):
    """
    A dict PMT as a Python dict, keys and values converted with
    pmt_to_python(). Raises a TypeError for a key that converts to something
    unhashable, like a vector.
    """
    d = dict()
    items = pmt.dict_items(p)
    for i in range(pmt.length(items)):
        pair = pmt.nth(i, items)
        k = pmt.car(pair)
        v = pmt.cdr(pair)
        d[pmt_to_python(k)] = pmt_to_python(v)
    return d


def pmt_from_dict(p):
    """
    A dict PMT from a Python dict (or other mapping), keys and values
    converted with python_to_pmt(). An empty dict gives the null PMT, which
    is the empty dict PMT.
    """
    d = pmt.make_dict()
    for k, v in list(p.items()):
        # dict is immutable -> therefore pmt_dict_add returns the new dict
        d = pmt.dict_add(d, python_to_pmt(k), python_to_pmt(v))
    return d


numpy_mappings = {
    numpy.dtype(numpy.float32): (pmt.init_f32vector, float, pmt.f32vector_elements, pmt.is_f32vector),
    numpy.dtype(numpy.float64): (pmt.init_f64vector, float, pmt.f64vector_elements, pmt.is_f64vector),
    numpy.dtype(numpy.complex64): (pmt.init_c32vector, complex, pmt.c32vector_elements, pmt.is_c32vector),
    numpy.dtype(numpy.cdouble): (pmt.init_c64vector, complex, pmt.c64vector_elements, pmt.is_c64vector),
    numpy.dtype(numpy.int8): (pmt.init_s8vector, int, pmt.s8vector_elements, pmt.is_s8vector),
    numpy.dtype(numpy.int16): (pmt.init_s16vector, int, pmt.s16vector_elements, pmt.is_s16vector),
    numpy.dtype(numpy.int32): (pmt.init_s32vector, int, pmt.s32vector_elements, pmt.is_s32vector),
    numpy.dtype(numpy.int64): (pmt.init_s64vector, int, pmt.s64vector_elements, pmt.is_s64vector),
    numpy.dtype(numpy.uint8): (pmt.init_u8vector, int, pmt.u8vector_elements, pmt.is_u8vector),
    numpy.dtype(numpy.uint16): (pmt.init_u16vector, int, pmt.u16vector_elements, pmt.is_u16vector),
    numpy.dtype(numpy.uint32): (pmt.init_u32vector, int, pmt.u32vector_elements, pmt.is_u32vector),
    numpy.dtype(numpy.uint64): (pmt.init_u64vector, int, pmt.u64vector_elements, pmt.is_u64vector),
}

uvector_mappings = dict(
    [(numpy_mappings[key][3], (numpy_mappings[key][2], key)) for key in numpy_mappings])


# The entries of the mappings above for which the data can be copied as one
# block: the uniform vector type has the item type of the numpy dtype.
# (Entries that were changed or added from outside take the generic path.)
_block_copy_dtypes = dict(numpy_mappings)
_block_copy_checks = dict(
    (test_func, uvector_mappings[test_func]) for test_func in uvector_mappings)


def numpy_to_uvector(numpy_array):
    """
    A uniform vector PMT with a copy of the elements of a numpy array, of the
    type matching its dtype (uint8 -> u8vector, complex64 -> c32vector, ...).
    Uniform vectors have one dimension: other arrays are flattened.

    Raises a ValueError for a dtype no uniform vector type matches, like
    bool or float16.

        >>> numpy_to_uvector(numpy.array([[1, 2], [3, 4]], dtype=numpy.int16))
        #[1 2 3 4]
    """
    if not numpy_array.dtype.isnative:
        # uniform vectors are in the byte order of the machine
        numpy_array = numpy_array.astype(numpy_array.dtype.newbyteorder('='))
    try:
        mapping = numpy_mappings[numpy_array.dtype]
        if _block_copy_dtypes.get(numpy_array.dtype) is mapping:
            return pmt._uvector_from_array(
                numpy.ascontiguousarray(numpy_array).reshape(-1))
        pc = list(map(mapping[1], numpy.ravel(numpy_array)))
        return mapping[0](numpy_array.size, pc)
    except KeyError:
        raise ValueError(
            "unsupported numpy array dtype for conversion to pmt %s" % (numpy_array.dtype))


def uvector_to_numpy(uvector):
    """
    A uniform vector PMT as a new numpy array of the matching dtype.

        >>> uvector_to_numpy(pmt.init_f32vector(2, [0.5, 1.5]))
        array([0.5, 1.5], dtype=float32)
    """
    match = None
    for test_func in list(uvector_mappings.keys()):
        if test_func(uvector):
            match = uvector_mappings[test_func]
            if _block_copy_checks.get(test_func) is match:
                return numpy.array(pmt._uvector_view(uvector), dtype=match[1])
            return numpy.array(match[0](uvector), dtype=match[1])
    else:
        raise ValueError(
            "unsupported uvector data type for conversion to numpy array %s" % (uvector))


class IntegerRangeError(OverflowError, TypeError):
    """
    Raised for a Python int that no PMT can hold. (Also a TypeError, as that
    is what such an int used to be reported with.)
    """


# pmt.from_long() takes a C long, which is 32 bits wide on some platforms
_LONG_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_long) - 1)) - 1
_LONG_MIN = -_LONG_MAX - 1


def pmt_from_int(x):
    """
    An integer PMT, or a uint64 PMT if the value only fits into that. Raises
    an IntegerRangeError if it fits into neither.

        >>> pmt_from_int(-5).is_integer()
        True
        >>> pmt_from_int(2**64 - 1).is_uint64()
        True
    """
    x = int(x)
    if _LONG_MIN <= x <= _LONG_MAX:
        return pmt.from_long(x)
    if 0 <= x < (1 << 64):
        return pmt.from_uint64(x)
    raise IntegerRangeError("integer %d is out of range for a PMT" % x)


def pmt_from_buffer(p):
    """
    A uniform vector PMT with a copy of the data of a buffer object: a
    u8vector for bytes and bytearray, and of the type matching the item type
    for memoryview and array.array.

        >>> pmt_from_buffer(b'abc')
        #[97 98 99]
    """
    if isinstance(p, (bytes, bytearray)):
        return numpy_to_uvector(numpy.frombuffer(p, dtype=numpy.uint8))
    # memoryview and array.array have an item type of their own
    return numpy_to_uvector(numpy.asarray(p))


# Python types without a row in type_mappings below; these are only looked
# at for values none of the rows accepts. (type or types, from python)
_iterable_types = (set, frozenset, range, collections.deque, types.GeneratorType,
                   collections.abc.KeysView, collections.abc.ValuesView,
                   collections.abc.ItemsView)
_more_type_mappings = (
    (numpy.bool_, lambda x: pmt.from_bool(bool(x))),
    (numpy.integer, pmt_from_int),
    (numpy.floating, lambda x: pmt.from_double(float(x))),
    (numpy.complexfloating, lambda x: pmt.from_complex(complex(x))),
    ((bytes, bytearray, memoryview, array.array), pmt_from_buffer),
    (collections.abc.Mapping, lambda x: pmt_from_dict(x)),
    (_iterable_types, lambda x: pmt_from_vector(list(x))),
)
_container_types = (list, tuple, dict, collections.abc.Mapping) + _iterable_types


type_mappings = (  # python type, check pmt type, to python, from python
    (None, pmt.is_null, lambda x: None, lambda x: PMT_NIL),
    (bool, pmt.is_bool, pmt.to_bool, pmt.from_bool),
    (str, pmt.is_symbol, pmt.symbol_to_string, pmt.string_to_symbol),
    (str, lambda x: False, None, lambda x: pmt.string_to_symbol(x.encode('utf-8'))),
    (int, pmt.is_integer, pmt.to_long, lambda x: pmt_from_int(x)),
    (int, pmt.is_uint64, lambda x: int(pmt.to_uint64(x)), pmt.from_uint64),
    (float, pmt.is_real, pmt.to_double, pmt.from_double),
    (complex, pmt.is_complex, pmt.to_complex, pmt.from_complex),
    (tuple, pmt.is_tuple, pmt_to_tuple, pmt_from_tuple),
    (list, pmt.is_vector, pmt_to_vector, pmt_from_vector),
    (dict, pmt.is_dict, pmt_to_dict, pmt_from_dict),
    (tuple, pmt.is_pair, lambda x: (pmt_to_python(pmt.car(x)), pmt_to_python(
        pmt.cdr(x))), lambda x: pmt.cons(python_to_pmt(x[0]), python_to_pmt(x[1]))),
    (numpy.ndarray, pmt.is_uniform_vector, uvector_to_numpy, numpy_to_uvector),
)


def pmt_to_python(p):
    """
    Convert a PMT, with everything nested in it, to Python objects.
    Available as ``pmt.to_python(p)``, ``p.to_python()`` and ``p.value``.

    ==========================  ==========================================
    PMT                         Python
    ==========================  ==========================================
    null                        None
    bool                        bool
    symbol                      str
    integer, uint64             int
    real                        float
    complex                     complex
    tuple                       tuple
    vector                      list
    dict                        dict
    pair                        tuple of two: (car, cdr)
    uniform vector              numpy.ndarray of the matching dtype
    ==========================  ==========================================

        >>> pmt.to_python(pmt.from_long(7))
        7
        >>> pmt.to_python(pmt.intern("rx"))
        'rx'
        >>> pmt.to_python(pmt.to_pmt({'gains': [10, 2.5]}))
        {'gains': [10, 2.5]}
        >>> pmt.to_python(pmt.init_u8vector(3, [1, 2, 3]))
        array([1, 2, 3], dtype=uint8)

    The null PMT is also the empty dict and the empty list, all three
    convert to None. A list, being a chain of pairs, converts to nested
    tuples:

        >>> pmt.to_python(pmt.make_dict()) is None
        True
        >>> pmt.to_python(pmt.list2(pmt.from_long(1), pmt.from_long(2)))
        (1, (2, None))

    A dict with a key that can't be the key of a Python dict, like a vector,
    converts as the list of pairs it is made of, to nested tuples.

    Raises a ValueError for a PMT that has no Python counterpart, which is
    one that holds a C++ object (``p.is_any()``).
    """
    for python_type, pmt_check, to_python, from_python in type_mappings:
        if pmt_check(p):
            try:
                return to_python(p)
            # TODO: make pybind11 handle wrong_type, convert to type error
            except (RuntimeError, TypeError, ValueError):
                # This exception will be handled by the general failure case
                pass
    raise ValueError("can't convert %s type to pmt (%s)" % (type(p), p))


# Containers currently being converted by python_to_pmt (per thread), used
# to detect self-referential containers.
_active = threading.local()

# Types python_to_pmt() converts by itself, and for which it neither looks
# for a __pmt__ method nor for a registered converter. (Their subclasses are
# looked at for both.)
_plain_types = frozenset((type(None), bool, str, int, float, complex, tuple, list, dict,
                          numpy.ndarray, bytes, bytearray))

# type -> function making a PMT, or what python_to_pmt() makes one of, of an
# instance; see register_converter()
_converters = {}


def register_converter(cls, function=None):
    """
    Have ``pmt.to_pmt()`` convert the instances of a class, and of its
    subclasses, with a function. This is for classes that can't be given a
    ``__pmt__()`` method, like those of the standard library:

        >>> import datetime
        >>> pmt.register_converter(datetime.date, lambda d: d.isoformat())
        >>> pmt.to_pmt({'day': datetime.date(2026, 5, 17)})
        ((day . 2026-05-17))
        >>> pmt.unregister_converter(datetime.date)

    The function is given the instance, and returns a PMT or any Python
    value ``pmt.to_pmt()`` converts. Without the function, this is a
    decorator for it:

        >>> import fractions
        >>> @pmt.register_converter(fractions.Fraction)
        ... def fraction_to_pmt(f):
        ...     return (f.numerator, f.denominator)
        >>> pmt.to_pmt(fractions.Fraction(3, 4))
        {3 4}
        >>> pmt.unregister_converter(fractions.Fraction)

    For an instance of several registered classes, the converter of the one
    that comes first in the order its methods are looked up in is used. A
    ``__pmt__()`` method takes precedence over a converter.

    The types ``pmt.to_pmt()`` converts by itself when a value is exactly of
    that type (None, bool, str, int, float, complex, tuple, list, dict,
    numpy.ndarray, bytes, bytearray) can't be registered: a ValueError is
    raised. Their subclasses can. Conversion from PMTs is not affected: a PMT
    does not tell what it was made from.
    """
    if function is None:
        def decorator(function):
            register_converter(cls, function)
            return function
        return decorator
    if not isinstance(cls, type):
        raise TypeError("a converter is registered for a class, not for %r" % (cls,))
    if not callable(function):
        raise TypeError("the converter of %s has to be callable, %r is not" % (
            cls.__name__, function))
    if cls in _plain_types or cls is object or issubclass(cls, pmt.pmt_base):
        raise ValueError("no converter can be registered for %s" % cls.__name__)
    _converters[cls] = function


def unregister_converter(cls):
    """
    Remove the converter registered for a class with
    ``pmt.register_converter()``. Raises a KeyError if there is none.
    """
    del _converters[cls]


def _converter(cls):
    """ What makes a PMT of an instance of cls and its name, if anything does """
    hook = getattr(cls, '__pmt__', None)
    if hook is not None:
        return hook, '%s.__pmt__()' % cls.__name__
    if _converters:
        for base in cls.__mro__:
            function = _converters.get(base)
            if function is not None:
                return function, 'the converter of %s' % base.__name__
    return None, None


def python_to_pmt(p, dtype=None, strict=None):
    """
    Convert a Python object, with everything nested in it, to a PMT.
    Available as ``pmt.to_pmt(p)``.

    ==============================  ======================================
    Python                          PMT
    ==============================  ======================================
    None                            null (``pmt.PMT_NIL``)
    bool, numpy.bool_               bool
    str                             symbol
    int, numpy integers             integer; uint64 if too large for that
    float, numpy floats             real
    complex, numpy complex          complex
    tuple                           tuple
    list, set, frozenset, range,    vector
    deque, generator, dict views
    dict, other mappings            dict
    numpy.ndarray                   uniform vector matching the dtype
    bytes, bytearray                u8vector
    memoryview, array.array         uniform vector matching the item type
    a PMT                           that PMT, as it is
    ==============================  ======================================

        >>> pmt.to_pmt(7)
        7
        >>> pmt.to_pmt("rx")
        rx
        >>> pmt.to_pmt((1, 2.5, 'a'))
        {1 2.5 a}
        >>> pmt.to_pmt({'gains': [10, 2.5]})
        ((gains . #(10 2.5)))
        >>> pmt.to_pmt(numpy.array([1, 2, 3], dtype=numpy.uint8))
        #[1 2 3]

    As PMTs are passed through, values that are PMTs already can be mixed
    with ones that are not:

        >>> pmt.to_pmt({'n': pmt.from_uint64(3), 'on': True})
        ((on . #t) (n . 3))

    Objects of other classes are converted if the class says how, with a
    ``__pmt__()`` method that returns a PMT or any value from the table:

        >>> class Tune:
        ...     def __init__(self, freq, gain):
        ...         self.freq, self.gain = freq, gain
        ...     def __pmt__(self):
        ...         return {'freq': self.freq, 'gain': self.gain}
        >>> pmt.to_pmt([Tune(915e6, 10)])
        #(((gain . 10) (freq . 9.15e+08)))

    The method is also used for subclasses of the types in the table, an
    enum.IntEnum say, in place of what the table says. For classes that
    can't be given the method, see ``pmt.register_converter()``.

    Some values don't come back from ``pmt.to_python()`` as they went in.
    An empty dict gives the null PMT, which converts to None. Arrays of more
    than one dimension are flattened, as uniform vectors have one dimension
    only. Sets, ranges and the like come back as lists, bytes as an array of
    uint8.

    Raises a ValueError for an object of any other type, for an array of a
    dtype without a uniform vector type (bool, float16, ...) and for a
    container that contains itself. An int that fits neither a long nor a
    uint64 raises an IntegerRangeError, which is an OverflowError.

    **dtype** asks for numbers of one type. With it, a list, or any other
    sequence or iterable of numbers, becomes a uniform vector, which is what
    blocks expect as the data of a PDU, in place of a vector of PMTs:

        >>> pmt.to_pmt([0.5, 1.5])
        #(0.5 1.5)
        >>> pmt.to_pmt([0.5, 1.5], dtype=numpy.float32).type_name()
        'f32vector'
        >>> pmt.to_pmt(range(4), dtype='uint8')
        #[0 1 2 3]

    An array or uniform vector PMT of another type is converted to it. A
    single number becomes the PMT that holds numbers of that type: a uint64
    for uint64, an integer for the other integer types, a real for the float
    and a complex for the complex types.

        >>> pmt.to_pmt(3, dtype=numpy.uint64).type_name()
        'uint64'
        >>> pmt.to_pmt(3, dtype=float)
        3

    The dtype is one of the twelve that have a uniform vector type, or a
    ValueError is raised. It applies to p as a whole, not to what is nested
    in it: anything that is neither a number nor made of numbers, like a
    dict or a str, raises a TypeError. The numbers are converted as numpy
    does with ``astype()``: 1.5 becomes 1 and 300 becomes 44 as a uint8. (A
    number too large for 64 bits raises an OverflowError, though.)

    **strict=True** raises a ``pmt.LossyConversionError``, which is a
    ValueError, where something would be lost without notice otherwise:

    - an empty dict, which becomes the null PMT and is read back as None
    - an array that does not have one dimension, which is flattened
    - a set, whose elements have no order that could be kept
    - a dict with keys that become the same PMT, like 'a' and pmt.intern('a')
    - with dtype, a number the dtype can't hold: a fraction or a number out
      of range for an integer type, an imaginary part for a type that is not
      complex. (Rounding to the precision of a float type does not count.)

        >>> pmt.to_pmt({'meta': {}}, strict=True)
        Traceback (most recent call last):
            ...
        pmt.pmt_to_python.LossyConversionError: an empty dict becomes the null PMT, which is read back as None
        >>> pmt.to_pmt([1, 300], dtype=numpy.uint8, strict=True)
        Traceback (most recent call last):
            ...
        pmt.pmt_to_python.LossyConversionError: 300 is out of range for uint8

    This holds for everything nested in p as well. The default, None, is not
    strict, except in a ``__pmt__()`` method or converter that is called by
    a strict conversion: there it is as strict as that.
    """
    if dtype is None and strict is None:
        return _to_pmt(p)
    state = _active.__dict__
    outer = state.get('strict', False)
    if strict is not None:
        state['strict'] = bool(strict)
    try:
        if dtype is not None:
            return _to_pmt_of_dtype(p, dtype, state.get('strict', False))
        return _to_pmt(p)
    finally:
        state['strict'] = outer


class LossyConversionError(pmt.error, ValueError):
    """
    Raised by ``pmt.to_pmt(p, strict=True)`` for a value that can't be
    converted to a PMT without losing something. A ValueError.
    """


def _check_lossless(p):
    """ Raise a LossyConversionError for what to_pmt() loses something of """
    if isinstance(p, collections.abc.Mapping):
        if len(p) == 0:
            raise LossyConversionError(
                "an empty dict becomes the null PMT, which is read back as None")
    elif isinstance(p, (numpy.ndarray, memoryview)):
        if p.ndim != 1:
            raise LossyConversionError(
                "an array of %d dimensions would be flattened: uniform vectors have one" % p.ndim)
    elif isinstance(p, (set, frozenset)):
        raise LossyConversionError(
            "the elements of a %s have no order that could be kept in a vector" %
            type(p).__name__)


def _is_lossless(source, cast):
    """ Whether all numbers of the array source are what they are in cast, or name one """
    if cast.dtype.kind == 'c' or source.size == 0:
        return None
    if source.dtype.kind == 'c':
        if numpy.any(source.imag != 0):
            return source[source.imag != 0].flat[0]
        source = source.real
    if cast.dtype.kind == 'f':
        return None
    info = numpy.iinfo(cast.dtype)
    flat = source.reshape(-1)
    if source.dtype.kind == 'f':
        bad = ~numpy.isfinite(flat) | (flat != numpy.floor(flat))
        if numpy.any(bad):
            return flat[bad][0]
    for extreme in (flat.min(), flat.max()):
        if not info.min <= int(extreme) <= info.max:
            return extreme
    return None


def _cast(source, dtype, strict):
    """ The array source as one of the dtype, as astype() makes it """
    if source.dtype == dtype:
        return source
    with warnings.catch_warnings():
        # that an imaginary part is dropped is what was asked for, or an error
        warnings.simplefilter('ignore')
        with numpy.errstate(all='ignore'):
            cast = source.astype(dtype)
    if strict:
        lost = _is_lossless(source, cast)
        if lost is not None:
            value = lost.item()
            raise LossyConversionError(
                "%r %s %s" % (value, "is out of range for" if isinstance(value, int) or (
                    isinstance(value, float) and value == numpy.floor(value))
                    else "can't be held by", dtype))
    return cast


_numbers = (bool, int, float, complex, numpy.number, numpy.bool_)


def _to_pmt_of_dtype(p, dtype, strict):
    dtype = numpy.dtype(dtype)
    if not dtype.isnative:
        dtype = dtype.newbyteorder('=')
    if dtype not in numpy_mappings:
        raise ValueError("no uniform vector type for dtype %s" % dtype)
    if isinstance(p, pmt.pmt_base):
        if not pmt.is_uniform_vector(p):
            raise TypeError("dtype is for numbers and sequences of numbers, not for a PMT "
                            "that is not a uniform vector")
        source = uvector_to_numpy(p)
        if source.dtype == dtype:
            return p
        return numpy_to_uvector(_cast(source, dtype, strict))
    if isinstance(p, _numbers):
        value = _cast(numpy.asarray(p), dtype, strict)[()]
        if dtype.kind == 'c':
            return pmt.from_complex(complex(value))
        if dtype.kind == 'f':
            return pmt.from_double(float(value))
        if dtype == numpy.uint64:
            return pmt.from_uint64(int(value))
        return pmt_from_int(int(value))
    if p is None or isinstance(p, (str, collections.abc.Mapping)) or not isinstance(
            p, (collections.abc.Iterable, memoryview)):
        raise TypeError("dtype is for numbers and sequences of numbers, not for %s" %
                        type(p).__name__)
    if strict:
        _check_lossless(p)
    if isinstance(p, (bytes, bytearray)):
        source = numpy.frombuffer(p, dtype=numpy.uint8)
    else:
        if not isinstance(p, (numpy.ndarray, memoryview, array.array, list, tuple)):
            p = list(p)
        source = numpy.asarray(p)
    if strict and source.ndim != 1:
        raise LossyConversionError(
            "an array of %d dimensions would be flattened: uniform vectors have one" %
            source.ndim)
    if source.size == 0:
        source = source.astype(dtype)
    kind = source.dtype.kind
    if kind in 'biufc' and not (
            dtype.kind in 'iu' and kind == 'f' and isinstance(p, (list, tuple)) and
            numpy.any(numpy.abs(source) >= 2.0 ** 53) and
            any(isinstance(e, int) and abs(e) >= 2 ** 53 for e in p)):
        return numpy_to_uvector(_cast(source, dtype, strict))
    # Not what numpy has a type of numbers for, or one that does not hold
    # them exactly: ints that need more than 64 bits, or 64 bits next to
    # negative ones. numpy is given the numbers one by one.
    elements = source.reshape(-1).tolist() if kind == 'O' else list(p)
    if not all(isinstance(e, _numbers) for e in elements):
        raise TypeError("dtype is for numbers and sequences of numbers, not for a sequence "
                        "with %s" % next(type(e).__name__ for e in elements
                                         if not isinstance(e, _numbers)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cast = numpy.asarray(elements, dtype=dtype)
    except OverflowError:
        if strict:
            raise LossyConversionError("not all of the numbers are in the range of %s" %
                                       dtype) from None
        raise
    if strict and cast.astype(object).tolist() != elements:
        raise LossyConversionError("not all of the numbers can be held by %s" % dtype)
    return numpy_to_uvector(cast)


def _to_pmt(p):
    # PMTs are passed through, so already-converted values can be nested
    # in Python containers.
    if isinstance(p, pmt.pmt_base):
        return p
    strict = _active.__dict__.get('strict')
    if strict:
        _check_lossless(p)
    cls = type(p)
    if cls not in _plain_types:
        convert, name = _converter(cls)
        if convert is not None:
            ids = _active.__dict__.setdefault('ids', set())
            if id(p) in ids:
                raise ValueError("can't convert %s to pmt: %s gives the object itself" % (
                    cls.__name__, name))
            ids.add(id(p))
            try:
                # what it returns may be a PMT, or what makes one
                return python_to_pmt(convert(p))
            finally:
                ids.discard(id(p))
    if isinstance(p, _container_types):
        ids = _active.__dict__.setdefault('ids', set())
        if id(p) in ids:
            raise ValueError(
                "can't convert self-referential %s to pmt" % (type(p).__name__))
        ids.add(id(p))
        try:
            result = _python_to_pmt(p)
        finally:
            ids.discard(id(p))
        if strict and isinstance(p, collections.abc.Mapping) and pmt.length(result) != len(p):
            raise LossyConversionError(
                "%d of the keys of a dict become the same PMT as another key" %
                (len(p) - pmt.length(result)))
        return result
    return _python_to_pmt(p)


def _python_to_pmt(p):
    for python_type, pmt_check, to_python, from_python in type_mappings:
        if python_type is None:
            if p is None:
                return from_python(p)
        elif isinstance(p, python_type):
            return from_python(p)
    for python_type, from_python in _more_type_mappings:
        if isinstance(p, python_type):
            return from_python(p)
    raise ValueError("can't convert %s type to pmt (%s)" % (type(p), p))


def python_to_pair(first, second):
    """
    A pair PMT from two Python objects, each converted with python_to_pmt().
    Available as ``pmt.to_pair(first, second)``.

        >>> pmt.to_pair('freq', 915e6)
        (freq . 9.15e+08)
    """
    return pmt.cons(python_to_pmt(first), python_to_pmt(second))
