# Copyright 2012,2013 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#


from . import pmt_python as pmt
import array
import collections
import collections.abc
import ctypes
import numpy
import threading
import types

# SWIG isn't taking in the #define PMT_NIL;
# getting the singleton locally.
PMT_NIL = pmt.get_PMT_NIL()

# define missing


def pmt_to_tuple(p):
    elems = list()
    for i in range(pmt.length(p)):
        elem = pmt.tuple_ref(p, i)
        elems.append(pmt_to_python(elem))
    return tuple(elems)


def pmt_from_tuple(p):
    args = list(map(python_to_pmt, p))
    return pmt.make_tuple(*args)


def pmt_to_vector(p):
    v = list()
    for i in range(pmt.length(p)):
        elem = pmt.vector_ref(p, i)
        v.append(pmt_to_python(elem))
    return v


def pmt_from_vector(p):
    v = pmt.make_vector(len(p), PMT_NIL)
    for i, elem in enumerate(p):
        pmt.vector_set(v, i, python_to_pmt(elem))
    return v


def pmt_to_dict(p):
    d = dict()
    items = pmt.dict_items(p)
    for i in range(pmt.length(items)):
        pair = pmt.nth(i, items)
        k = pmt.car(pair)
        v = pmt.cdr(pair)
        d[pmt_to_python(k)] = pmt_to_python(v)
    return d


def pmt_from_dict(p):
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
    """ An integer PMT, or a uint64 PMT if the value only fits into that """
    x = int(x)
    if _LONG_MIN <= x <= _LONG_MAX:
        return pmt.from_long(x)
    if 0 <= x < (1 << 64):
        return pmt.from_uint64(x)
    raise IntegerRangeError("integer %d is out of range for a PMT" % x)


def pmt_from_buffer(p):
    """ A uniform vector PMT with a copy of the data of a buffer object """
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


def python_to_pmt(p):
    # PMTs are passed through, so already-converted values can be nested
    # in Python containers.
    if isinstance(p, pmt.pmt_base):
        return p
    if isinstance(p, _container_types):
        ids = _active.__dict__.setdefault('ids', set())
        if id(p) in ids:
            raise ValueError(
                "can't convert self-referential %s to pmt" % (type(p).__name__))
        ids.add(id(p))
        try:
            return _python_to_pmt(p)
        finally:
            ids.discard(id(p))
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
    """ Constructs PMT pair from two python elements """
    return pmt.cons(python_to_pmt(first), python_to_pmt(second))
