#
# Copyright 2011 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# The presence of this file turns this directory into a Python package

'''
Polymorphic Types.

The type can really be used to store anything, but also has simple
conversion methods for common data types such as bool, long, or a
vector.

The polymorphic type simplifies message passing between blocks, as all
of the data is of the same type, including the message. Tags also use
PMTs as data type, so a stream tag can be of any logical data type. In
a sense, PMTs are a way to extend C++' strict typing with something
more flexible.

The PMT library supports the following major types:
bool, symbol (string), integer, real, complex, null, pair, list,
vector, dict, uniform_vector, any (std::any cast)

In Python, PMTs are made from Python objects with to_pmt() and turned back
into them with to_python():

    >>> import pmt
    >>> msg = pmt.to_pmt({'freq': 915e6, 'gains': [10, 2.5]})
    >>> msg
    ((gains . #(10 2.5)) (freq . 9.15e+08))
    >>> pmt.to_python(msg) == {'freq': 915e6, 'gains': [10, 2.5]}
    True

A PMT of one type is made with the function for that type, and read with
its counterpart:

    >>> pmt.to_long(pmt.from_long(7))
    7
    >>> pmt.symbol_to_string(pmt.intern("rx"))
    'rx'

Dicts, vectors, tuples and uniform vectors can be used much like the Python
containers; dicts are immutable, dict_add() returns a new one:

    >>> float(msg['freq'])
    915000000.0
    >>> 'gains' in msg, len(msg)
    (True, 2)
    >>> pmt.dict_add(msg, pmt.intern('name'), pmt.intern('rx'))['name']
    rx

PMTs are compared with equal(); "==" tells whether two are the same object:

    >>> pmt.equal(pmt.from_long(7), pmt.from_long(7))
    True
    >>> pmt.from_long(7) == pmt.from_long(7)
    False

See help(pmt.pmt_base) for the methods of PMT objects, help(pmt.to_pmt) and
help(pmt.to_python) for the conversions, and help(pmt.make_pdu) for PDUs. The
program gnuradio-runtime/examples/pmt/pmt_python_api.py shows all of it.
'''


import os
import warnings as _warnings

# python3.8 and up need to have the dll search path set
# https://docs.python.org/3/whatsnew/3.8.html#bpo-36085-whatsnew
if os.name == 'nt' and hasattr(os, 'add_dll_directory'):
    root_dir = __file__
    for i in range(5):  # limit search depth
        root_dir = os.path.dirname(root_dir)
        bin_dir = os.path.join(root_dir, 'bin')
        if os.path.exists(bin_dir):
            try:
                os.add_dll_directory(bin_dir)
            except Exception as ex:
                # Not fatal here, and not something to put on stdout
                _warnings.warn('add_dll_directory(%s): %s' % (bin_dir, ex),
                               RuntimeWarning)
            break

try:
    from .pmt_python import *
except ImportError:
    dirname, filename = os.path.split(os.path.abspath(__file__))
    __path__.append(os.path.join(dirname, "bindings"))
    from .pmt_python import *

# due to changes in the PMT_NIL singleton for static builds, we force
# this into Python here.
PMT_NIL = get_PMT_NIL()
PMT_T = get_PMT_T()
PMT_F = get_PMT_F()
PMT_EOF = get_PMT_EOF()

from .pmt_to_python import pmt_to_python as to_python
from .pmt_to_python import python_to_pmt as to_pmt
from .pmt_to_python import python_to_pair as to_pair
from .pmt_to_python import register_converter, unregister_converter
from .pmt_to_python import LossyConversionError

# Functions of the library that also take Python values (see pmt_functions.py)
from .pmt_functions import (
    cons, acons, set_car, set_cdr, eq, eqv, equal, assq, assv, assoc, memq, memv, member,
    dict_add, dict_delete, dict_has_key, dict_ref,
    list1, list2, list3, list4, list5, list6, list_add, list_has, list_rm,
    make_vector, vector_fill, vector_set, make_tuple)

# Pythonic methods on PMT objects (additive; see pmt_extensions.py)
from . import pmt_extensions
from .pmt_extensions import from_bytes
from .pmt_extensions import from_numpy, to_numpy
from .pmt_extensions import make_dict, make_list

# Mapping between dataclasses and dict PMTs (see pmt_dataclass.py)
from .pmt_dataclass import from_dataclass, from_typed, DataclassError

# PMTs as JSON (see pmt_json.py)
from .pmt_json import from_json

# Making, taking apart and modifying PDUs (see pmt_pdu.py)
from .pmt_pdu import make_pdu, split_pdu, pdu_with_meta, pdu_without_meta, pdu_with_data

# What "from pmt import *" imports. Without this list it would be every name
# not starting with an underscore, including the modules imported above and
# the variables of the DLL search further up.
__all__ = [
    # the wrapped C++ library
    'acons', 'assoc', 'assq', 'assv', 'blob_data', 'blob_length',
    'c32vector_elements', 'c32vector_ref', 'c32vector_set',
    'c32vector_writable_elements', 'c64vector_elements', 'c64vector_ref',
    'c64vector_set', 'c64vector_writable_elements', 'caar', 'cadddr',
    'caddr', 'cadr', 'car', 'cdar', 'cddr', 'cdr', 'comparator', 'cons',
    'dcons', 'deserialize_str', 'dict_add', 'dict_delete', 'dict_has_key',
    'dict_items', 'dict_keys', 'dict_ref', 'dict_update', 'dict_values',
    'dump_sizeof', 'eq', 'equal', 'eqv', 'error', 'exception',
    'f32vector_elements', 'f32vector_ref', 'f32vector_set',
    'f32vector_writable_elements', 'f64vector_elements', 'f64vector_ref',
    'f64vector_set', 'f64vector_writable_elements', 'from_bool',
    'from_complex', 'from_double', 'from_float', 'from_long', 'from_uint64',
    'get_PMT_EOF', 'get_PMT_F', 'get_PMT_NIL', 'get_PMT_T',
    'init_c32vector', 'init_c64vector', 'init_f32vector', 'init_f64vector',
    'init_s16vector', 'init_s32vector', 'init_s64vector', 'init_s8vector',
    'init_u16vector', 'init_u32vector', 'init_u64vector', 'init_u8vector',
    'intern', 'is_any', 'is_blob', 'is_bool', 'is_c32vector',
    'is_c64vector', 'is_complex', 'is_dict', 'is_eof_object',
    'is_f32vector', 'is_f64vector', 'is_false', 'is_integer', 'is_null',
    'is_number', 'is_pair', 'is_pdu', 'is_real', 'is_s16vector',
    'is_s32vector', 'is_s64vector', 'is_s8vector', 'is_symbol', 'is_true',
    'is_tuple', 'is_u16vector', 'is_u32vector', 'is_u64vector',
    'is_u8vector', 'is_uint64', 'is_uniform_vector', 'is_vector', 'length',
    'list1', 'list2', 'list3', 'list4', 'list5', 'list6', 'list_add',
    'list_has', 'list_rm', 'make_blob', 'make_c32vector', 'make_c64vector',
    'make_dict', 'make_f32vector', 'make_f64vector', 'make_rectangular',
    'make_s16vector', 'make_s32vector', 'make_s64vector', 'make_s8vector',
    'make_tuple', 'make_u16vector', 'make_u32vector', 'make_u64vector',
    'make_u8vector', 'make_vector', 'member', 'memq', 'memv', 'mp',
    'notimplemented', 'nth', 'nthcdr', 'out_of_range', 'pmt_base',
    'pmt_from_complex', 'pmt_pool', 'print', 'reverse', 'reverse_x',
    's16vector_elements', 's16vector_ref', 's16vector_set',
    's16vector_writable_elements', 's32vector_elements', 's32vector_ref',
    's32vector_set', 's32vector_writable_elements', 's64vector_elements',
    's64vector_ref', 's64vector_set', 's64vector_writable_elements',
    's8vector_elements', 's8vector_ref', 's8vector_set',
    's8vector_writable_elements', 'serialize_str', 'set_car', 'set_cdr',
    'string_to_symbol', 'subsetp', 'symbol_to_string', 'to_bool',
    'to_complex', 'to_double', 'to_float', 'to_long', 'to_tuple',
    'to_uint64', 'tuple_ref', 'u16vector_elements', 'u16vector_ref',
    'u16vector_set', 'u16vector_writable_elements', 'u32vector_elements',
    'u32vector_ref', 'u32vector_set', 'u32vector_writable_elements',
    'u64vector_elements', 'u64vector_ref', 'u64vector_set',
    'u64vector_writable_elements', 'u8vector_elements', 'u8vector_ref',
    'u8vector_set', 'u8vector_writable_elements', 'uniform_vector_elements',
    'uniform_vector_itemsize', 'uniform_vector_writable_elements',
    'vector_fill', 'vector_ref', 'vector_set', 'write_string', 'wrong_type',
    # the constants
    'PMT_NIL', 'PMT_T', 'PMT_F', 'PMT_EOF',
    # conversion from and to Python objects
    'to_python', 'to_pmt', 'to_pair', 'from_bytes', 'from_numpy',
    'register_converter', 'unregister_converter', 'LossyConversionError',
    'to_numpy', 'from_dataclass', 'from_typed', 'DataclassError', 'from_json',
    # lists
    'make_list',
    # PDUs
    'make_pdu', 'split_pdu', 'pdu_with_meta', 'pdu_without_meta',
    'pdu_with_data',
    # Not part of the API. These names have always come along with
    # "from pmt import *", and stay so that no program relying on that breaks.
    'os', 'pmt_python', 'pmt_to_python',
]
