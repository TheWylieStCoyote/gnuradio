#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" The Python values pmt.to_pmt() accepts beyond the basic ones """

import array
import collections
import types
import unittest
from ctypes import sizeof, c_long

import numpy as np
import pmt

# pmt.from_long() takes a C long, which is 32 bits wide on some platforms
LONG_MAX = (1 << (8 * sizeof(c_long) - 1)) - 1
LONG_MIN = -LONG_MAX - 1

VECTOR_TYPES = (
    (np.uint8, 'u8'), (np.int8, 's8'), (np.uint16, 'u16'), (np.int16, 's16'),
    (np.uint32, 'u32'), (np.int32, 's32'), (np.uint64, 'u64'), (np.int64, 's64'),
    (np.float32, 'f32'), (np.float64, 'f64'), (np.complex64, 'c32'), (np.complex128, 'c64'))


class test_to_pmt_arrays(unittest.TestCase):

    def test_all_uniform_vector_types(self):
        for dtype, tag in VECTOR_TYPES:
            arr = np.arange(5, dtype=dtype)
            p = pmt.to_pmt(arr)
            self.assertTrue(getattr(pmt, 'is_%svector' % tag)(p), tag)
            back = pmt.to_python(p)
            self.assertEqual(back.dtype, np.dtype(dtype), tag)
            self.assertTrue((back == arr).all(), tag)

    def test_int8_is_signed(self):
        p = pmt.to_pmt(np.array([-128, -1, 0, 127], dtype=np.int8))
        self.assertTrue(pmt.is_s8vector(p))
        self.assertEqual(pmt.s8vector_elements(p), [-128, -1, 0, 127])
        # numpy.byte is another name for numpy.int8
        self.assertTrue(pmt.is_s8vector(pmt.to_pmt(np.array([1, 2], dtype=np.byte))))
        back = pmt.to_python(pmt.init_s8vector(2, [-1, 1]))
        self.assertEqual(back.dtype, np.dtype(np.int8))
        self.assertEqual(back.tolist(), [-1, 1])

    def test_64_bit_limits(self):
        p = pmt.to_pmt(np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64))
        self.assertEqual(pmt.s64vector_elements(p), [-(1 << 63), (1 << 63) - 1])
        p = pmt.to_pmt(np.array([0, (1 << 64) - 1], dtype=np.uint64))
        self.assertEqual(pmt.u64vector_elements(p), [0, (1 << 64) - 1])
        self.assertEqual(pmt.to_python(p).tolist(), [0, (1 << 64) - 1])

    def test_byte_order(self):
        for code, tag in (('>u2', 'u16'), ('>i4', 's32'), ('>f4', 'f32'), ('>f8', 'f64'),
                          ('>c8', 'c32'), ('<u2', 'u16'), ('<f4', 'f32')):
            arr = np.array([1, 2, 300], dtype=code)
            p = pmt.to_pmt(arr)
            self.assertTrue(getattr(pmt, 'is_%svector' % tag)(p), code)
            back = pmt.to_python(p)
            self.assertTrue(back.dtype.isnative, code)
            self.assertEqual(back.tolist(), arr.tolist(), code)

    def test_unsupported_dtypes(self):
        for arr in (np.array([True]), np.zeros(2, dtype=np.float16), np.array(['a']),
                    np.array([1, 'a'], dtype=object)):
            with self.assertRaises(ValueError):
                pmt.to_pmt(arr)


class test_to_pmt_integers(unittest.TestCase):

    def test_long_range(self):
        for value in (LONG_MIN, -1, 0, 1, LONG_MAX):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_integer(p), value)
            self.assertEqual(pmt.to_python(p), value)

    def test_uint64_range(self):
        for value in (LONG_MAX + 1, 1 << 63, (1 << 64) - 1):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_uint64(p), value)
            self.assertEqual(pmt.to_uint64(p), value)
            self.assertEqual(pmt.to_python(p), value)

    def test_out_of_range(self):
        for value in (1 << 64, LONG_MIN - 1, -(1 << 70)):
            with self.assertRaisesRegex(OverflowError, "out of range for a PMT"):
                pmt.to_pmt(value)
            # what it used to be reported as
            with self.assertRaises(TypeError):
                pmt.to_pmt(value)

    def test_inside_of_containers(self):
        p = pmt.to_pmt({'big': [1 << 63]})
        self.assertEqual(pmt.to_python(p), {'big': [1 << 63]})


class test_to_pmt_numpy_scalars(unittest.TestCase):

    def test_integers(self):
        for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32):
            p = pmt.to_pmt(dtype(7))
            self.assertTrue(pmt.is_integer(p), dtype)
            self.assertEqual(pmt.to_long(p), 7)
        self.assertEqual(pmt.to_long(pmt.to_pmt(np.int32(-7))), -7)
        p = pmt.to_pmt(np.uint64((1 << 64) - 1))
        self.assertTrue(pmt.is_uint64(p))
        self.assertEqual(pmt.to_uint64(p), (1 << 64) - 1)

    def test_reals(self):
        for dtype in (np.float16, np.float32, np.float64):
            p = pmt.to_pmt(dtype(2.5))
            self.assertTrue(pmt.is_real(p), dtype)
            self.assertEqual(pmt.to_double(p), 2.5)

    def test_complex(self):
        for dtype in (np.complex64, np.complex128):
            p = pmt.to_pmt(dtype(1 - 2j))
            self.assertTrue(pmt.is_complex(p), dtype)
            self.assertEqual(pmt.to_complex(p), 1 - 2j)

    def test_bool(self):
        self.assertIs(pmt.to_pmt(np.bool_(True)), pmt.PMT_T)
        self.assertIs(pmt.to_pmt(np.bool_(False)), pmt.PMT_F)
        # the result of a numpy comparison
        self.assertIs(pmt.to_pmt(np.float32(1) > 0), pmt.PMT_T)

    def test_inside_of_containers(self):
        p = pmt.to_pmt({'n': np.int32(3), 'x': [np.float32(0.5), np.bool_(True)]})
        self.assertEqual(pmt.to_python(p), {'n': 3, 'x': [0.5, True]})


class test_to_pmt_buffers(unittest.TestCase):

    def test_bytes(self):
        for value in (b'\x00\x01\xff', bytearray(b'\x00\x01\xff'), memoryview(b'\x00\x01\xff')):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_u8vector(p), type(value))
            self.assertEqual(pmt.u8vector_elements(p), [0, 1, 255])
        self.assertEqual(pmt.length(pmt.to_pmt(b'')), 0)
        self.assertTrue(pmt.is_u8vector(pmt.to_pmt(b'')))

    def test_is_a_copy(self):
        data = bytearray(b'abc')
        p = pmt.to_pmt(data)
        data[0] = 0
        self.assertEqual(pmt.u8vector_elements(p), [97, 98, 99])

    def test_array_module(self):
        p = pmt.to_pmt(array.array('f', [1.5, -2.5]))
        self.assertTrue(pmt.is_f32vector(p))
        self.assertEqual(pmt.f32vector_elements(p), [1.5, -2.5])
        self.assertTrue(pmt.is_f64vector(pmt.to_pmt(array.array('d', [1.5]))))
        self.assertTrue(pmt.is_s16vector(pmt.to_pmt(array.array('h', [-1]))))
        self.assertTrue(pmt.is_f32vector(pmt.to_pmt(memoryview(array.array('f', [1.5])))))


class test_to_pmt_containers(unittest.TestCase):

    def test_iterables_become_vectors(self):
        for value in (range(3), collections.deque([0, 1, 2]), (i for i in range(3)),
                      {0: 'a', 1: 'b', 2: 'c'}.keys(), {'a': 0, 'b': 1, 'c': 2}.values()):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_vector(p), type(value))
            self.assertEqual(pmt.to_python(p), [0, 1, 2])
        for value in ({1, 2, 3}, frozenset({1, 2, 3})):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_vector(p), type(value))
            self.assertEqual(sorted(pmt.to_python(p)), [1, 2, 3])
        self.assertEqual(pmt.to_python(pmt.to_pmt({'a': 1}.items())), [('a', 1)])
        self.assertEqual(pmt.length(pmt.to_pmt(set())), 0)

    def test_mappings_become_dicts(self):
        for value in (types.MappingProxyType({'a': 1}), collections.ChainMap({'a': 1}),
                      collections.OrderedDict(a=1), collections.Counter(a=1)):
            p = pmt.to_pmt(value)
            self.assertTrue(pmt.is_dict(p), type(value))
            self.assertEqual(pmt.to_python(p), {'a': 1})

    def test_nested(self):
        p = pmt.to_pmt({'ids': range(2), 'raw': b'\x01', 'tags': collections.deque(['x'])})
        back = pmt.to_python(p)
        self.assertEqual(back['ids'], [0, 1])
        self.assertEqual(back['raw'].tolist(), [1])
        self.assertEqual(back['tags'], ['x'])

    def test_self_reference(self):
        loop = collections.deque([1])
        loop.append(loop)
        with self.assertRaisesRegex(ValueError, "self-referential deque"):
            pmt.to_pmt(loop)

    def test_basic_types_are_as_before(self):
        self.assertTrue(pmt.is_vector(pmt.to_pmt([1.5, 2.5])))
        self.assertTrue(pmt.is_tuple(pmt.to_pmt((1, 2))))
        self.assertTrue(pmt.is_symbol(pmt.to_pmt('abc')))
        self.assertTrue(pmt.is_null(pmt.to_pmt({})))
        self.assertTrue(pmt.is_real(pmt.to_pmt(np.float64(1))))
        self.assertTrue(pmt.is_integer(pmt.to_pmt(2 ** 31 - 1)))
        self.assertIs(pmt.to_pmt(True), pmt.PMT_T)
        with self.assertRaises(ValueError):
            pmt.to_pmt(object())


if __name__ == '__main__':
    unittest.main()
