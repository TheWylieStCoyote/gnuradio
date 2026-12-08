#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Pins behaviour of the PMT Python API that existing code may rely on.

The Pythonic additions to the PMT wrapper (container protocols, numeric
conversion, serialization helpers, ...) must be purely additive. These
tests describe what must *not* change when such features are added.
"""

import unittest
import pmt
import numpy as np


def samples():
    return {
        'nil': pmt.PMT_NIL,
        'true': pmt.PMT_T,
        'false': pmt.PMT_F,
        'zero': pmt.from_long(0),
        'long': pmt.from_long(7),
        'uint64': pmt.from_uint64(7),
        'double': pmt.from_double(1.5),
        'complex': pmt.from_complex(1, 2),
        'symbol': pmt.intern("7"),
        'pair': pmt.cons(pmt.from_long(1), pmt.from_long(2)),
        'list': pmt.list2(pmt.from_long(1), pmt.from_long(2)),
        'tuple': pmt.make_tuple(pmt.from_long(1), pmt.from_long(2)),
        'empty_tuple': pmt.make_tuple(),
        'vector': pmt.make_vector(2, pmt.from_long(1)),
        'empty_vector': pmt.make_vector(0, pmt.PMT_NIL),
        'u8vector': pmt.init_u8vector(2, [1, 2]),
        'empty_u8vector': pmt.init_u8vector(0, []),
        'f32vector': pmt.init_f32vector(2, [1.0, 2.0]),
        'c32vector': pmt.init_c32vector(2, [1 + 1j, 2 + 2j]),
        'dict': pmt.dict_add(pmt.make_dict(), pmt.intern("a"), pmt.from_long(1)),
    }


class test_pmt_compat(unittest.TestCase):

    def test_truthiness(self):
        # every PMT, including "empty" and "false" ones, is truthy
        for name, p in samples().items():
            self.assertIs(bool(p), True, name)
            self.assertTrue(p, name)

    def test_equality_is_identity(self):
        self.assertFalse(pmt.from_long(1) == pmt.from_long(1))
        self.assertTrue(pmt.from_long(1) != pmt.from_long(1))
        self.assertFalse(pmt.from_double(1.0) == pmt.from_double(1.0))
        self.assertFalse(pmt.from_long(1) == 1)
        self.assertFalse(pmt.intern("a") == "a")
        self.assertFalse(pmt.init_u8vector(2, [1, 2]) == pmt.init_u8vector(2, [1, 2]))
        # interned symbols and singletons are the same object
        self.assertTrue(pmt.intern("a") == pmt.intern("a"))
        self.assertTrue(pmt.PMT_NIL == pmt.get_PMT_NIL())
        self.assertTrue(pmt.PMT_NIL == pmt.make_dict())
        for name, p in samples().items():
            self.assertTrue(p == p, name)
            self.assertFalse(p != p, name)

    def test_hashable(self):
        # all PMTs can be used as dict keys / set members (by identity)
        for name, p in samples().items():
            self.assertIsInstance(hash(p), int, name)
        a, b = pmt.from_long(1), pmt.from_long(1)
        self.assertEqual(len({a, b}), 2)
        self.assertEqual(len({a, a}), 1)
        self.assertEqual(len({pmt.intern("x"), pmt.intern("x")}), 1)
        d = pmt.dict_add(pmt.make_dict(), pmt.intern("a"), pmt.from_long(1))
        self.assertEqual({d: 1, a: 2}[d], 1)

    def test_repr_and_str(self):
        expected = {
            'nil': '()',
            'true': '#t',
            'false': '#f',
            'zero': '0',
            'long': '7',
            'uint64': '7',
            'double': '1.5',
            'complex': '1+2i',
            'symbol': '7',
            'pair': '(1 . 2)',
            'list': '(1 2)',
            'tuple': '{1 2}',
            'empty_tuple': '{}',
            'vector': '#(1 1)',
            'empty_vector': '#()',
            'u8vector': '#[1 2]',
            'empty_u8vector': '#[]',
            'dict': '((a . 1))',
        }
        s = samples()
        for name, text in expected.items():
            self.assertEqual(repr(s[name]), text, name)
            self.assertEqual(str(s[name]), text, name)
            self.assertEqual(pmt.write_string(s[name]), text, name)

    def test_type(self):
        for name, p in samples().items():
            self.assertIs(type(p), pmt.pmt_base, name)

    def test_numpy_object_arrays(self):
        # A list of PMTs converts to a 1-D object array holding these very
        # PMTs; numpy must not look inside them.
        for name, p in samples().items():
            q = samples()[name]
            arr = np.array([p, q])
            self.assertEqual(arr.shape, (2,), name)
            self.assertEqual(arr.dtype, np.dtype(object), name)
            self.assertIs(arr[0], p, name)
            self.assertIs(arr[1], q, name)
            arr = np.asarray(p)
            self.assertEqual(arr.shape, (), name)
            self.assertEqual(arr.dtype, np.dtype(object), name)
            self.assertIs(arr.item(), p, name)

    def test_overload_resolution(self):
        # pmt.mp() has overloads for str, int, float, complex and for PMTs.
        # A PMT argument must always select the PMT overload (-> 1-tuple).
        for name, p in samples().items():
            t = pmt.mp(p)
            self.assertTrue(pmt.is_tuple(t), name)
            self.assertEqual(pmt.length(t), 1, name)
            self.assertIs(pmt.tuple_ref(t, 0), p, name)
        self.assertTrue(pmt.is_integer(pmt.mp(3)))
        self.assertTrue(pmt.is_real(pmt.mp(3.0)))
        self.assertTrue(pmt.is_symbol(pmt.mp("3")))

    def test_vector_arguments_reject_pmts(self):
        # Functions taking a std::vector do not accept PMT containers.
        #
        # Number PMTs are left out here: they convert with int(), float()
        # and complex(), so like Python numbers they are accepted for
        # arguments of bound functions that take a C++ number (which
        # includes the pointer overloads of the functions used here). That
        # can only make calls work that used to raise a TypeError; it has
        # no influence on which overload is chosen, see
        # test_overload_resolution.
        numbers = ('zero', 'long', 'uint64', 'double', 'complex')
        for name, p in samples().items():
            if name in numbers:
                continue
            with self.assertRaises(TypeError, msg=name) as cm:
                pmt.init_u8vector(2, p)
            self.assertIn("incompatible function arguments", str(cm.exception), name)
            with self.assertRaises(TypeError, msg=name) as cm:
                pmt.init_f32vector(2, p)
            self.assertIn("incompatible function arguments", str(cm.exception), name)
            with self.assertRaises(TypeError, msg=name) as cm:
                pmt.init_c32vector(2, p)
            self.assertIn("incompatible function arguments", str(cm.exception), name)

    def test_conversions_unchanged(self):
        p = pmt.to_pmt([1.5, 2.5])
        self.assertTrue(pmt.is_vector(p))
        self.assertFalse(pmt.is_uniform_vector(p))
        p = pmt.to_pmt((1, 2))
        self.assertTrue(pmt.is_tuple(p))
        p = pmt.to_pmt({'a': [1, 2.0, 'x', None, True], 'b': {'c': (1, 2)}})
        self.assertTrue(pmt.is_dict(p))
        self.assertEqual(pmt.to_python(p), {'a': [1, 2.0, 'x', None, True], 'b': {'c': (1, 2)}})
        self.assertTrue(pmt.is_null(pmt.to_pmt({})))
        self.assertTrue(pmt.is_null(pmt.to_pmt(None)))
        self.assertIsNone(pmt.to_python(pmt.PMT_NIL))
        self.assertIs(pmt.to_python(pmt.PMT_T), True)
        self.assertEqual(pmt.to_python(pmt.list2(pmt.from_long(1), pmt.from_long(2))), (1, (2, None)))
        for dtype in (np.uint8, np.uint16, np.uint32, np.int16, np.int32,
                      np.float32, np.float64, np.complex64, np.complex128):
            arr = np.arange(6, dtype=dtype).reshape(2, 3)
            p = pmt.to_pmt(arr)
            self.assertTrue(pmt.is_uniform_vector(p), dtype)
            back = pmt.to_python(p)
            self.assertIsInstance(back, np.ndarray)
            self.assertEqual(back.dtype, np.dtype(dtype))
            self.assertEqual(back.shape, (6,))
            self.assertTrue((back == arr.ravel()).all())
            self.assertTrue(back.flags.writeable)
        with self.assertRaises(ValueError):
            pmt.to_pmt(np.arange(3, dtype=np.float16))
        with self.assertRaises(ValueError):
            pmt.to_pmt(object())

    def test_exceptions_unchanged(self):
        with self.assertRaises(ValueError):
            pmt.to_long(pmt.intern("a"))
        with self.assertRaises(ValueError):
            pmt.length(pmt.from_long(1))
        with self.assertRaises(RuntimeError):
            pmt.vector_ref(pmt.make_vector(1, pmt.PMT_NIL), 5)
        with self.assertRaises(TypeError):
            pmt.is_null(None)

    def test_serialize_str_unchanged(self):
        p = pmt.to_pmt({'a': [1, 2.0, 'x'], 'v': np.arange(4, dtype=np.float32)})
        s = pmt.serialize_str(p)
        self.assertIsInstance(s, bytes)
        self.assertTrue(pmt.equal(pmt.deserialize_str(s), p))
        self.assertTrue(pmt.is_eof_object(pmt.deserialize_str(b'')))
        with self.assertRaises(RuntimeError):
            pmt.deserialize_str(s[:len(s) // 2])


if __name__ == '__main__':
    unittest.main()
