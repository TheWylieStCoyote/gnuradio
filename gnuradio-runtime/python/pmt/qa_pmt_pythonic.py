#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Tests for the Pythonic additions to the PMT API """

import unittest
import pmt
import numpy as np


class test_deep_conversion(unittest.TestCase):

    def test_nested(self):
        p = pmt.to_pmt({"a": {"b": [1, "x"]}})
        self.assertTrue(pmt.is_dict(p))
        self.assertEqual(p.to_python(), {"a": {"b": [1, "x"]}})

    def test_to_python_method(self):
        self.assertEqual(pmt.from_long(7).to_python(), 7)
        self.assertEqual(pmt.intern("7").to_python(), "7")
        self.assertIsNone(pmt.PMT_NIL.to_python())
        self.assertIs(pmt.PMT_F.to_python(), False)
        arr = pmt.init_f32vector(3, [1, 2, 3]).to_python()
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(list(arr), [1, 2, 3])
        p = pmt.to_pmt({'a': (1, 2.5), 'b': [None, True, 1j]})
        self.assertEqual(p.to_python(), pmt.to_python(p))
        self.assertEqual(p.to_python(), {'a': (1, 2.5), 'b': [None, True, 1j]})

    def test_pmt_passthrough(self):
        p = pmt.from_long(7)
        self.assertIs(pmt.to_pmt(p), p)
        u = pmt.init_u8vector(2, [1, 2])
        d = pmt.to_pmt({'k': p, 'l': [u, 1], 't': (p, 'x')})
        self.assertIs(pmt.dict_ref(d, pmt.intern('k'), pmt.PMT_NIL), p)
        lst = pmt.dict_ref(d, pmt.intern('l'), pmt.PMT_NIL)
        self.assertIs(pmt.vector_ref(lst, 0), u)
        self.assertEqual(pmt.to_long(pmt.vector_ref(lst, 1)), 1)
        t = pmt.dict_ref(d, pmt.intern('t'), pmt.PMT_NIL)
        self.assertIs(pmt.tuple_ref(t, 0), p)
        pair = pmt.to_pair(p, u)
        self.assertIs(pmt.car(pair), p)
        self.assertIs(pmt.cdr(pair), u)

    def test_self_reference(self):
        lst = [1]
        lst.append(lst)
        with self.assertRaisesRegex(ValueError, "self-referential list"):
            pmt.to_pmt(lst)
        d = {'a': 1}
        d['self'] = {'inner': [d]}
        with self.assertRaisesRegex(ValueError, "self-referential dict"):
            pmt.to_pmt(d)
        # conversion still works after a failure ...
        self.assertEqual(pmt.to_python(pmt.to_pmt([1, [2]])), [1, [2]])
        # ... and shared (non-cyclic) references are fine
        shared = [1, 2]
        self.assertEqual(pmt.to_python(pmt.to_pmt([shared, shared, {'s': shared}])),
                         [[1, 2], [1, 2], {'s': [1, 2]}])


if __name__ == '__main__':
    unittest.main()
