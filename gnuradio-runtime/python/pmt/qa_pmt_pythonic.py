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


class test_containers(unittest.TestCase):

    def setUp(self):
        self.d = pmt.to_pmt({'a': 1, 'b': {'c': [1, 'x']}})
        self.v = pmt.to_pmt([1, 'x', 2.5])
        self.t = pmt.to_pmt((1, 'x'))
        self.u = pmt.init_s16vector(3, [1, -2, 3])

    def test_len(self):
        self.assertEqual(len(self.d), 2)
        self.assertEqual(len(self.v), 3)
        self.assertEqual(len(self.t), 2)
        self.assertEqual(len(self.u), 3)
        self.assertEqual(len(pmt.PMT_NIL), 0)
        self.assertEqual(len(pmt.make_dict()), 0)
        self.assertEqual(len(pmt.make_vector(0, pmt.PMT_NIL)), 0)
        for p in (pmt.from_long(1), pmt.intern("abc"), pmt.PMT_T,
                  pmt.cons(pmt.PMT_T, pmt.PMT_F)):
            with self.assertRaises(TypeError):
                len(p)

    def test_empty_containers_are_truthy(self):
        # unlike Python containers; this is the behaviour PMTs always had
        for p in (pmt.PMT_NIL, pmt.make_dict(), pmt.make_vector(0, pmt.PMT_NIL),
                  pmt.make_tuple(), pmt.init_u8vector(0, [])):
            self.assertEqual(len(p), 0)
            self.assertIs(bool(p), True)

    def test_dict_getitem(self):
        self.assertEqual(pmt.to_long(self.d['a']), 1)
        self.assertEqual(pmt.to_long(self.d[pmt.intern('a')]), 1)
        self.assertEqual(self.d['b']['c'][1].to_python(), 'x')
        self.assertIs(self.d['b'], pmt.dict_ref(self.d, pmt.intern('b'), pmt.PMT_NIL))
        with self.assertRaises(KeyError) as cm:
            self.d['nope']
        self.assertEqual(cm.exception.args, ('nope',))
        with self.assertRaises(KeyError):
            self.d[0]
        with self.assertRaises(KeyError):
            self.d[object()]
        with self.assertRaises(KeyError):
            pmt.PMT_NIL['a']
        # keys of any PMT type
        d = pmt.dict_add(pmt.make_dict(), pmt.from_long(3), pmt.intern('three'))
        self.assertEqual(d[3].to_python(), 'three')
        with self.assertRaises(KeyError):
            d['3']
        # a value that is the null PMT is not "missing"
        d = pmt.to_pmt({'n': None})
        self.assertTrue(pmt.is_null(d['n']))
        self.assertTrue(pmt.is_null(d.get('n', 5)))

    def test_dict_contains(self):
        self.assertIn('a', self.d)
        self.assertIn(pmt.intern('b'), self.d)
        self.assertNotIn('c', self.d)
        self.assertNotIn(1, self.d)
        self.assertNotIn(object(), self.d)
        self.assertNotIn('a', pmt.PMT_NIL)

    def test_dict_views(self):
        self.assertEqual(sorted(k.to_python() for k in self.d), ['a', 'b'])
        self.assertEqual(sorted(k.to_python() for k in self.d.keys()), ['a', 'b'])
        self.assertEqual(len(self.d.values()), 2)
        items = self.d.items()
        self.assertIsInstance(items, list)
        self.assertEqual({k.to_python(): v.to_python() for k, v in items},
                         {'a': 1, 'b': {'c': [1, 'x']}})
        # keys(), values(), items() and iteration agree on the order
        self.assertEqual([k for k, _ in items], self.d.keys())
        self.assertEqual([v for _, v in items], self.d.values())
        self.assertEqual(list(self.d), self.d.keys())
        for k, v in items:
            self.assertIsInstance(k, pmt.pmt_base)
            self.assertIs(self.d[k], v)
        # the usual conversion to a Python dict of PMTs works
        self.assertEqual(dict(self.d.items()).keys(), set(self.d.keys()))
        for p in (pmt.PMT_NIL, pmt.make_dict()):
            self.assertEqual(p.keys(), [])
            self.assertEqual(p.values(), [])
            self.assertEqual(p.items(), [])
            self.assertEqual(list(p), [])

    def test_dict_get(self):
        self.assertEqual(pmt.to_long(self.d.get('a')), 1)
        self.assertIsNone(self.d.get('nope'))
        self.assertEqual(self.d.get('nope', 5), 5)
        self.assertEqual(pmt.PMT_NIL.get('nope', 5), 5)
        self.assertIsNone(self.d.get(object()))

    def test_dict_methods_on_other_types(self):
        for p in (self.v, self.t, self.u, pmt.from_long(1), pmt.intern('a')):
            for method in ('keys', 'values', 'items'):
                with self.assertRaises(TypeError):
                    getattr(p, method)()
            with self.assertRaises(TypeError):
                p.get('a')

    def test_dict_is_immutable(self):
        with self.assertRaisesRegex(TypeError, "immutable.*dict_add"):
            self.d['a'] = 2
        with self.assertRaisesRegex(TypeError, "immutable.*dict_add"):
            self.d['new'] = 2
        with self.assertRaisesRegex(TypeError, "immutable.*dict_add"):
            pmt.PMT_NIL['new'] = 2
        with self.assertRaisesRegex(TypeError, "immutable.*dict_delete"):
            del self.d['a']
        self.assertEqual(self.d.to_python(), {'a': 1, 'b': {'c': [1, 'x']}})
        self.assertFalse(hasattr(self.d, 'append'))

    def test_sequence_getitem(self):
        self.assertEqual(pmt.to_long(self.v[0]), 1)
        self.assertEqual(self.v[1].to_python(), 'x')
        self.assertEqual(self.v[-1].to_python(), 2.5)
        self.assertIs(self.v[0], pmt.vector_ref(self.v, 0))
        self.assertEqual(self.t[1].to_python(), 'x')
        self.assertEqual(self.t[-2].to_python(), 1)
        self.assertIs(self.t[0], pmt.tuple_ref(self.t, 0))
        # uniform vectors hold numbers, not PMTs
        self.assertEqual(self.u[1], -2)
        self.assertEqual(self.u[-1], 3)
        self.assertIsInstance(self.u[0], int)
        self.assertEqual(pmt.init_c32vector(1, [1 + 2j])[0], 1 + 2j)
        self.assertEqual(self.v[np.int64(1)].to_python(), 'x')
        for p in (self.v, self.t, self.u):
            with self.assertRaises(IndexError):
                p[len(p)]
            with self.assertRaises(IndexError):
                p[-len(p) - 1]
            with self.assertRaises(TypeError):
                p['a']
            with self.assertRaises(TypeError):
                p[1.0]
            with self.assertRaises(TypeError):
                p[0:1]

    def test_sequence_iteration(self):
        self.assertEqual([e.to_python() for e in self.v], [1, 'x', 2.5])
        self.assertEqual([e.to_python() for e in self.t], [1, 'x'])
        self.assertEqual(list(self.u), [1, -2, 3])
        self.assertEqual(list(pmt.make_vector(0, pmt.PMT_NIL)), [])
        a, b = self.t
        self.assertEqual((a.to_python(), b.to_python()), (1, 'x'))
        self.assertEqual([(i, e.to_python()) for i, e in enumerate(self.v)],
                         [(0, 1), (1, 'x'), (2, 2.5)])

    def test_sequence_contains(self):
        self.assertIn(1, self.v)
        self.assertIn('x', self.v)
        self.assertIn(pmt.from_double(2.5), self.v)
        self.assertNotIn(2, self.v)
        self.assertNotIn(1.0, self.v)  # an integer PMT is not a real PMT
        self.assertIn('x', self.t)
        self.assertNotIn('y', self.t)
        self.assertIn(-2, self.u)
        self.assertNotIn(7, self.u)
        self.assertNotIn(pmt.from_long(1), self.u)

    def test_sequence_setitem(self):
        self.v[0] = 'first'
        self.v[-1] = pmt.PMT_T
        self.assertEqual(self.v.to_python(), ['first', 'x', True])
        self.assertTrue(pmt.eq(pmt.vector_ref(self.v, 0), pmt.intern('first')))
        self.u[0] = 100
        self.u[-1] = -100
        self.assertEqual(pmt.s16vector_elements(self.u), [100, -2, -100])
        f = pmt.init_f64vector(2, [0, 0])
        f[1] = 2.5
        self.assertEqual(pmt.f64vector_elements(f), [0, 2.5])
        for p in (self.v, self.u):
            with self.assertRaises(IndexError):
                p[3] = 1
            with self.assertRaises(TypeError):
                p['a'] = 1
            with self.assertRaises(TypeError):
                del p[0]
        with self.assertRaises(TypeError):
            self.u[0] = 'a'
        with self.assertRaises(TypeError):
            self.u[0] = 1 << 20  # does not fit an int16
        with self.assertRaises(TypeError):
            self.t[0] = 1  # tuples are immutable

    def test_nested_mutation_is_shared(self):
        # item assignment on a vector inside a dict changes that vector,
        # which the dict refers to (PMTs are reference counted, not copied)
        self.d['b']['c'][0] = 5
        self.assertEqual(self.d.to_python(), {'a': 1, 'b': {'c': [5, 'x']}})

    def test_scalars_are_not_containers(self):
        for p in (pmt.from_long(1), pmt.from_double(1.0), pmt.intern("abc"),
                  pmt.PMT_T, pmt.cons(pmt.PMT_T, pmt.PMT_F)):
            with self.assertRaises(TypeError):
                p[0]
            with self.assertRaises(TypeError):
                p[0] = 1
            with self.assertRaises(TypeError):
                del p[0]
            with self.assertRaises(TypeError):
                iter(p)
            with self.assertRaises(TypeError):
                1 in p

    def test_not_a_python_sequence(self):
        # PMTs are subscriptable without being "sequences" for the C API,
        # see bindings/pmt_protocols_python.cc
        import operator
        self.assertEqual(operator.getitem(self.u, 0), 1)
        self.assertFalse(hasattr(pmt.pmt_base, '__getitem__'))
        with self.assertRaises(TypeError):
            pmt.init_s16vector(3, self.u)


if __name__ == '__main__':
    unittest.main()
