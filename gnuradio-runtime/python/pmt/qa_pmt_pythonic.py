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

import sys
import unittest
from ctypes import sizeof, c_long
import pmt
import numpy as np

# pmt.from_long() takes a C long, which is 32 bits wide on some platforms
LONG_MAX = (1 << (8 * sizeof(c_long) - 1)) - 1
LONG_MIN = -LONG_MAX - 1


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


class test_slicing(unittest.TestCase):

    SLICES = [slice(None), slice(1, 3), slice(None, 2), slice(2, None), slice(-2, None),
              slice(None, None, 2), slice(None, None, -1), slice(4, 0, -2), slice(1, 1),
              slice(3, 1), slice(10, 20), slice(-20, 2), slice(0, 100, 3), slice(None, None, 7)]

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))

    def test_vector(self):
        values = [1, 'two', 3.0, [4], {'five': 5}, (6,)]
        for n in (0, 1, len(values)):
            v = pmt.to_pmt(values[:n])
            for s in self.SLICES:
                part = v[s]
                self.assertTrue(pmt.is_vector(part), s)
                self.assertPmtEqual(part, pmt.to_pmt(values[:n][s]))
                self.assertEqual(len(part), len(values[:n][s]))
        # a new vector of the same elements
        v = pmt.to_pmt(values)
        part = v[1:3]
        self.assertIs(part[0], v[1])
        part[0] = 'changed'
        self.assertEqual(v.to_python(), values)
        self.assertIsNot(v[:], v)

    def test_tuple(self):
        for n in (0, 1, 5, 10, 11, 25):
            values = tuple(range(n))
            t = pmt.to_pmt(values)
            for s in self.SLICES:
                part = t[s]
                self.assertTrue(pmt.is_tuple(part), s)
                self.assertEqual(part.to_python(), values[s])
        t = pmt.to_pmt(('a', [1], 2.5))
        self.assertIs(t[1:][0], t[1])

    def test_uniform_vector(self):
        for tag, dtype in (('u8', np.uint8), ('s8', np.int8), ('u16', np.uint16),
                           ('s16', np.int16), ('u32', np.uint32), ('s32', np.int32),
                           ('u64', np.uint64), ('s64', np.int64), ('f32', np.float32),
                           ('f64', np.float64), ('c32', np.complex64), ('c64', np.complex128)):
            for n in (0, 1, 6):
                array = np.arange(n).astype(dtype)
                u = pmt.from_numpy(array)
                for s in self.SLICES:
                    part = u[s]
                    self.assertEqual(part.type_name(), tag + 'vector')
                    self.assertTrue(pmt.is_uniform_vector(part))
                    np.testing.assert_array_equal(part.to_numpy(), array[s])
        # a copy, not a view
        u = pmt.init_u8vector(4, [1, 2, 3, 4])
        part = u[1:3]
        part[0] = 99
        u[2] = 77
        self.assertEqual(list(u), [1, 2, 77, 4])
        self.assertEqual(list(part), [99, 3])

    def test_slice_errors(self):
        for p in (pmt.to_pmt([1, 2, 3]), pmt.to_pmt((1, 2, 3)), pmt.init_u8vector(3, [1, 2, 3])):
            with self.assertRaises(TypeError):
                p[1.5:]
            with self.assertRaises(TypeError):
                p['a':]
            with self.assertRaises(ValueError):
                p[::0]
            with self.assertRaises(TypeError):
                del p[0:1]
            with self.assertRaises(TypeError):
                p[0, 1]
        # not sequences: as it was
        for p in (pmt.from_long(1), pmt.intern('abc'), pmt.list2(pmt.PMT_T, pmt.PMT_F),
                  pmt.cons(pmt.PMT_T, pmt.PMT_F)):
            with self.assertRaisesRegex(TypeError, 'not subscriptable'):
                p[0:1]
            with self.assertRaises(TypeError):
                p[0:1] = [1]
        for p in (pmt.to_pmt({'a': 1}), pmt.PMT_NIL):
            with self.assertRaises(KeyError):
                p[0:1]
            with self.assertRaisesRegex(TypeError, 'immutable'):
                p[0:1] = [1]

    def test_assign_vector(self):
        v = pmt.to_pmt([1, 2, 3, 4])
        v[1:3] = ['a', pmt.from_double(2.5)]
        self.assertEqual(v.to_python(), [1, 'a', 2.5, 4])
        v[::2] = (x for x in ([0], {'k': 1}))
        self.assertEqual(v.to_python(), [[0], 'a', {'k': 1}, 4])
        v[::-1] = pmt.to_pmt([1, 2, 3, 4])
        self.assertEqual(v.to_python(), [4, 3, 2, 1])
        v[:] = v[::-1]
        self.assertEqual(v.to_python(), [1, 2, 3, 4])
        v[2:2] = []
        v[9:] = []
        self.assertEqual(v.to_python(), [1, 2, 3, 4])
        # the length is fixed
        for s, values in ((slice(1, 3), [1]), (slice(1, 3), [1, 2, 3]), (slice(2, 2), [1]),
                          (slice(None), []), (slice(None, None, 2), [1, 2, 3])):
            with self.assertRaisesRegex(ValueError, 'fixed length'):
                v[s] = values
        with self.assertRaisesRegex(TypeError, 'iterable'):
            v[1:3] = 5
        # nothing is assigned if one of the values can't be
        with self.assertRaises(ValueError):
            v[:] = [9, 9, 9, object()]
        self.assertEqual(v.to_python(), [1, 2, 3, 4])

    def test_assign_uniform_vector(self):
        u = pmt.init_s16vector(5, [1, 2, 3, 4, 5])
        u[1:3] = [-7, 8]
        self.assertEqual(list(u), [1, -7, 8, 4, 5])
        u[::2] = np.array([10, 20, 30], dtype=np.int16)
        self.assertEqual(list(u), [10, -7, 20, 4, 30])
        u[:2] = u[3:]
        self.assertEqual(list(u), [4, 30, 20, 4, 30])
        # overlapping: the values are read before any is assigned
        u[1:] = u.view()[:-1]
        self.assertEqual(list(u), [4, 4, 30, 20, 4])
        u[::-1] = range(5)
        self.assertEqual(list(u), [4, 3, 2, 1, 0])
        self.assertEqual(u.type_name(), 's16vector')
        for s, values in ((slice(1, 3), [1]), (slice(None), range(6)), (slice(2, 2), [1])):
            with self.assertRaisesRegex(ValueError, 'fixed length'):
                u[s] = values
        with self.assertRaisesRegex(TypeError, 'iterable'):
            u[1:3] = 5
        # nothing is assigned if one of the values can't be
        for values in ([9, 9, 'x', 9, 9], [9, 9, 9, 9, 100000], [9, 9, 9, 9, None]):
            with self.assertRaises(TypeError):
                u[:] = values
            self.assertEqual(list(u), [4, 3, 2, 1, 0])
        c = pmt.init_c32vector(3, [1, 2, 3])
        c[1:] = [1j, 2.5]
        self.assertEqual(list(c), [1, 1j, 2.5])
        f = pmt.init_f64vector(3, [1, 2, 3])
        f[:2] = [0.5, 7]
        self.assertEqual(list(f), [0.5, 7.0, 3.0])

    def test_tuples_are_immutable(self):
        t = pmt.to_pmt((1, 2, 3))
        with self.assertRaisesRegex(TypeError, 'does not support item assignment'):
            t[0:2] = [1, 2]
        self.assertEqual(t.to_python(), (1, 2, 3))

    def test_indexing_is_unchanged(self):
        v = pmt.to_pmt([1, 2, 3])
        self.assertEqual(pmt.to_long(v[-1]), 3)
        with self.assertRaises(IndexError):
            v[3]
        with self.assertRaisesRegex(TypeError, 'indices must be integers'):
            v['a']
        with self.assertRaisesRegex(TypeError, 'indices must be integers'):
            v['a'] = 1


class test_format(unittest.TestCase):

    def test_without_spec_as_it_was(self):
        for p in (pmt.from_long(7), pmt.from_double(915e6), pmt.intern('rx'), pmt.PMT_T,
                  pmt.PMT_NIL, pmt.to_pmt({'a': [1, 2]}), pmt.from_complex(1, 2),
                  pmt.init_u8vector(2, [1, 2])):
            self.assertEqual(format(p), str(p))
            self.assertEqual(format(p, ''), str(p))
            self.assertEqual('{}'.format(p), str(p))
            self.assertEqual(f'{p}', str(p))
            self.assertEqual('%s' % p, str(p))

    def test_numbers(self):
        self.assertEqual(format(pmt.from_double(915.123456e6), '.1f'), '915123456.0')
        self.assertEqual(format(pmt.from_double(0.5), '.3e'), '5.000e-01')
        self.assertEqual(format(pmt.from_double(0.25), '.0%'), '25%')
        self.assertEqual(format(pmt.from_double(1234567.5), ',.2f'), '1,234,567.50')
        self.assertEqual(format(pmt.from_long(255), '#06x'), '0x00ff')
        self.assertEqual(format(pmt.from_long(-5), '+d'), '-5')
        self.assertEqual(format(pmt.from_long(5), '.2f'), '5.00')
        self.assertEqual(format(pmt.from_long(5), '>4'), '   5')
        self.assertEqual(format(pmt.from_uint64(2 ** 64 - 1), ','), '18,446,744,073,709,551,615')
        self.assertEqual(format(pmt.from_complex(1, -2), '.1f'), '1.0-2.0j')
        self.assertEqual(f'{pmt.from_double(2.5):08.3f}', '0002.500')
        self.assertEqual('{:.2f} {:d}'.format(pmt.from_double(1.5), pmt.from_long(2)), '1.50 2')

    def test_numbers_as_text(self):
        # a spec that is for text formats what str() gives
        self.assertEqual(format(pmt.from_double(915e6), '>12s'), '    9.15e+08')
        self.assertEqual(format(pmt.from_long(7), '<3s'), '7  ')

    def test_other_pmts_are_text(self):
        self.assertEqual(format(pmt.intern('rx'), '>6'), '    rx')
        self.assertEqual(format(pmt.intern('rx'), '*^6'), '**rx**')
        self.assertEqual(format(pmt.intern('receive'), '.3'), 'rec')
        self.assertEqual(format(pmt.PMT_T, '<4'), '#t  ')
        self.assertEqual(format(pmt.PMT_NIL, '>4'), '  ()')
        self.assertEqual(format(pmt.to_pmt([1, 2]), '<10'), '#(1 2)    ')
        self.assertEqual(format(pmt.to_pmt({'a': 1}), '>12'), '   ((a . 1))')
        self.assertEqual(format(pmt.init_u8vector(2, [1, 2]), '8'), '#[1 2]  ')

    def test_bad_specs(self):
        for p, spec in ((pmt.from_double(1.5), 'd'), (pmt.from_double(1.5), 'nope'),
                        (pmt.from_long(1), '.2q'), (pmt.intern('rx'), '.2f'),
                        (pmt.intern('rx'), 'd'), (pmt.PMT_T, 'd'), (pmt.to_pmt([1]), 'x'),
                        (pmt.from_complex(1, 2), 'd')):
            with self.assertRaises(ValueError, msg=(p, spec)):
                format(p, spec)
        # the error of the number, not that of its text
        with self.assertRaisesRegex(ValueError, "float"):
            format(pmt.from_double(1.5), 'd')


class test_pretty(unittest.TestCase):

    ZOO = [pmt.PMT_NIL, pmt.PMT_T, pmt.PMT_F, pmt.PMT_EOF, pmt.from_long(-3), pmt.from_uint64(5),
           pmt.from_double(2.5), pmt.from_complex(1, -2), pmt.intern('a b'), pmt.intern(''),
           pmt.make_tuple(), pmt.to_pmt((1, 'a', (2,))), pmt.to_pmt([]), pmt.to_pmt([1, [2, []]]),
           pmt.to_pmt({'a': 1}), pmt.to_pmt({'a': {'b': {'c': [1, (2, 3)]}}, 5: None}),
           pmt.cons(pmt.from_long(1), pmt.from_long(2)), pmt.make_list(1, 2, 3),
           pmt.cons(pmt.from_long(1), pmt.cons(pmt.from_long(2), pmt.from_long(3))),
           pmt.make_list(pmt.make_list(1, 2), pmt.cons(pmt.PMT_NIL, pmt.PMT_NIL)),
           pmt.cons(pmt.PMT_EOF, pmt.PMT_EOF), pmt.make_list(pmt.PMT_EOF),
           pmt.to_pmt({'k': pmt.make_list(1, 2), 'd': {}}), pmt.make_pdu({'seq': 1}, b'ab'),
           pmt.init_u8vector(3, [1, 2, 3]), pmt.init_f32vector(2, [0.5, 1.5]),
           pmt.init_c32vector(2, [1, 2j]), pmt.init_s16vector(0, []),
           pmt.to_pmt([np.arange(3, dtype=np.int8), {'x': np.zeros(2, dtype=np.float64)}])]

    def test_what_fits_is_as_str(self):
        for p in self.ZOO:
            self.assertEqual(p.pretty(width=10000, max_items=None), str(p))
            self.assertEqual(p.pretty(width=10000, max_items=100), str(p))

    def test_dict(self):
        p = pmt.to_pmt({'b': {'y': 2, 'x': 'text'}, 'a': 1})
        self.assertEqual(p.pretty(width=0), 'a: 1\nb:\n  x: text\n  y: 2')
        self.assertEqual(p.pretty(width=0, indent=4), 'a: 1\nb:\n    x: text\n    y: 2')
        self.assertEqual(p.pretty(width=0, indent=0), 'a: 1\nb:\nx: text\ny: 2')
        # what fits stays in a line
        self.assertEqual(p.pretty(width=25), 'a: 1\nb: ((x . text) (y . 2))')
        self.assertEqual(p.pretty(), str(p))

    def test_sequences(self):
        v = pmt.to_pmt(list(range(12)))
        self.assertEqual(v.pretty(width=20),
                         'vector(12):\n  0 1 2 3 4 5 6 7 8\n  9 10 11')
        self.assertEqual(pmt.to_pmt(tuple(range(12))).pretty(width=20),
                         'tuple(12):\n  0 1 2 3 4 5 6 7 8\n  9 10 11')
        self.assertEqual(pmt.make_list(*range(12)).pretty(width=20),
                         'list(12):\n  0 1 2 3 4 5 6 7 8\n  9 10 11')
        # an element that does not fit is taken apart after a dash
        nested = pmt.to_pmt([1, {'key': 'a long value', 'k': 2}, 3, 4])
        self.assertEqual(nested.pretty(width=16),
                         'vector(4):\n  1\n  -\n    k: 2\n    key: a long value\n  3 4')
        nested = pmt.to_pmt([[1, 2, 3, 4, 5, 6], [7]])
        self.assertEqual(nested.pretty(width=10),
                         'vector(2):\n  - vector(6):\n    1 2 3\n    4 5 6\n  #(7)')

    def test_in_dicts(self):
        p = pmt.to_pmt({'taps': list(range(12))})
        self.assertEqual(p.pretty(width=20),
                         'taps: vector(12):\n  0 1 2 3 4 5 6 7 8\n  9 10 11')

    def test_uniform_vectors_are_cut_short(self):
        u = pmt.init_u8vector(100, list(range(100)))
        self.assertEqual(u.pretty(), '#[0 1 2 3 4 5 6 7 8 9 ... (90 more)]')
        self.assertEqual(u.pretty(max_items=2), '#[0 1 ... (98 more)]')
        self.assertEqual(u.pretty(max_items=0), '#[... (100 more)]')
        self.assertEqual(u.pretty(max_items=100, width=1000), str(u))
        self.assertEqual(u.pretty(max_items=None, width=0), str(u))
        self.assertEqual(pmt.init_u8vector(10, list(range(10))).pretty(), '#[0 1 2 3 4 5 6 7 8 9]')
        f = pmt.init_f32vector(3, [0.5, 1.5, 2.5])
        self.assertEqual(f.pretty(max_items=1), str(pmt.init_f32vector(1, [0.5]))[:-1] + ' ... (2 more)]')
        # also in other PMTs, and what is long is not taken apart
        pdu = pmt.make_pdu({'seq': 1}, np.arange(1000, dtype=np.uint8))
        self.assertEqual(pdu.pretty(max_items=3), '(((seq . 1)) . #[0 1 2 ... (997 more)])')
        self.assertEqual(len(pmt.to_pmt({'data': u}).pretty(width=10).splitlines()), 1)

    def test_what_is_not_taken_apart(self):
        for p in (pmt.intern('x' * 200), pmt.cons(pmt.intern('x' * 100), pmt.intern('y' * 100)),
                  pmt.from_long(12345678), pmt.PMT_NIL, pmt.PMT_EOF, pmt.make_tuple(),
                  pmt.to_pmt([])):
            self.assertEqual(p.pretty(width=5), str(p))

    def test_long_and_deep(self):
        long_list = pmt.make_list(*range(5000))
        self.assertEqual(len(long_list.pretty().splitlines()) > 100, True)
        self.assertEqual(long_list.pretty().split()[-1], '4999')
        deep = pmt.from_long(0)
        for i in range(200):
            deep = pmt.to_pmt({'k': deep, 'pad': 'x' * 20})
        self.assertEqual(deep.pretty().splitlines()[-1].strip(), 'k: 0')

    def test_arguments(self):
        p = pmt.to_pmt({'a': 1})
        with self.assertRaises(ValueError):
            p.pretty(indent=-1)
        with self.assertRaises(ValueError):
            p.pretty(max_items=-1)
        with self.assertRaises((TypeError, ValueError)):
            p.pretty(width='wide')
        self.assertEqual(p.pretty(2, 80, 10), p.pretty(indent=2, width=80, max_items=10))

    def test_str_and_repr_are_unchanged(self):
        u = pmt.init_u8vector(100, list(range(100)))
        self.assertEqual(len(str(u).split()), 100)
        self.assertEqual(repr(u), str(u))


class test_serialization(unittest.TestCase):

    def samples(self):
        return [
            pmt.PMT_NIL,
            pmt.PMT_T,
            pmt.PMT_F,
            pmt.from_long(-7),
            pmt.from_long(LONG_MAX),
            pmt.from_long(LONG_MIN),
            pmt.from_uint64((1 << 64) - 1),
            pmt.from_double(2.5),
            pmt.from_complex(1, -2),
            pmt.intern("symbol"),
            pmt.intern(""),
            pmt.intern("x" * 1024),
            pmt.cons(pmt.from_long(1), pmt.intern("cdr")),
            pmt.list3(pmt.from_long(1), pmt.PMT_NIL, pmt.intern("three")),
            pmt.to_pmt((1, 'x', (2.5,))),
            pmt.to_pmt([1, 'x', [2.5, []]]),
            pmt.make_vector(0, pmt.PMT_NIL),
            pmt.init_u8vector(0, []),
            pmt.init_u8vector(3, [1, 2, 255]),
            pmt.init_s8vector(2, [-1, 1]),
            pmt.init_u16vector(2, [1, 65535]),
            pmt.init_s16vector(2, [-1, 1]),
            pmt.init_u32vector(2, [1, 1 << 31]),
            pmt.init_s32vector(2, [-1, 1]),
            pmt.init_u64vector(2, [1, 1 << 63]),
            pmt.init_s64vector(2, [-1, 1]),
            pmt.init_f32vector(2, [1.5, -2.5]),
            pmt.init_f64vector(2, [1.5, -2.5]),
            pmt.init_c32vector(2, [1 + 2j, -1j]),
            pmt.init_c64vector(2, [1 + 2j, -1j]),
            pmt.to_pmt({'a': 1, 'b': {'c': [1, 'x', None]}, 'v': np.arange(4, dtype=np.float32)}),
            pmt.cons(pmt.to_pmt({'meta': 1}), pmt.init_u8vector(4, [1, 2, 3, 4])),
            pmt.cons(pmt.to_pmt({'a': 1}), pmt.to_pmt({'b': 2})),
            pmt.to_pmt([{'a': 1}, {}, ({'b': [1]},)]),
        ]

    def test_roundtrip(self):
        for p in self.samples():
            data = p.to_bytes()
            self.assertIsInstance(data, bytes)
            self.assertEqual(data, pmt.serialize_str(p))
            q = pmt.from_bytes(data)
            self.assertTrue(pmt.equal(p, q), repr(p))
            self.assertEqual(q.to_bytes(), data)
            # same result as the existing function
            self.assertTrue(pmt.equal(pmt.deserialize_str(data), q))

    def test_bytes_like_input(self):
        data = pmt.from_long(7).to_bytes()
        for wrapped in (bytearray(data), memoryview(data), np.frombuffer(data, dtype=np.uint8)):
            self.assertEqual(pmt.to_long(pmt.from_bytes(wrapped)), 7)
        with self.assertRaises(TypeError):
            pmt.from_bytes("7")
        with self.assertRaises(TypeError):
            pmt.from_bytes(7.5)

    def test_singletons(self):
        self.assertIs(pmt.from_bytes(pmt.PMT_NIL.to_bytes()), pmt.PMT_NIL)
        self.assertIs(pmt.from_bytes(pmt.PMT_T.to_bytes()), pmt.PMT_T)
        self.assertIs(pmt.from_bytes(pmt.intern("s").to_bytes()), pmt.intern("s"))

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "no data"):
            pmt.from_bytes(b'')

    def test_truncated(self):
        for p in self.samples():
            data = p.to_bytes()
            for n in range(len(data)):
                with self.assertRaises(ValueError, msg="%r cut to %d bytes" % (p, n)):
                    pmt.from_bytes(data[:n])

    def test_trailing_bytes(self):
        for p in self.samples():
            data = p.to_bytes()
            with self.assertRaisesRegex(ValueError, "extra bytes", msg=repr(p)):
                pmt.from_bytes(data + b'\x00')
            with self.assertRaisesRegex(ValueError, "extra bytes", msg=repr(p)):
                pmt.from_bytes(data + data)

    def test_malformed(self):
        bad = [
            b'\xff',                                  # unknown tag
            b'\x3b comment\n',                        # comments are not supported
            b'\x02\x04\x01' + b'x' * 1025,            # symbol too long to be read
            b'\x0a\x0c\x00\x00\x00\x01\x01\x00\x00',  # unknown uniform vector type
            b'\x0a\x80\x00\x00\x00\x01\x01\x00\x00',  # big endian flag, never written
            b'\x0c\x00\x00\x00\x00',                  # empty tuple, can't be read
            b'\x09\x03\x00\x00\x00\x01\x06',          # dict whose item is not a pair
        ]
        for data in bad:
            with self.assertRaises(ValueError, msg=repr(data)):
                pmt.from_bytes(data)

    def test_huge_length_is_not_allocated(self):
        # headers announcing 2**31 - 1 or 2**32 - 1 items, with no data
        # behind them, must be rejected rather than allocated
        for tag in range(12):
            for count in (b'\x7f\xff\xff\xff', b'\xff\xff\xff\xff'):
                data = b'\x0a' + bytes([tag]) + count + b'\x01\x00'
                with self.assertRaisesRegex(ValueError, "truncated", msg=repr(data)):
                    pmt.from_bytes(data)
        for tag in (b'\x08', b'\x0c'):
            for count in (b'\x7f\xff\xff\xff', b'\xff\xff\xff\xff'):
                with self.assertRaisesRegex(ValueError, "truncated"):
                    pmt.from_bytes(tag + count)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    pmt.from_bytes(tag + count + b'\x06' * 100)

    def test_corrupted_never_crashes(self):
        import random
        rng = random.Random(1234)
        for p in self.samples():
            data = p.to_bytes()
            for _ in range(200):
                corrupted = bytearray(data)
                for _ in range(rng.randint(1, 3)):
                    corrupted[rng.randrange(len(corrupted))] = rng.randrange(256)
                try:
                    q = pmt.from_bytes(corrupted)
                except ValueError:
                    continue
                self.assertIsInstance(q, pmt.pmt_base)

    def test_deep_nesting(self):
        obj = 1
        for _ in range(100):
            obj = [obj]
        p = pmt.to_pmt(obj)
        self.assertTrue(pmt.equal(pmt.from_bytes(p.to_bytes()), p))
        # absurdly deep nesting is rejected instead of overflowing the stack
        for opener in (b'\x08\x00\x00\x00\x01', b'\x07', b'\x09', b'\x0c\x00\x00\x00\x01'):
            with self.assertRaisesRegex(ValueError, "nested deeper"):
                pmt.from_bytes(opener * 100000 + b'\x06')

    def test_large_dict(self):
        # deserializing used to recurse once per dict item
        d = pmt.make_dict()
        for i in range(50000):
            d = pmt.dcons(pmt.cons(pmt.from_long(i), pmt.PMT_T), d)
        data = d.to_bytes()
        q = pmt.from_bytes(data)
        self.assertTrue(pmt.is_dict(q))
        self.assertEqual(len(q), 50000)
        self.assertEqual(q.to_bytes(), data)
        self.assertEqual(len(pmt.deserialize_str(data)), 50000)
        lst = pmt.PMT_NIL
        for i in range(50000):
            lst = pmt.cons(pmt.from_long(i), lst)
        self.assertEqual(pmt.length(pmt.from_bytes(lst.to_bytes())), 50000)

    def test_pickle(self):
        import pickle
        for p in self.samples():
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
                q = pickle.loads(pickle.dumps(p, protocol))
                self.assertIsInstance(q, pmt.pmt_base)
                self.assertTrue(pmt.equal(p, q), repr(p))
        # PMTs inside Python containers
        obj = {'key': [pmt.from_long(1), pmt.intern('s')]}
        back = pickle.loads(pickle.dumps(obj))
        self.assertEqual(back['key'][0].to_python(), 1)
        self.assertIs(back['key'][1], pmt.intern('s'))
        self.assertIs(pickle.loads(pickle.dumps(pmt.PMT_NIL)), pmt.PMT_NIL)

    def test_copy(self):
        import copy
        for p in self.samples():
            for q in (copy.copy(p), copy.deepcopy(p)):
                self.assertIsInstance(q, pmt.pmt_base)
                self.assertTrue(pmt.equal(p, q), repr(p))
        v = pmt.to_pmt([1, [2]])
        w = copy.deepcopy(v)
        self.assertIsNot(w, v)
        w[1][0] = 3
        self.assertEqual(v.to_python(), [1, [2]])
        self.assertEqual(w.to_python(), [1, [3]])
        u = pmt.init_u8vector(2, [1, 2])
        c = copy.copy(u)
        c[0] = 9
        self.assertEqual(list(u), [1, 2])

    def test_eof(self):
        import pickle
        import copy
        self.assertIs(pickle.loads(pickle.dumps(pmt.PMT_EOF)), pmt.PMT_EOF)
        self.assertIs(copy.deepcopy(pmt.PMT_EOF), pmt.PMT_EOF)

    def test_not_serializable(self):
        import pickle
        # pmt::deserialize() can't read back an empty tuple
        p = pmt.make_tuple()
        with self.assertRaises(ValueError):
            pmt.from_bytes(p.to_bytes())
        with self.assertRaises(ValueError):
            pickle.loads(pickle.dumps(p))


class test_numbers(unittest.TestCase):

    def test_int(self):
        self.assertEqual(int(pmt.from_long(-7)), -7)
        self.assertIsInstance(int(pmt.from_long(-7)), int)
        self.assertEqual(int(pmt.from_uint64((1 << 64) - 1)), (1 << 64) - 1)
        for p in (pmt.from_double(1.5), pmt.from_complex(1, 0), pmt.intern("1"),
                  pmt.PMT_T, pmt.PMT_NIL, pmt.init_u8vector(1, [1])):
            with self.assertRaises(TypeError):
                int(p)

    def test_float(self):
        self.assertEqual(float(pmt.from_double(1.5)), 1.5)
        self.assertEqual(float(pmt.from_long(-7)), -7.0)
        self.assertEqual(float(pmt.from_uint64(7)), 7.0)
        self.assertIsInstance(float(pmt.from_long(-7)), float)
        for p in (pmt.from_complex(1, 0), pmt.intern("1"), pmt.PMT_T, pmt.PMT_NIL):
            with self.assertRaises(TypeError):
                float(p)

    def test_complex(self):
        self.assertEqual(complex(pmt.from_complex(1, -2)), 1 - 2j)
        self.assertEqual(complex(pmt.from_double(1.5)), 1.5 + 0j)
        self.assertEqual(complex(pmt.from_long(-7)), -7 + 0j)
        self.assertEqual(complex(pmt.from_uint64(7)), 7 + 0j)
        for p in (pmt.intern("1"), pmt.PMT_T, pmt.PMT_NIL):
            with self.assertRaises(TypeError):
                complex(p)

    def test_no_index(self):
        # An __index__ would change which overload of existing functions is
        # chosen for PMT arguments (see qa_pmt_compat), so integer PMTs
        # can't be used as indices directly. int(p) can.
        import operator
        p = pmt.from_long(1)
        with self.assertRaises(TypeError):
            operator.index(p)
        with self.assertRaises(TypeError):
            [1, 2, 3][p]
        self.assertEqual([1, 2, 3][int(p)], 2)
        self.assertTrue(pmt.is_tuple(pmt.mp(p)))

    def test_number_arguments(self):
        # like Python numbers, number PMTs convert to C++ number arguments
        self.assertEqual(pmt.to_long(pmt.from_long(pmt.from_long(3))), 3)
        self.assertEqual(pmt.to_double(pmt.from_double(pmt.from_double(1.5))), 1.5)
        self.assertEqual(pmt.to_double(pmt.from_double(pmt.from_long(3))), 3.0)
        self.assertEqual(pmt.to_complex(pmt.from_complex(pmt.from_complex(1, 2))), 1 + 2j)
        v = pmt.make_vector(3, pmt.PMT_NIL)
        pmt.vector_set(v, pmt.from_long(1), pmt.PMT_T)
        self.assertIs(pmt.vector_ref(v, 1), pmt.PMT_T)
        # ... but a real PMT is not truncated to an integer argument
        with self.assertRaises(TypeError):
            pmt.from_long(pmt.from_double(1.5))
        with self.assertRaises(TypeError):
            pmt.from_long(pmt.intern("3"))


class test_arrays(unittest.TestCase):

    types = (
        ('u8', np.uint8), ('s8', np.int8), ('u16', np.uint16), ('s16', np.int16),
        ('u32', np.uint32), ('s32', np.int32), ('u64', np.uint64), ('s64', np.int64),
        ('f32', np.float32), ('f64', np.float64),
        ('c32', np.complex64), ('c64', np.complex128),
    )

    def make(self, tag, values):
        return getattr(pmt, 'init_%svector' % tag)(len(values), values)

    def test_view(self):
        for tag, dtype in self.types:
            p = self.make(tag, [1, 2, 3])
            v = p.view()
            self.assertIsInstance(v, np.ndarray, tag)
            self.assertEqual(v.dtype, np.dtype(dtype), tag)
            self.assertEqual(v.shape, (3,), tag)
            self.assertEqual(v.tolist(), [1, 2, 3], tag)
            # read-only, and can't be made writable
            self.assertFalse(v.flags.writeable, tag)
            self.assertFalse(v.flags.owndata, tag)
            with self.assertRaises(ValueError):
                v[0] = 0
            with self.assertRaises(ValueError):
                v.flags.writeable = True
            # shares the memory of the PMT
            p[0] = 9
            self.assertEqual(v[0], 9, tag)
            getattr(pmt, '%svector_set' % tag)(p, 2, 8)
            self.assertEqual(v.tolist(), [9, 2, 8], tag)

    def test_view_keeps_pmt_alive(self):
        import gc
        import weakref
        views = []
        for i in range(50):
            p = pmt.init_f64vector(1000, [float(i)] * 1000)
            views.append(p.view())
            del p
        gc.collect()
        # allocate, to overwrite the memory if it had been freed
        junk = [pmt.init_f64vector(1000, [-1.0] * 1000) for _ in range(50)]
        for i, v in enumerate(views):
            self.assertTrue((v == float(i)).all())
            self.assertIsInstance(v.base, pmt.pmt_base)
        del junk
        # slices of the view keep it alive, too
        p = pmt.init_u8vector(4, [1, 2, 3, 4])
        s = p.view()[1:3]
        del p
        gc.collect()
        self.assertEqual(s.tolist(), [2, 3])
        # and the PMT is released together with the view
        p = pmt.init_u8vector(4, [1, 2, 3, 4])
        v = p.view()
        self.assertIs(v.base, p)

    def test_view_empty(self):
        for tag, dtype in self.types:
            v = self.make(tag, []).view()
            self.assertEqual(v.shape, (0,), tag)
            self.assertEqual(v.dtype, np.dtype(dtype), tag)
            self.assertFalse(v.flags.writeable, tag)

    def test_to_numpy(self):
        for tag, dtype in self.types:
            p = self.make(tag, [1, 2, 3])
            for a in (p.to_numpy(), pmt.to_numpy(p)):
                self.assertEqual(a.dtype, np.dtype(dtype), tag)
                self.assertEqual(a.tolist(), [1, 2, 3], tag)
                self.assertTrue(a.flags.writeable, tag)
                self.assertTrue(a.flags.owndata, tag)
                a[0] = 9  # a copy
            self.assertEqual(p[0], 1, tag)
            self.assertEqual(self.make(tag, []).to_numpy().shape, (0,), tag)

    def test_dtype(self):
        for tag, dtype in self.types:
            self.assertEqual(self.make(tag, [1]).dtype, np.dtype(dtype), tag)
            self.assertEqual(self.make(tag, []).dtype, np.dtype(dtype), tag)
        for p in (pmt.from_long(1), pmt.make_vector(1, pmt.PMT_NIL), pmt.PMT_NIL):
            self.assertFalse(hasattr(p, 'dtype'))

    def test_not_a_uniform_vector(self):
        for p in (pmt.from_long(1), pmt.make_vector(1, pmt.PMT_NIL), pmt.PMT_NIL,
                  pmt.to_pmt({'a': 1}), pmt.intern("abc")):
            with self.assertRaises(TypeError):
                p.view()
            with self.assertRaises(TypeError):
                p.to_numpy()
            with self.assertRaises(TypeError):
                pmt.to_numpy(p)
        with self.assertRaises(TypeError):
            pmt.to_numpy([1, 2])
        with self.assertRaises(TypeError):
            pmt.to_numpy(None)

    def test_from_numpy(self):
        for tag, dtype in self.types:
            a = np.array([1, 2, 3], dtype=dtype)
            p = pmt.from_numpy(a)
            self.assertTrue(getattr(pmt, 'is_%svector' % tag)(p), tag)
            self.assertEqual(getattr(pmt, '%svector_elements' % tag)(p), [1, 2, 3], tag)
            a[0] = 9  # a copy
            self.assertEqual(p[0], 1, tag)
            self.assertEqual(len(pmt.from_numpy(np.array([], dtype=dtype))), 0)
        p = pmt.from_numpy(np.array([-1, -128, 127], dtype=np.int8))
        self.assertEqual(pmt.s8vector_elements(p), [-1, -128, 127])
        p = pmt.from_numpy(np.array([-(1 << 63), (1 << 63) - 1], dtype=np.int64))
        self.assertEqual(pmt.s64vector_elements(p), [-(1 << 63), (1 << 63) - 1])
        p = pmt.from_numpy(np.array([(1 << 64) - 1], dtype=np.uint64))
        self.assertEqual(pmt.u64vector_elements(p), [(1 << 64) - 1])

    def test_from_numpy_layouts(self):
        base = np.arange(24, dtype=np.int32)
        cases = [
            base[::2],                               # strided
            base[::-1],                              # reversed
            base.reshape(4, 6),                      # 2-D, flattened in C order
            base.reshape(4, 6).T,                    # transposed
            np.asfortranarray(base.reshape(4, 6)),   # Fortran order
            base.reshape(2, 3, 4)[:, ::-1, ::2],     # 3-D, mixed strides
            base[5:6],                               # one element
            np.array(7, dtype=np.int32),             # 0-D
        ]
        for a in cases:
            expected = [int(x) for x in a.flatten()]
            self.assertEqual(pmt.s32vector_elements(pmt.from_numpy(a)), expected)
            # to_pmt() agrees
            self.assertEqual(pmt.s32vector_elements(pmt.to_pmt(a)), expected)

    def test_from_numpy_unsupported(self):
        for a in (np.array([True, False]), np.array([1.0], dtype=np.float16),
                  np.array(['a']), np.array([object()]),
                  np.array([1], dtype=np.dtype(np.int32).newbyteorder())):
            with self.assertRaises(TypeError, msg=str(a.dtype)):
                pmt.from_numpy(a)
        # long double is wider than double on some platforms only; where it
        # is the same (Windows), numpy.longdouble arrays are f64vectors
        a = np.array([1.0], dtype=np.longdouble)
        if np.dtype(np.longdouble).itemsize > 8:
            with self.assertRaises(TypeError):
                pmt.from_numpy(a)
        else:
            self.assertTrue(pmt.is_f64vector(pmt.from_numpy(a)))
        for a in ([1, 2, 3], 1, None, pmt.from_long(1)):
            with self.assertRaises(TypeError):
                pmt.from_numpy(a)

    def test_roundtrip_values(self):
        rng = np.random.default_rng(1)
        for tag, dtype in self.types:
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                a = rng.integers(info.min, info.max, size=1000, dtype=dtype, endpoint=True)
            elif np.issubdtype(dtype, np.complexfloating):
                a = (rng.normal(size=1000) + 1j * rng.normal(size=1000)).astype(dtype)
            else:
                a = rng.normal(size=1000).astype(dtype)
                a[:3] = [np.inf, -np.inf, np.nan]
            p = pmt.from_numpy(a)
            self.assertEqual(p.view().tobytes(), a.tobytes(), tag)
            self.assertEqual(p.to_numpy().tobytes(), a.tobytes(), tag)
            self.assertEqual(pmt.from_bytes(p.to_bytes()).view().tobytes(), a.tobytes(), tag)

    def test_to_pmt_matches_elementwise_conversion(self):
        # pmt.to_pmt()/to_python() on arrays copy the data as one block now;
        # the result must be what the element by element conversion gave
        rng = np.random.default_rng(2)
        for dtype, tag in ((np.uint8, 'u8'), (np.uint16, 'u16'), (np.uint32, 'u32'),
                           (np.int16, 's16'), (np.int32, 's32'),
                           (np.float32, 'f32'), (np.float64, 'f64'),
                           (np.complex64, 'c32'), (np.complex128, 'c64')):
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                a = rng.integers(info.min, info.max, size=(10, 7), dtype=dtype, endpoint=True)
                convert = int
            elif np.issubdtype(dtype, np.complexfloating):
                a = (rng.normal(size=(10, 7)) + 1j * rng.normal(size=(10, 7))).astype(dtype)
                convert = complex
            else:
                a = rng.normal(size=(10, 7)).astype(dtype)
                convert = float
            p = pmt.to_pmt(a)
            old = getattr(pmt, 'init_%svector' % tag)(a.size, list(map(convert, np.ravel(a))))
            self.assertTrue(getattr(pmt, 'is_%svector' % tag)(p), tag)
            self.assertTrue(pmt.equal(p, old), tag)
            self.assertEqual(p.to_bytes(), old.to_bytes(), tag)
            back = pmt.to_python(p)
            old_back = np.array(getattr(pmt, '%svector_elements' % tag)(p), dtype=dtype)
            self.assertEqual(back.dtype, old_back.dtype, tag)
            self.assertEqual(back.tobytes(), old_back.tobytes(), tag)
            self.assertTrue(back.flags.writeable and back.flags.owndata, tag)

    def test_legacy_mappings_still_honoured(self):
        from pmt import pmt_to_python as pmt2py
        # entries added to the mapping tables are used
        key = np.dtype(np.float16)
        self.assertNotIn(key, pmt2py.numpy_mappings)
        pmt2py.numpy_mappings[key] = (pmt.init_f32vector, float, pmt.f32vector_elements,
                                      pmt.is_f32vector)
        try:
            p = pmt.to_pmt(np.array([-1, 2.5], dtype=np.float16))
            self.assertTrue(pmt.is_f32vector(p))
            self.assertEqual(pmt.f32vector_elements(p), [-1, 2.5])
        finally:
            del pmt2py.numpy_mappings[key]


class test_value(unittest.TestCase):

    def test_value(self):
        self.assertEqual(pmt.from_long(7).value, 7)
        self.assertEqual(pmt.from_double(1.5).value, 1.5)
        self.assertEqual(pmt.from_complex(1, 2).value, 1 + 2j)
        self.assertEqual(pmt.intern("7").value, "7")
        self.assertIs(pmt.PMT_T.value, True)
        self.assertIs(pmt.PMT_F.value, False)
        self.assertIsNone(pmt.PMT_NIL.value)
        self.assertEqual(pmt.to_pmt({'a': [1, (2, 'x')]}).value, {'a': [1, (2, 'x')]})
        a = pmt.init_f32vector(2, [1, 2]).value
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.tolist(), [1, 2])

    def test_same_as_to_python(self):
        for p in (pmt.from_long(7), pmt.to_pmt([1, 'x', None]), pmt.to_pmt({'a': 1}),
                  pmt.cons(pmt.from_long(1), pmt.PMT_NIL)):
            self.assertEqual(p.value, p.to_python())
            self.assertEqual(p.value, pmt.to_python(p))

    def test_read_only(self):
        p = pmt.from_long(7)
        with self.assertRaises(AttributeError):
            p.value = 8
        with self.assertRaises(AttributeError):
            del p.value
        self.assertEqual(p.value, 7)

    def test_value_is_a_copy(self):
        v = pmt.to_pmt([1, 2])
        value = v.value
        value[0] = 9
        self.assertEqual(v.value, [1, 2])


class test_introspection(unittest.TestCase):

    def samples(self):
        return [
            ('null', pmt.PMT_NIL),
            ('null', pmt.make_dict()),
            ('bool', pmt.PMT_T),
            ('bool', pmt.PMT_F),
            ('eof', pmt.PMT_EOF),
            ('symbol', pmt.intern("7")),
            ('symbol', pmt.intern("it's \"quoted\"\n")),
            ('symbol', pmt.intern("héllo")),
            ('integer', pmt.from_long(7)),
            ('integer', pmt.from_long(LONG_MIN)),
            ('integer', pmt.from_long(LONG_MAX)),
            ('uint64', pmt.from_uint64(7)),
            ('uint64', pmt.from_uint64((1 << 64) - 1)),
            ('real', pmt.from_double(7)),
            ('real', pmt.from_double(-2.5e-300)),
            ('real', pmt.from_double(float('inf'))),
            ('real', pmt.from_double(float('-inf'))),
            ('complex', pmt.from_complex(1, -2)),
            ('complex', pmt.from_complex(float('inf'), 0)),
            ('pair', pmt.cons(pmt.from_long(1), pmt.intern("cdr"))),
            ('pair', pmt.list3(pmt.from_long(1), pmt.PMT_NIL, pmt.intern("three"))),
            ('dict', pmt.to_pmt({'a': 1, 'b': {'c': [1, 'x', None]}, 7: 2.5})),
            ('tuple', pmt.make_tuple()),
            ('tuple', pmt.to_pmt((1,))),
            ('tuple', pmt.to_pmt((1, 'x', (2.5,)))),
            ('vector', pmt.make_vector(0, pmt.PMT_NIL)),
            ('vector', pmt.to_pmt([1, 'x', [2.5, []], {'k': (1, 2)}])),
            ('u8vector', pmt.init_u8vector(0, [])),
            ('u8vector', pmt.init_u8vector(3, [1, 2, 255])),
            ('s8vector', pmt.init_s8vector(2, [-1, 1])),
            ('u16vector', pmt.init_u16vector(2, [1, 65535])),
            ('s16vector', pmt.init_s16vector(2, [-1, 1])),
            ('u32vector', pmt.init_u32vector(2, [1, 1 << 31])),
            ('s32vector', pmt.init_s32vector(2, [-1, 1])),
            ('u64vector', pmt.init_u64vector(2, [1, 1 << 63])),
            ('s64vector', pmt.init_s64vector(2, [-1, 1])),
            ('f32vector', pmt.init_f32vector(3, [1.5, -2.5, float('inf')])),
            ('f64vector', pmt.init_f64vector(2, [1.5, 1e-300])),
            ('c32vector', pmt.init_c32vector(2, [1 + 2j, -1j])),
            ('c64vector', pmt.init_c64vector(2, [1 + 2j, complex(float('-inf'), 0)])),
            ('pair', pmt.cons(pmt.to_pmt({'meta': 1}), pmt.init_u8vector(2, [1, 2]))),
        ]

    def test_type_name(self):
        for name, p in self.samples():
            self.assertEqual(p.type_name(), name, repr(p))

    def test_to_repr_examples(self):
        self.assertEqual(pmt.from_long(7).to_repr(), "pmt.from_long(7)")
        self.assertEqual(pmt.from_uint64(7).to_repr(), "pmt.from_uint64(7)")
        self.assertEqual(pmt.from_double(7).to_repr(), "pmt.from_double(7.0)")
        self.assertEqual(pmt.intern("7").to_repr(), "pmt.intern('7')")
        self.assertEqual(pmt.from_complex(7, 0).to_repr(), "pmt.from_complex(7.0, 0.0)")
        self.assertEqual(pmt.PMT_NIL.to_repr(), "pmt.PMT_NIL")
        self.assertEqual(pmt.PMT_T.to_repr(), "pmt.PMT_T")
        self.assertEqual(pmt.init_u8vector(2, [1, 2]).to_repr(), "pmt.init_u8vector(2, [1, 2])")
        self.assertEqual(pmt.to_pmt({'a': [1, 2.5]}).to_repr(),
                         "pmt.to_pmt({pmt.intern('a'): "
                         "pmt.to_pmt([pmt.from_long(1), pmt.from_double(2.5)])})")
        self.assertEqual(pmt.to_pmt((1,)).to_repr(), "pmt.to_pmt((pmt.from_long(1),))")
        # what repr() can't tell apart
        ambiguous = [pmt.from_long(7), pmt.from_uint64(7), pmt.from_double(7), pmt.intern("7")]
        self.assertEqual(len({repr(p) for p in ambiguous}), 1)
        self.assertEqual(len({p.to_repr() for p in ambiguous}), 4)

    def test_to_repr_evaluates_to_the_same_pmt(self):
        for name, p in self.samples():
            text = p.to_repr()
            q = eval(text, {'pmt': pmt})
            self.assertEqual(q.type_name(), name, text)
            self.assertTrue(pmt.equal(p, q), text)
            self.assertEqual(q.to_repr(), text)
            if name != 'tuple' or len(p):
                self.assertEqual(q.to_bytes(), p.to_bytes(), text)

    def test_to_repr_nan(self):
        q = eval(pmt.from_double(float('nan')).to_repr(), {'pmt': pmt})
        self.assertTrue(pmt.is_real(q))
        self.assertNotEqual(float(q), float(q))
        q = eval(pmt.init_f32vector(1, [float('nan')]).to_repr(), {'pmt': pmt})
        self.assertTrue(np.isnan(q.view()).all())

    def test_to_repr_long_list(self):
        # lists are chains of pairs; no recursion per element
        lst = pmt.PMT_NIL
        for i in range(20000):
            lst = pmt.cons(pmt.from_long(i), lst)
        text = lst.to_repr()
        self.assertTrue(text.startswith("pmt.cons(pmt.from_long(19999), pmt.cons("))
        self.assertTrue(text.endswith("pmt.PMT_NIL" + ")" * 20000))

    def test_repr_unchanged(self):
        self.assertEqual(repr(pmt.from_long(7)), "7")
        self.assertEqual(repr(pmt.intern("7")), "7")
        self.assertEqual(str(pmt.to_pmt({'a': [1, 2.5]})), "((a . #(1 2.5)))")

    @unittest.skipIf(sys.version_info < (3, 10), "match needs Python 3.10")
    def test_match(self):
        source = '''
def classify(p):
    match p:
        case pmt.pmt_base(bool() as b):
            return ('bool', b)
        case pmt.pmt_base(str() as s):
            return ('str', s)
        case pmt.pmt_base(int() as i):
            return ('int', i)
        case pmt.pmt_base(float(value)):
            return ('float', value)
        case pmt.pmt_base({'cmd': str() as cmd, **rest}):
            return ('command', cmd, rest)
        case pmt.pmt_base([x, y]):
            return ('two', x, y)
        case pmt.pmt_base(value=None):
            return ('none',)
        case pmt.pmt_base():
            return ('other',)
    return ('not a pmt',)
'''
        namespace = {'pmt': pmt}
        exec(source, namespace)
        classify = namespace['classify']
        self.assertEqual(classify(pmt.PMT_T), ('bool', True))
        self.assertEqual(classify(pmt.intern("7")), ('str', "7"))
        self.assertEqual(classify(pmt.from_long(7)), ('int', 7))
        self.assertEqual(classify(pmt.from_double(7)), ('float', 7.0))
        self.assertEqual(classify(pmt.to_pmt({'cmd': 'tune', 'freq': 1e6})),
                         ('command', 'tune', {'freq': 1e6}))
        self.assertEqual(classify(pmt.to_pmt([1, 'x'])), ('two', 1, 'x'))
        self.assertEqual(classify(pmt.PMT_NIL), ('none',))
        self.assertEqual(classify(pmt.from_complex(1, 2)), ('other',))
        self.assertEqual(classify(7), ('not a pmt',))
        self.assertEqual(pmt.pmt_base.__match_args__, ('value',))


class test_stubs(unittest.TestCase):

    def setUp(self):
        import ast
        import os
        srcdir = os.environ.get('srcdir', os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(srcdir, '__init__.pyi')
        if not os.path.exists(path):
            self.skipTest("stub file not found")
        self.assertTrue(os.path.exists(os.path.join(srcdir, 'py.typed')))
        with open(path) as f:
            tree = ast.parse(f.read())
        self.names = set()
        self.methods = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                self.names.add(node.name)
            elif isinstance(node, ast.AnnAssign):
                self.names.add(node.target.id)
            elif isinstance(node, ast.ClassDef):
                self.names.add(node.name)
                members = self.methods.setdefault(node.name, set())
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        members.add(item.name)
                    elif isinstance(item, ast.AnnAssign):
                        members.add(item.target.id)

    def test_module_is_covered(self):
        # functions, classes and the PMT constants
        public = {name for name in dir(pmt)
                  if not name.startswith('_') and
                  (callable(getattr(pmt, name)) or isinstance(getattr(pmt, name), pmt.pmt_base))}
        declared = {name for name in self.names if not name.startswith('_')}
        self.assertEqual(public - declared, set(), "missing in __init__.pyi")
        self.assertEqual(declared - public, set(), "declared in __init__.pyi, but not in pmt")

    def test_pmt_base_is_covered(self):
        declared = self.methods['pmt_base']
        # p[key] is implemented without __getitem__/__setitem__ methods
        public = {name for name in vars(pmt.pmt_base) if not name.startswith('_')}
        self.assertEqual(public - declared, set(), "missing in __init__.pyi")
        for name in declared - {'__getitem__', '__setitem__'}:
            self.assertTrue(hasattr(pmt.pmt_base, name), name)
        for name in ('__len__', '__bool__', '__iter__', '__contains__', '__reduce__',
                     '__int__', '__float__', '__complex__', '__match_args__'):
            self.assertIn(name, declared)


class test_all(unittest.TestCase):
    """ pmt.__all__, the names "from pmt import *" imports """

    def star_import(self):
        names = {}
        exec("from pmt import *", names)
        del names['__builtins__']
        return names

    def test_names_exist(self):
        self.assertEqual(len(pmt.__all__), len(set(pmt.__all__)))
        for name in pmt.__all__:
            self.assertTrue(hasattr(pmt, name), name)

    def test_star_import(self):
        names = self.star_import()
        self.assertEqual(set(names), set(pmt.__all__))
        self.assertIs(names['to_pmt'], pmt.to_pmt)
        self.assertIs(names['PMT_NIL'], pmt.PMT_NIL)

    def test_nothing_is_lost(self):
        # all that "from pmt import *" imported before there was an __all__:
        # the wrapped library, the constants, the conversion functions and
        # the modules that the package imports
        names = self.star_import()
        for name in vars(pmt.pmt_python):
            if not name.startswith('_'):
                self.assertIn(name, names)
        for name in ('PMT_NIL', 'PMT_T', 'PMT_F', 'PMT_EOF', 'to_python', 'to_pmt', 'to_pair',
                     'os', 'pmt_python', 'pmt_to_python'):
            self.assertIn(name, names)

    def test_api_is_exported(self):
        # functions, classes and PMT constants of the package
        public = {name for name in dir(pmt)
                  if not name.startswith('_') and
                  (callable(getattr(pmt, name)) or isinstance(getattr(pmt, name), pmt.pmt_base))}
        self.assertEqual(public - set(pmt.__all__), set())

    def test_no_new_leaks(self):
        names = self.star_import()
        for name in ('pmt_extensions', 'pmt_dataclass', 'pmt_pdu', 'dirname', 'filename',
                     'root_dir', 'bin_dir'):
            self.assertNotIn(name, names)


if __name__ == '__main__':
    unittest.main()
