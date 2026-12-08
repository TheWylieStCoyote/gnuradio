#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Python values as arguments of the functions of the PMT library """

import inspect
import re
import unittest

import numpy as np
import pmt
from pmt import pmt_functions, pmt_python


class test_pmt_functions(unittest.TestCase):

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))

    def setUp(self):
        self.d = pmt.dict_add(pmt.make_dict(), pmt.intern('a'), pmt.from_long(1))

    # the table

    def test_table_matches_library(self):
        # parameter names and positions are those of the wrapped functions
        for name, (params, convertible) in pmt_functions.ACCEPTING_PYTHON.items():
            doc = getattr(pmt_python, name).__doc__
            self.assertIs(getattr(pmt, name), getattr(pmt_functions, name))
            self.assertIsNot(getattr(pmt, name), getattr(pmt_python, name))
            if name == 'make_tuple':
                continue
            match = re.match(r'%s\((.*)\) -> ' % name, doc)
            self.assertTrue(match, name)
            native = [p.split(':')[0].strip() for p in match.group(1).split(',')]
            self.assertEqual(list(params), native, name)
            for p in convertible:
                self.assertIn(p, params)

    def test_wrappers_look_like_the_functions(self):
        self.assertEqual(pmt.dict_add.__name__, 'dict_add')
        self.assertEqual(str(inspect.signature(pmt.dict_add)), '(dict, key, value)')
        self.assertIn(pmt_python.dict_add.__doc__.strip(), pmt.dict_add.__doc__)
        self.assertIn('Python values', pmt.dict_add.__doc__)

    # calls with PMTs are what they were

    def test_pmt_arguments_unchanged(self):
        a, b = pmt.from_long(1), pmt.intern('b')
        self.assertPmtEqual(pmt.cons(a, b), pmt_python.cons(a, b))
        self.assertIs(pmt.car(pmt.cons(a, b)), a)
        self.assertIs(pmt.dict_ref(self.d, b, a), a)
        self.assertIs(pmt.dict_ref(dict=self.d, key=b, not_found=a), a)
        self.assertIs(pmt.tuple_ref(pmt.make_tuple(a, b), 1), b)
        self.assertTrue(pmt.is_tuple(pmt.make_tuple()))
        self.assertEqual(pmt.length(pmt.make_tuple()), 0)
        v = pmt.make_vector(2, a)
        pmt.vector_set(v, 0, b)
        self.assertIs(pmt.vector_ref(v, 0), b)
        self.assertIs(pmt.vector_ref(v, 1), a)

    def test_errors_unchanged(self):
        a = pmt.from_long(1)
        with self.assertRaises(TypeError):
            pmt.cons(a)
        with self.assertRaises(TypeError):
            pmt.cons(a, a, a)
        with self.assertRaises(TypeError):
            pmt.dict_ref(self.d, a)
        with self.assertRaises(TypeError):
            pmt.make_vector('2', a)
        with self.assertRaises(TypeError):
            pmt.vector_set(pmt.make_vector(2, a), '0', a)
        with self.assertRaises(pmt.wrong_type):
            pmt.dict_add(a, a, a)
        with self.assertRaises(pmt.out_of_range):
            pmt.vector_set(pmt.make_vector(2, a), 5, a)

    def test_none_is_rejected(self):
        # as it is by the library, see test23_none_exception in qa_pmt.py
        a = pmt.from_long(1)
        for call in (lambda: pmt.cons(None, a),
                     lambda: pmt.cons(a, None),
                     lambda: pmt.dict_ref(self.d, 'a', None),
                     lambda: pmt.dict_ref(self.d, None, a),
                     lambda: pmt.dict_add(self.d, 'k', None),
                     lambda: pmt.equal(a, None),
                     lambda: pmt.list2(1, None),
                     lambda: pmt.make_tuple(None),
                     lambda: pmt.make_vector(2, None),
                     lambda: pmt.dict_add(None, 'k', 1)):
            with self.assertRaises(TypeError):
                call()
        with self.assertRaisesRegex(TypeError, "use pmt.PMT_NIL"):
            pmt.dict_ref(self.d, 'a', None)

    def test_containers_have_to_be_pmts(self):
        for call in (lambda: pmt.dict_add({}, 'k', 1),
                     lambda: pmt.dict_ref({'a': 1}, 'a', 0),
                     lambda: pmt.dict_has_key({'a': 1}, 'a'),
                     lambda: pmt.dict_delete({'a': 1}, 'a'),
                     lambda: pmt.list_add([1], 2),
                     lambda: pmt.member(1, [1]),
                     lambda: pmt.assoc('a', {'a': 1}),
                     lambda: pmt.acons('a', 1, {}),
                     lambda: pmt.vector_set([1], 0, 1),
                     lambda: pmt.set_car((1, 2), 1)):
            with self.assertRaises(TypeError):
                call()
        # the error tells the arguments as they were given
        with self.assertRaisesRegex(TypeError, r"Invoked with: \{\}, 'k', 1"):
            pmt.dict_add({}, 'k', 1)

    def test_unconvertible_values(self):
        a = pmt.from_long(1)
        with self.assertRaises(TypeError):
            pmt.cons(object(), a)
        with self.assertRaises(TypeError):
            pmt.cons(a, 2**70)
        with self.assertRaises(TypeError):
            pmt.dict_add(self.d, 'k', np.zeros(2, dtype=np.float16))

    # Python values

    def test_pairs(self):
        p = pmt.cons('a', 1)
        self.assertPmtEqual(p, pmt_python.cons(pmt.intern('a'), pmt.from_long(1)))
        self.assertPmtEqual(pmt.cons(pmt.intern('a'), 1.5), pmt.to_pair('a', 1.5))
        pmt.set_car(p, 'b')
        pmt.set_cdr(p, [1, 2])
        self.assertEqual(pmt.to_python(p), ('b', [1, 2]))
        self.assertPmtEqual(pmt.cons(x='a', y=1), pmt.to_pair('a', 1))

    def test_comparison(self):
        self.assertTrue(pmt.equal(pmt.from_long(7), 7))
        self.assertTrue(pmt.equal(7, pmt.from_long(7)))
        self.assertFalse(pmt.equal(pmt.from_long(7), 7.0))
        self.assertFalse(pmt.equal(pmt.from_long(7), '7'))
        self.assertTrue(pmt.equal(pmt.to_pmt({'a': [1, 2]}), {'a': [1, 2]}))
        self.assertTrue(pmt.eqv(pmt.from_double(1.5), 1.5))
        # symbols are unique, so eq() finds them
        self.assertTrue(pmt.eq(pmt.intern('a'), 'a'))
        self.assertFalse(pmt.eq(pmt.from_double(1.5), 1.5))

    def test_dicts(self):
        d = pmt.dict_add(pmt.make_dict(), 'freq', 915e6)
        d = pmt.dict_add(d, 'gains', [10, 2.5])
        d = pmt.dict_add(d, 3, np.arange(3, dtype=np.uint8))
        self.assertEqual(pmt.to_python(pmt.dict_ref(d, 'gains', 0)), [10, 2.5])
        self.assertEqual(pmt.to_double(pmt.dict_ref(d, 'freq', 0)), 915e6)
        self.assertEqual(pmt.to_long(pmt.dict_ref(d, 'gain', -1)), -1)
        self.assertTrue(pmt.is_null(pmt.dict_ref(d, 'gain', pmt.PMT_NIL)))
        self.assertTrue(pmt.is_u8vector(pmt.dict_ref(d, 3, 0)))
        self.assertTrue(pmt.dict_has_key(d, 'freq'))
        self.assertTrue(pmt.dict_has_key(d, 3))
        self.assertFalse(pmt.dict_has_key(d, '3'))
        self.assertFalse(pmt.dict_has_key(pmt.dict_delete(d, 'freq'), 'freq'))
        self.assertEqual(pmt.length(d), 3)
        # adding does not change the dict it adds to
        self.assertFalse(pmt.dict_has_key(self.d, 'freq'))
        self.assertPmtEqual(pmt.dict_add(dict=self.d, key='k', value=True),
                            pmt_python.dict_add(self.d, pmt.intern('k'), pmt.PMT_T))

    def test_lists(self):
        self.assertPmtEqual(pmt.list1('a'), pmt_python.list1(pmt.intern('a')))
        lst = pmt.list6(1, 2.5, 'a', True, (1, 2), [3])
        self.assertEqual(pmt.length(lst), 6)
        self.assertEqual([pmt.to_python(pmt.nth(i, lst)) for i in range(6)],
                         [1, 2.5, 'a', True, (1, 2), [3]])
        for n in range(1, 7):
            self.assertEqual(pmt.length(getattr(pmt, 'list%d' % n)(*range(n))), n)
        lst = pmt.list_add(pmt.list2('a', 'b'), 'c')
        self.assertEqual(pmt.length(lst), 3)
        self.assertTrue(pmt.list_has(lst, 'c'))
        self.assertFalse(pmt.list_has(pmt.list_rm(lst, 'c'), 'c'))
        self.assertPmtEqual(pmt.member('b', lst), pmt.list2('b', 'c'))
        self.assertPmtEqual(pmt.memq('b', lst), pmt.list2('b', 'c'))
        self.assertPmtEqual(pmt.memv(2, pmt.list2(1, 2)), pmt.list1(2))
        self.assertTrue(pmt.is_false(pmt.member('z', lst)))

    def test_alists(self):
        alist = pmt.acons('a', 1, pmt.acons('b', [2], pmt.PMT_NIL))
        self.assertPmtEqual(pmt.assoc('b', alist), pmt.to_pair('b', [2]))
        self.assertPmtEqual(pmt.assq('a', alist), pmt.to_pair('a', 1))
        self.assertPmtEqual(pmt.assv('a', alist), pmt.to_pair('a', 1))
        self.assertTrue(pmt.is_false(pmt.assoc('c', alist)))

    def test_tuples_and_vectors(self):
        t = pmt.make_tuple(1, 'a', [2], pmt.PMT_NIL)
        self.assertTrue(pmt.is_tuple(t))
        self.assertEqual(pmt.to_python(t), (1, 'a', [2], None))
        self.assertEqual(pmt.length(pmt.make_tuple(*range(10))), 10)

    def test_make_tuple_of_any_length(self):
        a = pmt.intern('a')
        for n in (0, 1, 9, 10, 11, 12, 100):
            pmts = [pmt.from_long(i) for i in range(n)]
            for elements in (pmts, list(range(n))):
                t = pmt.make_tuple(*elements)
                self.assertTrue(pmt.is_tuple(t), n)
                self.assertEqual(pmt.length(t), n)
                self.assertEqual(pmt.to_python(t), tuple(range(n)))
            if n:
                # the elements are the PMTs given, not copies
                self.assertIs(pmt.tuple_ref(pmt.make_tuple(*pmts), n - 1), pmts[-1])
        # mixed, and longer than the C++ function takes
        t = pmt.make_tuple(*[a, 1, 'b', 2.5, [1], {'k': 1}, (1, 2), True, a, a, a, 12])
        self.assertEqual(pmt.to_python(t),
                         ('a', 1, 'b', 2.5, [1], {'k': 1}, (1, 2), True, 'a', 'a', 'a', 12))
        self.assertPmtEqual(pmt.make_tuple(*range(11)), pmt.to_tuple(pmt.to_pmt(list(range(11)))))
        # what is no element is still rejected, however many there are
        for n in (1, 10, 11, 30):
            with self.assertRaisesRegex(TypeError, 'None is not a PMT'):
                pmt.make_tuple(*[a] * (n - 1) + [None])
            with self.assertRaises(TypeError):
                pmt.make_tuple(*[a] * (n - 1) + [object()])
        with self.assertRaises(TypeError):
            pmt.make_tuple(elements=[a])
        # the C++ function is as it was
        with self.assertRaises(TypeError):
            pmt_python.make_tuple(*[a] * 11)

    def test_to_pmt_of_long_tuples(self):
        for n in (10, 11, 50):
            t = pmt.to_pmt(tuple(range(n)))
            self.assertTrue(pmt.is_tuple(t))
            self.assertEqual(pmt.to_python(t), tuple(range(n)))
        nested = pmt.to_pmt({'t': tuple(range(12))})
        self.assertEqual(pmt.to_python(nested), {'t': tuple(range(12))})
        v = pmt.make_vector(3, 0.5)
        self.assertEqual(pmt.to_python(v), [0.5, 0.5, 0.5])
        pmt.vector_set(v, 1, 'a')
        pmt.vector_set(vector=v, k=2, obj={'k': 1})
        self.assertEqual(pmt.to_python(v), [0.5, 'a', {'k': 1}])
        pmt.vector_fill(v, 7)
        self.assertEqual(pmt.to_python(v), [7, 7, 7])

    def test_nested_none_is_converted(self):
        # as pmt.to_pmt() does; only an argument that is None is rejected
        self.assertEqual(pmt.to_python(pmt.cons('a', [None, 1])), ('a', [None, 1]))


if __name__ == '__main__':
    unittest.main()
