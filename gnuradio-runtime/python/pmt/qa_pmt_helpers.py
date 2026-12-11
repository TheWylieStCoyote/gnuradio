#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" The dict and list helpers of PMT objects """

import collections
import unittest

import numpy as np
import pmt
from pmt import pmt_python


class test_dict_helpers(unittest.TestCase):

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))

    def test_make_dict_empty(self):
        self.assertTrue(pmt.is_null(pmt.make_dict()))
        self.assertIs(pmt.make_dict(), pmt.PMT_NIL)
        self.assertIs(pmt.make_dict({}), pmt.PMT_NIL)
        self.assertIs(pmt.make_dict(None), pmt.PMT_NIL)

    def test_make_dict(self):
        d = pmt.make_dict({'freq': 915e6, 3: [1, 2]})
        self.assertTrue(pmt.is_dict(d))
        self.assertEqual(pmt.to_python(d), {'freq': 915e6, 3: [1, 2]})
        self.assertPmtEqual(d, pmt.to_pmt({'freq': 915e6, 3: [1, 2]}))
        d = pmt.make_dict(freq=915e6, data=np.arange(2, dtype=np.uint8))
        self.assertEqual(sorted(k.to_python() for k in d), ['data', 'freq'])
        self.assertTrue(pmt.is_u8vector(d['data']))
        # keyword arguments are added last
        self.assertEqual(pmt.to_python(pmt.make_dict({'a': 1, 'b': 2}, a=3)), {'a': 3, 'b': 2})
        self.assertEqual(pmt.to_python(pmt.make_dict(collections.OrderedDict(a=1))), {'a': 1})

    def test_make_dict_from_pmt(self):
        d = pmt.make_dict(a=1)
        self.assertPmtEqual(pmt.make_dict(d), d)
        self.assertEqual(pmt.to_python(pmt.make_dict(d, b=2)), {'a': 1, 'b': 2})
        # keys that are PMTs and equal make one item
        d = pmt.make_dict({pmt.from_long(1): 'a', pmt.from_long(1): 'b'})
        self.assertEqual(len(d), 1)

    def test_make_dict_errors(self):
        for items in (1, 'a', [('a', 1)], pmt.from_long(1), pmt.to_pmt([1])):
            with self.assertRaises(TypeError):
                pmt.make_dict(items)
        with self.assertRaises(TypeError):
            pmt.make_dict({}, {})
        with self.assertRaises(ValueError):
            pmt.make_dict(a=object())

    def test_set(self):
        d = pmt.make_dict(freq=915e6)
        d2 = d.set('gain', 10)
        self.assertEqual(pmt.to_python(d2), {'freq': 915e6, 'gain': 10})
        self.assertEqual(pmt.to_python(d), {'freq': 915e6})
        self.assertEqual(pmt.to_python(d.set('freq', 1.0)), {'freq': 1.0})
        self.assertEqual(pmt.to_python(d.set(pmt.intern('freq'), pmt.from_double(1.0))), {'freq': 1.0})
        self.assertPmtEqual(d2, pmt_python.dict_add(d, pmt.intern('gain'), pmt.from_long(10)))
        # on the empty dict, which is the null PMT
        self.assertEqual(pmt.to_python(pmt.PMT_NIL.set('a', 1)), {'a': 1})
        self.assertTrue(pmt.is_null(d.set('n', pmt.PMT_NIL)['n']))

    def test_set_errors(self):
        d = pmt.make_dict(freq=915e6)
        for p in (pmt.from_long(1), pmt.intern('a'), pmt.to_pmt([1]), pmt.to_pmt((1, 2)),
                  pmt.init_u8vector(1, [1])):
            with self.assertRaises(TypeError):
                p.set('a', 1)
            with self.assertRaises(TypeError):
                p.without('a')
            with self.assertRaises(TypeError):
                p.merged(a=1)
        with self.assertRaisesRegex(TypeError, "use pmt.PMT_NIL"):
            d.set('a', None)
        with self.assertRaises(TypeError):
            d.set(None, 1)
        with self.assertRaises(ValueError):
            d.set('a', object())
        with self.assertRaises(TypeError):
            d.set('a')

    def test_without(self):
        d = pmt.make_dict(freq=915e6, gain=10, name='rx')
        self.assertEqual(pmt.to_python(d.without('gain')), {'freq': 915e6, 'name': 'rx'})
        self.assertEqual(pmt.to_python(d.without('gain', pmt.intern('name'), 'nope')), {'freq': 915e6})
        self.assertPmtEqual(d.without(), d)
        self.assertEqual(len(d), 3)
        self.assertTrue(pmt.is_null(d.without('freq', 'gain', 'name')))
        self.assertTrue(pmt.is_null(pmt.PMT_NIL.without('a')))
        with self.assertRaises(TypeError):
            d.without(None)

    def test_merged(self):
        d = pmt.make_dict(freq=915e6, gain=10)
        self.assertEqual(pmt.to_python(d.merged({'gain': 20, 3: 'c'})), {'freq': 915e6, 'gain': 20, 3: 'c'})
        self.assertEqual(pmt.to_python(d.merged(name='rx')), {'freq': 915e6, 'gain': 10, 'name': 'rx'})
        self.assertEqual(pmt.to_python(d.merged(pmt.make_dict(gain=1), gain=2)), {'freq': 915e6, 'gain': 2})
        self.assertPmtEqual(d.merged(pmt.make_dict(a=1)), pmt.dict_update(d, pmt.make_dict(a=1)))
        self.assertPmtEqual(d.merged(), d)
        self.assertPmtEqual(d.merged({}), d)
        self.assertEqual(pmt.to_python(d), {'freq': 915e6, 'gain': 10})
        self.assertEqual(pmt.to_python(pmt.PMT_NIL.merged(a=1)), {'a': 1})
        # values nested in a mapping convert as to_pmt() does, None included
        self.assertTrue(pmt.is_null(d.merged({'n': None})['n']))
        for items in (1, 'a', [('a', 1)], pmt.from_long(1)):
            with self.assertRaises(TypeError):
                d.merged(items)


class test_list_helpers(unittest.TestCase):

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))

    def test_make_list(self):
        self.assertIs(pmt.make_list(), pmt.PMT_NIL)
        self.assertPmtEqual(pmt.make_list('a'), pmt.list1(pmt.intern('a')))
        self.assertPmtEqual(pmt.make_list(1, 'b', 2.5),
                            pmt.list3(pmt.from_long(1), pmt.intern('b'), pmt.from_double(2.5)))
        lst = pmt.make_list(*range(100))
        self.assertEqual(pmt.length(lst), 100)
        self.assertEqual(pmt.to_long(pmt.nth(99, lst)), 99)
        # PMTs are used as they are; a Python list is one item, a vector
        a = pmt.from_long(1)
        self.assertIs(pmt.car(pmt.make_list(a)), a)
        lst = pmt.make_list([1, 2], pmt.PMT_NIL)
        self.assertEqual(pmt.length(lst), 2)
        self.assertTrue(pmt.is_vector(pmt.car(lst)))
        with self.assertRaisesRegex(TypeError, "use pmt.PMT_NIL"):
            pmt.make_list(1, None)
        with self.assertRaises(ValueError):
            pmt.make_list(object())

    def test_make_list_long(self):
        lst = pmt.make_list(*range(100000))
        self.assertEqual(pmt.length(lst), 100000)
        self.assertEqual(len(lst.to_list()), 100000)

    def test_to_list(self):
        self.assertEqual(pmt.PMT_NIL.to_list(), [])
        a, b = pmt.intern('a'), pmt.from_long(1)
        elements = pmt.list2(a, b).to_list()
        self.assertIsInstance(elements, list)
        self.assertIs(elements[0], a)
        self.assertIs(elements[1], b)
        self.assertEqual([e.to_python() for e in pmt.make_list(1, 'b', [2]).to_list()], [1, 'b', [2]])
        # vectors and tuples
        self.assertEqual([e.to_python() for e in pmt.to_pmt([1, 2]).to_list()], [1, 2])
        self.assertEqual([e.to_python() for e in pmt.to_pmt((1, 2)).to_list()], [1, 2])
        # a dict is the list of its items
        items = pmt.make_dict(a=1).to_list()
        self.assertEqual(len(items), 1)
        self.assertPmtEqual(items[0], pmt.to_pair('a', 1))
        # there and back
        lst = pmt.make_list(1, 'b', 2.5)
        self.assertPmtEqual(pmt.make_list(*lst.to_list()), lst)

    def test_to_list_errors(self):
        for p in (pmt.from_long(1), pmt.intern('a'), pmt.PMT_T, pmt.to_pair('a', 1),
                  pmt.cons(pmt.PMT_T, pmt.to_pair('a', 1)), pmt.init_u8vector(1, [1])):
            with self.assertRaises(TypeError):
                p.to_list()

    def test_car_cdr(self):
        a, b = pmt.intern('a'), pmt.from_long(1)
        p = pmt.cons(a, b)
        self.assertIs(p.car, a)
        self.assertIs(p.cdr, b)
        lst = pmt.make_list(1, 2, 3)
        self.assertEqual(lst.car.to_python(), 1)
        self.assertEqual(lst.cdr.cdr.car.to_python(), 3)
        self.assertTrue(pmt.is_null(lst.cdr.cdr.cdr))
        # they follow set_car() and set_cdr()
        pmt.set_car(p, b)
        self.assertIs(p.car, b)
        # a PDU is a pair
        pdu = pmt.make_pdu({'a': 1}, b'ab')
        self.assertIs(pdu.car, pdu.pdu_meta)
        self.assertIs(pdu.cdr, pdu.pdu_data)

    def test_car_cdr_are_read_only_and_for_pairs(self):
        p = pmt.cons(pmt.PMT_T, pmt.PMT_F)
        with self.assertRaises(AttributeError):
            p.car = pmt.PMT_F
        with self.assertRaises(AttributeError):
            p.cdr = pmt.PMT_F
        for q in (pmt.PMT_NIL, pmt.from_long(1), pmt.intern('a'), pmt.to_pmt([1]), pmt.to_pmt((1, 2))):
            self.assertFalse(hasattr(q, 'car'))
            self.assertFalse(hasattr(q, 'cdr'))
            with self.assertRaises(AttributeError):
                q.car
        # the functions still raise what they did
        with self.assertRaises(pmt.wrong_type):
            pmt.car(pmt.from_long(1))


if __name__ == '__main__':
    unittest.main()
