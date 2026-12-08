#!/usr/bin/env python
#
# Copyright 2007,2010 Free Software Foundation, Inc.
# Copyright 2021,2025 Marcus Müller <mmueller@gnuradio.org>
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

from gnuradio import gr, gr_unittest
import numpy as np
import pmt


class test_tag_utils (gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def test_001(self):
        t = gr.tag_t()
        t.offset = 10
        t.key = pmt.string_to_symbol('key')
        t.value = pmt.from_long(23)
        t.srcid = pmt.from_bool(False)
        pt = gr.tag_to_python(t)
        self.assertEqual(pt.key, 'key')
        self.assertEqual(pt.value, 23)
        self.assertEqual(pt.offset, 10)

    def test_comparison(self):
        t = gr.tag_t()
        t.offset = 10
        t.key = pmt.string_to_symbol('key')
        t.value = pmt.from_long(23)
        t.srcid = pmt.from_bool(False)

        t2 = gr.tag_t()
        t2.offset = 100
        t2.key = pmt.string_to_symbol('aaa')
        t2.value = pmt.from_long(230)
        t2.srcid = pmt.from_bool(True)
        self.assertTrue(t < t2)
        self.assertTrue(t == t)
        self.assertTrue(t != t2)
        self.assertFalse(t > t2)
        self.assertFalse(t < t)

    def test_python_values_in_constructor(self):
        t = gr.tag_t(offset=10, key='rx_freq', value=915e6)
        self.assertEqual(t.offset, 10)
        self.assertTrue(pmt.eq(t.key, pmt.intern('rx_freq')))
        self.assertTrue(pmt.equal(t.value, pmt.from_double(915e6)))
        self.assertTrue(pmt.eq(t.srcid, pmt.PMT_F))

        t = gr.tag_t(7, 'k', {'gain': 10, 'taps': [1, 2]}, 'src')
        self.assertEqual(t.offset, 7)
        self.assertEqual(pmt.to_python(t.value), {'gain': 10, 'taps': [1, 2]})
        self.assertTrue(pmt.eq(t.srcid, pmt.intern('src')))

        # PMTs are taken as they are
        key, value = pmt.intern('k'), pmt.from_long(3)
        t = gr.tag_t(1, key, value)
        self.assertIs(t.key, key)
        self.assertIs(t.value, value)

        # every field is optional
        t = gr.tag_t(value=5)
        self.assertEqual(t.offset, 0)
        self.assertTrue(pmt.is_null(t.key))
        self.assertEqual(pmt.to_long(t.value), 5)
        self.assertEqual(gr.tag_t(2 ** 64 - 1).offset, 2 ** 64 - 1)
        self.assertEqual(gr.tag_t(offset=np.uint64(12)).offset, 12)

    def test_constructor_as_it_was(self):
        t = gr.tag_t()
        self.assertEqual(t.offset, 0)
        self.assertTrue(pmt.is_null(t.key))
        self.assertTrue(pmt.is_null(t.value))
        self.assertTrue(pmt.eq(t.srcid, pmt.PMT_F))

        t = gr.tag_t(3, 'k', 4)
        for copy in (gr.tag_t(t), gr.tag_t(rhs=t)):
            self.assertIsNot(copy, t)
            self.assertEqual(copy.offset, 3)
            self.assertIs(copy.key, t.key)
            self.assertIs(copy.value, t.value)

        class my_tag(gr.tag_t):
            def __init__(self, note):
                gr.tag_t.__init__(self)
                self.note = note
        self.assertEqual(my_tag('x').note, 'x')
        self.assertEqual(my_tag('x').offset, 0)

    def test_constructor_errors(self):
        for args, kwargs in (((1, 2, 3, 4, 5), {}), ((), {'foo': 1}), ((1,), {'offset': 2}),
                             ((), {'rhs': 3}), (('x',), {}), ((-1,), {}), ((2 ** 64,), {}),
                             ((1.5,), {}), ((1, 'k', object()), {}), ((1, None), {}),
                             ((), {'value': None}), ((), {'srcid': None}),
                             ((gr.tag_t(), 'k'), {})):
            with self.assertRaises(TypeError, msg=(args, kwargs)):
                gr.tag_t(*args, **kwargs)
        with self.assertRaisesRegex(TypeError, 'use pmt.PMT_NIL'):
            gr.tag_t(1, 'k', None)

    def test_python_values_in_assignment(self):
        t = gr.tag_t()
        t.key = 'rx_time'
        t.value = (1700000000, 0.25)
        t.srcid = 'usrp'
        self.assertTrue(pmt.eq(t.key, pmt.intern('rx_time')))
        self.assertTrue(pmt.is_tuple(t.value))
        self.assertEqual(pmt.to_python(t.value), (1700000000, 0.25))
        self.assertTrue(pmt.eq(t.srcid, pmt.intern('usrp')))
        t.value = 2.5
        self.assertTrue(pmt.is_real(t.value))
        t.value = np.arange(3, dtype=np.float32)
        self.assertTrue(pmt.is_f32vector(t.value))

        # a PMT is assigned as it is, and read as a PMT
        value = pmt.from_long(1)
        t.value = value
        self.assertIs(t.value, value)
        self.assertIsInstance(t.key, pmt.pmt_base)

        # what was an error and has no PMT still is one
        for name in ('key', 'value', 'srcid'):
            with self.assertRaises(TypeError):
                setattr(t, name, object())
            self.assertIsInstance(getattr(t, name), pmt.pmt_base)
        with self.assertRaises(TypeError):
            t.offset = 'x'
        with self.assertRaises(TypeError):
            t.offset = -1
        # None was accepted, and still is
        t.value = None
        self.assertIsNone(t.value)

    def test_repr(self):
        t = gr.tag_t(10, 'rx_freq', 915e6)
        self.assertEqual(repr(t), '<gr.tag_t offset=10 key=rx_freq value=9.15e+08 srcid=#f>')
        self.assertEqual(str(t), repr(t))
        self.assertEqual(repr(gr.tag_t()), '<gr.tag_t offset=0 key=() value=() srcid=#f>')
        t.value = None
        self.assertEqual(repr(t), '<gr.tag_t offset=10 key=rx_freq value=None srcid=#f>')

    def test_identity_is_unchanged(self):
        a, b = gr.tag_t(1, 'k', 2), gr.tag_t(1, 'k', 2)
        self.assertTrue(a == a)
        self.assertFalse(a == b)
        self.assertEqual(len({a, b, a}), 2)
        self.assertTrue(gr.tag_t(1) < gr.tag_t(2))
        self.assertTrue(gr.tag_t.offset_compare(gr.tag_t(1), gr.tag_t(2)))

    def test_002(self):
        offset = 10
        key = pmt.string_to_symbol('key')
        value = pmt.from_long(23)
        srcid = pmt.from_bool(False)

        format_dict = {'offset': offset,
                       'key': key,
                       'value': value,
                       'srcid': srcid}
        format_list = [offset, key, value, srcid]
        format_tuple = (offset, key, value, srcid)

        t_dict = gr.python_to_tag(format_dict)
        t_list = gr.python_to_tag(format_list)
        t_tuple = gr.python_to_tag(format_tuple)

        self.assertTrue(pmt.equal(t_dict.key, key))
        self.assertTrue(pmt.equal(t_dict.value, value))
        self.assertEqual(t_dict.offset, offset)

        self.assertTrue(pmt.equal(t_list.key, key))
        self.assertTrue(pmt.equal(t_list.value, value))
        self.assertEqual(t_list.offset, offset)

        self.assertTrue(pmt.equal(t_tuple.key, key))
        self.assertTrue(pmt.equal(t_tuple.value, value))
        self.assertEqual(t_tuple.offset, offset)

    def test_003(self):
        offsets = (6, 3, 8)
        key = pmt.string_to_symbol('key')
        srcid = pmt.string_to_symbol('qa_tag_utils')
        tags = []

        for k in offsets:
            t = gr.tag_t()
            t.offset = k
            t.key = key
            t.value = pmt.from_long(k)
            t.srcid = srcid
            tags.append(t)

        for k, t in zip(sorted(offsets), sorted(tags)):
            self.assertEqual(t.offset, k)
            self.assertTrue(pmt.equal(t.key, key))
            self.assertTrue(pmt.equal(t.value, pmt.from_long(k)))
            self.assertTrue(pmt.equal(t.srcid, srcid))

        tmin = min(tags)
        self.assertEqual(tmin.offset, min(offsets))
        self.assertTrue(pmt.equal(tmin.key, key))
        self.assertTrue(pmt.equal(tmin.value, pmt.from_long(min(offsets))))
        self.assertTrue(pmt.equal(tmin.srcid, srcid))

        tmax = max(tags)
        self.assertEqual(tmax.offset, max(offsets))
        self.assertTrue(pmt.equal(tmax.key, key))
        self.assertTrue(pmt.equal(tmax.value, pmt.from_long(max(offsets))))
        self.assertTrue(pmt.equal(tmax.srcid, srcid))


if __name__ == '__main__':
    gr_unittest.run(test_tag_utils)
