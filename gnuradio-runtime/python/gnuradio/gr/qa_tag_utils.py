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

import collections.abc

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

    def test_equality(self):
        a, b = gr.tag_t(1, 'k', 2), gr.tag_t(1, 'k', 2)
        self.assertIsNot(a, b)
        self.assertTrue(a == a)
        self.assertTrue(a == b)
        self.assertFalse(a != b)
        self.assertEqual(a, gr.tag_t(a))
        # every field counts
        for other in (gr.tag_t(2, 'k', 2), gr.tag_t(1, 'j', 2), gr.tag_t(1, 'k', 3),
                      gr.tag_t(1, 'k', 2, 'src'), gr.tag_t(1, 'k', 2.0), gr.tag_t()):
            self.assertFalse(a == other, other)
            self.assertTrue(a != other, other)
            self.assertFalse(other == a, other)
        # PMTs are compared as pmt.equal() does, not by identity
        value = {'gain': 10, 'taps': [1, 2], 'data': np.arange(4, dtype=np.float32)}
        a, b = gr.tag_t(5, 'info', value, 'src'), gr.tag_t(5, 'info', value, 'src')
        self.assertIsNot(a.value, b.value)
        self.assertFalse(pmt.eq(a.value, b.value))
        self.assertEqual(a, b)
        b.value = dict(value, gain=11)
        self.assertNotEqual(a, b)
        self.assertEqual(gr.tag_t(), gr.tag_t())

        # tags of a class derived from tag_t are tags
        class my_tag(gr.tag_t):
            pass
        self.assertEqual(my_tag(1, 'k', 2), gr.tag_t(1, 'k', 2))
        self.assertEqual(gr.tag_t(1, 'k', 2), my_tag(1, 'k', 2))

    def test_equality_with_other_types(self):
        a = gr.tag_t(1, 'k', 2)
        for other in (None, 1, 'k', (1, pmt.intern('k'), pmt.from_long(2), pmt.PMT_F),
                      [1, 'k', 2, False], pmt.from_long(1), gr.tag_to_python(a), object()):
            self.assertFalse(a == other, other)
            self.assertTrue(a != other, other)
            self.assertFalse(other == a, other)
            self.assertTrue(other != a, other)

    def test_equality_of_fields_that_are_none(self):
        # a field can be assigned None, which is equal to None only
        a, b = gr.tag_t(1, 'k', 2), gr.tag_t(1, 'k', 2)
        a.value = None
        self.assertNotEqual(a, b)
        self.assertNotEqual(b, a)
        b.value = None
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertIsNone(list(a)[2])

    def test_hash(self):
        a, b, c = gr.tag_t(1, 'k', 2), gr.tag_t(1, 'k', 2), gr.tag_t(1, 'k', 3)
        d = gr.tag_t(2 ** 64 - 1, 'k', 2)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(hash(a), hash(a))
        # the offset is all that is hashed
        self.assertEqual(hash(a), hash(c))
        self.assertEqual(hash(a), hash(1))
        self.assertEqual(hash(d), hash(2 ** 64 - 1))
        self.assertIsInstance(a, collections.abc.Hashable)
        # in sets and as keys of dicts, equal tags are one
        self.assertEqual(len({a, b, a}), 1)
        self.assertEqual(len({a, b, c, d}), 3)
        seen = {a: 'a', c: 'c'}
        self.assertEqual(seen[b], 'a')
        self.assertEqual(seen[gr.tag_t(1, 'k', 3)], 'c')
        self.assertNotIn(d, seen)
        self.assertIn(b, [c, a])
        self.assertNotIn(d, [c, a])
        self.assertEqual([c, a].index(b), 1)
        self.assertEqual([a, c, b].count(a), 2)

    def test_ordering_is_unchanged(self):
        self.assertTrue(gr.tag_t(1) < gr.tag_t(2))
        self.assertFalse(gr.tag_t(2) < gr.tag_t(1))
        self.assertTrue(gr.tag_t(2) > gr.tag_t(1))
        self.assertTrue(gr.tag_t.offset_compare(gr.tag_t(1), gr.tag_t(2)))
        # == is stricter than the ordering, which is by offset alone: of
        # tags at the same offset neither is less, and they need not be equal
        a, b = gr.tag_t(1, 'a', 1), gr.tag_t(1, 'b', 2)
        self.assertFalse(a < b)
        self.assertFalse(b < a)
        self.assertFalse(a == b)
        with self.assertRaises(TypeError):
            a <= b
        with self.assertRaises(TypeError):
            a >= b
        # sorting is stable, by offset
        tags = [gr.tag_t(3, 'x'), b, gr.tag_t(0, 'y'), a]
        self.assertEqual([str(t.key) for t in sorted(tags)], ['y', 'b', 'a', 'x'])
        self.assertIs(min(tags), tags[2])
        self.assertIs(max(tags), tags[0])

    def test_unpacking(self):
        key, value, srcid = pmt.intern('rx_freq'), pmt.from_double(915e6), pmt.intern('src')
        tag = gr.tag_t(10, key, value, srcid)
        offset, k, v, s = tag
        self.assertEqual(offset, 10)
        self.assertIsInstance(offset, int)
        self.assertIs(k, key)
        self.assertIs(v, value)
        self.assertIs(s, srcid)
        self.assertEqual(len(tuple(tag)), 4)
        self.assertIsInstance(tag, collections.abc.Iterable)
        # in the order of the arguments of tag_t(), so that this is a copy
        self.assertEqual(gr.tag_t(*tag), tag)
        offset, k, v, s = gr.tag_t()
        self.assertEqual(offset, 0)
        self.assertTrue(pmt.is_null(k) and pmt.is_null(v) and pmt.eq(s, pmt.PMT_F))
        # the fields at the time of iter(), not a view of the tag
        fields = iter(tag)
        tag.offset = 11
        self.assertEqual(next(fields), 10)
        for offset, k, v, s in [gr.tag_t(1, 'a', 1), gr.tag_t(2, 'b', 2)]:
            self.assertEqual(offset, pmt.to_long(v))
        # a tag is no sequence, and is not taken for a value of a tag or a PMT
        with self.assertRaises(TypeError):
            len(tag)
        with self.assertRaises(TypeError):
            tag[0]
        with self.assertRaises(TypeError):
            gr.tag_t(1, 'k', tag)
        with self.assertRaises(TypeError):
            gr.tag_t().value = tag
        with self.assertRaises(ValueError):
            pmt.to_pmt(tag)
        self.assertIsNone(gr.python_to_tag(tag))

    def test_tags_of_a_flowgraph_are_values(self):
        sent = [gr.tag_t(0, 'rx_freq', 915e6, 'src'), gr.tag_t(3, 'info', {'gain': 10}, 'src'),
                gr.tag_t(3, 'rx_time', (17, 0.25), 'src')]

        class source(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "source", None, [np.float32])

            def work(self, input_items, output_items):
                if self.nitems_written(0) >= 100:
                    return -1
                if self.nitems_written(0) == 0:
                    for tag in sent:
                        self.add_item_tag(0, tag)
                n = min(len(output_items[0]), 100)
                output_items[0][:n] = 0
                return n

        class sink(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "sink", [np.float32], None)
                self.tags = []
                self.again = []

            def work(self, input_items, output_items):
                n = len(input_items[0])
                start = self.nitems_read(0)
                self.tags += self.get_tags_in_range(0, start, start + n)
                self.again += self.get_tags_in_range(0, start, start + n)
                return n

        src, snk = source(), sink()
        self.tb.connect(src, snk)
        self.tb.run()
        self.assertEqual(len(snk.tags), 3)
        # each call gives new objects for the same tags: they are equal now
        for one, other in zip(snk.tags, snk.again):
            self.assertIsNot(one, other)
            self.assertEqual(one, other)
            self.assertEqual(hash(one), hash(other))
        self.assertEqual(set(snk.tags), set(snk.again))
        self.assertEqual(len(set(snk.tags + snk.again)), 3)
        # and equal to those that were sent, whatever their order at an offset
        for tag in sent:
            self.assertIn(tag, snk.tags)
            self.assertEqual(snk.tags.count(tag), 1)
        self.assertEqual(set(snk.tags), set(sent))
        self.assertEqual({str(key): offset for offset, key, value, srcid in snk.tags},
                         {'rx_freq': 0, 'info': 3, 'rx_time': 3})

    def test_python_tag(self):
        tag = gr.tag_t(10, 'rx_freq', 915e6, 'src')
        a, b = gr.tag_to_python(tag), gr.tag_to_python(tag)
        self.assertEqual(repr(a), "<gr.PythonTag offset=10 key='rx_freq' value=915000000.0 srcid='src'>")
        self.assertEqual(str(a), repr(a))
        self.assertEqual(repr(gr.PythonTag()), "<gr.PythonTag offset=None key=None value=None srcid=False>")
        self.assertTrue(a == a)
        self.assertTrue(a == b)
        self.assertFalse(a != b)
        self.assertEqual(gr.PythonTag(), gr.PythonTag())
        for name, value in (('offset', 11), ('key', 'rx_time'), ('value', 2.4e9), ('srcid', 'other')):
            c = gr.tag_to_python(tag)
            setattr(c, name, value)
            self.assertFalse(a == c, name)
            self.assertTrue(a != c, name)
        for other in (None, 10, tag, (10, 'rx_freq', 915e6, 'src'), object()):
            self.assertFalse(a == other, other)
            self.assertTrue(a != other, other)
            self.assertFalse(other == a, other)
        # hashable still, and equal ones are one in a set or a dict
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b, a}), 1)
        self.assertEqual({a: 1}[b], 1)
        self.assertIsInstance(hash(gr.PythonTag()), int)
        self.assertIn(b, [a])

    def test_python_tag_values_with_arrays(self):
        # the Python values of uniform vectors are numpy arrays, which have no truth of ==
        value = {'taps': np.arange(4, dtype=np.float32), 'names': ['a', 'b'], 'n': (1, 2)}
        a = gr.tag_to_python(gr.tag_t(1, 'info', value))
        b = gr.tag_to_python(gr.tag_t(1, 'info', value))
        self.assertIsInstance(a.value['taps'], np.ndarray)
        self.assertEqual(a, b)
        b.value['taps'] = np.arange(1, 5, dtype=np.float32)
        self.assertNotEqual(a, b)
        b.value['taps'] = np.arange(3, dtype=np.float32)
        self.assertNotEqual(a, b)
        b.value['taps'] = [0.0, 1.0, 2.0, 3.0]
        self.assertNotEqual(a, b)
        a = gr.tag_to_python(gr.tag_t(1, 'v', np.arange(3, dtype=np.int16)))
        b = gr.tag_to_python(gr.tag_t(1, 'v', np.arange(3, dtype=np.int16)))
        self.assertEqual(a, b)
        b.value = np.arange(3, dtype=np.int32)
        self.assertNotEqual(a, b)
        self.assertEqual(len({a, b}), 2)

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
