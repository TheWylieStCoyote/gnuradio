#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" The helpers for PDUs: pairs of a dict PMT and a uniform vector PMT """

import collections
import unittest

import numpy as np
import pmt

VECTOR_TYPES = (
    (np.uint8, 'u8'), (np.int8, 's8'), (np.uint16, 'u16'), (np.int16, 's16'),
    (np.uint32, 'u32'), (np.int32, 's32'), (np.uint64, 'u64'), (np.int64, 's64'),
    (np.float32, 'f32'), (np.float64, 'f64'), (np.complex64, 'c32'), (np.complex128, 'c64'))


class test_make_pdu(unittest.TestCase):

    def test_from_dict_and_array(self):
        pdu = pmt.make_pdu({'freq': 915e6, 'seq': 7}, np.arange(4, dtype=np.uint8))
        self.assertTrue(pmt.is_pdu(pdu))
        self.assertTrue(pmt.equal(pmt.car(pdu), pmt.to_pmt({'freq': 915e6, 'seq': 7})))
        self.assertTrue(pmt.is_u8vector(pmt.cdr(pdu)))
        self.assertEqual(pmt.u8vector_elements(pmt.cdr(pdu)), [0, 1, 2, 3])

    def test_same_as_by_hand(self):
        by_hand = pmt.cons(pmt.dict_add(pmt.make_dict(), pmt.intern('k'), pmt.from_long(1)),
                           pmt.init_f32vector(2, [1.5, 2.5]))
        pdu = pmt.make_pdu({'k': 1}, np.array([1.5, 2.5], dtype=np.float32))
        self.assertTrue(pmt.equal(pdu, by_hand))
        self.assertEqual(pmt.serialize_str(pdu), pmt.serialize_str(by_hand))

    def test_all_vector_types(self):
        for dtype, tag in VECTOR_TYPES:
            pdu = pmt.make_pdu({}, np.array([1, 2], dtype=dtype))
            self.assertTrue(pmt.is_pdu(pdu), tag)
            self.assertTrue(getattr(pmt, 'is_%svector' % tag)(pmt.cdr(pdu)), tag)
        pdu = pmt.make_pdu({}, np.array([-1, 1], dtype=np.int8))
        self.assertEqual(pmt.s8vector_elements(pmt.cdr(pdu)), [-1, 1])

    def test_no_metadata(self):
        for meta in (None, {}, pmt.PMT_NIL, pmt.make_dict()):
            pdu = pmt.make_pdu(meta, b'\x01')
            self.assertTrue(pmt.is_pdu(pdu))
            self.assertTrue(pmt.is_null(pmt.car(pdu)))
        pdu = pmt.make_pdu()
        self.assertTrue(pmt.is_pdu(pdu))
        self.assertTrue(pmt.is_u8vector(pmt.cdr(pdu)))
        self.assertEqual(pmt.length(pmt.cdr(pdu)), 0)

    def test_metadata(self):
        meta = pmt.to_pmt({'a': 1})
        self.assertIs(pmt.car(pmt.make_pdu(meta, b'')), meta)
        pdu = pmt.make_pdu(collections.OrderedDict(a=1), b'')
        self.assertTrue(pmt.equal(pmt.car(pdu), meta))
        # values are converted like pmt.to_pmt() does, PMTs are kept
        pdu = pmt.make_pdu({'n': {'x': [1, 2.5]}, 'flag': pmt.PMT_T, 7: 'seven'}, b'')
        self.assertEqual(pmt.to_python(pmt.car(pdu)),
                         {'n': {'x': [1, 2.5]}, 'flag': True, 7: 'seven'})
        for meta in ([1], 'abc', 7, pmt.from_long(1), pmt.to_pmt([1]), pmt.intern('a')):
            with self.assertRaisesRegex(TypeError, "metadata of a PDU is a dict"):
                pmt.make_pdu(meta, b'')

    def test_data_from_bytes(self):
        for data in (b'\x00\x01\xff', bytearray(b'\x00\x01\xff'), memoryview(b'\x00\x01\xff')):
            pdu = pmt.make_pdu({}, data)
            self.assertTrue(pmt.is_u8vector(pmt.cdr(pdu)), type(data))
            self.assertEqual(pmt.u8vector_elements(pmt.cdr(pdu)), [0, 1, 255])

    def test_data_from_pmt(self):
        data = pmt.init_s16vector(2, [-1, 1])
        self.assertIs(pmt.cdr(pmt.make_pdu({}, data)), data)
        self.assertIs(pmt.cdr(pmt.make_pdu({}, data, dtype=np.int16)), data)
        converted = pmt.cdr(pmt.make_pdu({}, data, dtype=np.float32))
        self.assertTrue(pmt.is_f32vector(converted))
        self.assertEqual(pmt.f32vector_elements(converted), [-1.0, 1.0])
        for data in (pmt.to_pmt([1, 2]), pmt.from_long(1), pmt.PMT_NIL):
            with self.assertRaisesRegex(TypeError, "data of a PDU is a uniform vector"):
                pmt.make_pdu({}, data)

    def test_data_with_dtype(self):
        for data in ([1, 2, 3], (1, 2, 3), range(1, 4), np.array([1, 2, 3], dtype=np.int64),
                     b'\x01\x02\x03'):
            pdu = pmt.make_pdu({}, data, dtype=np.complex64)
            self.assertTrue(pmt.is_c32vector(pmt.cdr(pdu)), type(data))
            self.assertEqual(pmt.c32vector_elements(pmt.cdr(pdu)), [1, 2, 3])
        pdu = pmt.make_pdu({}, [], dtype=np.float32)
        self.assertTrue(pmt.is_f32vector(pmt.cdr(pdu)))
        self.assertEqual(pmt.length(pmt.cdr(pdu)), 0)

    def test_data_errors(self):
        # the type of a list of numbers is not left to numpy to pick
        for data in ([1, 2], (1.5,), range(3)):
            with self.assertRaisesRegex(TypeError, "give the dtype"):
                pmt.make_pdu({}, data)
        for data in ('abc', {'a': 1}, 7, None):
            with self.assertRaises(TypeError):
                pmt.make_pdu({}, data, dtype=np.uint8)
        for shape in ((), (2, 2), (1, 2, 3)):
            with self.assertRaisesRegex(ValueError, "one dimension"):
                pmt.make_pdu({}, np.zeros(shape, dtype=np.float32))
        for dtype in (np.bool_, np.float16):
            with self.assertRaisesRegex(TypeError, "no uniform vector type"):
                pmt.make_pdu({}, np.zeros(2, dtype=dtype))

    def test_byte_order_and_layout(self):
        pdu = pmt.make_pdu({}, np.array([1, 2, 300], dtype='>u2'))
        self.assertEqual(pmt.u16vector_elements(pmt.cdr(pdu)), [1, 2, 300])
        pdu = pmt.make_pdu({}, np.arange(6, dtype=np.float32)[::2])
        self.assertEqual(pmt.f32vector_elements(pmt.cdr(pdu)), [0, 2, 4])

    def test_data_is_copied(self):
        array = np.arange(3, dtype=np.uint8)
        pdu = pmt.make_pdu({}, array)
        array[0] = 99
        self.assertEqual(pmt.u8vector_elements(pmt.cdr(pdu)), [0, 1, 2])


class test_split_pdu(unittest.TestCase):

    def test_split(self):
        pdu = pmt.make_pdu({'freq': 915e6, 'seq': 7}, np.arange(4, dtype=np.int16))
        meta, data = pmt.split_pdu(pdu)
        self.assertEqual(meta, {'freq': 915e6, 'seq': 7})
        self.assertIsInstance(data, np.ndarray)
        self.assertEqual(data.dtype, np.dtype(np.int16))
        self.assertEqual(data.tolist(), [0, 1, 2, 3])

    def test_made_by_hand(self):
        pdu = pmt.cons(pmt.to_pmt({'a': [1, 'x']}), pmt.init_c32vector(1, [1 + 2j]))
        meta, data = pmt.split_pdu(pdu)
        self.assertEqual(meta, {'a': [1, 'x']})
        self.assertEqual(data.dtype, np.dtype(np.complex64))
        self.assertEqual(data.tolist(), [1 + 2j])

    def test_no_metadata_is_an_empty_dict(self):
        meta, data = pmt.split_pdu(pmt.cons(pmt.PMT_NIL, pmt.init_u8vector(0, [])))
        self.assertEqual(meta, {})
        self.assertIsInstance(meta, dict)
        self.assertEqual(data.tolist(), [])
        self.assertEqual(data.dtype, np.dtype(np.uint8))

    def test_copy(self):
        pdu = pmt.make_pdu({}, np.arange(3, dtype=np.uint8))
        _, data = pmt.split_pdu(pdu)
        self.assertTrue(data.flags.writeable)
        data[0] = 99
        self.assertEqual(pmt.u8vector_elements(pmt.cdr(pdu)), [0, 1, 2])

    def test_view(self):
        pdu = pmt.make_pdu({}, np.arange(3, dtype=np.uint8))
        _, data = pmt.split_pdu(pdu, copy=False)
        self.assertFalse(data.flags.writeable)
        pmt.u8vector_set(pmt.cdr(pdu), 0, 99)
        self.assertEqual(data.tolist(), [99, 1, 2])

    def test_round_trip(self):
        for dtype, tag in VECTOR_TYPES:
            array = np.array([1, 2, 3], dtype=dtype)
            meta, data = pmt.split_pdu(pmt.make_pdu({'tag': tag}, array))
            self.assertEqual(meta, {'tag': tag})
            self.assertEqual(data.dtype, array.dtype, tag)
            self.assertTrue((data == array).all(), tag)

    def test_not_a_pdu(self):
        not_pdus = (pmt.PMT_NIL, pmt.from_long(1), pmt.to_pmt({'a': 1}), pmt.init_u8vector(1, [1]),
                    pmt.cons(pmt.from_long(1), pmt.init_u8vector(1, [1])),
                    pmt.cons(pmt.to_pmt({'a': 1}), pmt.to_pmt([1])),
                    pmt.cons(pmt.to_pmt({'a': 1}), pmt.PMT_NIL))
        for p in not_pdus:
            self.assertFalse(pmt.is_pdu(p))
            with self.assertRaisesRegex(TypeError, "a PDU is needed"):
                pmt.split_pdu(p)
        for value in (None, {'a': 1}, ({}, b'')):
            with self.assertRaisesRegex(TypeError, "a PDU is needed"):
                pmt.split_pdu(value)


class test_modify_pdu(unittest.TestCase):

    def setUp(self):
        self.pdu = pmt.make_pdu({'freq': 915e6, 'seq': 7}, np.arange(4, dtype=np.uint8))
        self.before = pmt.serialize_str(self.pdu)

    def tearDown(self):
        # none of the functions changes the PDU it is given
        self.assertEqual(pmt.serialize_str(self.pdu), self.before)

    def test_with_meta(self):
        newer = pmt.pdu_with_meta(self.pdu, seq=8, rx_time=1.5)
        self.assertTrue(pmt.is_pdu(newer))
        self.assertEqual(pmt.split_pdu(newer)[0], {'freq': 915e6, 'seq': 8, 'rx_time': 1.5})
        self.assertIs(pmt.cdr(newer), pmt.cdr(self.pdu))
        self.assertEqual(pmt.length(pmt.car(newer)), 3)

    def test_with_meta_from_dicts(self):
        newer = pmt.pdu_with_meta(self.pdu, {'seq': 8, 7: 'seven'})
        self.assertEqual(pmt.split_pdu(newer)[0], {'freq': 915e6, 'seq': 8, 7: 'seven'})
        newer = pmt.pdu_with_meta(self.pdu, pmt.to_pmt({'seq': 9}), freq=1.0)
        self.assertEqual(pmt.split_pdu(newer)[0], {'freq': 1.0, 'seq': 9})
        # keyword arguments win over the dict
        newer = pmt.pdu_with_meta(self.pdu, {'seq': 1}, seq=2)
        self.assertEqual(pmt.split_pdu(newer)[0]['seq'], 2)
        newer = pmt.pdu_with_meta(self.pdu)
        self.assertTrue(pmt.equal(newer, self.pdu))
        for meta in ([1], 'a', pmt.from_long(1)):
            with self.assertRaisesRegex(TypeError, "metadata of a PDU is a dict"):
                pmt.pdu_with_meta(self.pdu, meta)

    def test_with_meta_values(self):
        newer = pmt.pdu_with_meta(self.pdu, taps=[1, 2.5], flag=pmt.PMT_T, none=None)
        meta = pmt.split_pdu(newer)[0]
        self.assertEqual(meta['taps'], [1, 2.5])
        self.assertIs(meta['flag'], True)
        self.assertIsNone(meta['none'])
        self.assertIn('none', meta)

    def test_with_meta_on_no_metadata(self):
        newer = pmt.pdu_with_meta(pmt.make_pdu(None, b'\x01'), seq=1)
        self.assertTrue(pmt.is_pdu(newer))
        self.assertEqual(pmt.split_pdu(newer)[0], {'seq': 1})

    def test_without_meta(self):
        newer = pmt.pdu_without_meta(self.pdu, 'seq')
        self.assertEqual(pmt.split_pdu(newer)[0], {'freq': 915e6})
        self.assertIs(pmt.cdr(newer), pmt.cdr(self.pdu))
        newer = pmt.pdu_without_meta(self.pdu, 'seq', pmt.intern('freq'), 'not there')
        self.assertTrue(pmt.is_pdu(newer))
        self.assertEqual(pmt.split_pdu(newer)[0], {})
        self.assertTrue(pmt.equal(pmt.pdu_without_meta(self.pdu), self.pdu))

    def test_with_data(self):
        newer = pmt.pdu_with_data(self.pdu, np.array([1.5, 2.5], dtype=np.float32))
        self.assertTrue(pmt.is_pdu(newer))
        self.assertIs(pmt.car(newer), pmt.car(self.pdu))
        self.assertEqual(pmt.f32vector_elements(pmt.cdr(newer)), [1.5, 2.5])
        newer = pmt.pdu_with_data(self.pdu, [1, 2], dtype=np.int16)
        self.assertEqual(pmt.s16vector_elements(pmt.cdr(newer)), [1, 2])
        newer = pmt.pdu_with_data(self.pdu, b'\xff')
        self.assertEqual(pmt.u8vector_elements(pmt.cdr(newer)), [255])
        with self.assertRaises(TypeError):
            pmt.pdu_with_data(self.pdu, [1, 2])
        with self.assertRaises(ValueError):
            pmt.pdu_with_data(self.pdu, np.zeros((2, 2), dtype=np.uint8))

    def test_not_a_pdu(self):
        for function in (lambda p: pmt.pdu_with_meta(p, a=1), lambda p: pmt.pdu_without_meta(p, 'a'),
                         lambda p: pmt.pdu_with_data(p, b'')):
            for value in (pmt.from_long(1), pmt.to_pmt({'a': 1}), None):
                with self.assertRaisesRegex(TypeError, "a PDU is needed"):
                    function(value)


class test_pdu_properties(unittest.TestCase):

    def test_parts(self):
        pdu = pmt.make_pdu({'seq': 7}, np.arange(3, dtype=np.uint8))
        self.assertIs(pdu.pdu_meta, pmt.car(pdu))
        self.assertIs(pdu.pdu_data, pmt.cdr(pdu))
        self.assertEqual(pdu.pdu_meta['seq'].value, 7)
        self.assertEqual(pdu.pdu_data.view().tolist(), [0, 1, 2])
        self.assertEqual(len(pdu.pdu_data), 3)

    def test_read_only(self):
        pdu = pmt.make_pdu({'seq': 7}, b'\x01')
        with self.assertRaises(AttributeError):
            pdu.pdu_meta = pmt.PMT_NIL
        with self.assertRaises(AttributeError):
            pdu.pdu_data = pmt.PMT_NIL

    def test_not_a_pdu(self):
        for p in (pmt.PMT_NIL, pmt.from_long(1), pmt.to_pmt({'a': 1}),
                  pmt.cons(pmt.from_long(1), pmt.from_long(2))):
            self.assertFalse(hasattr(p, 'pdu_meta'))
            self.assertFalse(hasattr(p, 'pdu_data'))
            with self.assertRaisesRegex(AttributeError, "is not a PDU"):
                p.pdu_meta

    def test_existing_api_unchanged(self):
        pdu = pmt.to_pair({"key": 42}, np.arange(4, dtype=np.uint8))
        self.assertTrue(pmt.is_pdu(pdu))
        self.assertEqual(pmt.split_pdu(pdu)[0], {'key': 42})
        self.assertEqual(pmt.to_python(pdu)[0], {'key': 42})


if __name__ == '__main__':
    unittest.main()
