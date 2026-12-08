#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" The Python classes of the exceptions thrown by the PMT library """

import pickle
import unittest
from dataclasses import dataclass

import pmt


@dataclass
class Empty:
    pass


class test_pmt_exceptions(unittest.TestCase):

    def test_hierarchy(self):
        self.assertEqual(pmt.error.__bases__, (Exception,))
        self.assertEqual(pmt.exception.__bases__, (pmt.error, RuntimeError))
        self.assertEqual(pmt.wrong_type.__bases__, (pmt.error, ValueError))
        self.assertEqual(pmt.out_of_range.__bases__, (pmt.exception, IndexError))
        self.assertEqual(pmt.notimplemented.__bases__, (pmt.exception, NotImplementedError))
        # as in C++, a wrong_type is not a pmt.exception
        self.assertFalse(issubclass(pmt.wrong_type, pmt.exception))
        self.assertFalse(issubclass(pmt.wrong_type, RuntimeError))
        self.assertTrue(issubclass(pmt.DataclassError, pmt.error))
        self.assertTrue(issubclass(pmt.DataclassError, ValueError))

    def test_names(self):
        for name in ('error', 'exception', 'wrong_type', 'out_of_range', 'notimplemented'):
            cls = getattr(pmt, name)
            self.assertEqual(cls.__name__, name)
            self.assertEqual(cls.__module__, 'pmt')
            self.assertTrue(cls.__doc__)

    def test_wrong_type(self):
        calls = (lambda: pmt.to_long(pmt.intern("a")),
                 lambda: pmt.symbol_to_string(pmt.from_long(1)),
                 lambda: pmt.car(pmt.from_long(1)),
                 lambda: pmt.length(pmt.from_long(1)),
                 lambda: pmt.to_bool(pmt.from_long(1)),
                 lambda: pmt.u8vector_ref(pmt.to_pmt([1]), 0))
        for call in calls:
            with self.assertRaises(pmt.wrong_type) as caught:
                call()
            self.assertIs(type(caught.exception), pmt.wrong_type)
            self.assertIsInstance(caught.exception, ValueError)
            self.assertIn("wrong_type", str(caught.exception))

    def test_out_of_range(self):
        calls = (lambda: pmt.vector_ref(pmt.to_pmt([1]), 5),
                 lambda: pmt.vector_set(pmt.to_pmt([1]), 5, pmt.PMT_T),
                 lambda: pmt.tuple_ref(pmt.to_pmt((1,)), 3),
                 lambda: pmt.u8vector_ref(pmt.init_u8vector(1, [1]), 3),
                 lambda: pmt.f32vector_set(pmt.init_f32vector(1, [1]), 3, 0))
        for call in calls:
            with self.assertRaises(pmt.out_of_range) as caught:
                call()
            self.assertIs(type(caught.exception), pmt.out_of_range)
            self.assertIsInstance(caught.exception, RuntimeError)
            self.assertIsInstance(caught.exception, IndexError)
            self.assertIn("out of range", str(caught.exception))

    def test_exception(self):
        with self.assertRaises(pmt.exception) as caught:
            pmt.deserialize_str(b'\xff\x00')
        self.assertIs(type(caught.exception), pmt.exception)
        self.assertIsInstance(caught.exception, RuntimeError)
        self.assertIn("malformed input stream", str(caught.exception))

    def test_notimplemented(self):
        # the tag of a comment, which the deserializer does not handle
        with self.assertRaises(pmt.notimplemented) as caught:
            pmt.deserialize_str(b'\x3b')
        self.assertIs(type(caught.exception), pmt.notimplemented)
        self.assertIsInstance(caught.exception, RuntimeError)
        self.assertIsInstance(caught.exception, NotImplementedError)

    def test_catch_all(self):
        calls = (lambda: pmt.to_long(pmt.intern("a")),
                 lambda: pmt.vector_ref(pmt.to_pmt([1]), 5),
                 lambda: pmt.deserialize_str(b'\xff\x00'),
                 lambda: pmt.to_pmt({'a': 1}).to_dataclass(Empty))
        for call in calls:
            with self.assertRaises(pmt.error):
                call()
        # errors in how a function is called are not PMT errors
        with self.assertRaises(TypeError) as caught:
            pmt.is_null(None)
        self.assertNotIsInstance(caught.exception, pmt.error)

    def test_as_before(self):
        # what the exceptions could be caught as before these classes existed
        with self.assertRaises(ValueError):
            pmt.to_long(pmt.intern("a"))
        with self.assertRaises(RuntimeError):
            pmt.vector_ref(pmt.to_pmt([1]), 5)
        with self.assertRaises(RuntimeError):
            pmt.deserialize_str(b'\xff\x00')
        try:
            pmt.to_long(pmt.intern("a"))
        except RuntimeError:
            self.fail("a wrong_type is not a RuntimeError")
        except ValueError:
            pass

    def test_raise_and_pickle(self):
        for cls in (pmt.error, pmt.exception, pmt.wrong_type, pmt.out_of_range,
                    pmt.notimplemented):
            with self.assertRaises(cls):
                raise cls("message")
            copy = pickle.loads(pickle.dumps(cls("message")))
            self.assertIs(type(copy), cls)
            self.assertEqual(str(copy), "message")

    def test_pythonic_api_is_unaffected(self):
        with self.assertRaises(IndexError) as caught:
            pmt.to_pmt([1])[5]
        self.assertNotIsInstance(caught.exception, RuntimeError)
        with self.assertRaises(KeyError):
            pmt.to_pmt({'a': 1})['x']
        self.assertEqual(pmt.to_python(pmt.PMT_EOF), (None, None))


if __name__ == '__main__':
    unittest.main()
