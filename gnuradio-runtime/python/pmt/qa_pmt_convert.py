#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import collections
import datetime
import decimal
import enum
import threading
import unittest

import numpy as np
import pmt
from pmt import pmt_to_python


class Tune:
    def __init__(self, freq, gain=10):
        self.freq, self.gain = freq, gain

    def __pmt__(self):
        return {'freq': self.freq, 'gain': self.gain}


class Marker:
    def __pmt__(self):
        return pmt.intern('marker')


class Color(enum.Enum):
    RED = 1
    GREEN = 2

    def __pmt__(self):
        return self.name.lower()


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class NamedLevel(enum.IntEnum):
    LOW = 1
    HIGH = 2

    def __pmt__(self):
        return self.name


class Settings(dict):
    def __pmt__(self):
        return sorted(self)


class Plain:
    pass


class PmtTestCase(unittest.TestCase):

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))


class test_pmt_method(PmtTestCase):

    def test_returns_python_value(self):
        self.assertPmtEqual(pmt.to_pmt(Tune(915e6)), pmt.to_pmt({'freq': 915e6, 'gain': 10}))

    def test_returns_pmt(self):
        self.assertIs(pmt.to_pmt(Marker()), pmt.intern('marker'))

    def test_nested(self):
        p = pmt.to_pmt({'tune': Tune(1.0, 2), 'all': [Marker(), (Color.RED, Tune(3.0))]})
        self.assertEqual(pmt.to_python(p), {
            'tune': {'freq': 1.0, 'gain': 2},
            'all': ['marker', ('red', {'freq': 3.0, 'gain': 10})]})

    def test_returns_object_with_method(self):
        class Outer:
            def __pmt__(self):
                return [Tune(1.0), Color.GREEN]
        self.assertEqual(pmt.to_python(pmt.to_pmt(Outer())), [{'freq': 1.0, 'gain': 10}, 'green'])

    def test_subclasses_of_converted_types(self):
        # without the method, as it was
        self.assertTrue(pmt.is_integer(pmt.to_pmt(Level.HIGH)))
        self.assertEqual(pmt.to_long(pmt.to_pmt(Level.HIGH)), 2)
        # with it, the method decides
        self.assertPmtEqual(pmt.to_pmt(NamedLevel.HIGH), pmt.intern('HIGH'))
        self.assertEqual(pmt.to_python(pmt.to_pmt(Settings(b=1, a=2))), ['a', 'b'])
        self.assertPmtEqual(pmt.to_pmt(collections.OrderedDict(a=1)), pmt.to_pmt({'a': 1}))

    def test_inherited(self):
        class Retune(Tune):
            pass
        self.assertEqual(pmt.to_python(pmt.to_pmt(Retune(2.0))), {'freq': 2.0, 'gain': 10})

    def test_the_class_is_not_an_instance(self):
        with self.assertRaises(ValueError):
            pmt.to_pmt(Tune)

    def test_errors(self):
        class Itself:
            def __pmt__(self):
                return self

        class Loop:
            def __pmt__(self):
                return [self]

        class Unconvertible:
            def __pmt__(self):
                return Plain()

        class Failing:
            def __pmt__(self):
                raise KeyError('missing')

        with self.assertRaisesRegex(ValueError, r'Itself.__pmt__\(\) gives the object itself'):
            pmt.to_pmt(Itself())
        with self.assertRaises(ValueError):
            pmt.to_pmt(Loop())
        with self.assertRaises(ValueError):
            pmt.to_pmt(Unconvertible())
        with self.assertRaises(KeyError):
            pmt.to_pmt(Failing())
        # nothing is left behind by a conversion that failed
        obj = Tune(1.0)
        obj.freq = Plain()
        with self.assertRaises(ValueError):
            pmt.to_pmt(obj)
        obj.freq = 2.0
        self.assertEqual(pmt.to_python(pmt.to_pmt(obj)), {'freq': 2.0, 'gain': 10})
        # the same object may occur more than once
        self.assertEqual(pmt.length(pmt.to_pmt([obj, obj, [obj]])), 3)

    def test_without_method_as_it_was(self):
        with self.assertRaises(ValueError):
            pmt.to_pmt(Plain())
        with self.assertRaises(ValueError):
            pmt.to_pmt(Color)
        with self.assertRaises(ValueError):
            pmt.to_pmt(datetime.date(2026, 5, 17))

    def test_used_wherever_python_values_are_taken(self):
        d = pmt.dict_add(pmt.make_dict(), 'tune', Tune(1.0))
        self.assertEqual(pmt.to_python(d), {'tune': {'freq': 1.0, 'gain': 10}})
        self.assertEqual(pmt.to_python(pmt.make_dict(color=Color.RED)), {'color': 'red'})
        self.assertEqual(pmt.to_python(pmt.make_tuple(Color.RED, 1)), ('red', 1))
        self.assertEqual(pmt.to_python(pmt.make_pdu({'tune': Tune(1.0)}, b'').pdu_meta),
                         {'tune': {'freq': 1.0, 'gain': 10}})
        v = pmt.make_vector(1, 0)
        v[0] = Marker()
        self.assertIs(v[0], pmt.intern('marker'))

    def test_threads(self):
        results = []

        def convert():
            for _ in range(200):
                results.append(pmt.to_python(pmt.to_pmt([Tune(1.0), Color.RED])))
        threads = [threading.Thread(target=convert) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 800)
        self.assertTrue(all(r == [{'freq': 1.0, 'gain': 10}, 'red'] for r in results))


class test_register_converter(PmtTestCase):

    def tearDown(self):
        pmt_to_python._converters.clear()

    def test_register(self):
        pmt.register_converter(datetime.date, lambda d: d.isoformat())
        self.assertPmtEqual(pmt.to_pmt(datetime.date(2026, 5, 17)), pmt.intern('2026-05-17'))
        # a datetime is a date
        self.assertPmtEqual(pmt.to_pmt(datetime.datetime(2026, 5, 17, 12)),
                            pmt.intern('2026-05-17T12:00:00'))
        pmt.unregister_converter(datetime.date)
        with self.assertRaises(ValueError):
            pmt.to_pmt(datetime.date(2026, 5, 17))
        with self.assertRaises(KeyError):
            pmt.unregister_converter(datetime.date)

    def test_decorator(self):
        @pmt.register_converter(decimal.Decimal)
        def decimal_to_pmt(d):
            return float(d)
        self.assertEqual(decimal_to_pmt(decimal.Decimal('1.5')), 1.5)
        self.assertTrue(pmt.is_real(pmt.to_pmt(decimal.Decimal('1.5'))))
        self.assertEqual(pmt.to_python(pmt.to_pmt({'d': [decimal.Decimal('2.5')]})), {'d': [2.5]})

    def test_most_specific_class(self):
        pmt.register_converter(datetime.date, lambda d: 'date')
        pmt.register_converter(datetime.datetime, lambda d: 'datetime')
        self.assertPmtEqual(pmt.to_pmt(datetime.datetime(2026, 5, 17)), pmt.intern('datetime'))
        self.assertPmtEqual(pmt.to_pmt(datetime.date(2026, 5, 17)), pmt.intern('date'))

    def test_enums(self):
        pmt.register_converter(enum.Enum, lambda member: member.name)

        class Mode(enum.Enum):
            RX = 'receive'
        self.assertPmtEqual(pmt.to_pmt(Mode.RX), pmt.intern('RX'))
        # also for those that are converted as numbers without
        self.assertPmtEqual(pmt.to_pmt(Level.LOW), pmt.intern('LOW'))
        # the method of the class comes first
        self.assertPmtEqual(pmt.to_pmt(Color.RED), pmt.intern('red'))

    def test_subclass_of_converted_type(self):
        class Celsius(float):
            pass
        pmt.register_converter(Celsius, lambda c: {'celsius': float(c)})
        self.assertEqual(pmt.to_python(pmt.to_pmt(Celsius(21.5))), {'celsius': 21.5})
        self.assertTrue(pmt.is_real(pmt.to_pmt(21.5)))

    def test_can_not_be_registered(self):
        for cls in (int, str, dict, list, tuple, float, bool, type(None), np.ndarray, bytes,
                    object, pmt.pmt_base):
            with self.assertRaises(ValueError, msg=cls):
                pmt.register_converter(cls, lambda x: None)
        with self.assertRaises(TypeError):
            pmt.register_converter('datetime', lambda x: None)
        with self.assertRaises(TypeError):
            pmt.register_converter(datetime.date, 'isoformat')
        self.assertEqual(pmt_to_python._converters, {})

    def test_returns_itself(self):
        pmt.register_converter(Plain, lambda x: x)
        with self.assertRaisesRegex(ValueError, 'the converter of Plain gives the object itself'):
            pmt.to_pmt(Plain())


if __name__ == '__main__':
    unittest.main()
