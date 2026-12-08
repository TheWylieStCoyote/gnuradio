#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import array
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


class test_dtype(PmtTestCase):

    DTYPES = (('u8', np.uint8), ('s8', np.int8), ('u16', np.uint16), ('s16', np.int16),
              ('u32', np.uint32), ('s32', np.int32), ('u64', np.uint64), ('s64', np.int64),
              ('f32', np.float32), ('f64', np.float64), ('c32', np.complex64),
              ('c64', np.complex128))

    def test_sequences(self):
        for tag, dtype in self.DTYPES:
            for values in ([1, 2, 3], (1, 2, 3), range(1, 4), (x for x in (1, 2, 3)),
                           np.array([1, 2, 3]), np.array([1.0, 2.0, 3.0], dtype=np.float32),
                           array.array('h', [1, 2, 3]), b'\x01\x02\x03',
                           bytearray(b'\x01\x02\x03'), memoryview(b'\x01\x02\x03'),
                           collections.deque([1, 2, 3]), {1: 'a', 2: 'b', 3: 'c'}.keys()):
                p = pmt.to_pmt(values, dtype=dtype)
                self.assertEqual(p.type_name(), tag + 'vector')
                np.testing.assert_array_equal(p.to_numpy(), np.array([1, 2, 3], dtype=dtype))
            self.assertEqual(pmt.to_pmt([], dtype=dtype).type_name(), tag + 'vector')
            self.assertEqual(len(pmt.to_pmt([], dtype=dtype)), 0)

    def test_dtype_spellings(self):
        for dtype in (np.float32, 'float32', 'f4', np.dtype('float32'), '<f4', '>f4'):
            self.assertEqual(pmt.to_pmt([1], dtype=dtype).type_name(), 'f32vector')
        self.assertEqual(pmt.to_pmt([1], dtype=float).type_name(), 'f64vector')
        self.assertEqual(pmt.to_pmt([1], dtype=complex).type_name(), 'c64vector')

    def test_without_dtype_as_it_was(self):
        self.assertTrue(pmt.is_vector(pmt.to_pmt([1, 2])))
        self.assertTrue(pmt.is_vector(pmt.to_pmt([1, 2], dtype=None)))
        self.assertTrue(pmt.is_tuple(pmt.to_pmt((1, 2))))

    def test_uniform_vectors(self):
        u = pmt.init_u8vector(3, [1, 2, 3])
        self.assertIs(pmt.to_pmt(u, dtype=np.uint8), u)
        f = pmt.to_pmt(u, dtype=np.float32)
        self.assertEqual(f.type_name(), 'f32vector')
        self.assertEqual(list(f), [1.0, 2.0, 3.0])
        self.assertEqual(list(u), [1, 2, 3])
        a = np.array([1, 2], dtype=np.int16)
        self.assertEqual(pmt.to_pmt(a, dtype=np.int16).type_name(), 's16vector')

    def test_numbers(self):
        self.assertTrue(pmt.is_uint64(pmt.to_pmt(3, dtype=np.uint64)))
        for dtype in (np.int8, np.uint8, np.int32, np.int64, int):
            p = pmt.to_pmt(3, dtype=dtype)
            self.assertTrue(pmt.is_integer(p), dtype)
            self.assertEqual(pmt.to_long(p), 3)
        for dtype in (np.float32, np.float64, float):
            for value in (3, 3.0, True, np.int16(3), np.float32(3), 3 + 0j):
                p = pmt.to_pmt(value, dtype=dtype)
                self.assertTrue(pmt.is_real(p), (dtype, value))
                self.assertEqual(pmt.to_double(p), float(value.real))
        for dtype in (np.complex64, complex):
            p = pmt.to_pmt(3, dtype=dtype)
            self.assertTrue(pmt.is_complex(p))
            self.assertEqual(pmt.to_complex(p), 3 + 0j)
        self.assertEqual(pmt.to_long(pmt.to_pmt(3.7, dtype=int)), 3)
        self.assertEqual(pmt.to_double(pmt.to_pmt(0.1, dtype=np.float32)), float(np.float32(0.1)))

    def test_converted_as_astype_does(self):
        self.assertEqual(list(pmt.to_pmt([1.5, 300, -1], dtype=np.uint8)), [1, 44, 255])
        self.assertEqual(list(pmt.to_pmt([1 + 2j], dtype=np.float32)), [1.0])
        self.assertEqual(list(pmt.to_pmt([[1, 2], [3, 4]], dtype=np.int8)), [1, 2, 3, 4])

    def test_large_ints_are_exact(self):
        self.assertEqual(list(pmt.to_pmt([2 ** 64 - 1, 0], dtype=np.uint64)), [2 ** 64 - 1, 0])
        self.assertEqual(list(pmt.to_pmt([2 ** 63 - 1, -2 ** 63], dtype=np.int64)),
                         [2 ** 63 - 1, -2 ** 63])
        self.assertEqual(list(pmt.to_pmt([2 ** 53 + 1, -1], dtype=np.int64)), [2 ** 53 + 1, -1])
        with self.assertRaises(OverflowError):
            pmt.to_pmt([2 ** 64, 0], dtype=np.uint64)
        self.assertEqual(list(pmt.to_pmt([2 ** 64, 0], dtype=np.float64)), [2.0 ** 64, 0.0])

    def test_errors(self):
        for dtype in (bool, np.float16, 'U3', object, 'datetime64[s]'):
            with self.assertRaises(ValueError, msg=dtype):
                pmt.to_pmt([1], dtype=dtype)
        with self.assertRaises(TypeError):
            pmt.to_pmt([1], dtype='no such dtype')
        for value in ('12', {'a': 1}, None, object(), pmt.from_long(1), pmt.to_pmt([1, 2]),
                      [1, 'a'], ['1', '2'], [1, None], [pmt.from_long(1)]):
            with self.assertRaises(TypeError, msg=value):
                pmt.to_pmt(value, dtype=np.int8)
        with self.assertRaises(ValueError):
            pmt.to_pmt([[1, 2], [3]], dtype=np.int8)


class test_strict(PmtTestCase):

    def assertLossy(self, *args, **kwargs):
        with self.assertRaises(pmt.LossyConversionError):
            pmt.to_pmt(*args, strict=True, **kwargs)
        # without, it is converted
        self.assertIsInstance(pmt.to_pmt(*args, **kwargs), pmt.pmt_base)
        self.assertIsInstance(pmt.to_pmt(*args, strict=False, **kwargs), pmt.pmt_base)

    def test_error_class(self):
        self.assertTrue(issubclass(pmt.LossyConversionError, ValueError))
        self.assertTrue(issubclass(pmt.LossyConversionError, pmt.error))

    def test_lossy(self):
        self.assertLossy({})
        self.assertLossy(collections.OrderedDict())
        self.assertLossy({'a': [1, {}]})
        self.assertLossy(({},))
        self.assertLossy(np.zeros((2, 2), dtype=np.float32))
        self.assertLossy(np.array(1.0))
        self.assertLossy({'x': np.zeros((1, 3), dtype=np.int16)})
        self.assertLossy({1, 2})
        self.assertLossy([frozenset([1])])
        self.assertLossy({'a': 1, pmt.intern('a'): 2})

    def test_not_lossy(self):
        for value in (None, True, 'a', 5, 2 ** 64 - 1, 2.5, 1j, (1, 'a'), [1, [2]], {'a': {'b': 1}},
                      np.arange(3, dtype=np.int16), np.zeros(0, dtype=np.float32), np.float32(1.5),
                      b'ab', b'', range(3), [], (), collections.deque([1]), pmt.PMT_NIL,
                      {'a': pmt.make_dict()}, {1: 'a', 'b': 2, (1, 2): 3}):
            self.assertPmtEqual(pmt.to_pmt(value, strict=True), pmt.to_pmt(value))

    def test_with_dtype(self):
        self.assertLossy([1.5], dtype=np.uint8)
        self.assertLossy([300], dtype=np.uint8)
        self.assertLossy([-1], dtype=np.uint64)
        self.assertLossy([1 + 2j], dtype=np.float32)
        self.assertLossy([float('nan')], dtype=np.int32)
        self.assertLossy([float('inf')], dtype=np.int32)
        self.assertLossy([[1, 2], [3, 4]], dtype=np.int8)
        self.assertLossy({1, 2}, dtype=np.int8)
        self.assertLossy(3.7, dtype=int)
        self.assertLossy(-1, dtype=np.uint64)
        self.assertLossy(1j, dtype=float)
        self.assertLossy(pmt.init_f32vector(2, [1.5, 2]), dtype=np.uint8)
        self.assertLossy(np.array([70000]), dtype=np.int16)
        with self.assertRaises(pmt.LossyConversionError):
            pmt.to_pmt([2 ** 64 - 1, 0], dtype=np.int64, strict=True)
        with self.assertRaises(pmt.LossyConversionError):
            pmt.to_pmt([2.0 ** 60, 1.5], dtype=np.int64, strict=True)

    def test_with_dtype_not_lossy(self):
        for value, dtype in (([0.1], np.float32), ([1 + 0j, 2], np.int16), ([255, 0], np.uint8),
                             ([-128, 127], np.int8), ([2 ** 64 - 1, 0], np.uint64),
                             ([2.0 ** 60], np.int64), ([float('nan')], np.float32),
                             ([True, False], np.int8), ([1, 2.5, 3j], np.complex64),
                             ([], np.uint8), (3, np.uint64), (3.0, np.int8), (1, complex)):
            self.assertPmtEqual(pmt.to_pmt(value, dtype=dtype, strict=True),
                                pmt.to_pmt(value, dtype=dtype))

    def test_does_not_outlast_the_call(self):
        with self.assertRaises(pmt.LossyConversionError):
            pmt.to_pmt([{}], strict=True)
        self.assertTrue(pmt.is_null(pmt.to_pmt({})))
        pmt.to_pmt([1], strict=True)
        self.assertTrue(pmt.is_null(pmt.to_pmt({})))
        self.assertTrue(pmt.is_null(pmt.dict_ref(pmt.to_pmt({'a': {}}), 'a', 0)))

    def test_in_pmt_methods(self):
        class Empty:
            def __pmt__(self):
                return {}

        class Explicit:
            def __pmt__(self):
                return pmt.to_pmt({}, strict=False)

        class Inherits:
            def __pmt__(self):
                return pmt.to_pmt({})

        self.assertLossy([Empty()])
        self.assertLossy([Inherits()])
        self.assertTrue(pmt.is_null(pmt.to_pmt(Explicit(), strict=True)))
        # after a method that was not strict, the conversion still is
        with self.assertRaises(pmt.LossyConversionError):
            pmt.to_pmt([Explicit(), {}], strict=True)

    def test_per_thread(self):
        seen = []

        class Slow:
            def __pmt__(self):
                ready.set()
                proceed.wait(5)
                return 1

        def other():
            ready.wait(5)
            seen.append(pmt.is_null(pmt.to_pmt({})))
            proceed.set()
        ready, proceed = threading.Event(), threading.Event()
        thread = threading.Thread(target=other)
        thread.start()
        pmt.to_pmt(Slow(), strict=True)
        thread.join()
        self.assertEqual(seen, [True])


if __name__ == '__main__':
    unittest.main()
