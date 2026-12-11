#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

""" Tests for the mapping between dataclasses and dict PMTs """

import collections
import unittest
from ctypes import sizeof, c_long
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

try:
    from typing import TypedDict
except ImportError:  # Python 3.7
    from typing_extensions import TypedDict
try:
    from typing import NotRequired, Required
except ImportError:  # before Python 3.11
    NotRequired = Required = None

import numpy as np
import numpy.typing as npt
import pmt

# pmt.from_long() takes a C long, which is 32 bits wide on some platforms
LONG_MAX = (1 << (8 * sizeof(c_long) - 1)) - 1
LONG_MIN = -LONG_MAX - 1


@dataclass
class Tuning:
    freq: float
    gain: float = 10.0
    antenna: Optional[str] = None


@dataclass
class Config:
    name: str
    channels: int
    enabled: bool
    tuning: Tuning
    taps: np.ndarray
    gains: List[float] = field(default_factory=list)
    labels: Dict[str, int] = field(default_factory=dict)
    span: Tuple[int, int] = (0, 0)
    backup: Optional[Tuning] = None
    history: List[Tuning] = field(default_factory=list)


@dataclass
class Scalars:
    b: bool
    i: int
    f: float
    c: complex
    s: str
    raw: bytes


@dataclass
class NumpyScalars:
    i8: np.int8
    u64: np.uint64
    f32: np.float32
    c64: np.complex64


def make_config():
    return Config(name="rx", channels=2, enabled=True,
                  tuning=Tuning(freq=1e9, antenna="TX/RX"),
                  taps=np.array([1, 2, 3], dtype=np.complex64),
                  gains=[1.5, 2.5], labels={'a': 1, 'b': 2}, span=(3, 4),
                  backup=Tuning(freq=2e9, gain=0.0),
                  history=[Tuning(freq=1.0), Tuning(freq=2.0, gain=1.0)])


def assert_config_equal(test, a, b):
    test.assertEqual(type(a), type(b))
    test.assertEqual((a.name, a.channels, a.enabled, a.tuning, a.gains, a.labels,
                      a.span, a.backup, a.history),
                     (b.name, b.channels, b.enabled, b.tuning, b.gains, b.labels,
                      b.span, b.backup, b.history))
    test.assertEqual(a.taps.dtype, b.taps.dtype)
    test.assertEqual(a.taps.tolist(), b.taps.tolist())


class test_from_dataclass(unittest.TestCase):

    def test_structure(self):
        p = pmt.from_dataclass(make_config())
        self.assertTrue(pmt.is_dict(p))
        # one item per field, in the order of the fields
        self.assertEqual([pmt.symbol_to_string(k) for k in p.keys()],
                         ['name', 'channels', 'enabled', 'tuning', 'taps', 'gains',
                          'labels', 'span', 'backup', 'history'])
        self.assertEqual(p['name'].type_name(), 'symbol')
        self.assertEqual(p['channels'].type_name(), 'integer')
        self.assertEqual(p['enabled'].type_name(), 'bool')
        self.assertEqual(p['tuning'].type_name(), 'dict')
        self.assertEqual(p['taps'].type_name(), 'c32vector')
        self.assertEqual(p['gains'].type_name(), 'vector')
        self.assertEqual(p['labels'].type_name(), 'dict')
        self.assertEqual(p['span'].type_name(), 'tuple')
        self.assertEqual(p['backup'].type_name(), 'dict')
        self.assertEqual(p['history'].type_name(), 'vector')
        self.assertEqual(p['tuning']['freq'].type_name(), 'real')
        self.assertEqual(p['tuning']['antenna'].type_name(), 'symbol')
        self.assertEqual(p['backup']['antenna'].type_name(), 'null')
        self.assertEqual(p['history'][1]['gain'].to_python(), 1.0)
        self.assertEqual(p['labels'].to_python(), {'a': 1, 'b': 2})

    def test_field_type_decides(self):
        # an int in a float field becomes a real PMT, so it reads back
        p = pmt.from_dataclass(Tuning(freq=100))
        self.assertTrue(pmt.is_real(p['freq']))
        self.assertEqual(p.to_dataclass(Tuning), Tuning(freq=100.0))
        self.assertIsInstance(p.to_dataclass(Tuning).freq, float)
        p = pmt.from_dataclass(Scalars(b=False, i=1, f=2, c=3, s="s", raw=b"\x00\xff"))
        self.assertEqual([v.type_name() for v in p.values()],
                         ['bool', 'integer', 'real', 'complex', 'symbol', 'u8vector'])

    def test_large_integers(self):
        @dataclass
        class Big:
            n: int
        for value in (LONG_MIN, LONG_MAX):
            p = pmt.from_dataclass(Big(value))
            self.assertTrue(pmt.is_integer(p['n']))
            self.assertEqual(p.to_dataclass(Big), Big(value))
        p = pmt.from_dataclass(Big(LONG_MAX + 1))
        self.assertTrue(pmt.is_uint64(p['n']))
        self.assertEqual(p.to_dataclass(Big), Big(LONG_MAX + 1))
        with self.assertRaisesRegex(pmt.DataclassError, r"^Big\.n: integer -\d+ is out of range"):
            pmt.from_dataclass(Big(LONG_MIN - 1))
        p = pmt.from_dataclass(Big((1 << 64) - 1))
        self.assertTrue(pmt.is_uint64(p['n']))
        self.assertEqual(p.to_dataclass(Big), Big((1 << 64) - 1))
        with self.assertRaisesRegex(pmt.DataclassError, r"^Big\.n: integer .* out of range"):
            pmt.from_dataclass(Big(1 << 64))

    def test_wrong_values(self):
        cases = [
            (Tuning(freq="fast"), r"^Tuning\.freq: expected float, got str$"),
            (Tuning(freq=True), r"^Tuning\.freq: expected float, got bool$"),
            (Tuning(freq=1.0, antenna=7), r"^Tuning\.antenna: expected str, got int$"),
            (Scalars(b=1, i=1, f=1.0, c=1j, s="s", raw=b""),
             r"^Scalars\.b: expected bool, got int$"),
            (Scalars(b=True, i=1.5, f=1.0, c=1j, s="s", raw=b""),
             r"^Scalars\.i: expected int, got float$"),
            (Scalars(b=True, i=True, f=1.0, c=1j, s="s", raw=b""),
             r"^Scalars\.i: expected int, got bool$"),
            (Scalars(b=True, i=1, f=1.0, c=1j, s=b"s", raw=b""),
             r"^Scalars\.s: expected str, got bytes$"),
            (Scalars(b=True, i=1, f=1.0, c=1j, s="s", raw="text"),
             r"^Scalars\.raw: expected bytes, got str$"),
        ]
        for obj, message in cases:
            with self.assertRaisesRegex(pmt.DataclassError, message):
                pmt.from_dataclass(obj)
        config = make_config()
        config.history[1].gain = "loud"
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Config\.history\[1\]\.gain: expected float, got str$") as cm:
            pmt.from_dataclass(config)
        self.assertEqual(cm.exception.path, "Config.history[1].gain")
        self.assertEqual(cm.exception.problem, "expected float, got str")
        self.assertIsInstance(cm.exception, ValueError)
        config = make_config()
        config.labels['c'] = 1.5
        with self.assertRaisesRegex(pmt.DataclassError, r"^Config\.labels\['c'\]: expected int"):
            pmt.from_dataclass(config)
        config = make_config()
        config.span = (1, 2, 3)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Config\.span: expected a tuple of 2 items, got 3$"):
            pmt.from_dataclass(config)
        config = make_config()
        config.taps = [1, 2, 3]
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Config\.taps: expected a numpy array, got list$"):
            pmt.from_dataclass(config)
        config = make_config()
        config.taps = np.array([True, False])
        with self.assertRaisesRegex(pmt.DataclassError, r"^Config\.taps: .*bool"):
            pmt.from_dataclass(config)
        config = make_config()
        config.tuning = {'freq': 1.0}
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Config\.tuning: expected Tuning, got dict$"):
            pmt.from_dataclass(config)

    def test_not_a_dataclass_instance(self):
        for obj in (Tuning, {'freq': 1.0}, 1, None, pmt.PMT_NIL):
            with self.assertRaises(TypeError):
                pmt.from_dataclass(obj)

    def test_unsupported_field_type(self):
        @dataclass
        class Odd:
            s: set
        with self.assertRaisesRegex(TypeError, r"Odd\.s: fields of type set are not supported"):
            pmt.from_dataclass(Odd({1}))
        with self.assertRaisesRegex(TypeError, r"Odd\.s: fields of type set are not supported"):
            pmt.to_pmt({'s': 1}).to_dataclass(Odd)


class test_to_dataclass(unittest.TestCase):

    def test_roundtrip(self):
        config = make_config()
        p = pmt.from_dataclass(config)
        back = p.to_dataclass(Config)
        assert_config_equal(self, back, config)
        self.assertIsInstance(back.tuning, Tuning)
        self.assertIsInstance(back.history[0], Tuning)
        self.assertIsInstance(back.span, tuple)
        self.assertTrue(back.taps.flags.writeable)
        # also over the wire
        assert_config_equal(self, pmt.from_bytes(p.to_bytes()).to_dataclass(Config), config)

    def test_scalars(self):
        obj = Scalars(b=True, i=-7, f=2.5, c=1 - 2j, s="text", raw=b"\x00\x01\xff")
        back = pmt.from_dataclass(obj).to_dataclass(Scalars)
        self.assertEqual(back, obj)
        self.assertEqual([type(getattr(back, n)) for n in ('b', 'i', 'f', 'c', 's', 'raw')],
                         [bool, int, float, complex, str, bytes])

    def test_numpy_scalars(self):
        obj = NumpyScalars(i8=np.int8(-3), u64=np.uint64((1 << 64) - 1),
                           f32=np.float32(1.5), c64=np.complex64(1 + 2j))
        p = pmt.from_dataclass(obj)
        self.assertEqual([v.type_name() for v in p.values()],
                         ['integer', 'uint64', 'real', 'complex'])
        back = p.to_dataclass(NumpyScalars)
        self.assertEqual(back, obj)
        self.assertEqual([type(getattr(back, n)) for n in ('i8', 'u64', 'f32', 'c64')],
                         [np.int8, np.uint64, np.float32, np.complex64])
        p = pmt.to_pmt({'i8': 200, 'u64': 1, 'f32': 1.0, 'c64': 1j})
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^NumpyScalars\.i8: 200 is out of range for int8$"):
            p.to_dataclass(NumpyScalars)

    def test_defaults(self):
        p = pmt.to_pmt({'freq': 1.0})
        self.assertEqual(p.to_dataclass(Tuning), Tuning(freq=1.0, gain=10.0, antenna=None))
        p = pmt.to_pmt({'name': 'n', 'channels': 1, 'enabled': False,
                        'tuning': {'freq': 1.0}, 'taps': np.zeros(1, dtype=np.float32)})
        config = p.to_dataclass(Config)
        self.assertEqual((config.gains, config.labels, config.span, config.backup, config.history),
                         ([], {}, (0, 0), None, []))

    def test_optional(self):
        p = pmt.to_pmt({'freq': 1.0, 'antenna': None})
        self.assertIsNone(p.to_dataclass(Tuning).antenna)
        p = pmt.to_pmt({'freq': 1.0, 'antenna': 'A'})
        self.assertEqual(p.to_dataclass(Tuning).antenna, 'A')
        p = pmt.to_pmt({'freq': None})
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Tuning\.freq: expected a real PMT for float, got PMT null$"):
            p.to_dataclass(Tuning)

    def test_missing_keys(self):
        p = pmt.to_pmt({'gain': 1.0})
        with self.assertRaisesRegex(pmt.DataclassError, r"^Tuning: missing key 'freq'$") as cm:
            p.to_dataclass(Tuning)
        self.assertEqual(cm.exception.path, "Tuning")
        with self.assertRaisesRegex(pmt.DataclassError, r"^Tuning: missing key 'freq'$"):
            pmt.PMT_NIL.to_dataclass(Tuning)
        p = pmt.to_pmt({'name': 'n', 'tuning': {'gain': 1.0}})
        with self.assertRaisesRegex(
                pmt.DataclassError,
                r"^Config: missing keys 'channels', 'enabled', 'taps'$"):
            p.to_dataclass(Config)
        p = pmt.from_dataclass(make_config())
        broken = pmt.dict_add(p, pmt.intern('backup'), pmt.to_pmt({'gain': 1.0}))
        with self.assertRaisesRegex(pmt.DataclassError, r"^Config\.backup: missing key 'freq'$"):
            broken.to_dataclass(Config)

    def test_unexpected_keys(self):
        p = pmt.to_pmt({'freq': 1.0, 'gian': 2.0})
        with self.assertRaisesRegex(
                pmt.DataclassError,
                r"^Tuning: unexpected key 'gian'; Tuning has the fields 'freq', 'gain', 'antenna'$"):
            p.to_dataclass(Tuning)
        p = pmt.to_pmt({'freq': 1.0, 'x': 1, 'y': 2})
        with self.assertRaisesRegex(pmt.DataclassError, r"^Tuning: unexpected keys 'x', 'y';"):
            p.to_dataclass(Tuning)
        p = pmt.dict_add(pmt.to_pmt({'freq': 1.0}), pmt.from_long(1), pmt.PMT_T)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Tuning: key 1 is a PMT integer, expected a symbol PMT$"):
            p.to_dataclass(Tuning)
        p = pmt.from_dataclass(make_config())
        history = pmt.to_pmt([{'freq': 1.0}, {'freq': 2.0, 'extra': 1}])
        broken = pmt.dict_add(p, pmt.intern('history'), history)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Config\.history\[1\]: unexpected key 'extra';"):
            broken.to_dataclass(Config)

    def test_strict_types(self):
        cases = [
            # an integer PMT is not accepted for a float field
            ({'freq': 1}, r"^Tuning\.freq: expected a real PMT for float, got PMT integer$"),
            ({'freq': 'x'}, r"^Tuning\.freq: expected a real PMT for float, got PMT symbol$"),
            ({'freq': 1.0, 'gain': 1j}, r"^Tuning\.gain: expected a real PMT for float, "
                                        r"got PMT complex$"),
            ({'freq': 1.0, 'antenna': 1}, r"^Tuning\.antenna: expected a symbol PMT for str, "
                                          r"got PMT integer$"),
        ]
        for value, message in cases:
            with self.assertRaisesRegex(pmt.DataclassError, message):
                pmt.to_pmt(value).to_dataclass(Tuning)
        good = {'b': True, 'i': 1, 'f': 1.0, 'c': 1j, 's': 's',
                'raw': np.zeros(2, dtype=np.uint8)}
        self.assertEqual(pmt.to_pmt(good).to_dataclass(Scalars).raw, b"\x00\x00")
        cases = [
            ('b', 1, r"^Scalars\.b: expected a bool PMT, got PMT integer$"),
            ('i', 1.0, r"^Scalars\.i: expected an integer PMT for int, got PMT real$"),
            ('i', True, r"^Scalars\.i: expected an integer PMT for int, got PMT bool$"),
            ('f', 1, r"^Scalars\.f: expected a real PMT for float, got PMT integer$"),
            ('c', 1.0, r"^Scalars\.c: expected a complex PMT for complex, got PMT real$"),
            ('s', 1, r"^Scalars\.s: expected a symbol PMT for str, got PMT integer$"),
            ('raw', 's', r"^Scalars\.raw: expected a u8vector PMT for bytes, got PMT symbol$"),
            ('raw', np.zeros(2, dtype=np.uint16),
             r"^Scalars\.raw: expected a u8vector PMT for bytes, got PMT u16vector$"),
        ]
        for name, value, message in cases:
            with self.assertRaisesRegex(pmt.DataclassError, message):
                pmt.to_pmt(dict(good, **{name: value})).to_dataclass(Scalars)

    def test_strict_containers(self):
        p = pmt.from_dataclass(make_config())

        def broken(name, value):
            return pmt.dict_add(p, pmt.intern(name), pmt.to_pmt(value))

        cases = [
            ('gains', [1.5, 2], r"^Config\.gains\[1\]: expected a real PMT for float, "
                                r"got PMT integer$"),
            ('gains', (1.5, 2.5), r"^Config\.gains: expected a vector PMT for list, got PMT tuple$"),
            ('gains', np.zeros(2), r"^Config\.gains: expected a vector PMT for list, "
                                   r"got PMT f64vector$"),
            ('labels', {'a': 1.5}, r"^Config\.labels\['a'\]: expected an integer PMT for int, "
                                   r"got PMT real$"),
            ('labels', {1: 1}, r"^Config\.labels\[1\] \(key\): expected a symbol PMT for str, "
                               r"got PMT integer$"),
            ('labels', [1], r"^Config\.labels: expected a dict PMT, got PMT vector$"),
            ('span', (1, 2, 3), r"^Config\.span: expected a tuple of 2 items, got 3$"),
            ('span', (1, 2.0), r"^Config\.span\[1\]: expected an integer PMT for int, got PMT real$"),
            ('span', [1, 2], r"^Config\.span: expected a tuple PMT, got PMT vector$"),
            ('taps', [1, 2], r"^Config\.taps: expected a uniform vector PMT for a numpy array, "
                             r"got PMT vector$"),
            ('tuning', 1, r"^Config\.tuning: expected a dict PMT for Tuning, got PMT integer$"),
            ('tuning', {'freq': 1}, r"^Config\.tuning\.freq: expected a real PMT for float, "
                                    r"got PMT integer$"),
            ('history', [{'freq': 1.0}, {'freq': 'x'}],
             r"^Config\.history\[1\]\.freq: expected a real PMT for float, got PMT symbol$"),
        ]
        for name, value, message in cases:
            with self.assertRaisesRegex(pmt.DataclassError, message):
                broken(name, value).to_dataclass(Config)

    def test_typed_arrays(self):
        @dataclass
        class Samples:
            data: npt.NDArray[np.float32]
        obj = Samples(np.array([1, 2], dtype=np.float32))
        back = pmt.from_dataclass(obj).to_dataclass(Samples)
        self.assertEqual(back.data.dtype, np.float32)
        self.assertEqual(back.data.tolist(), [1, 2])
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Samples\.data: expected a numpy array of dtype float32, "
                                    r"got dtype float64$"):
            pmt.from_dataclass(Samples(np.zeros(2)))
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Samples\.data: expected a uniform vector PMT of dtype "
                                    r"float32, got PMT f64vector$"):
            pmt.to_pmt({'data': np.zeros(2)}).to_dataclass(Samples)

    def test_all_array_dtypes(self):
        @dataclass
        class Samples:
            data: np.ndarray
        for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
                      np.uint64, np.int64, np.float32, np.float64, np.complex64, np.complex128):
            a = np.array([1, 2, 3], dtype=dtype)
            back = pmt.from_dataclass(Samples(a)).to_dataclass(Samples)
            self.assertEqual(back.data.dtype, np.dtype(dtype))
            self.assertEqual(back.data.tolist(), [1, 2, 3])

    def test_union_any_and_pmt_fields(self):
        @dataclass
        class Mixed:
            number: Union[int, float]
            anything: Any
            raw: pmt.pmt_base
            pair: Tuple[int, ...] = ()
        obj = Mixed(number=1.5, anything={'k': [1, 'x']}, raw=pmt.cons(pmt.PMT_T, pmt.PMT_F),
                    pair=(1, 2, 3))
        p = pmt.from_dataclass(obj)
        self.assertTrue(pmt.is_real(p['number']))
        self.assertIs(p['raw'], obj.raw)
        back = p.to_dataclass(Mixed)
        self.assertEqual((back.number, back.anything, back.pair), (1.5, {'k': [1, 'x']}, (1, 2, 3)))
        self.assertIs(back.raw, obj.raw)
        p = pmt.from_dataclass(Mixed(number=2, anything=None, raw=pmt.PMT_NIL))
        self.assertTrue(pmt.is_integer(p['number']))
        self.assertEqual(p.to_dataclass(Mixed).number, 2)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Mixed\.number: expected a PMT for int \| float, "
                                    r"got PMT symbol$"):
            pmt.dict_add(p, pmt.intern('number'), pmt.intern('x')).to_dataclass(Mixed)

    def test_modern_annotations(self):
        # a module of its own, as the annotations are resolved in the
        # module that defines the dataclass
        import sys
        import types
        module = types.ModuleType('qa_pmt_dataclass_modern')
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__)
        namespace = module.__dict__
        namespace['dataclass'] = dataclass
        exec('''
from __future__ import annotations

@dataclass
class Inner:
    x: float

@dataclass
class Modern:
    inner: Inner
    items: list[int]
    table: dict[str, float]
    maybe: Inner | None = None
''', namespace)
        Modern, Inner = namespace['Modern'], namespace['Inner']
        obj = Modern(inner=Inner(1.0), items=[1, 2], table={'a': 1.0}, maybe=Inner(2.0))
        self.assertEqual(pmt.from_dataclass(obj).to_dataclass(Modern), obj)
        obj = Modern(inner=Inner(1.0), items=[], table={})
        self.assertEqual(pmt.from_dataclass(obj).to_dataclass(Modern), obj)

    def test_init_false_fields(self):
        @dataclass
        class Derived:
            a: int
            double: int = field(init=False)

            def __post_init__(self):
                self.double = 2 * self.a
        p = pmt.from_dataclass(Derived(2))
        self.assertEqual(p.to_python(), {'a': 2})
        self.assertEqual(p.to_dataclass(Derived).double, 4)

    def test_arguments(self):
        p = pmt.to_pmt({'freq': 1.0})
        with self.assertRaises(TypeError):
            p.to_dataclass(dict)
        with self.assertRaises(TypeError):
            p.to_dataclass(Tuning(1.0))
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"^Tuning: expected a dict PMT for Tuning, got PMT integer$"):
            pmt.from_long(1).to_dataclass(Tuning)


class RxTime(NamedTuple):
    seconds: int
    fraction: float = 0.0


class Span(NamedTuple):
    start: int
    stop: int
    label: Optional[str] = None
    tags: List[str] = []


Untyped = collections.namedtuple('Untyped', ['a', 'b'])


class Tune(TypedDict):
    freq: float
    gain: int


class Partial(TypedDict, total=False):
    freq: float
    name: str


class Burst(TypedDict):
    rx_time: RxTime
    tune: Tune
    spans: List[Span]
    samples: np.ndarray


@dataclass
class Capture:
    time: RxTime
    tune: Tune
    extra: Optional[Partial] = None


class test_typed(unittest.TestCase):

    def assertPmtEqual(self, a, b):
        self.assertTrue(pmt.equal(a, b), "%s != %s" % (a, b))

    def test_namedtuple(self):
        p = pmt.from_typed(RxTime(1700000000, 0.25), RxTime)
        self.assertTrue(pmt.is_tuple(p))
        self.assertPmtEqual(p, pmt.to_pmt((1700000000, 0.25)))
        back = p.to_typed(RxTime)
        self.assertIsInstance(back, RxTime)
        self.assertEqual(back, RxTime(1700000000, 0.25))
        # as to_pmt() makes it, when the values are of the types of the fields
        self.assertPmtEqual(p, pmt.to_pmt(RxTime(1700000000, 0.25)))

    def test_namedtuple_defaults(self):
        self.assertEqual(pmt.to_pmt((5,)).to_typed(RxTime), RxTime(5, 0.0))
        self.assertEqual(pmt.to_pmt((1, 2)).to_typed(Span), Span(1, 2))
        self.assertEqual(pmt.to_pmt((1, 2, 'a')).to_typed(Span), Span(1, 2, 'a'))
        self.assertEqual(pmt.to_pmt((1, 2, None, ['x'])).to_typed(Span), Span(1, 2, None, ['x']))
        # all fields are written
        self.assertEqual(len(pmt.from_typed(Span(1, 2), Span)), 4)
        for length in (0, 1, 5):
            with self.assertRaisesRegex(pmt.DataclassError, 'expected a tuple of 2 to 4 items'):
                pmt.to_pmt(tuple(range(length))).to_typed(Span)
        with self.assertRaisesRegex(pmt.DataclassError, 'expected a tuple of 1 to 2 items'):
            pmt.make_tuple().to_typed(RxTime)

    def test_namedtuple_errors(self):
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r'RxTime.fraction: expected float, got str'):
            pmt.from_typed(RxTime(1, 'x'), RxTime)
        with self.assertRaisesRegex(pmt.DataclassError, 'RxTime: expected RxTime, got tuple'):
            pmt.from_typed((1, 0.5), RxTime)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    'RxTime.fraction: expected a real PMT for float'):
            pmt.to_pmt((1, 2)).to_typed(RxTime)
        with self.assertRaisesRegex(pmt.DataclassError, 'expected a tuple PMT for RxTime'):
            pmt.to_pmt([1, 0.5]).to_typed(RxTime)
        with self.assertRaisesRegex(pmt.DataclassError, 'expected a tuple PMT for RxTime'):
            pmt.to_pmt({'seconds': 1, 'fraction': 0.5}).to_typed(RxTime)

    def test_namedtuple_without_types(self):
        p = pmt.from_typed(Untyped(1, 'x'), Untyped)
        self.assertPmtEqual(p, pmt.to_pmt((1, 'x')))
        self.assertEqual(p.to_typed(Untyped), Untyped(1, 'x'))
        with self.assertRaises(pmt.DataclassError):
            pmt.to_pmt((1,)).to_typed(Untyped)

    def test_typeddict(self):
        p = pmt.from_typed({'gain': 10, 'freq': 915e6}, Tune)
        self.assertTrue(pmt.is_dict(p))
        # in the order of the keys of the TypedDict
        self.assertEqual([str(k) for k in p], ['freq', 'gain'])
        back = p.to_typed(Tune)
        self.assertIs(type(back), dict)
        self.assertEqual(back, {'freq': 915e6, 'gain': 10})
        self.assertEqual(list(back), ['freq', 'gain'])
        self.assertEqual(pmt.to_pmt({'gain': 1, 'freq': 2.0}).to_typed(Tune),
                         {'freq': 2.0, 'gain': 1})

    def test_typeddict_errors(self):
        with self.assertRaisesRegex(pmt.DataclassError, "Tune: missing key 'gain'"):
            pmt.from_typed({'freq': 1.0}, Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "Tune: missing keys 'freq', 'gain'"):
            pmt.from_typed({}, Tune)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    "Tune: unexpected key 'x'; Tune has the keys 'freq', 'gain'"):
            pmt.from_typed({'freq': 1.0, 'gain': 1, 'x': 2}, Tune)
        with self.assertRaisesRegex(pmt.DataclassError, r"unexpected key 5"):
            pmt.from_typed({'freq': 1.0, 'gain': 1, 5: 2}, Tune)
        with self.assertRaisesRegex(pmt.DataclassError, r"Tune\['gain'\]: expected int, got float"):
            pmt.from_typed({'freq': 1.0, 'gain': 1.5}, Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "expected a dict for Tune, got list"):
            pmt.from_typed([1.0, 1], Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "Tune: missing key 'gain'"):
            pmt.to_pmt({'freq': 1.0}).to_typed(Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "Tune: unexpected key 'x'"):
            pmt.to_pmt({'freq': 1.0, 'gain': 1, 'x': 2}).to_typed(Tune)
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"Tune\['freq'\]: expected a real PMT for float"):
            pmt.to_pmt({'freq': 1, 'gain': 1}).to_typed(Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "expected a dict PMT for Tune"):
            pmt.to_pmt([1]).to_typed(Tune)
        with self.assertRaisesRegex(pmt.DataclassError, "expected a symbol PMT"):
            pmt.to_pmt({1: 2.0}).to_typed(Tune)

    def test_typeddict_keys_that_are_not_required(self):
        for value in ({}, {'freq': 1.0}, {'name': 'a'}, {'freq': 1.0, 'name': 'a'}):
            p = pmt.from_typed(value, Partial)
            self.assertEqual(pmt.to_python(p) or {}, value)
            self.assertEqual(p.to_typed(Partial), value)
        with self.assertRaisesRegex(pmt.DataclassError, "unexpected key 'x'"):
            pmt.from_typed({'x': 1}, Partial)

    @unittest.skipUnless(NotRequired is not None, "needs typing.NotRequired")
    def test_required_and_not_required(self):
        class Mixed(TypedDict):
            freq: float
            name: NotRequired[str]

        class MostlyOptional(TypedDict, total=False):
            freq: Required[float]
            name: str
        for tp in (Mixed, MostlyOptional):
            self.assertEqual(pmt.from_typed({'freq': 1.0}, tp).to_typed(tp), {'freq': 1.0})
            self.assertEqual(pmt.from_typed({'freq': 1.0, 'name': 'a'}, tp).to_typed(tp),
                             {'freq': 1.0, 'name': 'a'})
            with self.assertRaisesRegex(pmt.DataclassError, "missing key 'freq'"):
                pmt.from_typed({'name': 'a'}, tp)
            with self.assertRaisesRegex(pmt.DataclassError, r"\['name'\]: expected str, got int"):
                pmt.from_typed({'freq': 1.0, 'name': 5}, tp)

    def test_inherited_typeddict(self):
        class Named(Tune):
            name: str
        value = {'freq': 1.0, 'gain': 2, 'name': 'a'}
        self.assertEqual(pmt.from_typed(value, Named).to_typed(Named), value)
        with self.assertRaisesRegex(pmt.DataclassError, "missing key 'name'"):
            pmt.from_typed({'freq': 1.0, 'gain': 2}, Named)

    def test_nested(self):
        burst = {'rx_time': RxTime(10, 0.5), 'tune': {'freq': 915e6, 'gain': 3},
                 'spans': [Span(0, 10, 'preamble'), Span(10, 90)],
                 'samples': np.arange(4, dtype=np.complex64)}
        p = pmt.from_typed(burst, Burst)
        self.assertTrue(pmt.is_tuple(p['rx_time']))
        self.assertTrue(pmt.is_dict(p['tune']))
        self.assertTrue(pmt.is_tuple(p['spans'][0]))
        self.assertTrue(pmt.is_c32vector(p['samples']))
        back = p.to_typed(Burst)
        self.assertEqual(back['rx_time'], RxTime(10, 0.5))
        self.assertEqual(back['tune'], {'freq': 915e6, 'gain': 3})
        self.assertEqual(back['spans'], [Span(0, 10, 'preamble'), Span(10, 90)])
        np.testing.assert_array_equal(back['samples'], burst['samples'])
        # the place of a problem is named
        burst['spans'][1] = Span(10, 'ninety')
        with self.assertRaisesRegex(pmt.DataclassError,
                                    r"Burst\['spans'\]\[1\].stop: expected int, got str"):
            pmt.from_typed(burst, Burst)

    def test_in_dataclasses(self):
        capture = Capture(RxTime(1, 0.5), {'freq': 1.0, 'gain': 2})
        p = pmt.from_dataclass(capture)
        self.assertEqual(pmt.to_python(p), {'time': (1, 0.5), 'tune': {'freq': 1.0, 'gain': 2},
                                            'extra': None})
        self.assertEqual([str(k) for k in p], ['time', 'tune', 'extra'])
        self.assertEqual(p.to_dataclass(Capture), capture)
        self.assertEqual(p.to_typed(Capture), capture)
        self.assertPmtEqual(pmt.from_typed(capture, Capture), p)
        capture = Capture(RxTime(1, 0.5), {'freq': 1.0, 'gain': 2}, {'name': 'x'})
        self.assertEqual(pmt.from_dataclass(capture).to_dataclass(Capture), capture)
        with self.assertRaisesRegex(pmt.DataclassError, "Capture.tune: missing key 'gain'"):
            pmt.from_dataclass(Capture(RxTime(1, 0.5), {'freq': 1.0}))
        with self.assertRaisesRegex(pmt.DataclassError, "Capture.time: expected RxTime, got tuple"):
            pmt.from_dataclass(Capture((1, 0.5), {'freq': 1.0, 'gain': 2}))

    def test_other_types(self):
        self.assertPmtEqual(pmt.from_typed([1.0, 2.5], List[float]), pmt.to_pmt([1.0, 2.5]))
        self.assertEqual(pmt.to_pmt([1, 2]).to_typed(List[int]), [1, 2])
        self.assertEqual(pmt.to_pmt({'a': (1, 'x')}).to_typed(Dict[str, Tuple[int, str]]),
                         {'a': (1, 'x')})
        self.assertIsNone(pmt.PMT_NIL.to_typed(Optional[int]))
        self.assertEqual(pmt.from_long(3).to_typed(Optional[int]), 3)
        self.assertEqual(pmt.from_long(3).to_typed(int), 3)
        self.assertEqual(pmt.to_pmt({'a': 1}).to_typed(Any), {'a': 1})
        self.assertEqual(pmt.to_pmt([(1, 0.5)]).to_typed(List[RxTime]), [RxTime(1, 0.5)])
        with self.assertRaisesRegex(pmt.DataclassError, r'List\[int\]\[1\]: expected int, got str'):
            pmt.from_typed([1, 'a'], List[int])
        with self.assertRaisesRegex(pmt.DataclassError, 'int: expected an integer PMT'):
            pmt.from_double(1.5).to_typed(int)
        with self.assertRaises(TypeError):
            pmt.from_typed(1, set)
        with self.assertRaises(TypeError):
            pmt.from_long(1).to_typed(set)
        with self.assertRaises(TypeError):
            pmt.pmt_dataclass.to_typed(1, int)

    def test_dataclass_functions_are_as_they_were(self):
        with self.assertRaises(TypeError):
            pmt.from_dataclass(RxTime(1, 0.5))
        with self.assertRaises(TypeError):
            pmt.from_dataclass({'freq': 1.0, 'gain': 1})
        with self.assertRaises(TypeError):
            pmt.to_pmt((1, 0.5)).to_dataclass(RxTime)
        # to_pmt() does not look at the types
        self.assertPmtEqual(pmt.to_pmt(RxTime('a', 'b')), pmt.to_pmt(('a', 'b')))


if __name__ == '__main__':
    unittest.main()
