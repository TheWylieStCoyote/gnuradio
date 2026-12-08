#!/usr/bin/env python3
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Examples of the Pythonic additions to the PMT API.

Every section is self-contained; run the file to see the output. All of this
is in addition to the functional API (pmt.dict_ref(), pmt.to_long(), ...),
which keeps working as before.
"""

import array
import collections
import copy
import datetime
import enum
import pickle
import sys
from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional

import numpy as np
import pmt

try:
    from typing import TypedDict
except ImportError:  # Python 3.7
    from typing_extensions import TypedDict


def section(title):
    print("\n== %s ==" % title)


def show(label, value):
    print("%-34s %r" % (label, value))


def show_error(label, function):
    try:
        function()
    except Exception as error:
        print("%-34s raises %s: %s" % (label, type(error).__name__, error))
    else:
        raise AssertionError("%s was expected to raise" % label)


def conversion():
    section("Conversion")
    msg = pmt.to_pmt({'freq': 915e6, 'gain': [1, 2.5, 'x'], 'meta': {'id': 7}})

    # Nested PMTs convert to plain Python objects in one step
    show("msg.to_python()", msg.to_python())
    # .value is the same conversion, as a read-only property
    show("msg.value", msg.value)
    show("pmt.from_long(7).value", pmt.from_long(7).value)
    show("pmt.PMT_NIL.value", pmt.PMT_NIL.value)

    # to_pmt() passes a PMT through, also inside of containers
    show("pmt.to_pmt(msg) is msg", pmt.to_pmt(msg) is msg)
    show("mixed container", pmt.to_pmt({'tag': pmt.PMT_T, 'n': 1}))

    # A container that contains itself is reported, not recursed into
    loop = [1]
    loop.append(loop)
    show_error("pmt.to_pmt(loop)", lambda: pmt.to_pmt(loop))


def more_inputs():
    section("What to_pmt() accepts")
    # numpy scalars, as they come out of arrays and numpy functions
    show("to_pmt(np.int32(3))", pmt.to_pmt(np.int32(3)).type_name())
    show("to_pmt(np.float32(0.5))", pmt.to_pmt(np.float32(0.5)).type_name())
    show("to_pmt(np.complex64(1j))", pmt.to_pmt(np.complex64(1j)).type_name())
    show("to_pmt(np.float32(1) > 0)", pmt.to_pmt(np.float32(1) > 0))

    # ints that only fit into an unsigned 64 bit integer
    show("to_pmt(2**64 - 1)", pmt.to_pmt(2**64 - 1).type_name())
    show_error("to_pmt(2**64)", lambda: pmt.to_pmt(2**64))

    # arrays of every uniform vector type, in either byte order
    for dtype in (np.int8, np.int64, np.uint64, '>f4'):
        show("to_pmt(array of %s)" % np.dtype(dtype),
             pmt.to_pmt(np.array([1, 2], dtype=dtype)).type_name())
    show("int8 array, there and back",
         pmt.to_python(pmt.to_pmt(np.array([-1, 1], dtype=np.int8))))
    show_error("to_pmt(array of bool)", lambda: pmt.to_pmt(np.array([True])))

    # bytes and other buffers become uniform vectors
    show("to_pmt(b'\\x01\\xff')", pmt.to_pmt(b'\x01\xff'))
    show("to_pmt(bytearray(2))", pmt.to_pmt(bytearray(2)).type_name())
    show("to_pmt(array.array('f', [1.5]))", pmt.to_pmt(array.array('f', [1.5])).type_name())

    # other iterables become vectors, other mappings become dicts
    show("to_pmt(range(3))", pmt.to_pmt(range(3)))
    show("to_pmt({1, 2})", pmt.to_pmt({1, 2}).type_name())
    show("to_pmt(x * 2 for x in ...)", pmt.to_pmt(x * 2 for x in range(3)))
    show("to_pmt({'a': 1}.keys())", pmt.to_pmt({'a': 1}.keys()))
    show("to_pmt(OrderedDict(a=1))", pmt.to_pmt(collections.OrderedDict(a=1)))


def dtype_and_strict():
    section("to_pmt() with a dtype, and strict")
    # A list is a vector of PMTs; with a dtype it is a uniform vector
    show("to_pmt([0.5, 1.5])", pmt.to_pmt([0.5, 1.5]).to_repr())
    show("to_pmt([0.5, 1.5], dtype=np.float32)", pmt.to_pmt([0.5, 1.5], dtype=np.float32).to_repr())
    show("to_pmt(range(4), dtype='uint8')", pmt.to_pmt(range(4), dtype='uint8'))
    # ... a number the PMT for numbers of that type
    show("to_pmt(3, dtype=np.uint64)", pmt.to_pmt(3, dtype=np.uint64).type_name())
    show("to_pmt(3, dtype=float)", pmt.to_pmt(3, dtype=float).type_name())
    show_error("to_pmt({'a': 1}, dtype=float)", lambda: pmt.to_pmt({'a': 1}, dtype=float))

    # Numbers are converted as numpy does; strict=True raises for what is lost
    show("to_pmt([1.5, 300], dtype=np.uint8)", pmt.to_pmt([1.5, 300], dtype=np.uint8))
    show_error("... strict=True", lambda: pmt.to_pmt([1.5, 300], dtype=np.uint8, strict=True))

    # ... and for the other things that are lost without notice
    show("to_pmt({'meta': {}})", pmt.to_pmt({'meta': {}}).to_python())
    show_error("to_pmt({'meta': {}}, strict=True)", lambda: pmt.to_pmt({'meta': {}}, strict=True))
    show_error("to_pmt(2-D array, strict=True)",
               lambda: pmt.to_pmt(np.zeros((2, 2), dtype=np.float32), strict=True))
    show_error("to_pmt({1, 2}, strict=True)", lambda: pmt.to_pmt({1, 2}, strict=True))


class Tune:
    """ A class that says how its instances become PMTs """

    def __init__(self, freq, gain):
        self.freq, self.gain = freq, gain

    def __pmt__(self):
        return {'freq': self.freq, 'gain': self.gain}


def own_classes():
    section("Classes that convert themselves")
    # to_pmt() calls the __pmt__() method of an object, wherever it occurs
    show("to_pmt(Tune(915e6, 10))", pmt.to_pmt(Tune(915e6, 10)))
    show("to_pmt({'now': Tune(...)})", pmt.to_pmt({'now': Tune(915e6, 10)}))
    show("dict_add(d, 'tune', Tune(...))", pmt.dict_add(pmt.make_dict(), 'tune', Tune(1e6, 0)))

    # A converter is registered for classes that can't be given the method
    show_error("to_pmt(datetime.date(...))", lambda: pmt.to_pmt(datetime.date(2026, 5, 17)))
    pmt.register_converter(datetime.date, lambda d: d.isoformat())
    show("... with a converter", pmt.to_pmt(datetime.date(2026, 5, 17)))
    pmt.unregister_converter(datetime.date)

    # As a decorator; this one makes every enum member its name
    @pmt.register_converter(enum.Enum)
    def member_name(member):
        return member.name

    class Mode(enum.Enum):
        RX = 1
        TX = 2
    show("to_pmt([Mode.RX, Mode.TX])", pmt.to_pmt([Mode.RX, Mode.TX]))
    pmt.unregister_converter(enum.Enum)


def function_arguments():
    section("Python values as function arguments")
    # Keys, values and elements can be given as Python values
    d = pmt.dict_add(pmt.make_dict(), 'freq', 915e6)
    d = pmt.dict_add(d, 'gains', [10, 2.5])
    show("dict_add(d, 'gains', [10, 2.5])", d)
    show("dict_ref(d, 'freq', 0)", pmt.dict_ref(d, 'freq', 0))
    show("dict_ref(d, 'rate', 0)", pmt.dict_ref(d, 'rate', 0))
    show("dict_has_key(d, 'gains')", pmt.dict_has_key(d, 'gains'))
    show("cons('a', 1)", pmt.cons('a', 1))
    show("list3(1, 'two', 3.0)", pmt.list3(1, 'two', 3.0))
    show("make_tuple(1, 'two', [3])", pmt.make_tuple(1, 'two', [3]))
    # ... of any number of elements, not ten at most
    show("len(make_tuple(*range(12)))", len(pmt.make_tuple(*range(12))))
    show("make_vector(3, 0.5)", pmt.make_vector(3, 0.5))
    show("equal(pmt.from_long(7), 7)", pmt.equal(pmt.from_long(7), 7))
    show("equal(pmt.from_long(7), '7')", pmt.equal(pmt.from_long(7), '7'))

    # None is not a PMT, and is not made one: write pmt.PMT_NIL
    show_error("dict_ref(d, 'rate', None)", lambda: pmt.dict_ref(d, 'rate', None))
    show("dict_ref(d, 'rate', pmt.PMT_NIL)", pmt.dict_ref(d, 'rate', pmt.PMT_NIL))

    # The container a function works on has to be a PMT
    try:
        pmt.dict_add({}, 'a', 1)
    except TypeError:
        show("dict_add({}, 'a', 1)", "raises TypeError")


def dict_access():
    section("Dicts as mappings")
    msg = pmt.to_pmt({'freq': 915e6, 'gain': [1, 2.5], 'meta': {'id': 7}})

    show("len(msg)", len(msg))
    # Keys may be given as Python values; the items are PMTs
    show("msg['freq']", msg['freq'])
    show("msg['meta']['id']", msg['meta']['id'])
    show("msg['meta']['id'].value", msg['meta']['id'].value)
    show("'gain' in msg", 'gain' in msg)
    show("'power' in msg", 'power' in msg)
    show("msg.get('power', 0)", msg.get('power', 0))
    show("msg.get('power')", msg.get('power'))
    show("msg.keys()", msg.keys())
    show("msg.values()", msg.values())
    show("msg.items()", msg.items())
    show("[key.value for key in msg]", [key.value for key in msg])
    show_error("msg['power']", lambda: msg['power'])

    # PMT dicts are immutable: adding an item makes a new dict
    def assign():
        msg['power'] = 3
    show_error("msg['power'] = 3", assign)
    longer = pmt.dict_add(msg, pmt.intern('power'), pmt.from_long(3))
    show("len(msg), len(longer)", (len(msg), len(longer)))


def dict_and_list_helpers():
    section("Dict and list helpers")
    # Dicts are immutable: these return a new dict
    d = pmt.make_dict(freq=915e6, gain=10)
    show("make_dict(freq=915e6, gain=10)", d)
    show("make_dict({'a': 1}, b=2)", pmt.make_dict({'a': 1}, b=2))
    show("d.set('name', 'rx')", d.set('name', 'rx'))
    show("d.set('gain', 20)", d.set('gain', 20))
    show("d.without('gain')", d.without('gain'))
    show("d.merged({'gain': 20}, rate=1e6)", d.merged({'gain': 20}, rate=1e6))
    show("d, as it was", d)

    # Lists are chains of pairs that end in the null PMT
    lst = pmt.make_list(1, 'two', 3.0)
    show("make_list(1, 'two', 3.0)", lst)
    show("lst.to_list()", lst.to_list())
    show("[e.value for e in lst.to_list()]", [e.value for e in lst.to_list()])
    show("lst.to_python(), for comparison", lst.to_python())
    show("lst.car", lst.car)
    show("lst.cdr", lst.cdr)
    pair = pmt.cons('a', 1)
    show("pair.car, pair.cdr", (pair.car, pair.cdr))
    show("hasattr(pmt.from_long(1), 'car')", hasattr(pmt.from_long(1), 'car'))
    show_error("pmt.cons('a', 1).to_list()", lambda: pmt.cons('a', 1).to_list())


def sequence_access():
    section("Vectors, tuples and uniform vectors as sequences")
    vector = pmt.to_pmt([1, 'two', 3.0])
    show("len(vector)", len(vector))
    show("vector[1]", vector[1])
    show("vector[-1]", vector[-1])
    show("[item.value for item in vector]", [item.value for item in vector])
    show("'two' in vector", 'two' in vector)
    show_error("vector[3]", lambda: vector[3])

    # A slice is a new PMT of the same type
    show("vector[0:2]", vector[0:2])
    show("vector[::-1]", vector[::-1])
    show("pmt.make_tuple(1, 'a', 2.5)[1:]", pmt.make_tuple(1, 'a', 2.5)[1:])

    # Vectors can be changed in place; the value is converted with to_pmt()
    vector[0] = 'one'
    show("after vector[0] = 'one'", vector)

    samples = pmt.init_f32vector(3, [1.0, 2.0, 3.0])
    show("samples[0]", samples[0])
    samples[1] = 7.5
    show("after samples[1] = 7.5", samples)
    show("samples[:2].to_repr()", samples[:2].to_repr())
    # Slices can be assigned, the length can't change
    samples[1:] = [0.25, 0.5]
    show("after samples[1:] = [0.25, 0.5]", samples)

    def resize():
        samples[1:] = [0.25]
    show_error("samples[1:] = [0.25]", resize)

    # Tuples can be read, not changed
    pair = pmt.to_pmt((1, 'a'))
    show("pair[1]", pair[1])

    def assign():
        pair[0] = 2
    show_error("pair[0] = 2", assign)

    # Only containers have a length
    show_error("len(pmt.from_long(1))", lambda: len(pmt.from_long(1)))
    # A PMT is always true, also an empty one
    show("len(pmt.PMT_NIL)", len(pmt.PMT_NIL))
    show("bool(pmt.PMT_NIL)", bool(pmt.PMT_NIL))


def numbers():
    section("Numbers")
    show("int(pmt.from_long(7))", int(pmt.from_long(7)))
    show("int(pmt.from_uint64(2**64 - 1))", int(pmt.from_uint64(2**64 - 1)))
    show("float(pmt.from_double(7.5))", float(pmt.from_double(7.5)))
    show("float(pmt.from_long(7))", float(pmt.from_long(7)))
    show("complex(pmt.from_complex(1, 2))", complex(pmt.from_complex(1, 2)))
    # A real PMT is not truncated to an int, and a symbol is not a number
    show_error("int(pmt.from_double(7.5))", lambda: int(pmt.from_double(7.5)))
    show_error("float(pmt.intern('a'))", lambda: float(pmt.intern('a')))
    # To use an integer PMT as an index, convert it
    show("[10, 20, 30][int(pmt.from_long(1))]", [10, 20, 30][int(pmt.from_long(1))])


def formatting():
    section("Formatting")
    # In a format spec, a number PMT is the number it holds
    freq = pmt.from_double(915.123456e6)
    show("f'{freq}'", f'{freq}')
    show("f'{freq:.1f}'", f'{freq:.1f}')
    show("f'{freq / 1e6:.3f} MHz'", f'{float(freq) / 1e6:.3f} MHz')
    show("f'{pmt.from_long(255):#06x}'", f'{pmt.from_long(255):#06x}')
    # ... and any other PMT its text
    show("f'[{pmt.intern(\"rx\"):>6}]'", f'[{pmt.intern("rx"):>6}]')
    show_error("f'{pmt.intern(\"rx\"):.1f}'", lambda: f'{pmt.intern("rx"):.1f}')

    # pretty() takes apart what does not fit into a line, and cuts uniform
    # vectors short
    msg = pmt.to_pmt({'radio': {'name': 'rx', 'gains': [10, 2.5], 'rx_time': (1700000000, 0.25)},
                      'taps': list(range(40)),
                      'samples': np.arange(4096, dtype=np.complex64)})
    show("len(str(msg))", len(str(msg)))
    print(msg.pretty())
    print(msg.pretty(width=40, max_items=3, indent=4))


def numpy_arrays():
    section("numpy arrays")
    samples = pmt.from_numpy(np.array([1, 2, 3], dtype=np.float32))
    show("samples.type_name()", samples.type_name())
    show("samples.dtype", samples.dtype)
    # to_numpy() copies ...
    show("samples.to_numpy()", samples.to_numpy())
    show("pmt.to_numpy(samples)", pmt.to_numpy(samples))
    # ... view() shares memory with the PMT, keeps it alive, and is read-only
    view = samples.view()
    samples[0] = 42.0
    show("view after samples[0] = 42.0", view)
    show("view.flags.writeable", view.flags.writeable)

    # from_numpy() covers all uniform vector types
    for dtype in (np.int8, np.uint8, np.int64, np.uint64, np.complex64):
        show("from_numpy(%s)" % dtype.__name__,
             pmt.from_numpy(np.array([1, 2], dtype=dtype)).type_name())
    show_error("from_numpy(bool array)", lambda: pmt.from_numpy(np.array([True])))
    show_error("view() of a non-uniform vector", lambda: pmt.to_pmt([1, 2]).view())
    show_error("dtype of a scalar", lambda: pmt.from_long(1).dtype)


def serialization():
    section("Serialization")
    msg = pmt.to_pmt({'freq': 915e6, 'gain': [1, 2.5]})

    data = msg.to_bytes()
    show("type(msg.to_bytes())", type(data).__name__)
    show("pmt.from_long(7).to_bytes()", pmt.from_long(7).to_bytes())
    show("round trip", pmt.equal(pmt.from_bytes(data), msg))

    # from_bytes() validates its input
    show_error("from_bytes(b'')", lambda: pmt.from_bytes(b''))
    show_error("from_bytes(truncated)", lambda: pmt.from_bytes(data[:10]))
    show_error("from_bytes(trailing bytes)", lambda: pmt.from_bytes(data + b'x'))
    show_error("from_bytes(oversized length)",
               lambda: pmt.from_bytes(b'\x0a\x00\x7f\xff\xff\xff\x01\x00'))

    # pickle and copy go through the same format
    show("pickle round trip", pmt.equal(pickle.loads(pickle.dumps(msg)), msg))
    vector = pmt.to_pmt([1, 2, 3])
    clone = copy.deepcopy(vector)
    clone[0] = 9
    show("original after changing a copy", vector)
    show("the copy", clone)


def json_text():
    section("JSON")
    msg = pmt.to_pmt({'freq': 915e6, 'gains': [10, 2.5], 'name': 'rx'})
    show("msg.to_json()", msg.to_json())
    show("msg.to_json(sort_keys=True)", msg.to_json(sort_keys=True))
    show("pmt.from_json('{\"on\": true, \"n\": [1, 2.0]}')", pmt.from_json('{"on": true, "n": [1, 2.0]}'))

    # Plain JSON, the default, is for readers that don't know PMTs: it has
    # arrays and numbers, not tuples, uniform vectors and uint64
    rx_time = pmt.make_tuple(pmt.from_uint64(1700000000), 0.25)
    show("rx_time.to_json()", rx_time.to_json())
    show("... read back", pmt.from_json(rx_time.to_json()).to_repr())
    show("u8vector", pmt.init_u8vector(3, [1, 2, 3]).to_json())
    show("complex", pmt.from_complex(1, 2).to_json())
    show("PDU", pmt.make_pdu({'seq': 1}, b'ab').to_json())

    # Typed JSON keeps the types, and is read back as what was written
    show("rx_time.to_json(typed=True)", rx_time.to_json(typed=True))
    back = pmt.from_json(rx_time.to_json(typed=True))
    show("... read back", back.to_repr())
    show("... equal", pmt.equal(back, rx_time))
    show("u8vector, typed", pmt.init_u8vector(3, [1, 2, 3]).to_json(typed=True))
    show("what JSON has stays as it is", msg.to_json(typed=True, sort_keys=True))
    show_error("pmt.from_json('{\"__pmt__\": \"nosuch\"}')", lambda: pmt.from_json('{"__pmt__": "nosuch"}'))
    show_error("pmt.from_json('[1,')", lambda: pmt.from_json('[1,'))


def introspection():
    section("Introspection")
    # repr() and str() are unchanged, and cannot tell these two apart
    show("repr(pmt.from_long(7))", repr(pmt.from_long(7)))
    show("repr(pmt.intern('7'))", repr(pmt.intern('7')))
    # to_repr() is an expression that evaluates to an equal PMT
    show("pmt.from_long(7).to_repr()", pmt.from_long(7).to_repr())
    show("pmt.intern('7').to_repr()", pmt.intern('7').to_repr())
    msg = pmt.to_pmt({'gain': [1, 2.5]})
    text = msg.to_repr()
    show("msg.to_repr()", text)
    show("eval(text) equals msg", pmt.equal(eval(text, {'pmt': pmt}), msg))

    for p in (pmt.PMT_NIL, pmt.PMT_T, pmt.intern('a'), pmt.from_long(1), pmt.from_uint64(1),
              pmt.from_double(1), pmt.to_pmt({'a': 1}), pmt.to_pmt([1]), pmt.to_pmt((1,)),
              pmt.cons(pmt.PMT_T, pmt.PMT_F), pmt.init_u8vector(1, [1])):
        show("type_name() of %s" % p, p.type_name())
    show("pmt.PMT_NIL.is_null()", pmt.PMT_NIL.is_null())


def exceptions():
    section("Exceptions")
    vector = pmt.to_pmt([1, 2, 3])
    # The exceptions of the functional API have classes of their own ...
    show_error("pmt.to_long(pmt.intern('a'))", lambda: pmt.to_long(pmt.intern('a')))
    show_error("pmt.vector_ref(vector, 5)", lambda: pmt.vector_ref(vector, 5))
    show_error("pmt.deserialize_str(b'\\xff')", lambda: pmt.deserialize_str(b'\xff'))

    # ... which can be caught one by one, or all at once as pmt.error
    try:
        pmt.to_long(pmt.intern('a'))
    except pmt.wrong_type as error:
        show("caught as pmt.wrong_type", str(error))
    for function in (lambda: pmt.to_long(vector), lambda: pmt.vector_ref(vector, 5),
                     lambda: pmt.deserialize_str(b'\xff')):
        try:
            function()
        except pmt.error as error:
            show("caught as pmt.error", type(error).__name__)

    # They still are the builtin exceptions they were before ...
    show("wrong_type is a ValueError", issubclass(pmt.wrong_type, ValueError))
    show("out_of_range is a RuntimeError", issubclass(pmt.out_of_range, RuntimeError))
    show("exception is a RuntimeError", issubclass(pmt.exception, RuntimeError))
    # ... and also the ones that Python code expects
    show("out_of_range is an IndexError", issubclass(pmt.out_of_range, IndexError))
    show("notimplemented is a NotImplementedError",
         issubclass(pmt.notimplemented, NotImplementedError))


# match statements need Python 3.10, while GNU Radio also supports older
# versions that cannot even parse them, so this example is kept as text.
MATCH_EXAMPLE = '''
def describe(p):
    """ Dispatch on the content of a PMT """
    match p:
        case pmt.pmt_base(str() as name):
            return "symbol %s" % name
        case pmt.pmt_base(bool() as flag):
            return "bool %s" % flag
        case pmt.pmt_base(int() as number):
            return "integer %d" % number
        case pmt.pmt_base({'freq': freq}):
            return "tuning request for %.1f MHz" % (freq / 1e6)
        case _:
            return "something else"
'''


def matching():
    section("match statements")
    print(MATCH_EXAMPLE)
    if sys.version_info < (3, 10):
        print("(not run: match statements need Python 3.10)")
        return
    scope = {'pmt': pmt}
    exec(MATCH_EXAMPLE, scope)
    for p in (pmt.intern('reset'), pmt.PMT_T, pmt.from_long(3),
              pmt.to_pmt({'freq': 915e6, 'gain': 10}), pmt.from_double(1.5)):
        show("describe(%s)" % p, scope['describe'](p))


@dataclass
class Antenna:
    name: str
    gain_db: float = 0.0


@dataclass
class Tuning:
    freq: float
    antenna: Antenna
    taps: List[float] = field(default_factory=list)
    label: Optional[str] = None


def dataclasses_():
    section("Dataclasses")
    tuning = Tuning(freq=915e6, antenna=Antenna('TX/RX', 3.0), taps=[0.5, 0.25])

    msg = pmt.from_dataclass(tuning)
    show("pmt.from_dataclass(tuning)", msg)
    show("msg.to_dataclass(Tuning)", msg.to_dataclass(Tuning))
    show("round trip", msg.to_dataclass(Tuning) == tuning)

    # Reading is strict, and errors name the path to the problem
    freq, antenna = pmt.intern('freq'), pmt.intern('antenna')
    show_error("missing key", lambda: pmt.dict_delete(msg, freq).to_dataclass(Tuning))
    show_error("unexpected key",
               lambda: pmt.dict_add(msg, pmt.intern('extra'), pmt.PMT_T).to_dataclass(Tuning))
    show_error("integer for a float field",
               lambda: pmt.dict_add(msg, freq, pmt.from_long(915)).to_dataclass(Tuning))
    show_error("problem in a nested dataclass",
               lambda: pmt.dict_add(msg, antenna, pmt.to_pmt({'name': 7})).to_dataclass(Tuning))
    show("DataclassError is a ValueError", issubclass(pmt.DataclassError, ValueError))


class RxTime(NamedTuple):
    seconds: int
    fraction: float = 0.0


class Burst(TypedDict):
    rx_time: RxTime
    gains: List[float]


def typed_dicts_and_tuples():
    section("TypedDict and NamedTuple")
    # from_typed() checks a value against a type, and converts it as the
    # type says: a NamedTuple is a tuple PMT, a TypedDict a dict PMT
    burst = {'rx_time': RxTime(1700000000, 0.25), 'gains': [10.0, 2.5]}
    msg = pmt.from_typed(burst, Burst)
    show("from_typed(burst, Burst)", msg)
    show("msg.to_typed(Burst)", msg.to_typed(Burst))
    # A tuple PMT from elsewhere, read by the names of its fields
    rx_time = pmt.make_tuple(1700000000, 0.25).to_typed(RxTime)
    show("tuple.to_typed(RxTime).fraction", rx_time.fraction)
    show("fields with a default may be missing", pmt.make_tuple(5).to_typed(RxTime))
    # Other types work as well
    show("to_typed(List[int])", pmt.to_pmt([1, 2]).to_typed(List[int]))

    show_error("missing key", lambda: pmt.from_typed({'gains': []}, Burst))
    show_error("wrong type in a list",
               lambda: pmt.from_typed({'rx_time': RxTime(0), 'gains': [1.0, 'max']}, Burst))
    show_error("vector for a NamedTuple", lambda: pmt.to_pmt([1, 0.5]).to_typed(RxTime))
    # to_pmt() converts the same values without looking at the types
    show("to_pmt(RxTime('x'))", pmt.to_pmt(RxTime('x')))


def pdus():
    section("PDUs")
    # A PDU is the pair of a dict with metadata and a uniform vector with data
    pdu = pmt.make_pdu({'freq': 915e6, 'seq': 7}, np.arange(4, dtype=np.uint8))
    show("pmt.make_pdu(meta, data)", pdu)
    show("pmt.is_pdu(pdu)", pmt.is_pdu(pdu))
    show("from bytes", pmt.make_pdu({'seq': 8}, b'\x01\x02'))
    show("from a list, with a dtype", pmt.make_pdu(None, [0.5, 1.5], dtype=np.float32))

    # Taking it apart, into Python objects ...
    meta, data = pmt.split_pdu(pdu)
    show("meta", meta)
    show("data", data)
    # ... or into its PMTs
    show("pdu.pdu_meta", pdu.pdu_meta)
    show("pdu.pdu_data", pdu.pdu_data)
    show("pdu.pdu_meta['seq'].value", pdu.pdu_meta['seq'].value)
    # copy=False gives a read-only view of the data instead of a copy
    show("split_pdu(pdu, copy=False)[1]", pmt.split_pdu(pdu, copy=False)[1])

    # A PDU is not changed; these make a new one that shares what stays
    newer = pmt.pdu_with_meta(pdu, seq=8, rx_time=1.5)
    show("pdu_with_meta(pdu, seq=8, ...)", newer.pdu_meta.value)
    show("the original", pdu.pdu_meta.value)
    show("data is shared", newer.pdu_data is pdu.pdu_data)
    show("pdu_without_meta(pdu, 'seq')", pmt.pdu_without_meta(pdu, 'seq').pdu_meta.value)
    show("pdu_with_data(pdu, data[::-1])", pmt.pdu_with_data(pdu, data[::-1]).pdu_data)

    # A typical handler: change the data, count in the metadata
    def handler(message):
        meta, data = pmt.split_pdu(message)
        return pmt.pdu_with_meta(pmt.pdu_with_data(message, data * 2),
                                 count=meta.get('count', 0) + 1)
    show("handler(pdu)", handler(pdu))

    show_error("make_pdu(meta, 2-D array)",
               lambda: pmt.make_pdu({}, np.zeros((2, 2), dtype=np.float32)))
    show_error("make_pdu(meta, list)", lambda: pmt.make_pdu({}, [1, 2]))
    show_error("make_pdu(list, data)", lambda: pmt.make_pdu([1], b''))
    show_error("split_pdu(not a PDU)", lambda: pmt.split_pdu(pmt.from_long(1)))
    show("hasattr(pmt.PMT_T, 'pdu_meta')", hasattr(pmt.PMT_T, 'pdu_meta'))


def tags_and_blocks():
    section("Stream tags and block methods")
    from gnuradio import gr

    # The fields of a tag are PMTs, and may be given as Python values
    tag = gr.tag_t(offset=10, key='rx_freq', value=915e6)
    show("gr.tag_t(offset=10, key=..., value=...)", tag)
    show("tag.key", tag.key.to_repr())
    show("tag.value", tag.value.to_repr())
    tag.value = {'freq': 915e6, 'gain': 10}
    show("after tag.value = {...}", tag.value)
    show("gr.tag_to_python(tag).value", gr.tag_to_python(tag).value)
    show_error("gr.tag_t(10, 'rx_freq', None)", lambda: gr.tag_t(10, 'rx_freq', None))

    # In a block, ports and keys are named with a str, and messages and the
    # values of tags are Python values
    class reporter(gr.sync_block):
        def __init__(self):
            gr.sync_block.__init__(self, "reporter", [np.float32], [np.float32])
            self.message_port_register_in('command')
            self.message_port_register_out('report')
            self.set_msg_handler('command', self.handle_command)
            self.threshold = 1.0

        def handle_command(self, msg):
            self.threshold = msg['threshold'].value

        def work(self, input_items, output_items):
            n = len(output_items[0])
            output_items[0][:] = input_items[0][:n]
            peak = int(np.argmax(input_items[0][:n]))
            if input_items[0][peak] > self.threshold:
                self.add_item_tag(0, self.nitems_written(0) + peak, 'peak', float(input_items[0][peak]))
                self.message_port_pub('report', {'peak_at': self.nitems_read(0) + peak})
            for tag in self.get_tags_in_window(0, 0, n, 'rx_freq'):
                self.message_port_pub('report', {'rx_freq': tag.value})
            return n

    block = reporter()
    show("has_msg_port('command')", block.has_msg_port('command'))
    block.message_port_pub('report', {'ready': True})
    show_error("message_port_pub('report', None)", lambda: block.message_port_pub('report', None))


def unchanged():
    section("What stays as it was")
    one, other = pmt.from_long(1), pmt.from_long(1)
    # == compares identity; pmt.equal() compares values
    show("one == other", one == other)
    show("pmt.equal(one, other)", pmt.equal(one, other))
    # PMTs remain usable as dict keys and in sets
    show("len({one, other, one})", len({one, other, one}))
    # every PMT is true
    show("bool(pmt.PMT_F)", bool(pmt.PMT_F))
    # numpy keeps PMTs as objects
    show("np.array([one, other]).dtype", np.array([one, other]).dtype)


def main():
    conversion()
    more_inputs()
    dtype_and_strict()
    own_classes()
    function_arguments()
    dict_access()
    dict_and_list_helpers()
    sequence_access()
    numbers()
    formatting()
    numpy_arrays()
    serialization()
    json_text()
    introspection()
    exceptions()
    matching()
    dataclasses_()
    typed_dicts_and_tuples()
    pdus()
    tags_and_blocks()
    unchanged()


if __name__ == '__main__':
    main()
