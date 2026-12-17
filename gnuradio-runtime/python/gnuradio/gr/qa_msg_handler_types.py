#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import sys
import threading
import typing

import numpy as np
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import _msg_types

TIMEOUT = 10  # seconds; only reached when a message is lost

Number = typing.Union[int, float]   # a name of this module, for annotations written as a str
Literal = getattr(typing, "Literal", None)  # Python 3.8


def bad_symbol():
    """ A PMT that pmt.to_python() can't convert: a symbol that is not UTF-8 """
    return pmt.deserialize_str(pmt.serialize_str(pmt.intern("ab"))[:-2] + b'\xff\xfe')


class publisher(gr.basic_block):
    """ Publishes its messages when the flowgraph starts """

    def __init__(self, messages, port="out"):
        gr.basic_block.__init__(self, "publisher", None, None)
        self.messages = [pmt.to_pmt(msg) for msg in messages]
        self.port = port
        self.message_port_register_out(port)

    def start(self):
        for msg in self.messages:
            self.message_port_pub(self.port, msg)
        return True


class collector(gr.basic_block):
    """ Base of the blocks under test: keeps what arrived and tells when all did """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, type(self).__name__, None, None)
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()


class tuner(collector):

    @gr.msg_handler("freq")
    def set_freq(self, freq: float):
        """ the handler """
        self.collect(freq)
        return "returned"


class untyped(collector):

    @gr.msg_handler("in")
    def on_msg(self, msg):
        self.collect(msg)


class annotated_pmt(collector):

    @gr.msg_handler("in")
    def on_msg(self, msg: pmt.pmt_base):
        self.collect(msg)


class annotated_pmt_str(collector):

    @gr.msg_handler("in")
    def on_msg(self, msg: "pmt.pmt_base"):
        self.collect(msg)


class annotated_any(collector):

    @gr.msg_handler("in")
    def on_msg(self, msg: typing.Any):
        self.collect(msg)


class not_converted(collector):

    @gr.msg_handler("in", convert=False)
    def on_msg(self, msg: float):
        self.collect(msg)


class converted(collector):

    @gr.msg_handler("in", convert=True)
    def on_msg(self, value: int):
        self.collect(value)


class by_name(collector):
    """ Annotations written as a str, as all are under `from __future__ import annotations` """

    Level = typing.Optional[int]    # a name of the class

    @gr.msg_handler("number")
    def on_number(self, value: "Number"):
        self.collect(value)

    @gr.msg_handler("level")
    def on_level(self, value: "Level"):
        self.collect(value)

    @gr.msg_handler("text")
    def on_text(self, value: "str"):
        self.collect(value)


class stacked(collector):

    @gr.msg_handler("a")
    @gr.msg_handler("b")
    def handle(self, value: str):
        self.collect(value)


class overrides(tuner):
    """ Not decorated: the port keeps its type, whatever is annotated here """

    def set_freq(self, freq: str):
        self.collect(("override", freq))


class redecorates(tuner):
    """ Decorated: the port is declared anew """

    @gr.msg_handler("freq")
    def set_freq(self, freq: str):
        self.collect(("redecorated", freq))


class redecorates_untyped(tuner):

    @gr.msg_handler("freq")
    def set_freq(self, freq):
        self.collect(("pmt", freq))


class many(collector):
    """ One port for each of several types """

    @gr.msg_handler("optional")
    def on_optional(self, value: typing.Optional[float]):
        self.collect(value)

    @gr.msg_handler("command")
    def on_command(self, value: "Literal['start', 'stop']"):
        self.collect(value)

    @gr.msg_handler("taps")
    def on_taps(self, value: gr.Array[np.float32]):
        self.collect(value)

    @gr.msg_handler("gains")
    def on_gains(self, value: typing.Dict[str, float]):
        self.collect(value)

    @gr.msg_handler("data")
    def on_data(self, value: bytes):
        self.collect(value)

    @gr.msg_handler("level")
    def on_level(self, value: np.float32):
        self.collect(value)

    @gr.msg_handler("pdu")
    def on_pdu(self, pdu: gr.PDU[np.uint8]):
        self.collect(pdu)


class typed_pdus(collector):

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta: dict, data: gr.Array[np.uint8]):
        self.collect((meta, data))
        return "returned"


class data_typed_pdus(collector):

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data: "np.ndarray"):
        self.collect((meta, data))


class meta_typed_pdus(collector):

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta: typing.Dict[str, int], data):
        self.collect((meta, data))


class untyped_pdus(collector):

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        self.collect((meta, data))


class raises(collector):

    @gr.msg_handler("in")
    def on_msg(self, value: int):
        raise gr.MessageTypeError("int", "nothing", problem="from on_msg")


class stream_source(gr.sync_block):

    def __init__(self, nitems):
        gr.sync_block.__init__(self, "stream_source", None, [np.float32])
        self.left = nitems

    def work(self, input_items, output_items):
        n = min(self.left, len(output_items[0]))
        if n == 0:
            return -1
        output_items[0][:n] = 1
        self.left -= n
        return n


class stream_sink(gr.sync_block):

    def __init__(self):
        gr.sync_block.__init__(self, "stream_sink", [np.float32], None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class typed_gain(gr.sync_block):
    """ A stream block with a typed message port """

    def __init__(self):
        gr.sync_block.__init__(self, "typed_gain", [np.float32], [np.float32])
        self.gain = 1.0
        self.done = threading.Event()

    @gr.msg_handler("gain")
    def set_gain(self, gain: float):
        self.gain = gain
        self.done.set()

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.gain
        return len(output_items[0])


def spec_of(block, port):
    return _msg_types.port_type(block, 'input', port)


def call(block, port, message):
    """ What C++ does with a message for a port of block """
    return block.msg_handlers[pmt.intern(port)](pmt.to_pmt(message))


class test_msg_handler_types(gr_unittest.TestCase):

    def deliver(self, block, messages, port="in"):
        """ Run a flowgraph in which a publisher sends messages to a port of block """
        tb = gr.top_block()
        src = publisher(messages)
        tb.msg_connect(src, "out", block, port)
        tb.start()
        arrived = block.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, "messages were not delivered: got %r" % (block.got,))
        return block.got

    def deliver_error(self, block, messages, port="in"):
        """
        Deliver messages of which the last makes the handler of the port
        raise. Returns the error that was raised in the thread of the
        scheduler: what C++ calls for the port is called through a function
        that notes the error and raises it again.
        """
        port_id = pmt.intern(port)
        handler = block.msg_handlers[port_id]
        errors = []
        raised = threading.Event()

        def spy(msg):
            try:
                return handler(msg)
            except Exception as error:
                errors.append(error)
                raised.set()
                raise

        block.spy = spy  # C++ looks the handler up by its name
        block.set_msg_handler(port_id, spy)
        tb = gr.top_block()
        src = publisher(messages)
        tb.msg_connect(src, "out", block, port)
        tb.start()
        arrived = raised.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, "no error was raised: got %r" % (block.got,))
        self.assertEqual(len(errors), 1)
        return errors[0]

    # the annotation is the type of the port

    def test_delivery(self):
        got = self.deliver(tuner(3), [915e6, 2.5, 3], "freq")
        self.assertEqual(got, [915e6, 2.5, 3])
        # an int is accepted for a float, and stays an int
        self.assertEqual([type(value) for value in got], [float, float, int])

    def test_wrong_type_in_flowgraph(self):
        b = tuner(3)
        error = self.deliver_error(b, [1.5, "fast"], "freq")
        self.assertIs(type(error), gr.MessageTypeError)
        self.assertIsInstance(error, TypeError)
        self.assertRegex(str(error), r"^tuner\(\d+\): message port 'freq', handler set_freq: "
                                     r"expected float, received str \('fast'\)$")
        self.assertEqual(error.expected, "float")
        self.assertEqual(error.received, "str ('fast')")
        self.assertEqual(b.got, [1.5])

    def test_wrong_type(self):
        b = tuner()
        for message, received in (("fast", r"str \('fast'\)"), (True, r"bool \(True\)"), (1 + 2j, "complex .*"),
                                  (None, "None"), ({"freq": 1.0}, "a dict with the keys 'freq'"),
                                  ([1.0], r"list \(\[1.0\]\)"), (np.zeros(2, np.float32), "a numpy array of float32"),
                                  (pmt.make_pdu(), "tuple .*")):
            with self.assertRaises(gr.MessageTypeError) as raised:
                call(b, "freq", message)
            self.assertRegex(str(raised.exception), r"^tuner\(\d+\): message port 'freq', handler set_freq: "
                                                    r"expected float, received " + received + "$")
            self.assertIsNone(raised.exception.__cause__)
        self.assertEqual(b.got, [])

    def test_not_convertible(self):
        # as with convert=True and no annotation
        b = tuner()
        with self.assertRaises(ValueError) as raised:
            call(b, "freq", bad_symbol())
        self.assertIs(type(raised.exception), ValueError)
        self.assertRegex(str(raised.exception), r"^tuner\(\d+\): message port 'freq', handler set_freq: the message "
                                                r"can't be converted to a Python value: .*utf-8")

    def test_handler_is_called_as_before(self):
        b = tuner()
        # what the method returns is returned
        self.assertEqual(call(b, "freq", 1.0), "returned")
        # a direct call is not checked
        self.assertEqual(b.set_freq("anything"), "returned")
        self.assertEqual(b.got, [1.0, "anything"])
        self.assertEqual(tuner.set_freq.__doc__, " the handler ")
        self.assertEqual(vars(tuner.set_freq), {"__gr_msg_ports__": ("freq",),
                                                "__gr_msg_convert__": {"freq": "typed"}})
        self.assertEqual(sorted(str(p) for p in pmt.to_python(b.message_ports_in())), ["freq", "system"])

    def test_errors_of_the_handler_are_not_changed(self):
        with self.assertRaisesRegex(gr.MessageTypeError, "^from on_msg$"):
            call(raises(), "in", 1)

    # what stays as it was

    def test_no_annotation_is_a_pmt(self):
        self.assertEqual(vars(untyped.on_msg), {"__gr_msg_ports__": ("in",)})
        b = untyped(1)
        self.assertIsNone(spec_of(b, "in"))
        self.assertNotIn("_msg_input_types", vars(b))
        self.assertEqual(b.msg_handlers[pmt.intern("in")], b.on_msg)
        got, = self.deliver(b, [1.5])
        self.assertIsInstance(got, pmt.pmt_base)

    def test_annotation_pmt_is_a_pmt(self):
        self.assertEqual(vars(annotated_pmt.on_msg), {"__gr_msg_ports__": ("in",)})
        for cls in (annotated_pmt, annotated_pmt_str):
            b = cls(1)
            self.assertIsNone(spec_of(b, "in"))
            # C++ is given the method itself
            self.assertEqual(b.msg_handlers[pmt.intern("in")], b.on_msg)
            self.assertEqual([name for name in vars(b) if name.startswith("_gr_msg_handler")], [])
            got, = self.deliver(b, [1.5])
            self.assertTrue(pmt.is_real(got))

    def test_convert_false_ignores_the_annotation(self):
        self.assertEqual(vars(not_converted.on_msg), {"__gr_msg_ports__": ("in",)})
        b = not_converted(1)
        self.assertIsNone(spec_of(b, "in"))
        got, = self.deliver(b, ["no float"])
        self.assertTrue(pmt.is_symbol(got))

    def test_any_converts_and_checks_nothing(self):
        b = annotated_any(3)
        self.assertIsNone(spec_of(b, "in"))
        self.assertEqual(self.deliver(b, [1, "a", {"k": [1]}]), [1, "a", {"k": [1]}])

    def test_convert_true_uses_the_annotation(self):
        self.assertEqual(vars(converted.on_msg), {"__gr_msg_ports__": ("in",),
                                                  "__gr_msg_convert__": {"in": "python"}})
        b = converted(1)
        self.assertEqual(spec_of(b, "in").text, "int")
        self.assertEqual(self.deliver(b, [7]), [7])
        with self.assertRaisesRegex(gr.MessageTypeError, r"handler on_msg: expected int, received float \(7.5\)"):
            call(b, "in", 7.5)

        with self.assertRaisesRegex(TypeError, "contradicts.on_msg: convert=True gives the method a Python "
                                               "value, and its annotation says that it takes a PMT"):
            class contradicts(collector):
                @gr.msg_handler("in", convert=True)
                def on_msg(self, msg: pmt.pmt_base):
                    pass

    def test_default_of_convert(self):
        for convert in (1, 0, None, "yes"):
            with self.assertRaisesRegex(TypeError, "convert must be True or False"):
                gr.msg_handler("in", convert=convert)

    # annotations written as a str

    def test_annotations_by_name(self):
        b = by_name()
        self.assertEqual(spec_of(b, "number").text, "int | float")
        self.assertEqual(spec_of(b, "level").text, "int | None")
        self.assertEqual(spec_of(b, "text").text, "str")
        call(b, "number", 2.5)
        call(b, "level", None)
        call(b, "text", "abc")
        self.assertEqual(b.got, [2.5, None, "abc"])
        with self.assertRaisesRegex(gr.MessageTypeError, "handler on_number: expected int | float, received str"):
            call(b, "number", "abc")

    def test_future_annotations(self):
        source = ("from __future__ import annotations\n"
                  "class future(collector):\n"
                  "    @gr.msg_handler('in')\n"
                  "    def on_msg(self, value: Optional[List[int]]):\n"
                  "        self.collect(value)\n")
        names = {"collector": collector, "gr": gr, "Optional": typing.Optional, "List": typing.List}
        exec(compile(source, "<future>", "exec"), names)
        future = names["future"]
        self.assertEqual(future.on_msg.__annotations__, {"value": "Optional[List[int]]"})
        b = future()
        self.assertEqual(spec_of(b, "in").text, "list[int] | None")
        call(b, "in", [1, 2])
        self.assertEqual(b.got, [[1, 2]])

    def test_annotation_that_can_not_be_resolved(self):
        class Local(object):
            pass

        # the class can be defined ...
        class unresolved(collector):
            @gr.msg_handler("in")
            def on_msg(self, value: "Local"):
                pass

        # ... and the error comes with the first block
        with self.assertRaisesRegex(TypeError, r"unresolved.on_msg: can't tell what the annotation 'Local' means "
                                               r"\(NameError: .*\)\. An annotation written as a str.*has to name "
                                               r"a type that is defined in the module"):
            unresolved()

        class unsupported_by_name(collector):
            @gr.msg_handler("in")
            def on_msg(self, value: "threading.Event"):
                pass

        with self.assertRaisesRegex(TypeError, "unsupported_by_name.on_msg: Event can't be the type of a message"):
            unsupported_by_name()

    def test_annotation_that_is_no_message_type(self):
        for annotation in (threading.Event, typing.Callable, typing.List[threading.Event], np.integer,
                           typing.Dict[str, pmt.pmt_base]):
            with self.assertRaisesRegex(TypeError, "unsupported.on_msg: .*can't be the type of a message"):
                class unsupported(collector):
                    @gr.msg_handler("in")
                    def on_msg(self, value: annotation):
                        pass

    # several ports, inheritance

    def test_stacked(self):
        b = stacked()
        self.assertEqual(spec_of(b, "a").text, "str")
        self.assertEqual(spec_of(b, "b").text, "str")
        call(b, "a", "x")
        call(b, "b", "y")
        self.assertEqual(b.got, ["x", "y"])
        for port in "ab":
            with self.assertRaisesRegex(gr.MessageTypeError, "message port '%s', handler handle: expected str" % port):
                call(b, port, 1)

    def test_override_keeps_the_type(self):
        b = overrides()
        self.assertEqual(spec_of(b, "freq").text, "float")
        call(b, "freq", 2.0)
        self.assertEqual(b.got, [("override", 2.0)])
        with self.assertRaisesRegex(gr.MessageTypeError, "expected float, received str"):
            call(b, "freq", "x")

    def test_decorated_override_declares_anew(self):
        b = redecorates()
        self.assertEqual(spec_of(b, "freq").text, "str")
        call(b, "freq", "x")
        self.assertEqual(b.got, [("redecorated", "x")])
        with self.assertRaisesRegex(gr.MessageTypeError, "expected str, received float"):
            call(b, "freq", 2.0)

        b = redecorates_untyped()
        self.assertIsNone(spec_of(b, "freq"))
        call(b, "freq", 2.0)
        self.assertTrue(pmt.is_real(b.got[0][1]))

    def test_one_port_with_and_without_conversion(self):
        with self.assertRaisesRegex(ValueError, "handle: the message port 'in' is named both "
                                                "with and without convert=True"):
            class both(collector):
                @gr.msg_handler("in", convert=False)
                @gr.msg_handler("in")
                def handle(self, msg: float):
                    pass

        # by annotation and with convert=True is the same
        class same(collector):
            @gr.msg_handler("in", convert=True)
            @gr.msg_handler("in")
            def handle(self, msg: float):
                pass

        self.assertEqual(spec_of(same(), "in").text, "float")

    # the types

    @gr_unittest.skipIf(Literal is None, "typing.Literal needs Python 3.8")
    def test_types_in_flowgraph(self):
        b = many(1)
        for port, message, expected in (
                ("optional", pmt.PMT_NIL, None),
                ("optional", 1.5, 1.5),
                ("command", "stop", "stop"),
                ("gains", {"lna": 10.0, "pga": 3}, {"lna": 10.0, "pga": 3}),
                ("gains", pmt.make_dict(), {}),
                ("data", b"abc", b"abc"),
                ("level", 0.5, np.float32(0.5))):
            b.got, b.done = [], threading.Event()
            got, = self.deliver(b, [message], port)
            self.assertEqual(got, expected)
            self.assertIs(type(got), type(expected))

        b.got, b.done = [], threading.Event()
        got, = self.deliver(b, [np.arange(3, dtype=np.float32)], "taps")
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.tolist(), [0, 1, 2])

        b.got, b.done = [], threading.Event()
        got, = self.deliver(b, [pmt.make_pdu({"seq": 1}, b"ab")], "pdu")
        self.assertIsInstance(got, gr.PDU)
        meta, data = got
        self.assertEqual((meta, data.tolist()), ({"seq": 1}, [97, 98]))
        self.assertEqual((got.meta, got.data.dtype), ({"seq": 1}, np.uint8))

    @gr_unittest.skipIf(Literal is None, "typing.Literal needs Python 3.8")
    def test_types_refuse(self):
        b = many()
        for port, message, text in (
                ("optional", "x", r"expected float \| None, received str \('x'\)"),
                ("command", "pause", r"expected Literal\['start', 'stop'\], received str \('pause'\)"),
                ("command", 1, r"expected Literal\['start', 'stop'\], received int \(1\)"),
                ("taps", np.zeros(2, np.float64), "expected array of float32, received a numpy array of float64"),
                ("taps", [0.0, 1.0], r"expected array of float32, received list"),
                ("gains", {"lna": "high"}, r"\['lna'\]: expected float, received str \('high'\)"),
                ("gains", [1.0], r"expected dict\[str, float\], received list"),
                ("data", "abc", r"expected bytes, received str"),
                ("data", np.zeros(2, np.int8), r"expected bytes, received a numpy array of int8"),
                ("level", "x", r"expected numpy.float32, received str"),
                ("pdu", pmt.make_pdu({}, np.zeros(2, np.float32)),
                 r"expected PDU\[uint8\], received a PDU with a numpy array of float32 as data"),
                ("pdu", {"a": 1}, r"expected PDU\[uint8\], received a PMT dict")):
            with self.assertRaisesRegex(gr.MessageTypeError,
                                        r"^many\(\d+\): message port '%s', handler on_\w+: %s" % (port, text)):
                call(b, port, message)
        self.assertEqual(b.got, [])

    def test_vocabulary(self):
        compile_type = _msg_types.compile_type
        for tp, text, accepted, refused in (
                (float, "float", [1.5, 1, np.float32(1)], [True, "1", None, 1j]),
                (int, "int", [1, 2 ** 70, np.int16(3)], [True, 1.0, "1", np.bool_(True)]),
                (complex, "complex", [1j, 1.5, 1], [True, "1"]),
                (bool, "bool", [True, False, np.bool_(True)], [1, 0, None]),
                (str, "str", ["", "a"], [b"a", 1, None]),
                (None, "None", [None], [0, False, "", {}]),
                (type(None), "None", [None], [0]),
                (dict, "dict", [{}, {"a": 1}, {1: 2}], [[], ()]),
                (list, "list", [[], [1, "a"]], [(), {}, None]),
                (tuple, "tuple", [(), (1, "a")], [[], None]),
                (typing.List[float], "list[float]", [[], [1.0, 2]], [[1.0, "a"], (1.0,)]),
                (typing.List, "list", [[1, "a"]], [()]),
                (typing.Dict[str, int], "dict[str, int]", [{}, {"a": 1}], [{"a": 1.5}, {1: 1}]),
                (typing.Dict[str, typing.Any], "dict[str, any]", [{"a": object()}], [{1: 1}]),
                (typing.Tuple[int, str], "tuple[int, str]", [(1, "a")], [(1,), ("a", 1), (1, "a", 2), [1, "a"]]),
                (typing.Tuple[float, ...], "tuple[float, ...]", [(), (1.0,), (1.0, 2)], [(1.0, "a")]),
                (typing.Optional[int], "int | None", [1, None], [1.5]),
                (typing.Union[int, str], "int | str", [1, "a"], [1.5, None]),
                (typing.Union[int, typing.Any], "any", [1.5, None], []),
                (np.ndarray, "array of any", [np.zeros(1), np.zeros(1, np.uint8)], [[1.0], 1.0]),
                (gr.Array, "array of any", [np.zeros(1)], [[1.0]]),
                (gr.Array[np.complex64], "array of complex64", [np.zeros(1, np.complex64)], [np.zeros(1)]),
                (gr.Array["float32"], "array of float32", [np.zeros(1, np.float32)], [np.zeros(1)]),
                (np.int16, "numpy.int16", [1, np.int16(1)], [1.5, True, 2 ** 20]),
                (np.complex64, "numpy.complex64", [1, 1.5, 1j], ["a"]),
                (np.bool_, "numpy.bool_", [True], [1]),
                (typing.Any, "any", [1, "a", None, object()], []),
                (object, "any", [1], [])):
            spec = compile_type(tp)
            self.assertEqual(spec.text, text)
            self.assertEqual(_msg_types.type_text(tp), text)
            for value in accepted:
                spec.decode(value)
                spec.encode(value)
            for value in refused:
                for method in (spec.decode, spec.encode):
                    with self.assertRaises(gr.MessageTypeError, msg="%s for %s" % (value, text)):
                        method(value)
        # the spec is made once
        self.assertIs(compile_type(float), compile_type(float))
        self.assertIs(compile_type(typing.Optional[int]), compile_type(typing.Optional[int]))
        self.assertTrue(compile_type(pmt.pmt_base).raw)
        self.assertTrue(compile_type(pmt.pmt_base).unknown)
        self.assertFalse(compile_type(typing.Any).raw)
        self.assertIsNone(_msg_types.port_spec(typing.Any))
        self.assertIsNone(_msg_types.port_spec(pmt.pmt_base))
        self.assertIs(compile_type(float).declared, float)

    def test_vocabulary_of_newer_python(self):
        compile_type = _msg_types.compile_type
        if sys.version_info >= (3, 9):
            self.assertEqual(compile_type(eval("list[int]")).text, "list[int]")
            self.assertEqual(compile_type(eval("dict[str, float]")).text, "dict[str, float]")
            self.assertEqual(compile_type(eval("tuple[int, ...]")).text, "tuple[int, ...]")
            self.assertEqual(compile_type(typing.Annotated[float, "Hz"]).text, "float")
        if sys.version_info >= (3, 10):
            self.assertEqual(compile_type(eval("int | None")).text, "int | None")
            self.assertEqual(compile_type(eval("list[int] | str")).text, "list[int] | str")
        self.assertEqual(compile_type(typing.NewType("Hertz", float)).text, "float")
        try:
            import numpy.typing as npt
            array_type = npt.NDArray[np.float32]
        except (ImportError, AttributeError, TypeError):
            return  # numpy before 1.20, or one that can't be subscripted on this Python
        spec = compile_type(array_type)
        self.assertEqual(spec.text, "array of float32")
        spec.decode(np.zeros(2, np.float32))
        with self.assertRaises(gr.MessageTypeError):
            spec.decode(np.zeros(2, np.float64))
        self.assertEqual(compile_type(npt.NDArray[typing.Any]).text, "array of any")

    def test_decoded_values(self):
        compile_type = _msg_types.compile_type
        # values that are not changed are the objects that arrived
        for tp, value in ((typing.List[float], [1.0, 2]), (typing.Dict[str, int], {"a": 1}), (dict, {"a": 1}),
                          (typing.Optional[typing.List[int]], [1])):
            self.assertIs(compile_type(tp).decode(value), value)
        self.assertEqual(compile_type(dict).decode(None), {})
        self.assertEqual(compile_type(typing.Dict[str, int]).decode(None), {})
        self.assertEqual(compile_type(typing.List[bytes]).decode([np.array([97], np.uint8)]), [b"a"])
        self.assertEqual(compile_type(typing.Dict[str, bytes]).decode({"k": np.array([97], np.uint8)}), {"k": b"a"})
        value = compile_type(typing.Tuple[np.float32, int]).decode((1, 2))
        self.assertEqual([type(item) for item in value], [np.float32, int])
        # where in a nested value
        for tp, value, where in ((typing.List[typing.List[int]], [[1], [2, "x"]], "[1][1]"),
                                 (typing.Dict[str, typing.List[int]], {"a": [1.5]}, "['a'][0]"),
                                 (typing.Tuple[int, typing.Dict[str, str]], (1, {"k": 2}), "[1]['k']")):
            with self.assertRaises(gr.MessageTypeError) as raised:
                compile_type(tp).decode(value)
            self.assertEqual(raised.exception.where, where)
            self.assertTrue(str(raised.exception).startswith(where + ": expected "))

    def test_compatible(self):
        def compatible(source, destination):
            return _msg_types.compatible(_msg_types.port_spec(source), _msg_types.port_spec(destination))

        Opt = typing.Optional
        for source, destination, expected in (
                (float, float, True), (int, float, True), (float, int, False), (int, complex, True),
                (bool, int, False), (int, bool, False), (str, float, False), (float, str, False),
                (float, typing.Any, True), (typing.Any, float, True), (pmt.pmt_base, str, True),
                (str, pmt.pmt_base, True), (np.float32, float, True), (float, np.float32, True),
                (np.int16, float, True), (np.float32, int, False),
                (Opt[float], float, True), (float, Opt[float], True), (Opt[float], str, False),
                (Opt[float], Opt[str], True), (typing.Union[int, str], float, True),
                (typing.Union[bool, str], float, False),
                (None, None, True), (None, float, False), (None, dict, True), (float, None, False),
                (list, list, True), (typing.List[int], list, True), (typing.List[int], typing.List[float], True),
                (typing.List[int], typing.List[str], False), (list, tuple, False), (list, dict, False),
                (tuple, tuple, True), (typing.Tuple[int, str], typing.Tuple[int, str], True),
                (typing.Tuple[int, str], typing.Tuple[int], False),
                (typing.Tuple[int, str], typing.Tuple[str, int], False),
                (typing.Tuple[int, ...], typing.Tuple[float, ...], True),
                (typing.Tuple[int, ...], typing.Tuple[str, ...], False),
                (typing.Tuple[int, int], typing.Tuple[float, ...], True),
                (typing.Tuple[int, str], typing.Tuple[float, ...], False),
                (dict, dict, True), (typing.Dict[str, int], dict, True),
                (typing.Dict[str, int], typing.Dict[str, str], False), (dict, str, False),
                (bytes, bytes, True), (bytes, gr.Array[np.uint8], True), (bytes, gr.Array[np.float32], False),
                (gr.Array[np.uint8], bytes, True), (np.ndarray, bytes, True), (bytes, str, False),
                (gr.Array[np.float32], gr.Array[np.float32], True), (gr.Array[np.float32], np.ndarray, True),
                (gr.Array[np.float32], gr.Array[np.complex64], False), (gr.Array[np.float32], list, False),
                (gr.PDU, gr.PDU, True), (gr.PDU[np.uint8], gr.PDU, True), (gr.PDU, gr.PDU[np.uint8], True),
                (gr.PDU[np.uint8], gr.PDU[np.float32], False), (gr.PDU, dict, False), (tuple, gr.PDU, False),
                (gr.PDU[np.uint8, typing.Dict[str, int]], gr.PDU[np.uint8, typing.Dict[str, str]], False),
                (gr.PDU[np.uint8, typing.Dict[str, int]], gr.PDU[np.uint8], True)):
            self.assertIs(compatible(source, destination), expected,
                          "%s to %s" % (_msg_types.type_text(source), _msg_types.type_text(destination)))

    @gr_unittest.skipIf(Literal is None, "typing.Literal needs Python 3.8")
    def test_literal(self):
        spec = _msg_types.compile_type(Literal["a", 1, True])
        self.assertEqual(spec.text, "Literal['a', 1, True]")
        for value in ("a", 1, True):
            self.assertIs(spec.decode(value), value)
            self.assertIs(spec.encode(value), value)
        for value in ("b", 0, False, 1.0, [1], None):
            with self.assertRaises(gr.MessageTypeError):
                spec.decode(value)
        self.assertIsNone(_msg_types.compile_type(Literal["a", None]).decode(None))
        with self.assertRaisesRegex(TypeError, "the values of a Literal are str, int, bool or None"):
            _msg_types.compile_type(Literal[b"a"])

        def compatible(source, destination):
            return _msg_types.compatible(_msg_types.port_spec(source), _msg_types.port_spec(destination))

        for source, destination, expected in (
                (Literal["a", "b"], str, True), (str, Literal["a"], True), (Literal["a"], Literal["b"], False),
                (Literal["a", "b"], Literal["b"], True), (Literal[1], float, True), (Literal["a"], int, False),
                (int, Literal["a"], False), (typing.Optional[Literal["a"]], None, True)):
            self.assertIs(compatible(source, destination), expected)

    def test_array_and_pdu_types(self):
        self.assertEqual(repr(gr.Array[np.float32]), "gr.Array[float32]")
        self.assertEqual(gr.Array[np.float32], gr.Array["float32"])
        self.assertNotEqual(gr.Array[np.float32], gr.Array[np.float64])
        self.assertEqual(hash(gr.Array[np.float32]), hash(gr.Array["float32"]))
        self.assertEqual(repr(gr.PDU[np.uint8]), "gr.PDU[uint8]")
        self.assertEqual(repr(gr.PDU[np.uint8, dict]), "gr.PDU[uint8, dict]")
        self.assertEqual(repr(gr.PDU[typing.Any, typing.Dict[str, int]]), "gr.PDU[any, dict[str, int]]")
        self.assertEqual(gr.PDU[np.uint8], gr.PDU["uint8"])
        self.assertNotEqual(gr.PDU[np.uint8], gr.PDU[np.uint8, dict])
        with self.assertRaisesRegex(TypeError, "gr.Array is a type for declarations"):
            gr.Array([1, 2])
        with self.assertRaisesRegex(TypeError, r"gr.Array\[...\] takes a numpy dtype"):
            gr.Array["no dtype"]
        with self.assertRaisesRegex(TypeError, r"gr.PDU\[...\] takes a dtype and optionally"):
            gr.PDU[np.uint8, dict, 3]

        # the value: a tuple of metadata and data
        pdu = gr.PDU({"seq": 1}, np.arange(3, dtype=np.uint8))
        self.assertEqual(pdu.meta, {"seq": 1})
        self.assertEqual(pdu[1].tolist(), [0, 1, 2])
        self.assertIsInstance(pdu, tuple)
        as_pmt = pmt.to_pmt(pdu)
        self.assertTrue(pmt.is_pdu(as_pmt))
        self.assertTrue(pmt.equal(as_pmt, pmt.make_pdu({"seq": 1}, np.arange(3, dtype=np.uint8))))
        empty = gr.PDU()
        self.assertEqual((empty.meta, empty.data.tolist(), empty.data.dtype), ({}, [], np.uint8))
        self.assertTrue(pmt.equal(pmt.to_pmt(empty), pmt.make_pdu()))

    # PDU handlers

    def test_typed_pdu_handler(self):
        b = typed_pdus(2)
        self.assertEqual(spec_of(b, "pdus").text, "PDU[uint8, dict]")
        got = self.deliver(b, [pmt.make_pdu({"seq": 1}, b"ab"), pmt.make_pdu()], "pdus")
        self.assertEqual([(meta, data.tolist()) for meta, data in got], [({"seq": 1}, [97, 98]), ({}, [])])
        self.assertEqual(call(b, "pdus", pmt.make_pdu()), "returned")
        self.assertEqual(vars(typed_pdus.on_pdu), {"__gr_msg_ports__": ("pdus",),
                                                   "__gr_msg_convert__": {"pdus": "pdu"}})

        self.assertEqual(spec_of(data_typed_pdus(), "pdus").text, "PDU")
        self.assertEqual(spec_of(meta_typed_pdus(), "pdus").text, "PDU[any, dict[str, int]]")
        self.assertEqual(spec_of(untyped_pdus(), "pdus").text, "PDU")

    def test_typed_pdu_handler_refuses(self):
        b = typed_pdus(2)
        error = self.deliver_error(b, [pmt.make_pdu({"seq": 1}, b"ab"),
                                       pmt.make_pdu({}, np.zeros(2, np.float32))], "pdus")
        self.assertIs(type(error), gr.MessageTypeError)
        self.assertRegex(str(error), r"^typed_pdus\(\d+\): message port 'pdus', handler on_pdu: expected "
                                     r"PDU\[uint8, dict\], received a PDU with a numpy array of float32 as data$")
        self.assertEqual(len(b.got), 1)

        with self.assertRaisesRegex(gr.MessageTypeError, r"handler on_pdu: expected PDU\[uint8, dict\], "
                                                         r"received a PMT symbol"):
            call(b, "pdus", "x")
        b = meta_typed_pdus()
        with self.assertRaisesRegex(gr.MessageTypeError, r"handler on_pdu: metadata\['seq'\]: expected int, "
                                                         r"received str \('one'\)"):
            call(b, "pdus", pmt.make_pdu({"seq": "one"}, b"a"))
        with self.assertRaisesRegex(ValueError, r"handler on_pdu: the PDU can't be converted to Python values"):
            call(b, "pdus", pmt.cons(pmt.to_pmt({"a": bad_symbol()}), pmt.init_u8vector(1, [1])))

    def test_untyped_pdu_handler_is_unchanged(self):
        b = untyped_pdus()
        with self.assertRaises(TypeError) as raised:
            call(b, "pdus", "x")
        self.assertIs(type(raised.exception), TypeError)
        self.assertRegex(str(raised.exception), "a PDU is needed .*, not a PMT symbol")

    def test_pdu_annotations_that_are_no_pdu_parts(self):
        with self.assertRaisesRegex(TypeError, "wrong.on_pdu: the data of a PDU is a numpy array .*, "
                                               "which list is not"):
            class wrong(collector):
                @gr.pdu_handler("pdus")
                def on_pdu(self, meta, data: list):
                    pass
        with self.assertRaisesRegex(TypeError, "wrong_meta.on_pdu: the metadata of a PDU is a dict, "
                                               "which str is not"):
            class wrong_meta(collector):
                @gr.pdu_handler("pdus")
                def on_pdu(self, meta: str, data):
                    pass

    # with streams

    def test_stream_block(self):
        block = typed_gain()
        tb = gr.top_block()
        pub = publisher([2.0])
        src = stream_source(100000)
        snk = stream_sink()
        tb.connect(src, block, snk)
        tb.msg_connect(pub, "out", block, "gain")
        tb.start()
        arrived = block.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived)
        self.assertEqual(block.gain, 2.0)

    def test_error_attributes(self):
        error = gr.MessageTypeError("float", "str ('x')")
        self.assertEqual(str(error), "expected float, received str ('x')")
        inner = error.within("freq").within("Tune")
        self.assertEqual((inner.where, str(inner)), ("Tune.freq", "Tune.freq: expected float, received str ('x')"))
        item = error.within("[2]").within("gains")
        self.assertEqual(item.where, "gains[2]")
        whole = inner.with_context("blk(1): ")
        self.assertEqual(str(whole), "blk(1): Tune.freq: expected float, received str ('x')")
        self.assertEqual((whole.expected, whole.received), ("float", "str ('x')"))
        self.assertTrue(issubclass(gr.MessageTypeError, TypeError))


if __name__ == '__main__':
    gr_unittest.run(test_msg_handler_types)
