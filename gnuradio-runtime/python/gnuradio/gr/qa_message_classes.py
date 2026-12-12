#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import dataclasses
import threading
import typing

import numpy as np
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import _msg_types

TIMEOUT = 10  # seconds; only reached when a message is lost
TypedDict = getattr(typing, "TypedDict", None)  # Python 3.8


@gr.message_class
class Tune:
    freq: float
    gain: float = 0.0


@gr.message_class(forbid_extra=True, frozen=True)
class Strict:
    name: str
    level: int = 1


@gr.message_class
class Burst:
    """ Fields of many types, one of them a message class """
    tune: Tune
    samples: gr.Array[np.complex64]
    tags: typing.List[str] = dataclasses.field(default_factory=list)
    label: typing.Optional[str] = None
    payload: bytes = b""
    extra: typing.Any = None
    count: "int" = 0


@gr.message_class
class Node:
    """ Refers to itself, by name """
    value: int
    next: typing.Optional["Node"] = None


@gr.message_class
class Link:
    """ Refers to itself, and has the fields of Node """
    value: int
    next: typing.Optional["Link"] = None
    weight: float = 1.0


@gr.message_class
class TextLink:
    value: int
    next: typing.Optional["TextLink"] = None
    weight: str = ""


@gr.message_class
class Positive:
    value: float

    def __post_init__(self):
        if self.value <= 0:
            raise ValueError("value must be positive")


@gr.message_class
class Fine(Tune):
    """ A message class that adds a field to another """
    step: float = 1.0


class Coarse(Tune):
    """ A subclass that is not decorated: the same message """

    def doubled(self):
        return 2 * self.freq


@dataclasses.dataclass
class Plain:
    freq: float


if TypedDict is not None:
    class Detection(TypedDict):
        freq: float
        snr: float

    class Partial(TypedDict, total=False):
        freq: float
        note: str


class controller(gr.basic_block):
    """ Publishes message classes when the flowgraph starts """
    msg_outputs = {"cmd": Tune, "burst": Burst, "untyped": typing.Any, "as_dict": dict}

    def __init__(self, to_send=()):
        gr.basic_block.__init__(self, "controller", None, None)
        self.to_send = to_send

    def start(self):
        for port, value in self.to_send:
            self.publish(port, value)
        return True


class radio(gr.basic_block):
    """ Receives message classes """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "radio", None, None)
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()

    @gr.msg_handler("cmd")
    def retune(self, cmd: Tune):
        self.collect(cmd)

    @gr.msg_handler("strict")
    def on_strict(self, msg: Strict):
        self.collect(msg)

    @gr.msg_handler("burst")
    def on_burst(self, burst: Burst):
        self.collect(burst)

    @gr.msg_handler("maybe")
    def on_maybe(self, cmd: typing.Optional[Tune]):
        self.collect(cmd)

    @gr.msg_handler("raw")
    def on_raw(self, msg):
        self.collect(msg)

    @gr.msg_handler("dict")
    def on_dict(self, value: dict):
        self.collect(value)

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta: Tune, data: gr.Array[np.uint8]):
        self.collect((meta, data.tolist()))


def call(block, port, message):
    """ What C++ does with a message for a port of block """
    return block.msg_handlers[pmt.intern(port)](pmt.to_pmt(message))


def compatible(source, destination):
    return _msg_types.compatible(_msg_types.port_spec(source), _msg_types.port_spec(destination))


class test_message_classes(gr_unittest.TestCase):

    def run_flowgraph(self, src, dst, connections):
        tb = gr.top_block()
        for out, port in connections:
            tb.msg_connect(src, out, dst, port)
        tb.start()
        arrived = dst.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, "messages were not delivered: got %r" % (dst.got,))
        return dst.got

    # the class

    def test_is_a_dataclass(self):
        self.assertTrue(dataclasses.is_dataclass(Tune))
        tune = Tune(915e6)
        self.assertEqual((tune.freq, tune.gain), (915e6, 0.0))
        self.assertEqual(tune, Tune(freq=915e6, gain=0.0))
        self.assertEqual(repr(tune), "Tune(freq=915000000.0, gain=0.0)")
        self.assertEqual([field.name for field in dataclasses.fields(Tune)], ["freq", "gain"])
        self.assertEqual(Tune.__name__, "Tune")
        # the options of dataclasses.dataclass
        strict = Strict("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            strict.name = "b"
        self.assertEqual(hash(strict), hash(Strict("a")))

    def test_to_and_from_pmt(self):
        tune = Tune(915e6, 10.0)
        as_pmt = tune.to_pmt()
        self.assertTrue(pmt.is_dict(as_pmt))
        self.assertTrue(pmt.equal(as_pmt, pmt.to_pmt({"freq": 915e6, "gain": 10.0})))
        # the keys are symbols
        self.assertTrue(pmt.equal(pmt.dict_ref(as_pmt, pmt.intern("freq"), pmt.PMT_NIL), pmt.from_double(915e6)))
        self.assertEqual(Tune.from_pmt(as_pmt), tune)
        self.assertIsInstance(Tune.from_pmt(as_pmt), Tune)
        # pmt.to_pmt() converts an instance, also inside of other values
        self.assertTrue(pmt.equal(pmt.to_pmt(tune), as_pmt))
        self.assertEqual(pmt.to_python(pmt.to_pmt([tune, {"t": tune}])),
                         [{"freq": 915e6, "gain": 10.0}, {"t": {"freq": 915e6, "gain": 10.0}}])
        # a dict from elsewhere, and a Python dict
        self.assertEqual(Tune.from_pmt(pmt.to_pmt({"freq": 1.0})), Tune(1.0, 0.0))
        self.assertEqual(Tune.from_pmt({"freq": 1, "gain": 2}), Tune(1, 2))
        self.assertEqual(Tune.from_pmt(tune), tune)

    def test_decorator_arguments(self):
        with self.assertRaisesRegex(TypeError, "gr.message_class decorates a class, not int"):
            gr.message_class(3)
        with self.assertRaisesRegex(TypeError, "forbid_extra must be True or False"):
            gr.message_class(forbid_extra=1)
        with self.assertRaises(TypeError):
            gr.message_class(no_such_option=True)(type("X", (), {}))

        # a class that is a dataclass already is taken as it is
        @gr.message_class
        @dataclasses.dataclass(order=True)
        class Already:
            n: int = 0

        self.assertTrue(Already(1) < Already(2))
        self.assertEqual(Already.from_pmt(Already(3).to_pmt()), Already(3))
        with self.assertRaisesRegex(TypeError, "Twice is a dataclass already: give frozen to "
                                               r"dataclasses.dataclass\(\)"):
            @gr.message_class(frozen=True)
            @dataclasses.dataclass
            class Twice:
                n: int = 0

        # methods of the class with these names are kept
        @gr.message_class
        class Own:
            n: int = 0

            def to_pmt(self):
                return "mine"

        self.assertEqual(Own().to_pmt(), "mine")
        self.assertEqual(Own.from_pmt({"n": 2}), Own(2))

    # receiving

    def test_received_fields(self):
        b = radio()
        call(b, "cmd", {"freq": 915e6, "gain": 3.0})
        call(b, "cmd", {"freq": 100})                       # a default, and an int for a float
        call(b, "cmd", {"freq": 1.0, "bandwidth": 2e6})     # a key that is no field is ignored
        self.assertEqual(b.got, [Tune(915e6, 3.0), Tune(100, 0.0), Tune(1.0, 0.0)])
        self.assertTrue(all(type(item) is Tune for item in b.got))

    def test_received_errors(self):
        b = radio()
        prefix = r"^radio\(\d+\): message port 'cmd', handler retune: "
        for message, text in (
                ({"gain": 1.0}, "Tune: the field 'freq' is missing in a dict with the keys 'gain'$"),
                (pmt.make_dict(), "Tune: the field 'freq' is missing in a dict with no keys$"),
                ({"freq": "fast"}, r"Tune.freq: expected float, received str \('fast'\)$"),
                ({"freq": 1.0, "gain": None}, r"Tune.gain: expected float, received None$"),
                (915e6, r"expected Tune, received float \(915000000.0\)$"),
                ("tune", r"expected Tune, received str \('tune'\)$"),
                ([1.0, 2.0], r"expected Tune, received list"),
                ({1: 2}, "Tune: the field 'freq' is missing in a dict with the keys 1$")):
            with self.assertRaisesRegex(gr.MessageTypeError, prefix + text):
                call(b, "cmd", message)
        self.assertEqual(b.got, [])

        error = None
        try:
            call(b, "cmd", {"freq": "fast"})
        except gr.MessageTypeError as raised:
            error = raised
        self.assertEqual((error.where, error.expected, error.received), ("Tune.freq", "float", "str ('fast')"))

    def test_forbid_extra(self):
        b = radio()
        call(b, "strict", {"name": "a"})
        call(b, "strict", {"name": "b", "level": 2})
        self.assertEqual(b.got, [Strict("a", 1), Strict("b", 2)])
        with self.assertRaisesRegex(gr.MessageTypeError, "handler on_strict: Strict: this is not a field of "
                                                         "Strict: 'colour'$"):
            call(b, "strict", {"name": "a", "colour": "red"})
        with self.assertRaisesRegex(gr.MessageTypeError, "Strict: these are not a field of Strict: "):
            call(b, "strict", {"name": "a", "colour": "red", "size": 3})

    def test_error_of_the_class(self):
        self.assertEqual(Positive.from_pmt({"value": 2.0}), Positive(2.0))
        with self.assertRaisesRegex(gr.MessageTypeError, "^Positive: ValueError: value must be positive$") as raised:
            Positive.from_pmt({"value": -1.0})
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_optional_message(self):
        b = radio()
        call(b, "maybe", pmt.PMT_NIL)
        call(b, "maybe", {"freq": 2.0})
        self.assertEqual(b.got, [None, Tune(2.0)])

    def test_field_types_and_nesting(self):
        burst = Burst(Tune(915e6, 2.0), np.arange(3, dtype=np.complex64), ["a", "b"], "first", b"\x01\x02",
                      {"k": [1]}, 7)
        as_pmt = burst.to_pmt()
        self.assertEqual(sorted(pmt.to_python(as_pmt)), ["count", "extra", "label", "payload", "samples", "tags",
                                                         "tune"])
        self.assertTrue(pmt.is_dict(pmt.dict_ref(as_pmt, pmt.intern("tune"), pmt.PMT_NIL)))
        self.assertTrue(pmt.is_c32vector(pmt.dict_ref(as_pmt, pmt.intern("samples"), pmt.PMT_NIL)))
        self.assertTrue(pmt.is_u8vector(pmt.dict_ref(as_pmt, pmt.intern("payload"), pmt.PMT_NIL)))
        back = Burst.from_pmt(as_pmt)
        self.assertEqual(back.tune, Tune(915e6, 2.0))
        self.assertIsInstance(back.tune, Tune)
        self.assertEqual((back.samples.dtype, back.samples.tolist()), (np.complex64, [0, 1, 2]))
        self.assertEqual((back.tags, back.label, back.payload, back.extra, back.count),
                         (["a", "b"], "first", b"\x01\x02", {"k": [1]}, 7))
        # the defaults; None is sent as the null PMT
        small = Burst.from_pmt(Burst(Tune(1.0), np.zeros(0, np.complex64)).to_pmt())
        self.assertEqual((small.tags, small.label, small.payload, small.extra, small.count), ([], None, b"", None, 0))
        self.assertEqual(Burst.from_pmt({"tune": {"freq": 1.0}, "samples": np.zeros(1, np.complex64)}).tune,
                         Tune(1.0))

        for message, text in (
                ({"tune": {"gain": 1.0}, "samples": np.zeros(1, np.complex64)},
                 "^Burst.tune: the field 'freq' is missing in a dict with the keys 'gain'$"),
                ({"tune": {"freq": "x"}, "samples": np.zeros(1, np.complex64)},
                 r"^Burst.tune.freq: expected float, received str \('x'\)$"),
                ({"tune": {"freq": 1.0}, "samples": np.zeros(1, np.float32)},
                 "^Burst.samples: expected array of complex64, received a numpy array of float32$"),
                ({"tune": {"freq": 1.0}, "samples": np.zeros(1, np.complex64), "tags": ["a", 2]},
                 r"^Burst.tags\[1\]: expected str, received int \(2\)$"),
                ({"tune": 3, "samples": np.zeros(1, np.complex64)},
                 r"^Burst.tune: expected Tune, received int \(3\)$")):
            with self.assertRaisesRegex(gr.MessageTypeError, text):
                Burst.from_pmt(message)

    def test_class_that_refers_to_itself(self):
        chain = Node(1, Node(2, Node(3)))
        self.assertEqual(pmt.to_python(chain.to_pmt()),
                         {"value": 1, "next": {"value": 2, "next": {"value": 3, "next": None}}})
        self.assertEqual(Node.from_pmt(chain.to_pmt()), chain)
        with self.assertRaisesRegex(gr.MessageTypeError, r"^Node.next.next.value: expected int, received str \('x'\)$"):
            Node.from_pmt({"value": 1, "next": {"value": 2, "next": {"value": "x"}}})

    def test_subclasses(self):
        fine = Fine(1.0, 2.0, 0.5)
        self.assertEqual(pmt.to_python(fine.to_pmt()), {"freq": 1.0, "gain": 2.0, "step": 0.5})
        self.assertEqual(Fine.from_pmt({"freq": 1.0}), Fine(1.0, 0.0, 1.0))
        self.assertEqual(_msg_types.compile_type(Fine).text, "Fine")
        # a subclass that is not decorated is the same message, as that class
        coarse = Coarse.from_pmt({"freq": 2.0})
        self.assertIs(type(coarse), Coarse)
        self.assertEqual(coarse.doubled(), 4.0)
        self.assertEqual(pmt.to_python(coarse.to_pmt()), {"freq": 2.0, "gain": 0.0})
        # where the base is declared, an instance of a subclass is sent whole
        b = controller()
        b.publish("cmd", fine)
        self.assertEqual(_msg_types.compile_type(Tune).encode(fine), {"freq": 1.0, "gain": 2.0, "step": 0.5})

    # sending

    def test_publish_and_receive_in_flowgraph(self):
        burst = Burst(Tune(2.0), np.ones(2, np.complex64), ["x"])
        src = controller([("cmd", Tune(freq=915e6)), ("cmd", {"freq": 1.0, "gain": 2.0}),
                          ("untyped", Tune(3.0, 4.0)), ("burst", burst)])
        dst = radio(6)
        got = self.run_flowgraph(src, dst, [("cmd", "cmd"), ("cmd", "raw"), ("untyped", "cmd"), ("burst", "burst")])
        instances = [item for item in got if isinstance(item, Tune)]
        self.assertEqual(sorted(instances, key=lambda tune: tune.freq), [Tune(1.0, 2.0), Tune(3.0, 4.0), Tune(915e6)])
        # what a handler of PMTs, or a C++ block, sees: a dict
        raw = sorted((pmt.to_python(item) for item in got if isinstance(item, pmt.pmt_base)),
                     key=lambda item: item["freq"])
        self.assertEqual(raw, [{"freq": 1.0, "gain": 2.0}, {"freq": 915e6, "gain": 0.0}])
        received, = [item for item in got if isinstance(item, Burst)]
        self.assertEqual((received.tune, received.samples.tolist(), received.tags), (Tune(2.0), [1, 1], ["x"]))

    def test_publish_checks(self):
        b = controller()
        prefix = r"^publish\(\): controller, message port 'cmd': "
        for value, text in ((Tune("fast"), r"Tune.freq: expected float, received str \('fast'\)$"),
                            ({"gain": 1.0}, "Tune: the field 'freq' is missing in a dict with the keys 'gain'$"),
                            (915e6, r"expected Tune, received float \(915000000.0\)$"),
                            (Strict("a"), r"expected Tune, received Strict \(Strict\(name='a', level=1\)\)$"),
                            (Plain(1.0), r"expected Tune, received Plain \(Plain\(freq=1.0\)\)$"),
                            (pmt.to_pmt({"freq": "x"}), r"Tune.freq: expected float, received str \('x'\)$"),
                            (None, "expected Tune, received None$")):
            with self.assertRaisesRegex(gr.MessageTypeError, prefix + text):
                b.publish("cmd", value)
        # what fits
        b.publish("cmd", Tune(1.0))
        b.publish("cmd", {"freq": 1.0})
        b.publish("cmd", pmt.to_pmt({"freq": 1.0, "other": "x"}))
        b.publish("as_dict", {"freq": 1.0})
        # a message class on a port without type is converted, and checked against itself
        b.publish("untyped", Tune(1.0))
        with self.assertRaisesRegex(TypeError, r"publish\(\): can't convert the Tune for port 'untyped' to a PMT: "
                                               r"Tune.freq: expected float, received str \('fast'\)"):
            b.publish("untyped", Tune("fast"))
        with self.assertRaisesRegex(gr.MessageTypeError, r"^Tune.freq: expected float, received str \('fast'\)$"):
            Tune("fast").to_pmt()

    def test_plain_dataclass_is_no_message_type(self):
        text = ("Plain is a dataclass and no message class: decorate it with @gr.message_class, above "
                "@dataclasses.dataclass or in place of it")
        with self.assertRaisesRegex(TypeError, "wrong.on_msg: " + text):
            class wrong(gr.basic_block):
                @gr.msg_handler("in")
                def on_msg(self, msg: Plain):
                    pass
        with self.assertRaisesRegex(TypeError, "the type of the message port 'out': " + text):
            type("wrong_out", (gr.basic_block,), {
                "msg_outputs": {"out": Plain},
                "__init__": lambda self: gr.basic_block.__init__(self, "wrong_out", None, None)})()
        # and is converted no more than it was
        with self.assertRaises(ValueError):
            pmt.to_pmt(Plain(1.0))

    def test_field_that_is_no_message_type(self):
        @gr.message_class
        class Wrong:
            event: threading.Event = None

        with self.assertRaisesRegex(TypeError, "Wrong.event: Event can't be the type of a message"):
            Wrong().to_pmt()

        @gr.message_class
        class Unresolved:
            other: "NoSuchClass" = None

        with self.assertRaisesRegex(TypeError, r"Unresolved.other: can't tell what the annotation 'NoSuchClass' "
                                               r"means \(NameError"):
            Unresolved.from_pmt({})
        with self.assertRaisesRegex(TypeError, "uses.on_msg: .*Unresolved.other: can't tell what the annotation"):
            class uses(gr.basic_block):
                @gr.msg_handler("in")
                def on_msg(self, msg: Unresolved):
                    pass

    # ports

    def test_ports_and_connections(self):
        src = controller()
        dst = radio()
        outputs = gr.message_ports(src).outputs
        inputs = gr.message_ports(dst).inputs
        self.assertIs(outputs["cmd"].type, Tune)
        self.assertIs(inputs["cmd"].type, Tune)
        self.assertEqual(repr(inputs["cmd"]), "<gr.message_port input 'cmd' of radio 'radio': Tune>")
        self.assertEqual(repr(inputs["maybe"]), "<gr.message_port input 'maybe' of radio 'radio': Tune | None>")
        self.assertEqual(repr(inputs["pdus"]), "<gr.message_port input 'pdus' of radio 'radio': PDU[uint8, Tune]>")

        tb = gr.top_block()
        tb.msg_connect(src, "cmd", dst, "cmd")
        tb.msg_connect(src, "cmd", dst, "dict")         # a message class is a dict
        tb.msg_connect(src, "as_dict", dst, "cmd")      # and a dict may be one
        tb.msg_connect(src, "cmd", dst, "maybe")
        with self.assertRaisesRegex(gr.MessageTypeError, "the message port 'cmd' of controller 'controller' sends "
                                                         "Tune, and the message port 'burst' of radio 'radio' "
                                                         "takes Burst"):
            tb.msg_connect(src, "cmd", dst, "burst")
        with self.assertRaisesRegex(gr.MessageTypeError, "sends Tune, and the message port 'strict' of radio "
                                                         "'radio' takes Strict"):
            tb.msg_connect(src, "cmd", dst, "strict")

    def test_compatible(self):
        @gr.message_class
        class Freq:
            freq: float

        @gr.message_class
        class FreqText:
            freq: str

        @gr.message_class(forbid_extra=True)
        class OnlyFreq:
            freq: float

        for source, destination, expected in (
                (Tune, Tune, True), (Tune, dict, True), (dict, Tune, True), (Tune, float, False),
                (float, Tune, False), (Tune, typing.Dict[str, float], True), (Tune, typing.Dict[str, str], False),
                (Tune, typing.Dict[int, float], False), (typing.Dict[str, str], Tune, True),
                (Tune, Freq, True),             # freq is there, gain is ignored
                (Freq, Tune, True),             # gain has a default
                (Tune, FreqText, False),        # the types of freq differ
                (Tune, Burst, False),           # the fields tune and samples are not sent
                (Tune, OnlyFreq, True),         # gain has a default and need not be sent ...
                (Fine, Tune, True), (Tune, Fine, True),
                (Tune, typing.Optional[Tune], True), (typing.Optional[Tune], Tune, True),
                (None, Tune, False),            # an empty dict lacks freq
                (Node, Node, True), (Node, Link, True), (Link, Node, True), (Link, TextLink, False),
                (typing.List[Node], typing.List[Link], True),
                (Tune, gr.PDU, False), (gr.PDU[np.uint8, Tune], gr.PDU[np.uint8, Freq], True),
                (gr.PDU[np.uint8, Tune], gr.PDU[np.uint8, Burst], False)):
            self.assertIs(compatible(source, destination), expected,
                          "%s to %s" % (_msg_types.type_text(source), _msg_types.type_text(destination)))

    def test_pdu_with_message_class_as_metadata(self):
        b = radio()
        self.assertEqual(_msg_types.port_type(b, 'input', "pdus").text, "PDU[uint8, Tune]")
        call(b, "pdus", pmt.make_pdu({"freq": 2.0, "gain": 1.0}, b"ab"))
        self.assertEqual(b.got, [(Tune(2.0, 1.0), [97, 98])])
        with self.assertRaisesRegex(gr.MessageTypeError, "handler on_pdu: metadata.Tune: the field 'freq' is "
                                                         "missing in a dict with no keys"):
            call(b, "pdus", pmt.make_pdu({}, b"ab"))
        # sent with the instance as metadata
        self.assertEqual(pmt.to_python(pmt.car(pmt.to_pmt(gr.PDU(Tune(1.0), np.zeros(1, np.uint8))))),
                         {"freq": 1.0, "gain": 0.0})

    # TypedDict

    @gr_unittest.skipIf(TypedDict is None, "typing.TypedDict needs Python 3.8")
    def test_typeddict(self):
        class finder(gr.basic_block):
            msg_outputs = {"found": Detection}

            def __init__(self):
                gr.basic_block.__init__(self, "finder", None, None)
                self.got = []

            @gr.msg_handler("in")
            def on_detection(self, detection: Detection):
                self.got.append(detection)

            @gr.msg_handler("partial")
            def on_partial(self, partial: Partial):
                self.got.append(partial)

        b = finder()
        self.assertIs(gr.message_ports(b).inputs["in"].type, Detection)
        self.assertEqual(_msg_types.port_type(b, 'input', "in").text, "Detection")
        # the handler gets a dict; keys that are not declared stay in it
        call(b, "in", {"freq": 1.0, "snr": 3, "other": "x"})
        call(b, "partial", {"note": "n"})
        call(b, "partial", pmt.make_dict())
        self.assertEqual(b.got, [{"freq": 1.0, "snr": 3, "other": "x"}, {"note": "n"}, {}])
        self.assertTrue(all(type(item) is dict for item in b.got))
        for port, message, text in (
                ("in", {"freq": 1.0}, "Detection: the field 'snr' is missing in a dict with the keys 'freq'"),
                ("in", {"freq": 1.0, "snr": "high"}, r"Detection.snr: expected float, received str \('high'\)"),
                ("in", 3.0, r"expected Detection, received float \(3.0\)"),
                ("partial", {"note": 3}, r"Partial.note: expected str, received int \(3\)")):
            with self.assertRaisesRegex(gr.MessageTypeError, text):
                call(b, port, message)

        b.publish("found", {"freq": 1.0, "snr": 2.0})
        b.publish("found", Detection(freq=1.0, snr=2.0))
        with self.assertRaisesRegex(gr.MessageTypeError, r"^publish\(\): finder, message port 'found': "
                                                         "Detection: the field 'snr' is missing"):
            b.publish("found", {"freq": 1.0})

        for source, destination, expected in ((Detection, Detection, True), (Detection, dict, True),
                                              (dict, Detection, True), (Detection, Tune, True),
                                              (Tune, Detection, False), (Detection, Partial, True),
                                              (Partial, Detection, False), (Detection, str, False)):
            self.assertIs(compatible(source, destination), expected,
                          "%s to %s" % (_msg_types.type_text(source), _msg_types.type_text(destination)))


if __name__ == '__main__':
    gr_unittest.run(test_message_classes)
