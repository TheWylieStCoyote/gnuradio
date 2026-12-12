#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import threading
import typing

import numpy as np
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import _msg_types

TIMEOUT = 10  # seconds; only reached when a message is lost


class detector(gr.basic_block):
    """ Output message ports with types, declared on the class """
    msg_outputs = {"detections": dict, "status": str, "level": typing.Optional[float], "anything": typing.Any}

    def __init__(self, to_send=()):
        gr.basic_block.__init__(self, "detector", None, None)
        self.to_send = to_send
        self.errors = []

    def start(self):
        for port, value in self.to_send:
            try:
                self.publish(port, value)
            except TypeError as error:
                self.errors.append(error)
        return True


class listed(gr.basic_block):
    """ Output message ports without types, as before """
    msg_outputs = ["out"]

    def __init__(self):
        gr.basic_block.__init__(self, "listed", None, None)


class by_hand(gr.basic_block):
    """ Registers its ports in __init__() """

    def __init__(self):
        gr.basic_block.__init__(self, "by_hand", None, None)
        self.message_port_register_out("status", type=str)
        self.message_port_register_out(pmt.intern("count"), type=int)
        self.message_port_register_out(port_id="taps", type=gr.Array[np.float32])
        self.message_port_register_out("plain")


class more_ports(detector):
    """ A list in a subclass adds ports and keeps the types of the base """
    msg_outputs = ["extra", "status"]


class other_types(detector):
    """ A mapping in a subclass gives the ports it names a new type """
    msg_outputs = {"status": int, "detections": typing.Any, "extra": bytes}


class sink(gr.basic_block):
    """ Keeps the messages that arrive, as PMTs, and tells when all did """

    def __init__(self, n):
        gr.basic_block.__init__(self, "sink", None, None)
        self.got = []
        self.expected = n
        self.done = threading.Event()

    @gr.msg_handler("in")
    def on_msg(self, msg):
        self.got.append(msg)
        if len(self.got) >= self.expected:
            self.done.set()


class adder(gr.basic_block):
    """ Adds up the numbers that arrive and tells when the sum is reached """

    def __init__(self, total):
        gr.basic_block.__init__(self, "adder", None, None)
        self.sum = 0
        self.total = total
        self.done = threading.Event()

    @gr.msg_handler("in")
    def on_msg(self, msg):
        self.sum += pmt.to_long(msg)
        if self.sum >= self.total:
            self.done.set()


class stream_source(gr.sync_block):
    """ A stream block that publishes from work(): the number of items of each call """
    msg_outputs = {"produced": int}

    def __init__(self, nitems):
        gr.sync_block.__init__(self, "stream_source", None, [np.float32])
        self.left = nitems

    def work(self, input_items, output_items):
        n = min(self.left, len(output_items[0]))
        if n == 0:
            return -1
        output_items[0][:n] = 1
        self.left -= n
        self.publish("produced", n)
        return n


class stream_sink(gr.sync_block):

    def __init__(self):
        gr.sync_block.__init__(self, "stream_sink", [np.float32], None)

    def work(self, input_items, output_items):
        return len(input_items[0])


def ports_out(block):
    return sorted(str(p) for p in pmt.to_python(block.message_ports_out()))


def type_of(block, port):
    spec = _msg_types.port_type(block, 'output', port)
    return None if spec is None else spec.text


class test_msg_output_types(gr_unittest.TestCase):

    def run_flowgraph(self, src, ports, expected):
        """ Run src with a sink on each of its ports; returns what the sinks got, as Python values """
        tb = gr.top_block()
        sinks = [sink(n) for n in expected]
        for port, snk in zip(ports, sinks):
            tb.msg_connect(src, port, snk, "in")
        tb.start()
        arrived = [snk.done.wait(TIMEOUT) for snk in sinks if snk.expected]
        tb.stop()
        tb.wait()
        self.assertTrue(all(arrived), "messages were not delivered: %r" % ([snk.got for snk in sinks],))
        return [[pmt.to_python(msg) for msg in snk.got] for snk in sinks]

    # declaring

    def test_mapping_declares_ports_and_types(self):
        b = detector()
        self.assertEqual(ports_out(b), ["anything", "detections", "level", "status"])
        self.assertEqual(type_of(b, "detections"), "dict")
        self.assertEqual(type_of(b, "status"), "str")
        self.assertEqual(type_of(b, "level"), "float | None")
        self.assertIsNone(type_of(b, "anything"))
        self.assertIsNone(type_of(b, "no such port"))
        # the attribute of the class is left as it is
        self.assertEqual(sorted(detector.msg_outputs), ["anything", "detections", "level", "status"])

    def test_list_is_unchanged(self):
        b = listed()
        self.assertEqual(ports_out(b), ["out"])
        self.assertIsNone(type_of(b, "out"))
        self.assertNotIn("_msg_output_types", vars(b))
        for value in (1, "a", {"k": 1}, [1.5], pmt.intern("x")):
            b.publish("out", value)
        with self.assertRaisesRegex(TypeError, "^publish\\(\\): None is not a message; use pmt.PMT_NIL"):
            b.publish("out", None)

    def test_inheritance(self):
        b = more_ports()
        self.assertEqual(ports_out(b), ["anything", "detections", "extra", "level", "status"])
        self.assertEqual(type_of(b, "status"), "str")
        self.assertIsNone(type_of(b, "extra"))

        b = other_types()
        self.assertEqual(ports_out(b), ["anything", "detections", "extra", "level", "status"])
        self.assertEqual(type_of(b, "status"), "int")
        self.assertIsNone(type_of(b, "detections"))
        self.assertEqual(type_of(b, "extra"), "bytes")
        self.assertEqual(type_of(b, "level"), "float | None")
        # and the base is as it was
        self.assertEqual(type_of(detector(), "status"), "str")

    def test_keys_that_are_symbols(self):
        class with_symbols(gr.basic_block):
            msg_outputs = {pmt.intern("a"): int, "b": str}

            def __init__(self):
                gr.basic_block.__init__(self, "with_symbols", None, None)

        b = with_symbols()
        self.assertEqual(ports_out(b), ["a", "b"])
        self.assertEqual(type_of(b, "a"), "int")

    def test_wrong_declarations(self):
        def block(outputs):
            return type("wrong", (gr.basic_block,), {
                "msg_outputs": outputs, "__init__": lambda self: gr.basic_block.__init__(self, "wrong", None, None)})

        with self.assertRaisesRegex(TypeError, "wrong.msg_outputs: the type of the message port 'out': "
                                               "Event can't be the type of a message"):
            block({"out": threading.Event})()
        with self.assertRaisesRegex(TypeError, "wrong.msg_outputs: the type of the message port 'out': "
                                               "float32 can't be the type of a message"):
            block({"out": "float32"})()
        with self.assertRaisesRegex(TypeError, "wrong.msg_outputs: the name of a message port must be a str, "
                                               "not int: 3"):
            block({3: float})()
        # as before
        with self.assertRaisesRegex(TypeError, "wrong.msg_outputs must be a list of names of message ports, "
                                               "not str"):
            block("out")()

    # registering by hand

    def test_register_with_type(self):
        b = by_hand()
        self.assertEqual(ports_out(b), ["count", "plain", "status", "taps"])
        self.assertEqual(type_of(b, "status"), "str")
        self.assertEqual(type_of(b, "count"), "int")
        self.assertEqual(type_of(b, "taps"), "array of float32")
        self.assertIsNone(type_of(b, "plain"))
        b.publish("count", 3)
        b.publish("taps", np.zeros(4, np.float32))
        with self.assertRaisesRegex(gr.MessageTypeError, r"^publish\(\): by_hand, message port 'count': "
                                                         r"expected int, received float \(3.5\)$"):
            b.publish("count", 3.5)
        with self.assertRaisesRegex(gr.MessageTypeError, "expected array of float32, received a numpy array of "
                                                         "float64"):
            b.publish("taps", np.zeros(4))

        # a port can be registered once, with or without type
        for kwargs in ({}, {"type": float}):
            with self.assertRaisesRegex(RuntimeError, "port already in use"):
                b.message_port_register_out("count", **kwargs)
        self.assertEqual(type_of(b, "count"), "int")
        b.message_port_register_out("free", type=typing.Any)
        self.assertIsNone(type_of(b, "free"))
        b.publish("free", "anything")
        # a type for a port that the class declares, which may be registered once more
        d = detector()
        d.message_port_register_out("status", type=int)
        self.assertEqual(type_of(d, "status"), "int")
        d.message_port_register_out("anything", type=None)
        self.assertEqual(type_of(d, "anything"), "None")

    def test_register_with_wrong_type(self):
        b = listed()
        with self.assertRaisesRegex(TypeError, "Event can't be the type of a message"):
            b.message_port_register_out("new", type=threading.Event)
        # nothing was registered
        self.assertEqual(ports_out(b), ["out"])
        # the errors of a call without type are those of the call with it
        with self.assertRaises(TypeError) as plain:
            b.message_port_register_out(3)
        with self.assertRaises(TypeError) as typed:
            b.message_port_register_out(3, type=int)
        self.assertEqual(str(typed.exception).split("Invoked with")[0], str(plain.exception).split("Invoked with")[0])

    # publishing

    def test_publish_in_flowgraph(self):
        src = detector([("detections", {"freq": 915e6, "snr": 12}),
                        ("status", "locked"),
                        ("level", 0.5), ("level", None), ("level", 2),
                        ("anything", [1, "a"]), ("anything", 3)])
        detections, status, level, anything = self.run_flowgraph(
            src, ["detections", "status", "level", "anything"], [1, 1, 3, 2])
        self.assertEqual(src.errors, [])
        self.assertEqual(detections, [{"freq": 915e6, "snr": 12}])
        self.assertEqual(status, ["locked"])
        self.assertEqual(level, [0.5, None, 2])
        self.assertEqual(anything, [[1, "a"], 3])

    def test_wrong_value_is_not_sent(self):
        src = detector([("status", 3), ("status", "first"), ("detections", "none"), ("status", None),
                        ("level", "high"), ("status", "last")])
        status, detections, level = self.run_flowgraph(src, ["status", "detections", "level"], [2, 0, 0])
        self.assertEqual(status, ["first", "last"])
        self.assertEqual((detections, level), ([], []))
        self.assertEqual([str(error) for error in src.errors], [
            "publish(): detector, message port 'status': expected str, received int (3)",
            "publish(): detector, message port 'detections': expected dict, received str ('none')",
            "publish(): detector, message port 'status': expected str, received None",
            "publish(): detector, message port 'level': expected float | None, received str ('high')"])
        for error in src.errors:
            self.assertIs(type(error), gr.MessageTypeError)
            self.assertIsNone(error.__cause__)
        self.assertEqual((src.errors[0].expected, src.errors[0].received), ("str", "int (3)"))

    def test_publish_pmt(self):
        b = detector()
        b.publish("status", pmt.intern("locked"))
        b.publish("detections", pmt.to_pmt({"a": 1}))
        b.publish("detections", pmt.make_dict())
        b.publish("level", pmt.PMT_NIL)
        b.publish(pmt.intern("level"), pmt.from_double(1.5))
        with self.assertRaisesRegex(gr.MessageTypeError, r"^publish\(\): detector, message port 'status': "
                                                         r"expected str, received int \(3\)$"):
            b.publish("status", pmt.from_long(3))
        with self.assertRaisesRegex(gr.MessageTypeError, r"expected dict, received str \('x'\)"):
            b.publish(pmt.intern("detections"), pmt.intern("x"))
        # a PMT that has no Python value is of no type
        not_utf8 = pmt.deserialize_str(pmt.serialize_str(pmt.intern("ab"))[:-2] + b'\xff\xfe')
        with self.assertRaisesRegex(gr.MessageTypeError, "message port 'status': expected str, received a PMT symbol"):
            b.publish("status", not_utf8)
        # message_port_pub() checks nothing
        b.message_port_pub("status", 3)
        b.message_port_pub("status", pmt.from_long(3))

    def test_errors_as_before(self):
        b = detector()
        with self.assertRaisesRegex(RuntimeError, r"publish\(\): detector has no output message port 'nope'; "
                                                  "registered output message ports: 'anything', 'detections', "
                                                  "'level', 'status'"):
            b.publish("nope", 1)
        with self.assertRaisesRegex(TypeError, r"publish\(\): the port must be a str or a symbol PMT, not int"):
            b.publish(3, "x")
        with self.assertRaisesRegex(TypeError, r"^publish\(\): None is not a message; use pmt.PMT_NIL"):
            b.publish("anything", None)
        with self.assertRaisesRegex(TypeError, r"^publish\(\): can't convert the object for port 'anything'"):
            b.publish("anything", object())
        # what is of the declared type and still can't be converted
        with self.assertRaisesRegex(TypeError, r"^publish\(\): can't convert the dict for port 'detections'"):
            b.publish("detections", {"k": object()})

    def test_values_of_the_types(self):
        class typed(gr.basic_block):
            msg_outputs = {"pdu": gr.PDU[np.uint8], "data": bytes, "gains": typing.List[float],
                           "nothing": None, "small": np.int8, "pair": typing.Tuple[int, str]}

            def __init__(self):
                gr.basic_block.__init__(self, "typed", None, None)

        b = typed()
        b.publish("pdu", gr.PDU({"seq": 1}, np.zeros(2, np.uint8)))
        b.publish("pdu", ({"seq": 1}, b"ab"))
        b.publish("pdu", pmt.make_pdu())
        b.publish("data", b"ab")
        b.publish("gains", [1.0, 2])
        b.publish("nothing", None)
        b.publish("nothing", pmt.PMT_NIL)
        b.publish("small", 100)
        b.publish("pair", (1, "a"))
        for port, value, text in (
                ("pdu", gr.PDU({}, np.zeros(2, np.float32)),
                 r"expected PDU\[uint8\], received a PDU with a numpy array of float32 as data"),
                ("pdu", pmt.make_pdu({}, np.zeros(2, np.float32)), r"expected PDU\[uint8\], received a PDU with"),
                ("pdu", {"seq": 1}, r"expected PDU\[uint8\], received a dict with the keys 'seq'"),
                ("pdu", ("meta", b"ab"), r"expected PDU\[uint8\], received tuple"),
                ("data", "ab", "expected bytes, received str"),
                ("gains", [1.0, "x"], r"\[1\]: expected float, received str \('x'\)"),
                ("gains", (1.0,), r"expected list\[float\], received tuple"),
                ("nothing", 0, r"expected None, received int \(0\)"),
                ("small", 1000, r"expected numpy.int8, received int \(1000\)"),
                ("pair", (1, 2), r"\[1\]: expected str, received int \(2\)")):
            with self.assertRaisesRegex(gr.MessageTypeError,
                                        r"^publish\(\): typed, message port '%s': %s" % (port, text)):
                b.publish(port, value)

    def test_publish_from_work(self):
        src = stream_source(5000)
        snk = stream_sink()
        counts = adder(5000)
        tb = gr.top_block()
        tb.connect(src, snk)
        tb.msg_connect(src, "produced", counts, "in")
        tb.start()
        arrived = counts.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived)
        self.assertEqual((src.left, counts.sum), (0, 5000))


if __name__ == '__main__':
    gr_unittest.run(test_msg_output_types)
