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

TIMEOUT = 10  # seconds; only reached when a message is lost


class detector(gr.basic_block):
    """ Typed and untyped output message ports; publishes when the flowgraph starts """
    msg_outputs = {"detections": dict, "status": str, "level": typing.Optional[float], "anything": typing.Any}

    def __init__(self, to_send=()):
        gr.basic_block.__init__(self, "detector", None, None)
        self.message_port_register_out("by_hand")
        self.message_port_register_out("count", type=int)
        self.to_send = to_send

    def start(self):
        for port, value in self.to_send:
            self.publish(port, value)
        return True


class tuner(gr.basic_block):
    """ Typed and untyped input message ports; keeps what arrives """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "tuner", None, None)
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()

    @gr.msg_handler("freq")
    def set_freq(self, freq: float):
        self.collect(("freq", freq))

    @gr.msg_handler("name")
    def set_name(self, name: str):
        self.collect(("name", name))

    @gr.msg_handler("config")
    def set_config(self, config: typing.Dict[str, float]):
        self.collect(("config", config))

    @gr.msg_handler("raw")
    def on_raw(self, msg):
        self.collect(("raw", pmt.to_python(msg)))

    @gr.msg_handler("value", convert=True)
    def on_value(self, value):
        self.collect(("value", value))

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data: gr.Array[np.uint8]):
        self.collect(("pdu", meta, data.tolist()))


class radio(gr.hier_block2):
    """ A hier block with message ports, some with a type, that lead to a tuner inside """

    def __init__(self, n=0):
        gr.hier_block2.__init__(self, "radio", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
        self.tuner = tuner(n)
        self.detector = detector([("status", "inside")])
        self.message_port_register_hier_in("freq", type=float)
        self.message_port_register_hier_in("untyped")
        self.message_port_register_hier_out("status", type=str)
        self.message_port_register_hier_out("other")
        self.msg_connect(self, "freq", self.tuner, "freq")
        self.msg_connect(self, "untyped", self.tuner, "name")
        self.msg_connect(self.detector, "status", self, "status")
        self.msg_connect(self.detector, "by_hand", self, "other")


def names(ports):
    return [port.name for port in ports]


class test_message_ports(gr_unittest.TestCase):

    # the ports of a block

    def test_ports_of_a_python_block(self):
        b = tuner()
        ports = gr.message_ports(b)
        inputs, outputs = ports
        self.assertIs(ports.inputs, inputs)
        self.assertIs(ports.outputs, outputs)
        self.assertEqual(len(ports), 2)
        self.assertIsInstance(inputs, tuple)
        self.assertEqual(outputs, ())
        self.assertEqual(names(inputs), ["config", "freq", "name", "pdus", "raw", "system", "value"])
        self.assertEqual(inputs.names(), ("config", "freq", "name", "pdus", "raw", "system", "value"))
        self.assertEqual([port.type for port in inputs],
                         [typing.Dict[str, float], float, str, gr.PDU[np.uint8], None, None, None])
        for port in inputs:
            self.assertIsInstance(port, gr.message_port)
            self.assertIs(port.block, b)
            self.assertEqual(port.direction, "input")
        self.assertIs(inputs["freq"], inputs[1])
        self.assertEqual(inputs["freq"].type, float)
        with self.assertRaises(KeyError):
            inputs["nope"]

        d = detector()
        inputs, outputs = gr.message_ports(d)
        self.assertEqual(names(inputs), ["system"])
        self.assertEqual(names(outputs), ["anything", "by_hand", "count", "detections", "level", "status"])
        self.assertEqual([port.type for port in outputs], [None, None, int, dict, typing.Optional[float], str])
        self.assertEqual({port.direction for port in outputs}, {"output"})

    def test_repr(self):
        ports = gr.message_ports(tuner())
        self.assertEqual(repr(ports.inputs["freq"]), "<gr.message_port input 'freq' of tuner 'tuner': float>")
        self.assertEqual(repr(ports.inputs["raw"]), "<gr.message_port input 'raw' of tuner 'tuner': unknown>")
        self.assertEqual(repr(ports.inputs["config"]),
                         "<gr.message_port input 'config' of tuner 'tuner': dict[str, float]>")
        self.assertEqual(repr(ports.inputs["pdus"]), "<gr.message_port input 'pdus' of tuner 'tuner': PDU[uint8]>")
        outputs = gr.message_ports(detector()).outputs
        self.assertEqual(repr(outputs["level"]),
                         "<gr.message_port output 'level' of detector 'detector': float | None>")

    def test_equality(self):
        b = tuner()
        first = gr.message_ports(b).inputs
        second = gr.message_ports(b).inputs
        self.assertEqual(first, second)
        self.assertEqual(hash(first["freq"]), hash(second["freq"]))
        self.assertNotEqual(first["freq"], first["name"])
        self.assertNotEqual(first["freq"], gr.message_ports(tuner()).inputs["freq"])
        self.assertNotEqual(first["freq"], "freq")
        self.assertEqual(len({first["freq"], second["freq"], first["name"]}), 2)
        with self.assertRaises(AttributeError):
            first["freq"].type = int

    def test_ports_of_a_cpp_block(self):
        # what to_basic_block() returns is the C++ block, which knows of no types
        b = tuner()
        inputs, outputs = gr.message_ports(b.to_basic_block())
        self.assertEqual(names(inputs), ["config", "freq", "name", "pdus", "raw", "system", "value"])
        self.assertEqual({port.type for port in inputs}, {None})
        self.assertEqual(repr(inputs["freq"]), "<gr.message_port input 'freq' of block_gateway 'tuner': unknown>")

    def test_ports_of_hier_blocks(self):
        h = radio()
        inputs, outputs = gr.message_ports(h)
        self.assertEqual(names(inputs), ["freq", "untyped"])
        self.assertEqual(names(outputs), ["other", "status"])
        self.assertEqual([port.type for port in inputs], [float, None])
        self.assertEqual([port.type for port in outputs], [None, str])
        self.assertEqual(repr(inputs["freq"]), "<gr.message_port input 'freq' of radio 'radio': float>")

        tb = gr.top_block()
        self.assertEqual(gr.message_ports(tb), ((), ()))
        self.assertEqual(gr.message_ports(tb).inputs, ())

    def test_not_a_block(self):
        for what in (3, "block", None, object()):
            with self.assertRaisesRegex(TypeError, "is not a block: it has no message ports"):
                gr.message_ports(what)

    # msg_connect

    def test_connect_compatible_and_run(self):
        src = detector([("level", 915e6), ("status", "locked"), ("detections", {"snr": 12.5}),
                        ("count", 3), ("anything", 2.5), ("by_hand", "text"), ("status", "to raw")])
        dst = tuner(9)
        tb = gr.top_block()
        tb.msg_connect(src, "level", dst, "freq")           # float | None to float
        tb.msg_connect((src, "status"), (dst, "name"))      # str to str, as two endpoints
        tb.msg_connect(src, pmt.intern("detections"), dst, pmt.intern("config"))    # dict to dict[str, float]
        tb.msg_connect(src, "count", dst, "freq")           # int to float
        tb.msg_connect(src, "anything", dst, "freq")        # unknown to float
        tb.msg_connect(src, "by_hand", dst, "name")         # unknown to str
        tb.msg_connect(src, "status", dst, "raw")           # str to unknown
        tb.start()
        arrived = dst.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, dst.got)
        self.assertEqual(sorted(dst.got, key=repr), sorted([
            ("freq", 915e6), ("name", "locked"), ("config", {"snr": 12.5}), ("freq", 3), ("freq", 2.5),
            ("name", "text"), ("name", "to raw"), ("raw", "locked"), ("raw", "to raw")], key=repr))

    def test_connect_incompatible(self):
        src = detector()
        dst = tuner()
        tb = gr.top_block()
        text = (r"^msg_connect: the message port 'status' of detector 'detector' sends str, and the "
                r"message port 'freq' of tuner 'tuner' takes float$")
        with self.assertRaisesRegex(gr.MessageTypeError, text) as raised:
            tb.msg_connect(src, "status", dst, "freq")
        self.assertIsInstance(raised.exception, TypeError)
        self.assertEqual((raised.exception.expected, raised.exception.received), ("float", "str"))
        # in every form of the call
        with self.assertRaisesRegex(gr.MessageTypeError, text):
            tb.msg_connect((src, "status"), (dst, "freq"))
        with self.assertRaisesRegex(gr.MessageTypeError, text):
            tb.msg_connect(src, pmt.intern("status"), dst, pmt.intern("freq"))
        with self.assertRaisesRegex(gr.MessageTypeError, text):
            tb.msg_connect(src=src, srcport="status", dst=dst, dstport="freq")
        for out, port, sends, takes in (("detections", "freq", "dict", "float"),
                                        ("count", "name", "int", "str"),
                                        ("status", "pdus", "str", r"PDU\[uint8\]"),
                                        ("level", "name", r"float \| None", "str"),
                                        ("count", "config", "int", r"dict\[str, float\]")):
            with self.assertRaisesRegex(gr.MessageTypeError, "the message port '%s' of detector 'detector' sends "
                                                             "%s, and the message port '%s' of tuner 'tuner' "
                                                             "takes %s" % (out, sends, port, takes)):
                tb.msg_connect(src, out, dst, port)
        # nothing was connected: the same ports can't be disconnected
        with self.assertRaises(RuntimeError):
            tb.msg_disconnect(src, "status", dst, "freq")

    def test_connect_unknown_is_as_before(self):
        src = detector()
        dst = tuner()
        tb = gr.top_block()
        # the C++ blocks of Python blocks have no types: what is incompatible connects
        tb.msg_connect(src.to_basic_block(), "status", dst.to_basic_block(), "freq")
        tb.msg_connect(src.to_basic_block(), "status", dst, "pdus")
        tb.msg_connect(src, "detections", dst.to_basic_block(), "freq")
        tb.msg_disconnect(src, "detections", dst, "freq")
        # and the errors are those of before, also for typed ports
        with self.assertRaisesRegex(ValueError, "invalid msg port in connect"):
            tb.msg_connect(src, "nope", dst, "freq")
        with self.assertRaisesRegex(ValueError, "invalid msg port in connect"):
            tb.msg_connect(src, "status", dst, "nope")
        with self.assertRaisesRegex(AttributeError, "'int' object has no attribute 'to_basic_block'"):
            tb.msg_connect(1, "status", dst, "freq")
        with self.assertRaisesRegex(AttributeError, "'int' object has no attribute 'to_basic_block'"):
            tb.msg_connect(src, "status", 2, "freq")
        with self.assertRaisesRegex(ValueError, "Unable to coerce endpoints"):
            tb.msg_connect(src, dst)
        with self.assertRaises(TypeError) as raised:
            tb.msg_connect(src, 1, dst, 2)
        self.assertNotIsInstance(raised.exception, gr.MessageTypeError)
        with self.assertRaises(TypeError) as raised:
            tb.msg_connect(src, "status", dst)
        self.assertNotIsInstance(raised.exception, gr.MessageTypeError)

    def test_disconnect_is_not_checked(self):
        src = detector()
        dst = tuner()
        tb = gr.top_block()
        with self.assertRaisesRegex(RuntimeError, "disconnect called on non-connected edge"):
            tb.msg_disconnect(src, "status", dst, "freq")

    # hier blocks

    def test_hier_block_in_flowgraph(self):
        h = radio(2)
        src = detector([("level", 100e6), ("status", "a name")])
        outside = tuner(1)
        tb = gr.top_block()
        tb.msg_connect(src, "level", h, "freq")
        tb.msg_connect(src, "status", h, "untyped")
        tb.msg_connect(h, "status", outside, "name")
        tb.start()
        arrived = h.tuner.done.wait(TIMEOUT) and outside.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, (h.tuner.got, outside.got))
        self.assertEqual(sorted(h.tuner.got), [("freq", 100e6), ("name", "a name")])
        self.assertEqual(outside.got, [("name", "inside")])

    def test_hier_block_incompatible(self):
        h = radio()
        src = detector()
        dst = tuner()
        tb = gr.top_block()
        with self.assertRaisesRegex(gr.MessageTypeError, "the message port 'status' of detector 'detector' sends "
                                                         "str, and the message port 'freq' of radio 'radio' "
                                                         "takes float"):
            tb.msg_connect(src, "status", h, "freq")
        with self.assertRaisesRegex(gr.MessageTypeError, "the message port 'status' of radio 'radio' sends str, "
                                                         "and the message port 'freq' of tuner 'tuner' takes "
                                                         "float"):
            tb.msg_connect(h, "status", dst, "freq")
        # ports without type connect
        tb.msg_connect(src, "status", h, "untyped")
        tb.msg_connect(h, "other", dst, "freq")

    def test_hier_block_incompatible_inside(self):
        class wrong_inside(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "wrong_inside", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
                self.tuner = tuner()
                self.message_port_register_hier_in("name", type=str)
                self.msg_connect(self, "name", self.tuner, "freq")

        with self.assertRaisesRegex(gr.MessageTypeError, "the message port 'name' of wrong_inside 'wrong_inside' "
                                                         "sends str, and the message port 'freq' of tuner 'tuner' "
                                                         "takes float"):
            wrong_inside()

        class wrong_out(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "wrong_out", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
                self.detector = detector()
                self.message_port_register_hier_out("count", type=int)
                self.msg_connect(self.detector, "status", self, "count")

        with self.assertRaisesRegex(gr.MessageTypeError, "the message port 'status' of detector 'detector' sends "
                                                         "str, and the message port 'count' of wrong_out "
                                                         "'wrong_out' takes int"):
            wrong_out()

    def test_hier_register_as_before(self):
        h = gr.hier_block2("h", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
        h.message_port_register_hier_in("in")
        h.message_port_register_hier_out(portname="out")
        with self.assertRaisesRegex(ValueError, "hier msg in port by this name already registered"):
            h.message_port_register_hier_in("in")
        with self.assertRaisesRegex(ValueError, "already registered"):
            h.message_port_register_hier_in("in", type=float)
        with self.assertRaises(TypeError):
            h.message_port_register_hier_in(3)
        with self.assertRaisesRegex(TypeError, "Event can't be the type of a message"):
            h.message_port_register_hier_in("typed", type=threading.Event)
        inputs, outputs = gr.message_ports(h)
        self.assertEqual((names(inputs), names(outputs)), (["in"], ["out"]))
        self.assertEqual((inputs[0].type, outputs[0].type), (None, None))
        self.assertTrue(h.message_port_is_hier_in(pmt.intern("in")))
        self.assertFalse(h.message_port_is_hier_in(pmt.intern("typed")))


if __name__ == '__main__':
    gr_unittest.run(test_message_ports)
