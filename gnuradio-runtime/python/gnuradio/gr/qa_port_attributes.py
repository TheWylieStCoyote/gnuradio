#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import typing
import unittest
import warnings

import numpy as np
import pmt
from gnuradio import gr, gr_unittest

TIMEOUT = 10  # seconds; only reached when a message is lost


@gr.message_class
class Detection:
    freq: float
    power: float = 0.0


class detector(gr.msg_block):
    """ Output ports as attributes; publishes when the flowgraph starts """
    detections = gr.MessageOut(float)
    report = gr.MessageOut(Detection)
    status = gr.MessageOut(str)
    anything = gr.MessageOut()
    level = gr.MessageOut(typing.Optional[float], name="level-dB")

    def __init__(self, to_send=()):
        gr.msg_block.__init__(self, "detector")
        self.to_send = to_send

    def start(self):
        for port, value in self.to_send:
            getattr(self, port).publish(value)
        return True


class collecting(object):
    """ Keeps what the handlers get; done is set once n messages are there """

    def expect(self, n):
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, *item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()


class tuner(gr.msg_block, collecting):
    """ Input ports as attributes, each with a handler """
    freq = gr.MessageIn(float)
    report = gr.MessageIn(Detection)
    name_in = gr.MessageIn(str, name="name")
    python = gr.MessageIn()
    raw = gr.MessageIn(pmt.pmt_base)
    pdu = gr.MessageIn(gr.PDU[np.uint8])
    idle = gr.MessageIn(int)
    status = gr.MessageOut(str)

    def __init__(self, n=1):
        gr.msg_block.__init__(self, "tuner")
        self.expect(n)

    @freq.handler
    def set_freq(self, freq):
        self.collect("freq", freq)

    @report.handler
    def on_report(self, detection: Detection):
        self.collect("report", detection)

    @name_in.handler
    def set_name(self, name):
        self.collect("name", name)

    @python.handler
    def on_python(self, value):
        self.collect("python", value)

    @raw.handler
    def on_raw(self, msg):
        self.collect("raw", msg)

    @pdu.handler
    def on_pdu(self, pdu):
        self.collect("pdu", pdu)


def run(tb, *blocks):
    """ Run tb until every block has what it waits for """
    tb.start()
    try:
        for block in blocks:
            if not block.done.wait(TIMEOUT):
                raise AssertionError("messages were lost: %r" % (block.got,))
    finally:
        tb.stop()
        tb.wait()


def names(ports):
    return [port.name for port in ports]


class test_port_attributes(gr_unittest.TestCase):

    # the declaration and the port of a block

    def test_declaration_on_the_class(self):
        self.assertIsInstance(tuner.freq, gr.MessageIn)
        self.assertIsInstance(tuner.status, gr.MessageOut)
        self.assertIs(tuner.freq, tuner.__dict__["freq"])
        self.assertEqual(repr(tuner.freq), "<gr.MessageIn 'freq' of the class tuner: float>")
        self.assertEqual(repr(tuner.name_in), "<gr.MessageIn 'name' of the class tuner: str>")
        self.assertEqual(repr(tuner.python), "<gr.MessageIn 'python' of the class tuner: unknown>")
        self.assertEqual(repr(detector.level),
                         "<gr.MessageOut 'level-dB' of the class detector: float | None>")
        self.assertEqual(repr(gr.MessageOut(int)), "<gr.MessageOut: int>")
        self.assertIsNone(tuner.freq.block)
        self.assertEqual((tuner.freq.name, tuner.freq.direction, tuner.freq.type), ("freq", "input", float))
        self.assertEqual((detector.level.name, detector.level.direction), ("level-dB", "output"))
        self.assertIsNone(tuner.python.type)
        self.assertIsNone(tuner.raw.type)
        # a declaration is equal to itself only
        self.assertEqual(tuner.freq, tuner.freq)
        self.assertNotEqual(tuner.freq, gr.MessageIn(float, name="freq"))
        self.assertNotEqual(tuner.freq, tuner().freq)
        self.assertEqual(len({tuner.freq, tuner.report, tuner.freq}), 2)

    def test_port_of_a_block(self):
        tun = tuner()
        port = tun.freq
        self.assertIsInstance(port, gr.MessageIn)
        self.assertIsInstance(port, gr.message_port)
        self.assertIs(port.block, tun)
        self.assertEqual((port.name, port.direction, port.type), ("freq", "input", float))
        self.assertEqual(repr(port), "<gr.message_port input 'freq' of tuner 'tuner': float>")
        self.assertIs(tun.freq, port)
        self.assertIsNot(tuner().freq, port)
        self.assertNotEqual(tuner().freq, port)
        # the same port as gr.message_ports() reports
        listed = gr.message_ports(tun)
        self.assertEqual(port, listed.inputs["freq"])
        self.assertEqual(listed.inputs["freq"], port)
        self.assertEqual(hash(port), hash(listed.inputs["freq"]))
        self.assertEqual(repr(port), repr(listed.inputs["freq"]))
        self.assertNotEqual(port, tun.report)
        self.assertEqual(tun.status, listed.outputs["status"])
        self.assertEqual(tun.name_in.name, "name")
        self.assertEqual(tun.name_in, listed.inputs["name"])

    def test_ports_are_registered_and_reported(self):
        tun, det = tuner(), detector()
        inputs, outputs = gr.message_ports(tun)
        self.assertEqual(names(inputs), ["freq", "idle", "name", "pdu", "python", "raw", "report", "system"])
        self.assertEqual(names(outputs), ["status"])
        self.assertEqual([port.type for port in inputs],
                         [float, int, str, gr.PDU[np.uint8], None, None, Detection, None])
        self.assertEqual(sorted(pmt.to_python(det.message_ports_out())),
                         ["anything", "detections", "level-dB", "report", "status"])
        self.assertEqual([port.type for port in gr.message_ports(det).outputs],
                         [None, float, typing.Optional[float], Detection, str])

    def test_attribute_cannot_be_set(self):
        tun = tuner()
        with self.assertRaises(AttributeError) as caught:
            tun.freq = 915e6
        self.assertIn("tuner.freq is the input message port 'freq' and can't be set", str(caught.exception))
        self.assertIn("freq_port = gr.MessageIn(..., name='freq')", str(caught.exception))
        with self.assertRaises(AttributeError):
            tun.status = "locked"
        self.assertIsInstance(tun.freq, gr.message_port)

    def test_wrong_declarations(self):
        with self.assertRaises(TypeError) as caught:
            gr.MessageIn("freq")
        self.assertIn("the argument is the type of the messages, not the name of the port ('freq')",
                      str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            gr.MessageOut(set)
        self.assertIn("gr.MessageOut(): set can't be the type of a message", str(caught.exception))
        with self.assertRaises(TypeError):
            gr.MessageOut(str, name=3)
        with self.assertRaises(ValueError):
            gr.MessageOut(str, name="")
        with self.assertRaises(TypeError):
            gr.MessageOut(str, "status")

    def test_names_that_a_block_has(self):
        for base, attribute in ((gr.msg_block, "name"), (gr.sync_block, "work"), (gr.sync_block, "outputs"),
                                (gr.basic_block, "publish"), (gr.hier_block2, "connect"),
                                (gr.hier_block2, "primitive_msg_connect"), (gr.top_block, "run")):
            with self.subTest(base=base.__name__, attribute=attribute):
                with self.assertRaises(TypeError) as caught:
                    type("blk", (base,), {attribute: gr.MessageIn(float)})
                self.assertIn("blk.%s = gr.MessageIn(...): the block has an attribute '%s' already" % (
                    attribute, attribute), str(caught.exception))
                self.assertIn("%s_port = gr.MessageIn(..., name='%s')" % (attribute, attribute),
                              str(caught.exception))

        # what the message says to do
        class blk(gr.msg_block):
            name_port = gr.MessageIn(str, name="name")

        self.assertEqual(blk().name(), "blk")
        self.assertEqual(blk().name_port.name, "name")

    # sending and receiving

    def test_flowgraph(self):
        det = detector([("detections", 915e6), ("detections", 2), ("report", Detection(1e6, -3.0)),
                        ("status", "found"), ("anything", {"k": [1, 2]}), ("anything", "text"),
                        ("level", None)])
        tun = tuner(9)
        tb = gr.top_block()
        tb.msg_connect(det.detections, tun.freq)
        tb.msg_connect(det.report, tun.report)
        tb.msg_connect(det.status, tun.name_in)
        tb.msg_connect(det.anything, tun.python)
        tb.msg_connect(det.anything, tun.raw)
        tb.msg_connect(det.level, tun.raw)
        run(tb, tun)
        got = {}
        for item in tun.got:
            got.setdefault(item[0], []).append(item[1])
        self.assertEqual(got["freq"], [915e6, 2])
        self.assertEqual(got["report"], [Detection(1e6, -3.0)])
        self.assertEqual(got["name"], ["found"])
        self.assertEqual(got["python"], [{"k": [1, 2]}, "text"])
        self.assertEqual(len(got["raw"]), 3)
        self.assertTrue(all(isinstance(msg, pmt.pmt_base) for msg in got["raw"]))
        self.assertTrue(any(pmt.is_null(msg) for msg in got["raw"]))
        self.assertEqual([(c.src is det, c.src_port, c.dst is tun, c.dst_port) for c in tb.msg_connections()][:2],
                         [(True, "detections", True, "freq"), (True, "report", True, "report")])

    def test_publish(self):
        det = detector()
        det.status.publish("ok")
        det.publish("status", "ok")
        det.level.publish(None)
        det.level.publish(-3.5)
        det.anything.publish(pmt.PMT_T)
        det.report.publish({"freq": 1.0})
        with self.assertRaises(gr.MessageTypeError) as caught:
            det.status.publish(3)
        self.assertEqual(str(caught.exception),
                         "publish(): detector, message port 'status': expected str, received int (3)")
        with self.assertRaises(gr.MessageTypeError):
            det.publish("status", 3)
        with self.assertRaises(gr.MessageTypeError) as caught:
            det.level.publish("high")
        self.assertIn("message port 'level-dB': expected float | None", str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            detector.status.publish("ok")
        self.assertIn("is the declaration of a port in a class", str(caught.exception))
        self.assertFalse(hasattr(tuner().freq, "publish"))
        self.assertFalse(hasattr(gr.message_ports(det).outputs["status"], "handler"))

    def test_handler_checks_the_type_of_the_port(self):
        tun = tuner()
        gr_unittest.run_block(tun, messages={"freq": [3], "name": ["x"],
                                             "pdu": [gr.PDU({"a": 1}, np.zeros(2, np.uint8))]})
        got = dict((item[0], item[1]) for item in tun.got)
        self.assertEqual(got["freq"], 3)
        self.assertEqual(got["name"], "x")
        self.assertIsInstance(got["pdu"], gr.PDU)
        self.assertEqual(got["pdu"].meta, {"a": 1})
        with self.assertRaises(gr.MessageTypeError) as caught:
            gr_unittest.run_block(tuner(), messages={"freq": ["fast"]})
        self.assertIn("message port 'freq', handler set_freq: expected float, received str ('fast')",
                      str(caught.exception))
        with self.assertRaises(gr.MessageTypeError) as caught:
            gr_unittest.run_block(tuner(), messages={"report": [{"power": 1.0}]})
        self.assertIn("handler on_report: Detection: the field 'freq' is missing", str(caught.exception))
        # the method itself is left as it is
        tun = tuner()
        tun.set_freq("anything")
        self.assertEqual(tun.got, [("freq", "anything")])
        self.assertEqual(tuner.set_freq.__name__, "set_freq")

    def test_port_without_handler(self):
        tun = tuner()
        self.assertIn("idle", pmt.to_python(tun.message_ports_in()))
        self.assertNotIn(pmt.intern("idle"), tun.msg_handlers)
        self.assertEqual(tun.idle.type, int)
        # one can be set by hand, as for any registered port; it gets the PMT

        class by_hand(gr.msg_block, collecting):
            later = gr.MessageIn(int)

            def __init__(self):
                gr.msg_block.__init__(self)
                self.expect(1)
                self.set_msg_handler("later", self.on_later)

            def on_later(self, msg):
                self.collect(pmt.to_python(msg))

        blk = by_hand()
        gr_unittest.run_block(blk, messages={"later": [5]})
        self.assertEqual(blk.got, [(5,)])

    def test_one_method_for_several_ports(self):
        class counter(gr.msg_block, collecting):
            up = gr.MessageIn(int)
            also = gr.MessageIn(int)
            named = gr.MessageIn(int, name="by-name")

            def __init__(self):
                gr.msg_block.__init__(self)
                self.expect(4)

            @up.handler
            @also.handler
            @named.handler
            @gr.msg_handler("old")
            def on_any(self, n: int):
                self.collect(n)

        blk = counter()
        self.assertEqual(counter.on_any.__gr_msg_ports__, ("by-name", "also", "up", "old"))
        gr_unittest.run_block(blk, messages={"up": [1], "also": [2], "by-name": [3], "old": [4]})
        self.assertEqual(sorted(blk.got), [(1,), (2,), (3,), (4,)])
        self.assertEqual(gr.message_ports(blk).inputs["old"].type, int)
        with self.assertRaises(gr.MessageTypeError):
            gr_unittest.run_block(counter(), messages={"by-name": ["x"]})

    def test_two_handlers_for_one_port(self):
        class twice(gr.msg_block):
            port = gr.MessageIn(int)

            @port.handler
            def one(self, n):
                pass

            @port.handler
            def two(self, n):
                pass

        with self.assertRaises(ValueError) as caught:
            twice()
        self.assertIn("the message port 'port' has two handlers", str(caught.exception))

    def test_wrong_use_of_handler(self):
        with self.assertRaises(TypeError) as caught:
            tuner().freq.handler(lambda self, value: None)
        self.assertIn("a handler is declared in the class of the block", str(caught.exception))
        port = gr.MessageIn(float)
        with self.assertRaises(TypeError) as caught:
            port.handler("set_freq")
        self.assertIn("must decorate a method, not str", str(caught.exception))
        with self.assertRaises(TypeError):
            port.handler(tuner)
        with self.assertRaises(ValueError) as caught:
            class both(gr.msg_block):
                pdus = gr.MessageIn(gr.PDU)

                @pdus.handler
                @gr.pdu_handler("other")
                def handle(self, meta, data):
                    pass
        self.assertIn("can't be both a pdu_handler and the handler of gr.MessageIn", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            class both_ways(gr.msg_block):
                pdus = gr.MessageIn(gr.PDU)

                @gr.pdu_handler("other")
                @pdus.handler
                def handle(self, meta, data):
                    pass
        self.assertIn("can't be both a pdu_handler and the handler of gr.MessageIn 'pdus'", str(caught.exception))

    def test_annotation_of_the_handler(self):
        # the same type: fine. Another one: an error where the method is decorated
        with self.assertRaises(TypeError) as caught:
            class wrong(gr.msg_block):
                freq = gr.MessageIn(float)

                @freq.handler
                def set_freq(self, freq: str):
                    pass
        self.assertIn("set_freq is annotated with str, and the port is declared with float",
                      str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            class wrong_any(gr.msg_block):
                freq = gr.MessageIn()

                @freq.handler
                def set_freq(self, freq: float):
                    pass
        self.assertIn("is annotated with float, and the port is declared with any", str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            class wrong_raw(gr.msg_block):
                freq = gr.MessageIn(float)

                @freq.handler
                def set_freq(self, freq: pmt.pmt_base):
                    pass
        self.assertIn("is annotated with pmt.pmt_base", str(caught.exception))

        # an annotation written as a str is looked at when a block is made
        class late(gr.msg_block):
            freq = gr.MessageIn(float)
            gain = gr.MessageIn(float)

            @freq.handler
            def set_freq(self, freq: "str"):
                pass

        with self.assertRaises(TypeError) as caught:
            late()
        self.assertIn("gr.MessageIn 'freq' of the class late: the handler", str(caught.exception))

        class fine(gr.msg_block):
            freq = gr.MessageIn(float)
            raw = gr.MessageIn(pmt.pmt_base)
            whatever = gr.MessageIn()

            @freq.handler
            def set_freq(self, freq: "float"):
                pass

            @raw.handler
            def on_raw(self, msg: pmt.pmt_base):
                pass

            @whatever.handler
            def on_whatever(self, value: typing.Any):
                pass

        self.assertEqual(fine().freq.type, float)

    # beside gr.msg_handler() and msg_outputs

    def test_msg_handler_names_the_port_of_an_attribute(self):
        class agree(gr.msg_block, collecting):
            freq = gr.MessageIn(float)
            raw = gr.MessageIn(float)
            loose = gr.MessageIn()

            def __init__(self):
                gr.msg_block.__init__(self)
                self.expect(3)

            @gr.msg_handler("freq")
            def set_freq(self, freq: float):
                self.collect("freq", freq)

            @gr.msg_handler("raw")
            def on_raw(self, msg):
                self.collect("raw", pmt.to_python(msg))

            @gr.msg_handler("loose")
            def on_loose(self, value: int):
                self.collect("loose", value)

        blk = agree()
        self.assertEqual([blk.freq.type, blk.raw.type], [float, float])
        self.assertEqual(gr.message_ports(blk).inputs["raw"].type, float)
        # the annotation says more than the attribute did
        self.assertEqual(gr.message_ports(blk).inputs["loose"].type, int)
        gr_unittest.run_block(blk, messages={"freq": [1.5], "raw": [2.5], "loose": [3]})
        self.assertEqual(sorted(blk.got), [("freq", 1.5), ("loose", 3), ("raw", 2.5)])

        with self.assertRaises(TypeError) as caught:
            class disagree(gr.msg_block):
                freq = gr.MessageIn(float)

                @gr.msg_handler("freq")
                def set_freq(self, freq: str):
                    pass
        self.assertEqual(str(caught.exception),
                         "disagree: the message port 'freq' is declared with float by gr.MessageIn 'freq' of the "
                         "class disagree and with str by the annotation of its handler set_freq. Declare the type "
                         "once, or the same twice")

        class late(gr.msg_block):
            freq = gr.MessageIn(float)

            @gr.msg_handler("freq")
            def set_freq(self, freq: "str"):
                pass

        with self.assertRaises(TypeError) as caught:
            late()
        self.assertIn("with str by the annotation of its handler set_freq", str(caught.exception))

    def test_msg_outputs_names_the_port_of_an_attribute(self):
        class agree(gr.msg_block):
            msg_outputs = {"status": str, "other": int}
            status = gr.MessageOut(str)

        class listed(gr.msg_block):
            msg_outputs = ["status", "other"]
            status = gr.MessageOut(str)

            def __init__(self):
                gr.msg_block.__init__(self)
                self.message_port_register_out(pmt.intern("status"))    # as old blocks do: accepted once

        for cls in (agree, listed):
            blk = cls()
            self.assertEqual(sorted(pmt.to_python(blk.message_ports_out())), ["other", "status"])
            self.assertEqual(blk.status.type, str)
            self.assertEqual(gr.message_ports(blk).outputs["status"].type, str)
            with self.assertRaises(gr.MessageTypeError):
                blk.status.publish(1)

        with self.assertRaises(TypeError) as caught:
            class disagree(gr.msg_block):
                msg_outputs = {"status": int}
                status = gr.MessageOut(str)
        self.assertEqual(str(caught.exception),
                         "disagree: the message port 'status' is declared with str by gr.MessageOut 'status' of "
                         "the class disagree and with int by msg_outputs. Declare it once, or with the same type")

    def test_register_by_hand_as_well(self):
        class by_hand(gr.msg_block):
            status = gr.MessageOut(str)

            def __init__(self):
                gr.msg_block.__init__(self)
                self.message_port_register_out(pmt.intern("status"))

        self.assertEqual(pmt.to_python(by_hand().message_ports_out()), ["status"])

    # inheritance

    def test_inheritance(self):
        class base(gr.msg_block, collecting):
            freq = gr.MessageIn(float)
            status = gr.MessageOut(str)

            def __init__(self):
                gr.msg_block.__init__(self)
                self.expect(1)

            @freq.handler
            def set_freq(self, freq):
                self.collect("base", freq)

        class adds(base):
            gain = gr.MessageIn(float)
            level = gr.MessageOut(float)

            @gain.handler
            def set_gain(self, gain):
                self.collect("gain", gain)

        class overrides_method(base):
            def set_freq(self, freq):
                self.collect("override", freq)

        class other_method(base):
            @base.freq.handler
            def tune(self, freq):
                self.collect("tune", freq)

        class other_type(base):
            freq = gr.MessageIn(int)
            status = gr.MessageOut(bool)

        class removed(base):
            set_freq = None

        blk = adds()
        self.assertEqual(names(gr.message_ports(blk).inputs), ["freq", "gain", "system"])
        self.assertEqual(names(gr.message_ports(blk).outputs), ["level", "status"])
        gr_unittest.run_block(blk, messages={"freq": [1.0], "gain": [2.0]})
        self.assertEqual(sorted(blk.got), [("base", 1.0), ("gain", 2.0)])
        self.assertEqual(names(gr.message_ports(base()).inputs), ["freq", "system"])

        for cls, label in ((overrides_method, "override"), (other_method, "tune")):
            blk = cls()
            gr_unittest.run_block(blk, messages={"freq": [1.0]})
            self.assertEqual(blk.got, [(label, 1.0)])

        blk = other_type()
        self.assertEqual((blk.freq.type, blk.status.type), (int, bool))
        self.assertEqual(gr.message_ports(blk).inputs["freq"].type, int)
        gr_unittest.run_block(blk, messages={"freq": [3]})
        self.assertEqual(blk.got, [("base", 3)])
        with self.assertRaises(gr.MessageTypeError):
            gr_unittest.run_block(other_type(), messages={"freq": [1.5]})
        blk = other_type()      # one that has not been in a flowgraph
        blk.status.publish(True)
        with self.assertRaises(gr.MessageTypeError):
            blk.status.publish("locked")
        self.assertEqual(base().freq.type, float)

        # the port stays, without handler
        blk = removed()
        self.assertEqual(names(gr.message_ports(blk).inputs), ["freq", "system"])
        self.assertEqual(blk.msg_handlers, {})

    # msg_connect and msg_disconnect

    def test_msg_connect_forms(self):
        det, tun, tb = detector(), tuner(), gr.top_block()
        tb.msg_connect(det.detections, tun.freq)
        tb.msg_connect(det.detections, (tun, "python"))
        tb.msg_connect((det, "status"), tun.name_in)
        tb.msg_connect([det, "status"], tun.raw)
        tb.msg_connect(gr.message_ports(det).outputs["report"], gr.message_ports(tun).inputs["report"])
        tb.msg_connect(det, "anything", tun, "raw")
        tb.msg_connect((det, "anything"), (tun, "python"))
        self.assertEqual([(c.src is det, c.src_port, c.dst is tun, c.dst_port) for c in tb.msg_connections()],
                         [(True, "detections", True, "freq"), (True, "detections", True, "python"),
                          (True, "status", True, "name"), (True, "status", True, "raw"),
                          (True, "report", True, "report"), (True, "anything", True, "raw"),
                          (True, "anything", True, "python")])
        tb.msg_disconnect(det.detections, tun.freq)
        tb.msg_disconnect(det.detections, (tun, "python"))
        tb.msg_disconnect(det, "status", tun, "name")
        tb.msg_disconnect((det, "status"), (tun, "raw"))
        tb.msg_disconnect(det.report, tun.report)
        tb.msg_disconnect(det.anything, tun.raw)
        tb.msg_disconnect(det.anything, tun.python)
        self.assertEqual(tb.msg_connections(), [])
        with self.assertRaises(RuntimeError):
            tb.msg_disconnect(det.detections, tun.freq)

    def test_msg_connect_checks_the_types(self):
        det, tun, tb = detector(), tuner(), gr.top_block()
        with self.assertRaises(gr.MessageTypeError) as caught:
            tb.msg_connect(det.status, tun.freq)
        self.assertEqual(str(caught.exception),
                         "msg_connect: the message port 'status' of detector 'detector' sends str, and the "
                         "message port 'freq' of tuner 'tuner' takes float")
        with self.assertRaises(gr.MessageTypeError):
            tb.msg_connect(det.detections, tun.report)
        self.assertEqual(tb.msg_connections(), [])
        tb.msg_connect(det.level, tun.freq)     # Optional[float] may send a float

    def test_msg_connect_wrong_ends(self):
        det, tun, tb = detector(), tuner(), gr.top_block()
        for src, dst, hint in ((tun.freq, det.detections,
                                "they are in the wrong order: write msg_connect(output, input)"),
                               (det.detections, det.status, "the second is an output and can't receive"),
                               (tun.freq, tun.report, "the first is an input and can't send"),
                               (tun.freq, (tun, "report"), "the first is an input and can't send"),
                               ((det, "status"), det.status, "the second is an output and can't receive")):
            with self.assertRaises(ValueError) as caught:
                tb.msg_connect(src, dst)
            text = str(caught.exception)
            self.assertIn("msg_connect: a connection goes from an output message port to an input message port",
                          text)
            self.assertIn(hint, text)
            # both are named
            for point in (src, dst):
                if isinstance(point, gr.message_port):
                    self.assertIn("the %s '%s' of %s '%s'" % (point.direction, point.name,
                                                              type(point.block).__name__, point.block.name()), text)
        with self.assertRaises(ValueError) as caught:
            tb.msg_disconnect(tun.freq, det.detections)
        self.assertIn("write msg_disconnect(output, input)", str(caught.exception))
        # a port object among four arguments
        for arguments in ((det.detections, "detections", tun, "freq"), (det, "detections", tun.freq, "freq"),
                          (det.detections, tun, "freq"), (det, "detections", tun.freq)):
            with self.assertRaises(TypeError) as caught:
                tb.msg_connect(*arguments)
            self.assertIn("a message port object stands for a block and its port: write msg_connect(output, input)",
                          str(caught.exception))
        # the declaration in place of the port of a block
        with self.assertRaises(TypeError) as caught:
            tb.msg_connect(detector.detections, tun.freq)
        self.assertIn("gr.MessageOut 'detections' of the class detector is the declaration of a port",
                      str(caught.exception))
        self.assertIn("block.detections", str(caught.exception))
        self.assertEqual(tb.msg_connections(), [])
        # what is no port object is refused as before
        with self.assertRaises(ValueError) as caught:
            tb.msg_connect(det, tun)
        self.assertEqual(str(caught.exception),
                         "Unable to coerce endpoints: cannot unpack non-iterable detector object")

    # the kinds of blocks

    def test_every_kind_of_block(self):
        def declare(base):
            class blk(base, collecting):
                freq = gr.MessageIn(float)
                status = gr.MessageOut(str)

                @freq.handler
                def set_freq(self, freq):
                    self.collect(freq)
                    self.status.publish("tuned")

                def work(self, input_items, output_items):
                    return -1

                general_work = work
            return blk

        with warnings.catch_warnings():
            warnings.simplefilter("error")      # no gr.BlockDefinitionWarning
            for base, arguments in ((gr.msg_block, ()), (gr.basic_block, ("blk", None, None)),
                                    (gr.sync_block, ("blk", [np.float32], [np.float32])),
                                    (gr.decim_block, ("blk", [np.float32], [np.float32], 2)),
                                    (gr.interp_block, ("blk", [np.float32], [np.float32], 2)),
                                    (gr.tagged_stream_block, ("blk", [np.uint8], [np.uint8], "packet_len"))):
                with self.subTest(base=base.__name__):
                    cls = declare(base)
                    blk = cls(*arguments)
                    blk.expect(1)
                    self.assertEqual(names(gr.message_ports(blk).inputs), ["freq", "system"])
                    self.assertEqual(names(gr.message_ports(blk).outputs), ["status"])
                    self.assertEqual((blk.freq.type, blk.status.type), (float, str))
                    self.assertIs(blk.freq.block, blk)
                    blk.msg_handlers[pmt.intern("freq")](pmt.to_pmt(2.5))
                    self.assertEqual(blk.got, [(2.5,)])

    def test_stream_block_in_a_flowgraph(self):
        class source(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "source", None, [np.float32])
                self.left = 4096

            def work(self, input_items, output_items):
                n = min(self.left, len(output_items[0]))
                output_items[0][:n] = 1
                self.left -= n
                return n or -1

        class scale(gr.sync_block):
            """ Multiplies by the gain it was sent; reports the sum when it has seen all """
            gain = gr.MessageIn(float)
            total = gr.MessageOut(float)

            def __init__(self):
                gr.sync_block.__init__(self, "scale", [np.float32], None)
                self.factor = 1.0
                self.seen = 0
                self.sum = 0.0

            @gain.handler
            def set_gain(self, gain):
                self.factor = gain

            def work(self, input_items, output_items):
                self.sum += float(input_items[0].sum()) * self.factor
                self.seen += len(input_items[0])
                if self.seen == 4096:
                    self.total.publish(self.sum)
                return len(input_items[0])

        class control(gr.msg_block, collecting):
            gain = gr.MessageOut(float)
            total = gr.MessageIn(float)

            def __init__(self):
                gr.msg_block.__init__(self)
                self.expect(1)

            @total.handler
            def on_total(self, total):
                self.collect(total)

        src, blk, ctl = source(), scale(), control()
        tb = gr.top_block()
        tb.connect(src, blk)
        tb.msg_connect(ctl.gain, blk.gain)
        tb.msg_connect(blk.total, ctl.total)
        # delivered before the first item: the message is in the queue when the flowgraph starts
        blk.to_basic_block()._post(pmt.intern("gain"), pmt.to_pmt(2.0))
        run(tb, ctl)
        self.assertEqual(ctl.got, [(8192.0,)])

    def test_hier_block(self):
        class radio(gr.hier_block2):
            freq = gr.MessageIn(float)
            status = gr.MessageOut(str)
            spare = gr.MessageIn(name="spare-in")

            def __init__(self, n=1):
                gr.hier_block2.__init__(self, "radio", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
                self.tuner = tuner(n)
                self.detector = detector([("status", "inside")])
                self.msg_connect(self.freq, self.tuner.freq)
                self.msg_connect(self.detector.status, self.status)

        rad = radio()
        inputs, outputs = gr.message_ports(rad)
        self.assertEqual([(port.name, port.type) for port in inputs], [("freq", float), ("spare-in", None)])
        self.assertEqual([(port.name, port.type) for port in outputs], [("status", str)])
        self.assertEqual(rad.freq, inputs["freq"])
        self.assertIs(rad.freq.block, rad)
        self.assertEqual(repr(rad.status), "<gr.message_port output 'status' of radio 'radio': str>")
        # through the hier block, from outside
        det, tun = detector([("detections", 100e6)]), tuner()
        tb = gr.top_block()
        tb.msg_connect(det.detections, rad.freq)
        tb.msg_connect(rad.status, tun.name_in)
        run(tb, rad.tuner, tun)
        self.assertEqual(rad.tuner.got, [("freq", 100e6)])
        self.assertEqual(tun.got, [("name", "inside")])
        # the types are compared at both sides of the hier block
        with self.assertRaises(gr.MessageTypeError):
            gr.top_block().msg_connect(det.status, rad.freq)
        with self.assertRaises(gr.MessageTypeError):
            rad.msg_connect(rad.freq, rad.tuner.name_in)
        # its own ports, inside: from its input, to its output
        with self.assertRaises(ValueError) as caught:
            rad.msg_connect(rad.status, rad.tuner.name_in)
        self.assertIn("the first is the output of the hier block itself, which messages leave by",
                      str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            rad.msg_connect(rad.detector.status, rad.freq)
        self.assertIn("the second is the input of the hier block itself, which messages come in by",
                      str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            rad.status.publish("x")
        self.assertIn("is the port of a hier block, which sends no messages itself", str(caught.exception))
        with self.assertRaises(AttributeError):
            rad.freq = 1.0

        class with_handler(gr.hier_block2):
            freq = gr.MessageIn(float)

            def __init__(self):
                gr.hier_block2.__init__(self, "radio", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))

            @freq.handler
            def set_freq(self, freq):
                pass

        with self.assertRaises(TypeError) as caught:
            with_handler()
        self.assertIn("gr.MessageIn 'freq' of the class with_handler has a handler, set_freq, and a hier block "
                      "has none", str(caught.exception))

    def test_blocks_without_attribute_ports_are_as_before(self):
        class old(gr.msg_block):
            msg_outputs = {"status": str}

            @gr.msg_handler("freq")
            def set_freq(self, freq: float):
                self.freq = freq        # a value under the name of the port: fine without gr.MessageIn

        blk = old()
        blk.set_freq(1.0)
        blk.status = "x"
        self.assertEqual((blk.freq, blk.status), (1.0, "x"))
        self.assertNotIn("_gr_port_attributes", blk.__dict__)
        self.assertEqual(names(gr.message_ports(blk).inputs), ["freq", "system"])

    # static typing

    SAMPLE = '''\
import dataclasses
import typing

from gnuradio import gr


@gr.message_class
@dataclasses.dataclass
class Detection:
    freq: float


class detector(gr.msg_block):
    detections = gr.MessageOut(float)
    report = gr.MessageOut(Detection)
    count = gr.MessageOut(int)
    anything = gr.MessageOut()
    level: "gr.MessageOut[typing.Optional[float]]" = gr.MessageOut(typing.Optional[float])


class tuner(gr.msg_block):
    freq = gr.MessageIn(float)
    name_in = gr.MessageIn(str, name="name")
    report = gr.MessageIn(Detection)
    whatever = gr.MessageIn()
    status = gr.MessageOut(str)

    @freq.handler
    def set_freq(self, f: float) -> None:
        self.status.publish("locked")                   # OK
        self.status.publish(3)                          # ERROR
        self.publish("status", 3)                       # OK: not checked by name

    @name_in.handler
    def set_name(self, name):                           # OK
        pass

    @report.handler
    def on_report(self, d: Detection) -> None:          # OK
        pass


class wrong(gr.msg_block):
    freq = gr.MessageIn(float)

    @freq.handler                                       # ERROR
    def set_freq(self, f: str) -> None:
        pass


det, tun = detector(), tuner()
tb = gr.top_block()
reveal_type(detector.detections)                        # REVEAL MessageOut[builtins.float]
reveal_type(det.detections)                             # REVEAL MessageOut[builtins.float]
reveal_type(det.report)                                 # REVEAL MessageOut[sample.Detection]
reveal_type(det.anything)                               # REVEAL MessageOut[Any]
reveal_type(det.level)                                  # REVEAL MessageOut[
reveal_type(tun.freq)                                   # REVEAL MessageIn[builtins.float]
reveal_type(tun.name_in)                                # REVEAL MessageIn[builtins.str]
reveal_type(tun.whatever)                               # REVEAL MessageIn[Any]

tun.status.publish("ok")                                # OK
tun.status.publish(3)                                   # ERROR
det.detections.publish(1)                               # OK
det.detections.publish("high")                          # ERROR
det.report.publish(Detection(1.0))                      # OK
det.level.publish(None)                                 # OK
det.level.publish("high")                               # ERROR
det.anything.publish(object())                          # OK

tb.msg_connect(det.detections, tun.freq)                # OK
tb.msg_connect(det.count, tun.freq)                     # OK
tb.msg_connect(det.report, tun.report)                  # OK
tb.msg_connect(det.anything, tun.freq)                  # OK
tb.msg_connect(det.detections, tun.whatever)            # OK
tb.msg_connect(tun.status, tun.freq)                    # ERROR
tb.msg_connect(det.detections, tun.name_in)             # ERROR
tb.msg_connect(det.detections, tun.report)              # ERROR
tb.msg_connect(det.level, tun.freq)                     # ERROR
tb.msg_connect(tun.freq, det.detections)                # ERROR
tb.msg_connect(det.detections, tun.status)              # ERROR
tb.msg_connect(det, "detections", tun, "freq")          # OK
tb.msg_connect((det, "detections"), (tun, "freq"))      # OK
tb.msg_connect(det.detections, (tun, "freq"))           # OK
tb.msg_connect((det, "detections"), tun.freq)           # OK
tb.msg_connect(det.detections, tun, "freq")             # ERROR
tb.msg_disconnect(det.detections, tun.freq)             # OK
'''

    @unittest.skipUnless(importlib.util.find_spec("mypy"), "mypy is not installed")
    def test_mypy(self):
        # where mypy finds the Python sources of gnuradio and of pmt: in the source tree, beside
        # this file, or where the modules are installed
        here = os.path.dirname(os.path.abspath(__file__))
        paths = [os.path.dirname(os.path.dirname(here)),
                 os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(gr.__file__)))),
                 os.path.dirname(os.path.dirname(os.path.abspath(pmt.__file__)))]
        module = os.path.join("gnuradio", "gr", "_port_attributes.py")
        paths = [path for path in paths if os.path.exists(os.path.join(path, module)) or
                 os.path.exists(os.path.join(path, "pmt", "__init__.py"))]
        if not any(os.path.exists(os.path.join(path, module)) for path in paths):
            self.skipTest("the Python sources of gnuradio.gr were not found")
        directory = tempfile.mkdtemp(prefix="qa_port_attributes_")
        try:
            with open(os.path.join(directory, "sample.py"), "w") as sample:
                sample.write(self.SAMPLE)
            environment = dict(os.environ, MYPYPATH=os.pathsep.join(paths))
            result = subprocess.run(
                [sys.executable, "-m", "mypy", "--ignore-missing-imports", "--no-error-summary", "--no-incremental",
                 "--cache-dir", os.devnull, "sample.py"],
                cwd=directory, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True, timeout=600)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        errors, revealed = set(), {}
        for line in result.stdout.splitlines():
            found = re.match(r"sample\.py:(\d+): (error|note): (.*)", line)
            if found and found.group(2) == "error":
                errors.add(int(found.group(1)))
            elif found and found.group(3).startswith("Revealed type is"):
                revealed[int(found.group(1))] = found.group(3)
        self.assertTrue(errors, result.stdout)
        checked = 0
        for number, line in enumerate(self.SAMPLE.splitlines(), 1):
            if "# ERROR" in line:
                self.assertIn(number, errors, "mypy accepts line %d: %s\n%s" % (number, line, result.stdout))
            elif "# OK" in line:
                self.assertNotIn(number, errors, "mypy rejects line %d: %s\n%s" % (number, line, result.stdout))
            elif "# REVEAL" in line:
                self.assertIn(line.split("# REVEAL ")[1], revealed.get(number, ""), result.stdout)
            else:
                continue
            checked += 1
        self.assertEqual(checked, 39)
        # nothing in the sample is reported but what is marked
        marked = set(number for number, line in enumerate(self.SAMPLE.splitlines(), 1) if "# ERROR" in line)
        self.assertEqual(errors, marked, result.stdout)
        # and the module itself is clean
        self.assertNotIn("_port_attributes.py", result.stdout)


if __name__ == '__main__':
    gr_unittest.run(test_port_attributes)
