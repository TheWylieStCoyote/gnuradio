#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import time

import numpy as np
import pmt
from gnuradio import gr, gr_unittest


class beacon(gr.sync_block):
    """ A stream source that publishes a message from work(), once """
    msg_outputs = ["out"]

    def __init__(self):
        gr.sync_block.__init__(self, "beacon", None, [np.float32])
        self.sent = False

    def work(self, input_items, output_items):
        if not self.sent:
            self.sent = True
            self.publish("out", {"count": 3})
        output_items[0][:] = 0
        time.sleep(0.001)
        return len(output_items[0])


class null_sink(gr.sync_block):

    def __init__(self):
        gr.sync_block.__init__(self, "null_sink", [np.float32], None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class talker(gr.basic_block):
    """ No streams, two declared output message ports """
    msg_outputs = ["out", "status"]

    def __init__(self):
        gr.basic_block.__init__(self, "talker", None, None)


class loud_talker(talker):
    """ The ports of talker, one of them declared again, and one more """
    msg_outputs = ("status", "alarm")


class quiet_talker(loud_talker):
    """ Declares nothing itself """


class by_hand(gr.basic_block):
    """ Declares a port and registers it in __init__() too, and one more """
    msg_outputs = ["out"]

    def __init__(self, port="out"):
        gr.basic_block.__init__(self, "by_hand", None, None)
        self.message_port_register_out(port)
        self.message_port_register_out(pmt.intern("more"))


class plain(gr.basic_block):
    """ Uses none of this """

    def __init__(self):
        gr.basic_block.__init__(self, "plain", None, None)
        self.message_port_register_out(pmt.intern("out"))


class collector(gr.basic_block):
    """ Keeps the messages that arrive at its input message port """

    def __init__(self):
        gr.basic_block.__init__(self, "collector", None, None)
        self.message_port_register_in("in")
        self.set_msg_handler("in", self.handle)
        self.msgs = []

    def handle(self, msg):
        self.msgs.append(msg)

    def wait_for(self, n, timeout=5.0):
        end = time.monotonic() + timeout
        while len(self.msgs) < n and time.monotonic() < end:
            time.sleep(0.01)
        return len(self.msgs) >= n


def ports_out(block):
    """ The names of the output message ports, sorted: they are kept in no order """
    return sorted(str(p) for p in pmt.to_python(block.message_ports_out()))


class test_publish(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def test_publish_from_work(self):
        src, snk, dst = beacon(), null_sink(), collector()
        self.tb.connect(src, snk)
        self.tb.msg_connect(src, "out", dst, "in")
        self.tb.start()
        try:
            self.assertTrue(dst.wait_for(1))
        finally:
            self.tb.stop()
            self.tb.wait()
        self.assertEqual(len(dst.msgs), 1)
        self.assertEqual(pmt.to_python(dst.msgs[0]), {"count": 3})

    def test_values_round_trip(self):
        src, dst = talker(), collector()
        self.tb.msg_connect(src, "out", dst, "in")
        values = [3, -2.5, "text", True, 1 + 2j, {"freq": 915e6, "name": "rx", "n": [1, 2]},
                  [1, "two", 3.0], (1, 2), np.arange(4, dtype=np.float32)]
        as_pmt = pmt.cons(pmt.intern("key"), pmt.init_u8vector(3, [1, 2, 3]))
        self.tb.start()
        try:
            for value in values:
                src.publish("out", value)
            src.publish("out", as_pmt)
            src.publish(pmt.intern("out"), pmt.PMT_NIL)
            src.publish(port="out", value="by keyword")
            self.assertTrue(dst.wait_for(len(values) + 3))
        finally:
            self.tb.stop()
            self.tb.wait()
        self.assertEqual(len(dst.msgs), len(values) + 3)
        for value, msg in zip(values, dst.msgs):
            # what message_port_pub() sends for the same value
            self.assertTrue(pmt.equal(msg, pmt.to_pmt(value)), (value, msg))
            got = pmt.to_python(msg)
            if isinstance(value, np.ndarray):
                self.assertEqual(got.dtype, value.dtype)
                self.assertEqual(got.tolist(), value.tolist())
            else:
                self.assertEqual(got, value)
                self.assertIs(type(got), type(value))
        self.assertTrue(pmt.equal(dst.msgs[-3], as_pmt))
        self.assertTrue(pmt.is_null(dst.msgs[-2]))
        self.assertEqual(pmt.to_python(dst.msgs[-1]), "by keyword")

    def test_publish_is_message_port_pub(self):
        # no subscribers: both return None and raise nothing
        src = talker()
        self.assertIsNone(src.publish("status", 1))
        self.assertIsNone(src.message_port_pub("status", 1))

    def test_unregistered_port(self):
        src = talker()
        with self.assertRaises(RuntimeError) as cm:
            src.publish("nope", 1)
        message = str(cm.exception)
        self.assertIn("'nope'", message)
        self.assertIn("'out'", message)
        self.assertIn("'status'", message)
        self.assertIn("talker", message)
        with self.assertRaises(RuntimeError) as cm:
            src.publish(pmt.intern("nope2"), 1)
        self.assertIn("'nope2'", str(cm.exception))
        # a block without output message ports
        with self.assertRaises(RuntimeError) as cm:
            collector().publish("out", 1)
        self.assertIn("none", str(cm.exception))
        # message_port_pub() says what it always said
        with self.assertRaises(RuntimeError) as cm:
            src.message_port_pub(pmt.intern("nope"), pmt.PMT_T)
        self.assertEqual(str(cm.exception), "port does not exist")

    def test_bad_arguments(self):
        src = talker()
        for port in (0, None, b"out", ["out"], pmt.from_long(1), pmt.PMT_NIL):
            with self.assertRaises(TypeError) as cm:
                src.publish(port, 1)
            self.assertIn("port must be a str", str(cm.exception))
        with self.assertRaises(TypeError) as cm:
            src.publish("out", None)
        self.assertIn("PMT_NIL", str(cm.exception))
        with self.assertRaises(TypeError) as cm:
            src.publish("out", object())
        self.assertIn("'out'", str(cm.exception))
        self.assertIn("object", str(cm.exception))
        with self.assertRaises(TypeError):
            src.publish("out")

    def test_declared_ports(self):
        self.assertEqual(ports_out(talker()), ["out", "status"])
        self.assertEqual(talker.msg_outputs, ["out", "status"])
        self.assertEqual(talker().msg_outputs, ["out", "status"])
        self.assertEqual(gr.basic_block.msg_outputs, ())
        self.assertEqual(ports_out(plain()), ["out"])

    def test_inherited_ports(self):
        for cls in (loud_talker, quiet_talker):
            self.assertEqual(ports_out(cls()), ["alarm", "out", "status"])
            # each time, and without a change of the classes
            self.assertEqual(ports_out(cls()), ["alarm", "out", "status"])
        self.assertEqual(talker.msg_outputs, ["out", "status"])
        self.assertEqual(loud_talker.msg_outputs, ("status", "alarm"))
        self.assertNotIn("msg_outputs", quiet_talker.__dict__)
        self.assertEqual(ports_out(talker()), ["out", "status"])
        src = quiet_talker()
        for port in ("out", "status", "alarm"):
            src.publish(port, 1)

    def test_instance_attribute_is_not_a_declaration(self):
        src = plain()
        src.msg_outputs = ["later"]
        self.assertEqual(ports_out(src), ["out"])
        self.assertEqual(plain.msg_outputs, ())

    def test_bad_declarations(self):
        def block(declared):
            return type("bad_block", (talker,), {"msg_outputs": declared})

        with self.assertRaises(TypeError) as cm:
            block("out")()
        self.assertIn("bad_block.msg_outputs", str(cm.exception))
        self.assertIn("['out']", str(cm.exception))
        for declared in (b"out", pmt.intern("out"), 3, ["out", 3], [None], [["out"]], [pmt.from_long(1)]):
            with self.assertRaises(TypeError) as cm:
                block(declared)()
            self.assertIn("bad_block.msg_outputs", str(cm.exception))
        # symbols in a list, an empty list and None are fine
        self.assertEqual(ports_out(block([pmt.intern("sym")])()), ["out", "status", "sym"])
        self.assertEqual(ports_out(block([])()), ["out", "status"])
        self.assertEqual(ports_out(block(None)()), ["out", "status"])

    def test_declared_and_registered_by_hand(self):
        for port in ("out", pmt.intern("out")):
            src = by_hand(port)
            self.assertEqual(ports_out(src), ["more", "out"])
            # once, as __init__() does; after that it is the error it was
            with self.assertRaises(RuntimeError) as cm:
                src.message_port_register_out(port)
            self.assertEqual(str(cm.exception), "message_port_register_out: port already in use")
        src = talker()
        self.assertIsNone(src.message_port_register_out(port_id="status"))
        with self.assertRaises(RuntimeError):
            src.message_port_register_out(port_id="status")
        src.message_port_register_out(port_id="new")
        self.assertEqual(ports_out(src), ["new", "out", "status"])

    def test_register_out_without_declarations(self):
        src = plain()
        with self.assertRaises(RuntimeError) as cm:
            src.message_port_register_out("out")
        self.assertEqual(str(cm.exception), "message_port_register_out: port already in use")
        with self.assertRaises(RuntimeError) as cm:
            src.message_port_register_out(pmt.from_long(1))
        self.assertEqual(str(cm.exception), "message_port_register_out: bad port id")
        for args in ((), (1,), ("a", "b")):
            with self.assertRaises(TypeError):
                src.message_port_register_out(*args)
            with self.assertRaises(TypeError):
                talker().message_port_register_out(*args)
        self.assertIsNone(src.message_port_register_out("two"))
        self.assertEqual(ports_out(src), ["out", "two"])


if __name__ == '__main__':
    gr_unittest.run(test_publish)
