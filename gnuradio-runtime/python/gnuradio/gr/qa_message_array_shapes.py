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

MATRIX = (np.arange(16) * (1 + 2j)).astype(np.complex64).reshape(4, 4)
FRAME = np.arange(32, dtype=np.float32).reshape(4, 8)


@gr.message_class
class Weights:
    w: gr.Array[np.complex64, (4, 4)]
    gain: float = 1.0


@gr.message_class
class Info:
    seq: int


@gr.message_class(forbid_extra=True)
class StrictInfo:
    seq: int


class sender(gr.msg_block):
    """ Publishes what it is given when the flowgraph starts """
    msg_outputs = {
        "weights": gr.Array[np.complex64, (4, 4)],
        "rows": gr.Array[np.float32, (None, 8)],
        "flat": gr.Array[np.float32],
        "class": Weights,
        "pdu": gr.PDU[np.float32, (4, 8)],
        "pdu_any": gr.PDU[np.float32, ...],
        "pdu_info": gr.PDU[np.float32, Info, (None, None)],
        "pdu_strict": gr.PDU[np.float32, StrictInfo, (None, None)],
        "pdu_plain": gr.PDU[np.float32],
        "untyped": typing.Any,
    }

    def __init__(self, to_send=()):
        gr.msg_block.__init__(self, "sender")
        self.to_send = to_send

    def start(self):
        for port, value in self.to_send:
            self.publish(port, value)
        return True


class receiver(gr.msg_block):
    """ Keeps what arrives; done is set once n messages are there """

    def __init__(self, n=1):
        gr.msg_block.__init__(self, "receiver")
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, *item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()

    @gr.msg_handler("weights")
    def set_weights(self, w: gr.Array[np.complex64, (4, 4)]):
        self.collect("weights", w)

    @gr.msg_handler("rows")
    def set_rows(self, rows: gr.Array[np.float32, (None, 8)]):
        self.collect("rows", rows)

    @gr.msg_handler("cube")
    def set_cube(self, cube: gr.Array[np.float32, (2, 2, 8)]):
        self.collect("cube", cube)

    @gr.msg_handler("flat")
    def set_flat(self, flat: gr.Array[np.float32]):
        self.collect("flat", flat)

    @gr.msg_handler("class")
    def set_class(self, weights: Weights):
        self.collect("class", weights)

    @gr.msg_handler("raw")
    def on_raw(self, msg):
        self.collect("raw", msg)

    @gr.msg_handler("python", convert=True)
    def on_python(self, value):
        self.collect("python", value)

    @gr.msg_handler("pdu")
    def on_pdu(self, pdu: gr.PDU[np.float32, (4, 8)]):
        self.collect("pdu", pdu)

    @gr.msg_handler("pdu_any")
    def on_pdu_any(self, pdu: gr.PDU[np.float32, ...]):
        self.collect("pdu_any", pdu)

    @gr.msg_handler("pdu_matrix")
    def on_pdu_matrix(self, pdu: gr.PDU[np.float32, (None, None)]):
        self.collect("pdu_matrix", pdu)

    @gr.msg_handler("pdu_info")
    def on_pdu_info(self, pdu: gr.PDU[np.float32, Info, (None, None)]):
        self.collect("pdu_info", pdu)

    @gr.msg_handler("pdu_strict")
    def on_pdu_strict(self, pdu: gr.PDU[np.float32, StrictInfo, (None, None)]):
        self.collect("pdu_strict", pdu)

    @gr.msg_handler("pdu_plain")
    def on_pdu_plain(self, pdu: gr.PDU[np.float32]):
        self.collect("pdu_plain", pdu)

    @gr.pdu_handler("pdu_parts")
    def on_pdu_parts(self, meta: dict, data: gr.Array[np.float32, (None, 8)]):
        self.collect("pdu_parts", meta, data)

    @gr.pdu_handler("pdu_old")
    def on_pdu_old(self, meta, data):
        self.collect("pdu_old", meta, data)


def spec_of(declared):
    from gnuradio.gr import _msg_types
    return _msg_types.compile_type(declared)


def fits(source, destination):
    from gnuradio.gr import _msg_types
    return _msg_types.compatible(spec_of(source), spec_of(destination))


class test_message_array_shapes(gr_unittest.TestCase):

    def flow(self, to_send, connections, n=None):
        """ Send from a sender to a receiver in a flowgraph that runs; what the receiver got """
        tx = sender(to_send)
        rx = receiver(len(to_send) if n is None else n)
        tb = gr.top_block()
        for out_port, in_port in connections:
            tb.msg_connect(tx, out_port, rx, in_port)
        tb.start()
        try:
            self.assertTrue(rx.done.wait(TIMEOUT), "messages were lost: %r" % (rx.got,))
        finally:
            tb.stop()
            tb.wait()
        return rx.got

    # what is unchanged

    def test_without_shape_an_array_is_sent_flat(self):
        # a port without type, and gr.Array without a shape: as before, the shape is lost
        got = self.flow([("untyped", FRAME), ("flat", FRAME)],
                        [("untyped", "flat"), ("flat", "flat")])
        for name, value in got:
            self.assertEqual(value.shape, (32,))
            self.assertEqual(value.tolist(), FRAME.reshape(-1).tolist())
        self.assertEqual(pmt.to_python(pmt.to_pmt(FRAME)).shape, (32,))
        self.assertEqual(repr(gr.Array[np.float32]), "gr.Array[float32]")
        self.assertEqual(spec_of(gr.Array[np.float32]).text, "array of float32")
        self.assertTrue(spec_of(gr.Array[np.float32]).identity)

    def test_pdu_without_shape_is_unchanged(self):
        tx = sender()
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu_plain", gr.PDU({}, FRAME))
        self.assertEqual(str(caught.exception), "publish(): sender, message port 'pdu_plain': "
                                                "the data of a PDU has one dimension, not 2")
        # "shape" in the metadata is a key like any other
        got = self.flow([("pdu_plain", gr.PDU({"shape": (4, 8)}, FRAME.reshape(-1)))],
                        [("pdu_plain", "pdu_plain"), ("pdu_plain", "pdu_old")], n=2)
        for item in got:
            meta, data = item[1] if item[0] == "pdu_plain" else item[1:]
            self.assertEqual(meta, {"shape": (4, 8)})
            self.assertEqual(data.shape, (32,))
        self.assertEqual(repr(gr.PDU[np.float32]), "gr.PDU[float32]")
        self.assertEqual(repr(gr.PDU[np.float32, dict]), "gr.PDU[float32, dict]")
        self.assertEqual(spec_of(gr.PDU[np.float32, dict]).text, "PDU[float32, dict]")

    def test_stream_types_are_no_message_types(self):
        # an item of a stream is not a message: the declarations stay apart
        for declared in (gr.matrix(np.float32, 4, 4), gr.tensor(np.float32, (2, 3, 4)), gr.vector(np.float32, 4)):
            with self.assertRaises(TypeError) as caught:
                spec_of(declared)
            self.assertIn("can't be the type of a message", str(caught.exception))

    # gr.Array[dtype, shape]

    def test_declaration(self):
        declared = gr.Array[np.complex64, (4, 4)]
        self.assertEqual(repr(declared), "gr.Array[complex64, (4, 4)]")
        self.assertEqual(declared, gr.Array[np.complex64, (4, 4)])
        self.assertEqual(hash(declared), hash(gr.Array[np.complex64, (4, 4)]))
        self.assertNotEqual(declared, gr.Array[np.complex64, (2, 8)])
        self.assertNotEqual(declared, gr.Array[np.complex64])
        self.assertEqual(declared.shape, (4, 4))
        self.assertEqual(declared.dtype, np.dtype(np.complex64))
        self.assertIsNone(gr.Array[np.complex64].shape)
        self.assertEqual(gr.Array[np.float32, 16], gr.Array[np.float32, (16,)])
        self.assertEqual(repr(gr.Array[np.float32, 16]), "gr.Array[float32, (16,)]")
        self.assertEqual(repr(gr.Array[np.float32, (None, 8)]), "gr.Array[float32, (any, 8)]")
        self.assertEqual(repr(gr.Array[typing.Any, (2, 2)]), "gr.Array[any, (2, 2)]")
        self.assertEqual(spec_of(declared).text, "array of complex64 with shape (4, 4)")
        self.assertEqual(spec_of(gr.Array[np.float32, (None, 8)]).text, "array of float32 with shape (any, 8)")

    def test_wrong_shapes_in_a_declaration(self):
        for shape in ((), (4, 0), (4, -1), 0, (4, "n"), (4, 4.0), "4x4", True, (True, 4), [4, 4], None):
            with self.subTest(shape=shape):
                with self.assertRaises(TypeError) as caught:
                    gr.Array[np.float32, shape]
                self.assertIn("gr.Array[...]", str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            gr.Array[np.float32, (None, None)]
        self.assertIn("more than one dimension open", str(caught.exception))
        self.assertIn("gr.PDU[dtype, (None, None)]", str(caught.exception))
        with self.assertRaises(TypeError):
            gr.PDU[np.float32, (4, 0)]
        with self.assertRaises(TypeError):
            gr.PDU[np.float32, dict, "4x4"]
        with self.assertRaises(TypeError):
            gr.PDU[np.float32, dict, (4, 4), 3]
        # for a PDU a shape is a tuple: an int is refused as it was
        with self.assertRaises(TypeError):
            gr.PDU[np.float32, dict, 32]
        with self.assertRaises(TypeError):
            spec_of(gr.PDU[np.float32, 32])     # read as the type of the metadata

    def test_ports_report_the_shape(self):
        tx, rx = sender(), receiver()
        port = gr.message_ports(tx).outputs["weights"]
        self.assertEqual(port.type, gr.Array[np.complex64, (4, 4)])
        self.assertEqual(repr(port), "<gr.message_port output 'weights' of sender 'sender': "
                                     "array of complex64 with shape (4, 4)>")
        self.assertEqual(gr.message_ports(rx).inputs["rows"].type, gr.Array[np.float32, (None, 8)])
        self.assertEqual(gr.message_ports(rx).inputs["pdu"].type, gr.PDU[np.float32, (4, 8)])
        self.assertEqual(gr.message_ports(rx).inputs["pdu_parts"].type, gr.PDU[np.float32, dict, (None, 8)])
        self.assertEqual(repr(gr.message_ports(rx).inputs["pdu_info"]),
                         "<gr.message_port input 'pdu_info' of receiver 'receiver': "
                         "PDU[float32, Info, shape (any, any)]>")

    def test_matrix_round_trip(self):
        got = self.flow([("weights", MATRIX)], [("weights", "weights")])
        (name, w), = got
        self.assertEqual(w.shape, (4, 4))
        self.assertEqual(w.dtype, np.complex64)
        self.assertTrue(np.array_equal(w, MATRIX))

    def test_c_order_whatever_the_memory_layout(self):
        # element [i, j] arrives as element [i, j]: Fortran order, a transposed view, a strided view
        strided = np.zeros((8, 8), np.complex64)
        strided[::2, ::2] = MATRIX
        sent = [np.asfortranarray(MATRIX), MATRIX.T, strided[::2, ::2]]
        got = self.flow([("weights", m) for m in sent], [("weights", "weights"), ("weights", "raw")], n=6)
        shaped = [item[1] for item in got if item[0] == "weights"]
        raw = [item[1] for item in got if item[0] == "raw"]
        for m, w in zip(sent, shaped):
            self.assertTrue(np.array_equal(w, m))
        for m, msg in zip(sent, raw):
            self.assertEqual(pmt.c32vector_elements(msg), [m[i, j] for i in range(4) for j in range(4)])

    def test_wire_form_is_a_flat_uniform_vector(self):
        # what a C++ block, and any handler without such a type, sees
        got = self.flow([("weights", MATRIX)], [("weights", "raw"), ("weights", "python"), ("weights", "weights")], n=3)
        got = dict(got)
        self.assertTrue(pmt.is_c32vector(got["raw"]))
        self.assertEqual(pmt.length(got["raw"]), 16)
        self.assertTrue(pmt.equal(got["raw"], pmt.to_pmt(MATRIX.reshape(-1))))
        self.assertEqual(got["python"].shape, (16,))
        self.assertEqual(got["weights"].shape, (4, 4))

    def test_flat_vector_from_elsewhere_arrives_shaped(self):
        # as a C++ block sends it: no Python type on the sending side
        class plain(gr.msg_block):
            msg_outputs = ["out"]

            def start(self):
                self.message_port_pub(pmt.intern("out"), pmt.init_c32vector(16, MATRIX.reshape(-1).tolist()))
                self.message_port_pub(pmt.intern("out"), pmt.to_pmt(MATRIX))
                return True

        tx, rx = plain(), receiver(2)
        tb = gr.top_block()
        tb.msg_connect(tx, "out", rx, "weights")
        tb.start()
        try:
            self.assertTrue(rx.done.wait(TIMEOUT))
        finally:
            tb.stop()
            tb.wait()
        for name, w in rx.got:
            self.assertEqual(w.shape, (4, 4))
            self.assertTrue(np.array_equal(w, MATRIX))

    def test_one_open_dimension(self):
        got = self.flow([("rows", FRAME), ("rows", FRAME[:1]), ("rows", np.zeros((3, 8), np.float32))],
                        [("rows", "rows")])
        self.assertEqual([item[1].shape for item in got], [(4, 8), (1, 8), (3, 8)])
        self.assertTrue(np.array_equal(got[0][1], FRAME))
        # the same elements read with another shape that has as many: from a port that declares none
        got = self.flow([("untyped", FRAME)], [("untyped", "cube")])
        self.assertEqual(got[0][1].shape, (2, 2, 8))
        self.assertTrue(np.array_equal(got[0][1], FRAME.reshape(2, 2, 8)))

    def test_publish_checks_the_shape(self):
        tx = sender()
        for value, received in ((MATRIX.reshape(2, 8), "a numpy array of complex64 with shape (2, 8)"),
                                (MATRIX.reshape(-1), "a numpy array of complex64 with 16 elements"),
                                (MATRIX[:1, :1].reshape(-1), "a numpy array of complex64 with 1 element"),
                                (MATRIX.reshape(1, 4, 4), "a numpy array of complex64 with shape (1, 4, 4)")):
            with self.assertRaises(gr.MessageTypeError) as caught:
                tx.publish("weights", value)
            self.assertEqual(str(caught.exception),
                             "publish(): sender, message port 'weights': expected array of complex64 with shape "
                             "(4, 4), received " + received)
            self.assertEqual(caught.exception.expected, "array of complex64 with shape (4, 4)")
            self.assertEqual(caught.exception.received, received)
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("weights", MATRIX.astype(np.complex128))
        self.assertEqual(caught.exception.received, "a numpy array of complex128 with 2 dimensions")
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("weights", MATRIX.tolist())
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("rows", np.zeros((4, 4), np.float32))
        self.assertIn("expected array of float32 with shape (any, 8), received a numpy array of float32 with "
                      "shape (4, 4)", str(caught.exception))
        # a PMT is checked as it will be where it arrives: by its size
        tx.publish("weights", pmt.to_pmt(MATRIX))
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("weights", pmt.to_pmt(MATRIX[:2]))
        self.assertIn("received a numpy array of complex64 with 8 elements", str(caught.exception))

    def test_handler_checks_the_size(self):
        with self.assertRaises(gr.MessageTypeError) as caught:
            gr_unittest.run_block(receiver(), messages={"weights": [MATRIX[:2]]})
        self.assertIn("message port 'weights', handler set_weights: expected array of complex64 with shape (4, 4), "
                      "received a numpy array of complex64 with 8 elements", str(caught.exception))
        with self.assertRaises(gr.MessageTypeError) as caught:
            gr_unittest.run_block(receiver(), messages={"rows": [np.zeros(12, np.float32)]})
        self.assertIn("message port 'rows', handler set_rows: expected array of float32 with shape (any, 8), "
                      "received a numpy array of float32 with 12 elements", str(caught.exception))
        with self.assertRaises(gr.MessageTypeError) as caught:
            gr_unittest.run_block(receiver(), messages={"weights": [np.zeros(16, np.float32)]})
        self.assertIn("received a numpy array of float32", str(caught.exception))
        with self.assertRaises(gr.MessageTypeError):
            gr_unittest.run_block(receiver(), messages={"weights": ["no array"]})

    def test_run_block_and_the_received_array(self):
        rx = receiver()
        gr_unittest.run_block(rx, messages={"weights": [MATRIX]})
        (name, w), = rx.got
        self.assertEqual(w.shape, (4, 4))
        # the array belongs to the handler
        w[0, 0] = 99
        self.assertEqual(w[0, 0], 99)

    def test_inside_other_types(self):
        class nested(gr.msg_block):
            msg_outputs = {"list": typing.List[gr.Array[np.float32, (2, 2)]],
                           "maybe": typing.Optional[gr.Array[np.float32, (2, 2)]]}

            def __init__(self):
                gr.msg_block.__init__(self)
                self.got = []

            @gr.msg_handler("list")
            def on_list(self, value: typing.List[gr.Array[np.float32, (2, 2)]]):
                self.got.append(value)

            @gr.msg_handler("maybe")
            def on_maybe(self, value: typing.Optional[gr.Array[np.float32, (2, 2)]]):
                self.got.append(value)

        a = np.arange(4, dtype=np.float32).reshape(2, 2)
        blk = nested()
        self.assertEqual(pmt.to_python(pmt.to_pmt(spec_of(nested.msg_outputs["list"]).encode([a, a.T])))[1].tolist(),
                         [0, 2, 1, 3])
        blk.publish("list", [a, a.T])
        blk.publish("maybe", a)
        blk.publish("maybe", None)
        with self.assertRaises(gr.MessageTypeError) as caught:
            blk.publish("list", [a, a.reshape(4)])
        self.assertIn("[1]: expected array of float32 with shape (2, 2)", str(caught.exception))
        gr_unittest.run_block(blk, messages={"list": [[a.reshape(-1), a.T.reshape(-1)]], "maybe": [a]})
        by_type = {type(item): item for item in blk.got}
        self.assertEqual([item.shape for item in by_type[list]], [(2, 2), (2, 2)])
        self.assertTrue(np.array_equal(by_type[list][1], a.T))
        self.assertEqual(by_type[np.ndarray].shape, (2, 2))

    # message classes

    def test_message_class_with_a_matrix(self):
        got = self.flow([("class", Weights(MATRIX, gain=2.0))],
                        [("class", "class"), ("class", "raw"), ("class", "python")], n=3)
        got = dict(got)
        self.assertIsInstance(got["class"], Weights)
        self.assertEqual(got["class"].w.shape, (4, 4))
        self.assertTrue(np.array_equal(got["class"].w, MATRIX))
        self.assertEqual(got["class"].gain, 2.0)
        # an ordinary dict PMT with a flat c32vector
        self.assertTrue(pmt.is_dict(got["raw"]))
        self.assertTrue(pmt.is_c32vector(pmt.dict_ref(got["raw"], pmt.intern("w"), pmt.PMT_NIL)))
        self.assertEqual(got["python"]["w"].shape, (16,))
        self.assertEqual(Weights.from_pmt(Weights(MATRIX).to_pmt()).w.shape, (4, 4))
        self.assertEqual(Weights.from_pmt({"w": MATRIX}).w.shape, (4, 4))

    def test_message_class_errors_name_the_field(self):
        tx = sender()
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("class", Weights(MATRIX.reshape(2, 8)))
        self.assertEqual(str(caught.exception),
                         "publish(): sender, message port 'class': Weights.w: expected array of complex64 with "
                         "shape (4, 4), received a numpy array of complex64 with shape (2, 8)")
        with self.assertRaises(gr.MessageTypeError) as caught:
            Weights.from_pmt(pmt.to_pmt({"w": MATRIX[:2]}))
        self.assertIn("Weights.w: expected array of complex64 with shape (4, 4), received a numpy array of "
                      "complex64 with 8 elements", str(caught.exception))

    # PDUs: the shape in the metadata

    def test_pdu_round_trip(self):
        got = self.flow([("pdu", gr.PDU({"seq": 1}, FRAME))], [("pdu", "pdu"), ("pdu", "raw"), ("pdu", "pdu_old")],
                        n=3)
        got = {item[0]: item[1:] for item in got}
        pdu, = got["pdu"]
        self.assertIsInstance(pdu, gr.PDU)
        self.assertEqual(pdu.meta, {"seq": 1})
        self.assertEqual(pdu.data.shape, (4, 8))
        self.assertTrue(np.array_equal(pdu.data, FRAME))
        # on the wire: an ordinary PDU, the shape a tuple of integers in the metadata
        raw, = got["raw"]
        self.assertTrue(pmt.is_pdu(raw))
        self.assertTrue(pmt.is_f32vector(pmt.cdr(raw)))
        self.assertEqual(pmt.length(pmt.cdr(raw)), 32)
        shape = pmt.dict_ref(pmt.car(raw), pmt.intern("shape"), pmt.PMT_NIL)
        self.assertTrue(pmt.is_tuple(shape))
        self.assertEqual([pmt.to_long(pmt.tuple_ref(shape, i)) for i in range(2)], [4, 8])
        meta, data = got["pdu_old"]
        self.assertEqual(meta, {"seq": 1, "shape": (4, 8)})
        self.assertEqual(data.tolist(), FRAME.reshape(-1).tolist())

    def test_pdu_of_any_shape(self):
        cube = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        sent = [gr.PDU({}, cube), gr.PDU({"k": "v"}, FRAME), gr.PDU({}, cube.reshape(-1)), gr.PDU({}, cube[1].T)]
        got = self.flow([("pdu_any", pdu) for pdu in sent], [("pdu_any", "pdu_any")])
        for (name, pdu), original in zip(got, sent):
            self.assertEqual(pdu.data.shape, original.data.shape)
            self.assertTrue(np.array_equal(pdu.data, original.data))
            self.assertEqual(pdu.meta, original.meta)
        # the metadata of the sender is not changed
        self.assertEqual(sent[1].meta, {"k": "v"})

    def test_pdu_metadata_class(self):
        got = self.flow([("pdu_info", gr.PDU(Info(7), FRAME)), ("pdu_strict", gr.PDU(StrictInfo(8), FRAME.T))],
                        [("pdu_info", "pdu_info"), ("pdu_strict", "pdu_strict")])
        got = dict(got)
        self.assertEqual(got["pdu_info"].meta, Info(7))
        self.assertEqual(got["pdu_info"].data.shape, (4, 8))
        # "shape" is not a field of the class: it belongs to the type of the port
        self.assertEqual(got["pdu_strict"].meta, StrictInfo(8))
        self.assertEqual(got["pdu_strict"].data.shape, (8, 4))
        self.assertTrue(np.array_equal(got["pdu_strict"].data, FRAME.T))

    def test_pdu_handler_with_a_shaped_annotation(self):
        got = self.flow([("pdu", gr.PDU({"seq": 2}, FRAME))], [("pdu", "pdu_parts")])
        (name, meta, data), = got
        self.assertEqual(meta, {"seq": 2})
        self.assertEqual(data.shape, (4, 8))

    def test_pdu_without_shape_in_the_metadata(self):
        # as a C++ block sends it. The declared shape tells, if it can
        flat = pmt.cons(pmt.to_pmt({"seq": 3}), pmt.to_pmt(FRAME.reshape(-1)))
        rx = receiver()
        gr_unittest.run_block(rx, messages={"pdu": [flat], "pdu_parts": [flat]})
        got = {item[0]: item[1:] for item in rx.got}
        self.assertEqual(got["pdu"][0].data.shape, (4, 8))
        self.assertEqual(got["pdu"][0].meta, {"seq": 3})
        self.assertEqual(got["pdu_parts"][1].shape, (4, 8))
        for port in ("pdu_matrix", "pdu_any"):
            with self.assertRaises(gr.MessageTypeError) as caught:
                gr_unittest.run_block(receiver(), messages={port: [flat]})
            self.assertIn("message port '%s'" % port, str(caught.exception))
            self.assertIn("received a PDU with a numpy array of float32 with 32 elements as data and no 'shape' "
                          "in its metadata", str(caught.exception))

    def test_pdu_shape_from_another_block(self):
        # a shape written as a PMT vector or a uniform vector is read as well
        for shape in (pmt.to_pmt([4, 8]), pmt.to_pmt(np.array([4, 8], np.uint32)), pmt.to_pmt((4, 8))):
            meta = pmt.dict_add(pmt.make_dict(), pmt.intern("shape"), shape)
            rx = receiver()
            gr_unittest.run_block(rx, messages={"pdu_matrix": [pmt.cons(meta, pmt.to_pmt(FRAME.reshape(-1)))]})
            self.assertEqual(rx.got[0][1].data.shape, (4, 8))
            self.assertEqual(rx.got[0][1].meta, {})

    def test_pdu_errors(self):
        tx = sender()
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu", gr.PDU({}, FRAME.T))
        self.assertEqual(str(caught.exception),
                         "publish(): sender, message port 'pdu': expected PDU[float32, shape (4, 8)], received "
                         "a PDU with a numpy array of float32 with shape (8, 4) as data")
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu", gr.PDU({}, FRAME.reshape(-1)))
        self.assertIn("with shape (32,) as data", str(caught.exception))
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu", gr.PDU({}, FRAME.astype(np.float64)))
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu", gr.PDU({"shape": (8, 4)}, FRAME))
        self.assertIn("the metadata has 'shape': (8, 4), and the data has the shape (4, 8)", str(caught.exception))
        tx.publish("pdu", gr.PDU({"shape": (4, 8)}, FRAME))
        tx.publish("pdu", gr.PDU({"shape": [4, 8]}, FRAME))
        with self.assertRaises(gr.MessageTypeError) as caught:
            tx.publish("pdu_info", gr.PDU({"seq": "one"}, FRAME))
        self.assertIn("metadata.Info.seq: expected int", str(caught.exception))

        def received(port, meta, data=FRAME.reshape(-1)):
            with self.assertRaises(gr.MessageTypeError) as caught:
                gr_unittest.run_block(receiver(), messages={port: [pmt.cons(pmt.to_pmt(meta), pmt.to_pmt(data))]})
            self.assertIn("message port '%s'" % port, str(caught.exception))
            return str(caught.exception)

        self.assertIn("expected PDU[float32, shape (4, 8)], received a PDU with a numpy array of float32 with "
                      "shape (8, 4) as data", received("pdu", {"shape": (8, 4)}))
        self.assertIn("the metadata of the PDU says that the shape is (4, 4), and the data has 32 elements",
                      received("pdu_any", {"shape": (4, 4)}))
        self.assertIn("the 'shape' in the metadata of the PDU is no shape: str ('4x8')",
                      received("pdu_any", {"shape": "4x8"}))
        self.assertIn("the 'shape' in the metadata of the PDU is no shape", received("pdu_any", {"shape": 32}))
        self.assertIn("received a PDU with a numpy array of float32 with shape (2, 2, 8) as data",
                      received("pdu_matrix", {"shape": (2, 2, 8)}))
        self.assertIn("received a PDU with a numpy array of float32 with 31 elements as data and no 'shape'",
                      received("pdu", {}, np.zeros(31, np.float32)))
        with self.assertRaises(gr.MessageTypeError):
            gr_unittest.run_block(receiver(), messages={"pdu": [pmt.to_pmt(FRAME)]})

    # msg_connect

    def test_compatible_shapes(self):
        f32, c64 = np.float32, np.complex64
        for source, destination, expected in (
                (gr.Array[f32, (4, 4)], gr.Array[f32, (4, 4)], True),
                (gr.Array[f32, (4, 4)], gr.Array[f32, (2, 8)], False),
                (gr.Array[f32, (4, 4)], gr.Array[f32, (8, 2)], False),
                (gr.Array[f32, (4, 4)], gr.Array[f32, (4, 4, 1)], False),
                (gr.Array[f32, (4, 4)], gr.Array[c64, (4, 4)], False),
                # without shape: unknown, goes with every shape
                (gr.Array[f32, (4, 4)], gr.Array[f32], True),
                (gr.Array[f32], gr.Array[f32, (4, 4)], True),
                (gr.Array[f32, (4, 4)], np.ndarray, True),
                (gr.Array[f32, (4, 4)], typing.Any, True),
                # flat against shaped, as for the items of streams: if the sizes can agree
                (gr.Array[f32, (4, 4)], gr.Array[f32, 16], True),
                (gr.Array[f32, 16], gr.Array[f32, (4, 4)], True),
                (gr.Array[f32, 8], gr.Array[f32, (4, 4)], False),
                (gr.Array[f32, 16], gr.Array[f32, 16], True),
                (gr.Array[f32, 16], gr.Array[f32, 8], False),
                (gr.Array[f32, (None,)], gr.Array[f32, (4, 4)], True),
                # an open dimension
                (gr.Array[f32, (None, 4)], gr.Array[f32, (4, 4)], True),
                (gr.Array[f32, (4, 4)], gr.Array[f32, (None, 4)], True),
                (gr.Array[f32, (None, 4)], gr.Array[f32, (4, None)], True),
                (gr.Array[f32, (None, 4)], gr.Array[f32, (2, 8)], False),
                (gr.Array[f32, (None, 4)], gr.Array[f32, 16], True),
                (gr.Array[f32, (None, 4)], gr.Array[f32, 6], False),
                (gr.Array[f32, (4, 4)], typing.Optional[gr.Array[f32, (2, 8)]], False),
                (gr.Array[f32, (4, 4)], typing.Union[gr.Array[f32, (2, 8)], gr.Array[f32, (4, 4)]], True),
                (gr.Array[np.uint8, (4, 4)], bytes, True),
                (Weights, Weights, True),
                # PDUs: the shape travels, so it has to be the same
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (4, 8)], True),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (8, 4)], False),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (32,)], False),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (None, None)], True),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (None, 4)], False),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, (None, None, None)], False),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32, ...], True),
                (gr.PDU[f32, ...], gr.PDU[f32, (4, 8)], True),
                (gr.PDU[f32, (4, 8)], gr.PDU[f32], True),
                (gr.PDU[f32], gr.PDU[f32, (4, 8)], True),
                (gr.PDU[f32, (4, 8)], gr.PDU, True),
                (gr.PDU[f32, (4, 8)], gr.PDU[c64, (4, 8)], False),
                (gr.PDU[f32, Info, (4, 8)], gr.PDU[f32, dict, (4, 8)], True),
                (gr.PDU[f32, Info, (4, 8)], gr.PDU[f32, typing.Dict[str, str], (4, 8)], False)):
            with self.subTest(source=source, destination=destination):
                self.assertEqual(fits(source, destination), expected)

    def test_msg_connect_compares_shapes(self):
        class wide(gr.msg_block):
            msg_outputs = {"out": gr.Array[np.complex64, (2, 8)], "flat": gr.Array[np.complex64, 16],
                           "pdu": gr.PDU[np.float32, (8, 4)]}

        tx, rx, tb = wide(), receiver(), gr.top_block()
        with self.assertRaises(gr.MessageTypeError) as caught:
            tb.msg_connect(tx, "out", rx, "weights")
        self.assertEqual(str(caught.exception),
                         "msg_connect: the message port 'out' of wide 'wide' sends array of complex64 with shape "
                         "(2, 8), and the message port 'weights' of receiver 'receiver' takes array of complex64 "
                         "with shape (4, 4)")
        self.assertEqual(tb.msg_connections(), [])
        with self.assertRaises(gr.MessageTypeError) as caught:
            tb.msg_connect(tx, "pdu", rx, "pdu")
        self.assertIn("sends PDU[float32, shape (8, 4)]", str(caught.exception))
        self.assertIn("takes PDU[float32, shape (4, 8)]", str(caught.exception))
        tb.msg_connect(tx, "flat", rx, "weights")
        tb.msg_connect(tx, "out", rx, "raw")
        tb.msg_connect(tx, "pdu", rx, "pdu_matrix")
        tb.msg_connect(tx, "pdu", rx, "pdu_plain")
        self.assertEqual(len(tb.msg_connections()), 4)


if __name__ == '__main__':
    gr_unittest.run(test_message_array_shapes)
