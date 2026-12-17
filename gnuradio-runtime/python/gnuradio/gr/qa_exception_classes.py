#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import builtins
import pickle
import time

import numpy
import pmt

from gnuradio import gr, gr_unittest


class source(gr.sync_block):
    """Produces zeros until the flowgraph is stopped."""

    def __init__(self, dtype=numpy.float32, nports=1):
        gr.sync_block.__init__(self, "source", [], [dtype] * nports)

    def work(self, input_items, output_items):
        time.sleep(0.001)
        for out in output_items:
            out[:] = 0
        return len(output_items[0])


class sink(gr.sync_block):
    def __init__(self, dtype=numpy.float32, nports=1):
        gr.sync_block.__init__(self, "sink", [dtype] * nports, [])

    def work(self, input_items, output_items):
        return len(input_items[0])


class thru(gr.sync_block):
    """One stream input and output, and one message port each way."""

    def __init__(self, dtype=numpy.float32):
        gr.sync_block.__init__(self, "thru", [dtype], [dtype])
        self.message_port_register_in(pmt.intern("in"))
        self.message_port_register_out(pmt.intern("out"))

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class adder(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "adder", [numpy.float32] * 2, [numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] + input_items[1]
        return len(output_items[0])


def hier(ninputs, noutputs, name="hier"):
    return gr.hier_block2(name,
                          gr.io_signature(ninputs, ninputs, gr.sizeof_float),
                          gr.io_signature(noutputs, noutputs, gr.sizeof_float))


def port(block, number=0):
    """The way a stream port is written in the error messages."""
    return "%s:%d" % (block.alias(), number)


NEW_CLASSES = {
    "InvalidPortError": ValueError,
    "ItemsizeMismatchError": ValueError,
    "AlreadyConnectedError": ValueError,
    "NotConnectedError": ValueError,
    "FlowgraphError": RuntimeError,
    "TopBlockStateError": RuntimeError,
}


class test_exception_classes(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def assertRaisesExactly(self, cls, message, func, *args):
        """func(*args) raises cls itself (not a subclass) with this text.

        Also checks the builtin the error was before the classes existed:
        the new class derives from that one and not from the other.
        """
        with self.assertRaises(cls) as ctx:
            func(*args)
        self.assertIs(type(ctx.exception), cls)
        self.assertEqual(str(ctx.exception), message)
        self.assertEqual(ctx.exception.args, (message,))
        old, other = ValueError, RuntimeError
        if issubclass(cls, RuntimeError):
            old, other = RuntimeError, ValueError
        self.assertIsInstance(ctx.exception, old)
        self.assertNotIsInstance(ctx.exception, other)

    # The classes themselves

    def test_001_classes_and_bases(self):
        for name, base in NEW_CLASSES.items():
            cls = getattr(gr, name)
            self.assertIsInstance(cls, type, name)
            self.assertEqual(cls.__bases__, (base,), name)
            self.assertEqual(cls.__name__, name)
            self.assertIsInstance(cls.__doc__, str, name)
            self.assertTrue(cls.__doc__.strip(), name)

    def test_002_names_do_not_shadow_builtins(self):
        for name in NEW_CLASSES:
            self.assertFalse(hasattr(builtins, name), name)
        # Nothing else that looks like an exception class was added to gr,
        # apart from the error of the typed message ports (a TypeError,
        # tested in qa_msg_handler_types).
        errors = sorted(name for name in dir(gr) if name.endswith("Error"))
        self.assertEqual(errors, sorted(list(NEW_CLASSES) + ["MessageTypeError"]))

    def test_003_python_exception_module_unchanged(self):
        from gnuradio.gr import exceptions
        self.assertIs(gr.NotDAG, exceptions.NotDAG)
        self.assertIs(gr.CantHappen, exceptions.CantHappen)
        self.assertEqual(gr.NotDAG.__bases__, (Exception,))
        self.assertEqual(gr.CantHappen.__bases__, (Exception,))

    def test_004_picklable(self):
        for name in NEW_CLASSES:
            cls = getattr(gr, name)
            copy = pickle.loads(pickle.dumps(cls("some text")))
            self.assertIs(type(copy), cls)
            self.assertEqual(copy.args, ("some text",))

    # gr.InvalidPortError

    def test_010_port_number_too_large(self):
        src, snk = source(), sink()
        self.assertRaisesExactly(gr.InvalidPortError, "port number 1 exceeds max of 0",
                                 self.tb.connect, (src, 1), snk)
        self.assertRaisesExactly(gr.InvalidPortError, "port number 2 exceeds max of 0",
                                 self.tb.connect, src, (snk, 2))
        self.assertRaisesExactly(gr.InvalidPortError, "port number 0 exceeds max of (none)",
                                 self.tb.connect, snk, src)

    def test_011_negative_port_number(self):
        src, snk = source(), sink()
        self.assertRaisesExactly(gr.InvalidPortError, "negative port number -1 is invalid",
                                 self.tb.connect, (src, -1), snk)
        self.assertRaisesExactly(gr.InvalidPortError, "negative port number -2 is invalid",
                                 self.tb.connect, src, (snk, -2))

    def test_012_unknown_message_port(self):
        a, b = thru(), thru()
        message = "invalid msg port in connect() or disconnect()"
        self.assertRaisesExactly(gr.InvalidPortError, message,
                                 self.tb.msg_connect, a, "nope", b, "in")
        self.assertRaisesExactly(gr.InvalidPortError, message,
                                 self.tb.msg_disconnect, a, "out", b, "nope")

    def test_013_port_of_hier_block_out_of_range(self):
        hb, src, snk = hier(1, 1), source(), sink()
        self.assertRaisesExactly(gr.InvalidPortError,
                                 "source port 1 out of range for " + hb.identifier(),
                                 hb.connect, (hb, 1), snk)
        self.assertRaisesExactly(gr.InvalidPortError,
                                 "destination port -1 out of range for " + hb.identifier(),
                                 hb.connect, src, (hb, -1))
        self.assertRaisesExactly(gr.InvalidPortError,
                                 "input port number 1 out of range for " + snk.identifier(),
                                 hb.disconnect, (hb, 1), snk)
        self.assertRaisesExactly(gr.InvalidPortError,
                                 "output port number 1 out of range for " + src.identifier(),
                                 hb.disconnect, src, (hb, 1))

    # gr.ItemsizeMismatchError

    def test_020_itemsize_mismatch(self):
        src, snk = source(numpy.complex64), sink(numpy.float32)
        message = "itemsize mismatch: %s using 8, %s using 4" % (port(src), port(snk))
        # the error of the C++ library as it is
        self.assertRaisesExactly(gr.ItemsizeMismatchError, message, self.tb.primitive_connect,
                                 src.to_basic_block(), 0, snk.to_basic_block(), 0)
        # connect() adds what each side is (see qa_port_info.py); class and start of the text stay
        with self.assertRaises(gr.ItemsizeMismatchError) as ctx:
            self.tb.connect(src, snk)
        self.assertIs(type(ctx.exception), gr.ItemsizeMismatchError)
        self.assertTrue(str(ctx.exception).startswith(message + "; "), str(ctx.exception))
        self.assertEqual(ctx.exception.args, (str(ctx.exception),))

    # gr.AlreadyConnectedError

    def test_030_destination_already_in_use(self):
        src, other, snk = source(), source(), sink()
        self.tb.connect(src, snk)
        self.assertRaisesExactly(
            gr.AlreadyConnectedError,
            "destination already in use by edge %s->%s" % (port(src), port(snk)),
            self.tb.connect, other, snk)

    def test_031_block_already_connected(self):
        lone = hier(0, 0)
        self.tb.connect(lone)
        self.assertRaisesExactly(gr.AlreadyConnectedError,
                                 "Block %s already connected." % lone.identifier(),
                                 self.tb.connect, lone)

    def test_032_port_of_hier_block_already_wired(self):
        hb, src, other, snk = hier(1, 1), source(), source(), sink()
        hb.connect(hb, snk)
        hb.connect(src, hb)
        self.assertRaisesExactly(gr.AlreadyConnectedError,
                                 "external input port 0 already wired to " + port(snk),
                                 hb.connect, hb, snk)
        self.assertRaisesExactly(gr.AlreadyConnectedError,
                                 "external output port 0 already connected from " + port(src),
                                 hb.connect, other, hb)

    # gr.NotConnectedError

    def test_040_disconnect_edge_not_found(self):
        src, snk = source(), sink()
        self.assertRaisesExactly(
            gr.NotConnectedError,
            "cannot disconnect edge %s->%s, not found" % (port(src), port(snk)),
            self.tb.disconnect, src, snk)

    def test_041_disconnect_block_not_found(self):
        src = source()
        self.assertRaisesExactly(gr.NotConnectedError,
                                 "cannot disconnect block %s, not found" % src.identifier(),
                                 self.tb.disconnect, src)

    def test_042_disconnect_port_of_hier_block_not_wired(self):
        hb, src, snk = hier(1, 1), source(), sink()
        self.assertRaisesExactly(gr.NotConnectedError,
                                 "external input port 0 not connected to " + port(snk),
                                 hb.disconnect, hb, snk)
        self.assertRaisesExactly(
            gr.NotConnectedError,
            "block %s not assigned to output 0, can't disconnect" % src.identifier(),
            hb.disconnect, src, hb)

    # gr.FlowgraphError; start() and run() release the GIL around the call

    def test_050_unconnected_output_at_start_and_run(self):
        src, blk = source(), thru()
        self.tb.connect(src, blk)
        message = "%s: insufficient connected output ports (1 needed, 0 connected)" % blk.identifier()
        self.assertRaisesExactly(gr.FlowgraphError, message, self.tb.start)
        self.assertRaisesExactly(gr.FlowgraphError, message, self.tb.run)

    def test_051_too_few_outputs_connected(self):
        src, snk = source(nports=2), sink()
        self.tb.connect((src, 1), snk)
        self.assertRaisesExactly(
            gr.FlowgraphError,
            "%s: insufficient connected output ports (2 needed, 1 connected)" % src.identifier(),
            self.tb.start)

    def test_052_hier_block_not_connected_internally(self):
        src, hb_in = source(), hier(1, 0, "inner")
        self.tb.connect(src, hb_in)
        self.assertRaisesExactly(
            gr.FlowgraphError,
            "resolve_port: hierarchical block 'inner': input 0 is not connected internally",
            self.tb.run)

        tb = gr.top_block()
        hb_out, snk = hier(0, 1, "inner"), sink()
        tb.connect(hb_out, snk)
        self.assertRaisesExactly(
            gr.FlowgraphError,
            "resolve_port: hierarchical block 'inner': output 0 is not connected internally",
            tb.run)

    def test_053_hier_block_reached_by_message_port_only(self):
        hb, blk = hier(1, 0, "inner"), thru()
        hb.message_port_register_hier_out("out")
        self.tb.msg_connect(hb, "out", blk, "in")
        self.assertRaisesExactly(
            gr.FlowgraphError,
            "In hierarchical block inner, input 0 is not connected internally",
            self.tb.start)

    def test_054_loop(self):
        src, add, blk, snk = source(), adder(), thru(), sink()
        self.tb.connect(src, (add, 0))
        self.tb.connect(add, blk)
        self.tb.connect(blk, (add, 1))
        self.tb.connect(blk, snk)
        self.assertRaisesExactly(gr.FlowgraphError, "flow graph has loops!", self.tb.start)

    def test_055_invalid_after_reconfiguration(self):
        # The flowgraph is validated again by unlock(), which also releases
        # the GIL.
        src, snk, blk = source(), sink(), thru()
        self.tb.connect(src, snk)
        self.tb.start()
        try:
            self.tb.lock()
            self.tb.disconnect(src, snk)
            self.tb.connect(src, blk)
            self.assertRaisesExactly(
                gr.FlowgraphError,
                "%s: insufficient connected output ports (1 needed, 0 connected)" % blk.identifier(),
                self.tb.unlock)
        finally:
            self.tb.stop()
            self.tb.wait()

    # gr.TopBlockStateError

    def test_060_start_while_running(self):
        src, snk = source(), sink()
        self.tb.connect(src, snk)
        self.tb.start()
        try:
            message = ("top_block::start: top block already running or wait() "
                       "not called after previous stop()")
            self.assertRaisesExactly(gr.TopBlockStateError, message, self.tb.start)
            self.assertRaisesExactly(gr.TopBlockStateError, message, self.tb.run)
        finally:
            self.tb.stop()
            self.tb.wait()

    def test_061_start_while_locked(self):
        src, snk = source(), sink()
        self.tb.connect(src, snk)
        self.tb.lock()
        self.assertRaisesExactly(gr.TopBlockStateError,
                                 "top_block::start: can't start with flow graph locked",
                                 self.tb.start)
        self.tb.unlock()

    def test_062_unpaired_unlock(self):
        self.assertRaisesExactly(gr.TopBlockStateError, "unpaired unlock() call",
                                 self.tb.unlock)
        self.tb.lock()
        self.tb.unlock()
        self.assertRaisesExactly(gr.TopBlockStateError, "unpaired unlock() call",
                                 self.tb.unlock)

    # Compatibility

    def test_070_existing_except_clauses_still_catch(self):
        src, snk, blk = source(numpy.complex64), sink(), thru()
        caught = []
        try:
            self.tb.connect(src, snk)
        except RuntimeError:
            caught.append("RuntimeError")
        except ValueError:
            caught.append("ValueError")
        try:
            self.tb.unlock()
        except ValueError:
            caught.append("ValueError")
        except RuntimeError:
            caught.append("RuntimeError")
        self.tb.connect(source(), blk)
        try:
            self.tb.start()
        except ValueError:
            caught.append("ValueError")
        except RuntimeError:
            caught.append("RuntimeError")
        self.assertEqual(caught, ["ValueError", "RuntimeError", "RuntimeError"])

        with self.assertRaises(ValueError):
            self.tb.connect((src, 1), snk)
        with self.assertRaises(RuntimeError):
            self.tb.run()

    def test_071_other_errors_stay_generic(self):
        a, b = thru(), thru()
        self.assertRaisesExactly(ValueError,
                                 "connect: src and destination blocks cannot be the same",
                                 self.tb.connect, a, a)
        self.assertRaisesExactly(ValueError,
                                 "disconnect: source and destination blocks cannot be the same",
                                 self.tb.disconnect, a, a)
        self.tb.msg_connect(a, "out", b, "in")
        self.assertRaisesExactly(RuntimeError, "connect called on already connected edge!",
                                 self.tb.msg_connect, a, "out", b, "in")
        self.tb.msg_disconnect(a, "out", b, "in")
        self.assertRaisesExactly(RuntimeError, "disconnect called on non-connected edge!",
                                 self.tb.msg_disconnect, a, "out", b, "in")
        self.assertRaisesExactly(
            RuntimeError,
            "Hierarchical blocks do not yet support arbitrary or variable numbers "
            "of inputs or outputs (ranged)",
            gr.hier_block2, "ranged", gr.io_signature(1, 2, 4), gr.io_signature(0, 0, 0))

    def test_072_errors_of_the_python_layer_unchanged(self):
        snk = sink()
        self.assertRaisesExactly(ValueError, "At least one block required for connect",
                                 self.tb.connect)
        self.assertRaisesExactly(ValueError, "At least one block required for disconnect",
                                 self.tb.disconnect)
        self.assertRaisesExactly(
            ValueError,
            "Unable to coerce endpoints: 'object' object is not subscriptable",
            self.tb.connect, object(), snk)

    def test_073_flowgraph_still_usable_after_errors(self):
        src, snk, blk = source(), sink(), thru()
        with self.assertRaises(gr.InvalidPortError):
            self.tb.connect((src, 1), blk)
        self.tb.connect(src, blk)
        with self.assertRaises(gr.AlreadyConnectedError):
            self.tb.connect(src, blk)
        with self.assertRaises(gr.FlowgraphError):
            self.tb.start()
        self.tb.connect(blk, snk)
        self.tb.start()
        with self.assertRaises(gr.TopBlockStateError):
            self.tb.start()
        self.tb.stop()
        self.tb.wait()
        self.tb.disconnect(src, blk)
        with self.assertRaises(gr.NotConnectedError):
            self.tb.disconnect(src, blk)


if __name__ == '__main__':
    gr_unittest.run(test_exception_classes)
