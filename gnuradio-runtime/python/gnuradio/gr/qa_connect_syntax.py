#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import collections.abc
import copy

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr.pubsub import pubsub

F32 = np.float32


########################################################################
# Blocks
########################################################################
class two_source(gr.sync_block):
    """Finite source with two outputs: data on port 0, 10 * data on port 1."""

    def __init__(self, data=(1, 2, 3, 4)):
        gr.sync_block.__init__(self, "two_source", None, [F32, F32])
        self.data = np.asarray(data, dtype=F32)
        self.pos = 0

    def work(self, input_items, output_items):
        n = min(len(output_items[0]), len(self.data) - self.pos)
        if n == 0:
            return -1
        output_items[0][:n] = self.data[self.pos:self.pos + n]
        output_items[1][:n] = 10 * self.data[self.pos:self.pos + n]
        self.pos += n
        return n


class scale(gr.sync_block):
    """One input, one output, numbered ports."""

    def __init__(self, factor=2):
        gr.sync_block.__init__(self, "scale", [F32], [F32])
        self.factor = factor

    def work(self, input_items, output_items):
        output_items[0][:] = self.factor * input_items[0]
        return len(output_items[0])


class weigh(gr.sync_block):
    """Named ports: total = a + 100 * b."""

    def __init__(self):
        gr.sync_block.__init__(self, "weigh", in_sig={"a": F32, "b": F32}, out_sig={"total": F32})

    def work(self, inp, out):
        out.total[:] = inp.a + 100 * inp.b
        return len(out.total)


class vec_sink(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "vec_sink", [F32], None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return list(np.concatenate(self.chunks)) if self.chunks else []


class scale_hier(gr.hier_block2):
    """A hier block connected inside with the new forms."""

    def __init__(self, factor=3, **names):
        gr.hier_block2.__init__(self, "scale_hier", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4), **names)
        self.inner = scale(factor)
        if names:
            self.connect(self["x"] >> self.inner >> self["y"])
        else:
            self.connect(self[0] >> self.inner >> self)


# The shape of gr-uhd's uhd_siggen_base.USRPSiggen: a flowgraph that is
# also a dict.
class pubsub_top(gr.top_block, pubsub):
    def __init__(self):
        gr.top_block.__init__(self, "pubsub_top")
        pubsub.__init__(self)


class pubsub_hier(gr.hier_block2, pubsub):
    def __init__(self):
        gr.hier_block2.__init__(self, "pubsub_hier", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))
        pubsub.__init__(self)
        self.inner = scale(5)
        self.connect(self, self.inner, self)


class pubsub_block(gr.sync_block, pubsub):
    def __init__(self):
        gr.sync_block.__init__(self, "pubsub_block", [F32], [F32])
        pubsub.__init__(self)

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class old_sequence(object):
    """Iterable through __getitem__ alone."""

    def __getitem__(self, index):
        if index > 2:
            raise IndexError(index)
        return 10 * index


class shifter(object):
    def __rshift__(self, other):
        return ("shifted", other)

    def __rrshift__(self, other):
        return ("rshifted", other)


def run(tb):
    tb.run()
    return tb


def unpack(obj):
    first, second = obj
    return first, second


class test_connect_syntax(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()
        self.src = two_source()
        self.snk = vec_sink()

    def tearDown(self):
        self.tb = None

    def drain(self, port, tb=None):
        """Every output of the source has to go somewhere."""
        self.null = vec_sink()
        (tb or self.tb).connect((self.src, port), self.null)

    def kinds(self):
        """One block of each kind: Python block, C++ block, hier block, top block."""
        self.keep = scale()
        return [self.keep, self.keep.to_basic_block(), scale_hier(), gr.top_block()]

    def assertConnected(self, src, dst, connected=True):
        """An edge exists if, and only if, it can be disconnected. Puts it back."""
        try:
            self.tb.disconnect(src, dst)
        except ValueError:
            self.assertFalse(connected, "not connected")
            return
        self.tb.connect(src, dst)
        self.assertTrue(connected, "connected")

    # ------------------------------------------------------------------
    # block[port]
    # ------------------------------------------------------------------
    def test_001_block_port_is_the_tuple(self):
        blk = scale()
        for block in (blk, blk.to_basic_block(), scale_hier()):
            port = block[1]
            self.assertIsInstance(port, gr.block_port)
            self.assertIsInstance(port, tuple)
            self.assertEqual(port, (block, 1))
            self.assertEqual(hash(port), hash((block, 1)))
            self.assertIs(port.block, block)
            self.assertEqual(port.port, 1)
            self.assertIs(port[0], block)
            self.assertEqual(port[1], 1)
            self.assertEqual(len(port), 2)
            self.assertEqual(unpack(port), (block, 1))
            self.assertFalse(hasattr(port, "to_basic_block"))
            self.assertEqual(copy.copy(port), port)
            self.assertIs(type(copy.copy(port)), gr.block_port)
        self.assertEqual(blk["a"], (blk, "a"))
        self.assertEqual(gr.block_port(blk, 0), blk[0])
        self.assertEqual(repr(blk[1]), "<gr.block_port scale[1]>")
        self.assertEqual(repr(blk["a"]), "<gr.block_port scale['a']>")
        with self.assertRaises(AttributeError):
            port.port = 2

    def test_002_numpy_integer_port(self):
        port = self.src[np.int64(1)]
        self.assertEqual(port, (self.src, 1))
        self.assertIs(type(port.port), int)

    def test_003_reserved_and_wrong_keys(self):
        blk = scale()
        for block in (blk, blk.to_basic_block(), scale_hier()):
            with self.assertRaisesRegex(TypeError, "a slice of ports is not supported"):
                block[0:2]
            with self.assertRaisesRegex(TypeError, "a slice of ports is not supported"):
                block[:]
            with self.assertRaisesRegex(IndexError, "a port number cannot be negative"):
                block[-1]
            with self.assertRaisesRegex(TypeError, "a port is a number or a port name \\(str\\), not float"):
                block[1.0]
            with self.assertRaisesRegex(TypeError, "not tuple"):
                block[0, 1]
            with self.assertRaisesRegex(TypeError, "not NoneType"):
                block[None]
        with self.assertRaisesRegex(TypeError, "expected a block, got int"):
            gr.block_port(3, 0)

    def test_004_top_block_is_not_subscriptable(self):
        with self.assertRaisesRegex(TypeError, "^'top_block' object is not subscriptable$"):
            self.tb[0]
        with self.assertRaisesRegex(TypeError, "^'top_block' object is not subscriptable$"):
            self.tb["x"]

    def test_005_connect_with_block_port(self):
        blk = weigh()
        self.tb.connect(self.src[0], blk[0])
        self.tb.connect(self.src[1], blk["b"])
        self.tb.connect(blk["total"], self.snk[0])
        run(self.tb)
        self.assertEqual(self.snk.data(), [1001, 2002, 3003, 4004])

    def test_006_block_port_mixed_with_other_endpoints(self):
        blk = scale()
        self.tb.connect(self.src[1], blk, (self.snk, 0))
        self.drain(0)
        run(self.tb)
        self.assertEqual(self.snk.data(), [20, 40, 60, 80])

    # ------------------------------------------------------------------
    # >>
    # ------------------------------------------------------------------
    def test_010_chain_of_blocks(self):
        blk = scale()
        made = self.src >> blk >> self.snk
        self.assertIsInstance(made, gr.port_chain)
        self.assertEqual(len(made.endpoints), 3)
        for got, expected in zip(made.endpoints, (self.src, blk, self.snk)):
            self.assertIs(got, expected)
        self.assertEqual(repr(made), "<gr.port_chain two_source >> scale >> vec_sink>")
        self.tb.connect(made)
        self.drain(1)
        run(self.tb)
        self.assertEqual(self.snk.data(), [2, 4, 6, 8])

    def test_011_chain_connects_nothing_by_itself(self):
        blk = scale()
        made = self.src >> blk >> self.snk
        self.assertConnected(self.src, blk, False)
        self.assertConnected(blk, self.snk, False)
        self.tb.connect(made)
        self.assertConnected(self.src, blk)
        self.assertConnected(blk, self.snk)

    def test_012_ports_and_tuples_in_a_chain(self):
        blk = weigh()
        self.tb.connect(self.src[1] >> (blk, 1))
        self.tb.connect((self.src, 0) >> blk["a"])
        self.tb.connect(blk["total"] >> self.snk)
        self.assertEqual(repr(self.src[1] >> (blk, 1)), "<gr.port_chain two_source[1] >> weigh[1]>")
        run(self.tb)
        self.assertEqual(self.snk.data(), [1001, 2002, 3003, 4004])

    def test_013_names_in_a_chain(self):
        # A name in the middle would have to be an input and an output.
        first, second = scale_hier(3, input_names=["x"], output_names=["y"]), weigh()
        self.tb.connect(self.src[1] >> first["x"])
        self.tb.connect(first["y"] >> second["b"])
        self.tb.connect(self.src >> second["a"])
        self.tb.connect(second["total"] >> self.snk)
        run(self.tb)
        self.assertEqual(self.snk.data(), [3001, 6002, 9003, 12004])

    def test_014_chains_join(self):
        one, two, three = scale(2), scale(3), scale(5)
        head = self.src >> one
        tail = three >> self.snk
        whole = head >> two >> tail
        self.assertEqual(len(head.endpoints), 2)
        self.assertEqual(len(tail.endpoints), 2)
        self.assertEqual(len(whole.endpoints), 5)
        self.assertEqual(len(((self.src, 0) >> head).endpoints), 3)
        self.tb.connect(whole)
        self.drain(1)
        run(self.tb)
        self.assertEqual(self.snk.data(), [30, 60, 90, 120])

    def test_015_chain_class(self):
        blk = weigh()
        made = gr.port_chain(self.src, (blk, "a"), self.snk[0])
        self.assertEqual(repr(made), "<gr.port_chain two_source >> weigh['a'] >> vec_sink[0]>")
        self.assertEqual(len(gr.port_chain(self.src >> blk, self.snk).endpoints), 3)
        with self.assertRaisesRegex(ValueError, "at least two endpoints"):
            gr.port_chain(self.src)
        with self.assertRaisesRegex(TypeError, "int is not a block"):
            gr.port_chain(self.src, 3)
        with self.assertRaises(AttributeError):
            made.endpoints = ()
        with self.assertRaises(TypeError):
            iter(made)

    def test_016_cpp_blocks(self):
        # The C++ block_gateway behind a Python block stands for a C++ block.
        blk = scale()
        src, cpp, snk = self.src.to_basic_block(), blk.to_basic_block(), self.snk.to_basic_block()
        self.assertIsInstance(cpp, gr.gr_python.basic_block)
        self.assertNotIsInstance(cpp, gr.gateway.gateway_block)
        self.assertIsInstance(src >> cpp, gr.port_chain)
        self.assertIsInstance((src, 1) >> cpp, gr.port_chain)
        self.assertIsInstance(self.src >> cpp, gr.port_chain)
        self.assertIsInstance(cpp >> self.snk, gr.port_chain)
        self.tb.connect(src[1] >> cpp[0] >> snk)
        self.drain(0)
        run(self.tb)
        self.assertEqual(self.snk.data(), [20, 40, 60, 80])

    def test_017_hier_blocks(self):
        numbered, named = scale_hier(3), scale_hier(7, input_names=["x"], output_names=["y"])
        self.tb.connect(self.src >> numbered[0] >> named["x"])
        self.tb.connect(named["y"] >> self.snk)
        self.drain(1)
        run(self.tb)
        self.assertEqual(self.snk.data(), [21, 42, 63, 84])

    def test_018_what_is_not_an_endpoint(self):
        blk = scale()
        for block in (blk, blk.to_basic_block(), scale_hier(), blk[0], blk >> self.snk):
            for other in (1, "x", None, 1.5, {}, [blk, 0], [blk, self.snk]):
                with self.assertRaisesRegex(TypeError, "unsupported operand type"):
                    block >> other
                with self.assertRaisesRegex(TypeError, "unsupported operand type"):
                    other >> block
            for other in ((blk, 1, 2), (blk,), (1, 2), ()):
                with self.assertRaisesRegex(TypeError, "a tuple endpoint is \\(block, port\\)"):
                    block >> other
                with self.assertRaisesRegex(TypeError, "a tuple endpoint is \\(block, port\\)"):
                    other >> block
        # Two plain tuples: Python never asks a block.
        with self.assertRaisesRegex(TypeError, "unsupported operand type"):
            (blk, 0) >> (self.snk, 0)

    def test_019_numpy_operands(self):
        blk = scale()
        for block in (blk, blk.to_basic_block(), scale_hier(), self.tb):
            for other in (np.int64(1), np.float32(1), np.array([1, 2, 3]), np.zeros(4, dtype=F32)):
                with self.assertRaises(TypeError):
                    block >> other
                with self.assertRaises(TypeError):
                    other >> block
            # Comparing an array of blocks is still done by numpy.
            self.assertEqual((np.array([block, None], dtype=object) == block).tolist(), [True, False])

    # ------------------------------------------------------------------
    # connect and disconnect
    # ------------------------------------------------------------------
    def test_020_chain_must_be_the_only_argument(self):
        blk, other = scale(), scale()
        for args in ((self.src >> blk, self.snk), (self.src, blk >> self.snk), (self.src >> blk, other >> self.snk)):
            with self.assertRaisesRegex(ValueError, "^connect: a chain made with >> must be the only argument"):
                self.tb.connect(*args)
            with self.assertRaisesRegex(ValueError, "^disconnect: a chain made with >> must be the only argument"):
                self.tb.disconnect(*args)
        self.assertConnected(self.src, blk, False)

    def test_021_disconnect(self):
        blk = scale()
        made = self.src >> blk >> self.snk
        self.tb.connect(made)
        self.tb.disconnect(self.src >> blk)
        self.assertConnected(self.src, blk, False)
        self.assertConnected(blk, self.snk)
        self.tb.disconnect(blk[0], self.snk[0])
        self.assertConnected(blk, self.snk, False)
        # The chain can be used again.
        self.tb.connect(made)
        self.tb.disconnect(made)
        self.assertConnected(self.src, blk, False)
        self.assertConnected(blk, self.snk, False)
        with self.assertRaisesRegex(ValueError, "cannot disconnect edge"):
            self.tb.disconnect(made)
        self.tb.connect(self.src[1] >> blk >> self.snk)
        self.drain(0)
        run(self.tb)
        self.assertEqual(self.snk.data(), [20, 40, 60, 80])

    def test_022_errors_come_from_connect(self):
        named, plain = weigh(), scale()
        # Nothing is checked when the port or the chain is made ...
        chains = [
            (self.src >> named["zz"],
             "^connect: weigh 'weigh' has no input port named 'zz'; its input ports are: a, b$"),
            (named["a"] >> self.snk,
             "^connect: weigh 'weigh' has no output port named 'a' \\('a' is one of its input ports, but here the "
             "block is used as a source\\); its output ports are: total$"),
            (self.src >> plain["x"],
             "^connect: the ports of scale 'scale' have no names; use a port number instead of 'x'$"),
            (self.src >> plain.to_basic_block()["x"],
             "^connect: the ports of block_gateway 'scale' have no names; use a port number instead of 'x'$"),
            (self.src[7] >> plain, "^port number 7 exceeds max of 1$"),
            (self.src >> plain[3], "^port number 3 exceeds max of 0$"),
        ]
        # ... and connect says what the tuple form says.
        for made, message in chains:
            with self.assertRaisesRegex(ValueError, message):
                self.tb.connect(made)
            with self.assertRaisesRegex(ValueError, message):
                self.tb.connect(*made.endpoints)
        # A bad name stops the call before the first edge.
        with self.assertRaises(ValueError):
            self.tb.connect(self.src >> plain >> named["zz"])
        self.assertConnected(self.src, plain, False)

    def test_023_existing_forms(self):
        blk, named = scale(), weigh()
        # With fan-out and fan-in in connect, a list is a fan: a named endpoint is a tuple.
        self.tb.connect(self.src, blk.to_basic_block(), (named, "a"))
        self.tb.connect((self.src, 1), (named, 1))
        self.tb.connect((named, "total", "ignored"), self.snk)
        run(self.tb)
        self.assertEqual(self.snk.data(), [1002, 2004, 3006, 4008])
        tb = gr.top_block()
        with self.assertRaisesRegex(ValueError, "^At least one block required for connect$"):
            tb.connect()
        with self.assertRaisesRegex(ValueError, "^At least two endpoints required for connect$"):
            tb.connect((blk, 0))
        with self.assertRaisesRegex(ValueError, "^At least two endpoints required for connect$"):
            tb.connect(blk[0])
        with self.assertRaisesRegex(ValueError, "^Unable to coerce endpoints: 'int' object is not subscriptable$"):
            tb.connect(blk, 3)
        with self.assertRaises(IndexError):
            tb.connect((blk,), blk)

    def test_024_msg_connect_messages(self):
        # A block given where a (block, port) pair belongs: same message as ever.
        blk = scale()
        for block, name in ((blk, "scale"), (blk.to_basic_block(), "gnuradio.gr.gr_python.block_gateway"),
                            (scale_hier(), "scale_hier"), (gr.top_block(), "top_block")):
            message = "^Unable to coerce endpoints: cannot unpack non-iterable {} object$".format(name)
            with self.assertRaisesRegex(ValueError, message):
                self.tb.msg_connect(block, "out")
            with self.assertRaisesRegex(ValueError, message):
                self.tb.msg_disconnect((block, "out"), block)
        with self.assertRaisesRegex(ValueError, "^Unable to coerce endpoints: cannot unpack non-iterable int object$"):
            self.tb.msg_connect(1, 2)
        with self.assertRaisesRegex(ValueError, "^Unable to coerce endpoints: not enough values to unpack"):
            self.tb.msg_connect((blk,), (blk, "in"))

    # ------------------------------------------------------------------
    # A block is no container
    # ------------------------------------------------------------------
    def test_030_blocks_are_not_iterable(self):
        for block in self.kinds():
            name = type(block).__name__
            with self.assertRaisesRegex(TypeError, "object is not iterable$", msg=name):
                iter(block)
            with self.assertRaisesRegex(TypeError, "object is not iterable$", msg=name):
                list(block)
            with self.assertRaisesRegex(TypeError, "is not iterable$|is not a container or iterable$", msg=name):
                0 in block
            with self.assertRaises(TypeError, msg=name):
                unpack(block)
            with self.assertRaises(TypeError, msg=name):
                len(block)
            with self.assertRaises(TypeError, msg=name):
                for _ in block:
                    self.fail("iterated")
            self.assertTrue(block, name)
            self.assertNotIsInstance(block, collections.abc.Iterable, name)
            self.assertNotIsInstance(block, collections.abc.Sequence, name)
            self.assertNotIsInstance(block, collections.abc.Mapping, name)

    def test_031_numpy_sees_one_object(self):
        for block in self.kinds():
            array = np.asarray(block)
            self.assertEqual((array.shape, array.dtype), ((), np.dtype(object)))
            self.assertIs(array.item(), block)
            array = np.array([block, block])
            self.assertEqual((array.shape, array.dtype), ((2,), np.dtype(object)))

    # ------------------------------------------------------------------
    # Classes that are also containers
    # ------------------------------------------------------------------
    def check_pubsub(self, obj):
        cls = type(obj)
        self.assertIs(cls.__getitem__, pubsub.__getitem__)
        self.assertIs(cls.__setitem__, pubsub.__setitem__)
        self.assertIs(cls.__iter__, dict.__iter__)
        self.assertIs(cls.__contains__, dict.__contains__)
        self.assertIs(cls.__len__, dict.__len__)
        seen = []
        obj.subscribe("rate", seen.append)
        obj["rate"] = 5
        obj["x"] = 1
        obj[0] = "zero"
        # A Python block has a publish() of its own, for message ports
        pubsub.publish(obj, "pub", lambda: 42)
        self.assertEqual((obj["rate"], obj["x"], obj[0], obj["pub"], obj["missing"]), (5, 1, "zero", 42, None))
        self.assertEqual(seen, [5])
        self.assertIn("rate", obj)
        self.assertIn(0, obj)
        self.assertNotIn("nope", obj)
        self.assertEqual(list(obj), ["rate", "x", 0, "pub", "missing"])
        self.assertEqual([key for key in obj], list(obj.keys()))
        self.assertEqual(len(obj), 5)
        self.assertEqual(dict(obj), {"rate": 5, "x": 1, 0: "zero", "pub": None, "missing": None})
        self.assertEqual(obj.get("rate"), 5)
        self.assertIsInstance(obj, collections.abc.Iterable)
        self.assertIsInstance(obj, dict)
        first, second, *rest = obj
        self.assertEqual((first, second), ("rate", "x"))
        obj["rate"] = 6
        self.assertEqual(seen, [5, 6])
        self.assertNotIsInstance(obj[1], gr.block_port)

    def test_040_pubsub_top_block(self):
        tb = pubsub_top()
        self.check_pubsub(tb)
        blk = scale()
        tb.connect(self.src >> blk >> self.snk)
        self.drain(1, tb)
        run(tb)
        self.assertEqual(self.snk.data(), [2, 4, 6, 8])

    def test_041_pubsub_hier_block(self):
        hier = pubsub_hier()
        self.check_pubsub(hier)
        # It has no block[port], but is an endpoint as before, and >> has no rival in a dict.
        self.tb.connect((self.src, 1), (hier, 0))
        self.tb.connect(hier >> self.snk)
        self.drain(0)
        run(self.tb)
        self.assertEqual(self.snk.data(), [50, 100, 150, 200])

    def test_042_pubsub_python_block(self):
        blk = pubsub_block()
        self.check_pubsub(blk)
        self.tb.connect(self.src >> blk >> self.snk)
        self.drain(1)
        run(self.tb)
        self.assertEqual(self.snk.data(), [1, 2, 3, 4])

    def test_043_subclass_of_a_mixed_class(self):
        class derived(pubsub_top):
            pass

        self.check_pubsub(derived())

    def test_044_old_style_sequence(self):
        class top(gr.top_block, old_sequence):
            pass

        class hier(gr.hier_block2, old_sequence):
            def __init__(self):
                gr.hier_block2.__init__(self, "hier", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))

        for obj in (top(), hier()):
            self.assertEqual(obj[1], 10)
            self.assertEqual(list(obj), [0, 10, 20])
            self.assertIn(20, obj)
            self.assertNotIn(30, obj)
            self.assertEqual(type(iter(obj)), type(iter(old_sequence())))

    def test_045_mixin_with_rshift(self):
        class top(gr.top_block, shifter):
            pass

        class hier(gr.hier_block2, shifter):
            def __init__(self):
                gr.hier_block2.__init__(self, "hier", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))

        class block(gr.sync_block, shifter):
            def __init__(self):
                gr.sync_block.__init__(self, "block", [F32], [F32])

        blk = scale()
        for obj in (top(), hier(), block()):
            self.assertEqual(obj >> blk, ("shifted", blk))
            self.assertEqual(1 >> obj, ("rshifted", 1))
        # Only what the mixin has is left to it.
        self.assertEqual(hier()[0].port, 0)
        self.assertEqual(block()["x"].port, "x")
        with self.assertRaises(TypeError):
            iter(block())

    def test_046_methods_of_the_class_itself(self):
        class own(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "own", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))

            def __getitem__(self, key):
                return ("own", key)

            def __iter__(self):
                return iter("ab")

        self.assertEqual(own()[0], ("own", 0))
        self.assertEqual(list(own()), ["a", "b"])
        self.assertIsInstance(own() >> self.snk, gr.port_chain)

        class own_iter(gr.top_block, old_sequence):
            def __iter__(self):
                return iter("ab")

        class not_iterable(gr.top_block, pubsub):
            __iter__ = None

        self.assertEqual(own_iter()[1], 10)
        self.assertEqual(list(own_iter()), ["a", "b"])
        with self.assertRaises(TypeError):
            iter(not_iterable())

    def test_047_names_in_gr(self):
        self.assertIs(gr.block_port, gr.connect_syntax.block_port)
        self.assertIs(gr.port_chain, gr.connect_syntax.port_chain)
        # The C++ classes of the flowgraph keep their names.
        # gr.chain is the name of something else: the hier block made from blocks in series.
        self.assertEqual(gr.chain.__module__, "gnuradio.gr.hier_block2")
        self.assertFalse(hasattr(gr.connect_syntax, "chain"))
        self.assertIs(gr.endpoint, gr.gr_python.endpoint)
        self.assertIs(gr.edge, gr.gr_python.edge)


if __name__ == '__main__':
    gr_unittest.run(test_connect_syntax)
