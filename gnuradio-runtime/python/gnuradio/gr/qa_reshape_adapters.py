#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# The adapters of connect() for the shape of the items: gr.reshape and
# gr.flatten, which insert no block, gr.transpose and gr.moveaxis, which
# become a Python block of the runtime, and gr.to_vector with a shape.
# Data is compared element by element with values that differ in every
# position, so a wrong axis order fails.

import contextlib
import gc
import sys
import types
import warnings

import numpy as np

from gnuradio import gr, gr_unittest

F32 = np.float32
C64 = np.complex64
MISSING = object()
UNUSED = ", unresolved: not used in connect() yet>"
NO_BLOCK = ": declares the shape of the items in connect(), no block>"


class source(gr.sync_block):
    """Outputs the given items (an array of shape (items,) + item shape) once."""

    def __init__(self, item=F32, data=None, name='source'):
        gr.sync_block.__init__(self, name, in_sig=None, out_sig=[item])
        self.data = data
        self.sent = 0

    def work(self, input_items, output_items):
        if self.data is None or self.sent == len(self.data):
            return -1
        n = min(len(output_items[0]), len(self.data) - self.sent)
        output_items[0][:n] = self.data[self.sent:self.sent + n]
        self.sent += n
        return n


class sink(gr.sync_block):
    """Keeps the arrays it is given."""

    def __init__(self, item=F32, name='sink'):
        gr.sync_block.__init__(self, name, in_sig=[item], out_sig=None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


class thru(gr.sync_block):
    """Copies its input, declared as in_item, to its output, declared as out_item."""

    def __init__(self, in_item=F32, out_item=None, name='thru'):
        gr.sync_block.__init__(self, name, in_sig=[in_item], out_sig=[in_item if out_item is None else out_item])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0].reshape(output_items[0].shape)
        return len(output_items[0])


class two_in(gr.sync_block):
    def __init__(self, item):
        gr.sync_block.__init__(self, 'two_in', in_sig=[item, item], out_sig=None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class untyped(gr.hier_block2):
    """A block of which, as of a C++ block, only the item sizes are known, around a Python block."""

    def __init__(self, inner):
        ins, outs = gr.stream_ports(inner)
        gr.hier_block2.__init__(self, 'untyped',
                                gr.io_signature(len(ins), len(ins), ins[0].itemsize if ins else 0),
                                gr.io_signature(len(outs), len(outs), outs[0].itemsize if outs else 0))
        self.inner = inner
        if ins:
            self.connect(self, inner)
        if outs:
            self.connect(inner, self)


def numbered(items, shape, dtype=F32):
    """items items of the given shape, in which every element has another value."""
    count = int(np.prod(shape))
    return np.arange(items * count, dtype=dtype).reshape((items,) + tuple(shape))


def run(*points):
    tb = gr.top_block()
    tb.connect(*points)
    tb.run()
    return tb


@contextlib.contextmanager
def no_warnings(test):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        yield
    test.assertEqual([str(record.message) for record in caught], [])


@contextlib.contextmanager
def fake_gr_blocks():
    """Have gr.to_vector get a Python block that joins items in place of blocks.stream_to_vector."""
    module = types.ModuleType('gnuradio.blocks')
    module.made = []
    module.kept = []

    class join(gr.decim_block):
        def __init__(self, itemsize, n):
            gr.decim_block.__init__(self, 'stream_to_vector', in_sig=[(np.uint8, (itemsize,))],
                                    out_sig=[(np.uint8, (itemsize * n,))], decim=n)
            self.n = n

        def work(self, input_items, output_items):
            n = len(output_items[0])
            output_items[0][:] = input_items[0][:n * self.n].reshape(n, -1)
            return n

    def stream_to_vector(itemsize, n):
        module.made.append((itemsize, n))
        module.kept.append(untyped(join(itemsize, n)))
        return module.kept[-1]

    module.stream_to_vector = stream_to_vector
    before = sys.modules.get('gnuradio.blocks', MISSING)
    sys.modules['gnuradio.blocks'] = module
    try:
        yield module
    finally:
        if before is MISSING:
            del sys.modules['gnuradio.blocks']
        else:
            sys.modules['gnuradio.blocks'] = before


class test_reshape_adapters(gr_unittest.TestCase):

    def raises(self, exception, call, *args):
        with self.assertRaises(exception) as caught:
            call(*args)
        return str(caught.exception)

    def refused(self, text, *points, **kwargs):
        """connect(*points) is a ValueError with text in it, raised before anything is connected."""
        tb = kwargs.get('tb') or gr.top_block()
        message = self.raises(ValueError, tb.connect, *points)
        self.assertIn(text, message)
        self.assertEqual(tb.connections(), [])
        self.assertEqual(tb.blocks(), [])
        return message

    # ---- arguments -------------------------------------------------------

    def test_001_reshape_arguments(self):
        self.assertEqual(gr.reshape((4, 8)).shape, (4, 8))
        self.assertEqual(gr.reshape(4, 8).shape, (4, 8))
        self.assertEqual(gr.reshape([2, 3, 4]).shape, (2, 3, 4))
        self.assertEqual(gr.reshape((4, -1)).shape, (4, -1))
        self.assertEqual(gr.reshape(32).shape, (32,))
        self.assertEqual(gr.reshape(np.int64(2), np.int16(3)).shape, (2, 3))
        self.assertEqual(repr(gr.reshape((4, 8))), "<gr.reshape((4, 8))" + NO_BLOCK)
        self.assertEqual(repr(gr.reshape(-1, 8)), "<gr.reshape((-1, 8))" + NO_BLOCK)
        self.assertEqual(repr(gr.flatten()), "<gr.flatten()" + NO_BLOCK)
        self.assertEqual(self.raises(TypeError, gr.reshape),
                         "gr.reshape(shape): the shape is missing, as in gr.reshape((4, 8))")
        self.assertEqual(self.raises(ValueError, gr.reshape, ()),
                         "gr.reshape(shape): the shape must have at least one dimension")
        self.assertEqual(self.raises(ValueError, gr.reshape, (4, 0)),
                         "gr.reshape(shape): every dimension of the shape must be at least 1 (or -1 for the one "
                         "to work out), not 0")
        self.assertEqual(self.raises(ValueError, gr.reshape, (-1, -1)),
                         "gr.reshape(shape): only one dimension of the shape can be -1, not 2 of (-1, -1)")
        self.assertEqual(self.raises(ValueError, gr.reshape, -2, 4),
                         "gr.reshape(shape): every dimension of the shape must be at least 1 (or -1 for the one "
                         "to work out), not -2")
        for bad in ('48', 4.0, (4, 8.0), (4, '8'), (4, True), None, {4, 8}, ((4, 8),)):
            self.assertIn("gr.reshape(shape): ", self.raises(TypeError, gr.reshape, bad))
        with self.assertRaises(TypeError):
            gr.flatten(4)

    def test_002_a_declaration_is_not_a_block(self):
        for adapter in (gr.reshape((4, 8)), gr.flatten()):
            self.assertIsNone(adapter.block)
            self.assertFalse(adapter.resolved)
            text = adapter._call_text()
            message = ("{0} is not a block and does not become one: it only says, between two endpoints in "
                       "connect(), what shape the items have, as in tb.connect(src, {0}, dst), where src is "
                       "connected to dst".format(text))
            self.assertEqual(self.raises(RuntimeError, adapter.to_basic_block), message)
            self.assertIn(message, self.raises(AttributeError, getattr, adapter, 'name'))
            self.assertIn("is not a block: it has no stream signature",
                          self.raises(TypeError, gr.stream_ports, adapter))
            with self.assertRaises(TypeError):
                gr.stream_port_of(adapter, 'output')

    def test_003_transpose_arguments(self):
        self.assertEqual(gr.transpose(1, 0).axes, (1, 0))
        self.assertEqual(gr.transpose((2, 0, 1)).axes, (2, 0, 1))
        self.assertEqual(gr.transpose([0, -1, 1]).axes, (0, -1, 1))
        self.assertIsNone(gr.transpose().axes)
        self.assertEqual(repr(gr.transpose(1, 0)), "<gr.transpose(1, 0)" + UNUSED)
        self.assertEqual(repr(gr.transpose()), "<gr.transpose()" + UNUSED)
        adapter = gr.transpose(np.int64(1), 0)
        self.assertEqual((adapter.axes, adapter.block, adapter.resolved, adapter.order), ((1, 0), None, False, None))
        self.assertEqual(self.raises(ValueError, gr.transpose, 1, 1),
                         "gr.transpose(*axes): the axes must be different ones, not (1, 1)")
        self.assertEqual(self.raises(TypeError, gr.transpose, 1, 'a'),
                         "gr.transpose(*axes): the axes are ints, as in gr.transpose(1, 0), not 'a'")
        for bad in ((1.0, 0), ((1, 0), 2), (None,), (True, 0)):
            with self.assertRaises(TypeError):
                gr.transpose(*bad)
        self.assertIn("is not a block yet", self.raises(RuntimeError, gr.transpose(1, 0).to_basic_block))

    def test_004_moveaxis_arguments(self):
        adapter = gr.moveaxis(-1, 0)
        self.assertEqual((adapter.source, adapter.destination, adapter.order), ((-1,), (0,), None))
        self.assertEqual(repr(adapter), "<gr.moveaxis(-1, 0)" + UNUSED)
        adapter = gr.moveaxis((0, 1), [1, 2])
        self.assertEqual((adapter.source, adapter.destination), ((0, 1), (1, 2)))
        self.assertEqual(repr(adapter), "<gr.moveaxis((0, 1), [1, 2])" + UNUSED)
        self.assertEqual(self.raises(ValueError, gr.moveaxis, (0, 1), 0),
                         "gr.moveaxis(source, destination): as many axes are needed in source as in destination, "
                         "not (0, 1) and (0,)")
        for bad in ((1.0, 0), (0, 'a'), ((0, None), (1, 2)), (None, 0)):
            self.assertIn("gr.moveaxis(source, destination): the axes are ints, or tuples of ints, not ",
                          self.raises(TypeError, gr.moveaxis, *bad))
        with self.assertRaises(TypeError):
            gr.moveaxis(0)

    def test_005_to_vector_shape_argument(self):
        adapter = gr.to_vector((4, 8))
        self.assertEqual((adapter.n, adapter.shape, adapter.resolved), (32, (4, 8), False))
        self.assertEqual(repr(adapter), "<gr.to_vector((4, 8))" + UNUSED)
        self.assertEqual(repr(gr.to_vector((2, 3, 4), F32)), "<gr.to_vector((2, 3, 4), numpy.float32)" + UNUSED)
        self.assertEqual(gr.to_vector((np.int64(2), 3)).shape, (2, 3))
        # a number, as before
        adapter = gr.to_vector(32)
        self.assertEqual((adapter.n, adapter.shape), (32, (32,)))
        self.assertEqual(repr(adapter), "<gr.to_vector(32)" + UNUSED)
        self.assertEqual(self.raises(ValueError, gr.to_vector, (4, 0)),
                         "gr.to_vector(n): every dimension of the shape must be at least 1, not 0")
        self.assertEqual(self.raises(ValueError, gr.to_vector, (4, -1)),
                         "gr.to_vector(n): every dimension of the shape must be at least 1, not -1")
        self.assertEqual(self.raises(TypeError, gr.to_vector, (4, 'a')),
                         "gr.to_vector(n): every dimension of the shape is an int, not 'a'")
        # not a shape: the error that it was
        for bad in ((4,), (), [4, 8], 1.5):
            self.assertEqual(self.raises(TypeError, gr.to_vector, bad),
                             "gr.to_vector(n): n is the number of items in one vector, an int, not {!r}".format(bad))

    # ---- gr.reshape: between Python blocks -------------------------------

    def test_010_reshape_a_vector_to_a_matrix(self):
        flat = numbered(5, (6,))
        src, dst = source(gr.vector(F32, 6), flat), sink(gr.matrix(F32, 2, 3))
        with no_warnings(self):
            run(src, gr.reshape((2, 3)), dst)
        out = dst.data()
        self.assertEqual(out.shape, (5, 2, 3))
        for i in range(5):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, r, c], flat[i, r * 3 + c])

    def test_011_reshape_a_matrix_to_another(self):
        data = numbered(5, (2, 3))
        src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 3, 2))
        with no_warnings(self):
            run(src, gr.reshape((3, 2)), dst)
        out = dst.data()
        self.assertEqual(out.shape, (5, 3, 2))
        for i in range(5):
            for r in range(3):
                for c in range(2):
                    # the samples keep their order: number r * 2 + c of the item
                    self.assertEqual(out[i, r, c], data[i, (r * 2 + c) // 3, (r * 2 + c) % 3])
        # and it is not the transpose
        self.assertNotEqual(out[0, 0, 1], data[0, 1, 0])
        # without the adapter the same connection is warned about
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            gr.top_block().connect(src, dst)
        self.assertEqual([record.category for record in caught], [gr.PortTypeWarning])
        self.assertIn("say so with gr.reshape((3, 2)) between the two in connect", str(caught[0].message))

    def test_012_no_block_and_what_the_flowgraph_reports(self):
        tb = gr.top_block()
        src, dst = source(gr.matrix(F32, 2, 3)), sink(gr.matrix(F32, 3, 2))
        adapter = gr.reshape((3, 2))
        with no_warnings(self):
            tb.connect(src, adapter, dst)
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        self.assertIs(tb.connections()[0].src, src)
        self.assertIs(tb.connections()[0].dst, dst)
        self.assertEqual(tb.blocks(), [src, dst])
        self.assertIsNone(adapter.block)
        self.assertFalse(adapter.resolved)
        self.assertEqual(repr(adapter), "<gr.reshape((3, 2))" + NO_BLOCK)
        # the ports are what they were
        self.assertEqual(gr.stream_port_of(src, 'output').shape, (2, 3))
        self.assertEqual(gr.stream_port_of(dst, 'input').shape, (3, 2))
        # src is connected to dst: the input is taken
        with self.assertRaises(ValueError):
            tb.connect(source(gr.matrix(F32, 3, 2)), dst)
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        # disconnect with the arguments of connect
        tb.disconnect(src, adapter, dst)
        self.assertEqual((tb.connections(), tb.blocks()), ([], []))
        # with another adapter of any shape, and with the two blocks alone
        tb.connect(src, adapter, dst)
        tb.disconnect(src, gr.reshape((6, 1)), dst)
        self.assertEqual(tb.connections(), [])
        tb.connect(src, adapter, dst)
        tb.disconnect(src, dst)
        self.assertEqual(tb.connections(), [])
        with self.assertRaises(ValueError):
            tb.disconnect(src, adapter, dst)

    def test_013_one_adapter_many_connections(self):
        tb = gr.top_block()
        adapter = gr.reshape((3, 2))
        a, b = source(gr.matrix(F32, 2, 3), numbered(2, (2, 3)), 'a'), source(gr.matrix(F32, 1, 6), name='b')
        dst_a, dst_b = sink(gr.matrix(F32, 3, 2), 'dst_a'), sink(gr.matrix(F32, 3, 2), 'dst_b')
        with no_warnings(self):
            tb.connect(a, adapter, dst_a)
            tb.connect(b, adapter, dst_b)
            tb.connect(a, adapter, thru(gr.matrix(F32, 3, 2)), adapter, sink(gr.matrix(F32, 3, 2)))
        self.assertEqual(len(tb.connections()), 4)
        self.assertEqual(len(tb.blocks()), 6)

    def test_014_in_a_chain_of_several(self):
        data = numbered(4, (2, 6))
        src, mid, dst = source(gr.matrix(F32, 2, 6), data), thru(gr.matrix(F32, 3, 4)), sink(gr.tensor(F32, (2, 3, 2)))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((3, 4)), mid, gr.reshape((2, 3, 2)), dst)
        self.assertEqual(tb.connections(), [(src, 0, mid, 0), (mid, 0, dst, 0)])
        self.assertEqual(tb.blocks(), [src, mid, dst])
        tb.run()
        out = dst.data()
        for i in range(4):
            for a in range(2):
                for b in range(3):
                    for c in range(2):
                        self.assertEqual(out[i, a, b, c], data[i].ravel()[(a * 3 + b) * 2 + c])
        tb.disconnect(src, gr.reshape((3, 4)), mid, gr.reshape((2, 3, 2)), dst)
        self.assertEqual(tb.connections(), [])

    def test_015_only_the_reshaped_connection_is_silent(self):
        M = gr.matrix
        tb = gr.top_block()
        src, mid, dst = source(M(F32, 2, 6)), thru(M(F32, 3, 4)), sink(M(F32, 4, 3))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tb.connect(src, gr.reshape((3, 4)), mid, dst)
        self.assertEqual(len(caught), 1)
        self.assertIn("output 0 of thru 'thru' is float32 x (3, 4) and input 0 of sink 'sink' expects "
                      "float32 x (4, 3)", str(caught[0].message))
        tb = gr.top_block()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tb.connect(src, mid, gr.reshape((4, 3)), dst)
        self.assertEqual(len(caught), 1)
        self.assertIn("input 0 of thru 'thru' expects float32 x (3, 4)", str(caught[0].message))

    def test_016_another_type_is_still_warned_about(self):
        src, dst = source(gr.matrix(np.int32, 2, 3)), sink(gr.matrix(F32, 3, 2))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            gr.top_block().connect(src, gr.reshape((3, 2)), dst)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, gr.PortTypeWarning)
        self.assertIn("the items will be read as the other type", str(caught[0].message))

    def test_017_inferred_dimension(self):
        M = gr.matrix
        with no_warnings(self):
            for src_item, shape, dst_item in ((M(F32, 4, 8), (8, -1), M(F32, 8, 4)),
                                              (M(F32, 4, 8), (-1, 16), M(F32, 2, 16)),
                                              ((F32, 32), (2, -1, 4), gr.tensor(F32, (2, 4, 4))),
                                              (M(F32, 4, 8), (-1,), (F32, 32)), (M(F32, 4, 8), (-1, 32), M(F32, 1, 32)),
                                              (M(F32, 4, 8), -1, gr.tensor(F32, (32,)))):
                tb = gr.top_block()
                src, dst = source(src_item), sink(dst_item)
                tb.connect(src, gr.reshape(shape), dst)
                self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        self.assertEqual(
            self.refused("", source(M(F32, 4, 8)), gr.reshape((5, -1)), sink(M(F32, 8, 4))),
            "connect: gr.reshape((5, -1)) does not fit output 0 of source 'source', which is float32 x (4, 8) "
            "(128 bytes per item): the 32 elements of an item of shape (4, 8) cannot be arranged as (5, -1)")

    def test_018_reshape_errors(self):
        M = gr.matrix
        self.assertEqual(
            self.refused("", source(M(F32, 4, 8)), gr.reshape((2, 8)), sink(M(F32, 4, 8))),
            "connect: gr.reshape((2, 8)) does not fit output 0 of source 'source', which is float32 x (4, 8) "
            "(128 bytes per item): an item of shape (4, 8) has 32 elements, one of shape (2, 8) has 16")
        # the right number of elements, but not what the input declares
        self.assertEqual(
            self.refused("", source(M(F32, 4, 8)), gr.reshape((2, 16)), sink(M(F32, 8, 4))),
            "connect: gr.reshape((2, 16)) after output 0 of source 'source', which is float32 x (4, 8) (128 bytes "
            "per item), declares items of shape (2, 16), but input 0 of sink 'sink' expects float32 x (8, 4) "
            "(128 bytes per item). For that, the adapter is gr.reshape((8, 4))")
        self.assertEqual(
            self.refused("", source(M(F32, 4, 8)), gr.reshape((8, 4)), sink((F32, 32))),
            "connect: gr.reshape((8, 4)) after output 0 of source 'source', which is float32 x (4, 8) (128 bytes "
            "per item), declares items of shape (8, 4), but input 0 of sink 'sink' expects float32 x 32 "
            "(128 bytes per item). For that, the adapter is gr.flatten()")
        self.refused("declares items of shape (8, 4), but input 0", source(M(F32, 4, 8)), gr.reshape((8, -1)),
                     sink(M(F32, 2, 16)))
        # other sizes: a reshape does not convert
        self.assertEqual(
            self.refused("", source(M(F32, 4, 8)), gr.reshape((4, 4)), sink(M(F32, 4, 4))),
            "connect: gr.reshape((4, 4)) changes the shape of the items, not their size, but output 0 of source "
            "'source' is float32 x (4, 8) (128 bytes per item) and input 0 of sink 'sink' expects float32 x (4, 4) "
            "(64 bytes per item)")
        self.refused("changes the shape of the items, not their size", source(F32), gr.reshape((4, 8)),
                     sink(M(F32, 4, 8)))

    def test_019_where_a_declaration_may_be_written(self):
        M = gr.matrix
        src, dst = source(M(F32, 4, 8)), sink(M(F32, 8, 4))
        r = gr.reshape((8, 4))
        self.assertEqual(
            self.refused("", r, dst),
            "connect: gr.reshape((8, 4)) cannot be the first endpoint: it says what shape the items between the "
            "endpoints before and after it have, as in connect(src, gr.reshape((8, 4)), dst)")
        self.refused("gr.reshape((8, 4)) cannot be the last endpoint", src, r)
        self.refused("gr.flatten() cannot be the last endpoint", src, dst, gr.flatten())
        self.refused("gr.reshape((8, 4)) cannot be the only endpoint", r)
        self.assertEqual(
            self.refused("", src, (r, 0), dst),
            "connect: gr.reshape((8, 4)) is not a block and has no ports: give it as it is, not as {!r}".format(
                (r, 0)))
        self.refused("is not a block and has no ports", src, [r, 0], dst)
        self.assertEqual(
            self.refused("", src, gr.reshape((32,)), r, dst),
            "connect: gr.reshape((32,)) and gr.reshape((8, 4)) are next to each other; the items between two "
            "endpoints have one shape. Write the one that is meant")
        self.refused("gr.flatten() and gr.reshape((8, 4)) are next to each other", src, gr.flatten(), r, dst)
        # lists of endpoints
        self.assertEqual(
            self.refused("", src, [r, dst]),
            "connect: gr.reshape((8, 4)) cannot be an element of a list of endpoints (fan): it says what shape "
            "the items between the one endpoint before and the one after it have. Write it in a call of its own, "
            "as in connect(src, gr.reshape((8, 4)), dst)")
        self.refused("which is a list of endpoints (fan)", src, r, [dst, sink(M(F32, 8, 4))])
        self.refused("which is a list of endpoints (fan)", [src, source(M(F32, 4, 8))], r, two_in(M(F32, 8, 4)))
        self.refused("which cannot be used", src, r, (dst, 3))
        tb = gr.top_block()
        self.assertIn("gr.reshape((8, 4)) cannot be the first endpoint", self.raises(ValueError, tb.disconnect, r, dst))

    def test_020_port_chain(self):
        data = numbered(3, (2, 3))
        src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 3, 2))
        adapter = gr.reshape((3, 2))
        chain = src >> adapter >> dst
        self.assertEqual(chain.endpoints, (src, adapter, dst))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(chain)
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        tb.run()
        self.assertTrue(np.array_equal(dst.data(), data.reshape(3, 3, 2)))
        self.assertEqual(dst.data()[2, 1, 1], data[2, 1, 0])
        tb.disconnect(chain)
        self.assertEqual(tb.connections(), [])
        # block[port] and a tuple on either side
        tb.connect(src[0] >> gr.flatten() >> (sink((F32, 6)), 0))
        self.assertEqual(len(tb.connections()), 1)
        self.assertEqual(((src, 0) >> adapter >> dst[0]).endpoints, ((src, 0), adapter, (dst, 0)))

    def test_021_named_ports(self):
        class named(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'named', in_sig={'frames': gr.matrix(F32, 3, 2)},
                                       out_sig={'turned': gr.matrix(F32, 3, 2)})

            def work(self, input_items, output_items):
                output_items.turned[:] = input_items.frames + 100
                return len(output_items.turned)

        data = numbered(3, (2, 3))
        src, blk, dst = source(gr.matrix(F32, 2, 3), data), named(), sink(gr.matrix(F32, 2, 3))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((3, 2)), (blk, 'frames'))
            tb.connect((blk, 'turned'), gr.reshape((2, -1)), dst)
        self.assertEqual(tb.connections(), [(src, 0, blk, 0), (blk, 0, dst, 0)])
        tb.run()
        self.assertTrue(np.array_equal(dst.data(), data + 100))
        tb.disconnect(blk['turned'], gr.reshape((2, 3)), dst)
        self.assertEqual(len(tb.connections()), 1)
        self.refused("has no input port named 'nope'", src, gr.reshape((3, 2)), (blk, 'nope'))

    # ---- gr.reshape: where only the item size is known --------------------

    def test_030_between_a_shape_and_a_block_of_bytes(self):
        data = numbered(4, (2, 3))
        # upstream unknown: checked against the input
        src, dst = untyped(source(gr.matrix(F32, 2, 3), data)), sink(gr.matrix(F32, 3, 2))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((3, 2)), dst)
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        tb.run()
        self.assertTrue(np.array_equal(dst.data(), data.reshape(4, 3, 2)))
        self.assertEqual(dst.data()[3, 2, 0], data[3, 1, 1])
        # downstream unknown: checked against the output
        src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 3, 2))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((3, 2)), untyped(dst))
            tb.run()
        self.assertEqual(dst.data()[3, 2, 0], data[3, 1, 1])
        # nothing known but the size: the shape must be a whole number of bytes per element
        with no_warnings(self):
            for shape in ((3, 2), (6, 1), (2, -1), (24,), (-1,), (1, 2, 3, 4)):
                gr.top_block().connect(untyped(source(gr.matrix(F32, 2, 3))), gr.reshape(shape),
                                       untyped(sink(gr.matrix(F32, 3, 2))))
            gr.top_block().connect(untyped(source(gr.matrix(F32, 2, 3))), gr.flatten(), untyped(sink((F32, 6))))
            gr.top_block().connect(source(gr.matrix(F32, 2, 3)), gr.flatten(), untyped(sink((F32, 6))))
            gr.top_block().connect(untyped(source(gr.matrix(F32, 2, 3))), gr.flatten(), sink((F32, 6)))

    def test_031_errors_with_a_block_of_bytes(self):
        M = gr.matrix
        self.assertEqual(
            self.refused("", untyped(source(M(F32, 2, 3))), gr.reshape((2, 2)), sink(M(F32, 2, 2))),
            "connect: gr.reshape((2, 2)) changes the shape of the items, not their size, but output 0 of untyped "
            "'untyped' is 24 bytes per item and input 0 of sink 'sink' expects float32 x (2, 2) (16 bytes per item)")
        self.assertEqual(
            self.refused("", untyped(source(M(F32, 2, 3))), gr.reshape((2, 2)), sink(M(F32, 3, 2))),
            "connect: gr.reshape((2, 2)) does not fit output 0 of untyped 'untyped', which is 24 bytes per item: an "
            "item of shape (3, 2) has 6 elements, one of shape (2, 2) has 4")
        self.refused("declares items of shape (2, 3), but input 0 of sink 'sink' expects float32 x (3, 2)",
                     untyped(source(M(F32, 2, 3))), gr.reshape((2, 3)), sink(M(F32, 3, 2)))
        self.refused("an item of shape (2, 3) has 6 elements, one of shape (4, 2) has 8",
                     source(M(F32, 2, 3)), gr.reshape((4, 2)), untyped(sink(M(F32, 3, 2))))
        self.assertEqual(
            self.refused("", untyped(source(M(F32, 2, 3))), gr.reshape((5, 1)), untyped(sink(M(F32, 3, 2)))),
            "connect: gr.reshape((5, 1)) does not fit output 0 of untyped 'untyped', which is 24 bytes per item: "
            "that is not a whole number of bytes for each of the 5 elements of the shape")
        self.refused("changes the shape of the items, not their size", untyped(source(M(F32, 2, 3))),
                     gr.reshape((2, 3)), untyped(sink(M(F32, 2, 2))))

    # ---- gr.reshape: hier blocks ------------------------------------------

    def test_040_inside_a_hier_block(self):
        class hier(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'hier', in_sig=[gr.matrix(F32, 2, 3)], out_sig=[gr.matrix(F32, 2, 3)])
                self.inner = thru(gr.matrix(F32, 3, 2))
                self.connect(self, gr.reshape((3, 2)), self.inner, gr.reshape((2, 3)), self)

        data = numbered(4, (2, 3))
        with no_warnings(self):
            blk = hier()
            self.assertEqual(blk.connections(), [(blk, 0, blk.inner, 0), (blk.inner, 0, blk, 0)])
            self.assertEqual(blk.blocks(), [blk.inner])
            src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 3, 2))
            run(src, blk, gr.reshape((3, 2)), dst)
        self.assertTrue(np.array_equal(dst.data(), data.reshape(4, 3, 2)))
        self.assertEqual(dst.data()[1, 2, 1], data[1, 1, 2])

        class wrong(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'wrong', in_sig=[gr.matrix(F32, 2, 3)], out_sig=None)
                self.inner = sink(gr.matrix(F32, 3, 2))
                self.connect(self, gr.reshape((6, 1)), self.inner)

        self.assertIn("gr.reshape((6, 1)) after input 0 of wrong 'wrong', which is float32 x (2, 3) (24 bytes per "
                      "item), declares items of shape (6, 1), but input 0 of sink 'sink' expects float32 x (3, 2)",
                      self.raises(ValueError, wrong))

        class by_chain(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'by_chain', in_sig={'frames': gr.matrix(F32, 2, 3)},
                                        out_sig={'out': (F32, 6)})
                self.inner = thru(gr.matrix(F32, 3, 2))
                self.connect(self['frames'] >> gr.reshape((3, 2)) >> self.inner >> gr.flatten() >> self['out'])

        with no_warnings(self):
            blk, dst = by_chain(), sink((F32, 6))
            run(source(gr.matrix(F32, 2, 3), data), blk, dst)
        self.assertTrue(np.array_equal(dst.data(), data.reshape(4, 6)))

    # ---- gr.flatten -------------------------------------------------------

    def test_050_flatten(self):
        data = numbered(4, (2, 3, 2))
        src, dst = source(gr.tensor(F32, (2, 3, 2)), data), sink(gr.vector(F32, 12))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.flatten(), dst)
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])
        self.assertEqual(tb.blocks(), [src, dst])
        tb.run()
        out = dst.data()
        self.assertEqual(out.shape, (4, 12))
        for i in range(4):
            for a in range(2):
                for b in range(3):
                    for c in range(2):
                        self.assertEqual(out[i, (a * 3 + b) * 2 + c], data[i, a, b, c])
        tb.disconnect(src, gr.flatten(), dst)
        self.assertEqual(tb.connections(), [])
        with no_warnings(self):
            # a vector stays one; a tensor of one dimension is one; an item of one element is a sample
            gr.top_block().connect(source((F32, 12)), gr.flatten(), sink((F32, 12)))
            gr.top_block().connect(source(gr.matrix(F32, 3, 4)), gr.flatten(), sink(gr.tensor(F32, (12,))))
            gr.top_block().connect(source(gr.matrix(F32, 1, 1)), gr.flatten(), sink(F32))

    def test_051_flatten_errors(self):
        self.assertEqual(
            self.refused("", source(gr.matrix(F32, 3, 4)), gr.flatten(), sink(gr.matrix(F32, 4, 3))),
            "connect: gr.flatten() after output 0 of source 'source', which is float32 x (3, 4) (48 bytes per item), "
            "declares items of shape (12,), but input 0 of sink 'sink' expects float32 x (4, 3) (48 bytes per item). "
            "For that, the adapter is gr.reshape((4, 3))")
        self.refused("gr.flatten() changes the shape of the items, not their size", source(gr.matrix(F32, 3, 4)),
                     gr.flatten(), sink(F32))

    # ---- gr.transpose -----------------------------------------------------

    def test_060_transpose_a_matrix(self):
        data = numbered(50, (2, 3))
        src, adapter, dst = source(gr.matrix(F32, 2, 3), data), gr.transpose(1, 0), sink(gr.matrix(F32, 3, 2))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, adapter, dst)
        tb.run()
        out = dst.data()
        self.assertEqual(out.shape, (50, 3, 2))
        for i in range(50):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c, r], data[i, r, c])

    def test_061_transpose_is_a_block(self):
        tb = gr.top_block()
        src, adapter, dst = source(gr.matrix(C64, 2, 3)), gr.transpose(1, 0), sink(gr.matrix(C64, 3, 2))
        tb.connect(src, adapter, dst)
        self.assertTrue(adapter.resolved)
        self.assertIsInstance(adapter.block, gr.sync_block)
        self.assertEqual(adapter.order, (1, 0))
        self.assertEqual(repr(adapter), "<gr.transpose(1, 0), resolved: a block from complex64 x (2, 3) to "
                                        "complex64 x (3, 2)>")
        self.assertEqual(adapter.name(), 'transpose')
        # connections() and blocks() list what was passed: the adapter
        self.assertEqual(tb.connections(), [(src, 0, adapter, 0), (adapter, 0, dst, 0)])
        self.assertIs(tb.connections()[0].dst, adapter)
        self.assertEqual(tb.blocks(), [src, adapter, dst])
        # the adapter is a block from now on, and knows its ports
        ins, outs = gr.stream_ports(adapter.block)
        self.assertEqual((ins[0].dtype, ins[0].shape, outs[0].dtype, outs[0].shape),
                         (np.dtype(C64), (2, 3), np.dtype(C64), (3, 2)))
        self.assertEqual(gr.stream_port_of(adapter, 'output').itemsize, 48)
        other = sink(gr.matrix(C64, 3, 2), 'other')
        tb.connect(adapter, other)
        tb.disconnect(src, adapter, dst)
        self.assertEqual(tb.connections(), [(adapter, 0, other, 0)])
        tb.disconnect((adapter, 0), other)
        # one adapter is one block
        tb = gr.top_block()
        adapter = gr.transpose(1, 0)
        self.assertIn("the same gr.transpose(1, 0) is used twice",
                      self.raises(ValueError, tb.connect, src, adapter, thru(gr.matrix(C64, 3, 2)), adapter, dst))
        self.assertFalse(adapter.resolved)
        self.assertIn("gr.transpose(1, 0) is not a block yet",
                      self.raises(ValueError, tb.disconnect, src, adapter, dst))

    def test_062_three_dimensions(self):
        data = numbered(6, (2, 3, 4))
        for axes, shape in (((2, 0, 1), (4, 2, 3)), ((1, 2, 0), (3, 4, 2)), ((0, 2, 1), (2, 4, 3)),
                            ((-1, 0, 1), (4, 2, 3)), ((), (4, 3, 2)), ((0, 1, 2), (2, 3, 4)),
                            (((2, 1, 0),), (4, 3, 2))):
            src, adapter, dst = source(gr.tensor(F32, (2, 3, 4)), data), gr.transpose(*axes), \
                sink(gr.tensor(F32, shape))
            with no_warnings(self):
                run(src, adapter, dst)
            out = dst.data()
            self.assertEqual(out.shape, (6,) + shape, axes)
            order = adapter.order
            self.assertEqual(tuple((2, 3, 4)[axis] for axis in order), shape)
            for i in range(6):
                for index in np.ndindex(*shape):
                    # axis k of the result is axis order[k] of the input
                    original = [0, 0, 0]
                    for k, axis in enumerate(order):
                        original[axis] = index[k]
                    self.assertEqual(out[(i,) + index], data[(i,) + tuple(original)])
        # (2, 0, 1): the last axis comes first
        self.assertEqual(gr.transpose(2, 0, 1).axes, (2, 0, 1))

    def test_063_moveaxis(self):
        data = numbered(5, (4, 5, 3), np.uint8)
        src, adapter, dst = source(gr.tensor(np.uint8, (4, 5, 3)), data), gr.moveaxis(-1, 0), \
            sink(gr.tensor(np.uint8, (3, 4, 5)))
        with no_warnings(self):
            run(src, adapter, dst)
        out = dst.data()
        self.assertEqual(adapter.order, (2, 0, 1))
        self.assertEqual(repr(adapter), "<gr.moveaxis(-1, 0), resolved: a block from uint8 x (4, 5, 3) to "
                                        "uint8 x (3, 4, 5)>")
        for i in range(5):
            for a in range(4):
                for b in range(5):
                    for c in range(3):
                        self.assertEqual(out[i, c, a, b], data[i, a, b, c])
        # as numpy does it
        for move in ((0, -1), (1, 0), ((0, 1), (1, 2)), ((0, 2), (2, 0)), ([-1, 0], [0, 1]), (2, 2)):
            expected = np.moveaxis(data, [m + 1 if m >= 0 else m for m in np.atleast_1d(move[0])],
                                   [m + 1 if m >= 0 else m for m in np.atleast_1d(move[1])])
            dst = sink(gr.tensor(np.uint8, expected.shape[1:]))
            with no_warnings(self):
                run(source(gr.tensor(np.uint8, (4, 5, 3)), data), gr.moveaxis(*move), dst)
            self.assertTrue(np.array_equal(dst.data(), expected), move)
        self.assertEqual(
            self.refused("", source(gr.matrix(F32, 2, 3)), gr.moveaxis(2, 0), sink(gr.matrix(F32, 3, 2))),
            "connect: gr.moveaxis(2, 0) does not fit output 0 of source 'source', which is float32 x (2, 3) "
            "(24 bytes per item): the axes to move, (2,) to (0,), must be different ones of the 2 of such an "
            "item, 0 to 1")
        self.refused("must be different ones", source(gr.matrix(F32, 2, 3)), gr.moveaxis((0, -2), (0, 1)),
                     sink(gr.matrix(F32, 3, 2)))

    def test_064_kept_alive_by_the_flowgraph(self):
        # the block is a Python block, and only connect() saw the adapter
        data = numbered(2000, (2, 3))
        src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 3, 2))
        tb = gr.top_block()
        tb.connect(src, gr.transpose(1, 0), dst)
        gc.collect()
        tb.run()
        self.assertTrue(np.array_equal(dst.data(), data.transpose(0, 2, 1)))
        self.assertEqual(dst.data()[1999, 2, 0], data[1999, 0, 2])
        adapter = tb.connections()[0].dst
        self.assertIsInstance(adapter, gr.transpose)
        self.assertIs(tb.blocks()[1], adapter)
        tb.disconnect(src, adapter, dst)
        self.assertEqual(tb.connections(), [])

    def test_065_chain_and_named_ports(self):
        class named(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'named', in_sig={'frames': gr.matrix(F32, 3, 2)}, out_sig=None)
                self.got = []

            def work(self, input_items, output_items):
                self.got.extend(input_items.frames.tolist())
                return len(input_items.frames)

        data = numbered(3, (2, 3))
        src, adapter, dst = source(gr.matrix(F32, 2, 3), data), gr.transpose(1, 0), named()
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src >> adapter >> dst['frames'])
        tb.run()
        self.assertEqual(dst.got, data.transpose(0, 2, 1).tolist())
        tb.disconnect(src >> adapter >> dst['frames'])
        self.assertEqual(tb.connections(), [])

    def test_066_transpose_errors(self):
        M = gr.matrix
        self.assertEqual(
            self.refused("", source(M(F32, 2, 3)), gr.transpose(2, 0, 1), sink(M(F32, 3, 2))),
            "connect: gr.transpose(2, 0, 1) does not fit output 0 of source 'source', which is float32 x (2, 3) "
            "(24 bytes per item): the axes must be those of such an item, 0, 1, in a new order")
        self.refused("the axes must be those of such an item, 0, 1, 2, in a new order",
                     source(gr.tensor(F32, (2, 3, 4))), gr.transpose(1, 0), sink(gr.tensor(F32, (3, 2, 4))))
        self.refused("the axes must be those of such an item, 0, 1, in a new order", source(M(F32, 2, 3)),
                     gr.transpose(0, 2), sink(M(F32, 3, 2)))
        self.refused("a stream has no axes to put in another order", source(F32), gr.transpose(0), sink(F32))
        self.assertEqual(
            self.refused("", source(M(F32, 2, 3)), gr.transpose(1, 0), sink(M(F32, 3, 3))),
            "connect: gr.transpose(1, 0) changes the order of the axes of the items, not their size, but output 0 "
            "of source 'source' is float32 x (2, 3) (24 bytes per item) and input 0 of sink 'sink' expects "
            "float32 x (3, 3) (36 bytes per item)")
        self.refused("gr.transpose(1, 0) cannot be the first endpoint: it takes its item shape from the endpoints "
                     "before and after it", gr.transpose(1, 0), sink(M(F32, 3, 2)))
        self.refused("gr.transpose(1, 0) cannot be an element of a list of endpoints (fan) before it is a block",
                     source(M(F32, 2, 3)), [gr.transpose(1, 0)])
        self.refused("gr.transpose(1, 0) and gr.transpose() are next to each other; an adapter takes its item shape "
                     "from the blocks before and after it", source(M(F32, 2, 3)), gr.transpose(1, 0), gr.transpose(),
                     sink(M(F32, 2, 3)))
        self.refused("has one input and one output, port 0", source(M(F32, 2, 3)), (gr.transpose(1, 0), 1),
                     sink(M(F32, 3, 2)))

    def test_067_the_result_is_checked_like_any_connection(self):
        M = gr.matrix
        # what comes out is (3, 2): another shape is warned about, once
        tb = gr.top_block()
        src, adapter, dst = source(M(F32, 2, 3)), gr.transpose(1, 0), sink(M(F32, 2, 3))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tb.connect(src, adapter, dst)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, gr.PortTypeWarning)
        self.assertIn("output 0 of transpose_block 'transpose' is float32 x (3, 2) and input 0 of sink 'sink' "
                      "expects float32 x (2, 3)", str(caught[0].message))
        # a vector takes any shape
        with no_warnings(self):
            gr.top_block().connect(source(M(F32, 2, 3)), gr.transpose(1, 0), sink((F32, 6)))
        # another type
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            gr.top_block().connect(source(M(np.int32, 2, 3)), gr.transpose(1, 0), sink(M(F32, 3, 2)))
        self.assertEqual(len(caught), 1)
        self.assertIn("read as the other type", str(caught[0].message))

    def test_068_one_dimension_and_none(self):
        # nothing to reorder, but allowed: the block copies
        data = numbered(4, (5,))
        for adapter in (gr.transpose(), gr.transpose(0), gr.transpose(-1)):
            dst = sink((F32, 5))
            with no_warnings(self):
                run(source((F32, 5), data), adapter, dst)
            self.assertTrue(np.array_equal(dst.data(), data))
        dst = sink(F32)
        run(source(F32, numbered(7, ())), gr.transpose(), dst)
        self.assertEqual(dst.data().tolist(), list(range(7)))

    # ---- gr.transpose: where only the item size is known ------------------

    def test_070_shape_from_the_input_after_it(self):
        data = numbered(4, (2, 3))
        src, adapter, dst = untyped(source(gr.matrix(F32, 2, 3), data)), gr.transpose(1, 0), sink(gr.matrix(F32, 3, 2))
        with no_warnings(self):
            run(src, adapter, dst)
        self.assertEqual(adapter.block.inputs[0].shape, (2, 3))
        self.assertEqual(adapter.block.inputs[0].dtype, np.dtype(F32))
        out = dst.data()
        for i in range(4):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c, r], data[i, r, c])
        # three dimensions: the shape before is the one after with the axes put back
        data = numbered(3, (2, 3, 4))
        src, adapter, dst = untyped(source(gr.tensor(F32, (2, 3, 4)), data)), gr.transpose(2, 0, 1), \
            sink(gr.tensor(F32, (4, 2, 3)))
        with no_warnings(self):
            run(src, adapter, dst)
        self.assertEqual(adapter.block.inputs[0].shape, (2, 3, 4))
        self.assertTrue(np.array_equal(dst.data(), data.transpose(0, 3, 1, 2)))
        self.assertEqual(dst.data()[2, 3, 1, 2], data[2, 1, 2, 3])

    def test_071_shape_from_the_output_before_it(self):
        data = numbered(4, (2, 3))
        inner = sink(gr.matrix(F32, 3, 2))
        src, adapter = source(gr.matrix(F32, 2, 3), data), gr.transpose(1, 0)
        with no_warnings(self):
            run(src, adapter, untyped(inner))
        self.assertTrue(np.array_equal(inner.data(), data.transpose(0, 2, 1)))

    def test_072_between_two_blocks_of_bytes(self):
        self.assertEqual(
            self.refused("", untyped(source(gr.matrix(F32, 2, 3))), gr.transpose(1, 0),
                         untyped(sink(gr.matrix(F32, 3, 2)))),
            "connect: gr.transpose(1, 0) needs the shape of the items, and of output 0 of untyped 'untyped' and "
            "input 0 of untyped 'untyped' only the size of an item is known (24 and 24 bytes). Say the shape with a "
            "gr.reshape in front of it, as in connect(src, gr.reshape((4, 8)), gr.transpose(1, 0), dst)")
        # with the reshape: elements of 4 bytes, of whatever type
        data = numbered(4, (2, 3))
        inner = sink(gr.matrix(F32, 3, 2))
        src, adapter, dst = untyped(source(gr.matrix(F32, 2, 3), data)), gr.transpose(1, 0), untyped(inner)
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((2, 3)), adapter, dst)
        self.assertEqual(tb.connections(), [(src, 0, adapter, 0), (adapter, 0, dst, 0)])
        self.assertEqual(adapter.block.inputs[0].shape, (2, 3))
        self.assertEqual(adapter.block.inputs[0].dtype, np.dtype('V4'))
        self.assertEqual(adapter.block.outputs[0].shape, (3, 2))
        tb.run()
        out = inner.data()
        for i in range(4):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c, r], data[i, r, c])
        # complex samples as elements of 8 bytes
        data = numbered(4, (2, 3), C64) * (1 - 2j)
        inner = sink(gr.matrix(C64, 3, 2))
        with no_warnings(self):
            run(untyped(source(gr.matrix(C64, 2, 3), data)), gr.reshape((2, 3)), gr.transpose(1, 0), untyped(inner))
        self.assertTrue(np.array_equal(inner.data(), data.transpose(0, 2, 1)))
        self.assertEqual(inner.data()[3, 2, 0], data[3, 0, 2])
        # the input after it knows what the elements are
        dst = sink(gr.matrix(C64, 3, 2))
        adapter = gr.transpose(1, 0)
        with no_warnings(self):
            run(untyped(source(gr.matrix(C64, 2, 3), data)), gr.reshape((2, 3)), adapter, dst)
        self.assertEqual(adapter.block.inputs[0].dtype, np.dtype(C64))
        self.assertEqual(dst.data()[3, 2, 0], data[3, 0, 2])
        # a dimension to work out needs the size of an element
        self.assertEqual(
            self.refused("", untyped(source(gr.matrix(C64, 2, 3))), gr.reshape((2, -1)), gr.transpose(1, 0),
                         untyped(sink(gr.matrix(C64, 3, 2)))),
            "connect: gr.reshape((2, -1)) cannot work out the dimension given as -1: of output 0 of untyped "
            "'untyped' only the size of an item is known (48 bytes), not that of one element. Give the whole shape")
        self.refused("that is not a whole number of bytes for each of the 5 elements of the shape",
                     untyped(source(gr.matrix(F32, 2, 3))), gr.reshape((5, 1)), gr.transpose(1, 0),
                     untyped(sink(gr.matrix(F32, 3, 2))))

    # ---- declarations next to adapters that become blocks ------------------

    def test_080_reshape_then_transpose(self):
        flat = numbered(4, (6,))
        src, adapter, dst = source((F32, 6), flat), gr.transpose(1, 0), sink(gr.matrix(F32, 3, 2))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, gr.reshape((2, 3)), adapter, dst)
        self.assertEqual(tb.connections(), [(src, 0, adapter, 0), (adapter, 0, dst, 0)])
        self.assertEqual(tb.blocks(), [src, adapter, dst])
        self.assertEqual(adapter.block.inputs[0].shape, (2, 3))
        tb.run()
        out = dst.data()
        for i in range(4):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c, r], flat[i, r * 3 + c])
        tb.disconnect(src, gr.reshape((2, 3)), adapter, dst)
        self.assertEqual(tb.connections(), [])
        # the declaration is checked against what is before it
        self.refused("an item of shape (6,) has 6 elements, one of shape (2, 2) has 4", source((F32, 6)),
                     gr.reshape((2, 2)), gr.transpose(1, 0), sink(gr.matrix(F32, 2, 2)))

    def test_081_transpose_then_a_declaration(self):
        data = numbered(4, (2, 3))
        src, adapter, dst = source(gr.matrix(F32, 2, 3), data), gr.transpose(1, 0), sink((F32, 6))
        tb = gr.top_block()
        with no_warnings(self):
            tb.connect(src, adapter, gr.flatten(), dst)
        self.assertEqual(tb.connections(), [(src, 0, adapter, 0), (adapter, 0, dst, 0)])
        tb.run()
        out = dst.data()
        for i in range(4):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c * 2 + r], data[i, r, c])
        # the transposed items read as (1, 6): said, so not warned about
        src, dst = source(gr.matrix(F32, 2, 3), data), sink(gr.matrix(F32, 1, 6))
        with no_warnings(self):
            run(src >> gr.transpose(1, 0) >> gr.reshape((1, 6)) >> dst)
        self.assertTrue(np.array_equal(dst.data(), data.transpose(0, 2, 1).reshape(4, 1, 6)))
        # checked against what the new block makes, before anything is connected
        self.assertEqual(
            self.refused("", source(gr.matrix(F32, 2, 3)), gr.transpose(1, 0), gr.reshape((2, 3)),
                         sink(gr.matrix(F32, 1, 6))),
            "connect: gr.reshape((2, 3)) after output 0 of transpose_block 'transpose', which is float32 x (3, 2) "
            "(24 bytes per item), declares items of shape (2, 3), but input 0 of sink 'sink' expects "
            "float32 x (1, 6) (24 bytes per item). For that, the adapter is gr.reshape((1, 6))")
        adapter = gr.transpose(1, 0)
        self.refused("gr.transpose(1, 0) changes the order of the axes of the items, not their size",
                     source(gr.matrix(F32, 2, 3)), adapter, gr.flatten(), sink((F32, 4)))
        self.assertFalse(adapter.resolved)

    def test_082_two_new_blocks_around_a_declaration(self):
        self.assertEqual(
            self.refused("", source(gr.matrix(F32, 2, 3)), gr.transpose(1, 0), gr.reshape((2, 3)), gr.transpose(1, 0),
                         sink(gr.matrix(F32, 3, 2))),
            "connect: gr.transpose(1, 0) and gr.transpose(1, 0) are next to each other; an adapter takes its item "
            "shape from the blocks before and after it. Put a block between them, or connect the first one in a "
            "call of its own and use it as a block afterwards")
        # in two calls
        data = numbered(4, (2, 3))
        tb = gr.top_block()
        src, first, second, dst = source(gr.matrix(F32, 2, 3), data), gr.transpose(1, 0), gr.transpose(1, 0), \
            sink(gr.matrix(F32, 3, 2))
        mid = thru(gr.matrix(F32, 2, 3))
        with no_warnings(self):
            tb.connect(src, first, gr.reshape((2, 3)), mid)
            tb.connect(mid, second, dst)
        tb.run()
        self.assertTrue(np.array_equal(dst.data(), data.transpose(0, 2, 1).reshape(4, 2, 3).transpose(0, 2, 1)))

    # ---- gr.to_vector with a shape ----------------------------------------

    def test_090_to_vector_with_a_shape(self):
        samples = numbered(48, ())
        with fake_gr_blocks() as blocks:
            src, adapter, dst = source(F32, samples), gr.to_vector((2, 3)), sink(gr.matrix(F32, 2, 3))
            tb = gr.top_block()
            with no_warnings(self):
                tb.connect(src, adapter, dst)
            self.assertEqual(blocks.made, [(4, 6)])
            self.assertIs(adapter.block, blocks.kept[0])
            self.assertEqual(repr(adapter), "<gr.to_vector((2, 3)), resolved: blocks.stream_to_vector(4, 6)>")
            tb.run()
            out = dst.data()
            self.assertEqual(out.shape, (8, 2, 3))
            for i in range(8):
                for r in range(2):
                    for c in range(3):
                        self.assertEqual(out[i, r, c], samples[(i * 2 + r) * 3 + c])
            with no_warnings(self):
                # a vector takes it, and a block of bytes
                gr.top_block().connect(source(F32), gr.to_vector((2, 3)), sink((F32, 6)))
                gr.top_block().connect(source(F32), gr.to_vector((2, 3)), untyped(sink(gr.matrix(F32, 3, 2))))
                gr.top_block().connect(untyped(source(F32)), gr.to_vector((2, 3)), sink(gr.matrix(F32, 2, 3)))
                # vectors joined: the shape of the items follows
                gr.top_block().connect(source((F32, 3)), gr.to_vector((4, 2)), sink(gr.tensor(F32, (4, 2, 3))))
                # a number is not compared with a shape, as before
                gr.top_block().connect(source(F32), gr.to_vector(6), sink(gr.matrix(F32, 3, 2)))
            made = len(blocks.made)
            self.assertEqual(
                self.refused("", source(F32), gr.to_vector((2, 3)), sink(gr.matrix(F32, 3, 2))),
                "connect: gr.to_vector((2, 3)) after output 0 of source 'source', which is float32 (a stream) "
                "(4 bytes per item), makes items of shape (2, 3), but input 0 of sink 'sink' expects "
                "float32 x (3, 2) (24 bytes per item)")
            self.refused("makes items of shape (2, 3), but", untyped(source(F32)), gr.to_vector((2, 3)),
                         sink(gr.matrix(F32, 3, 2)))
            self.refused("makes items of shape (4, 2, 3), but", source((F32, 3)), gr.to_vector((4, 2)),
                         sink(gr.tensor(F32, (2, 4, 3))))
            self.refused("makes items of 24 bytes (6 x 4)", source(F32), gr.to_vector((2, 3)),
                         sink(gr.matrix(F32, 2, 2)))
            self.assertEqual(len(blocks.made), made)


if __name__ == '__main__':
    gr_unittest.run(test_reshape_adapters)
