#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# gr.to_vector and gr.to_stream without gr-blocks: arguments, the state
# of an adapter, where it may be used, and the sizes it works out. The
# two gr-blocks blocks are replaced by stand-ins here; flowgraphs with
# the real ones are in gr-blocks, qa_connect_adapters.py.

import contextlib
import subprocess
import sys
import types
import warnings

import numpy as np

from gnuradio import gr, gr_unittest

F32 = np.float32
C64 = np.complex64
MISSING = object()


class source(gr.sync_block):
    def __init__(self, item=C64, name='source'):
        gr.sync_block.__init__(self, name, in_sig=None, out_sig=[item])

    def work(self, input_items, output_items):
        return -1


class sink(gr.sync_block):
    def __init__(self, item=C64, name='sink'):
        gr.sync_block.__init__(self, name, in_sig=[item], out_sig=None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class thru(gr.sync_block):
    def __init__(self, item=C64):
        gr.sync_block.__init__(self, 'thru', in_sig=[item], out_sig=[item])

    def work(self, input_items, output_items):
        return len(output_items[0])


class named_sink(gr.sync_block):
    def __init__(self, item=C64):
        gr.sync_block.__init__(self, 'named_sink', in_sig={"iq": item}, out_sig=None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class wrapped_source(gr.hier_block2):
    """A source of which, as of a C++ block, only the item size is known."""

    def __init__(self, item=C64):
        gr.hier_block2.__init__(self, 'wrapped_source', gr.io_signature(0, 0, 0),
                                gr.io_signature(1, 1, np.dtype(item).itemsize))
        self.src = source(item)
        self.connect(self.src, self)


class stand_in(gr.basic_block):
    """In place of blocks.stream_to_vector and blocks.vector_to_stream."""

    def __init__(self, name, in_size, out_size):
        gr.basic_block.__init__(self, name, in_sig=[(np.uint8, in_size)], out_sig=[(np.uint8, out_size)])


@contextlib.contextmanager
def gr_blocks(module):
    """Have `import gnuradio.blocks` give module; None makes it fail."""
    before = sys.modules.get('gnuradio.blocks', MISSING)
    sys.modules['gnuradio.blocks'] = module
    try:
        yield module
    finally:
        if before is MISSING:
            del sys.modules['gnuradio.blocks']
        else:
            sys.modules['gnuradio.blocks'] = before


def fake_module():
    module = types.ModuleType('gnuradio.blocks')
    module.made = []
    module.kept = []

    def stream_to_vector(itemsize, n):
        module.made.append(('stream_to_vector', itemsize, n))
        module.kept.append(stand_in('stream_to_vector', itemsize, itemsize * n))
        return module.kept[-1]

    def vector_to_stream(itemsize, n):
        module.made.append(('vector_to_stream', itemsize, n))
        module.kept.append(stand_in('vector_to_stream', itemsize * n, itemsize))
        return module.kept[-1]

    module.stream_to_vector = stream_to_vector
    module.vector_to_stream = vector_to_stream
    return gr_blocks(module)


@contextlib.contextmanager
def fake_blocks():
    # the stand-ins are Python blocks of bytes: connect would warn that
    # their type is not that of their neighbours
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', gr.PortTypeWarning)
        with fake_module() as module:
            yield module


class test_adapters(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def raises(self, exception, text, func, *args):
        with self.assertRaises(exception) as caught:
            func(*args)
        self.assertIs(type(caught.exception), exception)
        self.assertIn(text, str(caught.exception))
        return str(caught.exception)

    def connected(self, src, dst):
        # an edge that is not there cannot be disconnected
        try:
            self.tb.disconnect(src, dst)
        except ValueError as err:
            self.assertIn("not found", str(err))
            return False
        self.tb.connect(src, dst)
        return True

    def test_001_to_vector_arguments(self):
        self.assertEqual(gr.to_vector(1024).n, 1024)
        self.assertEqual(gr.to_vector(1).n, 1)
        self.assertEqual(gr.to_vector(np.int64(8)).n, 8)
        self.raises(ValueError, "n must be at least 1, not 0", gr.to_vector, 0)
        self.raises(ValueError, "n must be at least 1, not -4", gr.to_vector, -4)
        for bad in (1.5, "4", True, None, (4,), int, np.int16):
            self.raises(TypeError, "n is the number of items in one vector, an int", gr.to_vector, bad)
        with self.assertRaises(TypeError):
            gr.to_vector()

    def test_002_item_argument(self):
        for item in (C64, 8, np.dtype(C64), 'complex64', (F32, 2), np.int64(8), np.int16, int):
            gr.to_vector(4, item)
            gr.to_stream(item)
        for bad in (0, -8):
            self.raises(ValueError, "the item size in bytes must be at least 1", gr.to_vector, 4, bad)
            self.raises(ValueError, "the item size in bytes must be at least 1", gr.to_stream, bad)
        for bad in (True, 1.5, "no such type", [1, 2]):
            self.raises(TypeError, "the item is a numpy type or a size in bytes", gr.to_vector, 4, bad)
            self.raises(TypeError, "the item is a numpy type or a size in bytes", gr.to_stream, bad)
        self.raises(ValueError, "cannot be the item of a stream", gr.to_stream, object)
        self.raises(ValueError, "cannot be the item of a stream", gr.to_vector, 4, np.dtype('V0'))

    def test_003_repr(self):
        self.assertEqual(repr(gr.to_vector(1024)), "<gr.to_vector(1024), unresolved: not used in connect() yet>")
        self.assertEqual(repr(gr.to_vector(4, C64)),
                         "<gr.to_vector(4, numpy.complex64), unresolved: not used in connect() yet>")
        self.assertEqual(repr(gr.to_vector(4, 8)), "<gr.to_vector(4, 8), unresolved: not used in connect() yet>")
        self.assertEqual(repr(gr.to_stream()), "<gr.to_stream(), unresolved: not used in connect() yet>")
        self.assertEqual(repr(gr.to_stream(F32)),
                         "<gr.to_stream(numpy.float32), unresolved: not used in connect() yet>")
        self.assertIn("gr.to_stream(dtype(", repr(gr.to_stream((F32, 2))))

    def test_004_unresolved(self):
        for adapter in (gr.to_vector(4), gr.to_stream()):
            self.assertIsNone(adapter.block)
            self.assertFalse(adapter.resolved)
            self.assertTrue(hasattr(adapter, 'to_basic_block'))
            self.raises(RuntimeError, "is not a block yet: it becomes one when it is used between two endpoints "
                        "in connect()", adapter.to_basic_block)
            self.assertFalse(hasattr(adapter, 'name'))
            self.raises(AttributeError, "has no attribute 'name': gr.to_", getattr, adapter, 'name')
            self.raises(AttributeError, "has no attribute '_private'", getattr, adapter, '_private')

    def test_005_unresolved_where_a_block_is_needed(self):
        src, snk, adapter = source(), sink(), gr.to_vector(4)
        self.raises(ValueError, "disconnect: gr.to_vector(4) is not a block yet", self.tb.disconnect, src, adapter,
                    snk)
        self.raises(ValueError, "disconnect: gr.to_vector(4) is not a block yet", self.tb.disconnect, adapter)
        self.raises(RuntimeError, "gr.to_vector(4) is not a block yet", self.tb.msg_connect, adapter, "out", snk,
                    "in")
        self.assertFalse(adapter.resolved)

    def test_006_position(self):
        src, vsnk = source(), sink((C64, 4))
        with fake_blocks() as blocks:
            first, last, only = gr.to_vector(4), gr.to_vector(4), gr.to_stream()
            self.raises(ValueError, "connect: gr.to_vector(4) cannot be the first endpoint: it takes its item "
                        "size from the endpoints before and after it", self.tb.connect, first, vsnk)
            self.raises(ValueError, "connect: gr.to_vector(4) cannot be the last endpoint", self.tb.connect, src,
                        last)
            self.raises(ValueError, "connect: gr.to_stream() cannot be the only endpoint", self.tb.connect, only)
            self.raises(ValueError, "connect: gr.to_vector(4) cannot be the first endpoint", self.tb.connect,
                        (first, 0), vsnk)
            a, b = gr.to_vector(4), gr.to_stream()
            self.raises(ValueError, "connect: gr.to_vector(4) and gr.to_stream() are next to each other",
                        self.tb.connect, src, a, b, sink())
            self.raises(ValueError, "connect: the same gr.to_vector(4) is used twice; one adapter is one block",
                        self.tb.connect, src, a, vsnk, a, vsnk)
            for adapter in (first, last, only, a, b):
                self.assertFalse(adapter.resolved)
            self.assertEqual(blocks.made, [])

    def test_007_tuple_endpoint(self):
        src, vsnk = source(), sink((C64, 4))
        with fake_blocks() as blocks:
            adapter = gr.to_vector(4)
            for bad in ((adapter, 1), (adapter, "out"), (adapter,), (adapter, 0, 0), (adapter, True), [adapter, 2],
                        (adapter, int)):
                self.raises(ValueError, "connect: gr.to_vector(4) has one input and one output, port 0",
                            self.tb.connect, src, bad, vsnk)
            self.assertFalse(adapter.resolved)
            self.tb.connect(src, (adapter, 0), vsnk)
            self.assertTrue(adapter.resolved)
            self.assertEqual(blocks.made, [('stream_to_vector', 8, 4)])
            # resolved, it still has port 0 only
            self.raises(ValueError, "disconnect: gr.to_vector(4) has one input and one output, port 0",
                        self.tb.disconnect, src, (adapter, 1), vsnk)
            self.tb.disconnect(src, [adapter, 0], vsnk)
            self.assertFalse(self.connected(src, adapter))

    def test_008_gr_blocks_missing(self):
        src, vsnk, adapter = source(), sink((C64, 4)), gr.to_vector(4)
        with gr_blocks(None):
            message = self.raises(ImportError, "connect: gr.to_vector(4) needs gr-blocks (the Python module "
                                  "gnuradio.blocks, for blocks.stream_to_vector), which cannot be imported",
                                  self.tb.connect, src, adapter, vsnk)
            self.assertIn("It was to connect output 0 of source 'source' to input 0 of sink 'sink'", message)
            self.raises(ImportError, "connect: gr.to_stream() needs gr-blocks (the Python module gnuradio.blocks, "
                        "for blocks.vector_to_stream)", self.tb.connect, source((C64, 4)), gr.to_stream(), sink())
            # what does not fit is reported without gr-blocks as well
            self.raises(ValueError, "makes items of 24 bytes (3 x 8)", self.tb.connect, src, gr.to_vector(3), vsnk)
            # the second adapter fails: the first one is not made a block either
            ok = gr.to_vector(4)
            with self.assertRaises(ImportError) as caught:
                self.tb.connect(src, ok, vsnk)
            self.assertEqual(caught.exception.name, 'gnuradio.blocks')
            self.assertFalse(ok.resolved)
        self.assertFalse(adapter.resolved)

    def test_018_gr_blocks_not_imported_with_the_package(self):
        code = ("import sys; from gnuradio import gr; gr.to_vector(4); gr.to_stream(); "
                "sys.exit(1 if 'gnuradio.blocks' in sys.modules else 0)")
        self.assertEqual(subprocess.call([sys.executable, '-c', code]), 0)

    def test_009_to_vector_sizes(self):
        with fake_blocks() as blocks:
            a, b, c, d = gr.to_vector(4), gr.to_vector(3), gr.to_vector(1), gr.to_vector(2, C64)
            self.tb.connect(source(), a, sink((C64, 4)))
            self.tb.connect(source(F32), b, sink((F32, 3)))
            # vectors are joined into longer ones
            self.tb.connect(source((F32, 2)), c, sink((F32, 2)))
            self.tb.connect(wrapped_source(), d, sink((C64, 2)))
            self.assertEqual(blocks.made, [('stream_to_vector', 8, 4), ('stream_to_vector', 4, 3),
                                           ('stream_to_vector', 8, 1), ('stream_to_vector', 8, 2)])
            self.assertEqual(repr(a), "<gr.to_vector(4), resolved: blocks.stream_to_vector(8, 4)>")
            self.assertEqual(repr(d), "<gr.to_vector(2, numpy.complex64), resolved: blocks.stream_to_vector(8, 2)>")
            self.assertEqual([x.block for x in (a, b, c, d)], blocks.kept)

    def test_010_to_vector_size_errors(self):
        src, wrapped = source(), wrapped_source()
        with fake_blocks() as blocks:
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, src, gr.to_vector(4), sink((C64, 8))),
                "connect: gr.to_vector(4) after output 0 of source 'source', which is complex64 (a stream) "
                "(8 bytes per item), makes items of 32 bytes (4 x 8), but input 0 of sink 'sink' expects "
                "complex64 x 8 (64 bytes per item)")
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, wrapped, gr.to_vector(4, F32), sink((F32, 4))),
                "connect: gr.to_vector(4, numpy.float32) was given items of 4 bytes, but it follows output 0 of "
                "wrapped_source 'wrapped_source', which is 8 bytes per item")
            self.assertEqual(blocks.made, [])

    def test_011_to_stream_sizes(self):
        with fake_blocks() as blocks:
            # the sample type of a Python block
            self.tb.connect(source((C64, 16)), gr.to_stream(), sink())
            # only sizes known: what the input after it takes
            self.tb.connect(wrapped_source((C64, 16)), gr.to_stream(), sink())
            self.tb.connect(wrapped_source((C64, 16)), gr.to_stream(), sink((C64, 4)))
            # given: wins over the sample type
            self.tb.connect(source((C64, 16)), gr.to_stream(32), sink((C64, 4)))
            self.tb.connect(source((C64, 16)), gr.to_stream((C64, 8)), sink((F32, 16)))
            self.tb.connect(source((F32, (4, 8))), gr.to_stream(), sink(F32))
            self.tb.connect(source(F32), gr.to_stream(), sink(F32))
            self.assertEqual(blocks.made, [('vector_to_stream', 8, 16), ('vector_to_stream', 8, 16),
                                           ('vector_to_stream', 32, 4), ('vector_to_stream', 32, 4),
                                           ('vector_to_stream', 64, 2), ('vector_to_stream', 4, 32),
                                           ('vector_to_stream', 4, 1)])

    def test_012_to_stream_size_errors(self):
        with fake_blocks() as blocks:
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, source((C64, 16)), gr.to_stream(), sink((C64, 4))),
                "connect: gr.to_stream() after output 0 of source 'source', which is complex64 x 16 (128 bytes "
                "per item), makes items of 8 bytes (one complex64), but input 0 of sink 'sink' expects "
                "complex64 x 4 (32 bytes per item). To split each item into pieces of 32 bytes, give the size: "
                "gr.to_stream(32)")
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, source((C64, 16)), gr.to_stream(F32), sink()),
                "connect: gr.to_stream(numpy.float32) after output 0 of source 'source', which is complex64 x 16 "
                "(128 bytes per item), makes items of 4 bytes (as given), but input 0 of sink 'sink' expects "
                "complex64 (a stream) (8 bytes per item)")
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, source((C64, 5)), gr.to_stream(16), sink((C64, 2))),
                "connect: gr.to_stream(16) follows output 0 of source 'source', which is complex64 x 5 (40 bytes "
                "per item): 40 bytes are not a whole number of elements of 16 bytes")
            self.assertEqual(
                self.raises(ValueError, "", self.tb.connect, wrapped_source((C64, 5)), gr.to_stream(),
                            sink((C64, 2))),
                "connect: gr.to_stream() is between output 0 of wrapped_source 'wrapped_source', which is 40 "
                "bytes per item, and input 0 of sink 'sink', which expects complex64 x 2 (16 bytes per item): "
                "40 bytes are not a whole number of items of 16 bytes. If the sizes are right, the element type "
                "or size must be given, as in gr.to_stream(numpy.complex64) or gr.to_stream(8)")
            self.assertEqual(blocks.made, [])

    def test_013_all_errors_before_the_first_edge(self):
        src, vthru, snk = source(), thru((C64, 4)), sink()
        with fake_blocks() as blocks:
            a, b = gr.to_vector(4), gr.to_stream()
            # the second adapter does not fit
            self.raises(ValueError, "connect: gr.to_stream() after", self.tb.connect, src, a, vthru, b, sink(F32))
            self.assertEqual(blocks.made, [])
            # an unknown port name after two adapters that fit
            self.raises(ValueError, "connect: the ports of sink 'sink' have no names", self.tb.connect, src, a,
                        vthru, b, (snk, "iq"))
            # an endpoint that is no block
            self.raises(ValueError, "Unable to coerce endpoints", self.tb.connect, src, a, vthru, b, snk, "nothing")
            self.raises(ValueError, "connect: gr.to_vector(4) takes its item size from the endpoint before it, "
                        "which cannot be used", self.tb.connect, 5, a, vthru)
            self.raises(ValueError, "connect: gr.to_vector(4) takes its item size from the endpoint after it, "
                        "which cannot be used: thru 'thru' has no input port 3", self.tb.connect, src, a, (vthru, 3))
            self.assertFalse(a.resolved)
            self.assertFalse(b.resolved)
            self.assertFalse(self.connected(src, vthru))
            # and they can still be used
            self.tb.connect(src, a, vthru, b, snk)
            self.assertTrue(a.resolved)
            self.assertTrue(b.resolved)
            for edge in ((src, a), (a, vthru), (vthru, b), (b, snk)):
                self.assertTrue(self.connected(*edge))
            # blocks made in a call that failed later were dropped
            self.assertIs(a.block, blocks.kept[-2])
            self.assertIs(b.block, blocks.kept[-1])

    def test_014_named_ports(self):
        src, named = source(), named_sink((C64, 4))
        with fake_blocks() as blocks:
            self.raises(ValueError, "connect: named_sink 'named_sink' has no input port named 'nope'",
                        self.tb.connect, src, gr.to_vector(4), (named, "nope"))
            self.tb.connect(src, gr.to_vector(4), (named, "iq"))
            self.assertEqual(blocks.made, [('stream_to_vector', 8, 4)])

    def test_015_resolved_is_a_block(self):
        src, vsnk, vsnk2 = source(), sink((C64, 4)), sink((C64, 4))
        with fake_blocks() as blocks:
            adapter = gr.to_vector(4)
            self.tb.connect(src, adapter, vsnk)
            block = adapter.block
            self.assertIs(block, blocks.kept[0])
            self.assertTrue(adapter.resolved)
            self.assertEqual(adapter.to_basic_block().alias(), block.to_basic_block().alias())
            self.assertEqual(adapter.name(), 'stream_to_vector')
            self.assertEqual(gr.stream_port_of(adapter, 'output').itemsize, 32)
            self.assertTrue(self.connected(src, block))
            self.assertTrue(self.connected(block, vsnk))

            # the same adapter again is the same block: nothing is made
            self.tb.connect(adapter, vsnk2)
            self.assertTrue(self.connected(block, vsnk2))
            self.tb.disconnect((adapter, 0), vsnk2)
            self.assertFalse(self.connected(block, vsnk2))
            self.tb.disconnect(src, adapter, vsnk)
            self.assertFalse(self.connected(src, block))
            self.assertFalse(self.connected(block, vsnk))
            self.tb.connect(src, adapter)
            self.tb.connect(adapter, vsnk)
            self.assertTrue(self.connected(src, block))
            self.tb.disconnect_all()
            self.assertFalse(self.connected(src, adapter))
            # as a block it may be first, and next to a new adapter
            self.tb.connect(src, adapter)
            # (the stand-in is a Python block of bytes: say what an element is)
            self.tb.connect(adapter, gr.to_stream(C64), sink())
            self.assertIs(adapter.block, block)
            self.assertEqual(blocks.made, [('stream_to_vector', 8, 4), ('vector_to_stream', 8, 4)])
            # its sizes are those of a block now
            self.raises(gr.ItemsizeMismatchError, "itemsize mismatch", self.tb.connect, adapter, sink())

    def test_016_in_a_hier_block(self):
        with fake_blocks() as blocks:
            class framer(gr.hier_block2):
                def __init__(self):
                    gr.hier_block2.__init__(self, 'framer', gr.io_signature(1, 1, 8), gr.io_signature(1, 1, 8))
                    self.inner = sink((C64, 64))
                    self.inner_source = source((C64, 16))
                    self.to_vector = gr.to_vector(64)
                    self.connect(self, self.to_vector, self.inner)
                    self.connect(self.inner_source, gr.to_stream(), self)

            hier = framer()
            self.assertEqual(blocks.made, [('stream_to_vector', 8, 64), ('vector_to_stream', 8, 16)])
            self.assertTrue(hier.to_vector.resolved)

            class wrong(gr.hier_block2):
                def __init__(self):
                    gr.hier_block2.__init__(self, 'wrong', gr.io_signature(1, 1, 4), gr.io_signature(0, 0, 0))
                    self.inner = sink((C64, 64))
                    self.connect(self, gr.to_vector(64), self.inner)

            self.raises(ValueError, "connect: gr.to_vector(64) after input 0 of wrong 'wrong', which is 4 bytes "
                        "per item, makes items of 256 bytes (64 x 4)", wrong)

    def test_017_calls_without_adapters_are_as_before(self):
        src, snk = source(), sink()
        self.tb.connect(src, snk)
        self.assertTrue(self.connected(src, snk))
        self.tb.disconnect(src, snk)
        self.assertFalse(self.connected(src, snk))
        self.raises(ValueError, "At least one block required for connect", self.tb.connect)
        self.raises(ValueError, "At least two endpoints required for connect", self.tb.connect, (src, 0))
        self.raises(ValueError, "Unable to coerce endpoints: 'int' object is not subscriptable", self.tb.connect,
                    src, 5)


if __name__ == '__main__':
    gr_unittest.run(test_adapters)
