#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# gr.matrix and gr.tensor, the named spellings of a gr.vector with a
# shape, and the gr.PortTypeWarning of connect() for two ports that
# declare different shapes. Data is compared element by element with
# values that differ in every position, so a wrong axis order fails.

import contextlib
import copy
import pickle
import sys
import types
import warnings

import numpy as np

from gnuradio import gr, gr_unittest

F32 = np.float32
C64 = np.complex64
MISSING = object()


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
    """Keeps the arrays it is given, and their shapes."""

    def __init__(self, item=F32, name='sink'):
        gr.sync_block.__init__(self, name, in_sig=[item], out_sig=None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


class thru(gr.sync_block):
    def __init__(self, in_item=F32, out_item=F32, name='thru'):
        gr.sync_block.__init__(self, name, in_sig=[in_item], out_sig=[out_item])

    def work(self, input_items, output_items):
        return len(output_items[0])


class two_in(gr.sync_block):
    def __init__(self, item):
        gr.sync_block.__init__(self, 'two_in', in_sig=[item, item], out_sig=None)

    def work(self, input_items, output_items):
        return len(input_items[0])


class beamform(gr.sync_block):
    """The example of the feature: a matrix in, the sum over its rows out."""

    def __init__(self, rows=4, cols=8):
        gr.sync_block.__init__(self, "beamform", in_sig=[gr.matrix(C64, rows, cols)],
                               out_sig=[gr.vector(C64, cols)])
        self.shapes = set()

    def work(self, input_items, output_items):
        self.shapes.add(input_items[0].shape[1:])
        output_items[0][:] = input_items[0].sum(axis=1)
        return len(output_items[0])


class hier(gr.hier_block2):
    """A Python hier block with typed ports around one inner block."""

    def __init__(self, in_item, out_item, inner_in=None, inner_out=None):
        gr.hier_block2.__init__(self, 'hier', in_sig=[in_item], out_sig=[out_item])
        self.inner = thru(inner_in or in_item, inner_out or out_item, name='inner')
        self.connect(self, self.inner, self)


def numbered(items, shape, dtype=F32):
    """items items of the given shape, in which every element has another value."""
    count = int(np.prod(shape))
    return np.arange(items * count, dtype=dtype).reshape((items,) + tuple(shape))


def run(*blocks):
    tb = gr.top_block()
    tb.connect(*blocks)
    tb.run()
    return blocks[-1].data()


def connect_warnings(*points, **kwargs):
    """The gr.PortTypeWarning records of tb.connect(*points)."""
    tb = kwargs.get('tb') or gr.top_block()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        tb.connect(*points)
    for record in caught:
        assert record.category is gr.PortTypeWarning, record
    return caught


SHAPE_TEXT = ("both are {} bytes per item, so they are connected, but the items will be read with the other "
              "shape, sample by sample in the same order (the last axis varies fastest). If this is intended, "
              "say so with gr.reshape({}) between the two in connect; gr.transpose changes the order of the axes")


@contextlib.contextmanager
def fake_gr_blocks(in_item, out_item):
    """
    Have blocks.stream_to_vector, which gr.to_vector asks gr-blocks for,
    be a Python block whose ports are declared as in_item and out_item.
    """
    module = types.ModuleType('gnuradio.blocks')
    module.kept = []

    def stream_to_vector(itemsize, n):
        module.kept.append(thru(in_item, out_item, name='stream_to_vector'))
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


class test_matrix_types(gr_unittest.TestCase):

    # ---- the types -----------------------------------------------------

    def test_001_matrix_is_the_vector_and_the_tuple(self):
        m = gr.matrix(C64, 4, 1024)
        for other in (gr.vector(C64, (4, 1024)), (C64, (4, 1024)), gr.tensor(C64, (4, 1024)),
                      gr.matrix('complex64', 4, 1024), gr.matrix(np.dtype(C64), np.int64(4), 1024)):
            self.assertEqual(m, other)
            self.assertEqual(other, m)
            self.assertEqual(hash(m), hash(other))
            self.assertEqual(np.dtype(m), np.dtype(other))
        self.assertEqual({m: 1}[(C64, (4, 1024))], 1)
        self.assertIsInstance(m, gr.vector)
        self.assertIsInstance(m, tuple)
        self.assertIs(type(m), gr.matrix)
        self.assertNotEqual(m, gr.matrix(C64, 1024, 4))
        self.assertNotEqual(m, gr.vector(C64, 4096))
        self.assertNotEqual(m, gr.matrix(F32, 4, 1024))

    def test_002_matrix_attributes(self):
        m = gr.matrix(C64, 4, 1024)
        self.assertEqual((m.rows, m.cols, m.shape, m.vlen, m.itemsize), (4, 1024, (4, 1024), 4096, 32768))
        self.assertEqual(m.dtype, np.dtype(C64))
        self.assertEqual(tuple(m), (C64, (4, 1024)))
        self.assertEqual(gr.matrix(F32, 1, 1).shape, (1, 1))
        with self.assertRaises(AttributeError):
            m.rows = 2
        with self.assertRaises(AttributeError):
            m.other = 2
        # only a matrix has rows and columns
        self.assertFalse(hasattr(gr.vector(F32, (4, 8)), 'rows'))
        self.assertFalse(hasattr(gr.tensor(F32, (4, 8)), 'cols'))

    def test_003_repr(self):
        self.assertEqual(repr(gr.matrix(C64, 4, 1024)), "gr.matrix(complex64, 4, 1024)")
        self.assertEqual(repr(gr.matrix('>f4', 2, 3)), "gr.matrix(dtype('>f4'), 2, 3)")
        self.assertEqual(repr(gr.tensor(F32, (3, 224, 224))), "gr.tensor(float32, (3, 224, 224))")
        self.assertEqual(repr(gr.tensor(F32, [7])), "gr.tensor(float32, (7,))")
        self.assertEqual(str(gr.matrix(F32, 2, 2)), "gr.matrix(float32, 2, 2)")
        # the repr is the call that makes an equal type
        for item in (gr.matrix(C64, 4, 1024), gr.tensor(F32, (3, 224, 224)), gr.tensor(np.int16, (5,))):
            again = eval(repr(item), {'gr': gr, 'complex64': C64, 'float32': F32, 'int16': np.int16})
            self.assertEqual(again, item)
            self.assertIs(type(again), type(item))
        # the vector is written as it was
        self.assertEqual(repr(gr.vector(F32, (4, 8))), "gr.vector(float32, (4, 8))")

    def test_004_tensor(self):
        t = gr.tensor(F32, (3, 224, 224))
        self.assertEqual(t, (F32, (3, 224, 224)))
        self.assertEqual(t, gr.vector(F32, (3, 224, 224)))
        self.assertEqual(hash(t), hash((F32, (3, 224, 224))))
        self.assertEqual((t.shape, t.ndim, t.vlen, t.itemsize), ((3, 224, 224), 3, 150528, 602112))
        self.assertIsInstance(t, gr.vector)
        self.assertIs(type(t), gr.tensor)
        self.assertEqual(gr.tensor(F32, [2, 3]), gr.matrix(F32, 2, 3))
        one = gr.tensor(F32, (5,))
        self.assertEqual((one.shape, one.ndim, one.vlen), ((5,), 1, 5))
        self.assertEqual(one, gr.vector(F32, (5,)))
        self.assertEqual(np.dtype(one), np.dtype(gr.vector(F32, 5)))
        self.assertEqual(gr.tensor(F32, (1,)).shape, (1,))
        self.assertEqual(gr.tensor(np.uint8, (2, 3, 4, 5)).ndim, 4)

    def test_005_pickle_and_copy(self):
        for item in (gr.matrix(C64, 4, 1024), gr.tensor(F32, (3, 224, 224)), gr.matrix('>i2', 2, 2)):
            for again in (pickle.loads(pickle.dumps(item)), copy.copy(item), copy.deepcopy(item)):
                self.assertEqual(again, item)
                self.assertIs(type(again), type(item))
                self.assertEqual(repr(again), repr(item))

    def test_006_errors(self):
        def message(exception, call, *args):
            with self.assertRaises(exception) as caught:
                call(*args)
            return str(caught.exception)

        self.assertEqual(message(ValueError, gr.matrix, F32, 0, 4), "gr.matrix: rows must be at least 1, not 0")
        self.assertEqual(message(ValueError, gr.matrix, F32, 4, -1), "gr.matrix: cols must be at least 1, not -1")
        self.assertEqual(message(TypeError, gr.matrix, F32, 2.0, 4), "gr.matrix: rows must be an integer, not 2.0")
        self.assertEqual(message(TypeError, gr.matrix, F32, 2, True), "gr.matrix: cols must be an integer, not True")
        self.assertEqual(message(TypeError, gr.matrix, F32, (2, 3), 4),
                         "gr.matrix: rows must be an integer, not (2, 3)")
        self.assertEqual(message(TypeError, gr.matrix, None, 2, 2),
                         "gr.vector: the element type must be a numpy data type, not None")
        self.assertIn("holds Python objects", message(TypeError, gr.matrix, object, 2, 2))
        with self.assertRaises(TypeError):
            gr.matrix(F32, 4)
        with self.assertRaises(TypeError):
            gr.matrix(F32, (4, 8))
        self.assertEqual(message(TypeError, gr.tensor, F32, 5),
                         "gr.tensor: the shape must be a tuple of ints, as in (3, 224, 224), not 5")
        self.assertEqual(message(ValueError, gr.tensor, F32, ()),
                         "gr.tensor: the shape must have at least one dimension")
        self.assertEqual(message(ValueError, gr.tensor, F32, (3, 0)),
                         "gr.tensor: every dimension of the shape must be at least 1, not 0")
        # a str that is a name is a parameter of a function block (see qa_parameter_shapes); others are refused
        self.assertEqual(message(TypeError, gr.tensor, F32, (3, '4')),
                         "gr.tensor: every dimension of the shape must be an integer, not '4'")
        self.assertIn("is not a numpy data type", message(TypeError, gr.tensor, 'nope', (2, 2)))
        # those of gr.vector read as they did
        self.assertEqual(message(ValueError, gr.vector, F32, 0), "gr.vector: the length must be at least 1, not 0")
        self.assertEqual(message(TypeError, gr.vector, F32, '4'), "gr.vector: the length must be an integer, not '4'")
        self.assertEqual(message(ValueError, gr.vector, F32, (2, 0)),
                         "gr.vector: the length must be at least 1, not 0")

    # ---- in blocks -----------------------------------------------------

    def test_010_matrix_in_a_flowgraph(self):
        data = numbered(5, (4, 8), C64) * (1 + 2j)
        blk, snk = beamform(), sink(gr.vector(C64, 8))
        out = run(source(gr.matrix(C64, 4, 8), data), blk, snk)
        self.assertEqual(blk.shapes, {(4, 8)})
        self.assertEqual(out.shape, (5, 8))
        for i in range(5):
            for c in range(8):
                self.assertEqual(out[i, c], sum(data[i, r, c] for r in range(4)))

    def test_011_memory_order(self):
        # C order: element [r, c] of a matrix is number r * cols + c of
        # the same item seen as a vector, and the other way round
        flat = numbered(3, (6,))
        snk = sink(gr.matrix(F32, 2, 3))
        out = run(source(gr.vector(F32, 6), flat), snk)
        self.assertEqual(out.shape, (3, 2, 3))
        for i in range(3):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, r, c], flat[i, r * 3 + c])
        shaped = numbered(3, (2, 3, 4))
        snk = sink(gr.vector(F32, 24))
        out = run(source(gr.tensor(F32, (2, 3, 4)), shaped), snk)
        self.assertEqual(out.shape, (3, 24))
        for i in range(3):
            for a in range(2):
                for b in range(3):
                    for c in range(4):
                        self.assertEqual(out[i, (a * 3 + b) * 4 + c], shaped[i, a, b, c])

    def test_012_tensor_in_a_flowgraph(self):
        data = numbered(4, (2, 3, 4))
        snk = sink(gr.tensor(F32, (2, 3, 4)))
        out = run(source(gr.tensor(F32, (2, 3, 4)), data), snk)
        self.assertEqual({chunk.shape[1:] for chunk in snk.chunks}, {(2, 3, 4)})
        self.assertTrue(np.array_equal(out, data))
        self.assertEqual(out[3, 1, 2, 3], data[3, 1, 2, 3])

    def test_013_signatures(self):
        m = gr.matrix(C64, 4, 8)
        blk = thru(m, gr.tensor(F32, (2, 3, 4)))
        self.assertEqual(blk.in_sig().port_types(1), (np.dtype((C64, (4, 8))),))
        self.assertEqual(blk.input_signature().sizeof_stream_item(0), 256)
        self.assertEqual(blk.output_signature().sizeof_stream_item(0), 96)
        ins, outs = gr.stream_ports(blk)
        self.assertEqual((ins[0].dtype, ins[0].shape, ins[0].vlen, ins[0].itemsize), (np.dtype(C64), (4, 8), 32, 256))
        self.assertEqual((outs[0].dtype, outs[0].shape, outs[0].vlen), (np.dtype(F32), (2, 3, 4), 24))
        self.assertEqual(repr(blk.inputs[0]), "<gr.stream_port input 0 of thru 'thru': complex64 x (4, 8)>")
        # py_io_signature
        sig = gr.py_io_signature(1, 2, [m, gr.tensor(F32, (2, 2, 2))])
        self.assertEqual(list(sig), [np.dtype((C64, (4, 8))), np.dtype((F32, (2, 2, 2)))])
        self.assertEqual(sig.gr_io_signature().sizeof_stream_item(1), 32)

    def test_014_mapping_signature(self):
        class named(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'named', in_sig={'frames': gr.matrix(F32, 2, 3)},
                                       out_sig={'sums': gr.vector(F32, 3), 'cube': gr.tensor(F32, (1, 2, 3))})

            def work(self, input_items, output_items):
                output_items.sums[:] = input_items.frames.sum(axis=1)
                output_items.cube[:] = input_items.frames[:, np.newaxis] * 2
                return len(output_items.sums)

        blk = named()
        self.assertEqual(blk.input_names(), ('frames',))
        self.assertEqual(blk.inputs[0].shape, (2, 3))
        self.assertEqual([port.shape for port in blk.outputs], [(3,), (1, 2, 3)])
        data = numbered(4, (2, 3))
        tb = gr.top_block()
        src, sums, cube = source(gr.matrix(F32, 2, 3), data), sink((F32, 3)), sink(gr.tensor(F32, (1, 2, 3)))
        tb.connect(src, (blk, 'frames'))
        tb.connect((blk, 'sums'), sums)
        tb.connect((blk, 'cube'), cube)
        tb.run()
        self.assertTrue(np.array_equal(sums.data(), data.sum(axis=1)))
        self.assertTrue(np.array_equal(cube.data(), 2 * data.reshape(4, 1, 2, 3)))

    def test_015_ports_annotations(self):
        class annotated(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'annotated')
                self.shapes = set()

            @gr.ports
            def work(self, frames: gr.matrix(F32, 2, 3)) -> gr.tensor(F32, (3, 2)):
                self.shapes.add(frames.shape[1:])
                return frames.transpose(0, 2, 1)

        blk = annotated()
        self.assertEqual((blk.inputs[0].shape, blk.outputs[0].shape), ((2, 3), (3, 2)))
        data = numbered(4, (2, 3))
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(blk.shapes, {(2, 3)})
        self.assertEqual(out.shape, (4, 3, 2))
        for i in range(4):
            for r in range(2):
                for c in range(3):
                    self.assertEqual(out[i, c, r], data[i, r, c])

    def test_016_function_blocks(self):
        @gr.sync_function
        def trace(m: gr.matrix(F32, 3, 3)) -> F32:
            return np.trace(m, axis1=1, axis2=2)

        @gr.sync_function(per_item=True)
        def row_sums(m: gr.matrix(F32, 2, 3)) -> gr.vector(F32, 2):
            assert m.shape == (2, 3)
            return m.sum(axis=1)

        @gr.sync_function(in_sig=[gr.tensor(F32, (2, 2, 2))], out_sig=[gr.matrix(F32, 2, 4)])
        def halves(t):
            return t.reshape(len(t), 2, 4)

        data = numbered(4, (3, 3))
        out = gr_unittest.run_block(trace(), data)
        self.assertEqual(out.tolist(), [float(data[i, 0, 0] + data[i, 1, 1] + data[i, 2, 2]) for i in range(4)])
        data = numbered(4, (2, 3))
        out = gr_unittest.run_block(row_sums(), data)
        self.assertEqual(out.tolist(), [[float(sum(data[i, r])) for r in range(2)] for i in range(4)])
        blk = halves()
        self.assertEqual((blk.inputs[0].shape, blk.outputs[0].shape), ((2, 2, 2), (2, 4)))
        data = numbered(3, (2, 2, 2))
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(out[2, 1, 3], data[2, 1, 1, 1])
        self.assertEqual(out[2, 0, 3], data[2, 0, 1, 1])

    def test_017_hier_block_signature(self):
        blk = hier(gr.matrix(F32, 2, 3), gr.tensor(F32, (2, 3)))
        ins, outs = gr.stream_ports(blk)
        self.assertEqual((ins[0].dtype, ins[0].shape, ins[0].itemsize), (np.dtype(F32), (2, 3), 24))
        self.assertEqual(outs[0].shape, (2, 3))
        named = gr.hier_block2('named', in_sig={'frames': gr.matrix(C64, 4, 8)}, out_sig=None)
        self.assertEqual(named.input_names(), ('frames',))
        self.assertEqual(gr.stream_ports(named)[0][0].shape, (4, 8))

        class copy_hier(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'copy_hier', in_sig=[gr.matrix(F32, 2, 3)],
                                        out_sig=[gr.matrix(F32, 2, 3)])
                self.inner = gr.sync_function(in_sig=[gr.matrix(F32, 2, 3)], out_sig=[gr.matrix(F32, 2, 3)])(
                    lambda x: x + 1)()
                self.connect(self, self.inner, self)

        data = numbered(4, (2, 3))
        out = run(source(gr.matrix(F32, 2, 3), data), copy_hier(), sink(gr.matrix(F32, 2, 3)))
        self.assertTrue(np.array_equal(out, data + 1))

    def test_018_run_block(self):
        blk = beamform(2, 3)
        data = numbered(4, (2, 3), C64)
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(out.shape, (4, 3))
        self.assertTrue(np.array_equal(out, data.sum(axis=1)))
        # a C++ block is told the types: a matrix is one of them. The
        # gateway of a Python block is a C++ block.
        data = numbered(4, (2, 3), C64)
        out = gr_unittest.run_block(blk.gateway, data, in_types=gr.matrix(C64, 2, 3), out_types=gr.vector(C64, 3))
        self.assertEqual(out.shape, (4, 3))
        self.assertTrue(np.array_equal(out, data.sum(axis=1)))

    def test_019_item_of_an_adapter(self):
        self.assertEqual(repr(gr.to_vector(4, gr.matrix(F32, 2, 2))), repr(gr.to_vector(4, gr.vector(F32, (2, 2)))))
        self.assertEqual(repr(gr.to_stream(gr.tensor(C64, (2, 2)))), repr(gr.to_stream((C64, (2, 2)))))
        with fake_gr_blocks(gr.matrix(F32, 2, 2), gr.matrix(F32, 4, 4)) as blocks:
            tb = gr.top_block()
            adapter = gr.to_vector(4, gr.matrix(F32, 2, 2))
            self.assertEqual(connect_warnings(source(gr.matrix(F32, 2, 2)), adapter, sink(gr.matrix(F32, 4, 4)), tb=tb),
                             [])
            self.assertIs(adapter.block, blocks.kept[0])

    # ---- connect: the shapes of two ports --------------------------------

    def test_030_warning(self):
        tb = gr.top_block()
        src, dst = source(gr.matrix(F32, 4, 8)), sink(gr.matrix(F32, 8, 4))
        caught = connect_warnings(src, dst, tb=tb)
        self.assertEqual(len(caught), 1)
        self.assertEqual(
            str(caught[0].message),
            "connect: output 0 of source 'source' is float32 x (4, 8) and input 0 of sink 'sink' expects "
            "float32 x (8, 4): " + SHAPE_TEXT.format(128, (8, 4)))
        self.assertIs(caught[0].category, gr.PortTypeWarning)
        # reported at the line that called connect
        self.assertEqual(caught[0].filename, connect_warnings.__code__.co_filename)
        # the connection was made
        self.assertEqual(tb.connections(), [(src, 0, dst, 0)])

    def test_031_the_samples_keep_their_order(self):
        # what the warning says: the same samples, read with the other shape
        data = numbered(3, (2, 3))
        snk = sink(gr.matrix(F32, 3, 2))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.PortTypeWarning)
            out = run(source(gr.matrix(F32, 2, 3), data), snk)
        for i in range(3):
            for r in range(3):
                for c in range(2):
                    self.assertEqual(out[i, r, c], data[i].ravel()[r * 2 + c])
        self.assertNotEqual(out[0, 1, 0], data[0, 0, 1])    # not the transpose

    def test_032_warned_pairs(self):
        M = gr.matrix
        for src_item, dst_item in ((M(F32, 4, 8), M(F32, 8, 4)), (M(F32, 4, 8), M(F32, 2, 16)),
                                   ((F32, (4, 8)), (F32, (8, 4))), (gr.vector(F32, (4, 8)), gr.tensor(F32, (8, 4))),
                                   (M(F32, 4, 8), gr.tensor(F32, (2, 4, 4))), (gr.tensor(F32, (2, 4, 4)), M(F32, 4, 8)),
                                   (gr.tensor(C64, (2, 3, 4)), gr.tensor(C64, (4, 3, 2))),
                                   (M(F32, 1, 32), M(F32, 4, 8)), (M(F32, 32, 1), M(F32, 1, 32)),
                                   (M(F32, 1, 1), gr.tensor(F32, (1, 1, 1))),
                                   # bytes of either sign are one type, their shape counts
                                   (M(np.int8, 4, 8), M(np.uint8, 8, 4))):
            caught = connect_warnings(source(src_item), sink(dst_item))
            self.assertEqual(len(caught), 1, (src_item, dst_item))
            self.assertIn("read with the other shape", str(caught[0].message))

    def test_033_silent_pairs(self):
        M = gr.matrix
        for src_item, dst_item in ((M(F32, 4, 8), M(F32, 4, 8)), (M(F32, 4, 8), (F32, (4, 8))),
                                   (gr.tensor(F32, (2, 3, 4)), gr.vector(F32, (2, 3, 4))),
                                   # a vector goes with every shape of as many samples
                                   (M(F32, 4, 8), gr.vector(F32, 32)), (gr.vector(F32, 32), M(F32, 8, 4)),
                                   (M(F32, 4, 8), gr.tensor(F32, (32,))), (gr.tensor(F32, (32,)), M(F32, 4, 8)),
                                   (gr.tensor(F32, (2, 4, 4)), (F32, 32)), ((F32, 32), gr.tensor(F32, (2, 4, 4))),
                                   (gr.vector(F32, 32), gr.tensor(F32, (32,))),
                                   # and so does a stream
                                   (F32, M(F32, 1, 1)), (M(F32, 1, 1), F32),
                                   (M(np.int8, 4, 8), M(np.uint8, 4, 8)), (M(np.int8, 4, 8), (np.uint8, 32))):
            caught = connect_warnings(source(src_item), sink(dst_item))
            self.assertEqual(caught, [], (src_item, dst_item))

    def test_034_other_type_and_other_shape_is_one_warning(self):
        caught = connect_warnings(source(gr.matrix(C64, 2, 8)), sink(gr.matrix(F32, 8, 4)))
        self.assertEqual(len(caught), 1)
        self.assertEqual(
            str(caught[0].message),
            "connect: output 0 of source 'source' is complex64 x (2, 8) and input 0 of sink 'sink' expects "
            "float32 x (8, 4): both are 128 bytes per item, so they are connected, but the items will be read as "
            "the other type. If this is intended, ignore gr.PortTypeWarning with warnings.filterwarnings")
        # another type, and a vector on one side: as before
        self.assertEqual(len(connect_warnings(source(gr.matrix(C64, 2, 8)), sink((F32, 32)))), 1)

    def test_035_other_sizes_are_the_error_they_were(self):
        tb = gr.top_block()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter('always')
            with self.assertRaises(ValueError) as caught:
                tb.connect(source(gr.matrix(F32, 4, 8)), sink(gr.matrix(F32, 4, 4)))
        self.assertTrue(str(caught.exception).startswith('itemsize mismatch: '))
        self.assertIn("output 0 of source 'source' is float32 x (4, 8), input 0 of sink 'sink' expects "
                      "float32 x (4, 4)", str(caught.exception))
        self.assertEqual(caught_warnings, [])

    def test_036_unknown_shapes_never_warn(self):
        # the gateway of a Python block is a C++ block: only its item size is known
        src, dst = source(gr.matrix(F32, 4, 8)), sink(gr.matrix(F32, 8, 4))
        self.assertEqual(connect_warnings(src.gateway, dst), [])
        self.assertEqual(connect_warnings(src, dst.gateway), [])
        self.assertEqual(connect_warnings(src.gateway, dst.gateway), [])
        # a hier block made with gr.io_signature
        untyped = gr.hier_block2('untyped', gr.io_signature(1, 1, 128), gr.io_signature(1, 1, 128))
        untyped.inner = thru(gr.matrix(F32, 2, 16), gr.matrix(F32, 16, 2))
        self.assertEqual(connect_warnings(untyped, untyped.inner, untyped, tb=untyped), [])
        self.assertEqual(connect_warnings(src, untyped, dst), [])

    def test_037_once_per_connection_in_a_chain(self):
        tb = gr.top_block()
        src, mid, dst = source(gr.matrix(F32, 4, 8)), thru(gr.matrix(F32, 8, 4), gr.matrix(F32, 8, 4)), \
            sink(gr.matrix(F32, 2, 16))
        caught = connect_warnings(src, mid, dst, tb=tb)
        self.assertEqual(len(caught), 2)
        self.assertIn("output 0 of source 'source' is float32 x (4, 8) and input 0 of thru 'thru' expects "
                      "float32 x (8, 4)", str(caught[0].message))
        self.assertIn("output 0 of thru 'thru' is float32 x (8, 4) and input 0 of sink 'sink' expects "
                      "float32 x (2, 16)", str(caught[1].message))
        # one differing connection in a chain of three blocks
        caught = connect_warnings(source(gr.matrix(F32, 8, 4)), thru(gr.matrix(F32, 8, 4), gr.matrix(F32, 8, 4)),
                                  sink(gr.matrix(F32, 4, 8)))
        self.assertEqual(len(caught), 1)

    def test_038_port_chain(self):
        src, mid, dst = source(gr.matrix(F32, 4, 8)), thru(gr.matrix(F32, 8, 4), gr.matrix(F32, 8, 4)), \
            sink(gr.matrix(F32, 8, 4))
        caught = connect_warnings(src >> mid >> dst)
        self.assertEqual(len(caught), 1)
        self.assertIn("input 0 of thru 'thru' expects float32 x (8, 4)", str(caught[0].message))
        self.assertEqual(caught[0].filename, connect_warnings.__code__.co_filename)
        caught = connect_warnings(src[0] >> (dst, 0))
        self.assertEqual(len(caught), 1)

    def test_039_fans(self):
        M = gr.matrix
        src = source(M(F32, 4, 8))
        same, other, flat, another = sink(M(F32, 4, 8), 'same'), sink(M(F32, 8, 4), 'other'), \
            sink((F32, 32), 'flat'), sink(M(F32, 2, 16), 'another')
        caught = connect_warnings(src, [same, other, flat, another])
        self.assertEqual(len(caught), 2)
        self.assertIn("input 0 of sink 'other' expects float32 x (8, 4)", str(caught[0].message))
        self.assertIn("input 0 of sink 'another' expects float32 x (2, 16)", str(caught[1].message))
        # fan-in: the second element goes to input 1
        a, b, dst = source(M(F32, 4, 8), name='a'), source(M(F32, 8, 4), name='b'), two_in(M(F32, 4, 8))
        caught = connect_warnings([a, b], dst)
        self.assertEqual(len(caught), 1)
        self.assertIn("output 0 of source 'b' is float32 x (8, 4) and input 1 of two_in 'two_in' expects "
                      "float32 x (4, 8)", str(caught[0].message))
        self.assertEqual(caught[0].filename, connect_warnings.__code__.co_filename)

    def test_040_named_ports(self):
        class named(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'named', in_sig={'frames': gr.matrix(F32, 4, 8)},
                                       out_sig={'flat': (F32, 32), 'turned': gr.matrix(F32, 8, 4)})

            def work(self, input_items, output_items):
                return len(output_items[0])

        blk = named()
        caught = connect_warnings(source(gr.matrix(F32, 8, 4)), (blk, 'frames'))
        self.assertEqual(len(caught), 1)
        self.assertEqual(
            str(caught[0].message),
            "connect: output 0 of source 'source' is float32 x (8, 4) and input 0 'frames' of named 'named' "
            "expects float32 x (4, 8): " + SHAPE_TEXT.format(128, (4, 8)))
        self.assertEqual(connect_warnings((blk, 'flat'), sink(gr.matrix(F32, 4, 8))), [])
        caught = connect_warnings(blk['turned'], sink(gr.matrix(F32, 4, 8)))
        self.assertEqual(len(caught), 1)
        self.assertIn("output 1 'turned' of named 'named' is float32 x (8, 4)", str(caught[0].message))
        self.assertEqual(connect_warnings((blk, 'turned'), sink(gr.matrix(F32, 8, 4))), [])

    def test_041_hier_blocks(self):
        M = gr.matrix
        # from outside, a typed hier block is a block that knows its shapes
        blk = hier(M(F32, 4, 8), M(F32, 4, 8))
        caught = connect_warnings(source(M(F32, 8, 4)), blk, sink(M(F32, 2, 16)))
        self.assertEqual(len(caught), 2)
        self.assertIn("input 0 of hier 'hier' expects float32 x (4, 8)", str(caught[0].message))
        self.assertIn("output 0 of hier 'hier' is float32 x (4, 8) and input 0 of sink 'sink' expects "
                      "float32 x (2, 16)", str(caught[1].message))
        self.assertEqual(connect_warnings(source(M(F32, 4, 8)), blk, sink((F32, 32))), [])
        # inside, its own ports against those of the inner blocks
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            hier(M(F32, 4, 8), M(F32, 4, 8), inner_in=M(F32, 8, 4), inner_out=M(F32, 2, 16))
        self.assertEqual([str(record.message) for record in caught], [
            "connect: input 0 of hier 'hier' is float32 x (4, 8) and input 0 of thru 'inner' expects "
            "float32 x (8, 4): " + SHAPE_TEXT.format(128, (8, 4)),
            "connect: output 0 of thru 'inner' is float32 x (2, 16) and output 0 of hier 'hier' is "
            "float32 x (4, 8): " + SHAPE_TEXT.format(128, (4, 8))])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            hier(M(F32, 4, 8), (F32, 32), inner_in=(F32, 32), inner_out=M(F32, 2, 16))
        self.assertEqual(caught, [])

    def test_042_through_an_adapter(self):
        # an adapter becomes a block, and its connections are checked
        # as those of any block: once each
        M = gr.matrix
        with fake_gr_blocks(F32, M(F32, 8, 4)):
            tb = gr.top_block()
            src, adapter, dst = source(F32), gr.to_vector(32), sink(M(F32, 4, 8))
            caught = connect_warnings(src, adapter, dst, tb=tb)
            self.assertEqual(len(caught), 1)
            self.assertEqual(
                str(caught[0].message),
                "connect: output 0 of thru 'stream_to_vector' is float32 x (8, 4) and input 0 of sink 'sink' "
                "expects float32 x (4, 8): " + SHAPE_TEXT.format(128, (4, 8)))
            self.assertEqual(caught[0].filename, connect_warnings.__code__.co_filename)
            # the adapter as a block, and in a chain made with >>
            caught = connect_warnings(adapter, sink(M(F32, 2, 16)), tb=tb)
            self.assertEqual(len(caught), 1)
            self.assertEqual(connect_warnings(adapter, sink(M(F32, 8, 4)), tb=tb), [])
            self.assertEqual(connect_warnings(adapter, sink((F32, 32)), tb=tb), [])
            caught = connect_warnings(source(F32) >> gr.to_vector(32) >> sink(M(F32, 4, 8)))
            self.assertEqual(len(caught), 1)
            self.assertEqual(connect_warnings(source(F32), gr.to_vector(32), sink(M(F32, 8, 4))), [])

    def test_043_filters(self):
        src, dst = source(gr.matrix(F32, 4, 8)), sink(gr.matrix(F32, 8, 4))
        with warnings.catch_warnings():
            warnings.simplefilter('error', gr.PortTypeWarning)
            tb = gr.top_block()
            with self.assertRaises(gr.PortTypeWarning):
                tb.connect(src, dst)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.filterwarnings('ignore', category=gr.PortTypeWarning)
            gr.top_block().connect(src, dst)
        self.assertEqual(caught, [])

    def test_044_disconnect_does_not_warn(self):
        tb = gr.top_block()
        src, dst = source(gr.matrix(F32, 4, 8)), sink(gr.matrix(F32, 8, 4))
        self.assertEqual(len(connect_warnings(src, dst, tb=tb)), 1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tb.disconnect(src, dst)
        self.assertEqual(caught, [])
        self.assertEqual(tb.connections(), [])


if __name__ == '__main__':
    gr_unittest.run(test_matrix_types)
