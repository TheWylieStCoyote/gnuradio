#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import gc
import re
import time
import warnings
import weakref

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr.hier_block2 import _multiple_endpoints

F32 = np.float32
C64 = np.complex64
VEC = (np.complex64, 1024)


class source(gr.sync_block):
    def __init__(self, item=C64, data=None, name='source'):
        gr.sync_block.__init__(self, name, in_sig=None, out_sig=[item])
        self.data = data
        self.sent = False

    def work(self, input_items, output_items):
        if self.data is None or self.sent:
            return -1
        self.sent = True
        output_items[0][:len(self.data)] = self.data
        return len(self.data)


class sink(gr.sync_block):
    def __init__(self, item=C64, name='sink'):
        gr.sync_block.__init__(self, name, in_sig=[item], out_sig=None)
        self.received = []

    def work(self, input_items, output_items):
        self.received.extend(input_items[0].tolist())
        return len(input_items[0])


class thru(gr.sync_block):
    def __init__(self, in_item=C64, out_item=C64, name='thru'):
        gr.sync_block.__init__(self, name, in_sig=[in_item], out_sig=[out_item])

    def work(self, input_items, output_items):
        return len(output_items[0])


class power(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, 'power', in_sig={'iq': VEC}, out_sig={'power': (F32, 1024)})

    def work(self, inp, out):
        out.power[:] = np.abs(inp.iq) ** 2
        return len(out.power)


class decorated(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, 'decorated')

    @gr.ports
    def work(self, iq: C64, ref: F32) -> F32:
        return np.abs(iq) * ref


class hier(gr.hier_block2):
    def __init__(self, in_size=8, out_size=8, **kwargs):
        gr.hier_block2.__init__(self, 'hier', gr.io_signature(1, 1, in_size),
                                gr.io_signature(1, 1, out_size), **kwargs)
        self.inner = thru()
        self.connect(self, self.inner, self)


def mismatch(src, dst):
    """
    The message of the error of connecting src to dst. The number that
    the runtime appends to a block name ('sink0') depends on the blocks
    alive at that moment and is replaced by N.
    """
    tb = gr.top_block()
    try:
        tb.connect(src, dst)
    except ValueError as err:
        # the class the C++ error has here, a ValueError
        assert type(err) is gr.ItemsizeMismatchError
        return re.sub(r'[0-9]+(:[0-9]+ using )', r'N\1', str(err))
    raise AssertionError('connected')


def connect_warnings(*points, **kwargs):
    """The gr.PortTypeWarning records of tb.connect(*points)."""
    tb = kwargs.get('tb') or gr.top_block()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        tb.connect(*points)
    for record in caught:
        assert record.category is gr.PortTypeWarning, record
    return caught


class test_port_info(gr_unittest.TestCase):

    # ---- port objects ------------------------------------------------

    def test_001_python_block_ports(self):
        blk = thru(VEC, F32)
        self.assertEqual(len(blk.inputs), 1)
        self.assertEqual(len(blk.outputs), 1)
        port = blk.inputs[0]
        self.assertIsInstance(port, gr.stream_port)
        self.assertEqual(port.dtype, np.dtype(np.complex64))
        self.assertIsInstance(port.dtype, np.dtype)
        self.assertEqual(port.vlen, 1024)
        self.assertEqual(port.shape, (1024,))
        self.assertEqual(port.itemsize, 8192)
        self.assertIsNone(port.name)
        self.assertEqual(port.index, 0)
        self.assertEqual(port.direction, 'input')
        self.assertIs(port.block, blk)
        out = blk.outputs[0]
        self.assertEqual((out.dtype, out.vlen, out.shape, out.itemsize, out.direction),
                         (np.dtype(np.float32), 1, (), 4, 'output'))
        self.assertIsInstance(blk.inputs, tuple)
        self.assertEqual((blk.inputs.min_streams, blk.inputs.max_streams), (1, 1))

    def test_002_repr(self):
        self.assertEqual(repr(power().outputs[0]), "<gr.stream_port output 0 'power' of power 'power': float32 x 1024>")
        self.assertEqual(repr(thru().inputs[0]), "<gr.stream_port input 0 of thru 'thru': complex64>")
        self.assertEqual(repr(thru((F32, (4, 8))).inputs[0]),
                         "<gr.stream_port input 0 of thru 'thru': float32 x (4, 8)>")
        self.assertEqual(repr(gr.stream_ports(thru().gateway)[1][0]),
                         "<gr.stream_port output 0 of block_gateway 'thru': 8 bytes per item>")

    def test_003_shape(self):
        port = thru((F32, (4, 8))).inputs[0]
        self.assertEqual(port.shape, (4, 8))
        self.assertEqual(port.vlen, 32)
        self.assertEqual(port.itemsize, 128)
        self.assertEqual(port.dtype, np.dtype(np.float32))

    def test_004_names(self):
        blk = power()
        self.assertEqual([p.name for p in blk.inputs], ['iq'])
        self.assertEqual([p.name for p in blk.outputs], ['power'])
        blk = decorated()
        self.assertEqual([(p.name, p.dtype, p.index) for p in blk.inputs],
                         [('iq', np.dtype(C64), 0), ('ref', np.dtype(F32), 1)])
        self.assertEqual([(p.name, p.dtype) for p in blk.outputs], [(None, np.dtype(F32))])

    def test_005_no_ports(self):
        self.assertEqual(source().inputs, ())
        self.assertEqual(sink().outputs, ())
        self.assertEqual(len(source().outputs), 1)

    def test_006_read_only(self):
        port = thru().inputs[0]
        for name in ('dtype', 'vlen', 'shape', 'itemsize', 'name', 'index', 'direction', 'block', 'other'):
            with self.assertRaises(AttributeError):
                setattr(port, name, 1)

    def test_007_equality(self):
        blk, other = thru(), thru()
        self.assertEqual(blk.inputs[0], blk.inputs[0])
        self.assertEqual(hash(blk.inputs[0]), hash(blk.inputs[0]))
        self.assertNotEqual(blk.inputs[0], blk.outputs[0])
        self.assertNotEqual(blk.inputs[0], other.inputs[0])
        self.assertNotEqual(blk.inputs[0], 0)
        self.assertEqual(len({blk.inputs[0], blk.inputs[0], blk.outputs[0]}), 2)
        self.assertEqual(blk.inputs[0], gr.stream_port_of(blk, 'input'))

    def test_008_user_attributes_take_precedence(self):
        class mine(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'mine', in_sig=[F32], out_sig=[F32])
                self.inputs = ['a', 'b']
                self.outputs = 3

        class method(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, 'method', in_sig=[F32], out_sig=[F32])

            def inputs(self):
                return 'called'

        blk = mine()
        self.assertEqual(blk.inputs, ['a', 'b'])
        self.assertEqual(blk.outputs, 3)
        del blk.inputs
        self.assertEqual(blk.inputs[0].dtype, np.dtype(F32))
        # the helper works whatever the block does with the names
        inputs, outputs = gr.stream_ports(mine())
        self.assertEqual((inputs[0].dtype, outputs[0].dtype), (np.dtype(F32), np.dtype(F32)))
        self.assertEqual(method().inputs(), 'called')
        self.assertEqual(method().outputs[0].itemsize, 4)
        # on the class it is the descriptor, with a docstring
        self.assertIn('stream ports', gr.sync_block.inputs.__doc__)
        self.assertIn('stream ports', gr.basic_block.outputs.__doc__)

    def test_009_block_without_init(self):
        class forgot(gr.sync_block):
            def __init__(self):
                pass

        # as any other attribute of such a block
        def error(name):
            try:
                getattr(forgot(), name)
            except Exception as err:
                return type(err)

        self.assertIsNotNone(error('inputs'))
        self.assertIs(error('inputs'), error('input_signature'))
        self.assertIs(error('outputs'), error('input_signature'))

    def test_010_message_ports_not_included(self):
        import pmt
        blk = thru()
        blk.message_port_register_in(pmt.intern('cmd'))
        blk.message_port_register_out(pmt.intern('status'))
        self.assertEqual((len(blk.inputs), len(blk.outputs)), (1, 1))

    # ---- any block ---------------------------------------------------

    def test_020_stream_ports_python_block(self):
        blk = power()
        inputs, outputs = gr.stream_ports(blk)
        self.assertEqual(inputs, blk.inputs)
        self.assertEqual(outputs, blk.outputs)
        self.assertEqual((outputs[0].name, outputs[0].dtype, outputs[0].vlen), ('power', np.dtype(F32), 1024))

    def test_021_stream_ports_cpp_block(self):
        # The gateway is a C++ block as far as Python can tell
        blk = thru(VEC, F32)
        inputs, outputs = gr.stream_ports(blk.gateway)
        self.assertEqual((len(inputs), len(outputs)), (1, 1))
        port = inputs[0]
        self.assertEqual(port.itemsize, 8192)
        self.assertIsNone(port.dtype)
        self.assertIsNone(port.vlen)
        self.assertIsNone(port.shape)
        self.assertIsNone(port.name)
        self.assertEqual((port.index, port.direction), (0, 'input'))
        self.assertIs(port.block, blk.gateway)
        self.assertEqual(outputs[0].itemsize, 4)

    def test_022_stream_ports_hier_block(self):
        inputs, outputs = gr.stream_ports(hier())
        self.assertEqual([(p.itemsize, p.dtype, p.vlen, p.name) for p in inputs], [(8, None, None, None)])
        self.assertEqual([(p.itemsize, p.dtype, p.vlen, p.name) for p in outputs], [(8, None, None, None)])
        blk = hier(input_names=['iq'], output_names=['out'])
        inputs, outputs = gr.stream_ports(blk)
        self.assertEqual((inputs[0].name, outputs[0].name), ('iq', 'out'))
        self.assertIs(inputs[0].block, blk)
        self.assertEqual(repr(inputs[0]), "<gr.stream_port input 0 'iq' of hier 'hier': 8 bytes per item>")
        self.assertEqual(gr.stream_ports(gr.top_block()), ((), ()))
        self.assertFalse(hasattr(blk, 'inputs'))

    def test_023_variable_number_of_ports(self):
        class several(gr.sync_block):
            def __init__(self, low, high):
                gr.sync_block.__init__(self, 'several', in_sig=gr.py_io_signature(low, high, [C64, F32]),
                                       out_sig=None)

        inputs = several(1, 3).inputs
        self.assertEqual((inputs.min_streams, inputs.max_streams), (1, 3))
        self.assertEqual([(p.index, p.dtype, p.itemsize) for p in inputs],
                         [(0, np.dtype(C64), 8), (1, np.dtype(F32), 4), (2, np.dtype(F32), 4)])
        blk = several(2, -1)
        inputs = blk.inputs
        self.assertEqual((inputs.min_streams, inputs.max_streams), (2, -1))
        self.assertEqual(len(inputs), 2)
        port = gr.stream_port_of((blk, 7), 'input')
        self.assertEqual((port.index, port.dtype, port.itemsize, port.name), (7, np.dtype(F32), 4, None))
        inputs = several(0, -1).inputs
        self.assertEqual([(p.index, p.dtype) for p in inputs], [(0, np.dtype(C64))])
        # the same through io_signature only
        inputs, outputs = gr.stream_ports(several(1, 3).gateway)
        self.assertEqual([p.itemsize for p in inputs], [8, 4, 4])
        self.assertEqual((inputs.max_streams, len(outputs), outputs.max_streams), (3, 0, 0))

    def test_024_stream_ports_of_non_block(self):
        for bad in (3, None, 'blk', (thru(), 0)):
            with self.assertRaisesRegex(TypeError, 'is not a block'):
                gr.stream_ports(bad)

    def test_025_stream_port_of(self):
        blk = power()
        port = gr.stream_port_of(blk, 'output')
        self.assertEqual((port.index, port.name, port.dtype, port.vlen, port.itemsize),
                         (0, 'power', np.dtype(F32), 1024, 4096))
        self.assertEqual(gr.stream_port_of((blk, 0), 'input'), blk.inputs[0])
        self.assertEqual(gr.stream_port_of([blk, 'iq'], 'input'), blk.inputs[0])
        self.assertEqual(gr.stream_port_of((blk, np.int64(0)), 'input'), blk.inputs[0])
        port = gr.stream_port_of((blk.gateway, 0), 'input')
        self.assertEqual((port.itemsize, port.dtype, port.vlen), (8192, None, None))
        port = gr.stream_port_of((hier(input_names=['iq']), 'iq'), 'input')
        self.assertEqual((port.itemsize, port.dtype, port.name), (8, None, 'iq'))

    def test_026_stream_port_of_errors(self):
        blk = power()
        with self.assertRaisesRegex(IndexError, r"power 'power' has no output port 1 \(number of output ports: 1\)"):
            gr.stream_port_of((blk, 1), 'output')
        with self.assertRaises(IndexError):
            gr.stream_port_of((blk, -1), 'output')
        with self.assertRaises(IndexError):
            gr.stream_port_of(source(), 'input')
        with self.assertRaisesRegex(ValueError, "has no output port named 'iq'; its output ports are: power"):
            gr.stream_port_of((blk, 'iq'), 'output')
        with self.assertRaisesRegex(ValueError, "has no input port named 'iq'$"):
            gr.stream_port_of((thru(), 'iq'), 'input')
        with self.assertRaisesRegex(ValueError, 'direction'):
            gr.stream_port_of(blk, 'in')
        for bad in (3, None, (blk,), (blk, 0, 0)):
            with self.assertRaisesRegex(TypeError, 'an endpoint is'):
                gr.stream_port_of(bad, 'input')
        for bad in (0.5, True, None):
            with self.assertRaisesRegex(TypeError, 'a port is a number or a name'):
                gr.stream_port_of((blk, bad), 'input')
        with self.assertRaisesRegex(TypeError, 'is not a block'):
            gr.stream_port_of((3, 0), 'input')

    # ---- connect: item size mismatch ---------------------------------

    def test_040_vector_to_stream(self):
        self.assertEqual(
            mismatch(source(VEC), sink()),
            "itemsize mismatch: sourceN:0 using 8192, sinkN:0 using 8; output 0 of source 'source' is "
            "complex64 x 1024, input 0 of sink 'sink' expects complex64 (a stream). Insert a vector-to-stream "
            "conversion (blocks.vector_to_stream)")

    def test_041_stream_to_vector(self):
        self.assertEqual(
            mismatch(source(), sink(VEC)),
            "itemsize mismatch: sourceN:0 using 8, sinkN:0 using 8192; output 0 of source 'source' is "
            "complex64 (a stream), input 0 of sink 'sink' expects complex64 x 1024. Insert a stream-to-vector "
            "conversion (blocks.stream_to_vector)")

    def test_042_vector_lengths(self):
        self.assertTrue(mismatch(source(VEC), sink((C64, 256))).endswith(
            "is complex64 x 1024, input 0 of sink 'sink' expects complex64 x 256. Insert a conversion to "
            "shorter vectors (blocks.vector_to_stream splits each vector of 1024 into 4 of 256)"))
        self.assertTrue(mismatch(source((C64, 256)), sink(VEC)).endswith(
            "is complex64 x 256, input 0 of sink 'sink' expects complex64 x 1024. Insert a conversion to "
            "longer vectors (blocks.stream_to_vector joins 4 vectors of 256 into one of 1024)"))
        # no integer factor: described only
        self.assertTrue(mismatch(source(VEC), sink((C64, 100))).endswith(
            "is complex64 x 1024, input 0 of sink 'sink' expects complex64 x 100"))

    def test_043_other_type(self):
        self.assertTrue(mismatch(source(), sink(F32)).endswith(
            "sinkN:0 using 4; output 0 of source 'source' is complex64 (a stream), input 0 of sink 'sink' "
            "expects float32 (a stream)"))
        text = mismatch(source((F32, (4, 8))), sink((np.int16, 2)))
        self.assertTrue(text.endswith("is float32 x (4, 8), input 0 of sink 'sink' expects int16 x 2"), text)

    def test_044_cpp_side(self):
        self.assertEqual(
            mismatch(source(VEC).gateway, sink().gateway),
            "itemsize mismatch: sourceN:0 using 8192, sinkN:0 using 8; output 0 of block_gateway 'source' is "
            "8192 bytes per item, input 0 of block_gateway 'sink' expects 8 bytes per item")
        self.assertTrue(mismatch(source(VEC), sink().gateway).endswith(
            "; output 0 of source 'source' is complex64 x 1024 (8192 bytes per item), input 0 of block_gateway "
            "'sink' expects 8 bytes per item"))
        self.assertTrue(mismatch((source(VEC).gateway, 0), (sink(), 0)).endswith(
            "; output 0 of block_gateway 'source' is 8192 bytes per item, input 0 of sink 'sink' expects "
            "complex64 (8 bytes per item)"))

    def test_045_hier_side(self):
        self.assertEqual(
            mismatch(source(VEC), hier()),
            "itemsize mismatch: sourceN:0 using 8192, hierN:0 using 8; output 0 of source 'source' is "
            "complex64 x 1024 (8192 bytes per item), input 0 of hier 'hier' expects 8 bytes per item")
        self.assertTrue(mismatch(hier(output_names=['out']), sink(VEC)).endswith(
            "; output 0 'out' of hier 'hier' is 8 bytes per item, input 0 of sink 'sink' expects "
            "complex64 x 1024 (8192 bytes per item)"))

    def test_046_named_ports(self):
        text = mismatch((power(), 'power'), sink(F32))
        self.assertTrue(text.startswith("itemsize mismatch: powerN:0 using 4096, sinkN:0 using 4; "), text)
        self.assertTrue(text.endswith(
            "output 0 'power' of power 'power' is float32 x 1024, input 0 of sink 'sink' expects float32 "
            "(a stream). Insert a vector-to-stream conversion (blocks.vector_to_stream)"), text)
        text = mismatch(source(), (decorated(), 'ref'))
        self.assertIn("input 1 'ref' of decorated 'decorated' expects float32 (a stream)", text)

    def test_047_exception_type_and_cause(self):
        tb = gr.top_block()
        with self.assertRaises(ValueError) as caught:
            tb.connect(source(VEC), sink())
        err = caught.exception
        # gr.ItemsizeMismatchError is the ValueError that connect raises for this; explaining keeps it
        self.assertIs(type(err), gr.ItemsizeMismatchError)
        self.assertIs(type(err.__cause__), gr.ItemsizeMismatchError)
        self.assertRegex(str(err.__cause__), r"^itemsize mismatch: source\d+:0 using 8192, sink\d+:0 using 8$")
        self.assertTrue(str(err).startswith(str(err.__cause__) + '; '))

    def test_048_chain(self):
        # the edges before the bad one are connected, as before
        tb = gr.top_block()
        src, mid, dst = source(), thru(), sink(VEC)
        with self.assertRaisesRegex(ValueError, r"^itemsize mismatch: thru\d+:0 using 8, sink\d+:0 using 8192; "
                                                r"output 0 of thru 'thru' is complex64 \(a stream\)"):
            tb.connect(src, mid, dst)
        tb.disconnect(src, mid)

    def test_049_subclass_of_valueerror_is_kept(self):
        class item_size_error(ValueError):
            pass

        class two_arguments(ValueError):
            def __init__(self, text, more):
                ValueError.__init__(self, text)

        class fake(object):
            error = None

            @_multiple_endpoints
            def connect(self, *args):
                raise self.error

        tb = fake()
        tb.error = item_size_error('itemsize mismatch: a0:0 using 8192, b0:0 using 8')
        with self.assertRaises(ValueError) as caught:
            tb.connect(source(VEC), sink())
        self.assertIs(type(caught.exception), item_size_error)
        self.assertIs(caught.exception.__cause__, tb.error)
        self.assertEqual(str(caught.exception),
                         "itemsize mismatch: a0:0 using 8192, b0:0 using 8; output 0 of source 'source' is "
                         "complex64 x 1024, input 0 of sink 'sink' expects complex64 (a stream). Insert a "
                         "vector-to-stream conversion (blocks.vector_to_stream)")
        # a type that cannot be made from one message is raised as it is
        tb.error = two_arguments('itemsize mismatch: a0:0 using 8192, b0:0 using 8', 1)
        with self.assertRaises(two_arguments) as caught:
            tb.connect(source(VEC), sink())
        self.assertIs(caught.exception, tb.error)
        # not only ValueError
        tb.error = RuntimeError('itemsize mismatch: now a RuntimeError')
        with self.assertRaisesRegex(RuntimeError, r"^itemsize mismatch: now a RuntimeError; output 0 of"):
            tb.connect(source(VEC), sink())
        # other errors pass through untouched
        tb.error = ValueError('some other itemsize mismatch: x')
        with self.assertRaises(ValueError) as caught:
            tb.connect(source(VEC), sink())
        self.assertIs(caught.exception, tb.error)

    def test_050_other_errors_unchanged(self):
        tb = gr.top_block()
        src, dst = source(), sink()
        tb.connect(src, dst)
        with self.assertRaises(ValueError) as caught:
            tb.connect(source(), dst)
        self.assertRegex(str(caught.exception), r"^destination already in use by edge source\d+:0->sink\d+:0$")
        self.assertIsNone(caught.exception.__cause__)
        with self.assertRaises(ValueError) as caught:
            tb.connect((src, 3), sink())
        self.assertEqual(str(caught.exception), "port number 3 exceeds max of 0")
        with self.assertRaises(TypeError):
            tb.connect((src, 0.5), sink())

    def test_051_disconnect_is_not_explained(self):
        tb = gr.top_block()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter('always')
            with self.assertRaises(ValueError) as caught:
                tb.disconnect(source(VEC), sink())
        self.assertRegex(str(caught.exception), r"^cannot disconnect edge source\d+:0->sink\d+:0, not found$")
        self.assertEqual(caught_warnings, [])

    def test_052_blocks_not_kept_alive_by_the_error(self):
        tb = gr.top_block()
        src, dst = source(VEC), sink()
        refs = weakref.ref(src), weakref.ref(dst)
        gc.collect()
        gc.disable()
        try:
            try:
                tb.connect(src, dst)
            except ValueError:
                pass
            del src, dst
            self.assertEqual([ref() for ref in refs], [None, None])
        finally:
            gc.enable()

    # ---- connect: same size, other type -------------------------------

    def test_060_warning(self):
        tb = gr.top_block()
        caught = connect_warnings(source((C64, 4)), sink((F32, 8)), tb=tb)
        self.assertEqual(len(caught), 1)
        self.assertEqual(
            str(caught[0].message),
            "connect: output 0 of source 'source' is complex64 x 4 and input 0 of sink 'sink' expects "
            "float32 x 8: both are 32 bytes per item, so they are connected, but the items will be read as "
            "the other type. If this is intended, ignore gr.PortTypeWarning with warnings.filterwarnings")
        # reported at the line that called connect
        self.assertEqual(caught[0].filename, connect_warnings.__code__.co_filename)
        self.assertTrue(issubclass(gr.PortTypeWarning, UserWarning))

    def test_061_warned_pairs(self):
        for src_item, dst_item in ((F32, np.int32), (np.int16, np.uint16), (C64, (F32, 2)), ((F32, 2), C64),
                                   (np.float64, C64), (np.dtype('<f4'), np.dtype('>f4')),
                                   ((np.int8, 4), np.int32), ((np.int8, 4), (np.uint16, 2))):
            caught = connect_warnings(source(src_item), sink(dst_item))
            self.assertEqual(len(caught), 1, (src_item, dst_item))

    def test_062_compatible_pairs(self):
        for src_item, dst_item in ((C64, C64), (VEC, VEC), ((F32, (4, 8)), (F32, 32)), ((F32, 32), (F32, (8, 4))),
                                   (np.int8, np.uint8), ((np.uint8, 16), (np.int8, 16)), (np.float32, 'float32')):
            caught = connect_warnings(source(src_item), sink(dst_item))
            self.assertEqual(caught, [], (src_item, dst_item))

    def test_063_only_between_python_blocks(self):
        self.assertEqual(connect_warnings(source().gateway, sink((F32, 2))), [])
        self.assertEqual(connect_warnings(source((F32, 2)), sink().gateway), [])
        self.assertEqual(connect_warnings(source().gateway, sink().gateway), [])
        self.assertEqual(connect_warnings(source((F32, 2)), hier(), sink((F32, 2))), [])

    def test_064_once_per_connection(self):
        tb = gr.top_block()
        src, mid, last, dst = source(), thru(F32, C64), thru(C64, np.int32), sink(F32)
        # source -> thru is 8 and 4 bytes: connected one by one below
        caught = connect_warnings(mid, last, dst, tb=tb)
        self.assertEqual(len(caught), 1)
        self.assertIn("output 0 of thru 'thru' is int32 (a stream) and input 0 of sink 'sink' expects float32",
                      str(caught[0].message))
        # none when the connection is taken apart, one when it is made again
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tb.disconnect(last, dst)
        self.assertEqual(caught, [])
        self.assertEqual(len(connect_warnings((last, 0), (dst, 0), tb=tb)), 1)
        del src

    def test_065_no_warning_if_not_connected(self):
        tb = gr.top_block()
        dst = sink(np.int32)
        self.assertEqual(len(connect_warnings(source(F32), dst, tb=tb)), 1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            with self.assertRaisesRegex(ValueError, '^destination already in use'):
                tb.connect(source(F32), dst)
        self.assertEqual(caught, [])

    def test_066_named_ports(self):
        caught = connect_warnings((power(), 'power'), sink((np.int32, 1024)))
        self.assertEqual(len(caught), 1)
        self.assertIn("output 0 'power' of power 'power' is float32 x 1024 and", str(caught[0].message))

    def test_067_warning_as_error(self):
        # with the filter set to 'error' the warning is raised after the
        # connection has been made
        tb = gr.top_block()
        src, dst = source(F32), sink(np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter('error', gr.PortTypeWarning)
            with self.assertRaises(gr.PortTypeWarning):
                tb.connect(src, dst)
        tb.disconnect(src, dst)

    def test_068_connected_as_before(self):
        # the items are passed on as bytes, as they always were
        data = np.arange(1, 9, dtype=np.float32)
        tb = gr.top_block()
        src, dst = source(F32, data), sink(np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.PortTypeWarning)
            tb.connect(src, dst)
        tb.start()
        for _ in range(200):
            if len(dst.received) >= len(data):
                break
            time.sleep(0.01)
        tb.stop()
        tb.wait()
        self.assertEqual(dst.received[:len(data)], data.view(np.int32).tolist())

    # ---- the names are exported --------------------------------------

    def test_080_exports(self):
        from gnuradio.gr import gateway
        self.assertIs(gr.stream_port, gateway.stream_port)
        self.assertIs(gr.stream_ports, gateway.stream_ports)
        self.assertIs(gr.stream_port_of, gateway.stream_port_of)
        self.assertIs(gr.PortTypeWarning, gateway.PortTypeWarning)
        self.assertFalse(hasattr(gr, '_warnings'))
        self.assertFalse(hasattr(gr, 'warnings'))


if __name__ == '__main__':
    gr_unittest.run(test_port_info)
