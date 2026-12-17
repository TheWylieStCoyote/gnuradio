#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import re
import sys
import warnings

import numpy as np

from gnuradio import gr, gr_unittest

F32 = np.float32
C64 = np.complex64
VEC = (np.float32, 4)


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
    def __init__(self, in_item=C64, out_item=None, name='thru'):
        gr.sync_block.__init__(self, name, in_sig=[in_item], out_sig=[out_item or in_item])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class detector(gr.sync_block):
    """complex64 in; out: the power of each sample, and the same four times as a vector."""

    def __init__(self):
        gr.sync_block.__init__(self, 'detector', in_sig={'iq': C64}, out_sig={'power': F32, 'spectrum': VEC})

    def work(self, inp, out):
        out.power[:] = np.abs(inp.iq) ** 2
        out.spectrum[:] = out.power[:, np.newaxis]
        return len(out.power)


class channel(gr.hier_block2):
    """The hier block of the docstring: a list as in_sig, a mapping as out_sig."""

    def __init__(self):
        gr.hier_block2.__init__(self, 'channel', in_sig=[C64], out_sig={'power': F32, 'spectrum': VEC})
        self.detector = detector()
        self.connect(self, self.detector)
        self.connect((self.detector, 'power'), (self, 'power'))
        self.connect((self.detector, 'spectrum'), (self, 'spectrum'))


class wrapper(gr.hier_block2):
    """One input and one output around one inner block; nothing is connected if inner is None."""

    def __init__(self, in_sig, out_sig, inner=None, **kwargs):
        gr.hier_block2.__init__(self, 'wrapper', in_sig, out_sig, **kwargs)
        self.inner = inner
        if inner is not None:
            self.connect(self, inner, self)


def port_facts(block):
    return [[(p.name, p.dtype, p.shape, p.vlen, p.itemsize) for p in side] for side in gr.stream_ports(block)]


def sizes(signature):
    return (signature.min_streams(), signature.max_streams(),
            [signature.sizeof_stream_item(i) for i in range(signature.max_streams())])


def caught_warnings(function):
    """The warnings of function(), which must all be gr.PortTypeWarning, as (text, filename) pairs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        function()
    for record in caught:
        assert record.category is gr.PortTypeWarning, record
    return [(str(record.message), record.filename) for record in caught]


def mismatch(function):
    """The message of the item size error of function(), block numbers replaced by N."""
    try:
        function()
    except ValueError as err:
        assert type(err) is gr.ItemsizeMismatchError
        return re.sub(r'[0-9]+(:[0-9]+ using )', r'N\1', str(err))
    raise AssertionError('connected')


class test_hier_types(gr_unittest.TestCase):

    def run_flowgraph(self, *connections):
        tb = gr.top_block()
        for connection in connections:
            tb.connect(*connection)
        tb.run()

    # ---- declaring ---------------------------------------------------

    def test_001_list_and_mapping(self):
        blk = channel()
        self.assertEqual(sizes(blk.input_signature()), (1, 1, [8]))
        self.assertEqual(sizes(blk.output_signature()), (2, 2, [4, 16]))
        self.assertEqual(blk.input_names(), (None,))
        self.assertEqual(blk.output_names(), ('power', 'spectrum'))
        self.assertEqual(port_facts(blk), [
            [(None, np.dtype(C64), (), 1, 8)],
            [('power', np.dtype(F32), (), 1, 4), ('spectrum', np.dtype(F32), (4,), 4, 16)]])
        port = gr.stream_ports(blk)[1][1]
        self.assertIs(port.block, blk)
        self.assertEqual((port.direction, port.index), ('output', 1))
        self.assertEqual(repr(port), "<gr.stream_port output 1 'spectrum' of channel 'channel': float32 x 4>")
        self.assertEqual(gr.stream_port_of((blk, 'spectrum'), 'output'), port)
        self.assertEqual(gr.stream_port_of(blk, 'input').dtype, np.dtype(C64))
        self.assertEqual(gr.stream_ports(blk)[0].max_streams, 1)

    def test_002_positional_and_keyword_forms(self):
        expected = [[(None, np.dtype(C64), (), 1, 8)], [(None, np.dtype(F32), (4,), 4, 16)]]
        for blk in (gr.hier_block2('h', [C64], [VEC]),
                    gr.hier_block2('h', (C64,), (VEC,)),
                    gr.hier_block2('h', [C64], out_sig=[VEC]),
                    gr.hier_block2('h', in_sig=[C64], out_sig=[VEC]),
                    gr.hier_block2(name='h', out_sig=[VEC], in_sig=[C64]),
                    gr.hier_block2('h', input_signature=['c8'], output_signature=['4f4']),
                    gr.hier_block2('h', in_sig=[C64], output_signature=[VEC]),
                    gr.hier_block2('h', [C64], [VEC], None),
                    gr.hier_block2('h', gr.py_io_signature(1, 1, [C64]), gr.py_io_signature(1, 1, [VEC])),
                    wrapper([C64], [VEC])):
            self.assertEqual(port_facts(blk), expected)
            self.assertEqual(sizes(blk.input_signature()), (1, 1, [8]))
            self.assertEqual(sizes(blk.output_signature()), (1, 1, [16]))

    def test_003_no_ports(self):
        for nothing in (None, [], (), {}):
            blk = gr.hier_block2('h', nothing, [F32])
            self.assertEqual(sizes(blk.input_signature()), (0, 0, []))
            self.assertEqual(port_facts(blk), [[], [(None, np.dtype(F32), (), 1, 4)]])
            self.assertEqual(blk.input_names(), ())
            blk = gr.hier_block2('h', in_sig=[F32], out_sig=nothing)
            self.assertEqual(sizes(blk.output_signature()), (0, 0, []))
            self.assertEqual(port_facts(blk)[1], [])

    def test_004_io_signature_unchanged(self):
        blk = gr.hier_block2('h', gr.io_signature(1, 1, 8), gr.io_signature.makev(2, 2, [4, 16]))
        self.assertEqual(port_facts(blk), [[(None, None, None, None, 8)],
                                           [(None, None, None, None, 4), (None, None, None, None, 16)]])
        self.assertEqual(blk.input_names(), (None,))
        self.assertEqual(repr(gr.stream_ports(blk)[0][0]),
                         "<gr.stream_port input 0 of hier_block2 'h': 8 bytes per item>")
        blk = gr.hier_block2('h', in_sig=gr.io_signature(1, 1, 8), out_sig=gr.io_signature(1, 1, 4),
                             output_names=['out'])
        self.assertEqual(port_facts(blk), [[(None, None, None, None, 8)], [('out', None, None, None, 4)]])

    def test_005_each_side_on_its_own(self):
        blk = gr.hier_block2('h', gr.io_signature(1, 1, 8), {'power': F32})
        self.assertEqual(port_facts(blk), [[(None, None, None, None, 8)], [('power', np.dtype(F32), (), 1, 4)]])
        blk = gr.hier_block2('h', {'iq': C64}, gr.io_signature(1, 1, 4))
        self.assertEqual(port_facts(blk), [[('iq', np.dtype(C64), (), 1, 8)], [(None, None, None, None, 4)]])
        self.assertEqual((blk.input_names(), blk.output_names()), (('iq',), (None,)))

    def test_006_types_as_python_blocks_take_them(self):
        blk = gr.hier_block2('h', ['f4', np.dtype(np.int16), (np.uint8, (2, 3)), 'complex64', np.float64],
                             {'a': 'i1', 'b': (C64, 1024)})
        with warnings.catch_warnings():
            # a block without work(), made for its signatures only
            warnings.simplefilter('ignore', gr.BlockDefinitionWarning)
            py_block = gr.sync_block('b',
                                     in_sig=['f4', np.dtype(np.int16), (np.uint8, (2, 3)), 'complex64', np.float64],
                                     out_sig={'a': 'i1', 'b': (C64, 1024)})
        self.assertEqual(port_facts(blk), port_facts(py_block))
        self.assertEqual(sizes(blk.input_signature()), sizes(py_block.input_signature()))
        self.assertEqual(sizes(blk.output_signature()), sizes(py_block.output_signature()))
        self.assertEqual(blk.output_names(), py_block.output_names())
        self.assertEqual(gr.stream_ports(blk)[0][2].shape, (2, 3))

    def test_007_names_keyword_with_types(self):
        blk = gr.hier_block2('h', [C64, F32], [F32], input_names=['iq', 'ref'], output_names=('out',))
        self.assertEqual((blk.input_names(), blk.output_names()), (('iq', 'ref'), ('out',)))
        self.assertEqual([p.name for p in gr.stream_ports(blk)[0]], ['iq', 'ref'])
        # the same names both ways
        blk = gr.hier_block2('h', {'iq': C64, 'ref': F32}, {'out': F32}, input_names=['iq', 'ref'],
                             output_names=['out'])
        self.assertEqual((blk.input_names(), blk.output_names()), (('iq', 'ref'), ('out',)))
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': input_names \(ref, iq\) differs from the names "
                                    r"in the mapping given as input signature \(iq, ref\); give the names once"):
            gr.hier_block2('h', {'iq': C64, 'ref': F32}, [F32], input_names=['ref', 'iq'])
        with self.assertRaisesRegex(ValueError, r"output_names \(o\) differs from .* output signature \(out\)"):
            gr.hier_block2('h', [C64], {'out': F32}, output_names=['o'])
        with self.assertRaisesRegex(ValueError, "input_names has 1 name, but the input signature has 2 ports"):
            gr.hier_block2('h', {'iq': C64, 'ref': F32}, [F32], input_names=['iq'])

    def test_008_hier_blocks_have_no_inputs_attribute(self):
        blk = channel()
        self.assertFalse(hasattr(blk, 'inputs'))
        self.assertFalse(hasattr(blk, 'outputs'))
        self.assertFalse(hasattr(gr.top_block(), 'inputs'))

    def test_009_top_block_unchanged(self):
        tb = gr.top_block('top')
        self.assertEqual(gr.stream_ports(tb), ((), ()))
        self.assertEqual((tb.input_names(), tb.output_names()), ((), ()))
        self.assertEqual(sizes(tb.input_signature()), (0, 0, []))
        self.assertEqual(tb._gr_port_types, (None, None))

    def test_010_underlying_impl_ignores_signatures(self):
        impl = gr.hier_block2_pb('real', gr.io_signature(1, 1, 8), gr.io_signature(1, 1, 2))
        blk = gr.hier_block2('other', [F32, F32], {'x': F32}, impl)
        self.assertEqual(blk.name(), 'real')
        self.assertEqual(port_facts(blk), [[(None, None, None, None, 8)], [(None, None, None, None, 2)]])
        blk = gr.hier_block2('other', None, None, underlying_impl=impl, input_names=['iq'])
        self.assertEqual(blk.input_names(), ('iq',))

    # ---- errors ------------------------------------------------------

    def test_020_missing_and_doubled_arguments(self):
        prefix = 'hier_block2.' if sys.version_info >= (3, 10) else ''
        for call, text in (
                (lambda: gr.hier_block2('h'),
                 "__init__() missing 2 required positional arguments: 'input_signature' and 'output_signature'"),
                (lambda: gr.hier_block2('h', [F32]),
                 "__init__() missing 1 required positional argument: 'output_signature'"),
                (lambda: gr.hier_block2('h', out_sig=[F32]),
                 "__init__() missing 1 required positional argument: 'input_signature'"),
                (lambda: gr.hier_block2('h', in_sig=[F32]),
                 "__init__() missing 1 required positional argument: 'output_signature'")):
            with self.assertRaises(TypeError) as caught:
                call()
            self.assertEqual(str(caught.exception), prefix + text)
        with self.assertRaisesRegex(TypeError, "got both input_signature and in_sig"):
            gr.hier_block2('h', [F32], [F32], in_sig=[F32])
        with self.assertRaisesRegex(TypeError, "got both output_signature and out_sig"):
            gr.hier_block2('h', [F32], output_signature=[F32], out_sig=[F32])

    def test_021_what_is_not_a_signature(self):
        # as before: the error of the C++ constructor
        for bad in (1, 'f4', F32, 3.5, object(), np.dtype(F32)):
            with self.assertRaisesRegex(TypeError, r"incompatible constructor arguments"):
                gr.hier_block2('h', bad, gr.io_signature(1, 1, 4))
            with self.assertRaisesRegex(TypeError, r"incompatible constructor arguments"):
                gr.hier_block2('h', [F32], bad)

    def test_022_bad_types(self):
        with self.assertRaisesRegex(TypeError, r"^hier_block2 'h': input signature: .*nonsense"):
            gr.hier_block2('h', ['nonsense'], [F32])
        with self.assertRaisesRegex(TypeError, r"^hier_block2 'h': output signature: "):
            gr.hier_block2('h', [F32], {'a': 12})
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': input signature: every port needs an item "
                                    r"type, not None"):
            gr.hier_block2('h', [None], [F32])
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': output signature: port 'a' needs an item "
                                    r"type, not None"):
            gr.hier_block2('h', [F32], {'a': None})
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': input signature: <class 'str'>, given for "
                                    r"port 1, is not an item type of fixed size"):
            gr.hier_block2('h', [F32, str], [F32])
        with self.assertRaisesRegex(ValueError, r"given for port 0, is not an item type of fixed size"):
            gr.hier_block2('h', [F32], {'a': object})

    def test_023_bad_names(self):
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': input signature: port name '1x' is not a "
                                    r"valid Python identifier"):
            gr.hier_block2('h', {'1x': F32}, [F32])
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': output signature: port name 'class' is not"):
            gr.hier_block2('h', [F32], {'class': F32})
        with self.assertRaisesRegex(ValueError, r"hier_block2 'h': input signature: the keys of a mapping are "
                                    r"the names of the ports, as in {'iq': numpy.complex64}; .* is not a name"):
            gr.hier_block2('h', {F32: 1}, [F32])
        with self.assertRaisesRegex(ValueError, r"the keys of a mapping are the names of the ports"):
            gr.hier_block2('h', [F32], {'a': F32, 2: F32})
        # a name that a Python block could not use for the list given to work() is fine here
        blk = gr.hier_block2('h', {'append': F32}, {'append': F32})
        self.assertEqual((blk.input_names(), blk.output_names()), (('append',), ('append',)))

    def test_024_variable_number_of_ports(self):
        text = "Hierarchical blocks do not yet support arbitrary or variable numbers of inputs or outputs"
        with self.assertRaisesRegex(RuntimeError, text):
            gr.hier_block2('h', gr.io_signature(1, 2, 4), [F32])
        with self.assertRaisesRegex(RuntimeError, text):
            gr.hier_block2('h', gr.py_io_signature(1, -1, [F32]), [F32])
        blk = gr.hier_block2('h', gr.py_io_signature(3, 3, [C64, F32]), [F32])
        self.assertEqual([p.dtype for p in gr.stream_ports(blk)[0]], [np.dtype(C64), np.dtype(F32), np.dtype(F32)])

    # ---- running -----------------------------------------------------

    def test_030_run_through_typed_hier_block(self):
        data = np.array([1, 2, 3j, 0], dtype=C64)
        src, blk, power, spectrum = source(C64, data), channel(), sink(F32), sink(VEC)
        self.run_flowgraph((src, blk), ((blk, 'power'), power), ((blk, 'spectrum'), spectrum))
        self.assertEqual(power.received, [1.0, 4.0, 9.0, 0.0])
        self.assertEqual(spectrum.received, [[1.0] * 4, [4.0] * 4, [9.0] * 4, [0.0] * 4])

    def test_031_run_vectors_and_names_on_both_sides(self):
        class scale(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, 'scale', in_sig={'vec': VEC}, out_sig={'vec': VEC})
                self.first, self.second = thru(VEC), thru(VEC)
                self.connect((self, 'vec'), self.first, self.second, (self, 'vec'))

        data = np.arange(12, dtype=F32).reshape(3, 4)
        src, blk, snk = source(VEC, data), scale(), sink(VEC)
        self.assertEqual(caught_warnings(lambda: self.run_flowgraph((src, (blk, 'vec'), snk))), [])
        self.assertEqual(snk.received, data.tolist())

    def test_032_run_nested_and_numbers(self):
        inner = wrapper([F32], [F32], thru(F32))
        outer = wrapper({'x': F32}, {'y': F32}, inner)
        data = np.array([1, 2, 3], dtype=F32)
        src, snk = source(F32, data), sink(F32)
        self.assertEqual(caught_warnings(lambda: self.run_flowgraph(((src, 0), (outer, 0)), ((outer, 0), snk))), [])
        self.assertEqual(snk.received, [1.0, 2.0, 3.0])

    def test_033_disconnect_by_name(self):
        blk = gr.hier_block2('h', {'a': F32}, {'b': F32})
        inner = thru(F32)
        blk.connect((blk, 'a'), inner, (blk, 'b'))
        blk.disconnect((blk, 'a'), inner)
        blk.disconnect(inner, (blk, 'b'))
        tb = gr.top_block()
        src = source(F32)
        tb.connect(src, (blk, 'a'))
        tb.disconnect(src, (blk, 'a'))

    def test_034_names_are_looked_up_by_direction(self):
        blk = gr.hier_block2('h', {'a': F32}, {'b': F32})
        with self.assertRaisesRegex(ValueError, r"connect: hier_block2 'h' has no input port named 'b' \('b' is "
                                    r"one of its output ports, but here the block is used as a source\)"):
            blk.connect((blk, 'b'), thru(F32))
        with self.assertRaisesRegex(ValueError, r"has no output port named 'a' .*used as a destination"):
            blk.connect(thru(F32), (blk, 'a'))
        with self.assertRaisesRegex(ValueError, r"has no input port named 'b' .*used as a destination"):
            gr.top_block().connect(source(F32), (blk, 'b'))

    # ---- connect explains with the types ------------------------------

    def test_040_mismatch_from_outside(self):
        blk = channel()
        self.assertEqual(
            mismatch(lambda: gr.top_block().connect(source(VEC), blk)),
            "itemsize mismatch: sourceN:0 using 16, channelN:0 using 8; output 0 of source 'source' is "
            "float32 x 4, input 0 of channel 'channel' expects complex64 (a stream)")
        self.assertEqual(
            mismatch(lambda: gr.top_block().connect((blk, 'spectrum'), sink(F32))),
            "itemsize mismatch: channelN:1 using 16, sinkN:0 using 4; output 1 'spectrum' of channel 'channel' is "
            "float32 x 4, input 0 of sink 'sink' expects float32 (a stream). Insert a vector-to-stream "
            "conversion (blocks.vector_to_stream)")
        self.assertTrue(
            mismatch(lambda: gr.top_block().connect((blk, 'power'), sink(VEC))).endswith(
                "; output 0 'power' of channel 'channel' is float32 (a stream), input 0 of sink 'sink' expects "
                "float32 x 4. Insert a stream-to-vector conversion (blocks.stream_to_vector)"))
        # two hier blocks
        self.assertTrue(
            mismatch(lambda: gr.top_block().connect((blk, 'spectrum'), channel())).endswith(
                "; output 1 'spectrum' of channel 'channel' is float32 x 4, input 0 of channel 'channel' expects "
                "complex64 (a stream)"))
        # only one side knows its type
        self.assertTrue(
            mismatch(lambda: gr.top_block().connect(
                (blk, 'spectrum'), gr.hier_block2('old', gr.io_signature(1, 1, 4), None))).endswith(
                "; output 1 'spectrum' of channel 'channel' is float32 x 4 (16 bytes per item), input 0 of "
                "hier_block2 'old' expects 4 bytes per item"))

    def test_041_same_size_warning_from_outside(self):
        blk = wrapper([F32], [F32], thru(F32))
        records = caught_warnings(lambda: gr.top_block().connect(source(np.int32), blk))
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0][0],
            "connect: output 0 of source 'source' is int32 (a stream) and input 0 of wrapper 'wrapper' expects "
            "float32 (a stream): both are 4 bytes per item, so they are connected, but the items will be read as "
            "the other type. If this is intended, ignore gr.PortTypeWarning with warnings.filterwarnings")
        self.assertEqual(records[0][1], __file__)
        records = caught_warnings(lambda: gr.top_block().connect(blk, sink(np.int32)))
        self.assertEqual(len(records), 1)
        self.assertIn("output 0 of wrapper 'wrapper' is float32 (a stream) and input 0 of sink 'sink' expects "
                      "int32 (a stream)", records[0][0])
        # hier block to hier block
        records = caught_warnings(lambda: gr.top_block().connect(blk, gr.hier_block2('h', {'n': np.int32}, None)))
        self.assertEqual(len(records), 1)
        self.assertIn("input 0 'n' of hier_block2 'h' expects int32", records[0][0])

    def test_042_no_warning_where_python_blocks_get_none(self):
        self.assertEqual(caught_warnings(lambda: gr.top_block().connect(source(F32), wrapper([F32], [F32]))), [])
        # the same samples in another shape, and the two bytes
        self.assertEqual(caught_warnings(lambda: gr.top_block().connect(
            source((F32, (2, 2))), wrapper([VEC], [np.int8]), sink(np.uint8))), [])
        # a side whose type is not known
        old = wrapper(gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))
        self.assertEqual(caught_warnings(lambda: gr.top_block().connect(source(np.int32), old, sink(F32))), [])
        half = wrapper(gr.io_signature(1, 1, 4), [F32])
        self.assertEqual(caught_warnings(lambda: gr.top_block().connect(source(np.int32), half)), [])
        self.assertEqual(len(caught_warnings(lambda: gr.top_block().connect(half, sink(np.int32)))), 1)
        # a C++ block
        self.assertEqual(caught_warnings(lambda: gr.top_block().connect(
            source(np.int32).gateway, wrapper([F32], [F32]))), [])

    def test_043_same_size_warning_inside(self):
        # inside, the input of the hier block is the source and its output the destination
        records = caught_warnings(lambda: wrapper([F32], [F32], thru(np.int32, F32)))
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0][0],
            "connect: input 0 of wrapper 'wrapper' is float32 (a stream) and input 0 of thru 'thru' expects "
            "int32 (a stream): both are 4 bytes per item, so they are connected, but the items will be read as "
            "the other type. If this is intended, ignore gr.PortTypeWarning with warnings.filterwarnings")
        self.assertEqual(records[0][1], __file__)
        records = caught_warnings(lambda: wrapper({'a': F32}, {'b': F32}, thru(F32, np.int32)))
        self.assertEqual(len(records), 1)
        self.assertIn("connect: output 0 of thru 'thru' is int32 (a stream) and output 0 'b' of wrapper 'wrapper' "
                      "is float32 (a stream): both are 4 bytes per item", records[0][0])
        # the types of the other side of the hier block do not matter
        self.assertEqual(caught_warnings(lambda: wrapper([np.int32], [F32], thru(np.int32, F32))), [])
        self.assertEqual(caught_warnings(lambda: wrapper([F32], [F32], thru(F32))), [])
        # as before without types
        self.assertEqual(caught_warnings(
            lambda: wrapper(gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4), thru(np.int32))), [])

    def test_044_other_item_size_inside_warns(self):
        # The C++ connect accepts this and the flowgraph fails to start.
        records = caught_warnings(lambda: wrapper([F32], [C64], thru(C64)))
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0][0],
            "connect: inside wrapper 'wrapper', input 0 of wrapper 'wrapper' is float32 (a stream) and is "
            "connected to input 0 of thru 'thru', which expects complex64 (a stream): the item sizes differ. "
            "This connection is accepted now, but the flowgraph will not start with it")
        self.assertEqual(records[0][1], __file__)
        records = caught_warnings(lambda: wrapper([F32], {'out': VEC}, thru(F32)))
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0][0],
            "connect: inside wrapper 'wrapper', output 0 of thru 'thru' is float32 (a stream) and is connected "
            "to output 0 'out' of wrapper 'wrapper', which is float32 x 4: the item sizes differ. This "
            "connection is accepted now, but the flowgraph will not start with it")
        # an inner block that knows only its item size: a C++ block, a hier block with io_signature
        blk = wrapper([F32], [F32])
        inner = thru(C64)
        records = caught_warnings(lambda: blk.connect(blk, inner.gateway))
        self.assertEqual(len(records), 1)
        self.assertIn("input 0 of wrapper 'wrapper' is float32 (4 bytes per item) and is connected to input 0 of "
                      "block_gateway 'thru', which expects 8 bytes per item: the item sizes differ", records[0][0])
        old = wrapper(gr.io_signature(1, 1, 8), gr.io_signature(1, 1, 8))
        records = caught_warnings(lambda: blk.connect(old, blk))
        self.assertEqual(len(records), 1)
        self.assertIn("output 0 of wrapper 'wrapper' is 8 bytes per item and is connected to output 0 of wrapper "
                      "'wrapper', which is float32 (4 bytes per item)", records[0][0])
        # equal sizes, and hier blocks made with io_signature, as before
        self.assertEqual(caught_warnings(lambda: wrapper([F32], [F32]).connect(blk, thru(F32).gateway)), [])
        self.assertEqual(caught_warnings(
            lambda: wrapper(gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 8), thru(C64))), [])

    def test_045_other_item_size_inside_still_fails_at_start(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.PortTypeWarning)
            blk = wrapper([F32], [C64], thru(C64))
        tb = gr.top_block()
        src, snk = source(F32), sink(C64)
        tb.connect(src, blk, snk)
        with self.assertRaisesRegex(ValueError, "^itemsize mismatch: source[0-9]+:0 using 4, thru[0-9]+:0 using 8$"):
            tb.start()

    def test_046_warning_as_error_leaves_the_connection(self):
        blk = wrapper([F32], [F32])
        inner = thru(np.int32, F32)
        with warnings.catch_warnings():
            warnings.simplefilter('error', gr.PortTypeWarning)
            with self.assertRaises(gr.PortTypeWarning):
                blk.connect(blk, inner)
        # connected, as between Python blocks
        blk.disconnect(blk, inner)


if __name__ == '__main__':
    gr_unittest.run(test_hier_types)
