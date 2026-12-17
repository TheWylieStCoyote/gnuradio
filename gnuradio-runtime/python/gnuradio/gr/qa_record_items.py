#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

# gr.record, the item type of a stream of records (a numpy structured
# dtype), in every place that takes an item type: io signatures,
# gr.ports, function blocks, hier blocks, gr.vector, gr.stream_ports,
# gr_unittest.run_block and the type check of connect().

import contextlib
import ctypes
import sys
import warnings

import numpy as np

from gnuradio import gr, gr_unittest

I16 = np.int16
C64 = np.complex64
IQ16 = gr.record(i=np.int16, q=np.int16)


def iq_items(n=6):
    """n records that differ in every field."""
    data = np.zeros(n, dtype=IQ16)
    data['i'] = np.arange(n) + 1
    data['q'] = -10 * (np.arange(n) + 1)
    return data


class source(gr.sync_block):
    """Outputs the given items once."""

    def __init__(self, item, data=None, name='source'):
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

    def __init__(self, item, name='sink'):
        gr.sync_block.__init__(self, name, in_sig=[item], out_sig=None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


class to_complex(gr.sync_block):
    """The example of the documentation: records in, complex out."""

    def __init__(self):
        gr.sync_block.__init__(self, "to_complex", in_sig=[IQ16], out_sig=[C64])

    def work(self, input_items, output_items):
        x = input_items[0]
        output_items[0][:] = x["i"] + 1j * x["q"]
        return len(x)


@contextlib.contextmanager
def recorded_warnings():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        yield caught


def connect_warnings(src_item, dst_item):
    """The gr.PortTypeWarning messages of connecting an output of src_item to an input of dst_item."""
    tb = gr.top_block()
    src, snk = source(src_item), sink(dst_item)
    with recorded_warnings() as caught:
        tb.connect(src, snk)
    tb.disconnect_all()
    return [str(w.message) for w in caught if issubclass(w.category, gr.PortTypeWarning)]


class test_record_type(gr_unittest.TestCase):
    """What gr.record returns."""

    def test_keywords(self):
        rec = gr.record(i=np.int16, q=np.int16)
        self.assertIs(type(rec), type(np.dtype([('i', np.int16)])))
        self.assertEqual(rec, np.dtype([('i', np.int16), ('q', np.int16)]))
        self.assertEqual(hash(rec), hash(np.dtype([('i', np.int16), ('q', np.int16)])))
        self.assertEqual(rec.names, ('i', 'q'))
        self.assertEqual(rec.itemsize, 4)

    def test_field_order_is_memory_order(self):
        rec = gr.record(c=np.uint8, a=np.uint32, b=np.uint16)
        self.assertEqual(rec.names, ('c', 'a', 'b'))
        self.assertEqual([rec.fields[name][1] for name in rec.names], [0, 1, 5])
        self.assertEqual(rec.itemsize, 7)
        item = np.zeros(1, dtype=rec)
        item['c'], item['a'], item['b'] = 0x11, 0x22222222, 0x3333
        self.assertEqual(item.tobytes(), b'\x11' + b'\x22' * 4 + b'\x33' * 2)

    def test_pairs(self):
        rec = gr.record([('i', np.int16), ('delta f', 'float32'), ('align', np.uint8)])
        self.assertEqual(rec.names, ('i', 'delta f', 'align'))
        self.assertEqual(rec, np.dtype([('i', '<i2'), ('delta f', '<f4'), ('align', 'u1')]))
        self.assertEqual(gr.record((('i', np.int16),)), gr.record(i=np.int16))

    def test_from_dtype(self):
        dtype = np.dtype([('i', np.int16), ('q', np.int16)])
        self.assertIs(gr.record(dtype), dtype)
        aligned = np.dtype([('a', np.uint8), ('b', np.float64)], align=True)
        self.assertIs(gr.record(aligned), aligned)
        self.assertIs(gr.record(aligned, align=True), aligned)
        self.assertIs(gr.record(IQ16), IQ16)

    def test_field_types(self):
        rec = gr.record(a='int16', b=np.dtype('>f4'), c=gr.vector(C64, 4), d=gr.matrix(np.float32, 2, 3),
                        e=gr.tensor(np.uint8, (2, 2, 2)), f=(np.int32, 3), g='S8', h=IQ16)
        self.assertEqual(rec['a'], np.dtype(np.int16))
        self.assertEqual(rec['b'].str, '>f4')
        self.assertEqual((rec['c'].base, rec['c'].shape), (np.dtype(C64), (4,)))
        self.assertEqual((rec['d'].base, rec['d'].shape), (np.dtype(np.float32), (2, 3)))
        self.assertEqual(rec['e'].shape, (2, 2, 2))
        self.assertEqual(rec['f'].shape, (3,))
        self.assertEqual(rec['g'].itemsize, 8)
        self.assertEqual(rec['h'], IQ16)
        self.assertEqual(rec.itemsize, 2 + 4 + 32 + 24 + 8 + 12 + 8 + 4)

    def test_nested_list_of_pairs(self):
        rec = gr.record(header=[('seq', np.uint32), ('flags', np.uint8)], value=np.float32)
        self.assertEqual(rec['header'], gr.record(seq=np.uint32, flags=np.uint8))
        self.assertEqual(rec.itemsize, 9)
        aligned = gr.record(header=[('flags', np.uint8), ('seq', np.uint32)], value=np.float64, align=True)
        self.assertEqual(aligned['header'].itemsize, 8)
        self.assertEqual(aligned.itemsize, 16)

    def test_packed_and_aligned_match_c_structs(self):
        class packed(ctypes.Structure):
            _pack_ = 1
            _fields_ = [('flag', ctypes.c_uint8), ('value', ctypes.c_double), ('count', ctypes.c_uint16)]

        class plain(ctypes.Structure):
            _fields_ = [('flag', ctypes.c_uint8), ('value', ctypes.c_double), ('count', ctypes.c_uint16)]

        fields = dict(flag=np.uint8, value=np.float64, count=np.uint16)
        for struct, rec in ((packed, gr.record(**fields)), (plain, gr.record(align=True, **fields))):
            self.assertEqual(rec.itemsize, ctypes.sizeof(struct))
            for name in fields:
                self.assertEqual(rec.fields[name][1], getattr(struct, name).offset, name)
        self.assertEqual(gr.record(**fields).itemsize, 11)

    def test_nested_aligned_structs(self):
        class inner(ctypes.Structure):
            _fields_ = [('flag', ctypes.c_uint8), ('seq', ctypes.c_uint32)]

        class outer(ctypes.Structure):
            _fields_ = [('tag', ctypes.c_uint8), ('header', inner), ('value', ctypes.c_double)]

        rec_inner = gr.record(flag=np.uint8, seq=np.uint32, align=True)
        rec = gr.record(tag=np.uint8, header=rec_inner, value=np.float64, align=True)
        self.assertEqual(rec.itemsize, ctypes.sizeof(outer))
        self.assertEqual(rec.fields['header'][1], outer.header.offset)
        self.assertEqual(rec.fields['value'][1], outer.value.offset)
        # A packed record keeps its layout inside an aligned one
        mixed = gr.record(tag=np.uint8, header=gr.record(flag=np.uint8, seq=np.uint32), value=np.float64,
                          align=True)
        self.assertEqual(mixed['header'].itemsize, 5)
        self.assertEqual(mixed.fields['header'][1], 1)

    def test_native_byte_order(self):
        rec = gr.record(a=np.int32, b=np.float32)
        self.assertTrue(rec.isnative)
        self.assertEqual(rec['a'].byteorder, '=')
        item = np.array([(1, 0.0)], dtype=rec)
        self.assertEqual(item.tobytes()[:4], (1).to_bytes(4, sys.byteorder))
        self.assertEqual(gr.record(a='>i4')['a'].str, '>i4')

    def test_errors(self):
        cases = [
            (lambda: gr.record(), ValueError, "at least one field"),
            (lambda: gr.record([]), ValueError, "at least one field"),
            (lambda: gr.record(i=object), TypeError, "field 'i'.*Python objects"),
            (lambda: gr.record(i=None), TypeError, "field 'i'.*not None"),
            (lambda: gr.record(i='S'), ValueError, "field 'i'.*no fixed item size"),
            (lambda: gr.record(i='nonsense'), TypeError, "field 'i'.*not a numpy data type"),
            (lambda: gr.record(i=(np.int16, np.int32)), TypeError, "field 'i'.*array field"),
            (lambda: gr.record(i=gr.vector(np.int16, "n")), TypeError, "field 'i'.*depends on a parameter"),
            (lambda: gr.record([('i', np.int16)], q=np.int16), TypeError, "not both"),
            (lambda: gr.record([('i', np.int16)], [('q', np.int16)]), TypeError, "2 positional"),
            (lambda: gr.record([('i', np.int16), ('i', np.int16)]), ValueError, "two fields called 'i'"),
            (lambda: gr.record([(1, np.int16)]), TypeError, "name of a field"),
            (lambda: gr.record([('', np.int16)]), TypeError, "name of a field"),
            (lambda: gr.record(np.int16), TypeError, "list of \\(name, type\\) pairs"),
            (lambda: gr.record("i2,i2"), TypeError, "list of \\(name, type\\) pairs"),
            (lambda: gr.record([('i', np.int16, 4)]), TypeError, "list of \\(name, type\\) pairs"),
            (lambda: gr.record(np.dtype(np.int16)), TypeError, "not a structured dtype"),
            (lambda: gr.record(np.dtype((IQ16, 4))), TypeError, "not a structured dtype"),
            (lambda: gr.record(np.dtype([('a', object)])), TypeError, "Python objects"),
            (lambda: gr.record(np.dtype([('a', 'u1'), ('b', 'f8')]), align=True), TypeError, "existing dtype"),
            (lambda: gr.record(i=np.int16, align=1), TypeError, "align must be True or False.*list form"),
            (lambda: gr.record(i=np.int16, align=np.uint8), TypeError, "align must be True or False"),
            (lambda: gr.record(h=[('a', object)]), TypeError, "field 'h'.*field 'a'.*Python objects"),
        ]
        for make, error, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(error, "^gr.record.*" + pattern):
                    make()


class test_record_ports(gr_unittest.TestCase):
    """Records as the items of the ports of blocks."""

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def run_chain(self, *blocks):
        with recorded_warnings() as caught:
            self.tb.connect(*blocks)
        self.assertEqual([str(w.message) for w in caught], [])
        self.tb.run()
        return blocks[-1].data()

    def test_class_block(self):
        data = iq_items()
        out = self.run_chain(source(IQ16, data), to_complex(), sink(C64))
        self.assertEqual(out.dtype, np.dtype(C64))
        self.assertEqual(out.tolist(), (data['i'] + 1j * data['q']).tolist())

    def test_record_output(self):
        class from_complex(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "from_complex", in_sig=[C64], out_sig=[IQ16])

            def work(self, input_items, output_items):
                out = output_items[0]
                out["i"][:] = input_items[0].real
                out["q"][:] = input_items[0].imag
                return len(out)

        data = (np.arange(5) + 1) * (1 - 2j)
        out = self.run_chain(source(C64, data.astype(C64)), from_complex(), sink(IQ16))
        self.assertEqual(out.dtype, IQ16)
        self.assertEqual(out['i'].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(out['q'].tolist(), [-2, -4, -6, -8, -10])

    def test_plain_numpy_dtype_is_the_same_type(self):
        plain = np.dtype([('i', np.int16), ('q', np.int16)])
        data = iq_items()
        out = self.run_chain(source(plain, data), sink(IQ16))
        self.assertEqual(out.tolist(), data.tolist())

    def test_mapping_signature(self):
        class named(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "named", in_sig={"iq": IQ16}, out_sig={"power": np.int32})

            def work(self, input_items, output_items):
                x = input_items.iq
                output_items.power[:] = x["i"].astype(np.int32) ** 2 + x["q"].astype(np.int32) ** 2
                return len(x)

        blk = named()
        self.assertEqual(blk.input_names(), ("iq",))
        self.assertEqual(blk.inputs[0].dtype, IQ16)
        data = iq_items()
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(out.tolist(), [int(i) ** 2 + int(q) ** 2 for i, q in data.tolist()])

    def test_ports_decorator(self):
        class typed(gr.sync_block):
            @gr.ports
            def work(self, x: IQ16) -> IQ16:
                y = x.copy()
                y["q"] = -y["q"]
                return y

        blk = typed()
        self.assertEqual(blk.in_sig().port_types(1)[0], IQ16)
        data = iq_items()
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(out.dtype, IQ16)
        self.assertEqual(out['i'].tolist(), data['i'].tolist())
        self.assertEqual(out['q'].tolist(), (-data['q']).tolist())

    def test_hier_block(self):
        class hier(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "hier", in_sig=[IQ16], out_sig=[C64])
                self.inner = to_complex()
                self.connect(self, self.inner, self)

        with recorded_warnings() as caught:
            blk = hier()
        self.assertEqual(caught, [])
        inputs, outputs = gr.stream_ports(blk)
        self.assertEqual((inputs[0].dtype, inputs[0].itemsize), (IQ16, 4))
        self.assertEqual(repr(inputs[0]), "<gr.stream_port input 0 of hier 'hier': record(i=int16, q=int16)>")
        data = iq_items()
        self.assertEqual(gr_unittest.run_block(blk, data).tolist(), (data['i'] + 1j * data['q']).tolist())

    def test_vector_of_records(self):
        item = gr.vector(IQ16, 3)
        self.assertEqual((item.itemsize, item.vlen, item.dtype), (12, 3, IQ16))

        class sums(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "sums", in_sig=[item], out_sig=[IQ16])
                self.shapes = set()

            def work(self, input_items, output_items):
                x = input_items[0]
                self.shapes.add(x.shape[1:])
                output_items[0]["i"] = x["i"].sum(axis=1)
                output_items[0]["q"] = x["q"].sum(axis=1)
                return len(x)

        blk = sums()
        port = blk.inputs[0]
        self.assertEqual((port.dtype, port.shape, port.vlen, port.itemsize), (IQ16, (3,), 3, 12))
        self.assertEqual(repr(port), "<gr.stream_port input 0 of sums 'sums': record(i=int16, q=int16) x 3>")
        data = iq_items(12).reshape(4, 3)
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(blk.shapes, {(3,)})
        self.assertEqual(out['i'].tolist(), data['i'].sum(axis=1).tolist())
        self.assertEqual(out['q'].tolist(), data['q'].sum(axis=1).tolist())

    def test_nested_and_array_fields(self):
        burst = gr.record(header=gr.record(seq=np.uint32, flags=np.uint8), samples=gr.vector(C64, 4),
                          weights=gr.matrix(np.float32, 2, 2))
        self.assertEqual(burst.itemsize, 5 + 32 + 16)

        class number(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "number", in_sig=[burst], out_sig=[burst])
                self.shapes = None

            def work(self, input_items, output_items):
                x, y = input_items[0], output_items[0]
                self.shapes = (x["samples"].shape[1:], x["weights"].shape[1:], x["header"]["seq"].shape[1:])
                y[:] = x
                y["header"]["seq"] += 100
                y["samples"] *= 2
                return len(y)

        data = np.zeros(3, dtype=burst)
        data["header"]["seq"] = [1, 2, 3]
        data["header"]["flags"] = [7, 8, 9]
        data["samples"] = (np.arange(12) + 1j).reshape(3, 4)
        data["weights"] = np.arange(12).reshape(3, 2, 2)
        blk = number()
        out = gr_unittest.run_block(blk, data)
        self.assertEqual(blk.shapes, ((4,), (2, 2), ()))
        self.assertEqual(out["header"]["seq"].tolist(), [101, 102, 103])
        self.assertEqual(out["header"]["flags"].tolist(), [7, 8, 9])
        self.assertEqual(out["samples"].tolist(), (2 * data["samples"]).tolist())
        self.assertEqual(out["weights"].tolist(), data["weights"].tolist())
        self.assertEqual(repr(blk.inputs[0]),
                         "<gr.stream_port input 0 of number 'number': record(header=record(seq=uint32, "
                         "flags=uint8), samples=complex64 x 4, weights=float32 x (2, 2))>")

    def test_aligned_record_stream(self):
        rec = gr.record(flag=np.uint8, value=np.float64, align=True)
        data = np.zeros(4, dtype=rec)
        data["flag"] = [1, 2, 3, 4]
        data["value"] = [0.5, 1.5, 2.5, 3.5]
        src, snk = source(rec, data), sink(rec)
        self.assertEqual(src.outputs[0].itemsize, 16)
        out = self.run_chain(src, snk)
        self.assertEqual(out.tolist(), data.tolist())

    def test_bytes_of_the_stream(self):
        # A block that knows only bytes, as a C++ block does, gets the
        # fields in the order given, without padding
        rec = gr.record(a=np.uint8, b=np.uint16, c=np.uint8)
        data = np.array([(1, 0x0203, 4), (5, 0x0607, 8)], dtype=rec)
        src, snk = source(rec, data), sink(gr.vector(np.uint8, rec.itemsize))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', gr.PortTypeWarning)
            self.tb.connect(src, snk)
        self.tb.run()
        low, high = (3, 2) if sys.byteorder == 'little' else (2, 3)
        self.assertEqual(snk.data().tolist(), [[1, low, high, 4], [5, low + 4, high + 4, 8]])

    def test_run_block_takes_and_returns_structured_arrays(self):
        data = iq_items()
        out = gr_unittest.run_block(to_complex(), data)
        self.assertEqual(out.tolist(), (data['i'] + 1j * data['q']).tolist())
        # a list of tuples is read as records of the port
        out = gr_unittest.run_block(to_complex(), [(1, 2), (3, 4)])
        self.assertEqual(out.tolist(), [1 + 2j, 3 + 4j])

    def test_stream_port_text(self):
        def text(item):
            return repr(source(item).outputs[0]).split(': ', 1)[1][:-1]

        self.assertEqual(text(IQ16), "record(i=int16, q=int16)")
        self.assertEqual(text(np.dtype([('i', '<i2'), ('q', '<i2')])), "record(i=int16, q=int16)")
        self.assertEqual(text(gr.record(flag=np.uint8, value=np.float64, align=True)),
                         "record(flag=uint8, value=float64, align=True)")
        self.assertEqual(text(gr.record([('delta f', np.float32), ('n', np.uint8)])),
                         "record([('delta f', float32), ('n', uint8)])")
        self.assertEqual(text(gr.record(a=np.dtype(np.int16).newbyteorder(), b='S8')),
                         "record(a='{}i2', b=bytes64)".format('>' if sys.byteorder == 'little' else '<'))
        odd = np.dtype({'names': ['a', 'b'], 'formats': [np.uint8, np.uint8], 'offsets': [0, 4], 'itemsize': 6})
        self.assertEqual(text(odd), "record('a': uint8 at byte 0, 'b': uint8 at byte 4; 6 bytes)")
        self.assertEqual(text(gr.matrix(IQ16, 2, 3)), "record(i=int16, q=int16) x (2, 3)")
        # other types read as before
        self.assertEqual(text(C64), "complex64")
        self.assertEqual(text(gr.vector(C64, 4)), "complex64 x 4")


class test_record_connect(gr_unittest.TestCase):
    """The type check of connect() with records."""

    def test_same_record_is_silent(self):
        self.assertEqual(connect_warnings(IQ16, IQ16), [])
        self.assertEqual(connect_warnings(IQ16, gr.record(i=np.int16, q=np.int16)), [])
        self.assertEqual(connect_warnings(IQ16, np.dtype([('i', '<i2'), ('q', '<i2')])), [])
        self.assertEqual(connect_warnings(gr.vector(IQ16, 4), gr.vector(IQ16, 4)), [])

    def test_same_layout_written_differently_is_silent(self):
        offsets = np.dtype({'names': ['i', 'q'], 'formats': [np.int16, np.int16], 'offsets': [0, 2],
                            'itemsize': 4})
        self.assertEqual(connect_warnings(IQ16, offsets), [])
        # packed and aligned give the same layout for these fields
        self.assertEqual(connect_warnings(gr.record(a=np.int32, b=np.int32, align=True),
                                          gr.record(a=np.int32, b=np.int32)), [])

    def test_other_fields_of_equal_size_warn(self):
        for other, text in (
                (gr.record(a=np.int16, b=np.int16), "record(a=int16, b=int16)"),
                (gr.record(q=np.int16, i=np.int16), "record(q=int16, i=int16)"),
                (gr.record(i=np.int8, pad=np.int8, q=np.int16), "record(i=int8, pad=int8, q=int16)"),
                (gr.record(i=np.uint16, q=np.uint16), "record(i=uint16, q=uint16)"),
                (gr.record(i=np.int16, q=gr.vector(np.int8, 2)), "record(i=int16, q=int8 x 2)"),
                (gr.record(iq=IQ16), "record(iq=record(i=int16, q=int16))"),
                (gr.record(i=np.int32), "record(i=int32)")):
            with self.subTest(other=text):
                messages = connect_warnings(IQ16, other)
                self.assertEqual(len(messages), 1)
                self.assertIn("is record(i=int16, q=int16) (a stream)", messages[0])
                self.assertIn("expects {} (a stream)".format(text), messages[0])
                self.assertIn("both are 4 bytes per item", messages[0])
                self.assertEqual(len(connect_warnings(other, IQ16)), 1)

    def test_different_padding_of_equal_size_warns(self):
        packed = gr.record(a=np.uint8, b=np.uint16, c=np.uint8)
        aligned = gr.record(a=np.uint8, b=np.uint16, align=True)
        self.assertEqual((packed.itemsize, aligned.itemsize), (4, 4))
        messages = connect_warnings(packed, aligned)
        self.assertEqual(len(messages), 1)
        self.assertIn("record(a=uint8, b=uint16, align=True)", messages[0])

    def test_record_and_plain_type_warn(self):
        for other in (np.int32, np.float32, gr.vector(np.int16, 2), gr.vector(np.uint8, 4)):
            with self.subTest(other=other):
                self.assertEqual(len(connect_warnings(IQ16, other)), 1)
                self.assertEqual(len(connect_warnings(other, IQ16)), 1)

    def test_vector_of_records_and_record_warn(self):
        messages = connect_warnings(gr.vector(IQ16, 2), gr.record(a=np.int32, b=np.int32))
        self.assertEqual(len(messages), 1)
        self.assertIn("record(i=int16, q=int16) x 2", messages[0])

    def test_shapes_of_records(self):
        self.assertEqual(len(connect_warnings(gr.matrix(IQ16, 2, 3), gr.matrix(IQ16, 3, 2))), 1)
        self.assertEqual(connect_warnings(gr.matrix(IQ16, 2, 3), gr.vector(IQ16, 6)), [])
        tb = gr.top_block()
        src, snk = source(gr.matrix(IQ16, 2, 3)), sink(gr.matrix(IQ16, 3, 2))
        with recorded_warnings() as caught:
            tb.connect(src, gr.reshape((3, 2)), snk)
        self.assertEqual(caught, [])

    def test_other_size_is_an_error_that_names_the_fields(self):
        tb = gr.top_block()
        src, snk = source(IQ16), sink(gr.record(i=np.int16, q=np.int32))
        with self.assertRaisesRegex(Exception, r"itemsize mismatch.*is record\(i=int16, q=int16\).*expects "
                                               r"record\(i=int16, q=int32\)"):
            tb.connect(src, snk)

    def test_block_that_knows_only_bytes_never_warns(self):
        # What a C++ block is to connect(): a signature of item sizes
        for size in (4, 6):
            tb = gr.top_block()
            src = source(IQ16)
            bytes_in = gr.hier_block2("bytes_in", gr.io_signature(1, 1, size), gr.io_signature(0, 0, 0))
            bytes_out = gr.hier_block2("bytes_out", gr.io_signature(0, 0, 0), gr.io_signature(1, 1, size))
            snk = sink(IQ16)
            with recorded_warnings() as caught:
                if size == 4:
                    tb.connect(src, bytes_in)
                    tb.connect(bytes_out, snk)
                else:
                    with self.assertRaisesRegex(Exception, r"itemsize mismatch.*record\(i=int16, q=int16\)"):
                        tb.connect(src, bytes_in)
            self.assertEqual(caught, [])
            self.assertIsNone(gr.stream_ports(bytes_in)[0][0].dtype)

    def test_typed_hier_block_port(self):
        class hier(gr.hier_block2):
            def __init__(self, item):
                gr.hier_block2.__init__(self, "hier", in_sig=[item], out_sig=[C64])
                self.inner = to_complex()
                self.connect(self, self.inner, self)

        with recorded_warnings() as caught:
            hier(gr.record(a=np.int16, b=np.int16))
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, gr.PortTypeWarning))
        self.assertIn("record(a=int16, b=int16)", str(caught[0].message))


class test_record_functions(gr_unittest.TestCase):
    """Records in the annotations of function blocks."""

    def test_record_input(self):
        @gr.sync_function
        def to_c(x: IQ16) -> C64:
            assert x.dtype == IQ16 and x.ndim == 1
            return (x["i"] + 1j * x["q"]).astype(C64)

        blk = to_c()
        self.assertEqual(blk.inputs[0].dtype, IQ16)
        self.assertEqual(blk.input_names(), ('x',))
        data = iq_items()
        self.assertEqual(gr_unittest.run_block(blk, data).tolist(), (data['i'] + 1j * data['q']).tolist())

    def test_record_output_structured_array(self):
        @gr.sync_function
        def from_c(x: C64) -> IQ16:
            y = np.empty(len(x), dtype=IQ16)
            y["i"], y["q"] = x.real, x.imag
            return y

        out = gr_unittest.run_block(from_c(), (np.arange(4) * (1 + 2j)).astype(C64))
        self.assertEqual(out.dtype, IQ16)
        self.assertEqual(out.tolist(), [(0, 0), (1, 2), (2, 4), (3, 6)])

    def test_explicit_signature(self):
        @gr.sync_function(in_sig=[IQ16], out_sig=[IQ16, np.int32])
        def split(x):
            return x, x["i"].astype(np.int32) + x["q"]

        data = iq_items()
        records, sums = gr_unittest.run_block(split(), data)
        self.assertEqual(records.tolist(), data.tolist())
        self.assertEqual(sums.tolist(), (data['i'].astype(np.int32) + data['q']).tolist())

    def test_fill_the_output_buffer(self):
        @gr.sync_function
        def from_c(x: C64, *, out: IQ16):
            out["i"] = x.real
            out["q"] = x.imag

        out = gr_unittest.run_block(from_c(), (np.arange(4) * (1 + 2j)).astype(C64))
        self.assertEqual(out.tolist(), [(0, 0), (1, 2), (2, 4), (3, 6)])

    def test_same_field_names_of_another_type_are_cast(self):
        wide = gr.record(i=np.int8, q=np.int8)

        @gr.sync_function
        def widen(x: wide) -> IQ16:
            return x

        data = np.array([(1, -2), (3, -4)], dtype=wide)
        out = gr_unittest.run_block(widen(), data)
        self.assertEqual(out.dtype, IQ16)
        self.assertEqual(out.tolist(), [(1, -2), (3, -4)])

    def test_other_field_names_are_refused(self):
        for other, text in ((gr.record(q=np.int16, i=np.int16), "record(q=int16, i=int16)"),
                            (gr.record(a=np.int16, b=np.int16), "record(a=int16, b=int16)")):
            @gr.sync_function
            def wrong(x: C64) -> IQ16:
                return np.zeros(len(x), dtype=other)

            with self.subTest(other=text):
                with self.assertRaises(TypeError) as caught:
                    gr_unittest.run_block(wrong(), np.ones(4, dtype=C64))
                message = str(caught.exception)
                self.assertIn("output port 0: work() returned records with other fields, " + text, message)
                self.assertIn("than those of the port, record(i=int16, q=int16)", message)

    def test_nested_field_names_are_compared(self):
        outer = gr.record(h=gr.record(a=np.uint8, b=np.uint8), v=np.int16)
        other = gr.record(h=gr.record(b=np.uint8, a=np.uint8), v=np.int16)

        @gr.sync_function
        def wrong(x: outer) -> outer:
            return x.astype(other)

        with self.assertRaisesRegex(TypeError, "records with other fields"):
            gr_unittest.run_block(wrong(), np.zeros(4, dtype=outer))

    def test_tuple_of_field_arrays_is_refused(self):
        @gr.sync_function
        def fields(x: C64) -> IQ16:
            return x.real.astype(np.int16), x.imag.astype(np.int16)

        with self.assertRaises(ValueError) as caught:
            gr_unittest.run_block(fields(), np.ones(4, dtype=C64))
        message = str(caught.exception)
        self.assertIn("The port carries records, record(i=int16, q=int16): return a structured array", message)
        self.assertIn("y['i'] = ...", message)

    def test_plain_array_is_refused(self):
        @gr.sync_function
        def plain(x: C64) -> IQ16:
            return x.real.astype(np.int32)

        with self.assertRaises(TypeError) as caught:
            gr_unittest.run_block(plain(), np.ones(4, dtype=C64))
        message = str(caught.exception)
        self.assertIn("returned int32 items, which cannot be stored", message)
        self.assertIn("The port carries records, record(i=int16, q=int16)", message)

    def test_messages_of_other_ports_are_unchanged(self):
        @gr.sync_function
        def plain(x: C64) -> np.int16:
            return x.real

        with self.assertRaises(TypeError) as caught:
            gr_unittest.run_block(plain(), np.ones(4, dtype=C64))
        self.assertTrue(str(caught.exception).endswith(
            "work() returned float32 items, which cannot be stored in a int16 port without losing information; "
            "convert explicitly"), str(caught.exception))

    def test_per_item(self):
        seen = []

        @gr.sync_function(per_item=True)
        def one(x: IQ16) -> IQ16:
            seen.append((type(x), x.dtype))
            y = np.zeros((), dtype=IQ16)
            y["i"], y["q"] = x["q"], x["i"]
            return y

        data = iq_items()
        out = gr_unittest.run_block(one(), data)
        self.assertEqual(out.tolist(), [(q, i) for i, q in data.tolist()])
        self.assertEqual(set(seen), {(np.void, IQ16)})

        @gr.sync_function(per_item=True)
        def same(x: IQ16) -> IQ16:
            return x

        self.assertEqual(gr_unittest.run_block(same(), data).tolist(), data.tolist())

    def test_per_item_tuple_is_refused(self):
        @gr.sync_function(per_item=True)
        def pair(x: C64) -> IQ16:
            return int(x.real), int(x.imag)

        with self.assertRaises(ValueError) as caught:
            gr_unittest.run_block(pair(), np.ones(4, dtype=C64))
        self.assertIn("The port carries records, record(i=int16, q=int16)", str(caught.exception))

    def test_per_item_other_fields_are_refused(self):
        other = gr.record(q=np.int16, i=np.int16)

        @gr.sync_function(per_item=True)
        def wrong(x: C64) -> IQ16:
            return np.zeros((), dtype=other)

        with self.assertRaisesRegex(TypeError, "records with other fields"):
            gr_unittest.run_block(wrong(), np.ones(4, dtype=C64))

    def test_batched(self):
        @gr.sync_function(batched=True)
        def power(x: IQ16) -> np.int32:
            return x["i"].astype(np.int32) ** 2 + x["q"].astype(np.int32) ** 2

        data = iq_items(40)
        with recorded_warnings() as caught:
            out = gr_unittest.run_block(power(), data)
        self.assertEqual(caught, [])
        self.assertEqual(out.tolist(), [int(i) ** 2 + int(q) ** 2 for i, q in data.tolist()])

    def test_window(self):
        @gr.sync_function(window=2)
        def pair_sum(x: IQ16) -> np.int32:
            assert x.shape[1:] == (2,)
            return x["i"].sum(axis=1)

        data = iq_items()
        out = gr_unittest.run_block(pair_sum(), data)
        self.assertEqual(out.tolist(), [1, 3, 5, 7, 9, 11])

    def test_source_and_sink(self):
        @gr.source_function
        def records(n) -> IQ16:
            y = np.zeros(n, dtype=IQ16)
            y["i"] = 7
            return y

        out = gr_unittest.run_block(records(), max_items=5)
        self.assertEqual(out.tolist(), [(7, 0)] * 5)

        got = []

        @gr.sink_function
        def keep(x: IQ16):
            got.extend(x.tolist())

        data = iq_items()
        gr_unittest.run_block(keep(), data)
        self.assertEqual(got, data.tolist())

    def test_record_of_parameter_shape_vector(self):
        @gr.sync_function
        def first(x: gr.vector(IQ16, "n"), *, n=4) -> IQ16:
            return x[:, 0]

        blk = first(n=3)
        self.assertEqual(blk.inputs[0].shape, (3,))
        data = iq_items(6).reshape(2, 3)
        self.assertEqual(gr_unittest.run_block(blk, data).tolist(), data[:, 0].tolist())


if __name__ == '__main__':
    gr_unittest.run(test_record_ports)
