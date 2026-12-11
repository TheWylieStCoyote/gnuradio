#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import copy
import inspect
import pickle
import sys
import typing
import warnings

import numpy

from gnuradio import gr, gr_unittest


def quiet_dtype(spec):
    """numpy.dtype(spec) without numpy's FutureWarning about (type, 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return numpy.dtype(spec)


def ramp(nitems, spec):
    """nitems distinct items of the stream type spec, as work would see them."""
    dtype = quiet_dtype(spec)
    count = nitems * int(numpy.prod(dtype.shape, dtype=int))
    return numpy.arange(1, count + 1).astype(dtype.base).reshape((nitems,) + dtype.shape)


class vec_source(gr.sync_block):
    """Emits the rows of data once, then finishes."""

    def __init__(self, sig, data):
        gr.sync_block.__init__(self, "vec_source", in_sig=None, out_sig=[sig])
        self.data = data
        self.offset = 0
        self.shapes = []

    def work(self, input_items, output_items):
        out = output_items[0]
        self.shapes.append(out.shape)
        n = min(len(out), len(self.data) - self.offset)
        if n == 0:
            return -1
        out[:n] = self.data[self.offset:self.offset + n]
        self.offset += n
        return n


class vec_sink(gr.sync_block):
    """Keeps a copy of everything it receives."""

    def __init__(self, sig):
        gr.sync_block.__init__(self, "vec_sink", in_sig=[sig], out_sig=None)
        self.chunks = []
        self.shapes = []

    def work(self, input_items, output_items):
        self.shapes.append(input_items[0].shape)
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return numpy.concatenate(self.chunks)


class vec_scale(gr.sync_block):
    def __init__(self, in_sig, out_sig, factor):
        gr.sync_block.__init__(self, "vec_scale", in_sig=[in_sig], out_sig=[out_sig])
        self.factor = factor

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.factor
        return len(output_items[0])


class vec_pair_sum(gr.decim_block):
    """Adds every two input vectors into one output vector."""

    def __init__(self, sig):
        gr.decim_block.__init__(self, "vec_pair_sum", in_sig=[sig], out_sig=[sig], decim=2)

    def work(self, input_items, output_items):
        n = len(output_items[0])
        output_items[0][:] = input_items[0][0:2 * n:2] + input_items[0][1:2 * n:2]
        return n


class vec_repeat(gr.interp_block):
    """Emits every input vector twice."""

    def __init__(self, sig):
        gr.interp_block.__init__(self, "vec_repeat", in_sig=[sig], out_sig=[sig], interp=2)

    def work(self, input_items, output_items):
        n = len(output_items[0]) // 2
        output_items[0][:2 * n] = numpy.repeat(input_items[0][:n], 2, axis=0)
        return 2 * n


class vec_copy(gr.basic_block):
    def __init__(self, sig):
        gr.basic_block.__init__(self, "vec_copy", in_sig=[sig], out_sig=[sig])

    def general_work(self, input_items, output_items):
        n = min(len(input_items[0]), len(output_items[0]))
        output_items[0][:n] = input_items[0][:n]
        self.consume(0, n)
        return n


def run_chain(*blocks):
    """Run a finite flowgraph. The caller holds the block references."""
    tb = gr.top_block()
    tb.connect(*blocks)
    tb.run()
    return tb


def item_sizes(blk):
    return (blk.input_signature().sizeof_stream_item(0),
            blk.output_signature().sizeof_stream_item(0))


class test_tuple_signature(gr_unittest.TestCase):
    """The signature forms that existed before gr.vector, pinned."""

    def test_001_scalar_forms_item_size(self):
        for form, size in ((numpy.complex64, 8), (numpy.dtype("float32"), 4), ("int16", 2), (float, 8)):
            blk = vec_scale(form, form, 1)
            self.assertEqual(blk.input_signature().sizeof_stream_item(0), size, form)
            self.assertEqual(blk.output_signature().sizeof_stream_item(0), size, form)

    def test_002_tuple_item_size(self):
        blk = vec_scale((numpy.complex64, 16), (numpy.float32, 16), 1)
        self.assertEqual(blk.input_signature().sizeof_stream_item(0), 128)
        self.assertEqual(blk.output_signature().sizeof_stream_item(0), 64)
        self.assertEqual(blk.in_sig().port_types(1), (numpy.dtype((numpy.complex64, 16)),))
        self.assertEqual(blk.out_sig().port_types(1)[0].shape, (16,))
        self.assertEqual(blk.out_sig().port_types(1)[0].base, numpy.dtype("float32"))

    def test_003_tuple_work_shape_and_data(self):
        sig = (numpy.float32, 4)
        data = ramp(10, sig)
        src, snk = vec_source(sig, data), vec_sink(sig)
        tb = run_chain(src, snk)
        self.assertEqual(data.shape, (10, 4))
        self.assertTrue(all(len(s) == 2 and s[1] == 4 for s in src.shapes + snk.shapes))
        self.assertEqual(snk.data().dtype, numpy.float32)
        numpy.testing.assert_array_equal(snk.data(), data)
        del tb

    def test_004_tuple_length_one(self):
        # numpy decides what (type, 1) means: the scalar type (with a
        # FutureWarning) up to now. The gateway follows numpy.
        sig = (numpy.float32, 1)
        trailing = quiet_dtype(sig).shape
        data = ramp(6, sig)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            src, snk = vec_source(sig, data), vec_sink(sig)
        tb = run_chain(src, snk)
        self.assertEqual(snk.input_signature().sizeof_stream_item(0), 4)
        self.assertTrue(all(s[1:] == trailing for s in snk.shapes))
        numpy.testing.assert_array_equal(snk.data(), data)
        del tb

    def test_005_tuple_shape_is_multidimensional(self):
        sig = (numpy.float32, (2, 3))
        data = ramp(5, sig)
        src, snk = vec_source(sig, data), vec_sink(sig)
        tb = run_chain(src, snk)
        self.assertEqual(snk.input_signature().sizeof_stream_item(0), 24)
        self.assertTrue(all(s[1:] == (2, 3) for s in snk.shapes))
        numpy.testing.assert_array_equal(snk.data(), data)
        del tb

    def test_006_one_tuple_shape_keeps_axis(self):
        sig = (numpy.float32, (1,))
        data = ramp(5, sig)
        src, snk = vec_source(sig, data), vec_sink(sig)
        tb = run_chain(src, snk)
        self.assertEqual(snk.input_signature().sizeof_stream_item(0), 4)
        self.assertTrue(all(s[1:] == (1,) for s in snk.shapes))
        numpy.testing.assert_array_equal(snk.data(), data)
        del tb

    def test_007_string_subarray_and_empty(self):
        blk = vec_scale("4f4", (numpy.dtype("c8"), 4), 1)
        self.assertEqual(item_sizes(blk), (16, 32))
        for nothing in (None, [], ()):
            src = vec_source(numpy.float32, ramp(1, numpy.float32))
            gr.sync_block.__init__(src, "nothing", in_sig=nothing, out_sig=nothing)
            self.assertEqual(tuple(src.in_sig()), ())
            self.assertEqual(tuple(src.out_sig()), ())

    def test_008_existing_names(self):
        for name in ("basic_block", "sync_block", "decim_block", "interp_block", "py_io_signature"):
            self.assertIs(getattr(gr, name), getattr(gr.gateway, name))


class test_vector_type(gr_unittest.TestCase):

    def test_001_is_the_tuple(self):
        v = gr.vector(numpy.complex64, 1024)
        self.assertIsInstance(v, tuple)
        self.assertEqual(v, (numpy.complex64, 1024))
        self.assertEqual((numpy.complex64, 1024), v)
        self.assertEqual(hash(v), hash((numpy.complex64, 1024)))
        self.assertEqual(tuple(v), (numpy.complex64, 1024))
        self.assertIs(v[0], numpy.complex64)
        self.assertEqual({v: "a"}[(numpy.complex64, 1024)], "a")
        self.assertNotEqual(v, (numpy.complex64, 512))
        self.assertNotEqual(v, gr.vector(numpy.float32, 1024))
        scalar_type, length = v
        self.assertEqual((scalar_type, length), (numpy.complex64, 1024))
        self.assertEqual(gr.vector(*v), v)
        self.assertIs(type(gr.vector(*v)), gr.vector)

    def test_002_numpy_dtype_identical(self):
        for spec in ((numpy.complex64, 1024), (numpy.float32, 2), (numpy.uint8, (4, 8)), (numpy.int16, (1,))):
            got = numpy.dtype(gr.vector(*spec))
            want = numpy.dtype(spec)
            self.assertEqual(got, want)
            self.assertEqual(hash(got), hash(want))
            self.assertEqual((got.base, got.shape, got.itemsize), (want.base, want.shape, want.itemsize))

    def test_003_attributes(self):
        v = gr.vector(numpy.complex64, 1024)
        self.assertEqual(v.dtype, numpy.dtype("complex64"))
        self.assertIsInstance(v.dtype, numpy.dtype)
        self.assertEqual(v.vlen, 1024)
        self.assertIs(type(v.vlen), int)
        self.assertEqual(v.itemsize, 8192)
        self.assertIs(type(v.itemsize), int)
        self.assertEqual(v.shape, (1024,))

    def test_004_repr_and_str(self):
        v = gr.vector(numpy.complex64, 1024)
        self.assertEqual(repr(v), "gr.vector(complex64, 1024)")
        self.assertEqual(str(v), "gr.vector(complex64, 1024)")
        self.assertEqual("{}".format(v), "gr.vector(complex64, 1024)")
        self.assertEqual(repr(gr.vector(numpy.float32, (4, 8))), "gr.vector(float32, (4, 8))")
        self.assertEqual(repr(gr.vector(">f4", 2)), "gr.vector(dtype('>f4'), 2)")

    def test_005_immutable(self):
        v = gr.vector(numpy.float32, 8)
        for name in ("dtype", "vlen", "itemsize", "shape"):
            with self.assertRaises(AttributeError):
                setattr(v, name, 1)
        with self.assertRaises(AttributeError):
            v.anything = 1
        with self.assertRaises(TypeError):
            v[1] = 16
        self.assertFalse(hasattr(v, "__dict__"))

    def test_006_pickle_and_copy(self):
        for v in (gr.vector(numpy.complex64, 1024), gr.vector(numpy.float32, (4, 8)), gr.vector(">i2", 3)):
            for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
                w = pickle.loads(pickle.dumps(v, protocol))
                self.assertIs(type(w), gr.vector)
                self.assertEqual(w, v)
                self.assertEqual(w.itemsize, v.itemsize)
            for w in (copy.copy(v), copy.deepcopy(v)):
                self.assertIs(type(w), gr.vector)
                self.assertEqual(w, v)

    def test_007_element_type_is_normalised(self):
        for spelling in (numpy.complex64, "complex64", "c8", numpy.dtype("c8"), numpy.dtype("complex64")):
            v = gr.vector(spelling, 4)
            self.assertIs(v[0], numpy.complex64, spelling)
            self.assertEqual(v, (numpy.complex64, 4))
            self.assertEqual(hash(v), hash((numpy.complex64, 4)))
            self.assertEqual(numpy.dtype(v), numpy.dtype((spelling, 4)))
        self.assertIs(gr.vector(float, 4)[0], numpy.float64)
        self.assertIs(gr.vector(complex, 4)[0], numpy.complex128)
        self.assertEqual(gr.vector("float32", 4), gr.vector(numpy.float32, 4))

    def test_008_element_type_without_scalar_class(self):
        # Types a numpy scalar class cannot stand for are kept as dtypes.
        swapped = numpy.dtype("float32").newbyteorder()
        record = numpy.dtype([("re", numpy.int16), ("im", numpy.int16)])
        for element in (swapped, record, numpy.dtype("S5")):
            v = gr.vector(element, 3)
            self.assertIs(v[0], element)
            self.assertEqual(v.dtype, element)
            self.assertEqual(v.itemsize, 3 * element.itemsize)
            self.assertEqual(numpy.dtype(v), numpy.dtype((element, 3)))
            self.assertEqual(v, (element, 3))

    def test_009_bad_element_types(self):
        for bad in (None, 1024, "not_a_type", object(), [numpy.float32]):
            with self.assertRaisesRegex(TypeError, "gr.vector", msg=repr(bad)):
                gr.vector(bad, 4)
        # no fixed size
        for bad in (str, bytes, "S", "U", numpy.void):
            with self.assertRaisesRegex(ValueError, "fixed item size", msg=repr(bad)):
                gr.vector(bad, 4)
        # Python objects cannot travel in a stream
        for bad in (object, "O", numpy.dtype([("a", "O")])):
            with self.assertRaisesRegex(TypeError, "object", msg=repr(bad)):
                gr.vector(bad, 4)

    def test_010_nested_is_rejected(self):
        inner = gr.vector(numpy.float32, 4)
        for bad in (inner, (numpy.float32, 4), "4f4", numpy.dtype((numpy.float32, 4))):
            with self.assertRaisesRegex(TypeError, "scalar", msg=repr(bad)):
                gr.vector(bad, 2)

    def test_011_bad_lengths(self):
        for bad in (True, False, numpy.bool_(True), 2.0, numpy.float32(2), "4", None, [4], (4, 2.0), (4, True)):
            with self.assertRaisesRegex(TypeError, "gr.vector", msg=repr(bad)):
                gr.vector(numpy.float32, bad)
        for bad in (0, -1, numpy.int32(0), (4, 0), (-2, 4), ()):
            with self.assertRaisesRegex(ValueError, "gr.vector", msg=repr(bad)):
                gr.vector(numpy.float32, bad)
        with self.assertRaises(TypeError):
            gr.vector(numpy.float32)
        with self.assertRaises(TypeError):
            gr.vector(numpy.float32, 4, 8)

    def test_012_integer_like_lengths(self):
        class index_like(object):
            def __index__(self):
                return 16

        for length in (numpy.int64(16), numpy.uint8(16), index_like()):
            v = gr.vector(numpy.float32, length)
            self.assertIs(type(v[1]), int)
            self.assertEqual(v, (numpy.float32, 16))
            self.assertEqual(v.vlen, 16)
        self.assertEqual(gr.vector(dtype=numpy.float32, length=16), (numpy.float32, 16))

    def test_013_length_one(self):
        # Allowed, and exactly the tuple (type, 1): numpy decides whether
        # that keeps an axis of length 1, and gr.vector reports what numpy does.
        v = gr.vector(numpy.float32, 1)
        self.assertEqual(v, (numpy.float32, 1))
        self.assertEqual(v.vlen, 1)
        self.assertEqual(v.itemsize, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(v.shape, quiet_dtype((numpy.float32, 1)).shape)
            self.assertEqual(v.dtype, numpy.dtype("float32"))
        self.assertEqual(quiet_dtype(v), quiet_dtype((numpy.float32, 1)))
        # The explicit shape always keeps the axis.
        w = gr.vector(numpy.float32, (1,))
        self.assertEqual((w.shape, w.vlen, w.itemsize), ((1,), 1, 4))
        self.assertEqual(numpy.dtype(w).shape, (1,))

    def test_014_multidimensional(self):
        v = gr.vector(numpy.float32, (4, 8))
        self.assertEqual(v, (numpy.float32, (4, 8)))
        self.assertEqual(hash(v), hash((numpy.float32, (4, 8))))
        self.assertEqual((v.shape, v.vlen, v.itemsize), ((4, 8), 32, 128))
        self.assertEqual(numpy.dtype(v), numpy.dtype((numpy.float32, (4, 8))))
        self.assertEqual(gr.vector(numpy.float32, (numpy.int64(4), 8)), v)
        self.assertEqual(gr.vector(*v), v)
        self.assertEqual(gr.vector(numpy.float32, (4,)).shape, (4,))
        self.assertNotEqual(gr.vector(numpy.float32, (4,)), gr.vector(numpy.float32, 4))
        self.assertEqual(numpy.dtype(gr.vector(numpy.float32, (4,))), numpy.dtype(gr.vector(numpy.float32, 4)))

    def test_015_annotation(self):
        def work(self, x: gr.vector(numpy.complex64, 1024)) -> gr.vector(numpy.float32, 1024):
            pass

        ns = {"gr": gr, "numpy": numpy}
        exec("from __future__ import annotations\n"
             "def lazy(self, x: gr.vector(numpy.complex64, 1024)) -> gr.vector(numpy.float32, 1024):\n"
             "    pass\n", ns)
        lazy = ns["lazy"]
        want_x, want_return = (numpy.complex64, 1024), (numpy.float32, 1024)

        sig = inspect.signature(work)
        self.assertEqual(sig.parameters["x"].annotation, want_x)
        self.assertIsInstance(sig.return_annotation, gr.vector)
        self.assertIn("gr.vector(complex64, 1024)", str(sig))
        self.assertEqual(lazy.__annotations__["x"], "gr.vector(numpy.complex64, 1024)")
        self.assertEqual(eval(lazy.__annotations__["return"], ns), want_return)
        if sys.version_info >= (3, 10):
            evaluated = inspect.signature(lazy, eval_str=True)
            self.assertIsInstance(evaluated.parameters["x"].annotation, gr.vector)
            self.assertEqual(evaluated.return_annotation, want_return)
        # Before Python 3.11, typing refuses a string annotation that
        # evaluates to anything that is not callable.
        for func in (work, lazy) if sys.version_info >= (3, 11) else (work,):
            hints = typing.get_type_hints(func, ns)
            self.assertEqual(hints, {"x": want_x, "return": want_return})
            self.assertIsInstance(hints["x"], gr.vector)

    def test_016_exported_from_gr(self):
        self.assertIs(gr.vector, gr.gateway.vector)
        self.assertIn("vector", dir(gr))
        self.assertTrue(inspect.isclass(gr.vector))
        self.assertTrue(issubclass(gr.vector, tuple))
        self.assertIn("gr.vector(complex64, 1024)", gr.vector.__doc__)


class test_vector_blocks(gr_unittest.TestCase):

    def test_001_same_io_signature_as_tuple(self):
        named = vec_scale(gr.vector(numpy.complex64, 16), gr.vector(numpy.float32, 16), 1)
        plain = vec_scale((numpy.complex64, 16), (numpy.float32, 16), 1)
        self.assertEqual(item_sizes(named), (128, 64))
        self.assertEqual(item_sizes(named), item_sizes(plain))
        self.assertEqual(named.in_sig().port_types(1), plain.in_sig().port_types(1))
        self.assertEqual(named.out_sig().port_types(1), plain.out_sig().port_types(1))
        self.assertEqual(hash(named.in_sig()), hash(plain.in_sig()))
        # What GRC's embedded Python block reads from a port type.
        for a, b in zip(list(named.in_sig()) + list(named.out_sig()), list(plain.in_sig()) + list(plain.out_sig())):
            self.assertEqual((a.base.name, a.shape[0]), (b.base.name, b.shape[0]))

    def test_002_py_io_signature(self):
        v = gr.vector(numpy.int16, 8)
        named = gr.py_io_signature(1, -1, [numpy.float32, v])
        plain = gr.py_io_signature(1, -1, [numpy.float32, (numpy.int16, 8)])
        self.assertEqual(named.port_types(3), plain.port_types(3))
        self.assertEqual(named.port_types(3)[2].itemsize, v.itemsize)
        sizes = named.gr_io_signature()
        self.assertEqual((sizes.sizeof_stream_item(0), sizes.sizeof_stream_item(1)), (4, 16))
        self.assertEqual(hash(named), hash(plain))
        blk = vec_source(numpy.float32, ramp(1, numpy.float32))
        gr.sync_block.__init__(blk, "sig", in_sig=named, out_sig=gr.py_io_signature(1, 1, [v]))
        self.assertEqual(blk.output_signature().sizeof_stream_item(0), 16)

    def test_003_flowgraph(self):
        n = 8
        cplx, real = gr.vector(numpy.complex64, n), gr.vector(numpy.float32, n)
        data = ramp(25, cplx) * (1 + 0.5j)

        class magnitude(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "magnitude", in_sig=[cplx], out_sig=[real])
                self.shapes = []

            def work(self, input_items, output_items):
                self.shapes.append((input_items[0].shape, output_items[0].shape))
                output_items[0][:] = numpy.abs(input_items[0])
                return len(output_items[0])

        src, blk, snk = vec_source(cplx, data), magnitude(), vec_sink(real)
        tb = run_chain(src, blk, snk)
        self.assertEqual(snk.data().shape, (25, n))
        self.assertEqual(snk.data().dtype, numpy.float32)
        numpy.testing.assert_array_equal(snk.data(), numpy.abs(data))
        self.assertTrue(blk.shapes)
        for in_shape, out_shape in blk.shapes:
            self.assertEqual((len(in_shape), in_shape[1], len(out_shape), out_shape[1]), (2, n, 2, n))
        self.assertTrue(all(s[1:] == (n,) for s in src.shapes + snk.shapes))
        del tb

    def test_004_mixed_spellings_connect(self):
        data = ramp(12, (numpy.float32, 4))
        src = vec_source(gr.vector(numpy.float32, 4), data)
        mid = vec_scale((numpy.float32, 4), gr.vector("float32", 4), 3)
        snk = vec_sink("4f4")
        tb = run_chain(src, mid, snk)
        numpy.testing.assert_array_equal(snk.data(), 3 * data)
        del tb

    def test_005_size_mismatch_still_refused(self):
        src = vec_source(gr.vector(numpy.float32, 4), ramp(1, (numpy.float32, 4)))
        snk = vec_sink(gr.vector(numpy.float32, 8))
        tb = gr.top_block()
        with self.assertRaises(Exception):
            tb.connect(src, snk)
        del tb

    def test_006_decim_block(self):
        sig = gr.vector(numpy.float32, 4)
        data = ramp(20, sig)
        src, blk, snk = vec_source(sig, data), vec_pair_sum(sig), vec_sink(sig)
        tb = run_chain(src, blk, snk)
        self.assertEqual(item_sizes(blk), (16, 16))
        numpy.testing.assert_array_equal(snk.data(), data[0::2] + data[1::2])
        del tb

    def test_007_interp_block(self):
        sig = gr.vector(numpy.int16, 3)
        data = ramp(10, sig)
        src, blk, snk = vec_source(sig, data), vec_repeat(sig), vec_sink(sig)
        tb = run_chain(src, blk, snk)
        self.assertEqual(item_sizes(blk), (6, 6))
        numpy.testing.assert_array_equal(snk.data(), numpy.repeat(data, 2, axis=0))
        del tb

    def test_008_basic_block(self):
        sig = gr.vector(numpy.complex64, 5)
        data = ramp(15, sig)
        src, blk, snk = vec_source(sig, data), vec_copy(sig), vec_sink(sig)
        tb = run_chain(src, blk, snk)
        self.assertEqual(item_sizes(blk), (40, 40))
        numpy.testing.assert_array_equal(snk.data(), data)
        del tb

    def test_009_multidimensional_and_length_one_ports(self):
        for sig in (gr.vector(numpy.float32, (2, 3)), gr.vector(numpy.float32, (1,)), gr.vector(numpy.float32, 1)):
            data = ramp(7, sig)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                src, snk = vec_source(sig, data), vec_sink(sig)
            tb = run_chain(src, snk)
            self.assertEqual(snk.input_signature().sizeof_stream_item(0), sig.itemsize)
            self.assertTrue(all(s[1:] == sig.shape for s in snk.shapes), sig)
            numpy.testing.assert_array_equal(snk.data(), data)
            del tb


if __name__ == '__main__':
    gr_unittest.run(test_tuple_signature)
