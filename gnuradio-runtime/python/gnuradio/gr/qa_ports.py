#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import collections
import faulthandler
import inspect
import sys
import typing
import warnings

import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr import gateway

F32 = np.float32
C64 = np.complex64
VEC4 = (np.float32, 4)


########################################################################
# Classic blocks around the blocks under test
########################################################################
class vec_source(gr.sync_block):
    """Finite source: emits data once, then ends the flowgraph."""

    def __init__(self, data, dtype):
        gr.sync_block.__init__(self, "vec_source", None, [dtype])
        self.data = data
        self.pos = 0

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.pos)
        if n == 0:
            return -1
        out[:n] = self.data[self.pos:self.pos + n]
        self.pos += n
        return n


class vec_sink(gr.sync_block):
    def __init__(self, dtype):
        gr.sync_block.__init__(self, "vec_sink", [dtype], None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks)


def run_block(blk, inputs, out_types):
    """
    Run blk between classic sources (one per (data, dtype) in inputs) and
    classic sinks (one per entry of out_types); return what the sinks got.
    """
    tb = gr.top_block()
    # Every block is kept in a variable until the flowgraph has run.
    sources = [vec_source(data, dtype) for data, dtype in inputs]
    sinks = [vec_sink(dtype) for dtype in out_types]
    for port, src in enumerate(sources):
        tb.connect((src, 0), (blk, port))
    for port, snk in enumerate(sinks):
        tb.connect((blk, port), (snk, 0))
    tb.run()
    del tb
    return [snk.data() for snk in sinks]


def ramp(n, dtype=F32):
    return np.arange(n).astype(dtype)


########################################################################
# Blocks under test, each with a classic twin
########################################################################
class scaled_power(gr.sync_block):
    def __init__(self, gain=1.0):
        gr.sync_block.__init__(self, "scaled_power")
        self.gain = gain

    @gr.ports
    def work(self, iq: np.complex64, ref: np.float32) -> np.float32:
        """power of iq, scaled"""
        return self.gain * np.abs(iq) ** 2 * ref


class scaled_power_classic(gr.sync_block):
    def __init__(self, gain=1.0):
        gr.sync_block.__init__(self, "scaled_power", in_sig=[np.complex64, np.float32], out_sig=[np.float32])
        self.gain = gain

    def work(self, input_items, output_items):
        output_items[0][:] = self.gain * np.abs(input_items[0]) ** 2 * input_items[1]
        return len(output_items[0])


class double(gr.sync_block):
    def __init__(self, *args, **kwargs):
        gr.sync_block.__init__(self, "double", *args, **kwargs)

    @gr.ports
    def work(self, x: F32) -> F32:
        return 2 * x


class double_classic(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "double", [F32], [F32])

    def work(self, input_items, output_items):
        output_items[0][:] = 2 * input_items[0]
        return len(output_items[0])


class returns(gr.sync_block):
    """float32 in, float32 out; work returns whatever fn makes of the input."""

    def __init__(self, fn):
        gr.sync_block.__init__(self, "returns")
        self.fn = fn

    @gr.ports
    def work(self, x: F32) -> F32:
        return self.fn(x)


class split(gr.sync_block):
    def __init__(self, fn=None):
        gr.sync_block.__init__(self, "split")
        self.fn = fn or (lambda z: (z.real, z.imag))

    @gr.ports
    def work(self, z: C64) -> typing.Tuple[F32, F32]:
        return self.fn(z)


class split_classic(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "split", [C64], [F32, F32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0].real
        output_items[1][:] = input_items[0].imag
        return len(output_items[0])


class flip(gr.sync_block):
    def __init__(self, fn=None):
        gr.sync_block.__init__(self, "flip")
        self.fn = fn or (lambda v: v[:, ::-1])

    @gr.ports
    def work(self, v: (np.float32, 4)) -> (np.float32, 4):
        return self.fn(v)


class flip_classic(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "flip", [VEC4], [VEC4])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0][:, ::-1]
        return len(output_items[0])


class counter(gr.sync_block):
    """Source of 0, 1, ..., total - 1."""

    def __init__(self, total, done=gr.WORK_DONE):
        gr.sync_block.__init__(self, "counter")
        self.total = total
        self.pos = 0
        self.done = done
        self.wanted = []

    @gr.ports
    def work(self, n: int) -> F32:
        self.wanted.append(n)
        if self.pos == self.total:
            return self.done
        n = min(n, self.total - self.pos)
        self.pos += n
        return np.arange(self.pos - n, self.pos)


class collector(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "collector")
        self.chunks = []

    @gr.ports
    def work(self, x: F32) -> None:
        self.chunks.append(x.copy())


class sum4(gr.decim_block):
    def __init__(self, fn=None):
        gr.decim_block.__init__(self, "sum4", decim=4)
        self.fn = fn or (lambda x: x.reshape(-1, 4).sum(axis=1))

    @gr.ports
    def work(self, x: F32) -> F32:
        return self.fn(x)


class sum4_classic(gr.decim_block):
    def __init__(self):
        gr.decim_block.__init__(self, "sum4", [F32], [F32], 4)

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0].reshape(-1, 4).sum(axis=1)
        return len(output_items[0])


class repeat3(gr.interp_block):
    def __init__(self, fn=None):
        gr.interp_block.__init__(self, "repeat3", interp=3)
        self.fn = fn or (lambda x: np.repeat(x, 3))

    @gr.ports
    def work(self, x: F32) -> F32:
        return self.fn(x)


class repeat3_classic(gr.interp_block):
    def __init__(self):
        gr.interp_block.__init__(self, "repeat3", [F32], [F32], 3)

    def work(self, input_items, output_items):
        n = len(output_items[0]) // 3
        output_items[0][:] = np.repeat(input_items[0][:n], 3)
        return len(output_items[0])


class running_sum(gr.sync_block):
    """State and ordinary methods next to a decorated work."""

    def __init__(self):
        gr.sync_block.__init__(self, "running_sum")
        self.total = 0.0
        self.calls = 0

    def reset(self):
        self.total = 0.0

    def add(self, x):
        out = self.total + np.cumsum(x, dtype=np.float64)
        self.total = out[-1]
        return out

    @gr.ports
    def work(self, x: F32) -> F32:
        self.calls += 1
        return self.add(x)


class to_complex(double):
    @gr.ports
    def work(self, x: F32) -> C64:
        return x + 1j


class classic_child(double):
    def work(self, input_items, output_items):
        output_items[0][:] = 3 * input_items[0]
        return len(output_items[0])


class quoted(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "quoted")

    @gr.ports
    def work(self, a: "np.int16", v: "(np.float32, 4)") -> "typing.Tuple[np.int16, np.int8]":
        return a, a


class late(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "late")

    @gr.ports
    def work(self, x: "late_type") -> "late_type":
        return x


class test_ports(gr_unittest.TestCase):

    def setUp(self):
        # A flowgraph that does not end would hang the test run.
        faulthandler.dump_traceback_later(60, exit=True)

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()

    def assertRaisesWith(self, exc, *fragments):
        """assertRaises that also wants every fragment in the message."""
        outer = self

        class context(object):
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, tb):
                if exc_type is None:
                    outer.fail("{} not raised".format(exc.__name__))
                if exc_type is not exc:
                    return False
                for fragment in fragments:
                    outer.assertIn(fragment, str(exc_value))
                return True
        return context()

    # ------------------------------------------------------------------
    # What the decorator reads from the signature
    # ------------------------------------------------------------------
    def test_001_names_and_types_recorded(self):
        info = scaled_power.work.__gr_ports__
        self.assertEqual(info.in_names, ('iq', 'ref'))
        self.assertEqual(info.in_types, (np.dtype(np.complex64), np.dtype(np.float32)))
        self.assertEqual(info.out_types, (np.dtype(np.float32),))
        self.assertIsNone(info.size_param)
        self.assertIn('iq: complex64', repr(info))
        with self.assertRaises(AttributeError):
            info.in_names = ()

    def test_002_wraps_metadata(self):
        work = scaled_power.work
        self.assertEqual(work.__name__, 'work')
        self.assertEqual(work.__qualname__, 'scaled_power.work')
        self.assertEqual(work.__doc__, "power of iq, scaled")
        self.assertEqual(list(inspect.signature(work.__wrapped__).parameters), ['self', 'iq', 'ref'])
        self.assertEqual(work.__module__, __name__)

    def test_003_vector_annotations(self):
        info = flip.work.__gr_ports__
        self.assertEqual(info.in_types, (np.dtype((np.float32, 4)),))
        self.assertEqual(info.out_types, (np.dtype((np.float32, 4)),))

        vector = collections.namedtuple('vector', 'type length')

        class blk(gr.sync_block):
            @gr.ports
            def work(self, v: vector(np.complex64, 8)) -> vector(np.complex64, 8):
                return v
        self.assertEqual(blk.work.__gr_ports__.in_types, (np.dtype((np.complex64, 8)),))
        self.assertEqual(blk.work.__gr_ports__.out_types, (np.dtype((np.complex64, 8)),))

    def test_004_typing_tuple_is_several_outputs(self):
        self.assertEqual(split.work.__gr_ports__.out_types, (np.dtype(F32), np.dtype(F32)))

        class one(gr.sync_block):
            @gr.ports
            def work(self, x: F32) -> typing.Tuple[np.int8]:
                return (x,)
        self.assertEqual(one.work.__gr_ports__.out_types, (np.dtype(np.int8),))

    @gr_unittest.skipIf(sys.version_info < (3, 9), "tuple[A, B] needs Python 3.9")
    def test_005_builtin_tuple_is_several_outputs(self):
        class blk(gr.sync_block):
            @gr.ports
            def work(self, x: F32) -> tuple[np.int16, (np.float32, 4), C64]:
                return None
        self.assertEqual(blk.work.__gr_ports__.out_types,
                         (np.dtype(np.int16), np.dtype((np.float32, 4)), np.dtype(C64)))

    def test_006_sink_annotations(self):
        class explicit(gr.sync_block):
            @gr.ports
            def work(self, x: F32) -> None:
                pass

        class implicit(gr.sync_block):
            @gr.ports
            def work(self, x: F32):
                pass
        self.assertEqual(explicit.work.__gr_ports__.out_types, ())
        self.assertEqual(implicit.work.__gr_ports__.out_types, ())
        self.assertEqual(implicit.work.__gr_ports__.in_names, ('x',))

    def test_007_source_size_parameter(self):
        info = counter.work.__gr_ports__
        self.assertEqual(info.size_param, 'n')
        self.assertEqual(info.in_names, ())
        self.assertEqual(info.out_types, (np.dtype(F32),))

        class unsized(gr.sync_block):
            @gr.ports
            def work(self) -> F32:
                return [1.0]
        self.assertIsNone(unsized.work.__gr_ports__.size_param)
        self.assertEqual(unsized.work.__gr_ports__.in_names, ())

    def test_008_string_annotations(self):
        info = quoted.work.__gr_ports__
        self.assertEqual(info.in_names, ('a', 'v'))
        self.assertEqual(info.in_types, (np.dtype(np.int16), np.dtype((np.float32, 4))))
        self.assertEqual(info.out_types, (np.dtype(np.int16), np.dtype(np.int8)))
        # The code path of Python < 3.10 gives the same on every version.
        sig = gateway._eval_str_signature(quoted.work.__wrapped__)
        self.assertIs(sig.parameters['a'].annotation, np.int16)
        self.assertEqual(sig.parameters['v'].annotation, (np.float32, 4))
        self.assertEqual(sig.return_annotation, typing.Tuple[np.int16, np.int8])

    def test_009_future_annotations(self):
        source = "\n".join([
            "from __future__ import annotations",
            "import numpy as np",
            "from gnuradio import gr",
            "class blk(gr.sync_block):",
            "    def __init__(self):",
            "        gr.sync_block.__init__(self, 'future')",
            "    @gr.ports",
            "    def work(self, a: np.complex64, n: (np.uint8, 16)) -> np.float32:",
            "        return a.real",
        ])
        namespace = {'__name__': 'qa_ports_future'}
        exec(compile(source, 'qa_ports_future', 'exec'), namespace)
        info = namespace['blk'].work.__gr_ports__
        self.assertEqual(info.in_types, (np.dtype(C64), np.dtype((np.uint8, 16))))
        self.assertEqual(info.out_types, (np.dtype(F32),))

    def test_010_string_annotation_resolved_late(self):
        # late_type does not exist when the class is defined.
        self.assertIn('not evaluated yet', repr(late.work.__gr_ports__))
        with self.assertRaisesWith(TypeError, 'late.work', 'late_type'):
            late()
        globals()['late_type'] = np.int32
        try:
            blk = late()
            self.assertEqual(tuple(blk.in_sig()), (np.dtype(np.int32),))
            self.assertEqual(late.work.__gr_ports__.out_types, (np.dtype(np.int32),))
            out = np.zeros(3, np.int32)
            self.assertEqual(blk.work([np.arange(3, dtype=np.int32)], [out]), 3)
            self.assertEqual(out.tolist(), [0, 1, 2])
        finally:
            del globals()['late_type']

    # ------------------------------------------------------------------
    # What the decorator rejects, when the class is defined
    # ------------------------------------------------------------------
    def test_020_missing_annotation(self):
        with self.assertRaisesWith(TypeError, 'blk.work', "parameter 'b'", 'annotation'):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, a: F32, b) -> F32:
                    return a

    def test_021_not_an_item_type(self):
        for bad in (str, object, None, [F32, F32], typing.Tuple[F32, F32], (F32, 4, 4)):
            with self.assertRaisesWith(TypeError, 'blk.work', "parameter 'a'"):
                class blk(gr.sync_block):
                    @gr.ports
                    def work(self, a: bad) -> F32:
                        return a
        with self.assertRaisesWith(TypeError, 'blk.work', "return annotation"):
            class blk(gr.sync_block):  # noqa: F811
                @gr.ports
                def work(self, a: F32) -> bytes:
                    return a

        # A string is an expression to evaluate, not a numpy type name; it
        # is looked up again when the block is made.
        class named(gr.sync_block):
            @gr.ports
            def work(self, a: "float32") -> F32:
                return a
        with self.assertRaisesWith(TypeError, 'named.work', 'float32'):
            named("named")

    def test_022_tuple_of_two_types(self):
        with self.assertRaisesWith(TypeError, 'blk.work', 'return annotation', 'tuple[A, B]'):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, a: F32) -> (F32, F32):
                    return a, a
        with self.assertRaisesWith(TypeError, 'return annotation', 'tuple[A, B]'):
            class blk(gr.sync_block):  # noqa: F811
                @gr.ports
                def work(self, a: F32) -> typing.Tuple[F32, ...]:
                    return a, a

    def test_023_star_parameters(self):
        with self.assertRaisesWith(TypeError, 'blk.work', "'*inputs'"):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, *inputs: F32) -> F32:
                    return inputs[0]
        with self.assertRaisesWith(TypeError, 'blk.work', "'**inputs'"):
            class blk(gr.sync_block):  # noqa: F811
                @gr.ports
                def work(self, **inputs: F32) -> F32:
                    return inputs['a']

    def test_024_keyword_only_parameter_reserved(self):
        with self.assertRaisesWith(TypeError, 'blk.work', "'out'", 'not supported yet'):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, a: F32, *, out: F32):
                    out[:] = a

    def test_025_default_value(self):
        with self.assertRaisesWith(TypeError, 'blk.work', "'b'", 'default'):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, a: F32, b: F32 = None) -> F32:
                    return a

    def test_026_int_parameters(self):
        with self.assertRaisesWith(TypeError, 'blk.work', "'n'", "'m'"):
            class blk(gr.sync_block):
                @gr.ports
                def work(self, n: int, m: int) -> F32:
                    return np.zeros(n)
        with self.assertRaisesWith(TypeError, 'blk.work', "'n'", 'source'):
            class blk(gr.sync_block):  # noqa: F811
                @gr.ports
                def work(self, a: F32, n: int) -> F32:
                    return a
        with self.assertRaisesWith(TypeError, 'blk.work', "'n'", 'no output port'):
            class blk(gr.sync_block):  # noqa: F811
                @gr.ports
                def work(self, n: int):
                    pass

    def test_027_no_ports_no_self(self):
        with self.assertRaisesWith(TypeError, 'blk.work', 'neither'):
            class blk(gr.sync_block):
                @gr.ports
                def work(self) -> None:
                    pass
        with self.assertRaisesWith(TypeError, 'self'):
            @gr.ports
            def work() -> F32:
                pass
        with self.assertRaisesWith(TypeError, 'work method'):
            gr.ports(np.float32)

    def test_028_decorator_arguments_reserved(self):
        with self.assertRaisesWith(TypeError, 'per_item', 'not supported yet'):
            class blk(gr.sync_block):
                @gr.ports(per_item=True)
                def work(self, a: F32) -> F32:
                    return a
        with self.assertRaisesWith(TypeError, 'not supported yet'):
            gr.ports(lambda self: None, 1)

        class blk(gr.sync_block):  # noqa: F811
            @gr.ports()
            def work(self, a: F32) -> F32:
                return a
        self.assertEqual(blk.work.__gr_ports__.in_names, ('a',))

    def test_029_general_work_and_basic_block(self):
        with self.assertRaisesWith(TypeError, 'blk.general_work', 'not supported yet'):
            class blk(gr.basic_block):
                @gr.ports
                def general_work(self, a: F32) -> F32:
                    return a
        with self.assertRaisesWith(TypeError, 'blk', 'basic_block'):
            class blk(gr.basic_block):  # noqa: F811
                @gr.ports
                def work(self, a: F32) -> F32:
                    return a

        class plain(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "plain", [F32], [F32])
        # A work that is decorated after the class was made is found when
        # the block is.
        plain.work = double.work
        with self.assertRaisesWith(TypeError, "plain 'plain'", 'basic_block'):
            plain()

    # ------------------------------------------------------------------
    # Making blocks: the io signatures
    # ------------------------------------------------------------------
    def assertSameSignatures(self, blk, twin):
        for sig in ('input_signature', 'output_signature'):
            a, b = getattr(blk, sig)(), getattr(twin, sig)()
            self.assertEqual(a.min_streams(), b.min_streams())
            self.assertEqual(a.max_streams(), b.max_streams())
            for port in range(a.max_streams()):
                self.assertEqual(a.sizeof_stream_item(port), b.sizeof_stream_item(port))
        self.assertEqual(tuple(blk.in_sig()), tuple(twin.in_sig()))
        self.assertEqual(tuple(blk.out_sig()), tuple(twin.out_sig()))

    def test_040_signatures_inferred(self):
        self.assertSameSignatures(scaled_power(), scaled_power_classic())
        self.assertSameSignatures(split(), split_classic())
        self.assertSameSignatures(flip(), flip_classic())
        self.assertSameSignatures(sum4(), sum4_classic())
        self.assertSameSignatures(repeat3(), repeat3_classic())
        self.assertSameSignatures(counter(1), vec_source(ramp(1), F32))
        self.assertSameSignatures(collector(), vec_sink(F32))
        self.assertEqual(flip().input_signature().sizeof_stream_item(0), 16)
        self.assertEqual(scaled_power().name(), "scaled_power")

    def test_041_explicit_equal_signatures(self):
        twin = double_classic()
        for args, kwargs in ((([F32], [F32]), {}),
                             ((), dict(in_sig=[np.float32], out_sig=['float32'])),
                             ((['f4'],), {}),
                             ((), dict(out_sig=[np.dtype(F32)])),
                             ((gr.py_io_signature(1, 1, [F32]), gr.py_io_signature(1, 1, [F32])), {})):
            self.assertSameSignatures(double(*args, **kwargs), twin)
        self.assertSameSignatures(counter(1), vec_source(ramp(1), F32))

    def test_042_explicit_different_signatures(self):
        with self.assertRaisesWith(ValueError, "double 'double'", 'in_sig', 'float32', 'double.work'):
            double([C64], [F32])
        with self.assertRaisesWith(ValueError, "double 'double'", 'out_sig', 'double.work'):
            double([F32], [VEC4])
        with self.assertRaisesWith(ValueError, 'in_sig'):
            double([F32, F32])
        with self.assertRaisesWith(ValueError, 'in_sig'):
            double(in_sig=None)
        with self.assertRaisesWith(ValueError, 'out_sig'):
            double(out_sig=gr.py_io_signature(1, 2, [F32]))

    def test_043_omitted_without_decorator(self):
        # With a classic work (or none), a signature that is left out
        # means "no ports", as None does: the block name is optional, so
        # what follows it has a default.
        blocks = [gr.sync_block("name"), gr.sync_block("name", None), gr.sync_block(out_sig=None),
                  gr.decim_block("name", decim=2), gr.interp_block("name", None, interp=2)]
        self.assertEqual([blk.name() for blk in blocks], ["name", "name", "sync_block", "name", "name"])
        for blk in blocks:
            self.assertEqual((tuple(blk.in_sig()), tuple(blk.out_sig())), ((), ()))
            self.assertEqual(blk.input_signature().max_streams(), 0)
            self.assertEqual(blk.output_signature().max_streams(), 0)
        # decim and interp stay required, whatever else is given.
        for real, rate in ((gr.decim_block, 'decim'), (gr.interp_block, 'interp')):
            for args in ((), ("name",), ("name", None), ("name", [F32], [F32])):
                with self.assertRaises(TypeError) as raised:
                    real(*args)
                self.assertEqual(str(raised.exception),
                                 "{}.__init__() missing 1 required positional argument: '{}'".format(
                                     real.__name__, rate))
        # A decorated work does not make decim optional.
        with self.assertRaisesWith(TypeError, "missing 1 required positional argument: 'decim'"):
            gr.decim_block.__init__(sum4.__new__(sum4), "sum4")

    def test_044_none_still_means_no_ports(self):
        blk = gr.sync_block("none", None, None)
        self.assertEqual(tuple(blk.in_sig()), ())
        self.assertEqual(tuple(blk.out_sig()), ())
        src = vec_source(ramp(1), F32)
        self.assertEqual(src.input_signature().max_streams(), 0)
        self.assertEqual(src.output_signature().max_streams(), 1)

    def test_045_classic_calls_unchanged(self):
        with warnings.catch_warnings():
            # These blocks have stream ports and no work.
            warnings.simplefilter("ignore", gr.BlockDefinitionWarning)
            blk = gr.decim_block("d", [F32], [C64], 5)
            self.assertEqual((blk._decim, blk._interp), (5, 1))
            self.assertAlmostEqual(blk.relative_rate(), 0.2)
            blk = gr.decim_block(name="d", in_sig=[F32], out_sig=[C64], decim=5)
            self.assertEqual(blk._decim, 5)
            self.assertEqual(tuple(blk.out_sig()), (np.dtype(C64),))
            blk = gr.interp_block("i", [F32], [C64], 7)
            self.assertEqual((blk._decim, blk._interp), (1, 7))
            blk = gr.interp_block(out_sig=[C64], interp=7, name="i", in_sig=[F32])
            self.assertAlmostEqual(blk.relative_rate(), 7.0)
            blk = gr.sync_block(out_sig=[C64], name="s", in_sig=[F32, F32])
            self.assertEqual(blk.input_signature().sizeof_stream_item(1), 4)
            self.assertEqual(blk.input_signature().max_streams(), 2)
        for cls, names in ((gr.sync_block, ['self', 'name', 'in_sig', 'out_sig']),
                           (gr.decim_block, ['self', 'name', 'in_sig', 'out_sig', 'decim']),
                           (gr.interp_block, ['self', 'name', 'in_sig', 'out_sig', 'interp']),
                           (gr.basic_block, ['self', 'name', 'in_sig', 'out_sig'])):
            self.assertEqual(list(inspect.signature(cls.__init__).parameters), names)

    def test_046_decim_interp_keyword(self):
        blk = sum4()
        self.assertEqual((blk._decim, blk._interp), (4, 1))
        self.assertAlmostEqual(blk.relative_rate(), 0.25)
        blk = repeat3()
        self.assertEqual((blk._decim, blk._interp), (1, 3))
        self.assertAlmostEqual(blk.relative_rate(), 3.0)

    def test_047_subclass_signatures(self):
        blk = to_complex()
        self.assertEqual(tuple(blk.out_sig()), (np.dtype(C64),))
        self.assertEqual(blk.output_signature().sizeof_stream_item(0), 8)
        # A classic work in the subclass: signatures that are left out mean
        # "no ports" again.
        blk = classic_child()
        self.assertEqual((tuple(blk.in_sig()), tuple(blk.out_sig())), ((), ()))
        blk = classic_child([F32], [np.float64])
        self.assertEqual(tuple(blk.out_sig()), (np.dtype(np.float64),))

    def test_048_name_and_signatures_omitted(self):
        # The class gives the name, work gives the ports.
        class halve(gr.sync_block):
            def __init__(self):
                super().__init__()

            @gr.ports
            def work(self, x: F32) -> F32:
                return x / 2

        class bare(halve):
            def __init__(self):
                gr.sync_block.__init__(self, None)

        class pick4(gr.decim_block):
            def __init__(self):
                super().__init__(decim=4)

            @gr.ports
            def work(self, x: C64) -> C64:
                return x[::4]

        blk = halve()
        self.assertEqual(blk.name(), "halve")
        self.assertSameSignatures(blk, double_classic())
        self.assertEqual(bare().name(), "bare")
        self.assertSameSignatures(bare(), blk)
        blk = pick4()
        self.assertEqual(blk.name(), "pick4")
        self.assertEqual((blk._decim, tuple(blk.in_sig()), tuple(blk.out_sig())),
                         (4, (np.dtype(C64),), (np.dtype(C64),)))
        got, = run_block(halve(), [(ramp(10000), F32)], [F32])
        self.assertTrue(np.array_equal(got, ramp(10000) / 2))
        # The checks of the name and of the signatures both still apply.
        with self.assertRaisesWith(TypeError, 'block name must be a str', 'not list'):
            gr.sync_block.__init__(halve.__new__(halve), [F32], [F32])
        with self.assertRaisesWith(ValueError, "halve 'halve'", 'in_sig', 'halve.work'):
            gr.sync_block.__init__(halve.__new__(halve), in_sig=[C64])

    def test_049_no_block_definition_warnings(self):
        # The wrapper has the classic signature of work, and a block whose
        # ports come from gr.ports has a work.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class blk(gr.sync_block):
                @gr.ports
                def work(self, x: F32) -> F32:
                    return x

            class child(blk):
                pass
            made = [blk(), child(), scaled_power(), counter(1), collector(), sum4(), repeat3()]
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertEqual([b.name() for b in made[:2]], ["blk", "child"])
        self.assertEqual(list(inspect.signature(blk.work, follow_wrapped=False).parameters),
                         ['self', 'input_items', 'output_items'])
        with self.assertWarnsRegex(gr.BlockDefinitionWarning, 'never called'):
            class general(gr.sync_block):
                def general_work(self, input_items, output_items):
                    return 0

    # ------------------------------------------------------------------
    # Calling the decorated work the classic way
    # ------------------------------------------------------------------
    def test_060_data_copied_count_returned(self):
        blk = scaled_power(gain=2.0)
        iq = np.array([1, 2j, 3, 0], dtype=C64)
        ref = np.array([1, 1, 2, 5], dtype=F32)
        out = np.full(4, -1, dtype=F32)
        self.assertEqual(blk.work([iq, ref], [out]), 4)
        self.assertEqual(out.tolist(), [2.0, 8.0, 36.0, 0.0])
        twin_out = np.zeros(4, dtype=F32)
        scaled_power_classic(gain=2.0).work([iq, ref], [twin_out])
        self.assertTrue(np.array_equal(out, twin_out))

    def test_061_short_result(self):
        blk = returns(lambda x: x[:3] + 1)
        out = np.full(8, -1, dtype=F32)
        self.assertEqual(blk.work([ramp(8)], [out]), 3)
        self.assertEqual(out.tolist(), [1, 2, 3, -1, -1, -1, -1, -1])

    def test_062_empty_result(self):
        out = np.full(4, -1, dtype=F32)
        for empty in ([], np.zeros(0, F32), np.zeros(0, np.complex128), ()):
            self.assertEqual(returns(lambda x: empty).work([ramp(4)], [out]), 0)
        self.assertEqual(flip(lambda v: []).work([np.zeros((2, 4), F32)], [np.zeros((2, 4), F32)]), 0)
        self.assertEqual(out.tolist(), [-1, -1, -1, -1])

    def test_063_too_long_result(self):
        blk = returns(lambda x: np.zeros(9, F32))
        out = np.full(8, -1, dtype=F32)
        with self.assertRaisesWith(ValueError, "returns 'returns'", 'output port 0', '9 items', 'at most 8'):
            blk.work([ramp(8)], [out])
        self.assertEqual(out.tolist(), [-1] * 8)

    def test_064_wrong_item_shape(self):
        with self.assertRaisesWith(ValueError, "returns 'returns'", 'output port 0', '(2,)', '()'):
            returns(lambda x: np.zeros((4, 2), F32)).work([ramp(4)], [np.zeros(4, F32)])
        vec_in = np.zeros((2, 4), F32)
        for bad in (np.zeros(2, F32), np.zeros((2, 3), F32), np.zeros((2, 1), F32), np.zeros((2, 4, 1), F32)):
            with self.assertRaisesWith(ValueError, "flip 'flip'", 'shape', '(4,)'):
                flip(lambda v: bad).work([vec_in], [np.zeros((2, 4), F32)])

    def test_065_casting(self):
        out = np.zeros(4, dtype=F32)
        # numpy arithmetic often promotes; the port's type is what counts.
        for dtype in (np.float64, np.int32, np.int8, np.float16, bool):
            self.assertEqual(returns(lambda x: np.ones(4, dtype)).work([ramp(4)], [out]), 4)
            self.assertEqual(out.dtype, F32)
            self.assertEqual(out.tolist(), [1, 1, 1, 1])
        self.assertEqual(returns(lambda x: [0.5, 1.5]).work([ramp(4)], [out]), 2)
        self.assertEqual(out.tolist(), [0.5, 1.5, 1, 1])
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'output port 0', 'complex128', 'float32'):
            returns(lambda x: x.astype(np.complex128)).work([ramp(4)], [out])
        with self.assertRaisesWith(TypeError, 'complex64', 'float32'):
            returns(lambda x: x.astype(C64)).work([ramp(4)], [out])
        self.assertEqual(out.tolist(), [0.5, 1.5, 1, 1])

        class to_int(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "to_int")

            @gr.ports
            def work(self, x: F32) -> np.int16:
                return x
        with self.assertRaisesWith(TypeError, "to_int 'to_int'", 'float32', 'int16'):
            to_int().work([ramp(4)], [np.zeros(4, np.int16)])

    def test_066_scalar_and_none_results(self):
        out = np.full(4, -1, dtype=F32)
        for scalar in (1.0, np.float32(2), np.array(3.0), 0, 4, -2, True):
            with self.assertRaisesWith(TypeError, "returns 'returns'", 'output port 0', 'single value'):
                returns(lambda x: scalar).work([ramp(4)], [out])
        with self.assertRaisesWith(TypeError, "returns 'returns'", 'returned None'):
            returns(lambda x: None).work([ramp(4)], [out])
        self.assertEqual(out.tolist(), [-1] * 4)

    def test_067_work_done(self):
        out = np.full(4, -1, dtype=F32)
        for done in (-1, gr.WORK_DONE):
            result = returns(lambda x: done).work([ramp(4)], [out])
            self.assertIs(type(result), int)
            self.assertEqual(result, -1)
            self.assertEqual(split(lambda z: done).work([np.zeros(4, C64)], [out, out]), -1)
        self.assertEqual(out.tolist(), [-1] * 4)

        class finished(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "finished")

            @gr.ports
            def work(self, x: F32):
                return gr.WORK_DONE
        self.assertEqual(finished().work([ramp(4)], []), -1)

    def test_068_multiple_outputs(self):
        z = np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=C64)
        re, im = np.zeros(3, F32), np.zeros(3, F32)
        self.assertEqual(split().work([z], [re, im]), 3)
        self.assertEqual(re.tolist(), [1, 3, 5])
        self.assertEqual(im.tolist(), [2, 4, 6])
        # A list of arrays is as good as a tuple.
        self.assertEqual(split(lambda z: [z.imag[:2], z.real[:2]]).work([z], [re, im]), 2)
        self.assertEqual(re.tolist(), [2, 4, 5])
        self.assertEqual(im.tolist(), [1, 3, 6])

    def test_069_multiple_outputs_errors(self):
        z = np.zeros(4, C64)
        outs = [np.zeros(4, F32), np.zeros(4, F32)]
        with self.assertRaisesWith(ValueError, "split 'split'", 'output port 1', '3 items', '4 items'):
            split(lambda z: (z.real, z.imag[:3])).work([z], outs)
        with self.assertRaisesWith(TypeError, "split 'split'", 'tuple of 2', 'ndarray'):
            split(lambda z: z.real).work([z], outs)
        with self.assertRaisesWith(TypeError, 'tuple of 2', '3 of them'):
            split(lambda z: (z.real, z.real, z.real)).work([z], outs)
        with self.assertRaisesWith(TypeError, 'output port 1', 'complex64'):
            split(lambda z: (z.real, z)).work([z], outs)

    def test_070_input_view_returned(self):
        x = ramp(6)
        out = np.zeros(6, F32)
        blk = returns(lambda x: x)
        self.assertEqual(blk.work([x], [out]), 6)
        self.assertTrue(np.array_equal(out, x))
        self.assertFalse(np.shares_memory(out, x))
        self.assertEqual(returns(lambda x: x[2:4]).work([x], [out]), 2)
        self.assertEqual(out.tolist(), [2, 3, 2, 3, 4, 5])
        with self.assertRaisesWith(ValueError, "returns 'returns'", '2 input buffers', '1 input port'):
            blk.work([x, x], [out])

    def test_071_vector_ports(self):
        v = np.arange(12, dtype=F32).reshape(3, 4)
        out = np.zeros((3, 4), F32)
        seen = []

        def reverse(v):
            seen.append(v.shape)
            return v[:, ::-1]
        self.assertEqual(flip(reverse).work([v], [out]), 3)
        self.assertEqual(seen, [(3, 4)])
        self.assertTrue(np.array_equal(out, v[:, ::-1]))
        # Lists of lists are array-likes too.
        self.assertEqual(flip(lambda v: [[1, 2, 3, 4]]).work([v], [out]), 1)
        self.assertEqual(out[0].tolist(), [1, 2, 3, 4])

    def test_072_source_and_sink_calls(self):
        src = counter(5)
        out = np.full(3, -1, dtype=F32)
        self.assertEqual(src.work([], [out]), 3)
        self.assertEqual(out.tolist(), [0, 1, 2])
        self.assertEqual(src.work([], [out]), 2)
        self.assertEqual(out.tolist(), [3, 4, 2])
        self.assertEqual(src.work([], [out]), -1)
        self.assertEqual(src.wanted, [3, 3, 3])

        snk = collector()
        self.assertEqual(snk.work([ramp(7)], []), 7)
        self.assertEqual(snk.chunks[0].tolist(), list(range(7)))
        snk.set_history(3)
        self.assertEqual(snk.work([ramp(7)], []), 5)

        class bad_sink(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "bad_sink")

            @gr.ports
            def work(self, x: F32):
                return len(x)
        with self.assertRaisesWith(TypeError, "bad_sink 'bad_sink'", 'no output ports', 'None'):
            bad_sink().work([ramp(7)], [])

    def test_073_decim_lengths(self):
        x = ramp(16)
        out = np.zeros(4, F32)
        self.assertEqual(sum4().work([x], [out]), 4)
        self.assertEqual(out.tolist(), [6, 22, 38, 54])
        # Fewer is fine: every item returned stands for 4 input items.
        self.assertEqual(sum4(lambda x: x[:2]).work([x], [out]), 2)
        with self.assertRaisesWith(ValueError, "sum4 'sum4'", '16 items', 'at most 4',
                                   '16 input items', 'decimation 4'):
            sum4(lambda x: x).work([x], [out])

        class decim_sink(gr.decim_block):
            def __init__(self):
                gr.decim_block.__init__(self, "decim_sink", decim=4)

            @gr.ports
            def work(self, x: F32):
                pass
        # The gateway consumes 4 input items for each item reported.
        self.assertEqual(decim_sink().work([x], []), 4)

    def test_074_interp_lengths(self):
        x = ramp(4)
        out = np.zeros(12, F32)
        self.assertEqual(repeat3().work([x], [out]), 12)
        self.assertEqual(out.tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        self.assertEqual(repeat3(lambda x: np.repeat(x[:2], 3)).work([x], [out]), 6)
        with self.assertRaisesWith(ValueError, "repeat3 'repeat3'", '15 items', 'at most 12',
                                   '4 input items', 'interpolation 3'):
            repeat3(lambda x: np.zeros(15, F32)).work([x], [out])
        with self.assertRaisesWith(ValueError, "repeat3 'repeat3'", '4 items', 'multiple', '3'):
            repeat3(lambda x: x).work([x], [out])

    # ------------------------------------------------------------------
    # In flowgraphs, against the classic twins
    # ------------------------------------------------------------------
    def test_080_fg_sync_one_in_one_out(self):
        x = ramp(20000)
        got, = run_block(double(), [(x, F32)], [F32])
        expected, = run_block(double_classic(), [(x, F32)], [F32])
        self.assertTrue(np.array_equal(got, expected))
        self.assertTrue(np.array_equal(got, 2 * x))

    def test_081_fg_sync_two_in_one_out(self):
        iq = (ramp(20000) * (1 - 0.5j)).astype(C64)
        ref = ramp(20000) % 7
        inputs = [(iq, C64), (ref, F32)]
        got, = run_block(scaled_power(0.5), inputs, [F32])
        expected, = run_block(scaled_power_classic(0.5), inputs, [F32])
        self.assertEqual(len(got), 20000)
        self.assertTrue(np.array_equal(got, expected))

    def test_082_fg_sync_one_in_two_out(self):
        z = (ramp(20000) + 1j * ramp(20000)[::-1]).astype(C64)
        got = run_block(split(), [(z, C64)], [F32, F32])
        expected = run_block(split_classic(), [(z, C64)], [F32, F32])
        self.assertTrue(np.array_equal(got[0], z.real))
        self.assertTrue(np.array_equal(got[1], z.imag))
        self.assertTrue(np.array_equal(got[0], expected[0]))
        self.assertTrue(np.array_equal(got[1], expected[1]))

    def test_083_fg_vector_ports(self):
        v = ramp(4 * 5000).reshape(5000, 4)
        got, = run_block(flip(), [(v, VEC4)], [VEC4])
        expected, = run_block(flip_classic(), [(v, VEC4)], [VEC4])
        self.assertEqual(got.shape, (5000, 4))
        self.assertTrue(np.array_equal(got, v[:, ::-1]))
        self.assertTrue(np.array_equal(got, expected))

    def test_084_fg_source(self):
        for done in (gr.WORK_DONE, -1):
            src = counter(30000, done)
            got, = run_block(src, [], [F32])
            self.assertTrue(np.array_equal(got, ramp(30000)))
            self.assertGreater(len(src.wanted), 1)
            self.assertTrue(all(n > 0 for n in src.wanted))

    def test_085_fg_sink(self):
        x = ramp(20000)
        snk = collector()
        run_block(snk, [(x, F32)], [])
        self.assertTrue(np.array_equal(np.concatenate(snk.chunks), x))

    def test_086_fg_source_to_sink(self):
        src = counter(12345)
        mid = double()
        snk = collector()
        tb = gr.top_block()
        tb.connect(src, mid, snk)
        tb.run()
        del tb
        self.assertTrue(np.array_equal(np.concatenate(snk.chunks), 2 * ramp(12345)))

    def test_087_fg_decim(self):
        x = ramp(4 * 6000) % 101
        got, = run_block(sum4(), [(x, F32)], [F32])
        expected, = run_block(sum4_classic(), [(x, F32)], [F32])
        self.assertTrue(np.array_equal(got, x.reshape(-1, 4).sum(axis=1)))
        self.assertTrue(np.array_equal(got, expected))

    def test_088_fg_interp(self):
        x = ramp(7000)
        got, = run_block(repeat3(), [(x, F32)], [F32])
        expected, = run_block(repeat3_classic(), [(x, F32)], [F32])
        self.assertTrue(np.array_equal(got, np.repeat(x, 3)))
        self.assertTrue(np.array_equal(got, expected))

    def test_089_fg_short_results(self):
        # A block that returns only part of what it could is called again
        # with the rest.
        blk = returns(lambda x: x[:max(1, len(x) // 3)])
        x = ramp(20000)
        got, = run_block(blk, [(x, F32)], [F32])
        self.assertTrue(np.array_equal(got, x))

    def test_090_fg_state_and_methods(self):
        x = (ramp(20000) % 5) - 2
        blk = running_sum()
        blk.total = 99.0
        blk.reset()
        got, = run_block(blk, [(x, F32)], [F32])
        self.assertGreater(blk.calls, 1)
        self.assertEqual(blk.total, float(x.sum()))
        self.assertTrue(np.array_equal(got, np.cumsum(x, dtype=np.float64).astype(F32)))

    def test_091_fg_subclasses(self):
        x = ramp(10000)
        got, = run_block(to_complex(), [(x, F32)], [C64])
        self.assertTrue(np.array_equal(got, (x + 1j).astype(C64)))
        got, = run_block(classic_child([F32], [F32]), [(x, F32)], [F32])
        self.assertTrue(np.array_equal(got, 3 * x))

    def test_092_fg_vector_type(self):
        class magnitudes(gr.sync_block):
            @gr.ports
            def work(self, x: gr.vector(np.complex64, 16)) -> gr.vector(np.float32, 16):
                return np.abs(x)

        blk = magnitudes()
        self.assertEqual(blk.name(), "magnitudes")
        self.assertEqual(magnitudes.work.__gr_ports__.in_types, (np.dtype(gr.vector(C64, 16)),))
        self.assertEqual(tuple(blk.out_sig()), (np.dtype((np.float32, 16)),))
        self.assertEqual(blk.input_signature().sizeof_stream_item(0), gr.vector(C64, 16).itemsize)
        v = (ramp(16 * 2000) * (3 + 4j)).astype(C64).reshape(2000, 16)
        got, = run_block(blk, [(v, gr.vector(C64, 16))], [gr.vector(F32, 16)])
        self.assertEqual(got.shape, (2000, 16))
        self.assertTrue(np.array_equal(got, np.abs(v)))

    def test_093_fg_raise_block_errors(self):
        # An exception in a decorated work reaches run(), like one in a
        # classic work; so does the complaint about what work returned.
        def fail(x):
            raise OSError("decorated work failed")

        for fn, exc, fragments in ((fail, OSError, ["decorated work failed"]),
                                   (lambda x: None, TypeError, ["returns 'returns'", "returned None"])):
            tb = gr.top_block(raise_block_errors=True)
            src = counter(100000)
            blk = returns(fn)
            snk = collector()
            tb.connect(src, blk, snk)
            with self.assertRaises(exc) as raised:
                tb.run()
            del tb
            self.assertIs(raised.exception.block, blk)
            for fragment in fragments:
                self.assertIn(fragment, str(raised.exception))
            self.assertNotIn("number of output items", str(raised.exception))
            self.assertEqual(snk.chunks, [])

    # ------------------------------------------------------------------
    # The namespace
    # ------------------------------------------------------------------
    def test_100_namespace(self):
        self.assertIs(gr.ports, gateway.ports)
        # What gateway.py imports and defines for gr.ports stays there.
        for name in ('collections', 'inspect', 'sys', 'numpy', 'ctypes',
                     '_UNSET', '_ports_info', '_ports_spec', '_ports_work'):
            self.assertFalse(hasattr(gr, name), name)
        self.assertIn('scaled_power', gr.ports.__doc__)
        for cls in (gr.sync_block, gr.decim_block, gr.interp_block, gr.basic_block):
            self.assertIn('gr.ports', cls.__doc__)


if __name__ == '__main__':
    gr_unittest.run(test_ports)
