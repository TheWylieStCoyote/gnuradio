#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import numpy as np

from gnuradio import gr, gr_unittest
from gnuradio.gr import gateway

F32 = np.float32
C64 = np.complex64


########################################################################
# Classic blocks with numbered ports around the blocks under test
########################################################################
class vec_source(gr.sync_block):
    """Finite source: emits data once, then ends the flowgraph."""

    def __init__(self, data, dtype=F32):
        gr.sync_block.__init__(self, "vec_source", None, [dtype])
        self.data = np.asarray(data, dtype=dtype)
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
    def __init__(self, dtype=F32):
        gr.sync_block.__init__(self, "vec_sink", [dtype], None)
        self.chunks = []

    def work(self, input_items, output_items):
        self.chunks.append(input_items[0].copy())
        return len(input_items[0])

    def data(self):
        return np.concatenate(self.chunks) if self.chunks else np.zeros(0)


########################################################################
# Blocks under test
########################################################################
class power(gr.sync_block):
    """The example of the documentation: ports named by a mapping."""

    def __init__(self):
        gr.sync_block.__init__(self, "power", in_sig={"iq": C64}, out_sig={"power": F32})
        self.seen = None

    def work(self, inp, out):
        self.seen = (type(inp), type(out))
        out.power[:] = np.abs(inp.iq) ** 2
        return len(out.power)


class power_numbered(gr.sync_block):
    """Named ports, used by number as every existing block does."""

    def __init__(self):
        gr.sync_block.__init__(self, "power_numbered", in_sig={"iq": C64}, out_sig={"power": F32})

    def work(self, input_items, output_items):
        output_items[0][:] = np.abs(input_items[0]) ** 2
        return len(output_items[0])


class power_classic(gr.sync_block):
    def __init__(self):
        gr.sync_block.__init__(self, "power_classic", in_sig=[C64], out_sig=[F32])
        self.seen = None

    def work(self, input_items, output_items):
        self.seen = (type(input_items), type(output_items))
        output_items[0][:] = np.abs(input_items[0]) ** 2
        return len(output_items[0])


class sum_diff(gr.sync_block):
    """Two named inputs, two named outputs, read with ["name"]."""

    def __init__(self):
        gr.sync_block.__init__(self, "sum_diff", in_sig={"a": F32, "b": F32}, out_sig={"total": F32, "diff": F32})

    def work(self, inp, out):
        out["total"][:] = inp["a"] + inp["b"]
        out["diff"][:] = inp["a"] - inp["b"]
        return len(out["total"])


class same_name(gr.sync_block):
    """An input and an output may have the same name."""

    def __init__(self, gain):
        gr.sync_block.__init__(self, "same_name", in_sig={"data": F32}, out_sig={"data": F32})
        self.gain = gain

    def work(self, inp, out):
        out.data[:] = self.gain * inp.data
        return len(out.data)


class half_named(gr.sync_block):
    """Names on the inputs only."""

    def __init__(self):
        gr.sync_block.__init__(self, "half_named", in_sig={"x": F32}, out_sig=[F32])
        self.seen = None

    def work(self, inp, out):
        self.seen = (isinstance(inp, gateway._named_items), type(out))
        out[0][:] = inp.x + 1
        return len(out[0])


class list_probe(gr.sync_block):
    """Records how the named sequences behave as lists inside a running work."""

    def __init__(self):
        gr.sync_block.__init__(self, "list_probe", in_sig={"a": F32, "b": F32}, out_sig={"y": F32})
        self.facts = None

    def work(self, inp, out):
        if self.facts is None:
            first, second = inp
            self.facts = {
                'isinstance': isinstance(inp, list) and isinstance(out, list),
                'len': (len(inp), len(out)),
                'index': inp[0] is inp.a and inp[1] is inp.b and inp[-1] is inp.b,
                'key': inp["a"] is inp.a and out["y"] is out[0],
                'slice': type(inp[:1]) is list and len(inp[:1]) == 1 and inp[:1][0] is inp.a,
                'iter': [x is y for x, y in zip(inp, (inp.a, inp.b))],
                'unpack': first is inp.a and second is inp.b,
                'equal': inp == [inp.a, inp.b] if len(inp.a) == 1 else True,
                'concat': type(inp + out) is list and len(inp + out) == 3,
                'arrays': all(isinstance(x, np.ndarray) for x in list(inp) + list(out)),
                'dtype': (inp.a.dtype, out.y.dtype),
            }
        out.y[:] = inp.a + inp.b
        return len(out.y)


class decim2(gr.decim_block):
    def __init__(self):
        gr.decim_block.__init__(self, "decim2", in_sig={"x": F32}, out_sig={"y": F32}, decim=2)

    def work(self, inp, out):
        out.y[:] = inp.x[::2]
        return len(out.y)


class interp2(gr.interp_block):
    def __init__(self):
        gr.interp_block.__init__(self, "interp2", in_sig={"x": F32}, out_sig={"y": F32}, interp=2)

    def work(self, inp, out):
        out.y[:] = np.repeat(inp.x, 2)
        return len(out.y)


class keep_positive(gr.basic_block):
    def __init__(self):
        gr.basic_block.__init__(self, "keep_positive", in_sig={"x": F32}, out_sig={"kept": F32})

    def general_work(self, inp, out):
        n = min(len(inp.x), len(out.kept))
        kept = inp.x[:n][inp.x[:n] > 0]
        out.kept[:len(kept)] = kept
        self.consume(0, n)
        return len(kept)


class scaled(gr.sync_block):
    """gr.ports, returning form: parameters name the inputs."""

    def __init__(self):
        gr.sync_block.__init__(self, "scaled")

    @gr.ports
    def work(self, iq: C64, ref: F32) -> F32:
        return np.abs(iq) * ref


class scaled_named_out(gr.sync_block):
    """gr.ports, returning form, with a mapping naming the output."""

    def __init__(self):
        gr.sync_block.__init__(self, "scaled_named_out", out_sig={"level": F32})

    @gr.ports
    def work(self, iq: C64, ref: F32) -> F32:
        return np.abs(iq) * ref


class polar(gr.sync_block):
    """gr.ports, in-place form: keyword-only parameters name the outputs."""

    def __init__(self):
        gr.sync_block.__init__(self, "polar")

    @gr.ports
    def work(self, iq: C64, *, mag: F32, phase: F32):
        mag[:] = np.abs(iq)
        phase[:] = np.angle(iq)


class list_words(gr.sync_block):
    """A gr.ports work gets no list, so list attributes are free as names."""

    def __init__(self):
        gr.sync_block.__init__(self, "list_words")

    @gr.ports
    def work(self, count: F32, *, index: F32):
        index[:] = count


class adder(gr.basic_block):
    def __init__(self):
        gr.basic_block.__init__(self, "adder")

    @gr.ports
    def general_work(self, a: F32, b: F32, *, total: F32):
        n = min(len(a), len(b), len(total))
        total[:n] = a[:n] + b[:n]
        self.consume_each(n)
        return n


class named_hier(gr.hier_block2):
    """in -> gain 2 -> gain 3 -> out, connected by name inside."""

    def __init__(self):
        gr.hier_block2.__init__(self, "named_hier", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4),
                                input_names=["samples"], output_names=["scaled"])
        self.first = same_name(2)
        self.second = same_name(3)
        self.connect((self, "samples"), (self.first, "data"), (self.second, "data"), (self, "scaled"))


def expect(test, exc, text, fn, *args, **kwargs):
    with test.assertRaises(exc) as ctx:
        fn(*args, **kwargs)
    message = ctx.exception.args[0] if exc is KeyError else str(ctx.exception)
    test.assertEqual(message, text)


class test_named_ports(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    # ------------------------------------------------------------------
    # Names in work
    # ------------------------------------------------------------------
    def test_001_by_name(self):
        iq = (np.arange(100) * (1 + 1j)).astype(C64)
        src, blk, snk = vec_source(iq, C64), power(), vec_sink()
        self.tb.connect((src, 0), (blk, "iq"))
        self.tb.connect((blk, "power"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.abs(iq) ** 2)
        self.assertTrue(all(issubclass(t, list) for t in blk.seen))

    def test_002_by_number_still_valid(self):
        iq = (np.arange(100) * (1 + 1j)).astype(C64)
        src, blk, snk = vec_source(iq, C64), power_numbered(), vec_sink()
        self.tb.connect(src, blk, snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.abs(iq) ** 2)

    def test_003_list_signature_gets_plain_lists(self):
        iq = (np.arange(100) * (1 + 1j)).astype(C64)
        src, blk, snk = vec_source(iq, C64), power_classic(), vec_sink()
        self.tb.connect(src, blk, snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.abs(iq) ** 2)
        self.assertEqual(blk.seen, (list, list))
        self.assertIsNone(blk._gr_named_items)

    def test_004_two_ports_by_key(self):
        a, b = np.arange(50), np.arange(50) * 3
        src_a, src_b, blk, total, diff = vec_source(a), vec_source(b), sum_diff(), vec_sink(), vec_sink()
        self.tb.connect(src_a, (blk, "a"))
        self.tb.connect(src_b, (blk, "b"))
        self.tb.connect((blk, "total"), total)
        self.tb.connect((blk, "diff"), diff)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(total.data(), a + b)
        self.assertFloatTuplesAlmostEqual(diff.data(), a - b)

    def test_005_behaves_as_list(self):
        src_a, src_b, blk, snk = vec_source(np.arange(20)), vec_source(np.arange(20)), list_probe(), vec_sink()
        self.tb.connect(src_a, (blk, "a"))
        self.tb.connect(src_b, (blk, 1))
        self.tb.connect(blk, snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 2 * np.arange(20))
        facts = blk.facts
        self.assertEqual(facts.pop('len'), (2, 1))
        self.assertEqual(facts.pop('iter'), [True, True])
        self.assertEqual(facts.pop('dtype'), (np.dtype(F32), np.dtype(F32)))
        self.assertEqual(set(facts.values()), {True}, facts)

    def test_006_names_on_one_side(self):
        src, blk, snk = vec_source(np.arange(30)), half_named(), vec_sink()
        self.tb.connect(src, (blk, "x"))
        self.tb.connect((blk, 0), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.arange(30) + 1)
        self.assertEqual(blk.seen, (True, list))
        self.assertEqual(blk.input_names(), ("x",))
        self.assertEqual(blk.output_names(), (None,))

    def test_007_decim_interp_basic(self):
        data = np.arange(-40, 40)
        for blk, port, expected in ((decim2(), "y", data[::2]), (interp2(), "y", np.repeat(data, 2)),
                                    (keep_positive(), "kept", data[data > 0])):
            tb = gr.top_block()
            src, snk = vec_source(data), vec_sink()
            tb.connect(src, (blk, "x"))
            tb.connect((blk, port), snk)
            tb.run()
            self.assertFloatTuplesAlmostEqual(snk.data(), expected)

    def test_008_sequence_errors(self):
        cls = gateway._named_items_class(("iq", "ref"), 'input', "blk 'b': in_sig")
        a, b = np.zeros(2), np.ones(2)
        items = cls([a, b])
        self.assertIs(items.iq, a)
        self.assertIs(items["ref"], b)
        self.assertIs(items[1], b)
        self.assertEqual(type(items[0:2]), list)
        self.assertEqual(len(items), 2)
        self.assertFalse(hasattr(items, '__dict__'))
        expect(self, KeyError, "no input port named 'nope'; the input ports are: iq, ref", lambda: items["nope"])
        expect(self, AttributeError, "'named_items' object has no attribute 'nope'; the input ports are: iq, ref",
               lambda: items.nope)
        expect(self, AttributeError, "'iq' is the buffer of an input port and cannot be replaced; write into it, "
               "as in x.iq[:] = ...", setattr, items, 'iq', b)
        with self.assertRaises(AttributeError):
            items.nope = b
        with self.assertRaises(IndexError):
            items[2]
        with self.assertRaises(TypeError):
            items[1.5]
        with self.assertRaises(TypeError):
            items["iq"] = b
        # numpy looks for attributes such as __array__; the list is still converted as a list.
        self.assertEqual(np.asarray(items).shape, (2, 2))

    # ------------------------------------------------------------------
    # Names from gr.ports
    # ------------------------------------------------------------------
    def test_020_ports_returning_form(self):
        blk = scaled()
        self.assertEqual(blk.input_names(), ("iq", "ref"))
        self.assertEqual(blk.output_names(), (None,))
        self.assertIsNone(blk._gr_named_items)
        iq = (np.arange(60) * 1j).astype(C64)
        src_iq, src_ref, snk = vec_source(iq, C64), vec_source(np.full(60, 2)), vec_sink()
        self.tb.connect(src_ref, (blk, "ref"))
        self.tb.connect(src_iq, (blk, "iq"))
        self.tb.connect((blk, 0), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 2 * np.arange(60))
        expect(self, ValueError, "connect: scaled 'scaled' has no output port named 'level'; none of its output "
               "ports has a name, use a port number", gr.top_block().connect, (blk, "level"), vec_sink())

    def test_021_ports_returning_form_named_by_out_sig(self):
        blk = scaled_named_out()
        self.assertEqual(blk.output_names(), ("level",))
        iq = (np.arange(60) * 1j).astype(C64)
        src_iq, src_ref, snk = vec_source(iq, C64), vec_source(np.full(60, 2)), vec_sink()
        self.tb.connect(src_iq, (blk, "iq"))
        self.tb.connect(src_ref, (blk, "ref"))
        self.tb.connect((blk, "level"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 2 * np.arange(60))

    def test_022_ports_in_place_form(self):
        blk = polar()
        self.assertEqual(blk.input_names(), ("iq",))
        self.assertEqual(blk.output_names(), ("mag", "phase"))
        iq = (np.arange(1, 60) * 1j).astype(C64)
        src, mag, phase = vec_source(iq, C64), vec_sink(), vec_sink()
        self.tb.connect(src, (blk, "iq"))
        self.tb.connect((blk, "phase"), phase)
        self.tb.connect((blk, "mag"), mag)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(mag.data(), np.arange(1, 60))
        self.assertFloatTuplesAlmostEqual(phase.data(), np.full(59, np.pi / 2), 5)

    def test_023_ports_general_work(self):
        blk = adder()
        self.assertEqual((blk.input_names(), blk.output_names()), (("a", "b"), ("total",)))
        src_a, src_b, snk = vec_source(np.arange(40)), vec_source(np.arange(40)), vec_sink()
        self.tb.connect(src_a, (blk, "a"))
        self.tb.connect(src_b, (blk, "b"))
        self.tb.connect((blk, "total"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 2 * np.arange(40))

    def test_024_ports_names_may_be_list_attributes(self):
        blk = list_words()
        self.assertEqual((blk.input_names(), blk.output_names()), (("count",), ("index",)))
        src, snk = vec_source(np.arange(40)), vec_sink()
        self.tb.connect(src, (blk, "count"))
        self.tb.connect((blk, "index"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.arange(40))

    def test_025_mapping_next_to_ports_must_agree(self):
        def make(**sigs):
            class blk(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, "blk", **sigs)

                @gr.ports
                def work(self, iq: C64, *, mag: F32):
                    mag[:] = np.abs(iq)
            return blk()

        agreeing = make(in_sig={"iq": C64}, out_sig={"mag": F32})
        self.assertEqual((agreeing.input_names(), agreeing.output_names()), (("iq",), ("mag",)))
        listed = make(in_sig=[C64], out_sig=[F32])
        self.assertEqual((listed.input_names(), listed.output_names()), (("iq",), ("mag",)))
        expect(self, ValueError, "blk 'blk': in_sig names its ports samples, but the parameters of "
               "test_named_ports.test_025_mapping_next_to_ports_must_agree.<locals>.make.<locals>.blk.work() "
               "name them iq. Leave in_sig out, or make them agree", make, in_sig={"samples": C64})
        expect(self, ValueError, "blk 'blk': out_sig names its ports level, but the parameters of "
               "test_named_ports.test_025_mapping_next_to_ports_must_agree.<locals>.make.<locals>.blk.work() "
               "name them mag. Leave out_sig out, or make them agree", make, out_sig={"level": F32})
        with self.assertRaisesRegex(ValueError, r"in_sig=\{'iq': <class 'numpy.float32'>\} differs from the ports "
                                    r"that gr.ports found on .*: \[complex64\]"):
            make(in_sig={"iq": F32})

    # ------------------------------------------------------------------
    # The rules for names
    # ------------------------------------------------------------------
    def test_030_invalid_names(self):
        def make(in_sig=None, out_sig=None):
            class blk(gr.sync_block):
                def __init__(self):
                    gr.sync_block.__init__(self, "blk", in_sig=in_sig, out_sig=out_sig)
            return blk()

        expect(self, ValueError, "blk 'blk': in_sig: port name 'two words' is not a valid Python identifier",
               make, {"two words": F32})
        expect(self, ValueError, "blk 'blk': out_sig: port name '0' is not a valid Python identifier",
               make, None, {"0": F32})
        expect(self, ValueError, "blk 'blk': in_sig: port name 'class' is not a valid Python identifier",
               make, {"class": F32})
        expect(self, ValueError, "blk 'blk': in_sig: port name '' is not a valid Python identifier",
               make, {"": F32})
        for name in ("count", "index", "append", "sort", "__len__", "_gr_names"):
            expect(self, ValueError, "blk 'blk': in_sig: port name '{}' is also an attribute of the list that "
                   "work() receives; choose another name".format(name), make, {name: F32})
        expect(self, ValueError, "blk 'blk': out_sig: port 'y' needs an item type, not None", make, None, {"y": None})
        with self.assertRaises(TypeError):
            make({"x": "no such type"})
        # Same name on both sides, and names that only look unusual, are fine.
        blk = make({"data": F32, "_x": F32, "É": F32}, {"data": F32})
        self.assertEqual(blk.input_names(), ("data", "_x", "É"))

    def test_031_mapping_without_string_keys_is_not_named(self):
        # Before named ports, a mapping was read as the sequence of its keys.
        class blk(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "blk", in_sig={F32: 1, C64: 2}, out_sig={})

        b = blk()
        self.assertEqual(list(b.in_sig()), [np.dtype(F32), np.dtype(C64)])
        self.assertEqual(b.input_names(), (None, None))
        self.assertEqual(b.output_names(), ())

    def test_032_names_of_unnamed_blocks(self):
        class blk(gr.sync_block):
            def __init__(self, in_sig, out_sig):
                gr.sync_block.__init__(self, "blk", in_sig=in_sig, out_sig=out_sig)

        b = blk([F32, C64], None)
        self.assertEqual((b.input_names(), b.output_names()), ((None, None), ()))
        # A variable number of ports stays numeric: one entry per required port.
        b = blk(gr.py_io_signature(1, 3, [F32]), gr.py_io_signature(0, -1, [F32]))
        self.assertEqual((b.input_names(), b.output_names()), ((None,), ()))
        self.assertEqual((self.tb.input_names(), self.tb.output_names()), ((), ()))
        hier = gr.hier_block2("h", gr.io_signature(2, 2, 4), gr.io_signature(1, 1, 4))
        self.assertEqual((hier.input_names(), hier.output_names()), ((None, None), (None,)))

    # ------------------------------------------------------------------
    # connect and disconnect
    # ------------------------------------------------------------------
    def test_040_same_name_and_chain(self):
        src, first, second, snk = vec_source(np.arange(50)), same_name(2), same_name(5), vec_sink()
        # (first, "data") is a destination and then a source; numbers and names mix.
        self.tb.connect(src, (first, "data"), (second, 0), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 10 * np.arange(50))

    def test_041_middle_of_chain_needs_both_directions(self):
        src, blk, snk = vec_source(np.zeros(4, C64), C64), power(), vec_sink()
        expect(self, ValueError, "connect: power 'power' has no output port named 'iq' ('iq' is one of its input "
               "ports, but here the block is used as a source); its output ports are: power",
               self.tb.connect, src, (blk, "iq"), snk)
        expect(self, ValueError, "connect: power 'power' has no input port named 'power' ('power' is one of its "
               "output ports, but here the block is used as a destination); its input ports are: iq",
               self.tb.connect, src, (blk, "power"), snk)
        # Nothing was connected by the failed calls.
        self.tb.connect(src, blk, snk)
        self.tb.run()

    def test_042_unknown_name(self):
        src_a, blk, snk = vec_source(np.zeros(4)), sum_diff(), vec_sink()
        expect(self, ValueError, "connect: sum_diff 'sum_diff' has no input port named 'c'; its input ports "
               "are: a, b", self.tb.connect, src_a, (blk, "c"))
        expect(self, ValueError, "connect: sum_diff 'sum_diff' has no output port named 'sum'; its output ports "
               "are: total, diff", self.tb.connect, (blk, "sum"), snk)
        expect(self, ValueError, "disconnect: sum_diff 'sum_diff' has no output port named 'sum'; its output ports "
               "are: total, diff", self.tb.disconnect, (blk, "sum"), snk)
        expect(self, ValueError, "connect: half_named 'half_named' has no output port named 'y'; none of its "
               "output ports has a name, use a port number", self.tb.connect, (half_named(), "y"), snk)

    def test_043_blocks_without_names(self):
        src, blk, snk = vec_source(np.zeros(4, C64), C64), power_classic(), vec_sink()
        expect(self, ValueError, "connect: the ports of power_classic 'power_classic' have no names; use a port "
               "number instead of 'iq'", self.tb.connect, src, (blk, "iq"))
        expect(self, ValueError, "disconnect: the ports of vec_source 'vec_source' have no names; use a port "
               "number instead of 'out'", self.tb.disconnect, (src, "out"), blk)
        # The C++ object of a block knows no names, as every C++ block.
        named = power()
        expect(self, ValueError, "connect: the ports of block_gateway 'power' have no names; use a port number "
               "instead of 'iq'", self.tb.connect, src, (named.to_basic_block(), "iq"))
        expect(self, ValueError, "connect: the ports of top_block 'top_block' have no names; use a port number "
               "instead of 'x'", self.tb.connect, (self.tb, "x"), blk)

    def test_044_error_before_anything_is_connected(self):
        src, blk, snk = vec_source(np.arange(8) * 1j, C64), power(), vec_sink()
        with self.assertRaises(ValueError):
            self.tb.connect(src, (blk, "iq"), (snk, "nope"))
        # src -> blk was not made: making it now does not collide.
        self.tb.connect(src, (blk, "iq"))
        self.tb.connect((blk, "power"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.arange(8) ** 2)

    def test_045_disconnect_by_name(self):
        src, blk, snk = vec_source(np.arange(8) * 1j, C64), power(), vec_sink()
        self.tb.connect(src, (blk, "iq"))
        self.tb.connect((blk, "power"), snk)
        self.tb.disconnect(src, (blk, "iq"))
        self.tb.disconnect((blk, "power"), (snk, 0))
        expect(self, ValueError, "cannot disconnect edge power0:0->vec_sink0:0, not found".replace(
            "power0", blk.to_basic_block().alias()).replace("vec_sink0", snk.to_basic_block().alias()),
            self.tb.disconnect, (blk, "power"), snk)
        # Connected by number, disconnected by name, and connected again.
        self.tb.connect((src, 0), (blk, 0), (snk, 0))
        self.tb.disconnect(src, (blk, "iq"))
        self.tb.connect(src, (blk, "iq"))
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), np.arange(8) ** 2)

    def test_046_existing_forms_and_errors(self):
        src, blk, snk = vec_source(np.zeros(4, C64), C64), power(), vec_sink()
        expect(self, ValueError, "At least one block required for connect", self.tb.connect)
        expect(self, ValueError, "At least two endpoints required for connect", self.tb.connect, (blk, "iq"))
        expect(self, ValueError, "Unable to coerce endpoints: 'str' object has no attribute 'to_basic_block'",
               self.tb.connect, src, "iq")
        expect(self, ValueError, "Unable to coerce endpoints: 'int' object is not subscriptable",
               self.tb.disconnect, src, 5)
        expect(self, ValueError, "port number 1 exceeds max of 0", self.tb.connect, src, (blk, 1))
        with self.assertRaises(TypeError):
            self.tb.connect(src, (blk, 1.5))
        with self.assertRaises(TypeError):
            self.tb.connect(src, (blk, b"iq"))
        with self.assertRaises(TypeError):
            self.tb.connect(src, (blk, None))
        # A list is a list of endpoints (a fan) unless it is [block, integer]: a name does not make
        # it the endpoint (block, name).
        with self.assertRaises(ValueError):
            self.tb.connect(src, [blk, "iq"])
        self.tb.connect(src, (blk, "iq"))
        self.tb.connect((blk, np.str_("power")), (snk, np.int64(0)))
        self.tb.run()

    # ------------------------------------------------------------------
    # Hier blocks
    # ------------------------------------------------------------------
    def test_050_hier_block(self):
        hier = named_hier()
        self.assertEqual((hier.input_names(), hier.output_names()), (("samples",), ("scaled",)))
        src, snk = vec_source(np.arange(50)), vec_sink()
        self.tb.connect(src, (hier, "samples"))
        self.tb.connect((hier, "scaled"), snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 6 * np.arange(50))

    def test_051_hier_block_in_chain_by_number(self):
        hier = named_hier()
        src, snk = vec_source(np.arange(50)), vec_sink()
        self.tb.connect(src, hier, snk)
        self.tb.run()
        self.assertFloatTuplesAlmostEqual(snk.data(), 6 * np.arange(50))

    def test_052_hier_block_directions(self):
        hier = named_hier()
        blk = same_name(1)
        # Outside, "samples" is an input; inside, it is a source.
        expect(self, ValueError, "connect: named_hier 'named_hier' has no output port named 'samples' ('samples' "
               "is one of its input ports, but here the block is used as a source); its output ports are: scaled",
               self.tb.connect, (hier, "samples"), blk)
        expect(self, ValueError, "connect: named_hier 'named_hier' has no input port named 'scaled' ('scaled' "
               "is one of its output ports, but here the block is used as a source); its input ports are: samples",
               hier.connect, (hier, "scaled"), blk)
        expect(self, ValueError, "connect: named_hier 'named_hier' has no output port named 'nope'; its output "
               "ports are: scaled", hier.connect, blk, (hier, "nope"))

    def test_053_hier_block_names_checked(self):
        def make(nin=1, nout=1, **names):
            return gr.hier_block2("h", gr.io_signature(nin, nin, 4), gr.io_signature(nout, nout, 4), **names)

        expect(self, ValueError, "hier_block2 'h': input_names has 2 names, but the input signature has 1 port",
               make, input_names=["a", "b"])
        expect(self, ValueError, "hier_block2 'h': output_names has 1 name, but the output signature has 2 ports",
               make, nout=2, output_names=["a"])
        expect(self, ValueError, "hier_block2 'h': input_names: port name 'a' is used more than once",
               make, nin=2, input_names=["a", "a"])
        expect(self, ValueError, "hier_block2 'h': output_names: port name 'not valid' is not a valid Python "
               "identifier", make, output_names=["not valid"])
        expect(self, ValueError, "hier_block2 'h': input_names: port name 1 is not a valid Python identifier",
               make, input_names=[1])
        expect(self, ValueError, "hier_block2 'h': input_names must be a sequence with one name per port, not "
               "the string 'a'", make, input_names="a")
        with self.assertRaises(TypeError):
            gr.hier_block2("h", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4), None, ["a"])
        hier = make(nin=2, nout=0, input_names=("a", "index"), output_names=[])
        self.assertEqual((hier.input_names(), hier.output_names()), (("a", "index"), ()))
        hier = make(output_names=["y"])
        self.assertEqual((hier.input_names(), hier.output_names()), ((None,), ("y",)))


if __name__ == '__main__':
    gr_unittest.run(test_named_ports)
