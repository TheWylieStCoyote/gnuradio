#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
gr.tag_key: the key of a stream tag together with the type of its value, as
it is given to tags() and add_tag() of the blocks written in Python, to
add_item_tag(), get_tags_in_range() and gr.tag_t().
"""

import pickle
import typing

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

NITEMS = 100

PACKET_LEN = gr.tag_key('packet_len', int)
FREQ = gr.tag_key('freq', float)
MARK = gr.tag_key('mark', None)
PAIR = gr.tag_key('pair', typing.Tuple[int, float])
TAPS = gr.tag_key('taps', np.ndarray)


class Peak(typing.NamedTuple):
    bin: int
    power: float


PEAK = gr.tag_key('peak', Peak)


class source(gr.sync_block):
    """ NITEMS items in one call of work(), in which write(self) adds the tags """

    def __init__(self, write):
        gr.sync_block.__init__(self, "key_source", None, [np.float32])
        self.write = write
        self.error = None

    def work(self, input_items, output_items):
        if self.nitems_written(0) >= NITEMS:
            return -1
        assert len(output_items[0]) >= NITEMS
        output_items[0][:NITEMS] = 0
        try:
            self.write(self)
        except Exception as e:
            self.error = e
        return NITEMS


class sink(gr.sync_block):
    """ Keeps what read(self) gives in every call of work() """

    def __init__(self, read):
        gr.sync_block.__init__(self, "key_sink", [np.float32], None)
        self.read = read
        self.seen = []
        self.error = None

    def work(self, input_items, output_items):
        try:
            self.seen += self.read(self)
        except Exception as e:
            self.error = e
        return len(input_items[0])


def run(write, read):
    """ The source and the sink, after a flowgraph of the two has run """
    tb = gr.top_block()
    src, snk = source(write), sink(read)
    tb.connect(src, snk)
    tb.run()
    return src, snk


def is_exactly(value, expected):
    return type(value) is type(expected) and value == expected


class test_tag_key(gr_unittest.TestCase):

    def test_001_name_and_type(self):
        self.assertEqual(PACKET_LEN.name, 'packet_len')
        self.assertIs(PACKET_LEN.type, int)
        self.assertEqual(str(PACKET_LEN), 'packet_len')
        self.assertTrue(pmt.eq(PACKET_LEN.symbol, pmt.intern('packet_len')))
        self.assertTrue(pmt.eq(pmt.to_pmt(PACKET_LEN), pmt.intern('packet_len')))
        self.assertIs(gr.tag_key('anything').type, typing.Any)
        self.assertIs(gr.tag_keys.tag_key, gr.tag_key)

    def test_002_repr(self):
        self.assertEqual(repr(PACKET_LEN), "gr.tag_key('packet_len', int)")
        self.assertEqual(repr(MARK), "gr.tag_key('mark', None)")
        self.assertEqual(repr(PAIR), "gr.tag_key('pair', Tuple[int, float])")
        self.assertEqual(repr(gr.tag_key('x')), "gr.tag_key('x', Any)")
        self.assertEqual(repr(gr.tag_keys.RX_TIME), "gr.tag_key('rx_time', gr.time_tag)")
        self.assertEqual(repr(gr.tag_key('n', np.uint64)), "gr.tag_key('n', numpy.uint64)")

    def test_003_equal_and_hashable(self):
        same = gr.tag_key('packet_len', int)
        self.assertEqual(PACKET_LEN, same)
        self.assertFalse(PACKET_LEN != same)
        self.assertEqual(hash(PACKET_LEN), hash(same))
        self.assertNotEqual(PACKET_LEN, gr.tag_key('packet_len', float))
        self.assertNotEqual(PACKET_LEN, gr.tag_key('frame_len', int))
        self.assertEqual(MARK, gr.tag_key('mark', type(None)))
        # not the str: a dict has the key and the name as two keys
        self.assertNotEqual(PACKET_LEN, 'packet_len')
        self.assertFalse('packet_len' == PACKET_LEN)
        d = {PACKET_LEN: 1, 'packet_len': 2, same: 3}
        self.assertEqual(d, {PACKET_LEN: 3, 'packet_len': 2})
        self.assertEqual(len({PACKET_LEN, same, FREQ}), 2)

    def test_004_immutable(self):
        with self.assertRaises(AttributeError):
            PACKET_LEN.name = 'other'
        with self.assertRaises(AttributeError):
            PACKET_LEN.type = float
        with self.assertRaises(AttributeError):
            PACKET_LEN.extra = 1
        with self.assertRaises(AttributeError):
            del PACKET_LEN.name
        self.assertEqual(PACKET_LEN.name, 'packet_len')

    def test_005_generic_and_pickle(self):
        key = gr.tag_key[int]('packet_len', int)
        self.assertEqual(key, PACKET_LEN)
        self.assertEqual(pickle.loads(pickle.dumps(PAIR)), PAIR)
        self.assertEqual(pickle.loads(pickle.dumps(gr.tag_keys.RX_TIME)), gr.tag_keys.RX_TIME)

    def test_006_what_is_no_key(self):
        with self.assertRaisesRegex(TypeError, "the name of a key is a str"):
            gr.tag_key(pmt.intern('packet_len'), int)
        for no_type in (list, dict, typing.List[int], typing.Optional[int], [int], 'int', 3):
            with self.assertRaisesRegex(TypeError, r"gr.tag_key\('k'\): .* is no type for the value"):
                gr.tag_key('k', no_type)


class test_tag_value_types(gr_unittest.TestCase):

    def check(self, tp, value, is_pmt, back=None, same=None):
        """ value -> a PMT that is_pmt() is true of -> back, of the type of back """
        key = gr.tag_key('k', tp)
        p = key.to_pmt(value)
        self.assertTrue(is_pmt(p), "%r as %r is %s" % (value, tp, p))
        read = key.to_python(p)
        back = value if back is None else back
        if same is not None:
            self.assertTrue(same(read, back))
        else:
            self.assertTrue(is_exactly(read, back), "%r as %r is read as %r" % (value, tp, read))
        return p

    def rejects(self, tp, values=(), pmts=()):
        key = gr.tag_key('k', tp)
        for value in values:
            with self.assertRaisesRegex(TypeError, "the value of a tag 'k' is .*, not ",
                                        msg="%r as %r" % (value, tp)):
                key.to_pmt(value)
        for p in pmts:
            with self.assertRaisesRegex(TypeError, "the value of a tag 'k' is .*, not the .* PMT",
                                        msg="%s as %r" % (p, tp)):
                key.to_python(p)
            # a PMT is taken as the value only if it is of the type
            with self.assertRaises(TypeError):
                key.to_pmt(p)

    def test_001_int(self):
        self.check(int, 64, pmt.is_integer)
        self.check(int, -5, pmt.is_integer)
        self.check(int, 2 ** 40, pmt.is_integer)
        self.check(int, 2 ** 64 - 1, pmt.is_uint64)
        self.check(int, np.int16(7), pmt.is_integer, back=7)
        self.rejects(int, ['64', 64.0, True, None, 2 ** 64, np.bool_(True)],
                     [pmt.intern('64'), pmt.from_double(64.0), pmt.PMT_T, pmt.PMT_NIL])

    def test_002_float(self):
        self.check(float, 2.5, pmt.is_real)
        # an int where a float is declared
        self.check(float, 915000000, pmt.is_real, back=915e6)
        self.check(float, np.float32(0.5), pmt.is_real, back=0.5)
        self.assertTrue(is_exactly(gr.tag_key('k', float).to_python(pmt.from_long(3)), 3.0))
        self.rejects(float, ['2.5', True, 1j, None], [pmt.intern('x'), pmt.PMT_F, pmt.from_complex(1j)])

    def test_003_bool_is_no_number(self):
        self.check(bool, True, pmt.is_true)
        self.check(bool, False, pmt.is_false)
        self.check(bool, np.bool_(True), pmt.is_true, back=True)
        self.rejects(bool, [1, 0, 'True', None], [pmt.from_long(1), pmt.PMT_NIL])

    def test_004_str_complex_bytes(self):
        self.check(str, 'burst', pmt.is_symbol)
        self.rejects(str, [b'burst', 1, None], [pmt.from_long(1), pmt.init_u8vector(1, [1])])
        self.check(complex, 1 + 2j, pmt.is_complex)
        self.check(complex, 2, pmt.is_complex, back=2 + 0j)
        self.assertTrue(is_exactly(gr.tag_key('k', complex).to_python(pmt.from_double(1.5)), 1.5 + 0j))
        self.rejects(complex, ['1j', True], [pmt.intern('x')])
        self.check(bytes, b'\x00\x01\xff', pmt.is_u8vector)
        self.check(bytes, b'', pmt.is_u8vector)
        self.check(bytes, bytearray(b'ab'), pmt.is_u8vector, back=b'ab')
        self.rejects(bytes, ['ab', [1, 2]], [pmt.intern('ab'), pmt.init_f32vector(1, [1.0])])

    def test_005_none_is_a_marker(self):
        p = gr.tag_key('k', None).to_pmt(None)
        self.assertTrue(pmt.is_null(p))
        self.assertIsNone(gr.tag_key('k', None).to_python(pmt.PMT_NIL))
        self.rejects(None, [True, 0, ''], [pmt.PMT_T, pmt.PMT_F, pmt.from_long(0)])

    def test_006_numpy_integers(self):
        self.check(np.uint64, 5, pmt.is_uint64)
        self.check(np.uint64, 2 ** 64 - 1, pmt.is_uint64)
        self.assertEqual(gr.tag_key('k', np.uint64).to_python(pmt.from_long(5)), 5)
        self.rejects(np.uint64, [-1, 2 ** 64, 1.0], [pmt.from_long(-1), pmt.from_double(1.0)])
        self.check(np.int8, -128, pmt.is_integer)
        self.rejects(np.int8, [128], [pmt.from_long(128)])

    def test_007_arrays(self):
        def same(a, b):
            return a.dtype == b.dtype and np.array_equal(a, b)
        taps = np.arange(4, dtype=np.complex64)
        self.check(np.ndarray, taps, pmt.is_c32vector, same=same)
        self.check(np.ndarray, np.arange(3, dtype=np.float32), pmt.is_f32vector, same=same)
        self.rejects(np.ndarray, [[1, 2], (1, 2), np.zeros((2, 2), np.float32)], [pmt.to_pmt([1, 2])])
        try:
            import numpy.typing
        except ImportError:
            # numpy before 1.21
            return
        of_complex = numpy.typing.NDArray[np.complex64]
        self.check(of_complex, taps, pmt.is_c32vector, same=same)
        self.rejects(of_complex, [np.arange(3, dtype=np.float32), np.arange(3, dtype=np.complex128)],
                     [pmt.init_f32vector(1, [1.0])])

    def test_008_tuples(self):
        p = self.check(typing.Tuple[int, float], (3, 0.5), pmt.is_tuple)
        self.assertTrue(pmt.is_integer(pmt.tuple_ref(p, 0)) and pmt.is_real(pmt.tuple_ref(p, 1)))
        # the items are converted as their types say
        p = gr.tag_key('k', typing.Tuple[int, float]).to_pmt((3, 1))
        self.assertTrue(pmt.is_real(pmt.tuple_ref(p, 1)))
        self.rejects(typing.Tuple[int, float], [(3,), (3, 0.5, 1), (0.5, 3), [3, 0.5], 3],
                     [pmt.make_tuple(pmt.from_long(1)), pmt.to_pmt([3, 0.5]),
                      pmt.make_tuple(pmt.intern('a'), pmt.from_double(1.0))])
        self.check(typing.Tuple[int, ...], (1, 2, 3), pmt.is_tuple)
        self.check(typing.Tuple[int, ...], (), pmt.is_tuple)
        self.rejects(typing.Tuple[int, ...], [(1, 'a')], [pmt.make_tuple(pmt.intern('a'))])

    def test_009_namedtuple(self):
        p = self.check(Peak, Peak(12, -3.5), pmt.is_tuple)
        self.assertTrue(pmt.equal(p, pmt.make_tuple(pmt.from_long(12), pmt.from_double(-3.5))))
        read = PEAK.to_python(p)
        self.assertEqual((read.bin, read.power), (12, -3.5))
        # a tuple will do where it is written
        self.assertTrue(pmt.equal(PEAK.to_pmt((12, -3.5)), p))
        self.rejects(Peak, [(12,), ('a', 1.0)], [pmt.make_tuple(pmt.from_long(12))])

    def test_010_any_and_pmt(self):
        any_key = gr.tag_key('k')
        self.assertTrue(pmt.equal(any_key.to_pmt({'a': 1}), pmt.to_pmt({'a': 1})))
        self.assertEqual(any_key.to_python(pmt.to_pmt({'a': 1})), {'a': 1})
        self.assertEqual(any_key.to_python(pmt.from_long(3)), 3)
        self.assertEqual(gr.tag_key('k', object), any_key)
        # as elsewhere, None is no value of a tag: there is the type None for that
        self.rejects(typing.Any, [None, object()])
        raw = gr.tag_key('k', pmt.pmt_base)
        p = pmt.to_pmt({'a': 1})
        self.assertIs(raw.to_pmt(p), p)
        self.assertIs(raw.to_python(p), p)
        self.rejects(pmt.pmt_base, [1, 'a'])

    def test_011_message_says_what_it_was(self):
        with self.assertRaises(TypeError) as caught:
            PACKET_LEN.to_pmt('64')
        self.assertEqual(str(caught.exception), "the value of a tag 'packet_len' is int, not str '64'")
        with self.assertRaises(TypeError) as caught:
            PACKET_LEN.to_python(pmt.intern('64'))
        self.assertEqual(str(caught.exception),
                         "the value of a tag 'packet_len' is int, not the symbol PMT 64")


class test_time_tag(gr_unittest.TestCase):

    def test_001_fields_and_float(self):
        t = gr.time_tag(1700000000, 0.25)
        self.assertEqual((t.full_secs, t.frac_secs), (1700000000, 0.25))
        self.assertEqual(t, (1700000000, 0.25))
        self.assertEqual(float(t), 1700000000.25)
        self.assertEqual(gr.time_tag(3), (3, 0.0))
        self.assertEqual(gr.time_tag.from_float(2.5), gr.time_tag(2, 0.5))
        self.assertIs(gr.tag_keys.time_tag, gr.time_tag)

    def test_002_after(self):
        self.assertEqual(gr.time_tag(1, 0.75).after(1.5), gr.time_tag(3, 0.25))
        self.assertEqual(gr.time_tag(1, 0.25).after(-0.5), gr.time_tag(0, 0.75))
        self.assertEqual(gr.time_tag(1700000000, 0.5).after(0), gr.time_tag(1700000000, 0.5))
        # the fraction is kept apart from the many whole seconds
        t = gr.time_tag(1700000000, 0.0).after(1e-9)
        self.assertEqual(t.full_secs, 1700000000)
        self.assertAlmostEqual(t.frac_secs, 1e-9, places=15)

    def test_003_pmt_is_what_the_radio_blocks_write(self):
        # pmt::make_tuple(pmt::from_uint64(full_secs), pmt::from_double(frac_secs))
        key = gr.tag_keys.RX_TIME
        for value in (gr.time_tag(1700000000, 0.25), (1700000000, 0.25)):
            p = key.to_pmt(value)
            self.assertTrue(pmt.is_tuple(p))
            self.assertEqual(pmt.length(p), 2)
            self.assertTrue(pmt.is_uint64(pmt.tuple_ref(p, 0)))
            self.assertTrue(pmt.is_real(pmt.tuple_ref(p, 1)))
            self.assertEqual(pmt.to_uint64(pmt.tuple_ref(p, 0)), 1700000000)
            self.assertEqual(pmt.to_double(pmt.tuple_ref(p, 1)), 0.25)
        p = key.to_pmt((5, 0))
        self.assertTrue(pmt.is_real(pmt.tuple_ref(p, 1)))
        read = key.to_python(pmt.make_tuple(pmt.from_uint64(2 ** 63), pmt.from_double(0.5)))
        self.assertIsInstance(read, gr.time_tag)
        self.assertEqual(read, (2 ** 63, 0.5))
        # whole seconds as an integer PMT are what pmt::to_uint64() also reads
        self.assertEqual(key.to_python(pmt.to_pmt((7, 0.5))), gr.time_tag(7, 0.5))

    def test_004_what_is_no_time(self):
        key = gr.tag_keys.RX_TIME
        for value in ((1.5, 0.0), (-1, 0.5), (1, 2, 3), (1,), 1700000000.25, (2 ** 64, 0.0), (True, 0.0),
                      (1, '0.5')):
            with self.assertRaisesRegex(TypeError, "the value of a tag 'rx_time' is gr.time_tag, not"):
                key.to_pmt(value)
        for p in (pmt.from_double(1.5), pmt.make_tuple(pmt.from_double(1.0), pmt.from_double(0.5)),
                  pmt.make_tuple(pmt.from_long(-1), pmt.from_double(0.5)),
                  pmt.make_tuple(pmt.from_uint64(1), pmt.from_long(0)),
                  pmt.cons(pmt.from_uint64(1), pmt.from_double(0.5))):
            with self.assertRaisesRegex(TypeError, "the value of a tag 'rx_time' is gr.time_tag, not"):
                key.to_python(p)


class test_standard_keys(gr_unittest.TestCase):

    def test_001_names_and_types(self):
        keys = gr.tag_keys
        expected = {
            'RX_TIME': ('rx_time', gr.time_tag), 'RX_RATE': ('rx_rate', float),
            'RX_FREQ': ('rx_freq', float), 'RX_EOB': ('rx_eob', bool),
            'TX_TIME': ('tx_time', gr.time_tag), 'TX_SOB': ('tx_sob', bool),
            'TX_EOB': ('tx_eob', bool), 'TX_FREQ': ('tx_freq', float),
            'PACKET_LEN': ('packet_len', int),
            'SQUELCH_SOB': ('squelch_sob', None), 'SQUELCH_EOB': ('squelch_eob', None),
            'TIME_EST': ('time_est', float), 'PHASE_EST': ('phase_est', float),
            'AMP_EST': ('amp_est', float), 'CORR_EST': ('corr_est', float),
            'CORR_START': ('corr_start', float),
        }
        for constant, (name, tp) in expected.items():
            key = getattr(keys, constant)
            self.assertIsInstance(key, gr.tag_key)
            self.assertEqual((key.name, key.type), (name, tp), constant)
        self.assertEqual(sorted(keys.__all__), sorted(list(expected) + ['tag_key', 'time_tag']))

    def test_002_as_the_cpp_blocks_write_them(self):
        keys = gr.tag_keys
        # usrp_source: rx_rate and rx_freq are pmt::from_double()
        self.assertEqual(keys.RX_FREQ.to_python(pmt.from_double(915e6)), 915e6)
        # pdu_to_stream: tx_sob is pmt::PMT_T; usrp_sink reads it with pmt::to_bool()
        self.assertIs(keys.TX_SOB.to_python(pmt.PMT_T), True)
        self.assertTrue(pmt.eq(keys.TX_EOB.to_pmt(True), pmt.PMT_T))
        # tagged_stream_block: the length tag is pmt::from_long()
        self.assertEqual(keys.PACKET_LEN.to_python(pmt.from_long(64)), 64)
        # squelch_base: squelch_sob is pmt::PMT_NIL
        self.assertIsNone(keys.SQUELCH_SOB.to_python(pmt.PMT_NIL))


class test_keys_in_work(gr_unittest.TestCase):

    def test_001_written_and_read_with_keys(self):
        taps = np.arange(3, dtype=np.complex64)

        def write(blk):
            blk.add_tag(0, 1, PACKET_LEN, 64)
            blk.add_tag(0, 2, FREQ, 915000000)
            blk.add_tag(0, 3, gr.tag_keys.RX_TIME, gr.time_tag(1700000000, 0.25))
            blk.add_tag(0, 4, MARK, None)
            blk.add_tag(0, 5, PAIR, (3, 0.5))
            blk.add_tag(0, 6, TAPS, taps)
            blk.add_tag(0, 7, PEAK, Peak(12, -3.5), 'me')
            blk.add_tag(0, 8, PACKET_LEN, 65)

        def read(blk):
            return [(key.name, tag.index, tag.offset, tag.key, tag.value, type(tag))
                    for key in (PACKET_LEN, FREQ, gr.tag_keys.RX_TIME, MARK, PAIR, TAPS, PEAK)
                    for tag in blk.tags(0, key=key)]

        src, snk = run(write, read)
        self.assertIsNone(src.error)
        self.assertIsNone(snk.error)
        seen = {}
        for name, index, offset, key, value, tag_type in snk.seen:
            self.assertEqual(name, key)
            self.assertIs(tag_type, gr.TypedWorkTag)
            seen.setdefault(name, []).append((offset, value))
        self.assertEqual(seen['packet_len'], [(1, 64), (8, 65)])
        self.assertTrue(is_exactly(seen['packet_len'][0][1], 64))
        self.assertTrue(is_exactly(seen['freq'][0][1], 915e6))
        self.assertEqual(seen['rx_time'], [(3, gr.time_tag(1700000000, 0.25))])
        self.assertIsInstance(seen['rx_time'][0][1], gr.time_tag)
        self.assertEqual(seen['mark'], [(4, None)])
        self.assertEqual(seen['pair'], [(5, (3, 0.5))])
        self.assertEqual(seen['taps'][0][0], 6)
        self.assertEqual(seen['taps'][0][1].dtype, np.complex64)
        self.assertTrue(np.array_equal(seen['taps'][0][1], taps))
        self.assertEqual(seen['peak'], [(7, Peak(12, -3.5))])
        self.assertIsInstance(seen['peak'][0][1], Peak)

    def test_002_same_tags_as_with_the_name(self):
        def write(blk):
            blk.add_tag(0, 10, PACKET_LEN, 64)
            blk.add_tag(0, 20, 'packet_len', 32)
            blk.add_tag(0, 30, 'other', 1)

        def read(blk):
            typed = blk.tags(0, key=PACKET_LEN)
            named = blk.tags(0, key='packet_len')
            return [([(t.index, t.offset, t.key, t.value, t.srcid) for t in typed],
                     [(t.index, t.offset, t.key, t.value, t.srcid) for t in named],
                     [type(t) for t in named],
                     [(pmt.to_python(t.pmt_value), pmt.to_python(t.pmt_key), t.tag.offset) for t in typed],
                     [isinstance(t, gr.WorkTag) for t in typed])]

        src, snk = run(write, read)
        self.assertIsNone(snk.error)
        typed = sum([s[0] for s in snk.seen], [])
        named = sum([s[1] for s in snk.seen], [])
        self.assertEqual(typed, named)
        self.assertEqual(typed, [(10, 10, 'packet_len', 64, False), (20, 20, 'packet_len', 32, False)])
        self.assertEqual(set(sum([s[2] for s in snk.seen], [])), {gr.WorkTag})
        self.assertEqual(sum([s[3] for s in snk.seen], []), [(64, 'packet_len', 10), (32, 'packet_len', 20)])
        self.assertEqual(set(sum([s[4] for s in snk.seen], [])), {True})

    def test_003_the_pmts_are_what_the_types_say(self):
        def write(blk):
            blk.add_tag(0, 1, FREQ, 915000000)
            blk.add_tag(0, 2, gr.tag_keys.RX_TIME, (5, 0))
            blk.add_tag(0, 3, gr.tag_keys.TX_SOB, True)

        def read(blk):
            return [(pmt.to_python(tag.key), tag.value) for tag in blk.get_tags_in_window(0, 0, NITEMS)]

        src, snk = run(write, read)
        self.assertIsNone(src.error)
        raw = dict(snk.seen)
        self.assertTrue(pmt.is_real(raw['freq']))
        self.assertTrue(pmt.is_uint64(pmt.tuple_ref(raw['rx_time'], 0)))
        self.assertTrue(pmt.is_real(pmt.tuple_ref(raw['rx_time'], 1)))
        self.assertTrue(pmt.eq(raw['tx_sob'], pmt.PMT_T))

    def test_004_add_tag_checks_the_value(self):
        def write(blk):
            blk.add_tag(0, 1, PACKET_LEN, 64)
            blk.add_tag(0, 2, PACKET_LEN, '64')
            blk.add_tag(0, 3, PACKET_LEN, 66)

        src, snk = run(write, lambda blk: [(t.offset, t.value) for t in blk.tags(0)])
        self.assertIsInstance(src.error, TypeError)
        self.assertEqual(str(src.error), "add_tag(): block 'key_source', output 0: the value of a tag "
                                         "'packet_len' is int, not str '64'")
        # the tag was not added, and work() went no further
        self.assertEqual(snk.seen, [(1, 64)])

    def test_005_add_tag_checks_what_a_str_key_would_take(self):
        errors = []

        def write(blk):
            for key, value in ((PACKET_LEN, True), (PACKET_LEN, 64.0), (FREQ, '915e6'), (MARK, True),
                               (gr.tag_keys.TX_SOB, 1), (gr.tag_keys.RX_TIME, 1700000000.25),
                               (PAIR, (0.5, 3)), (TAPS, [1, 2]), (PACKET_LEN, None),
                               (PACKET_LEN, pmt.intern('64'))):
                try:
                    blk.add_tag(0, 1, key, value)
                    errors.append(None)
                except TypeError as e:
                    errors.append(str(e))

        src, snk = run(write, lambda blk: blk.tags(0))
        self.assertIsNone(src.error)
        self.assertEqual(len(errors), 10)
        for error in errors:
            self.assertRegex(error, r"^add_tag\(\): block 'key_source', output 0: the value of a tag '\w+' is ")
        self.assertRegex(errors[-1], "is int, not the symbol PMT 64$")
        self.assertEqual(snk.seen, [])

    def test_006_a_pmt_of_the_type_is_taken(self):
        def write(blk):
            blk.add_tag(0, 1, PACKET_LEN, pmt.from_long(64))
            blk.add_tag(0, 2, gr.tag_key('raw', pmt.pmt_base), pmt.to_pmt({'a': 1}))
            blk.add_tag(0, 3, gr.tag_key('any'), {'a': 1})

        def read(blk):
            return [(t.key, t.value) for t in blk.tags(0)]

        src, snk = run(write, read)
        self.assertIsNone(src.error)
        self.assertEqual(snk.seen, [('packet_len', 64), ('raw', {'a': 1}), ('any', {'a': 1})])

    def test_007_value_of_another_type_on_the_stream(self):
        # some other block writes 'packet_len' as it likes
        def write(blk):
            blk.add_tag(0, 1, 'packet_len', 64)
            blk.add_tag(0, 2, 'packet_len', '64')
            blk.add_tag(0, 3, 'packet_len', 66)

        src, snk = run(write, lambda blk: blk.tags(0, key=PACKET_LEN))
        self.assertIsInstance(snk.error, TypeError)
        self.assertEqual(
            str(snk.error),
            "tags(): block 'key_sink', input 0: the value of a tag 'packet_len' is int, not the "
            "symbol PMT 64, at offset 2; read it with key='packet_len', or leave such tags out "
            "with mismatch='skip'")
        self.assertEqual(snk.seen, [])

    def test_008_skip_and_read_as_it_is(self):
        def write(blk):
            blk.add_tag(0, 1, 'packet_len', 64)
            blk.add_tag(0, 2, 'packet_len', '64')
            blk.add_tag(0, 3, 'packet_len', 66)

        def read(blk):
            skipped = [(t.offset, t.value) for t in blk.tags(0, key=PACKET_LEN, mismatch='skip')]
            named = [(t.offset, t.value) for t in blk.tags(0, key=PACKET_LEN.name)]
            return [(skipped, named)] if named else []

        src, snk = run(write, read)
        self.assertIsNone(snk.error)
        self.assertEqual(sum([s[0] for s in snk.seen], []), [(1, 64), (3, 66)])
        self.assertEqual(sum([s[1] for s in snk.seen], []), [(1, 64), (2, '64'), (3, 66)])

    def test_009_mismatch_is_raise_or_skip(self):
        src, snk = run(lambda blk: None, lambda blk: blk.tags(0, key=PACKET_LEN, mismatch='ignore'))
        self.assertIsInstance(snk.error, ValueError)
        self.assertEqual(str(snk.error), "tags(): mismatch is 'raise' or 'skip', not 'ignore'")

    def test_010_untyped_key_reads_anything(self):
        def write(blk):
            blk.add_tag(0, 1, 'x', 64)
            blk.add_tag(0, 2, 'x', '64')

        src, snk = run(write, lambda blk: [t.value for t in blk.tags(0, key=gr.tag_key('x'))])
        self.assertIsNone(snk.error)
        self.assertEqual(snk.seen, [64, '64'])

    def test_011_names_work_as_before(self):
        def write(blk):
            blk.add_tag(0, 1, 'packet_len', '64')
            blk.add_tag(0, 2, pmt.intern('packet_len'), pmt.from_long(3))
            blk.add_item_tag(0, 3, 'packet_len', 2.5)

        def read(blk):
            return [(type(t), t.offset, t.value) for t in blk.tags(0, 'packet_len')]

        src, snk = run(write, read)
        self.assertIsNone(src.error)
        self.assertEqual(snk.seen, [(gr.WorkTag, 1, '64'), (gr.WorkTag, 2, 3), (gr.WorkTag, 3, 2.5)])


class test_keys_in_block_methods(gr_unittest.TestCase):

    def test_001_add_item_tag(self):
        errors = []

        def write(blk):
            blk.add_item_tag(0, 1, PACKET_LEN, 64)
            blk.add_item_tag(0, 2, FREQ, 915000000, 'me')
            blk.add_item_tag(which_output=0, abs_offset=3, key=gr.tag_keys.RX_TIME, value=(5, 0.5))
            blk.add_item_tag(0, 4, MARK, None)
            blk.add_item_tag(0, 5, PACKET_LEN, pmt.from_long(7))
            for key, value in ((PACKET_LEN, '64'), (MARK, 1), (PACKET_LEN, pmt.intern('64')),
                               (PACKET_LEN, None)):
                try:
                    blk.add_item_tag(0, 6, key, value)
                except TypeError as e:
                    errors.append(str(e))

        def read(blk):
            return [(t.offset, pmt.to_python(t.key), t.value, pmt.to_python(t.srcid))
                    for t in blk.get_tags_in_window(0, 0, NITEMS)]

        src, snk = run(write, read)
        self.assertIsNone(src.error)
        self.assertEqual(
            errors,
            ["add_item_tag(): block 'key_source': the value of a tag 'packet_len' is int, not str '64'",
             "add_item_tag(): block 'key_source': the value of a tag 'mark' is None, not int 1",
             "add_item_tag(): block 'key_source': the value of a tag 'packet_len' is int, not the "
             "symbol PMT 64",
             "add_item_tag(): block 'key_source': the value of a tag 'packet_len' is int, not "
             "NoneType None"])
        seen = sorted(snk.seen, key=lambda t: t[0])
        self.assertEqual([(t[0], t[1], t[3]) for t in seen],
                         [(1, 'packet_len', False), (2, 'freq', 'me'), (3, 'rx_time', False),
                          (4, 'mark', False), (5, 'packet_len', False)])
        self.assertTrue(pmt.is_real(seen[1][2]))
        self.assertTrue(pmt.is_uint64(pmt.tuple_ref(seen[2][2], 0)))
        self.assertTrue(pmt.is_null(seen[3][2]))

    def test_002_get_tags(self):
        def write(blk):
            blk.add_tag(0, 1, PACKET_LEN, 64)
            blk.add_tag(0, 2, FREQ, 1.5)
            blk.add_tag(0, 3, 'packet_len', 'not an int')

        def read(blk):
            start = blk.nitems_read(0)
            in_range = blk.get_tags_in_range(0, start, start + NITEMS, PACKET_LEN)
            by_name = blk.get_tags_in_range(which_input=0, abs_start=start, abs_end=start + NITEMS,
                                            key=PACKET_LEN)
            in_window = blk.get_tags_in_window(0, 0, NITEMS, PACKET_LEN)
            return [[sorted((t.offset, pmt.to_python(t.value)) for t in tags)
                     for tags in (in_range, by_name, in_window)]]

        src, snk = run(write, read)
        self.assertIsNone(snk.error)
        # the tags with the key, as they are: gr.tag_t, of which nothing is checked
        expected = [(1, 64), (3, 'not an int')]
        self.assertEqual(snk.seen[0], [expected, expected, expected])

    def test_003_what_is_no_key_is_still_a_type_error(self):
        errors = []

        def write(blk):
            for call in (lambda: blk.add_item_tag(0, 1, object(), 1),
                         lambda: blk.add_item_tag(0, 1, 5, 1),
                         lambda: blk.get_tags_in_range(0, 0, 10, object()),
                         lambda: blk.message_port_register_in(PACKET_LEN)):
                try:
                    call()
                    errors.append(None)
                except TypeError as e:
                    errors.append(str(e))

        src, snk = run(write, lambda blk: [])
        self.assertIsNone(src.error)
        self.assertEqual(len(errors), 4)
        for error in errors:
            self.assertRegex(error, "incompatible function arguments")

    def test_004_tag_t(self):
        tag = gr.tag_t(10, FREQ, 915000000)
        self.assertEqual(tag.offset, 10)
        self.assertTrue(pmt.eq(tag.key, pmt.intern('freq')))
        self.assertTrue(pmt.is_real(tag.value))
        tag = gr.tag_t(offset=3, key=gr.tag_keys.RX_TIME, value=gr.time_tag(5, 0.5), srcid='me')
        self.assertTrue(pmt.is_uint64(pmt.tuple_ref(tag.value, 0)))
        self.assertEqual(gr.tag_keys.RX_TIME.to_python(tag.value), (5, 0.5))
        # no value given: the null PMT, as for a key that is a str
        self.assertTrue(pmt.is_null(gr.tag_t(key=PACKET_LEN).value))
        with self.assertRaises(TypeError) as caught:
            gr.tag_t(10, PACKET_LEN, '64')
        self.assertEqual(str(caught.exception),
                         "tag_t(): the value of a tag 'packet_len' is int, not str '64'")
        tag = gr.tag_t()
        tag.key = PACKET_LEN
        self.assertTrue(pmt.eq(tag.key, pmt.intern('packet_len')))


if __name__ == '__main__':
    gr_unittest.main()
