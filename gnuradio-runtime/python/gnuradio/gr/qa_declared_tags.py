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
in_tags and out_tags of the blocks written in Python: the stream tags a
block says it needs and emits, gr.tag_info() and gr.check_tags().
"""

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

NITEMS = 100
PACKET_LEN = gr.tag_keys.PACKET_LEN
RX_TIME = gr.tag_keys.RX_TIME
BURST = gr.tag_key('burst_start', bool)


class source(gr.sync_block):
    """ NITEMS items in one call of work(), in which write(self) adds the tags """

    def __init__(self, write=None, noutputs=1, **tags):
        gr.sync_block.__init__(self, "tags_source", None, [np.float32] * noutputs, **tags)
        self.write = write
        self.error = None

    def work(self, input_items, output_items):
        if self.nitems_written(0) >= NITEMS:
            return -1
        for out in output_items:
            out[:NITEMS] = 0
        try:
            if self.write is not None:
                self.write(self)
        except Exception as e:
            self.error = e
        return NITEMS


class copy(gr.sync_block):
    def __init__(self, name="tags_copy", nports=1, **tags):
        gr.sync_block.__init__(self, name, [np.float32] * nports, [np.float32] * nports, **tags)

    def work(self, input_items, output_items):
        for out, items in zip(output_items, input_items):
            out[:] = items
        return len(output_items[0])


class sink(gr.sync_block):
    """ Keeps what read(self) gives in every call of work() """

    def __init__(self, read=None, ninputs=1, **tags):
        gr.sync_block.__init__(self, "tags_sink", [np.float32] * ninputs, None, **tags)
        self.read = read
        self.seen = []
        self.error = None

    def work(self, input_items, output_items):
        try:
            if self.read is not None:
                self.seen += self.read(self)
        except Exception as e:
            self.error = e
        return len(input_items[0])


class inner(gr.hier_block2):
    """ A hierarchical block around a copy block that declares its tags """

    def __init__(self, **tags):
        gr.hier_block2.__init__(self, "tags_inner", gr.io_signature(1, 1, gr.sizeof_float),
                                gr.io_signature(1, 1, gr.sizeof_float))
        self.copy = copy("tags_inner_copy", **tags)
        self.connect(self, self.copy, self)


def run(*blocks):
    tb = gr.top_block()
    tb.connect(*blocks)
    tb.run()
    return tb


def errors_of(calls):
    """ None, or (type, message) of what each call raises """
    found = []
    for call in calls:
        try:
            call()
            found.append(None)
        except Exception as e:
            found.append((type(e), str(e)))
    return found


class test_declaring(gr_unittest.TestCase):

    def test_001_nothing_declared(self):
        for block in (copy(), gr.top_block(), inner()):
            info = gr.tag_info(block)
            self.assertIsNone(info.emits)
            self.assertIsNone(info.needs)
            self.assertIsNone(info.emits_on(0))
            self.assertIsNone(info.needs_on(0))
            self.assertFalse(info.declared)
            self.assertFalse(info)
        self.assertEqual(repr(gr.tag_info(copy())),
                         "<gr.tag_info of 'tags_copy': needs unknown, emits unknown>")
        # a block of the C++ library says nothing either
        self.assertFalse(gr.tag_info(copy().to_basic_block()).declared)

    def test_002_mapping_and_list(self):
        block = copy(in_tags={'packet_len': int}, out_tags=[BURST, RX_TIME])
        info = gr.tag_info(block)
        self.assertTrue(info.declared)
        self.assertEqual([(d.name, d.type, d.port, d.direction, d.required) for d in info.needs],
                         [('packet_len', int, None, 'in', True)])
        self.assertEqual([(d.key, d.port, d.direction) for d in info.emits],
                         [(BURST, None, 'out'), (RX_TIME, None, 'out')])
        # a name and a type are the gr.tag_key of the two
        self.assertEqual(info.needs[0].key, PACKET_LEN)
        self.assertEqual(sorted(info.emits_on(0)), ['burst_start', 'rx_time'])
        self.assertEqual(info.emits_on(3)['rx_time'].key, RX_TIME)
        self.assertEqual(repr(info), "<gr.tag_info of 'tags_copy': needs [packet_len: int], "
                                     "emits [burst_start: bool, rx_time: gr.time_tag]>")
        self.assertEqual(repr(info.emits[0]), "<tag 'burst_start' on all outputs: bool>")
        self.assertEqual(repr(info.needs[0]), "<tag 'packet_len' at all inputs: int>")

    def test_003_only_one_side_and_nothing(self):
        info = gr.tag_info(copy(out_tags=[]))
        self.assertTrue(info.declared)
        self.assertEqual(info.emits, ())
        self.assertEqual(info.emits_on(0), {})
        self.assertIsNone(info.needs)
        info = gr.tag_info(copy(in_tags={}))
        self.assertEqual(info.needs, ())
        self.assertIsNone(info.emits)
        self.assertEqual(gr.tag_info(copy(out_tags=PACKET_LEN)).emits[0].key, PACKET_LEN)

    def test_004_per_port(self):
        block = copy(nports=3, out_tags={0: {'burst_start': bool}, 2: [RX_TIME, PACKET_LEN]})
        info = gr.tag_info(block)
        self.assertEqual([(d.name, d.port) for d in info.emits],
                         [('burst_start', 0), ('rx_time', 2), ('packet_len', 2)])
        self.assertEqual(sorted(info.emits_on(2)), ['packet_len', 'rx_time'])
        # nothing for a port that was left out
        self.assertEqual(info.emits_on(1), {})
        self.assertEqual(repr(info.emits[0]), "<tag 'burst_start' on output 0: bool>")

    def test_005_optional(self):
        block = copy(in_tags=[PACKET_LEN, gr.optional_tag(RX_TIME), gr.optional_tag('rx_freq', float)])
        self.assertEqual([(d.name, d.type, d.required) for d in gr.tag_info(block).needs],
                         [('packet_len', int, True), ('rx_time', gr.time_tag, False),
                          ('rx_freq', float, False)])
        self.assertEqual(repr(gr.tag_info(block).needs[1]),
                         "<tag 'rx_time' at all inputs: gr.time_tag, optional>")
        self.assertEqual(repr(gr.optional_tag(RX_TIME)),
                         "gr.optional_tag(gr.tag_key('rx_time', gr.time_tag))")

    def test_006_what_is_no_declaration(self):
        for bad, error, message in (
                (['packet_len'], TypeError, "in_tags: a list of gr.tag_key, not of 'packet_len'"),
                ({'a': 'int'}, TypeError, "in_tags: gr.tag_key\\('a'\\): 'int' is no type"),
                ({'a': PACKET_LEN}, TypeError, "in_tags: 'a' is given a type"),
                ({'a': int, 0: [PACKET_LEN]}, TypeError, "in_tags: the name of a key is a str, not 0"),
                (5, TypeError, "in_tags is a mapping of names to types or a list of gr.tag_key, not 5"),
                ([PACKET_LEN, gr.tag_key('packet_len', str)], TypeError,
                 "in_tags: the tag 'packet_len' is declared as int and as str"),
                ({-1: [PACKET_LEN]}, ValueError, "in_tags: there is no input -1"),
                ({1: ['x']}, TypeError, "in_tags\\[1\\]: a list of gr.tag_key, not of 'x'")):
            with self.assertRaisesRegex(error, message):
                copy(in_tags=bad)
        with self.assertRaisesRegex(TypeError, "out_tags: gr.optional_tag\\(\\) is for in_tags"):
            copy(out_tags=[gr.optional_tag(PACKET_LEN)])
        with self.assertRaisesRegex(TypeError, "a gr.tag_key or the name of a key"):
            gr.optional_tag(5)
        # they are named, and not given by position
        with self.assertRaises(TypeError):
            gr.sync_block("x", None, None, [PACKET_LEN])

    def test_007_what_was_declared_cant_be_changed(self):
        info = gr.tag_info(copy(out_tags=[BURST]))
        with self.assertRaises(AttributeError):
            info.emits = ()
        with self.assertRaises(AttributeError):
            info.emits[0].port = 1
        self.assertEqual(info.emits[0], gr.tag_info(copy(out_tags=[BURST])).emits[0])
        self.assertEqual(len({info.emits[0], gr.tag_info(copy(out_tags={'burst_start': bool})).emits[0]}), 1)

    def test_008_all_kinds_of_block(self):
        tags = dict(in_tags=[PACKET_LEN], out_tags=[BURST])
        blocks = [gr.basic_block("b", [np.float32], [np.float32], **tags),
                  gr.sync_block("s", [np.float32], [np.float32], **tags),
                  gr.decim_block("d", [np.float32], [np.float32], 2, **tags),
                  gr.interp_block("i", [np.float32], [np.float32], 2, **tags)]
        for block in blocks:
            info = gr.tag_info(block)
            self.assertEqual([d.key for d in info.needs], [PACKET_LEN])
            self.assertEqual([d.key for d in info.emits], [BURST])


class test_declared_in_work(gr_unittest.TestCase):

    def test_001_only_what_was_declared_is_added(self):
        found = []

        def write(blk):
            found.extend(errors_of([
                lambda: blk.add_tag(0, 1, 'packet_len', 64),
                lambda: blk.add_tag(0, 2, PACKET_LEN, 65),
                lambda: blk.add_tag(0, 3, pmt.intern('packet_len'), 66),
                lambda: blk.add_tag(0, 4, 'packet_len', pmt.from_long(67)),
                lambda: blk.add_tag(0, 9, 'other', 1),
                lambda: blk.add_tag(0, 9, gr.tag_key('other', int), 1),
                lambda: blk.add_tag(0, 9, 'packet_len', '64'),
                lambda: blk.add_tag(0, 9, gr.tag_key('packet_len', float), 64.0),
                lambda: blk.add_tag(0, 9, 'packet_len', pmt.intern('64'))]))

        src = source(write, out_tags={'packet_len': int})
        snk = sink(lambda blk: [(t.offset, t.key, t.value) for t in blk.tags(0)])
        run(src, snk)
        self.assertIsNone(src.error)
        self.assertEqual(found[:4], [None] * 4)
        where = "add_tag(): block 'tags_source', output 0: "
        self.assertEqual(found[4:], [
            (ValueError, where + "a tag 'other' is not among the tags that the block declared for "
                                 "this output with out_tags: 'packet_len'"),
            (ValueError, where + "a tag 'other' is not among the tags that the block declared for "
                                 "this output with out_tags: 'packet_len'"),
            (TypeError, where + "the value of a tag 'packet_len' is int, not str '64'"),
            (TypeError, where + "the value of a tag 'packet_len' was declared with out_tags to be "
                                "int, and the key given says float"),
            (TypeError, where + "the value of a tag 'packet_len' is int, not the symbol PMT 64")])
        self.assertEqual(snk.seen, [(1, 'packet_len', 64), (2, 'packet_len', 65),
                                    (3, 'packet_len', 66), (4, 'packet_len', 67)])

    def test_002_value_is_converted_as_declared(self):
        src = source(lambda blk: [blk.add_tag(0, 1, 'rx_freq', 915000000), blk.add_tag(0, 2, 'rx_time', (5, 0))],
                     out_tags=[gr.tag_keys.RX_FREQ, RX_TIME])
        snk = sink(lambda blk: [(pmt.to_python(t.key), t.value) for t in blk.get_tags_in_window(0, 0, NITEMS)])
        run(src, snk)
        self.assertIsNone(src.error)
        raw = dict(snk.seen)
        self.assertTrue(pmt.is_real(raw['rx_freq']))
        self.assertTrue(pmt.is_uint64(pmt.tuple_ref(raw['rx_time'], 0)))

    def test_003_add_item_tag_is_checked_too(self):
        found = []

        def write(blk):
            found.extend(errors_of([
                lambda: blk.add_item_tag(0, 1, 'packet_len', 64),
                lambda: blk.add_item_tag(0, 2, PACKET_LEN, 65, 'me'),
                lambda: blk.add_item_tag(which_output=0, abs_offset=3, key='packet_len', value=66),
                lambda: blk.add_item_tag(0, gr.tag_t(4, 'packet_len', 67)),
                lambda: blk.add_item_tag(0, 9, 'other', 1),
                lambda: blk.add_item_tag(0, 9, 'packet_len', '64'),
                lambda: blk.add_item_tag(0, gr.tag_t(9, 'other', 1)),
                lambda: blk.add_item_tag(0, gr.tag_t(9, 'packet_len', '64')),
                lambda: blk.add_item_tag(0, 9)]))

        src = source(write, out_tags=[PACKET_LEN])
        snk = sink(lambda blk: [(t.offset, t.value) for t in blk.tags(0)])
        run(src, snk)
        self.assertIsNone(src.error)
        self.assertEqual(found[:4], [None] * 4)
        self.assertEqual([error[0] for error in found[4:]],
                         [ValueError, TypeError, ValueError, TypeError, TypeError])
        where = "add_item_tag(): block 'tags_source', output 0: "
        self.assertEqual(found[4][1], where + "a tag 'other' is not among the tags that the block "
                                              "declared for this output with out_tags: 'packet_len'")
        self.assertEqual(found[5][1], where + "the value of a tag 'packet_len' is int, not str '64'")
        self.assertEqual(found[7][1], where + "the value of a tag 'packet_len' is int, not the symbol "
                                              "PMT 64")
        # what was no call before is none now
        self.assertRegex(found[8][1], "incompatible function arguments")
        self.assertEqual(snk.seen, [(1, 64), (2, 65), (3, 66), (4, 67)])

    def test_004_per_port(self):
        found = []

        def write(blk):
            found.extend(errors_of([
                lambda: blk.add_tag(0, 1, 'burst_start', True),
                lambda: blk.add_tag(1, 1, 'packet_len', 64),
                lambda: blk.add_tag(1, 2, 'burst_start', True),
                lambda: blk.add_tag(0, 2, 'packet_len', 64),
                lambda: blk.add_tag(2, 2, 'packet_len', 64)]))

        src = source(write, noutputs=3, out_tags={0: [BURST], 1: [PACKET_LEN]})
        snk = sink(lambda blk: [(port, t.offset, t.key) for port in range(3) for t in blk.tags(port)],
                   ninputs=3)
        tb = gr.top_block()
        for port in range(3):
            tb.connect((src, port), (snk, port))
        tb.run()
        self.assertEqual([error and error[0] for error in found],
                         [None, None, ValueError, ValueError, ValueError])
        self.assertRegex(found[2][1], "output 1: a tag 'burst_start' is not among .*: 'packet_len'$")
        self.assertRegex(found[4][1], "output 2: a tag 'packet_len' is not among .*: none$")
        self.assertEqual(sorted(snk.seen), [(0, 1, 'burst_start'), (1, 1, 'packet_len')])

    def test_005_a_block_that_declares_nothing_is_not_checked(self):
        def write(blk):
            blk.add_tag(0, 1, 'anything', '64')
            blk.add_item_tag(0, 2, 'else', 1.5)

        src = source(write)
        self.assertNotIn('add_item_tag', vars(src))
        snk = sink(lambda blk: [(type(t), t.offset, t.key, t.value) for t in blk.tags(0)])
        run(src, snk)
        self.assertIsNone(src.error)
        self.assertEqual(snk.seen, [(gr.WorkTag, 1, 'anything', '64'), (gr.WorkTag, 2, 'else', 1.5)])

    def test_006_tags_that_pass_through_are_not_the_blocks_own(self):
        # the scheduler copies the tags of the input: not what out_tags is about
        src = source(lambda blk: blk.add_tag(0, 1, 'undeclared', 1))
        mid = copy(out_tags=[])
        snk = sink(lambda blk: [(t.offset, t.key, t.value) for t in blk.tags(0)])
        run(src, mid, snk)
        self.assertEqual(snk.seen, [(1, 'undeclared', 1)])

    def test_007_declared_tags_are_read_with_their_type(self):
        def write(blk):
            blk.add_tag(0, 1, 'packet_len', 64)
            blk.add_tag(0, 2, 'rx_time', gr.time_tag(5, 0.5))
            blk.add_tag(0, 3, 'other', 'x')

        def read(blk):
            return [(type(t), t.offset, t.value)
                    for key in ('packet_len', 'rx_time', 'other') for t in blk.tags(0, key=key)]

        snk = sink(read, in_tags=[PACKET_LEN, gr.optional_tag(RX_TIME)])
        run(source(write), snk)
        self.assertIsNone(snk.error)
        self.assertEqual(snk.seen, [(gr.TypedWorkTag, 1, 64), (gr.TypedWorkTag, 2, gr.time_tag(5, 0.5)),
                                    (gr.WorkTag, 3, 'x')])
        self.assertIsInstance(snk.seen[1][2], gr.time_tag)

    def test_008_a_declared_tag_of_another_type(self):
        def write(blk):
            blk.add_tag(0, 1, 'packet_len', '64')
            blk.add_tag(0, 2, 'packet_len', 65)

        snk = sink(lambda blk: blk.tags(0, key='packet_len'), in_tags={'packet_len': int})
        run(source(write), snk)
        self.assertIsInstance(snk.error, TypeError)
        self.assertRegex(str(snk.error), "^tags\\(\\): block 'tags_sink', input 0: the value of a tag "
                                         "'packet_len' is int, not the symbol PMT 64, at offset 1")
        snk = sink(lambda blk: [t.value for t in blk.tags(0, key='packet_len', mismatch='skip')],
                   in_tags={'packet_len': int})
        run(source(write), snk)
        self.assertEqual(snk.seen, [65])
        # all the tags, and a tag of an input it was not declared for, are as they are
        snk = sink(lambda blk: [(type(t), t.value) for t in blk.tags(0)] +
                   [(type(t), t.value) for t in blk.tags(0, key='packet_len')],
                   in_tags={1: {'packet_len': int}})
        run(source(write), snk)
        self.assertIsNone(snk.error)
        self.assertEqual(snk.seen, [(gr.WorkTag, '64'), (gr.WorkTag, 65)] * 2)


class test_check_tags(gr_unittest.TestCase):

    def kinds(self, findings):
        return [(f.kind, f.block.name(), f.port, f.key.name) for f in findings]

    def test_001_needed_and_emitted(self):
        src = source(out_tags=[PACKET_LEN])
        snk = sink(in_tags=[PACKET_LEN])
        self.assertEqual(gr.check_tags(connections=[(src, snk)]), [])
        self.assertEqual(gr.check_tags(run(src, snk)), [])

    def test_002_missing(self):
        src = source(out_tags=[BURST])
        snk = sink(in_tags=[PACKET_LEN, RX_TIME])
        for findings in (gr.check_tags(connections=[(src, snk)]), gr.check_tags(run(src, snk))):
            self.assertEqual(self.kinds(findings), [('missing', 'tags_sink', 0, 'packet_len'),
                                                    ('missing', 'tags_sink', 0, 'rx_time')])
            finding = findings[0]
            self.assertIs(finding.block, snk)
            self.assertEqual(finding.key, PACKET_LEN)
            self.assertIsNone(finding.source)
            self.assertEqual(finding.message, "block 'tags_sink' needs a tag 'packet_len' (int) at "
                                              "input 0, and no block upstream emits it")
            self.assertEqual(str(finding), finding.message)
            self.assertEqual(repr(finding), "<gr.check_tags(): %s>" % finding.message)

    def test_003_a_block_that_said_nothing_may_emit_anything(self):
        snk = sink(in_tags=[PACKET_LEN])
        self.assertEqual(gr.check_tags(connections=[(source(), snk)]), [])
        self.assertEqual(gr.check_tags(run(source(), snk)), [])
        # also further upstream, behind a block that lets tags through
        src, mid = source(), copy(out_tags=[])
        self.assertEqual(gr.check_tags(connections=[(src, mid), (mid, snk)]), [])
        # and a block of which only the needs are known
        mid = copy(in_tags=[])
        self.assertEqual(gr.check_tags(connections=[(source(out_tags=[]), mid), (mid, snk)]), [])

    def test_004_through_blocks_as_they_propagate_tags(self):
        src = source(out_tags=[PACKET_LEN])
        mid = copy(out_tags=[BURST])
        snk = sink(in_tags=[PACKET_LEN, BURST])
        connections = [(src, mid), (mid, snk)]
        self.assertEqual(gr.check_tags(connections=connections), [])
        tb = run(src, mid, snk)
        self.assertEqual(gr.check_tags(tb), [])
        # a block that copies no tags emits only its own
        mid.set_tag_propagation_policy(gr.TPP_DONT)
        for findings in (gr.check_tags(connections=connections), gr.check_tags(tb)):
            self.assertEqual(self.kinds(findings), [('missing', 'tags_sink', 0, 'packet_len')])
        mid.set_tag_propagation_policy(gr.TPP_CUSTOM)
        self.assertEqual(self.kinds(gr.check_tags(connections=connections)),
                         [('missing', 'tags_sink', 0, 'packet_len')])

    def test_005_one_to_one(self):
        src = source(noutputs=2, out_tags={0: [PACKET_LEN], 1: [BURST]})
        mid = copy(nports=2, out_tags=[])
        snk = sink(ninputs=2, in_tags={0: [BURST], 1: [BURST]})
        connections = [((src, 0), (mid, 0)), ((src, 1), (mid, 1)),
                       ((mid, 0), (snk, 0)), ((mid, 1), (snk, 1))]
        # from all inputs to all outputs
        self.assertEqual(gr.check_tags(connections=connections), [])
        mid.set_tag_propagation_policy(gr.TPP_ONE_TO_ONE)
        self.assertEqual(self.kinds(gr.check_tags(connections=connections)),
                         [('missing', 'tags_sink', 0, 'burst_start')])
        tb = gr.top_block()
        for (a, a_port), (b, b_port) in connections:
            tb.connect((a, a_port), (b, b_port))
        tb.run()
        self.assertEqual(self.kinds(gr.check_tags(tb)), [('missing', 'tags_sink', 0, 'burst_start')])

    def test_006_emitted_with_another_type(self):
        src = source(out_tags={'packet_len': str})
        snk = sink(in_tags=[PACKET_LEN])
        findings = gr.check_tags(connections=[(src, snk)])
        self.assertEqual(self.kinds(findings), [('type', 'tags_sink', 0, 'packet_len')])
        finding = findings[0]
        self.assertIs(finding.source, src)
        self.assertEqual(finding.source_port, 0)
        self.assertEqual(finding.source_key, gr.tag_key('packet_len', str))
        self.assertEqual(finding.message, "block 'tags_sink' needs a tag 'packet_len' to be int at "
                                          "input 0, and block 'tags_source' emits it as str on output 0")
        # also if it can't be told whether the tag is missing, and for a tag that is optional
        mid = copy()
        self.assertEqual(self.kinds(gr.check_tags(connections=[(source(), mid), (src, mid), (mid, snk)])),
                         [])
        snk = sink(in_tags=[gr.optional_tag(PACKET_LEN)])
        self.assertEqual(self.kinds(gr.check_tags(connections=[(src, snk)])),
                         [('type', 'tags_sink', 0, 'packet_len')])

    def test_007_types_that_go_together(self):
        for emitted, needed, fits in ((int, float, True), (float, int, False), (int, complex, True),
                                      (np.uint64, int, True), (int, np.uint64, True),
                                      (int, bool, False), (str, pmt.pmt_base, True),
                                      (gr.time_tag, gr.time_tag, True), (float, object, True),
                                      (None, bool, False)):
            src = source(out_tags={'k': emitted})
            snk = sink(in_tags={'k': needed})
            findings = gr.check_tags(connections=[(src, snk)])
            self.assertEqual(findings == [], fits, "%r as %r" % (emitted, needed))
        src = source(out_tags=[gr.tag_key('k')])
        self.assertEqual(gr.check_tags(connections=[(src, sink(in_tags={'k': int}))]), [])

    def test_008_optional_is_never_missing(self):
        src = source(out_tags=[])
        snk = sink(in_tags=[gr.optional_tag(RX_TIME)])
        self.assertEqual(gr.check_tags(connections=[(src, snk)]), [])

    def test_009_raise_errors(self):
        src = source(out_tags=[])
        snk = sink(in_tags=[PACKET_LEN])
        with self.assertRaisesRegex(ValueError, "^gr.check_tags\\(\\): block 'tags_sink' needs a tag "
                                                "'packet_len' \\(int\\) at input 0"):
            gr.check_tags(connections=[(src, snk)], raise_errors=True)
        self.assertEqual(gr.check_tags(connections=[(source(), snk)], raise_errors=True), [])

    def test_010_before_the_flowgraph_was_started(self):
        # what connect() recorded is known before the start
        tb = gr.top_block()
        src, snk = source(out_tags=[]), sink(in_tags=[PACKET_LEN])
        tb.connect(src, snk)
        self.assertEqual(self.kinds(gr.check_tags(tb)), [('missing', 'tags_sink', 0, 'packet_len')])
        # what was connected past it is not
        tb = gr.top_block()
        tb.primitive_connect(src.to_basic_block(), 0, snk.to_basic_block(), 0)
        with self.assertRaisesRegex(RuntimeError, "known only after it was started"):
            gr.check_tags(tb)
        with self.assertRaises(TypeError):
            gr.check_tags()
        with self.assertRaises(TypeError):
            gr.check_tags(tb, connections=[])
        with self.assertRaisesRegex(TypeError, "a connection is \\(source, destination\\)"):
            gr.check_tags(connections=[source()])

    def test_011_inside_hierarchical_blocks(self):
        # the list of edges of a top block has what they are made of
        src = source(out_tags=[PACKET_LEN])
        hier = inner(out_tags=[])
        snk = sink(in_tags=[PACKET_LEN, BURST])
        tb = run(src, hier, snk)
        self.assertEqual(self.kinds(gr.check_tags(tb)), [('missing', 'tags_sink', 0, 'burst_start')])
        # given as a connection, it is a block that said nothing
        self.assertEqual(gr.check_tags(connections=[(src, hier), (hier, snk)]), [])

    def test_012_several_sources_of_one_input_port_each(self):
        a = source(out_tags=[PACKET_LEN])
        b = source(out_tags=[BURST])
        snk = sink(ninputs=2, in_tags={0: [PACKET_LEN], 1: [PACKET_LEN]})
        findings = gr.check_tags(connections=[(a, (snk, 0)), (b, (snk, 1))])
        self.assertEqual(self.kinds(findings), [('missing', 'tags_sink', 1, 'packet_len')])


if __name__ == '__main__':
    gr_unittest.main()
