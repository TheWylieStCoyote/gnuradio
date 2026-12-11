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
tags() and add_tag() of the blocks written in Python: the stream tags of the
items that work() runs on, by their index in the arrays of items.
"""

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

NITEMS = 1200


class tag_source(gr.sync_block):
    """
    Counts up from 0, a few items at a time, so that every item is its own
    absolute offset. tags is {offset: (key, value)}, added with add_tag().
    """

    def __init__(self, tags, nitems=NITEMS, chunk=37, srcid=None):
        gr.sync_block.__init__(self, "tag_source", None, [np.float32])
        self.to_add = dict(tags)
        self.nitems = nitems
        self.chunk = chunk
        self.srcid = srcid

    def work(self, input_items, output_items):
        first = self.nitems_written(0)
        n = min(len(output_items[0]), self.chunk, self.nitems - first)
        if n <= 0:
            return -1
        output_items[0][:n] = np.arange(first, first + n)
        for index in range(n):
            if first + index in self.to_add:
                key, value = self.to_add[first + index]
                if self.srcid is None:
                    self.add_tag(0, index, key, value)
                else:
                    self.add_tag(0, index, key, value, self.srcid)
        return n


def read_tags(block, input_items, port=0, **kwargs):
    """ (index, offset, key, value, the item at index) of the tags of work() """
    return [(tag.index, tag.offset, tag.key, tag.value, float(input_items[port][tag.index]))
            for tag in block.tags(port, **kwargs)]


class tag_sink(gr.sync_block):
    """ Keeps what tags() gives, and what get_tags_in_range() gives """

    def __init__(self, key=None, ninputs=1):
        gr.sync_block.__init__(self, "tag_sink", [np.float32] * ninputs, None)
        self.key = key
        self.seen = []
        self.raw = []
        self.sorted = True
        self.nitems = 0

    def work(self, input_items, output_items):
        n = len(input_items[0])
        if self.key is None:
            seen = read_tags(self, input_items)
        else:
            seen = read_tags(self, input_items, key=self.key)
        self.sorted = self.sorted and seen == sorted(seen, key=lambda t: t[1])
        self.seen += seen
        start = self.nitems_read(0)
        self.raw += [(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value), tag.srcid)
                     for tag in self.get_tags_in_range(0, start, start + n)]
        self.nitems += n
        return n


class decimate(gr.decim_block):
    """ Every decim-th item; tags the output items that tagged items go to """

    def __init__(self, decim):
        gr.decim_block.__init__(self, "decimate", [np.float32], [np.float32], decim)
        self.decim = decim
        self.seen = []
        self.set_tag_propagation_policy(gr.TPP_DONT)

    def work(self, input_items, output_items):
        n = len(output_items[0])
        output_items[0][:] = input_items[0][:n * self.decim:self.decim]
        self.seen += read_tags(self, input_items)
        for tag in self.tags():
            self.add_tag(0, tag.index // self.decim, 'at', tag.offset)
        return n


class interpolate(gr.interp_block):
    """ Every item interp times; tags the output items that tagged items go to """

    def __init__(self, interp):
        gr.interp_block.__init__(self, "interpolate", [np.float32], [np.float32], interp)
        self.interp = interp
        self.seen = []
        self.set_tag_propagation_policy(gr.TPP_DONT)

    def work(self, input_items, output_items):
        n = len(output_items[0]) // self.interp
        output_items[0][:n * self.interp] = np.repeat(input_items[0][:n], self.interp)
        self.seen += read_tags(self, input_items)
        for tag in self.tags():
            self.add_tag(0, tag.index * self.interp, 'at', tag.offset)
        return n * self.interp


class half(gr.basic_block):
    """ Copies half of what it gets, so that it gets the other half again """

    def __init__(self):
        gr.basic_block.__init__(self, "half", [np.float32], [np.float32])
        self.seen = []

    def general_work(self, input_items, output_items):
        self.seen += read_tags(self, input_items)
        n = max(min(len(input_items[0]), len(output_items[0])) // 2, 1)
        output_items[0][:n] = input_items[0][:n]
        self.consume(0, n)
        return n


class copy(gr.sync_block):
    """ Reads the tags, and leaves it to the scheduler to pass them on """

    def __init__(self):
        gr.sync_block.__init__(self, "copy", [np.float32], [np.float32])
        self.seen = []

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        self.seen += read_tags(self, input_items)
        return len(output_items[0])


class with_history(gr.sync_block):
    """ Is given the last 3 items of the call before as well """

    def __init__(self):
        gr.sync_block.__init__(self, "with_history", [np.float32], [np.float32])
        self.set_history(4)
        self.seen = []
        self.longer = True

    def work(self, input_items, output_items):
        n = len(output_items[0])
        self.longer = self.longer and len(input_items[0]) == n + 3
        output_items[0][:] = input_items[0][3:]
        self.seen += read_tags(self, input_items)
        return n


class two_ports(gr.sync_block):
    """ Two inputs to two outputs; tags output 1 where input 0 is tagged """

    def __init__(self):
        gr.sync_block.__init__(self, "two_ports", [np.float32] * 2, [np.float32] * 2)
        self.seen = [[], []]
        self.set_tag_propagation_policy(gr.TPP_DONT)

    def work(self, input_items, output_items):
        for port in (0, 1):
            output_items[port][:] = input_items[port]
            self.seen[port] += read_tags(self, input_items, port)
        for tag in self.tags(0):
            self.add_tag(1, tag.index, tag.pmt_key, tag.pmt_value)
        return len(output_items[0])


class tag_later(gr.sync_block):
    """ Writes 10 items a call, and tags the item 15 after the first of them """

    def __init__(self):
        gr.sync_block.__init__(self, "tag_later", None, [np.float32])
        self.calls = 0

    def work(self, input_items, output_items):
        if self.calls == 5 or len(output_items[0]) < 10:
            return -1
        output_items[0][:10] = 0
        self.add_tag(0, np.int64(15), 'call', self.calls)
        self.calls += 1
        return 10


class misuser(gr.sync_block):
    """ Calls tags() and add_tag() with what they reject, once """

    def __init__(self):
        gr.sync_block.__init__(self, "misuser", [np.float32], [np.float32])
        self.raised = None

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        if self.raised is None:
            self.raised = {}
            for name, call in (
                    ('tags port 1', lambda: self.tags(1)),
                    ('tags port -1', lambda: self.tags(-1)),
                    ('tags port str', lambda: self.tags('0')),
                    ('tags key int', lambda: self.tags(0, key=3)),
                    ('add_tag port 1', lambda: self.add_tag(1, 0, 'k', 1)),
                    ('add_tag port -1', lambda: self.add_tag(-1, 0, 'k', 1)),
                    ('add_tag index -1', lambda: self.add_tag(0, -1, 'k', 1)),
                    ('add_tag index float', lambda: self.add_tag(0, 1.0, 'k', 1)),
                    ('add_tag value None', lambda: self.add_tag(0, 0, 'k', None)),
                    ('add_tag value object', lambda: self.add_tag(0, 0, 'k', object())),
                    ('add_tag key int', lambda: self.add_tag(0, 0, 3, 1))):
                try:
                    call()
                    self.raised[name] = None
                except Exception as e:
                    self.raised[name] = e
        return len(output_items[0])


class own_tags(gr.sync_block):
    """ A block that had an attribute named tags before there was a method """

    def __init__(self):
        gr.sync_block.__init__(self, "own_tags", [np.float32], None)
        self.tags = []

    def work(self, input_items, output_items):
        n = len(input_items[0])
        self.tags += self.get_tags_in_window(0, 0, n)
        return n


TAGS = {0: ('first', 1), 5: ('rx_time', 0.5), 36: ('edge', 'a'), 37: ('edge', 'b'),
        100: ('rx_time', 1.5), 101: ('rx_freq', 915e6), 640: ('burst', {'len': 3, 'id': 'x'}),
        1199: ('rx_time', 2.5)}


def expected(tags, key=None):
    return [(offset, k, v) for offset, (k, v) in sorted(tags.items()) if key in (None, k)]


class test_tag_helpers(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def run_graph(self, *blocks):
        self.blocks = blocks    # keep the Python blocks while the flowgraph runs
        self.tb.connect(*blocks)
        self.tb.run()

    def check_seen(self, seen, tags):
        """ Every tag once, in order, and its index is that of its item """
        self.assertEqual([(offset, key, value) for _, offset, key, value, _ in seen],
                         expected(tags))
        for index, offset, _, _, item in seen:
            self.assertEqual(item, offset)
            self.assertGreaterEqual(index, 0)

    def test_001_sync(self):
        snk = tag_sink()
        self.run_graph(tag_source(TAGS), snk)
        self.assertEqual(snk.nitems, NITEMS)
        self.check_seen(snk.seen, TAGS)
        self.assertTrue(snk.sorted)
        # add_tag() of the source put them at these absolute offsets
        self.assertEqual([t[:3] for t in snk.raw], expected(TAGS))
        self.assertTrue(all(pmt.eqv(t[3], pmt.PMT_F) for t in snk.raw))

    def test_002_types(self):
        snk = tag_sink()
        self.run_graph(tag_source(TAGS), snk)
        for index, offset, key, value, _ in snk.seen:
            self.assertIs(type(index), int)
            self.assertIs(type(offset), int)
            self.assertIs(type(key), str)
            self.assertIs(type(value), type(TAGS[offset][1]))

    def test_003_key(self):
        for key in ('rx_time', pmt.intern('rx_time')):
            self.tb = gr.top_block()
            snk = tag_sink(key=key)
            self.run_graph(tag_source(TAGS), snk)
            self.assertEqual([t[1:4] for t in snk.seen], expected(TAGS, 'rx_time'))
            self.assertEqual(len(snk.seen), 3)
            self.assertEqual(len(snk.raw), len(TAGS))

    def test_004_key_of_no_tag(self):
        snk = tag_sink(key='no_such_key')
        self.run_graph(tag_source(TAGS), snk)
        self.assertEqual(snk.seen, [])

    def test_005_no_tags(self):
        snk = tag_sink()
        self.run_graph(tag_source({}), snk)
        self.assertEqual(snk.seen, [])
        self.assertEqual(snk.nitems, NITEMS)

    def test_006_decim(self):
        dec, snk = decimate(4), tag_sink()
        self.run_graph(tag_source(TAGS), dec, snk)
        self.check_seen(dec.seen, TAGS)
        self.assertEqual(snk.nitems, NITEMS // 4)
        # the tag of an input item is on the output item it went to
        self.assertEqual([t[:3] for t in snk.raw], [(offset // 4, 'at', offset) for offset in sorted(TAGS)])
        self.assertEqual([t[1] for t in snk.seen], [offset // 4 for offset in sorted(TAGS)])

    def test_007_interp(self):
        interp, snk = interpolate(3), tag_sink()
        self.run_graph(tag_source(TAGS), interp, snk)
        self.check_seen(interp.seen, TAGS)
        self.assertEqual(snk.nitems, NITEMS * 3)
        self.assertEqual([t[:3] for t in snk.raw], [(offset * 3, 'at', offset) for offset in sorted(TAGS)])
        # downstream, the index is that of the first copy of the item
        self.assertEqual([(t[1], t[4]) for t in snk.seen], [(offset * 3, offset) for offset in sorted(TAGS)])

    def test_008_general(self):
        blk, snk = half(), tag_sink()
        self.run_graph(tag_source(TAGS), blk, snk)
        # a tag is given again while its item is not consumed
        self.assertGreater(len(blk.seen), len(TAGS))
        self.assertEqual(sorted(set(t[1] for t in blk.seen)), sorted(TAGS))
        self.assertTrue(all(TAGS[offset] == (key, value) for _, offset, key, value, _ in blk.seen))
        for index, offset, _, _, item in blk.seen:
            self.assertEqual(item, offset)
        self.check_seen(snk.seen, TAGS)

    def test_009_history(self):
        blk, snk = with_history(), tag_sink()
        self.run_graph(tag_source(TAGS), blk, snk)
        self.assertTrue(blk.longer)
        # once each, and the index counts the items of before as well
        self.check_seen(blk.seen, TAGS)
        self.assertEqual(blk.seen[0][:2], (3, 0))
        self.assertTrue(all(index >= 3 for index, _, _, _, _ in blk.seen))

    def test_010_ports(self):
        other = {7: ('other', 7), 640: ('other', 640)}
        blk, snk0, snk1 = two_ports(), tag_sink(), tag_sink()
        self.blocks = (tag_source(TAGS), tag_source(other), blk, snk0, snk1)
        self.tb.connect(self.blocks[0], (blk, 0))
        self.tb.connect(self.blocks[1], (blk, 1))
        self.tb.connect((blk, 0), snk0)
        self.tb.connect((blk, 1), snk1)
        self.tb.run()
        self.check_seen(blk.seen[0], TAGS)
        self.check_seen(blk.seen[1], other)
        self.assertEqual(snk0.raw, [])
        self.check_seen(snk1.seen, TAGS)

    def test_011_propagation(self):
        # TPP_ALL_TO_ALL: what tags() gave still goes downstream
        blk, snk = copy(), tag_sink()
        self.assertEqual(blk.tag_propagation_policy(), gr.TPP_ALL_TO_ALL)
        self.run_graph(tag_source(TAGS), blk, snk)
        self.check_seen(blk.seen, TAGS)
        self.assertEqual([t[:3] for t in snk.raw], expected(TAGS))

    def test_012_srcid(self):
        for srcid in ('me', pmt.intern('me')):
            self.tb = gr.top_block()
            snk = tag_sink()
            self.run_graph(tag_source({3: ('k', 1)}, srcid=srcid), snk)
            self.assertEqual(len(snk.raw), 1)
            self.assertTrue(pmt.eqv(snk.raw[0][3], pmt.intern('me')))

    def test_013_index_beyond_returned(self):
        src, snk = tag_later(), tag_sink()
        self.run_graph(src, snk)
        self.assertEqual(src.calls, 5)
        self.assertEqual(snk.nitems, 50)
        # each is on an item of the call after; that of the last call is on
        # an item that was never written
        self.assertEqual([t[:3] for t in snk.raw],
                         [(15, 'call', 0), (25, 'call', 1), (35, 'call', 2), (45, 'call', 3)])

    def test_014_rejected(self):
        blk, snk = misuser(), tag_sink()
        self.run_graph(tag_source({}), blk, snk)
        self.assertEqual(snk.nitems, NITEMS)
        self.assertEqual(snk.raw, [])
        raised = {name: type(e) for name, e in blk.raised.items()}
        self.assertEqual(raised, {
            'tags port 1': IndexError, 'tags port -1': IndexError, 'tags port str': TypeError,
            'tags key int': TypeError,
            'add_tag port 1': IndexError, 'add_tag port -1': IndexError,
            'add_tag index -1': ValueError, 'add_tag index float': TypeError,
            'add_tag value None': TypeError, 'add_tag value object': TypeError,
            'add_tag key int': TypeError})
        self.assertIn('no input 1', str(blk.raised['tags port 1']))
        self.assertIn('no output 1', str(blk.raised['add_tag port 1']))
        self.assertIn("can't be negative", str(blk.raised['add_tag index -1']))

    def test_015_not_in_work(self):
        blk = misuser()
        with self.assertRaisesRegex(RuntimeError, r"tags\(\).*only while work\(\)"):
            blk.tags()
        with self.assertRaisesRegex(RuntimeError, r"tags\(\).*only while work\(\)"):
            blk.tags(0, key='k')
        with self.assertRaisesRegex(RuntimeError, r"add_tag\(\).*only while work\(\)"):
            blk.add_tag(0, 0, 'k', 1)
        # and after it has run
        self.run_graph(tag_source(TAGS), blk, tag_sink())
        self.assertRaises(RuntimeError, blk.tags)
        self.assertRaises(RuntimeError, blk.add_tag, 0, 0, 'k', 1)

    def test_016_work_tag(self):
        value = pmt.to_pmt({'freq': 915e6})
        tag = gr.WorkTag(4, gr.tag_t(offset=104, key='rx', value=value, srcid='src'))
        self.assertEqual((tag.index, tag.offset, tag.key, tag.value, tag.srcid),
                         (4, 104, 'rx', {'freq': 915e6}, 'src'))
        self.assertTrue(pmt.eq(tag.pmt_key, pmt.intern('rx')))
        self.assertTrue(pmt.eq(tag.pmt_value, value))
        self.assertTrue(pmt.eq(tag.pmt_srcid, pmt.intern('src')))
        self.assertIsInstance(tag.tag, gr.tag_t)
        self.assertEqual(tag.tag.offset, 104)
        self.assertEqual(repr(tag), "<gr.WorkTag index=4 offset=104 key='rx' "
                                    "value={'freq': 915000000.0} srcid='src'>")
        # as gr.tag_to_python() has it for a tag without a srcid
        self.assertIs(gr.WorkTag(0, gr.tag_t(key='k', value=1)).srcid, False)

    def test_017_work_tag_is_read_only(self):
        tag = gr.WorkTag(4, gr.tag_t(offset=104, key='rx', value=1))
        for name in ('index', 'offset', 'key', 'value', 'srcid', 'pmt_key', 'pmt_value',
                     'pmt_srcid', 'tag', 'other'):
            with self.assertRaises(AttributeError):
                setattr(tag, name, 1)
        self.assertEqual((tag.index, tag.offset, tag.key, tag.value), (4, 104, 'rx', 1))

    def test_018_attribute_named_tags(self):
        # an attribute of a block hides the method, as it hid nothing before
        snk = own_tags()
        self.run_graph(tag_source(TAGS), snk)
        self.assertEqual([t.offset for t in snk.tags], sorted(TAGS))

    def test_019_existing_methods(self):
        # neither name is one of the C++ block that is reached through the gateway
        for name in ('tags', 'add_tag'):
            self.assertFalse(hasattr(gr.block_gateway, name))
        for name in ('add_item_tag', 'get_tags_in_range', 'get_tags_in_window'):
            self.assertTrue(hasattr(gr.block_gateway, name))
            self.assertNotIn(name, vars(gr.gateway.gateway_block))


if __name__ == '__main__':
    gr_unittest.run(test_tag_helpers)
