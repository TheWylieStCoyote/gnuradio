#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import numpy
import pmt

from gnuradio import gr, gr_unittest

BOUND = 'gnuradio.gr.gr_python.'


class copy_block(gr.sync_block):

    def __init__(self, name='copy block'):
        gr.sync_block.__init__(self, name, [numpy.float32], [numpy.float32])

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0]
        return len(output_items[0])


class forgetful_block(gr.sync_block):
    # Does not call gr.sync_block.__init__, so there is no block behind it

    def __init__(self):
        pass


def py_name(obj):
    cls = type(obj)
    return cls.__module__ + '.' + cls.__qualname__


def details(blk):
    # How a block without an alias is described in every repr
    return "'%s' (id %d)" % (blk.name(), blk.unique_id())


class test_repr(gr_unittest.TestCase):

    def setUp(self):
        self.src = copy_block('first')
        self.dst = copy_block('second')

    def tearDown(self):
        self.src = None
        self.dst = None

    def test_001_python_block(self):
        # The user's class, not the gateway or a base class, names the block
        self.assertEqual(repr(self.src),
                         '<%s %s>' % (py_name(self.src), details(self.src)))
        self.assertIn('copy_block', repr(self.src))
        self.assertIn("'first'", repr(self.src))
        self.assertNotIn('object at 0x', repr(self.src))

    def test_002_python_block_alias(self):
        self.assertNotIn('alias', repr(self.src))
        self.src.set_block_alias('fred')
        self.assertEqual(repr(self.src),
                         "<%s 'first' (id %d, alias 'fred')>" %
                         (py_name(self.src), self.src.unique_id()))

    def test_003_python_block_without_init(self):
        # __getattr__ of such a block raises; its repr must not, nor recurse
        blk = forgetful_block()
        self.assertEqual(repr(blk), object.__repr__(blk))
        self.assertIn('forgetful_block', repr(blk))

    def test_004_list_of_blocks(self):
        text = repr([self.src, self.dst, self.src.to_basic_block()])
        self.assertEqual(text.count('copy_block'), 2)
        self.assertEqual(text.count('block_gateway'), 1)
        self.assertIn("'second'", text)
        self.assertNotIn('object at 0x', text)

    def test_005_bound_block(self):
        # to_basic_block() is declared to return a basic_block; the repr has
        # to name the type the object really has
        blk = self.src.to_basic_block()
        self.assertEqual(repr(blk),
                         '<%sblock_gateway %s>' % (BOUND, details(self.src)))
        self.assertEqual(str(blk), repr(blk))

    def test_006_bound_block_alias(self):
        blk = self.dst.to_basic_block()
        self.assertNotIn('alias', repr(blk))
        blk.set_block_alias('wilma')
        self.assertEqual(repr(blk),
                         "<%sblock_gateway 'second' (id %d, alias 'wilma')>" %
                         (BOUND, blk.unique_id()))

    def test_007_bound_top_block(self):
        tb = gr.top_block('the top')
        blk = tb.to_basic_block()
        self.assertEqual(repr(blk),
                         "<%stop_block_pb 'the top' (id %d)>" %
                         (BOUND, tb.unique_id()))

    def test_008_name_is_escaped(self):
        # One line, whatever the name contains
        blk = copy_block('two\nlines')
        self.assertIn("'two\\nlines'", repr(blk))
        self.assertIn("'two\\nlines'", repr(blk.to_basic_block()))
        self.assertNotIn('\n', repr(blk) + repr(blk.to_basic_block()))

    def test_009_hier_and_top_block_unchanged(self):
        # These two had a repr and a str before; neither may change
        tb = gr.top_block('tb')
        self.assertEqual(repr(tb),
                         '<python top block tb wrapping GNU Radio '
                         'top_block_pb object %x>' % id(tb._impl))
        self.assertEqual(str(tb), 'Python top block tb')
        hb = gr.hier_block2('hb', gr.io_signature(0, 0, 0),
                            gr.io_signature(0, 0, 0))
        self.assertEqual(repr(hb),
                         '<python hier block hb wrapping GNU Radio '
                         'hier_block2_pb object %x>' % id(hb._impl))
        self.assertEqual(str(hb), 'Python hierarchical block hb')

    def test_010_endpoint(self):
        ep = gr.endpoint(self.src.to_basic_block(), 3)
        self.assertEqual(repr(ep),
                         '<%sendpoint %s port 3>' % (BOUND, details(self.src)))

    def test_011_edge(self):
        e = gr.edge(gr.endpoint(self.src.to_basic_block(), 0),
                    gr.endpoint(self.dst.to_basic_block(), 2))
        self.assertEqual(repr(e),
                         '<%sedge %s port 0 -> %s port 2>' %
                         (BOUND, details(self.src), details(self.dst)))

    def test_012_msg_endpoint_and_msg_edge(self):
        src = gr.msg_endpoint(self.src.to_basic_block(), pmt.intern('out'))
        dst = gr.msg_endpoint(self.dst.to_basic_block(), pmt.intern('in'))
        self.assertEqual(repr(src),
                         "<%smsg_endpoint %s port 'out'>" %
                         (BOUND, details(self.src)))
        self.assertEqual(repr(gr.msg_edge(src, dst)),
                         "<%smsg_edge %s port 'out' -> %s port 'in'>" %
                         (BOUND, details(self.src), details(self.dst)))

    def test_013_default_constructed(self):
        # No block: identifier() would dereference a null pointer here
        self.assertEqual(repr(gr.endpoint()),
                         '<%sendpoint (no block) port 0>' % BOUND)
        self.assertEqual(repr(gr.edge()),
                         '<%sedge (no block) port 0 -> (no block) port 0>' %
                         BOUND)
        self.assertEqual(repr(gr.msg_endpoint()),
                         "<%smsg_endpoint (no block) port '()'>" % BOUND)
        self.assertEqual(repr(gr.msg_edge()),
                         "<%smsg_edge (no block) port '()' -> "
                         "(no block) port '()'>" % BOUND)
        # A port that is no PMT at all
        self.assertEqual(repr(gr.msg_endpoint(self.src.to_basic_block(), None)),
                         '<%smsg_endpoint %s port None>' %
                         (BOUND, details(self.src)))

    def test_014_message(self):
        self.assertEqual(repr(gr.message()),
                         '<%smessage type=0 arg1=0.0 arg2=0.0 length=0>' %
                         BOUND)
        msg = gr.message.make_from_string(b'\xffpayload', 3, 1.5, -2)
        self.assertEqual(repr(msg),
                         '<%smessage type=3 arg1=1.5 arg2=-2.0 length=8>' %
                         BOUND)
        self.assertEqual(msg.to_string(), b'\xffpayload')

    def test_015_msg_queue(self):
        queue = gr.msg_queue(4)
        self.assertEqual(repr(queue), '<%smsg_queue count=0 limit=4>' % BOUND)
        queue.insert_tail(gr.message(7))
        self.assertEqual(repr(queue), '<%smsg_queue count=1 limit=4>' % BOUND)
        # Looking at the queue took nothing out of it
        self.assertEqual(queue.count(), 1)
        self.assertEqual(queue.delete_head_nowait().type(), 7)

    def test_016_never_initialised(self):
        # cls.__new__(cls) leaves no C++ object to describe: default repr
        for cls in (gr.endpoint, gr.edge, gr.msg_endpoint, gr.msg_edge,
                    gr.message, gr.msg_queue, gr.block, gr.top_block_pb):
            obj = cls.__new__(cls)
            self.assertEqual(repr(obj), object.__repr__(obj))


if __name__ == '__main__':
    gr_unittest.run(test_repr)
