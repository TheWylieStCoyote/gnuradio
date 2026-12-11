#!/usr/bin/env python
#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import time

import numpy as np
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import block_methods, gr_python


class message_block(gr.basic_block):
    """ No streams, an input and an output message port """

    def __init__(self):
        gr.basic_block.__init__(self, "message_block", None, None)


class test_block_methods(gr_unittest.TestCase):

    def test_table_matches_library(self):
        for class_name, methods in block_methods.ACCEPTING_PYTHON.items():
            cls = getattr(gr_python, class_name)
            for name, (params, kinds) in methods.items():
                method = cls.__dict__[name]
                self.assertEqual(method.__name__, name)
                self.assertIn('Python values', method.__doc__)
                for p in kinds:
                    self.assertIn(p, params)
                # the names of the parameters are those of the C++ method
                for p in params:
                    if not p.startswith('['):
                        self.assertIn(p + ':', method.__doc__, (class_name, name))

    def test_message_ports_by_name(self):
        b = message_block()
        b.message_port_register_in('in')
        b.message_port_register_out('out')
        b.message_port_register_in(pmt.intern('in2'))
        b.message_port_register_out(port_id='out2')
        self.assertEqual({str(p) for p in pmt.to_python(b.message_ports_in())},
                         {'system', 'in', 'in2'})
        self.assertEqual({str(p) for p in pmt.to_python(b.message_ports_out())},
                         {'out', 'out2'})
        for port in ('in', pmt.intern('in')):
            self.assertTrue(b.has_msg_port(port))
            self.assertTrue(b.empty_p(port))
            self.assertEqual(b.nmsgs(port), 0)
            self.assertFalse(b.message_port_is_hier(port))
            self.assertFalse(b.message_port_is_hier_in(port))
            self.assertFalse(b.message_port_is_hier_out(port))
        self.assertFalse(b.has_msg_port('nope'))
        self.assertTrue(b.empty_p())

    def test_messages_as_python_values(self):
        b = message_block()
        b.message_port_register_in('in')
        b.message_port_register_out('out')
        # nobody is subscribed: these only have to be accepted
        b.message_port_pub('out', {'freq': 915e6})
        b.message_port_pub(pmt.intern('out'), pmt.PMT_T)
        b.message_port_pub(port_id='out', msg=[1, 2, 3])
        b.message_port_pub('out', pmt.PMT_NIL)

        b._post('in', {'freq': 915e6, 'gains': [1, 2]})
        b._post(pmt.intern('in'), pmt.from_long(1))
        b.to_basic_block()._post('in', 'text')
        b.to_basic_block().post('in', 2.5)
        b.insert_tail('in', (1, 2))
        self.assertEqual(b.nmsgs('in'), 5)
        self.assertFalse(b.empty_p('in'))
        got = [pmt.to_python(b.delete_head_nowait('in')) for _ in range(5)]
        self.assertEqual(got, [{'freq': 915e6, 'gains': [1, 2]}, 1, 'text', 2.5, (1, 2)])

    def test_errors_are_as_they_were(self):
        b = message_block()
        b.message_port_register_in('in')
        b.message_port_register_out('out')
        with self.assertRaises(RuntimeError):
            b.message_port_pub('nope', 1)
        with self.assertRaises(RuntimeError):
            b.message_port_pub(pmt.intern('nope'), pmt.PMT_T)
        # the name of a port is a str or a symbol, nothing else is made one
        for port in (5, 1.5, ['out'], b'out', object()):
            with self.assertRaises(TypeError):
                b.message_port_pub(port, pmt.PMT_T)
            with self.assertRaises(TypeError):
                b.message_port_register_in(port)
        # a message that has no PMT
        with self.assertRaises(TypeError):
            b.message_port_pub('out', object())
        with self.assertRaises(TypeError):
            b._post(pmt.intern('in'), object())
        # wrong numbers and names of arguments
        with self.assertRaises(TypeError):
            b.message_port_pub('out')
        with self.assertRaises(TypeError):
            b.message_port_pub('out', 1, 2)
        with self.assertRaises(TypeError):
            b.message_port_pub('out', message=1)
        # None does not become a message along with a converted argument
        with self.assertRaisesRegex(TypeError, 'use pmt.PMT_NIL'):
            b.message_port_pub('out', None)
        with self.assertRaisesRegex(TypeError, 'use pmt.PMT_NIL'):
            b._post(which_port='in', msg=None)
        self.assertEqual(b.nmsgs('in'), 0)

    def test_set_msg_handler_by_name(self):
        class handling(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "handling", None, None)
                self.message_port_register_in('in')
                self.message_port_register_in('in2')
                self.set_msg_handler('in', self.handle)
                self.set_msg_handler(pmt.intern('in2'), self.handle)

            def handle(self, msg):
                pass

        b = handling()
        self.assertEqual(set(b.msg_handlers), {pmt.intern('in'), pmt.intern('in2')})
        with self.assertRaises(RuntimeError):
            b.set_msg_handler('nope', b.handle)
        with self.assertRaises(TypeError):
            b.set_msg_handler(5, b.handle)


class source(gr.sync_block):
    """ Counts up, with tags given as Python values on its first items """

    def __init__(self, nitems=None):
        gr.sync_block.__init__(self, "source", None, [np.float32])
        self.nitems = nitems
        self.message_port_register_out('out')

    def work(self, input_items, output_items):
        offset = self.nitems_written(0)
        if self.nitems is not None and offset >= self.nitems:
            return -1
        n = len(output_items[0])
        if self.nitems is not None:
            n = min(n, self.nitems - offset)
        output_items[0][:n] = np.arange(offset, offset + n)
        if offset == 0:
            self.add_item_tag(0, 0, 'rx_freq', 915e6)
            self.add_item_tag(0, 1, 'info', {'gain': 10}, 'source')
            self.add_item_tag(0, 2, pmt.intern('pmts'), pmt.from_long(7))
            self.add_item_tag(0, gr.tag_t(3, 'tag', (1, 2)))
            self.add_item_tag(which_output=0, abs_offset=4, key='by_name', value=[1])
            self.message_port_pub('out', {'freq': 915e6})
            self.message_port_pub('out', pmt.intern('a PMT'))
            self.message_port_pub(port_id='out', msg=pmt.make_pdu({'seq': 1}, b'ab'))
        return n


class sink(gr.sync_block):
    """ Keeps the tags it sees, all of them and those asked for by key, and its messages """

    def __init__(self):
        gr.sync_block.__init__(self, "sink", [np.float32], None)
        self.tags = []
        self.in_range = []
        self.in_window = []
        self.messages = []
        self.message_port_register_in('in')
        self.set_msg_handler('in', self.handle)

    def handle(self, msg):
        self.messages.append(msg)

    def work(self, input_items, output_items):
        n = len(input_items[0])
        start = self.nitems_read(0)
        self.tags += self.get_tags_in_range(0, start, start + n)
        self.in_range += self.get_tags_in_range(0, start, start + n, 'info')
        self.in_range += self.get_tags_in_range(0, start, start + n, pmt.intern('pmts'))
        self.in_window += self.get_tags_in_window(0, 0, n, 'tag')
        self.in_window += self.get_tags_in_window(which_input=0, rel_start=0, rel_end=n, key='by_name')
        return n


class test_block_methods_in_flowgraphs(gr_unittest.TestCase):

    def test_tags_from_python_values(self):
        tb = gr.top_block()
        src = source(1000)
        snk = sink()
        tb.connect(src, snk)
        tb.run()
        tags = {str(t.key): t for t in snk.tags}
        self.assertEqual(set(tags), {'rx_freq', 'info', 'pmts', 'tag', 'by_name'})
        self.assertEqual(len(snk.tags), 5)
        for t in snk.tags:
            self.assertTrue(pmt.is_symbol(t.key))
        self.assertEqual(tags['rx_freq'].offset, 0)
        self.assertEqual(pmt.to_python(tags['rx_freq'].value), 915e6)
        self.assertTrue(pmt.is_real(tags['rx_freq'].value))
        self.assertTrue(pmt.eq(tags['rx_freq'].srcid, pmt.PMT_F))
        self.assertEqual(tags['info'].offset, 1)
        self.assertEqual(pmt.to_python(tags['info'].value), {'gain': 10})
        self.assertTrue(pmt.eq(tags['info'].srcid, pmt.intern('source')))
        self.assertEqual(tags['pmts'].offset, 2)
        self.assertEqual(pmt.to_python(tags['pmts'].value), 7)
        self.assertEqual(tags['tag'].offset, 3)
        self.assertEqual(pmt.to_python(tags['tag'].value), (1, 2))
        self.assertEqual(tags['by_name'].offset, 4)
        self.assertEqual(pmt.to_python(tags['by_name'].value), [1])
        # the tags asked for by the name of their key
        self.assertEqual([str(t.key) for t in snk.in_range], ['info', 'pmts'])
        self.assertEqual([str(t.key) for t in snk.in_window], ['tag', 'by_name'])

    def test_messages_between_blocks(self):
        tb = gr.top_block()
        src = source()
        snk = sink()
        tb.connect(src, snk)
        tb.msg_connect(src, 'out', snk, 'in')
        tb.start()
        deadline = time.time() + 10
        while len(snk.messages) < 3 and time.time() < deadline:
            time.sleep(0.01)
        tb.stop()
        tb.wait()
        self.assertEqual(len(snk.messages), 3)
        self.assertEqual(pmt.to_python(snk.messages[0]), {'freq': 915e6})
        self.assertTrue(pmt.eq(snk.messages[1], pmt.intern('a PMT')))
        self.assertTrue(pmt.is_pdu(snk.messages[2]))


if __name__ == '__main__':
    gr_unittest.main()
