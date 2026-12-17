#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import threading

import numpy as np
import pmt
from gnuradio import gr, gr_unittest

TIMEOUT = 10  # seconds; only reached when a message is lost


class publisher(gr.basic_block):
    """ Publishes its messages on each of its ports when the flowgraph starts """

    def __init__(self, messages, ports=("out",)):
        gr.basic_block.__init__(self, "publisher", None, None)
        self.messages = messages
        self.ports = ports
        for port in ports:
            self.message_port_register_out(port)

    def start(self):
        for msg in self.messages:
            for port in self.ports:
                self.message_port_pub(port, msg)
        return True


class collector(object):
    """ Mixin without handlers: keeps what arrived and tells when all did """

    def expect(self, n):
        self.got = []
        self.expected = n
        self.done = threading.Event()

    def collect(self, item):
        self.got.append(item)
        if len(self.got) >= self.expected:
            self.done.set()


class one_handler(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "one_handler", None, None)
        self.expect(n)

    @gr.msg_handler("in")
    def handle(self, msg):
        """ the handler """
        self.collect(pmt.to_python(msg))
        return "returned"


class two_handlers(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "two_handlers", None, None)
        self.expect(n)

    @gr.msg_handler("a")
    def handle_a(self, msg):
        self.collect(("a", pmt.to_python(msg)))

    @gr.msg_handler("b")
    def handle_b(self, msg):
        self.collect(("b", pmt.to_python(msg)))


class stacked(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "stacked", None, None)
        self.expect(n)

    @gr.msg_handler("a")
    @gr.msg_handler("b")
    def handle(self, msg):
        self.collect(pmt.to_python(msg))


class inherits(one_handler):
    """ Nothing of its own """


class overrides(one_handler):
    """ Overrides the handler without decorating it: the port is kept """

    def handle(self, msg):
        self.collect(("override", pmt.to_python(msg)))


class adds(one_handler):

    @gr.msg_handler("more")
    def handle_more(self, msg):
        self.collect(("more", pmt.to_python(msg)))


class redecorates(one_handler):
    """ Decorates its override: the ports are those named here """

    @gr.msg_handler("other")
    def handle(self, msg):
        self.collect(("other", pmt.to_python(msg)))


class takes_over(one_handler):
    """ Another method of the subclass for a port of the base """

    @gr.msg_handler("in")
    def mine(self, msg):
        self.collect(("mine", pmt.to_python(msg)))


class removes(one_handler):
    handle = None


class handlers_mixin(object):
    """ A class that is no block may declare handlers for the blocks that use it """

    @gr.msg_handler("mixed")
    def handle_mixed(self, msg):
        self.collect(("mixed", pmt.to_python(msg)))


class with_mixin(handlers_mixin, one_handler):
    pass


class by_hand_too(gr.basic_block, collector):
    """ Registers by hand the port that the decorator has registered """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "by_hand_too", None, None)
        self.expect(n)
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)

    @gr.msg_handler("in")
    def handle(self, msg):
        self.collect(pmt.to_python(msg))


class by_hand_other(gr.basic_block, collector):
    """ Sets by hand another handler for the port: the last one set is used """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "by_hand_other", None, None)
        self.expect(n)
        self.message_port_register_in("in")
        self.set_msg_handler("in", self.by_hand)

    @gr.msg_handler("in")
    def handle(self, msg):
        self.collect(("decorated", pmt.to_python(msg)))

    def by_hand(self, msg):
        self.collect(("by hand", pmt.to_python(msg)))


class plain(gr.basic_block, collector):
    """ As blocks were written before the decorator """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "plain", None, None)
        self.expect(n)
        self.message_port_register_in(pmt.intern("in"))
        self.set_msg_handler(pmt.intern("in"), self.handle)

    def handle(self, msg):
        self.collect(pmt.to_python(msg))


class sync_handler(gr.sync_block, collector):

    def __init__(self, n=0):
        gr.sync_block.__init__(self, "sync_handler", None, None)
        self.expect(n)

    @gr.msg_handler("in")
    def handle(self, msg):
        self.collect(pmt.to_python(msg))


class decim_handler(gr.decim_block, collector):

    def __init__(self, n=0):
        gr.decim_block.__init__(self, "decim_handler", [np.float32], [np.float32], 2)
        self.expect(n)

    @gr.msg_handler("in")
    def handle(self, msg):
        self.collect(pmt.to_python(msg))

    def work(self, input_items, output_items):
        output_items[0][:] = 0
        return len(output_items[0])


class interp_handler(gr.interp_block, collector):

    def __init__(self, n=0):
        gr.interp_block.__init__(self, "interp_handler", [np.float32], [np.float32], 2)
        self.expect(n)

    @gr.msg_handler("in")
    def handle(self, msg):
        self.collect(pmt.to_python(msg))

    def work(self, input_items, output_items):
        output_items[0][:] = 0
        return len(output_items[0])


class stream_source(gr.sync_block):
    """ Produces nitems zeros and finishes """

    def __init__(self, nitems):
        gr.sync_block.__init__(self, "stream_source", None, [np.float32])
        self.left = nitems

    def work(self, input_items, output_items):
        n = min(self.left, len(output_items[0]))
        if n == 0:
            return -1
        output_items[0][:n] = 0
        self.left -= n
        return n


class stream_sink(gr.sync_block):

    def __init__(self):
        gr.sync_block.__init__(self, "stream_sink", [np.float32], None)
        self.nitems = 0

    def work(self, input_items, output_items):
        self.nitems += len(input_items[0])
        return len(input_items[0])


class sync_with_work(gr.sync_block, collector):
    """ A stream block with a handler: passes its input on, scaled """

    def __init__(self, n=0):
        gr.sync_block.__init__(self, "sync_with_work", [np.float32], [np.float32])
        self.expect(n)
        self.gain = 1.0

    @gr.msg_handler("gain")
    def set_gain(self, msg):
        self.gain = pmt.to_python(msg)
        self.collect(self.gain)

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.gain
        return len(output_items[0])


def ports_in(block):
    return sorted(str(p) for p in pmt.to_python(block.message_ports_in()))


class test_msg_handler(gr_unittest.TestCase):

    def deliver(self, block, messages, ports=("in",)):
        """ Run a flowgraph in which a publisher sends messages to the ports of block """
        tb = gr.top_block()
        src = publisher(messages, tuple("to_" + p for p in ports))
        for port in ports:
            tb.msg_connect(src, "to_" + port, block, port)
        tb.start()
        arrived = block.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, "messages were not delivered: got %r" % (block.got,))
        return block.got

    # what the decorator does to the function

    def test_decorated_function(self):
        self.assertEqual(one_handler.handle.__gr_msg_ports__, ("in",))
        self.assertEqual(one_handler.handle.__name__, "handle")
        self.assertEqual(one_handler.handle.__doc__, " the handler ")
        self.assertEqual(stacked.handle.__gr_msg_ports__, ("a", "b"))

        def f(self, msg):
            pass
        self.assertIs(gr.msg_handler("in")(f), f)
        # the same port twice is the port once
        self.assertEqual(gr.msg_handler("in")(f).__gr_msg_ports__, ("in",))
        self.assertEqual(gr.msg_handler("x")(f).__gr_msg_ports__, ("x", "in"))

    def test_callable_directly(self):
        b = one_handler()
        self.assertEqual(b.handle(pmt.to_pmt(3)), "returned")
        self.assertEqual(b.got, [3])

    def test_bad_arguments(self):
        with self.assertRaisesRegex(TypeError, r'write @gr.msg_handler\("in"\)'):
            class no_parentheses(gr.basic_block):
                @gr.msg_handler
                def handle(self, msg):
                    pass
        for port in (pmt.intern("in"), 1, None, b"in", ("in",)):
            with self.assertRaisesRegex(TypeError, "must be a str"):
                class not_a_str(gr.basic_block):
                    @gr.msg_handler(port)
                    def handle(self, msg):
                        pass
        with self.assertRaisesRegex(ValueError, "empty"):
            class empty(gr.basic_block):
                @gr.msg_handler("")
                def handle(self, msg):
                    pass
        with self.assertRaises(TypeError):
            gr.msg_handler()
        with self.assertRaises(TypeError):
            gr.msg_handler("a", "b")
        with self.assertRaisesRegex(TypeError, "must decorate a method"):
            gr.msg_handler("in")(3)

    def test_two_handlers_for_a_port(self):
        class ambiguous(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "ambiguous", None, None)

            @gr.msg_handler("in")
            def first(self, msg):
                pass

            @gr.msg_handler("in")
            def second(self, msg):
                pass

        with self.assertRaisesRegex(ValueError, "'in' has two handlers, first and second"):
            ambiguous()

    # what is registered when the block is constructed

    def test_ports_registered(self):
        self.assertEqual(ports_in(one_handler()), ["in", "system"])
        self.assertEqual(ports_in(two_handlers()), ["a", "b", "system"])
        self.assertEqual(ports_in(stacked()), ["a", "b", "system"])
        self.assertEqual(ports_in(inherits()), ["in", "system"])
        self.assertEqual(ports_in(overrides()), ["in", "system"])
        self.assertEqual(ports_in(adds()), ["in", "more", "system"])
        self.assertEqual(ports_in(redecorates()), ["other", "system"])
        self.assertEqual(ports_in(takes_over()), ["in", "system"])
        self.assertEqual(ports_in(removes()), ["system"])
        self.assertEqual(ports_in(with_mixin()), ["in", "mixed", "system"])
        self.assertEqual(ports_in(by_hand_too()), ["in", "system"])
        self.assertEqual(ports_in(plain()), ["in", "system"])
        self.assertEqual(ports_in(sync_handler()), ["in", "system"])
        self.assertEqual(ports_in(decim_handler()), ["in", "system"])
        self.assertEqual(ports_in(interp_handler()), ["in", "system"])

    def test_handlers_kept(self):
        b = two_handlers()
        self.assertEqual(set(b.msg_handlers), {pmt.intern("a"), pmt.intern("b")})
        self.assertEqual(b.msg_handlers[pmt.intern("a")], b.handle_a)

    def test_without_decorator_nothing_changes(self):
        class none(gr.sync_block):
            def __init__(self):
                gr.sync_block.__init__(self, "none", None, None)

        b = none()
        self.assertEqual(ports_in(b), ["system"])
        self.assertEqual(b.msg_handlers, {})
        self.assertNotIn("msg_handlers", vars(gr.gateway.gateway_block))

    def test_instances_are_independent(self):
        first, second = one_handler(), one_handler()
        first.handle(pmt.to_pmt(1))
        self.assertEqual(first.got, [1])
        self.assertEqual(second.got, [])
        self.assertIsNot(first.msg_handlers, second.msg_handlers)

    # messages in a running flowgraph

    def test_delivery(self):
        messages = [1, "two", {"three": 3.0}]
        self.assertEqual(self.deliver(one_handler(3), messages), messages)

    def test_delivery_several_handlers(self):
        got = self.deliver(two_handlers(4), [1, 2], ("a", "b"))
        self.assertEqual(sorted(got), [("a", 1), ("a", 2), ("b", 1), ("b", 2)])

    def test_delivery_stacked(self):
        got = self.deliver(stacked(4), [1, 2], ("a", "b"))
        self.assertEqual(sorted(got), [1, 1, 2, 2])

    def test_delivery_inherited(self):
        self.assertEqual(self.deliver(inherits(2), [1, 2]), [1, 2])
        got = self.deliver(adds(2), [1], ("in", "more"))
        self.assertEqual(sorted(got, key=str), [("more", 1), 1])
        got = self.deliver(with_mixin(2), [1], ("in", "mixed"))
        self.assertEqual(sorted(got, key=str), [("mixed", 1), 1])

    def test_delivery_override(self):
        self.assertEqual(self.deliver(overrides(2), [1, 2]),
                         [("override", 1), ("override", 2)])
        self.assertEqual(self.deliver(redecorates(1), [1], ("other",)), [("other", 1)])
        self.assertEqual(self.deliver(takes_over(1), [1]), [("mine", 1)])

    def test_delivery_registered_by_hand_too(self):
        self.assertEqual(self.deliver(by_hand_too(2), [1, 2]), [1, 2])
        self.assertEqual(self.deliver(by_hand_other(1), [1]), [("by hand", 1)])
        self.assertEqual(self.deliver(plain(2), [1, 2]), [1, 2])

    def test_delivery_other_block_types(self):
        self.assertEqual(self.deliver(sync_handler(2), [1, 2]), [1, 2])

    def test_delivery_to_stream_blocks(self):
        for block, port in ((sync_with_work(1), "gain"), (decim_handler(1), "in"),
                            (interp_handler(1), "in")):
            tb = gr.top_block()
            pub = publisher([2.0])
            src = stream_source(1000)
            snk = stream_sink()
            tb.connect(src, block, snk)
            tb.msg_connect(pub, "out", block, port)
            tb.start()
            arrived = block.done.wait(TIMEOUT)
            tb.stop()
            tb.wait()
            self.assertTrue(arrived, type(block).__name__)
            self.assertEqual(block.got, [2.0])


if __name__ == '__main__':
    gr_unittest.run(test_msg_handler)
