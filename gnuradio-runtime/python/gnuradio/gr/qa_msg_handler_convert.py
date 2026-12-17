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


def bad_symbol():
    """ A PMT that pmt.to_python() can't convert: a symbol that is not UTF-8 """
    return pmt.deserialize_str(pmt.serialize_str(pmt.intern("ab"))[:-2] + b'\xff\xfe')


class publisher(gr.basic_block):
    """
    Publishes its messages on each of its ports when the flowgraph starts.
    Messages that are no PMTs are made one with pmt.to_pmt().
    """

    def __init__(self, messages, ports=("out",)):
        gr.basic_block.__init__(self, "publisher", None, None)
        self.messages = [pmt.to_pmt(msg) for msg in messages]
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


class converts(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "converts", None, None)
        self.expect(n)

    @gr.msg_handler("in", convert=True)
    def on_msg(self, value):
        """ the handler """
        self.collect(value)
        return "returned"


class raw(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "raw", None, None)
        self.expect(n)

    @gr.msg_handler("in")
    def on_msg(self, msg):
        self.collect(msg)


class pdus(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "pdus", None, None)
        self.expect(n)

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        self.collect((meta, data))
        return "returned"


class all_kinds(gr.basic_block, collector):
    """ The three kinds of handlers in one block """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "all_kinds", None, None)
        self.expect(n)

    @gr.msg_handler("raw")
    def on_raw(self, msg):
        self.collect(("raw", msg))

    @gr.msg_handler("value", convert=True)
    def on_value(self, value):
        self.collect(("value", value))

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        self.collect(("pdu", meta, data.tolist()))


class stacked_mixed(gr.basic_block, collector):
    """ One method that gets a PMT from one port and a Python value from two """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "stacked_mixed", None, None)
        self.expect(n)

    @gr.msg_handler("a", convert=True)
    @gr.msg_handler("b")
    @gr.msg_handler("c", convert=True)
    def handle(self, msg):
        self.collect(msg)


class stacked_pdus(gr.basic_block, collector):

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "stacked_pdus", None, None)
        self.expect(n)

    @gr.pdu_handler("a")
    @gr.pdu_handler("b")
    def handle(self, meta, data):
        self.collect((meta, data.tolist()))


class inherits(converts):
    """ Nothing of its own """


class overrides(converts):
    """ Overrides the handler without decorating it: port and conversion are kept """

    def on_msg(self, value):
        self.collect(("override", value))


class redecorates_raw(converts):
    """ Decorates its override: the port is declared anew, without conversion """

    @gr.msg_handler("in")
    def on_msg(self, msg):
        self.collect(("raw", msg))


class redecorates_convert(raw):
    """ Decorates its override of a handler of PMTs to get Python values """

    @gr.msg_handler("in", convert=True)
    def on_msg(self, value):
        self.collect(("converted", value))


class takes_over(converts):
    """ Another method of the subclass, of another kind, for a port of the base """

    @gr.pdu_handler("in")
    def mine(self, meta, data):
        self.collect(("mine", meta, data.tolist()))


class removes(converts):
    on_msg = None


class overrides_pdus(pdus):

    def on_pdu(self, meta, data):
        self.collect(("override", meta, data.tolist()))


class by_hand_other(gr.basic_block, collector):
    """ Sets by hand another handler for the port: it gets the PMT """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "by_hand_other", None, None)
        self.expect(n)
        self.set_msg_handler("in", self.by_hand)

    @gr.msg_handler("in", convert=True)
    def on_msg(self, value):
        self.collect(("decorated", value))

    def by_hand(self, msg):
        self.collect(("by hand", msg))


class raises(gr.basic_block, collector):
    """ Its handlers raise errors of the types that a failed conversion raises """

    def __init__(self, n=0):
        gr.basic_block.__init__(self, "raises", None, None)
        self.expect(n)

    @gr.msg_handler("in", convert=True)
    def on_msg(self, value):
        raise ValueError("from on_msg")

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        raise TypeError("from on_pdu")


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

    def work(self, input_items, output_items):
        return len(input_items[0])


class sync_with_work(gr.sync_block, collector):
    """ A stream block with handlers of both kinds """

    def __init__(self, n=0):
        gr.sync_block.__init__(self, "sync_with_work", [np.float32], [np.float32])
        self.expect(n)
        self.gain = 1.0

    @gr.msg_handler("gain", convert=True)
    def set_gain(self, gain):
        self.gain = gain
        self.collect(gain)

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        self.collect((meta, data.tolist()))

    def work(self, input_items, output_items):
        output_items[0][:] = input_items[0] * self.gain
        return len(output_items[0])


def ports_in(block):
    return sorted(str(p) for p in pmt.to_python(block.message_ports_in()))


class test_msg_handler_convert(gr_unittest.TestCase):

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

    def deliver_error(self, block, messages, port="in"):
        """
        Deliver messages of which the last makes the handler of the port
        raise. Returns the error that was raised in the thread of the
        scheduler: what C++ calls for the port is called through a function
        that notes the error and raises it again.
        """
        port_id = pmt.intern(port)
        handler = block.msg_handlers[port_id]
        errors = []
        raised = threading.Event()

        def spy(msg):
            try:
                return handler(msg)
            except Exception as error:
                errors.append(error)
                raised.set()
                raise

        block.spy = spy  # C++ looks the handler up by its name
        block.set_msg_handler(port_id, spy)
        tb = gr.top_block()
        src = publisher(messages)
        tb.msg_connect(src, "out", block, port)
        tb.start()
        arrived = raised.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, "no error was raised: got %r" % (block.got,))
        self.assertEqual(len(errors), 1)
        return errors[0]

    # what the decorators do to the function

    def test_decorated_function(self):
        def f(self, msg):
            pass
        self.assertIs(gr.msg_handler("in", convert=True)(f), f)
        self.assertEqual(f.__gr_msg_ports__, ("in",))
        self.assertEqual(f.__gr_msg_convert__, {"in": "python"})
        self.assertEqual(converts.on_msg.__name__, "on_msg")
        self.assertEqual(converts.on_msg.__doc__, " the handler ")

        def g(self, meta, data):
            pass
        self.assertIs(gr.pdu_handler("pdus")(g), g)
        self.assertEqual(g.__gr_msg_ports__, ("pdus",))
        self.assertEqual(g.__gr_msg_convert__, {"pdus": "pdu"})

        self.assertEqual(stacked_mixed.handle.__gr_msg_ports__, ("a", "b", "c"))
        self.assertEqual(stacked_mixed.handle.__gr_msg_convert__, {"a": "python", "c": "python"})
        self.assertEqual(stacked_pdus.handle.__gr_msg_ports__, ("a", "b"))
        # the same port twice in the same way is the port once
        self.assertEqual(gr.msg_handler("in", convert=True)(f).__gr_msg_ports__, ("in",))
        self.assertEqual(gr.pdu_handler("pdus")(g).__gr_msg_ports__, ("pdus",))

    def test_default_is_unchanged(self):
        def f(self, msg):
            pass
        gr.msg_handler("in")(f)
        self.assertEqual(vars(f), {"__gr_msg_ports__": ("in",)})

        def g(self, msg):
            pass
        gr.msg_handler("in", convert=False)(g)
        self.assertEqual(vars(g), {"__gr_msg_ports__": ("in",)})

        # C++ is given the name of the method itself, and nothing is added to the block
        b = raw()
        self.assertEqual(b.msg_handlers, {pmt.intern("in"): b.on_msg})
        self.assertEqual([name for name in vars(b) if "handler:" in name], [])

    def test_callable_directly(self):
        # a direct call is given what the caller gives, unconverted
        b = converts()
        self.assertEqual(b.on_msg(3), "returned")
        msg = pmt.to_pmt(4)
        b.on_msg(msg)
        self.assertEqual(b.got[0], 3)
        self.assertIs(b.got[1], msg)

        b = pdus()
        self.assertEqual(b.on_pdu({"a": 1}, [1, 2]), "returned")
        self.assertEqual(b.got, [({"a": 1}, [1, 2])])

    def test_bad_arguments(self):
        with self.assertRaises(TypeError):
            gr.msg_handler("in", True)
        for convert in (1, 0, None, "yes", "pdu"):
            with self.assertRaisesRegex(TypeError, "convert must be True or False"):
                gr.msg_handler("in", convert=convert)
        # a wrong port is reported as without convert
        with self.assertRaisesRegex(TypeError, "must be a str"):
            gr.msg_handler(1, convert=None)
        with self.assertRaisesRegex(ValueError, "empty"):
            gr.msg_handler("", convert=True)
        with self.assertRaisesRegex(TypeError, r"msg_handler\('in'\) must decorate a method"):
            gr.msg_handler("in", convert=True)(3)

        with self.assertRaisesRegex(TypeError, r'write @gr.pdu_handler\("pdus"\), not @gr.pdu_handler'):
            class no_parentheses(gr.basic_block):
                @gr.pdu_handler
                def handle(self, meta, data):
                    pass
        for port in (pmt.intern("in"), 1, None, b"in", ("in",)):
            with self.assertRaisesRegex(TypeError, "pdu_handler: the name of the port must be a str"):
                gr.pdu_handler(port)
        with self.assertRaisesRegex(ValueError, "pdu_handler: the name of the port is empty"):
            gr.pdu_handler("")
        with self.assertRaises(TypeError):
            gr.pdu_handler()
        with self.assertRaises(TypeError):
            gr.pdu_handler("a", "b")
        with self.assertRaises(TypeError):
            gr.pdu_handler("a", convert=True)
        with self.assertRaisesRegex(TypeError, r"pdu_handler\('pdus'\) must decorate a method"):
            gr.pdu_handler("pdus")(3)

    def test_msg_and_pdu_handler_on_one_method(self):
        for first, second in ((gr.msg_handler("a"), gr.pdu_handler("b")),
                              (gr.pdu_handler("b"), gr.msg_handler("a")),
                              (gr.msg_handler("a", convert=True), gr.pdu_handler("b")),
                              (gr.pdu_handler("b"), gr.msg_handler("a", convert=True)),
                              (gr.pdu_handler("a"), gr.msg_handler("a"))):
            with self.assertRaisesRegex(ValueError, "handle: a method can't be both a msg_handler "
                                                    "and a pdu_handler"):
                class both(gr.basic_block):
                    @first
                    @second
                    def handle(self, *args):
                        pass

    def test_one_port_with_and_without_convert(self):
        for first, second in ((True, False), (False, True)):
            with self.assertRaisesRegex(ValueError, "handle: the message port 'in' is named both "
                                                    "with and without convert=True"):
                class both(gr.basic_block):
                    @gr.msg_handler("in", convert=first)
                    @gr.msg_handler("other", convert=True)
                    @gr.msg_handler("in", convert=second)
                    def handle(self, msg):
                        pass

    def test_two_handlers_for_a_port(self):
        class ambiguous(gr.basic_block):
            def __init__(self):
                gr.basic_block.__init__(self, "ambiguous", None, None)

            @gr.msg_handler("in", convert=True)
            def first(self, value):
                pass

            @gr.pdu_handler("in")
            def second(self, meta, data):
                pass

        with self.assertRaisesRegex(ValueError, "'in' has two handlers, first and second"):
            ambiguous()

    # what is registered when the block is constructed

    def test_ports_registered(self):
        self.assertEqual(ports_in(converts()), ["in", "system"])
        self.assertEqual(ports_in(pdus()), ["pdus", "system"])
        self.assertEqual(ports_in(all_kinds()), ["pdus", "raw", "system", "value"])
        self.assertEqual(ports_in(stacked_mixed()), ["a", "b", "c", "system"])
        self.assertEqual(ports_in(stacked_pdus()), ["a", "b", "system"])
        self.assertEqual(ports_in(inherits()), ["in", "system"])
        self.assertEqual(ports_in(overrides()), ["in", "system"])
        self.assertEqual(ports_in(redecorates_raw()), ["in", "system"])
        self.assertEqual(ports_in(redecorates_convert()), ["in", "system"])
        self.assertEqual(ports_in(takes_over()), ["in", "system"])
        self.assertEqual(ports_in(removes()), ["system"])
        self.assertEqual(ports_in(sync_with_work()), ["gain", "pdus", "system"])

    def test_handlers_kept(self):
        # msg_handlers has what is called with the PMT
        b = all_kinds()
        self.assertEqual(set(b.msg_handlers),
                         {pmt.intern("raw"), pmt.intern("value"), pmt.intern("pdus")})
        self.assertEqual(b.msg_handlers[pmt.intern("raw")], b.on_raw)
        b.msg_handlers[pmt.intern("value")](pmt.to_pmt({"a": 1}))
        b.msg_handlers[pmt.intern("pdus")](pmt.make_pdu({"n": 2}, b"ab"))
        self.assertEqual(b.got, [("value", {"a": 1}), ("pdu", {"n": 2}, [97, 98])])
        # and returns what the method returns
        self.assertEqual(converts().msg_handlers[pmt.intern("in")](pmt.PMT_T), "returned")
        self.assertEqual(pdus().msg_handlers[pmt.intern("pdus")](pmt.make_pdu()), "returned")
        self.assertEqual(removes().msg_handlers, {})

    def test_handler_can_be_set_again(self):
        # as set_msg_handler() takes the name that C++ looks up from the function
        b = converts(1)
        port = pmt.intern("in")
        b.set_msg_handler(port, b.msg_handlers[port])
        self.assertEqual(self.deliver(b, [7]), [7])

    def test_instances_are_independent(self):
        first, second = converts(), converts()
        first.msg_handlers[pmt.intern("in")](pmt.to_pmt(1))
        self.assertEqual(first.got, [1])
        self.assertEqual(second.got, [])

    # messages in a running flowgraph

    def test_delivery_converted(self):
        values = [None, True, False, 1, -7, 2 ** 63 + 1, 2.5, 1 + 2j, "text", (1, "a", 2.0),
                  [1, [2, 3], "x"], {"freq": 915e6, "gains": [10, 2.5], "on": True},
                  {"nested": {"a": (1, 2)}}]
        got = self.deliver(converts(len(values)), values)
        self.assertEqual(got, values)
        for value, expected in zip(got, values):
            self.assertIs(type(value), type(expected))

    def test_delivery_converted_arrays(self):
        arrays = [np.arange(5, dtype=np.uint8), np.array([0.5, -1.5], dtype=np.float32),
                  np.array([1 + 2j, 3 - 4j], dtype=np.complex64), np.array([], dtype=np.int16)]
        got = self.deliver(converts(len(arrays) + 1), arrays + [{"data": arrays[0]}])
        for value, expected in zip(got, arrays):
            self.assertIsInstance(value, np.ndarray)
            self.assertEqual(value.dtype, expected.dtype)
            self.assertEqual(value.tolist(), expected.tolist())
        self.assertEqual(got[-1]["data"].tolist(), [0, 1, 2, 3, 4])

    def test_delivery_converted_pmts(self):
        # a message is a PMT whatever made it; a PDU converts to a tuple of two
        messages = [pmt.intern("sym"), pmt.from_uint64(3), pmt.make_dict(),
                    pmt.cons(pmt.from_long(1), pmt.from_long(2)), pmt.make_pdu({"a": 1}, b"ab")]
        got = self.deliver(converts(len(messages)), messages)
        self.assertEqual(got[:4], ["sym", 3, None, (1, 2)])
        self.assertEqual(got[4][0], {"a": 1})
        self.assertEqual(got[4][1].tolist(), [97, 98])

    def test_delivery_raw_is_a_pmt(self):
        got = self.deliver(raw(2), [1, "two"])
        self.assertTrue(all(isinstance(msg, pmt.pmt_base) for msg in got))
        self.assertEqual([pmt.to_python(msg) for msg in got], [1, "two"])

    def test_delivery_pdus(self):
        messages = [pmt.make_pdu({"seq": 1, "name": "a", "t": (1, 0.5)}, b"abc"),
                    pmt.make_pdu(None, np.array([1 + 2j, 3 - 4j], dtype=np.complex64)),
                    pmt.make_pdu({"empty": True}, np.array([], dtype=np.float32)),
                    pmt.cons(pmt.PMT_NIL, pmt.init_s16vector(2, [-1, 2]))]
        got = self.deliver(pdus(len(messages)), messages, ("pdus",))
        self.assertEqual([meta for meta, _ in got],
                         [{"seq": 1, "name": "a", "t": (1, 0.5)}, {}, {"empty": True}, {}])
        for meta, data in got:
            self.assertIs(type(meta), dict)
            self.assertIs(type(data), np.ndarray)
        self.assertEqual([data.dtype for _, data in got],
                         [np.uint8, np.complex64, np.float32, np.int16])
        self.assertEqual([data.tolist() for _, data in got],
                         [[97, 98, 99], [1 + 2j, 3 - 4j], [], [-1, 2]])

    def test_pdu_data_is_a_copy(self):
        # what the handler does to the array does not reach the message
        message = pmt.make_pdu({}, b"abc")
        (_, data), = self.deliver(pdus(1), [message], ("pdus",))
        self.assertTrue(data.flags.writeable)
        data[:] = 0
        self.assertEqual(pmt.to_python(message.pdu_data).tolist(), [97, 98, 99])

    def test_delivery_all_kinds(self):
        b = all_kinds(3)
        tb = gr.top_block()
        src_msg = publisher([5])
        src_pdu = publisher([pmt.make_pdu({"n": 1}, b"a")])
        tb.msg_connect(src_msg, "out", b, "raw")
        tb.msg_connect(src_msg, "out", b, "value")
        tb.msg_connect(src_pdu, "out", b, "pdus")
        tb.start()
        arrived = b.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, b.got)
        got = dict((item[0], item[1:]) for item in b.got)
        self.assertEqual(set(got), {"raw", "value", "pdu"})
        self.assertIsInstance(got["raw"][0], pmt.pmt_base)
        self.assertEqual(pmt.to_python(got["raw"][0]), 5)
        self.assertEqual(got["value"], (5,))
        self.assertEqual(got["pdu"], ({"n": 1}, [97]))

    def test_delivery_stacked(self):
        # per port: Python values from a and c, the PMT from b
        got = self.deliver(stacked_mixed(3), ["x"], ("a", "b", "c"))
        self.assertEqual(sorted(type(item).__name__ for item in got), ["pmt_base", "str", "str"])
        self.assertEqual(sorted(str(item) for item in got), ["x", "x", "x"])

        got = self.deliver(stacked_pdus(2), [pmt.make_pdu({"n": 1}, b"a")], ("a", "b"))
        self.assertEqual(got, [({"n": 1}, [97])] * 2)

    def test_delivery_inherited(self):
        self.assertEqual(self.deliver(inherits(2), [1, "two"]), [1, "two"])

    def test_delivery_override(self):
        # an override that is not decorated keeps the port and its conversion
        self.assertEqual(self.deliver(overrides(2), [1, "two"]),
                         [("override", 1), ("override", "two")])
        got = self.deliver(overrides_pdus(1), [pmt.make_pdu({"n": 1}, b"a")], ("pdus",))
        self.assertEqual(got, [("override", {"n": 1}, [97])])

        # a decorated one says anew whether to convert
        (kind, msg), = self.deliver(redecorates_raw(1), [1])
        self.assertEqual(kind, "raw")
        self.assertIsInstance(msg, pmt.pmt_base)
        self.assertEqual(pmt.to_python(msg), 1)
        self.assertEqual(self.deliver(redecorates_convert(1), [1]), [("converted", 1)])

        got = self.deliver(takes_over(1), [pmt.make_pdu({"n": 1}, b"a")])
        self.assertEqual(got, [("mine", {"n": 1}, [97])])

    def test_method_is_looked_up_for_every_message(self):
        # as for a handler that gets the PMT: a method set on the object is the one called
        b = converts(1)
        b.on_msg = lambda value: b.collect(("set on the object", value))
        self.assertEqual(self.deliver(b, [1]), [("set on the object", 1)])

    def test_delivery_handler_set_by_hand(self):
        (kind, msg), = self.deliver(by_hand_other(1), [1])
        self.assertEqual(kind, "by hand")
        self.assertIsInstance(msg, pmt.pmt_base)

    def test_delivery_to_stream_block(self):
        block = sync_with_work(2)
        tb = gr.top_block()
        pub_gain = publisher([2.0])
        pub_pdus = publisher([pmt.make_pdu({"n": 1}, b"a")])
        src = stream_source(1000)
        snk = stream_sink()
        tb.connect(src, block, snk)
        tb.msg_connect(pub_gain, "out", block, "gain")
        tb.msg_connect(pub_pdus, "out", block, "pdus")
        tb.start()
        arrived = block.done.wait(TIMEOUT)
        tb.stop()
        tb.wait()
        self.assertTrue(arrived, block.got)
        self.assertEqual(sorted(block.got, key=str), [({"n": 1}, [97]), 2.0])
        self.assertEqual(block.gain, 2.0)

    # messages that can't be converted

    def test_not_convertible(self):
        b = converts()
        handler = b.msg_handlers[pmt.intern("in")]
        for message in (bad_symbol(), pmt.to_pmt({"a": [1, bad_symbol()]})):
            with self.assertRaises(ValueError) as raised:
                handler(message)
            self.assertRegex(str(raised.exception),
                             r"^converts\(\d+\): message port 'in', handler on_msg: the message "
                             r"can't be converted to a Python value: .*utf-8")
            self.assertIs(type(raised.exception), ValueError)
            self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(b.got, [])

    def test_not_convertible_in_flowgraph(self):
        b = converts(3)
        error = self.deliver_error(b, [1, bad_symbol()])
        self.assertIs(type(error), ValueError)
        self.assertRegex(str(error), r"^converts\(\d+\): message port 'in', handler on_msg: ")
        self.assertEqual(b.got, [1])

    def test_not_a_pdu(self):
        b = pdus()
        handler = b.msg_handlers[pmt.intern("pdus")]
        for message, what in ((pmt.intern("x"), "PMT symbol"),
                              (pmt.to_pmt({"a": 1}), "PMT dict"),
                              (pmt.cons(pmt.PMT_NIL, pmt.PMT_NIL), "PMT pair"),
                              (pmt.cons(pmt.init_u8vector(1, [1]), pmt.make_dict()), "PMT pair"),
                              (pmt.init_u8vector(1, [1]), "PMT u8vector")):
            with self.assertRaises(TypeError) as raised:
                handler(message)
            self.assertRegex(str(raised.exception),
                             r"^pdus\(\d+\): message port 'pdus', handler on_pdu: a PDU is needed "
                             r"\(a pair of a dict and a uniform vector\), not a " + what)
            self.assertIs(type(raised.exception), TypeError)
            # the error of pmt.split_pdu()
            with self.assertRaises(TypeError) as original:
                pmt.split_pdu(message)
            self.assertEqual(str(raised.exception.__cause__), str(original.exception))
        self.assertEqual(b.got, [])

    def test_not_a_pdu_in_flowgraph(self):
        b = pdus(3)
        error = self.deliver_error(b, [pmt.make_pdu({"n": 1}, b"a"), pmt.intern("x")], "pdus")
        self.assertIs(type(error), TypeError)
        self.assertRegex(str(error), r"^pdus\(\d+\): message port 'pdus', handler on_pdu: "
                                     r"a PDU is needed .*, not a PMT symbol")
        self.assertEqual(len(b.got), 1)

    def test_pdu_metadata_not_convertible(self):
        b = pdus()
        message = pmt.cons(pmt.to_pmt({"a": bad_symbol()}), pmt.init_u8vector(1, [1]))
        with self.assertRaisesRegex(ValueError,
                                    r"^pdus\(\d+\): message port 'pdus', handler on_pdu: the PDU "
                                    r"can't be converted to Python values: .*utf-8"):
            b.msg_handlers[pmt.intern("pdus")](message)
        self.assertEqual(b.got, [])

    def test_error_with_an_override_and_an_alias(self):
        b = overrides()
        b.set_block_alias("my alias")
        with self.assertRaisesRegex(ValueError, r"^converts\(\d+\): message port 'in', handler on_msg: "):
            b.msg_handlers[pmt.intern("in")](bad_symbol())

    def test_errors_of_the_handler_are_not_changed(self):
        # also if they are of the types that a failed conversion raises
        b = raises()
        with self.assertRaisesRegex(ValueError, "^from on_msg$") as raised:
            b.msg_handlers[pmt.intern("in")](pmt.to_pmt(1))
        self.assertIsNone(raised.exception.__cause__)
        with self.assertRaisesRegex(TypeError, "^from on_pdu$") as raised:
            b.msg_handlers[pmt.intern("pdus")](pmt.make_pdu())
        self.assertIsNone(raised.exception.__cause__)

        error = self.deliver_error(raises(), [1])
        self.assertEqual(str(error), "from on_msg")


if __name__ == '__main__':
    gr_unittest.run(test_msg_handler_convert)
