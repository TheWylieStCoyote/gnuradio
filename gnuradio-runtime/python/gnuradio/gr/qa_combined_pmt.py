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
The additions to blocks written in Python, used together: gr.msg_handler,
gr.pdu_handler, msg_outputs and publish(), tags() and add_tag(), with gr.msg_block, gr.ports,
default block names, gr.BlockDefinitionWarning, raise_block_errors, gr.chain
and lists in connect(); and with per_item, named ports, gr.message_function,
gr_unittest.run_block, gr.tagged_stream_block and >>.
"""

import faulthandler
import time
import warnings

import numpy as np
import pmt

from gnuradio import gr, gr_unittest

F32 = np.float32
NITEMS = 3000

# Upper bound for a message to cross the flowgraph; only reached on failure.
TIMEOUT = 10.0


def post(block, value, port="in"):
    block.to_basic_block()._post(port, value)


def ports_in(block):
    """The names of the input message ports, sorted, without the port every block has"""
    return sorted(name for name in pmt.to_python(block.message_ports_in()) if name != "system")


def wait_until(condition, timeout=TIMEOUT):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)
    return condition()


########################################################################
# Message-only blocks
########################################################################
class adder(gr.msg_block):
    """Adds k to every number that arrives, and sends the result on."""
    msg_outputs = ["out"]

    def __init__(self, k):
        super().__init__()
        self.k = k

    @gr.msg_handler("in")
    def handle(self, msg):
        self.publish("out", pmt.to_python(msg) + self.k)


class keeper(gr.msg_block):
    """Keeps what arrives, as Python values."""

    def __init__(self):
        super().__init__()
        self.values = []

    @gr.msg_handler("in")
    def handle(self, msg):
        self.values.append(pmt.to_python(msg))


class named_keeper(keeper):
    """A subclass that is given a name, and overrides the handler undecorated."""

    def __init__(self):
        gr.msg_block.__init__(self, "kept")
        self.values = []

    def handle(self, msg):
        self.values.append(-pmt.to_python(msg))


def _refuse(self, msg):
    self.handled += 1
    raise KeyError("no such command")


class refuser(gr.msg_block):
    """Its handler raises; the method is not named like the function."""
    msg_outputs = ["out"]

    def __init__(self):
        super().__init__()
        self.handled = 0

    on_command = gr.msg_handler("in")(_refuse)


class converting(gr.msg_block):
    """Handlers that get Python values; they raise for what they do not like."""

    def __init__(self):
        super().__init__()
        self.freqs = []
        self.pdus = []

    @gr.msg_handler("freq", convert=True)
    def set_freq(self, freq):
        if freq < 0:
            raise ArithmeticError("negative frequency {}".format(freq))
        self.freqs.append(freq)

    @gr.pdu_handler("pdus")
    def on_pdu(self, meta, data):
        if meta.get("bad"):
            raise BufferError("bad PDU of {} items".format(len(data)))
        self.pdus.append((meta, data.tolist()))


########################################################################
# Stream blocks: every item of the stream is its own absolute offset
########################################################################
class tag_source(gr.sync_block):
    """Counts up from 0; tags the items in `offsets` with ('mark', offset)."""

    def __init__(self, offsets, nitems=NITEMS, chunk=97):
        super().__init__(out_sig=[F32])
        self.offsets = set(offsets)
        self.nitems = nitems
        self.chunk = chunk

    @gr.ports
    def work(self, *, out: F32):
        first = self.nitems_written(0)
        n = min(len(out), self.chunk, self.nitems - first)
        if n <= 0:
            return gr.WORK_DONE
        out[:n] = np.arange(first, first + n)
        for index in range(n):
            if first + index in self.offsets:
                self.add_tag(0, index, 'mark', first + index)
        return n


def marks(block, x):
    """(offset, the item at the index of the tag) for the 'mark' tags of this call"""
    return [(tag.offset, float(x[tag.index])) for tag in block.tags(0, key='mark')]


class tag_sink(gr.sync_block):
    """Keeps the tags it sees, by key, as (offset, value, the item at the index)."""

    def __init__(self):
        super().__init__()
        self.seen = {}
        self.nitems = 0

    @gr.ports
    def work(self, x: F32):
        for tag in self.tags():
            self.seen.setdefault(tag.key, []).append((tag.offset, tag.value, float(x[tag.index])))
        self.nitems += len(x)


class returning(gr.sync_block):
    """gr.ports, returning form: replaces every 'mark' tag by a 'seen' tag."""

    def __init__(self):
        super().__init__()
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.seen = []

    @gr.ports
    def work(self, x: F32) -> F32:
        self.seen += marks(self, x)
        for tag in self.tags(0):
            self.add_tag(0, tag.index, 'seen', tag.value)
        return x


class in_place(gr.sync_block):
    """The same with the output buffer as a keyword-only parameter."""
    msg_outputs = ["marks"]

    def __init__(self, fail_at=None):
        super().__init__()
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.seen = []
        self.fail_at = fail_at
        self.commands = []

    @gr.ports
    def work(self, x: F32, *, out: F32):
        out[:] = x
        self.seen += marks(self, x)
        for tag in self.tags(0):
            if tag.offset == self.fail_at:
                raise OverflowError("tag {} is too much".format(tag.offset))
            self.add_tag(0, tag.index, 'seen', tag.value)
            self.publish("marks", tag.value)

    @gr.msg_handler("in")
    def command(self, msg):
        self.commands.append(pmt.to_python(msg))


class in_place_history(gr.sync_block):
    """In-place form with a history: the arrays start history() - 1 items early."""
    HISTORY = 4

    def __init__(self):
        super().__init__()
        self.set_history(self.HISTORY)
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.seen = []
        self.lengths_fit = True

    @gr.ports
    def work(self, x: F32, *, out: F32):
        self.lengths_fit = self.lengths_fit and len(x) == len(out) + self.HISTORY - 1
        out[:] = x[self.HISTORY - 1:]
        self.seen += marks(self, x)
        for tag in self.tags():
            # the output starts history() - 1 items after the input array
            self.add_tag(0, tag.index - (self.HISTORY - 1), 'seen', tag.value)


class returning_history(gr.sync_block):
    """Returning form with a history."""
    HISTORY = 3

    def __init__(self):
        super().__init__()
        self.set_history(self.HISTORY)
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.seen = []

    @gr.ports
    def work(self, x: F32) -> F32:
        self.seen += marks(self, x)
        for tag in self.tags():
            self.add_tag(0, tag.index - (self.HISTORY - 1), 'seen', tag.value)
        return x[self.HISTORY - 1:]


class general(gr.basic_block):
    """Decorated general_work that uses half of its input in every call."""

    def __init__(self):
        super().__init__()
        self.set_tag_propagation_policy(gr.TPP_DONT)
        self.seen = set()

    @gr.ports
    def general_work(self, x: F32, *, out: F32):
        n = max(min(len(x), len(out)) // 2, 1)
        out[:n] = x[:n]
        # the tags of items that are not consumed are given again
        self.seen.update(marks(self, x))
        for tag in self.tags():
            if tag.index < n:
                self.add_tag(0, tag.index, 'seen', tag.value)
        self.consume(0, n)
        return n


OFFSETS = (0, 1, 96, 97, 500, 1234, 2998, 2999)
EXPECTED = [(offset, float(offset)) for offset in OFFSETS]
SEEN = [(offset, offset, float(offset)) for offset in OFFSETS]


########################################################################
# Tagged stream (packet) blocks
########################################################################
U8 = np.uint8


class packet_scale(gr.tagged_stream_block):
    """
    Multiplies every packet by a gain that is set by message, reports the
    length of each packet, notes the tags of the packet and tags its last
    item.
    """
    msg_outputs = ["report"]

    def __init__(self, length_tag_key="packet_len"):
        super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key=length_tag_key)
        self.gain = 1
        self.seen = []

    @gr.msg_handler("gain", convert=True)
    def set_gain(self, gain):
        self.gain = gain

    def work(self, input_items, output_items):
        packet = input_items[0]
        self.seen.append([(tag.index, tag.offset, tag.key, tag.value) for tag in self.tags()])
        self.marks = [(tag.index, tag.value) for tag in self.tags(0, key="mark")]
        self.lengths = self.tags(0, key="packet_len")
        output_items[0][:len(packet)] = self.gain * packet
        self.add_tag(0, len(packet) - 1, "last", len(packet))
        self.publish("report", len(packet))
        return len(packet)


class named_packets(gr.tagged_stream_block):
    """Named ports: the tags of the packet are found by port number."""

    def __init__(self):
        super().__init__(in_sig={"pkt": U8}, out_sig={"out": U8}, length_tag_key="packet_len")
        self.seen = []

    def work(self, input_items, output_items):
        n = len(input_items.pkt)
        self.seen.append([(tag.index, tag.key) for tag in self.tags(0)])
        output_items.out[:n] = input_items.pkt
        self.add_tag(0, 0, "first", True)
        return n


PACKET_TAGS = [(0, "packet_len", 2), (1, "mark", 7), (2, "packet_len", 3), (4, "mark", 9)]


def plain(tags):
    return [(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value)) for tag in tags]


class test_combined_pmt(gr_unittest.TestCase):

    def setUp(self):
        # A flowgraph that does not end would hang the test run.
        faulthandler.dump_traceback_later(60, exit=True)

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()

    def run_tagged(self, blk, **kwargs):
        tb = gr.top_block(**kwargs)
        src = tag_source(OFFSETS)
        snk = tag_sink()
        tb.connect(src, blk, snk)
        tb.run()
        del tb
        return snk

    # ------------------------------------------------------------------
    # gr.msg_handler, msg_outputs and publish() in a gr.msg_block
    # ------------------------------------------------------------------
    def test_001_msg_handler_and_publish_in_msg_block(self):
        first, second, snk, kept = adder(1), adder(10), keeper(), named_keeper()
        self.assertEqual([b.name() for b in (first, second, snk, kept)], ["adder", "adder", "keeper", "kept"])
        for blk in (first, snk, kept):
            self.assertEqual(ports_in(blk), ["in"])
            self.assertEqual(blk.input_signature().max_streams(), 0)
            self.assertEqual(blk.output_signature().max_streams(), 0)
        self.assertEqual(pmt.to_python(first.message_ports_out()), ["out"])

        tb = gr.top_block()
        tb.msg_connect(first, "out", second, "in")
        tb.msg_connect(second, "out", snk, "in")
        tb.msg_connect(second, "out", kept, "in")
        with tb:
            for value in (1, 2, 3):
                post(first, value)
            self.assertTrue(wait_until(lambda: len(snk.values) == 3 and len(kept.values) == 3))
        self.assertEqual(snk.values, [12, 13, 14])
        self.assertEqual(kept.values, [-12, -13, -14])
        self.assertIn("'adder'", repr(first))

    def test_002_publish_errors_name_the_block(self):
        blk = adder(1)
        with self.assertRaises(RuntimeError) as raised:
            blk.publish("status", 1)
        for fragment in ("adder", "'status'", "'out'"):
            self.assertIn(fragment, str(raised.exception))
        with self.assertRaises(TypeError):
            blk.publish("out", None)
        # registering a declared port by hand as well stays harmless
        self.assertIsNone(blk.message_port_register_out("out"))
        self.assertEqual(pmt.to_python(blk.message_ports_out()), ["out"])

    def test_003_no_block_definition_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class control(gr.msg_block):
                msg_outputs = ["out"]

                @gr.msg_handler("in")
                def handle(self, msg):
                    self.publish("out", msg)

            class child(control):
                msg_outputs = ["more"]

                @gr.msg_handler("other")
                def handle_other(self, msg):
                    pass

            class stream(gr.sync_block):
                msg_outputs = ["out"]

                def work(self, input_items, output_items):
                    return len(output_items[0])

                @gr.msg_handler("in")
                def handle(self, msg):
                    pass

            class only_messages(gr.sync_block):
                # no stream ports: work is never called, and none is needed
                msg_outputs = ["out"]

                @gr.msg_handler("in")
                def handle(self, msg):
                    pass

            class general_block(gr.basic_block):
                msg_outputs = ["out"]

                @gr.ports
                def general_work(self, x: F32, *, out: F32):
                    return 0

                @gr.msg_handler("in")
                def handle(self, msg):
                    pass

            made = [control(), child(), stream(in_sig=[F32], out_sig=[F32]), only_messages(), general_block(),
                    adder(1), keeper(), named_keeper(), refuser(), tag_source(()), tag_sink(), returning(),
                    in_place(), in_place_history(), returning_history(), general()]
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertEqual([b.name() for b in made[:5]],
                         ["control", "child", "stream", "only_messages", "general_block"])
        self.assertEqual(ports_in(made[1]), ["in", "other"])
        self.assertEqual(sorted(pmt.to_python(made[1].message_ports_out())), ["more", "out"])
        # A real mistake is still reported in a class that uses them.
        with self.assertWarnsRegex(gr.BlockDefinitionWarning, 'never called'):
            class mistaken(gr.sync_block):
                msg_outputs = ["out"]

                def general_work(self, input_items, output_items):
                    return 0

                @gr.msg_handler("in")
                def handle(self, msg):
                    pass
        with self.assertWarnsRegex(gr.BlockDefinitionWarning, 'cannot be called'):
            class mistaken(gr.sync_block):  # noqa: F811
                def work(self, items):
                    return 0

                @gr.msg_handler("in")
                def handle(self, msg):
                    pass

    # ------------------------------------------------------------------
    # tags() and add_tag() in a work decorated with gr.ports
    # ------------------------------------------------------------------
    def test_010_tags_in_returning_work(self):
        blk = returning()
        snk = self.run_tagged(blk)
        self.assertEqual(blk.seen, EXPECTED)
        self.assertEqual(snk.seen, {'seen': SEEN})
        self.assertEqual(snk.nitems, NITEMS)

    def test_011_tags_in_in_place_work(self):
        blk = in_place()
        snk = self.run_tagged(blk)
        self.assertEqual(blk.seen, EXPECTED)
        self.assertEqual(snk.seen, {'seen': SEEN})
        self.assertEqual(snk.nitems, NITEMS)

    def test_012_tags_in_decorated_general_work(self):
        blk = general()
        snk = self.run_tagged(blk)
        self.assertEqual(sorted(blk.seen), EXPECTED)
        self.assertEqual(snk.seen, {'seen': SEEN})
        self.assertEqual(snk.nitems, NITEMS)

    def test_013_tags_with_history(self):
        for blk in (in_place_history(), returning_history()):
            self.assertEqual(blk.history(), blk.HISTORY)
            snk = self.run_tagged(blk)
            # x[tag.index] is the tagged item, although x starts earlier
            self.assertEqual(blk.seen, EXPECTED)
            self.assertEqual(snk.seen, {'seen': SEEN})
            self.assertEqual(snk.nitems, NITEMS)
            self.assertTrue(getattr(blk, 'lengths_fit', True))

    def test_014_only_while_work_runs(self):
        for blk in (returning(), in_place(), general(), tag_source(())):
            self.assertIsNone(blk._work_items)
            with self.assertRaises(RuntimeError):
                blk.tags()
            with self.assertRaises(RuntimeError):
                blk.add_tag(0, 0, 'key', 1)
        # Called by hand, a decorated work has no items of a scheduler call either.
        blk = in_place()
        x = np.zeros(4, F32)
        with self.assertRaises(RuntimeError):
            blk.work([x], [x.copy()])
        # After a flowgraph has run, and after work() has raised, there are none left.
        blk = in_place()
        self.run_tagged(blk)
        self.assertIsNone(blk._work_items)
        for raise_block_errors in (False, True):
            blk = in_place(fail_at=500)
            if raise_block_errors:
                with self.assertRaises(OverflowError):
                    self.run_tagged(blk, raise_block_errors=True)
            else:
                tb = gr.top_block()
                src = tag_source(OFFSETS)
                snk = tag_sink()
                tb.connect(src, blk, snk)
                # the thread of blk ends, and the flowgraph stalls
                self.assertFalse(tb.run(timeout=0.3))
                del tb
            self.assertIn((500, 500.0), blk.seen)
            self.assertIsNone(blk._work_items)
            with self.assertRaises(RuntimeError):
                blk.tags()

    # ------------------------------------------------------------------
    # raise_block_errors
    # ------------------------------------------------------------------
    def test_020_tags_with_raise_block_errors(self):
        for blk in (returning(), in_place(), in_place_history(), general()):
            snk = self.run_tagged(blk, raise_block_errors=True)
            self.assertEqual(sorted(blk.seen), EXPECTED)
            self.assertEqual(snk.seen, {'seen': SEEN})
            self.assertEqual(snk.nitems, NITEMS)

    def test_021_error_in_work_that_reads_tags(self):
        blk = in_place(fail_at=1234)
        with self.assertRaises(OverflowError) as raised:
            self.run_tagged(blk, raise_block_errors=True)
        self.assertIs(raised.exception.block, blk)
        self.assertIn("tag 1234", str(raised.exception))
        if hasattr(BaseException, "add_note"):
            self.assertEqual(raised.exception.__notes__,
                             ["raised in work() of block 'in_place' (id {})".format(blk.unique_id())])
        # all tags of the call that failed were read, and none of a later call
        seen = [offset for offset, _ in blk.seen]
        self.assertIn(1234, seen)
        self.assertEqual(seen, list(OFFSETS[:len(seen)]))

    def test_022_error_in_declared_handler(self):
        tb = gr.top_block(raise_block_errors=True)
        src, blk, snk = adder(1), refuser(), keeper()
        tb.msg_connect(src, "out", blk, "in")
        tb.msg_connect(blk, "out", snk, "in")
        tb.start()
        # C++ calls the handler by the name of the method: that is what is guarded
        self.assertEqual(type(vars(blk)["on_command"]).__name__, "_guarded_callback")
        self.assertEqual(type(vars(src)["handle"]).__name__, "_guarded_callback")
        post(src, 1)
        post(src, 2)
        # no stop(): the error ends a flowgraph that would run forever
        with self.assertRaises(KeyError) as raised:
            tb.wait()
        self.assertIs(raised.exception.block, blk)
        if hasattr(BaseException, "add_note"):
            self.assertEqual(
                raised.exception.__notes__,
                ["raised in message handler on_command() of block 'refuser' (id {})".format(blk.unique_id())])
        # a block that failed takes no more messages
        self.assertEqual(blk.handled, 1)
        for block in (src, blk, snk):
            self.assertIsNone(block._block_error_sink)
            self.assertEqual([name for name in vars(block) if name in ("start", "stop", "handle", "on_command")],
                             [])
        # the handler is the method again, and can be called
        with self.assertRaises(KeyError):
            blk.on_command(pmt.PMT_NIL)

    def test_023_error_in_declared_handler_of_stream_block(self):
        class listener(in_place):
            @gr.msg_handler("in")
            def command(self, msg):
                raise LookupError("unknown: {}".format(pmt.to_python(msg)))

        tb = gr.top_block(raise_block_errors=True)
        src = tag_source((), nitems=10**9)
        blk = listener()
        snk = tag_sink()
        tb.connect(src, blk, snk)
        tb.start()
        post(blk, "tune")
        with self.assertRaises(LookupError) as raised:
            tb.wait()
        self.assertIn("unknown: tune", str(raised.exception))
        self.assertIs(raised.exception.block, blk)
        self.assertEqual(blk.name(), "listener")

    def test_024_handlers_without_error(self):
        tb = gr.top_block(raise_block_errors=True)
        src = tag_source(OFFSETS)
        blk = in_place()
        snk = tag_sink()
        values = keeper()
        tb.connect(src, blk, snk)
        tb.msg_connect(blk, "marks", values, "in")
        post(blk, {"gain": 3})
        tb.run()
        # the messages are handled by the thread of values, which run() does not wait for
        self.assertTrue(wait_until(lambda: len(values.values) == len(OFFSETS)))
        tb.stop()
        tb.wait()
        self.assertEqual(blk.commands, [{"gain": 3}])
        self.assertEqual(values.values, list(OFFSETS))
        self.assertEqual(snk.seen, {'seen': SEEN})

    def run_converting(self, port, msg):
        """Send msg to a converting block in a top block that raises block errors; return the block."""
        tb = gr.top_block(raise_block_errors=True)
        src, blk = adder(1), converting()
        tb.msg_connect(src, "out", blk, "freq")
        tb.start()
        # what C++ calls for these ports is kept on the block under a name of its own
        for name in ("_gr_msg_handler:freq", "_gr_msg_handler:pdus"):
            self.assertEqual(type(vars(blk)[name]).__name__, "_guarded_callback")
        self.assertNotIn("set_freq", vars(blk))
        post(blk, msg, port)
        post(blk, msg, port)
        try:
            # no stop(): an error ends a flowgraph that would run forever
            tb.wait()
        finally:
            self.assertIsNone(blk._block_error_sink)
            for name in ("_gr_msg_handler:freq", "_gr_msg_handler:pdus"):
                self.assertEqual(type(vars(blk)[name]).__name__, "function")
        return blk

    def assertHandlerNote(self, exc, blk, method):
        self.assertIs(exc.block, blk)
        if hasattr(BaseException, "add_note"):
            self.assertEqual(exc.__notes__, ["raised in message handler {}() of block 'converting' (id {})".format(
                method, blk.unique_id())])

    def test_025_error_in_converting_handler(self):
        with self.assertRaises(ArithmeticError) as raised:
            self.run_converting("freq", -1.5)
        self.assertIn("negative frequency -1.5", str(raised.exception))
        blk = raised.exception.block
        self.assertHandlerNote(raised.exception, blk, "set_freq")
        self.assertEqual(blk.freqs, [])
        # the method is not wrapped: called directly, it raises to its caller
        with self.assertRaises(ArithmeticError):
            blk.set_freq(-1)

    def test_026_error_in_pdu_handler(self):
        with self.assertRaises(BufferError) as raised:
            self.run_converting("pdus", pmt.cons(pmt.to_pmt({"bad": True}), pmt.init_u8vector(3, [1, 2, 3])))
        self.assertIn("bad PDU of 3 items", str(raised.exception))
        self.assertHandlerNote(raised.exception, raised.exception.block, "on_pdu")
        self.assertEqual(raised.exception.block.pdus, [])

    def test_027_conversion_errors(self):
        # no PDU for a pdu_handler: the method is not called
        with self.assertRaises(TypeError) as raised:
            self.run_converting("pdus", pmt.from_long(3))
        blk = raised.exception.block
        self.assertHandlerNote(raised.exception, blk, "on_pdu")
        for fragment in ("converting", "'pdus'", "on_pdu"):
            self.assertIn(fragment, str(raised.exception))
        self.assertEqual(blk.pdus, [])
        # a message without a Python counterpart for a converting msg_handler
        # (a symbol that is not UTF-8)
        unconvertible = pmt.deserialize_str(pmt.serialize_str(pmt.intern("ab"))[:-2] + b'\xff\xfe')
        with self.assertRaises(ValueError) as raised:
            self.run_converting("freq", unconvertible)
        blk = raised.exception.block
        self.assertHandlerNote(raised.exception, blk, "set_freq")
        for fragment in ("converting", "'freq'", "set_freq"):
            self.assertIn(fragment, str(raised.exception))
        self.assertEqual(blk.freqs, [])

    def test_028_converting_handlers_without_error(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tb = gr.top_block(raise_block_errors=True)
            src, blk = adder(0.5), converting()
            tb.msg_connect(src, "out", blk, "freq")
            with tb:
                post(src, 1)
                post(blk, pmt.cons(pmt.to_pmt({"n": 1}), pmt.init_u8vector(2, [7, 8])), "pdus")
                self.assertTrue(wait_until(lambda: blk.freqs and blk.pdus))
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertEqual((blk.name(), blk.freqs, blk.pdus), ("converting", [1.5], [({"n": 1}, [7, 8])]))
        self.assertEqual(ports_in(blk), ["freq", "pdus"])

    # ------------------------------------------------------------------
    # gr.chain and lists in connect()
    # ------------------------------------------------------------------
    def test_030_chain_and_fan(self):
        tb = gr.top_block()
        src = tag_source(OFFSETS)
        first, second = returning(), in_place()
        both = gr.chain("both", first, second)
        sinks = [tag_sink(), tag_sink()]
        values = [keeper(), keeper()]
        self.assertIsNone(tb.connect(src, both, sinks))
        for kept in values:
            tb.msg_connect(second, "marks", kept, "in")
        tb.run()
        self.assertTrue(wait_until(lambda: all(len(kept.values) == len(OFFSETS) for kept in values)))
        tb.stop()
        tb.wait()
        # first replaces the 'mark' tags by 'seen' tags, which second reads and replaces again
        self.assertEqual(first.seen, EXPECTED)
        self.assertEqual(second.seen, [])
        for snk in sinks:
            self.assertEqual(snk.seen, {'seen': SEEN})
            self.assertEqual(snk.nitems, NITEMS)
        for kept in values:
            self.assertEqual(kept.values, list(OFFSETS))
        self.assertEqual(both._chain_blocks, (first, second))
        self.assertEqual(len(tb.connections()), 3)

    def test_031_fan_in(self):
        class add(gr.sync_block):
            @gr.ports
            def work(self, a: F32, b: F32, *, out: F32):
                np.add(a, b, out=out)
                # both inputs carry the same tags
                assert [t.offset for t in self.tags(0)] == [t.offset for t in self.tags(1)]

        tb = gr.top_block(raise_block_errors=True)
        sources = [tag_source(OFFSETS), tag_source(OFFSETS)]
        blk = add()
        snk = tag_sink()
        tb.connect(sources, blk, snk)
        tb.run()
        self.assertEqual(snk.nitems, NITEMS)
        self.assertEqual(sorted(snk.seen['mark']),
                         sorted(2 * [(offset, offset, 2.0 * offset) for offset in OFFSETS]))

    # ------------------------------------------------------------------
    # tags() and add_tag() with per_item and with named ports
    # ------------------------------------------------------------------
    def test_032_tags_in_per_item_work(self):
        class per_item(gr.sync_block):
            def __init__(self):
                super().__init__()
                self.set_tag_propagation_policy(gr.TPP_DONT)
                self.seen = []

            @gr.ports(per_item=True)
            def work(self, x: F32) -> F32:
                # Called for one item, but the tags are those of the whole call the scheduler made,
                # and tag.index counts in that: every item is its own offset here, which finds it.
                for tag in self.tags(0, key='mark'):
                    if tag.offset == x:
                        self.seen.append((tag.offset, tag.value))
                        self.add_tag(0, tag.index, 'seen', tag.value)
                return x

        blk = per_item()
        self.assertEqual(blk.input_names(), ("x",))
        snk = self.run_tagged(blk, raise_block_errors=True)
        self.assertEqual(blk.seen, [(offset, offset) for offset in OFFSETS])
        self.assertEqual(snk.seen, {'seen': SEEN})
        self.assertEqual(snk.nitems, NITEMS)

    def test_033_tags_with_mapping_signature(self):
        class named(gr.sync_block):
            def __init__(self):
                super().__init__(in_sig={"samples": F32}, out_sig={"same": F32})
                self.set_tag_propagation_policy(gr.TPP_DONT)
                self.seen = []

            def work(self, inp, out):
                out.same[:] = inp.samples
                # tags() and add_tag() take the port number; the index is into the named buffer
                self.seen += [(tag.offset, float(inp.samples[tag.index])) for tag in self.tags(0, key='mark')]
                for tag in self.tags():
                    self.add_tag(0, tag.index, 'seen', tag.value)
                return len(out.same)

        blk = named()
        tb = gr.top_block()
        src, snk = tag_source(OFFSETS), tag_sink()
        tb.connect(src, (blk, "samples"))
        tb.connect((blk, "same"), (snk, "x"))
        tb.run()
        self.assertEqual(blk.seen, EXPECTED)
        self.assertEqual(snk.seen, {'seen': SEEN})
        self.assertEqual(snk.nitems, NITEMS)
        with self.assertRaisesRegex(RuntimeError, "only while work"):
            blk.tags()

    # ------------------------------------------------------------------
    # gr_unittest.run_block
    # ------------------------------------------------------------------
    def test_050_run_block_msg_handler_and_publish(self):
        class relay(gr.sync_block):
            msg_outputs = ["out"]

            def __init__(self):
                super().__init__(in_sig=None, out_sig=None)

            @gr.msg_handler("in")
            def handle(self, msg):
                self.publish("out", pmt.to_python(msg) + 1)

            @gr.msg_handler("command", convert=True)
            def command(self, value):
                if value == "fail":
                    raise ArithmeticError("command failed")
                self.publish("out", {"command": value})

        result = gr_unittest.run_block(relay(), messages={"in": [1, 41], "command": ["go"]}, timeout=TIMEOUT)
        self.assertIsNone(result.data)
        self.assertCountEqual([pmt.to_python(msg) for msg in result.messages["out"]],
                              [2, 42, {"command": "go"}])
        # what a handler raises is raised by run_block, be it called with the PMT or with a Python value
        with self.assertRaisesRegex(ArithmeticError, "command failed"):
            gr_unittest.run_block(relay(), messages={"command": ["fail"]}, timeout=TIMEOUT)
        with self.assertRaises(TypeError):
            gr_unittest.run_block(relay(), messages={"in": ["not a number"]}, timeout=TIMEOUT)
        # and the block is as it was
        blk = relay()
        before = dict(vars(blk))
        gr_unittest.run_block(blk, messages={"command": ["go"]}, timeout=TIMEOUT)
        self.assertEqual(vars(blk), before)

    def test_051_run_block_msg_block(self):
        result = gr_unittest.run_block(adder(10), messages={"in": [1, 2, 3]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["out"]], [11, 12, 13])
        # a handler whose method is not named like its function
        blk = refuser()
        with self.assertRaisesRegex(KeyError, "no such command"):
            gr_unittest.run_block(blk, messages={"in": [1]}, timeout=TIMEOUT)
        self.assertEqual(blk.handled, 1)

    def test_052_run_block_with_tags(self):
        data = np.arange(100, dtype=F32)
        for blk in (returning(), in_place()):
            result = gr_unittest.run_block(blk, data, in_tags=[(3, 'mark', 3), (0, 97, 'mark', 97)], tags=True)
            np.testing.assert_array_equal(result.data, data)
            self.assertEqual(blk.seen, [(3, 3.0), (97, 97.0)])
            # the blocks replace 'mark' by 'seen', made with add_tag()
            self.assertEqual([(tag.offset, pmt.to_python(tag.key), pmt.to_python(tag.value)) for tag in result.tags],
                             [(3, 'seen', 3), (97, 'seen', 97)])

    def test_053_run_block_stream_and_messages(self):
        # in_place publishes the offsets of the tags it sees on "marks"
        result = gr_unittest.run_block(in_place(), np.arange(50, dtype=F32), in_tags=[(7, 'mark', 7)],
                                       tags=True, messages=True)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["marks"]], [7])
        self.assertEqual([tag.offset for tag in result.tags], [7])

    # ------------------------------------------------------------------
    # gr.message_function next to gr.msg_handler
    # ------------------------------------------------------------------
    def test_060_message_function_between_msg_handler_blocks(self):
        @gr.message_function("in", "out")
        def double(msg, *, factor=2):
            return pmt.to_pmt(pmt.to_python(msg) * factor)

        first, func, last, kept = adder(1), double(factor=3), adder(100), keeper()
        self.assertEqual((func.name(), ports_in(func)), ("double", ["in"]))
        tb = gr.top_block(raise_block_errors=True)
        tb.msg_connect(first, "out", func, "in")
        tb.msg_connect(func, "out", last, "in")
        tb.msg_connect(last, "out", kept, "in")
        post(first, pmt.from_long(1))
        post(first, pmt.from_long(2))
        tb.start()
        self.assertTrue(wait_until(lambda: len(kept.values) == 2))
        tb.stop()
        tb.wait()
        self.assertEqual(kept.values, [106, 109])
        self.assertEqual(len(tb.msg_connections()), 3)
        self.assertEqual(tb.blocks(), [first, func, last, kept])

    def test_061_error_in_message_function(self):
        @gr.message_function("in", "out")
        def picky(msg):
            if pmt.to_python(msg) > 10:
                raise OverflowError("too large")
            return msg

        first, func, kept = adder(1), picky(), keeper()
        tb = gr.top_block(raise_block_errors=True)
        tb.msg_connect(first, "out", func, "in")
        tb.msg_connect(func, "out", kept, "in")
        post(first, pmt.from_long(1))
        post(first, pmt.from_long(20))
        with self.assertRaisesRegex(OverflowError, "too large") as caught:
            tb.start()
            tb.wait(TIMEOUT)
        self.assertIs(caught.exception.block, func)
        tb.stop()
        tb.wait()
        # The error stops the flowgraph, which may be before the block
        # downstream has handled the message that got through.
        self.assertIn(kept.values, ([], [2]))

    # ------------------------------------------------------------------
    # Tagged stream blocks
    # ------------------------------------------------------------------
    def test_070_tags_of_the_packet(self):
        blk = packet_scale()
        result = gr_unittest.run_block(blk, np.arange(1, 6, dtype=U8), in_tags=PACKET_TAGS, tags=True,
                                       messages=True)
        self.assertEqual(result.data.tolist(), [1, 2, 3, 4, 5])
        # index counts from the first item of the packet, offset from the start of the stream
        # and the length tags are left out, as by get_tags_in_window() of the block
        self.assertEqual(blk.seen, [[(1, 1, "mark", 7)], [(2, 4, "mark", 9)]])
        self.assertEqual(blk.marks, [(2, 9)])
        self.assertEqual(blk.lengths, [])
        # add_tag() counts from the first item of the output packet
        self.assertEqual(plain(result.tags), [(0, "packet_len", 2), (1, "last", 2),
                                              (2, "packet_len", 3), (4, "last", 3)])
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["report"]], [2, 3])

    def test_071_only_while_work_runs(self):
        blk = packet_scale()
        with self.assertRaisesRegex(RuntimeError, "only while work"):
            blk.tags()
        gr_unittest.run_block(blk, np.arange(2, dtype=U8), in_tags=[(0, "packet_len", 2)])
        with self.assertRaisesRegex(RuntimeError, "only while work"):
            blk.add_tag(0, 0, "late", 1)

    def test_072_msg_handler_and_msg_outputs(self):
        blk = packet_scale()
        self.assertEqual(ports_in(blk), ["gain"])
        self.assertEqual(pmt.to_python(blk.message_ports_out()), ["report"])
        # The handler runs before the block is given items.
        result = gr_unittest.run_block(blk, np.arange(1, 4, dtype=U8), in_tags=[(0, "packet_len", 3)],
                                       messages={"gain": [3]})
        self.assertEqual(blk.gain, 3)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["report"]], [3])
        self.assertIn(result.data.tolist(), ([3, 6, 9], [1, 2, 3]))

    def test_073_named_ports(self):
        blk = named_packets()
        result = gr_unittest.run_block(blk, np.arange(1, 6, dtype=U8), in_tags=PACKET_TAGS, tags=True)
        self.assertEqual(result.data.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(blk.seen, [[(1, "mark")], [(2, "mark")]])
        self.assertEqual(plain(result.tags), [(0, "first", True), (0, "packet_len", 2),
                                              (2, "first", True), (2, "packet_len", 3)])

    def test_074_no_length_tag_key(self):
        # Without a key the block is a general block; tags() gives those of all the items.
        class every(gr.tagged_stream_block):
            def __init__(self):
                super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key="")
                self.seen = []

            def work(self, input_items, output_items):
                n = min(len(input_items[0]), len(output_items[0]))
                self.seen.extend((tag.offset, tag.key) for tag in self.tags())
                output_items[0][:n] = input_items[0][:n]
                self.consume_each(n)
                return n

        blk = every()
        out = gr_unittest.run_block(blk, np.arange(5, dtype=U8), in_tags=[(1, "a", 1), (4, "b", 2)])
        self.assertEqual(out.tolist(), [0, 1, 2, 3, 4])
        # A tag is given again if its item was not consumed.
        self.assertEqual(sorted(set(blk.seen)), [(1, "a"), (4, "b")])

    def test_075_error_with_raise_block_errors(self):
        class failing(packet_scale):
            def work(self, input_items, output_items):
                self.tags()
                raise ValueError("bad packet")

        blk = failing()
        src = gr_unittest.array_source(np.arange(3, dtype=U8), tags=[(0, "packet_len", 3)])
        snk = gr_unittest.array_sink(U8)
        tb = gr.top_block(raise_block_errors=True)
        tb.connect(src >> blk >> snk)
        with self.assertRaisesRegex(ValueError, "bad packet") as caught:
            tb.run()
        self.assertIs(caught.exception.block, blk)
        with self.assertRaisesRegex(RuntimeError, "only while work"):
            blk.tags()

    def test_076_chain_with_message_ports(self):
        blk, kept = packet_scale(), keeper()
        src = gr_unittest.array_source(np.arange(1, 5, dtype=U8), tags=[(0, "packet_len", 4)])
        snk = gr_unittest.array_sink(U8)
        tb = gr.top_block()
        tb.connect(src >> blk[0] >> snk)
        tb.msg_connect(blk, "report", kept, "in")
        tb.run()
        self.assertEqual(snk.data().tolist(), [1, 2, 3, 4])
        self.assertTrue(wait_until(lambda: kept.values == [4]))

    # ------------------------------------------------------------------
    # The namespace
    # ------------------------------------------------------------------
    def test_040_names(self):
        for name in ('msg_handler', 'pdu_handler', 'msg_block', 'ports', 'vector', 'chain', 'WorkTag',
                     'BlockDefinitionWarning', 'block_methods', 'message_function', 'stream_port'):
            self.assertTrue(hasattr(gr, name), name)
        for name in ('tags', 'add_tag', 'publish', 'msg_outputs'):
            self.assertTrue(hasattr(gr.msg_block, name), name)
            self.assertFalse(hasattr(gr, name), name)


if __name__ == '__main__':
    gr_unittest.run(test_combined_pmt)
