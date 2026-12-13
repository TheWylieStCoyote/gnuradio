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

Then the types: message ports typed by the annotation of a handler and by
msg_outputs, gr.message_ports, gr.message_class and the check in
msg_connect(); gr.tag_key, in_tags and out_tags, gr.tag_info and
gr.check_tags, with all of the above.

And the shapes: sliding windows, gr.matrix, port shapes that depend on
parameters and batched function blocks, beside tags() and add_tag(),
declared tags, and message ports with types.

And the rest: state= of the function blocks with typed message ports and
beside declared tags, gr.record streams in a block with gr.MessageIn,
gr.MessageOut and declared tags, shaped gr.Array messages between port
attributes, and the attribute state of a block.
"""

import faulthandler
import time
import typing
import warnings

import numpy as np
import pmt

from gnuradio import gr, gr_unittest
from gnuradio.gr.pubsub import pubsub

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


########################################################################
# Typed message ports
########################################################################
@gr.message_class
class Tune:
    freq: float
    gain: float = 0.0


class typed_tuner(gr.msg_block):
    """Takes a frequency, a float, and reports twice the frequency and a status."""
    msg_outputs = {"freq": float, "status": str}

    def __init__(self):
        super().__init__()
        self.freqs = []

    @gr.msg_handler("freq")
    def set_freq(self, freq: float):
        self.freqs.append(freq)
        self.publish("freq", 2 * freq)

    @gr.msg_handler("tune")
    def tune(self, cmd: Tune):
        self.freqs.append(cmd)

    @gr.msg_handler("careless")
    def careless(self, count: int):
        # sends what the port was not declared with
        self.publish("status", count)


class typed_packets(gr.tagged_stream_block):
    """A tagged stream block with a typed handler and a typed output."""
    msg_outputs = {"lengths": int}

    def __init__(self):
        super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key="packet_len")
        self.gain = 1

    @gr.msg_handler("gain")
    def set_gain(self, gain: int):
        self.gain = gain

    def work(self, input_items, output_items):
        n = len(input_items[0])
        output_items[0][:n] = self.gain * input_items[0]
        self.publish("lengths", n)
        return n


########################################################################
# Typed tag keys and declared tags
########################################################################
MARK = gr.tag_key("mark", int)
SEEN_KEY = gr.tag_key("seen", float)
PACKET_LEN = gr.tag_keys.PACKET_LEN


class declaring(gr.sync_block):
    """Named ports and declared tags: reads 'mark' as an int, adds 'seen'."""

    def __init__(self, out_key="seen"):
        super().__init__(in_sig={"x": F32}, out_sig={"y": F32}, in_tags={"mark": int}, out_tags=[SEEN_KEY])
        self.out_key = out_key
        self.read = []

    def work(self, input_items, output_items):
        # by the name that in_tags declared: as with the gr.tag_key
        for tag in self.tags(0, key="mark"):
            self.read.append((type(tag).__name__, tag.offset, tag.value))
            self.add_tag(0, tag.index, self.out_key, float(input_items.x[tag.index]))
        output_items.y[:] = input_items.x
        return len(output_items.y)


class declaring_ports(gr.sync_block):
    """The ports from the signature of work(), the tags declared per port."""

    def __init__(self):
        super().__init__(in_tags={0: [MARK]}, out_tags={0: {"twice": int}})

    @gr.ports
    def work(self, x: F32) -> F32:
        for tag in self.tags(0, key=MARK):
            self.add_tag(0, tag.index, "twice", 2 * tag.value)
        return x


class declaring_packets(gr.tagged_stream_block):
    """Declared tags in a tagged stream block: index counts from the first item of the packet."""

    def __init__(self, **tags):
        super().__init__(in_sig=[U8], out_sig=[U8], length_tag_key="packet_len", **tags)
        self.read = []

    def work(self, input_items, output_items):
        n = len(input_items[0])
        for tag in self.tags(0, key=MARK):
            self.read.append((type(tag).__name__, tag.index, tag.offset, tag.value))
            self.add_tag(0, tag.index, MARK, tag.value + 1)
        self.keys = [tag.key for tag in self.tags()]
        output_items[0][:n] = input_items[0]
        return n


class quiet(gr.sync_block):
    """A block that may say what tags it needs and adds, and does nothing."""

    def __init__(self, name, nin=1, nout=1, **tags):
        super().__init__(name, [F32] * nin, [F32] * nout, **tags)

    def work(self, input_items, output_items):
        return -1


class wrapped(gr.hier_block2):
    """A hier block around one block, itself in a hier block if depth is 2."""

    def __init__(self, inner, depth=1):
        super().__init__("wrapped", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))
        self.inner = inner if depth == 1 else wrapped(inner, depth - 1)
        self.connect(self, self.inner, self)


class window_of_matrices(gr.decim_block):
    """
    A window in a class, with all the rest: frames of three matrices, one every two; typed message
    ports; declared tags, read and added in work.
    """
    msg_outputs = {"peaks": gr.Array[F32]}

    def __init__(self):
        gr.decim_block.__init__(self, in_tags={'mark': int}, out_tags=[gr.tag_key('frame', int)])
        self.weights = np.ones(3, F32)
        self.marks = []

    @gr.msg_handler("weights")
    def set_weights(self, weights: gr.Array[F32]):
        self.weights = weights

    @gr.ports(window=3, hop=2)
    def work(self, x: gr.matrix(F32, 2, 2)) -> gr.matrix(F32, 2, 2):
        for tag in self.tags(0, key='mark'):
            # tag.index counts the items that work was given, of which frame j is those from 2 * j
            # on: the tagged item is in every frame that holds it
            held = [(j, tag.index - 2 * j) for j in range(len(x)) if 0 <= tag.index - 2 * j < 3]
            self.marks.append((tag.offset, tag.value, [x[j, k].tolist() for j, k in held]))
            self.add_tag(0, held[0][0], 'frame', tag.value)
        out = np.einsum('fwij,w->fij', x, self.weights)
        self.publish("peaks", out.max(axis=(1, 2)))
        return out


@gr.sync_function(window="w", hop="w")
def blocks_of(x: F32, *, w=6) -> gr.vector(F32, "w"):
    return x


@gr.sync_function(batched=True)
def gram(x: gr.matrix(F32, "m", "n"), *, m=2, n=3) -> gr.matrix(F32, "m", "m"):
    return x @ np.swapaxes(x, -1, -2)


IQ16 = gr.record(i=np.int16, q=np.int16)
C64 = np.complex64


@gr.sync_function(state=lambda: {"total": 0.0, "calls": 0})
def running_sum(x: F32, *, state) -> F32:
    """The sum of all items so far: wrong at once if the state were lost or shared."""
    y = state["total"] + np.cumsum(x, dtype=np.float64)
    state["total"] = float(y[-1])
    state["calls"] += 1
    return y


class record_scaler(gr.sync_block):
    """Records in, complex out; a message port of each direction as an attribute, and declared tags."""
    scale = gr.MessageIn(int)
    peak = gr.MessageOut(gr.Array[np.int16, (2,)])

    def __init__(self):
        super().__init__(in_sig={"x": IQ16}, out_sig={"y": C64}, in_tags=[MARK], out_tags={"scaled": int})
        self.factor = 1
        self.read = []

    @scale.handler
    def set_scale(self, factor):
        self.factor = factor

    def work(self, input_items, output_items):
        x = input_items.x
        for tag in self.tags(0, key=MARK):
            self.read.append((tag.offset, tag.value, int(x["i"][tag.index])))
            self.add_tag(0, tag.index, "scaled", tag.value * self.factor)
        output_items.y[:] = self.factor * (x["i"] + 1j * x["q"])
        self.peak.publish(np.array([x["i"].max(), x["q"].min()], np.int16))
        return len(x)


class weights_source(gr.msg_block):
    out = gr.MessageOut(gr.Array[C64, (4, 4)])
    wide = gr.MessageOut(gr.Array[C64, (2, 8)])
    real = gr.MessageOut(gr.Array[F32, (4, 4)])


class weights_sink(gr.msg_block):
    in_ = gr.MessageIn(gr.Array[C64, (4, 4)])

    def __init__(self):
        super().__init__()
        self.got = []

    @in_.handler
    def set_weights(self, weights):
        self.got.append(weights)


def kinds(findings):
    """What gr.check_tags() found, by block: the blocks come in no fixed order."""
    found = [(finding.kind, finding.block.name(), finding.port, finding.key.name) for finding in findings]
    return sorted(found, key=lambda finding: finding[1])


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
    # Typed message ports
    # ------------------------------------------------------------------
    def test_080_typed_ports_of_a_msg_block(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            class local(gr.msg_block):
                msg_outputs = {"out": typing.Optional[float]}

                @gr.msg_handler("in")
                def handle(self, value: typing.List[int]):
                    self.publish("out", float(sum(value)))

            class stream(gr.sync_block):
                msg_outputs = {"out": str}

                def work(self, input_items, output_items):
                    return len(output_items[0])

                @gr.msg_handler("in")
                def handle(self, value: float):
                    pass

            made = [local(), stream(in_sig=[F32], out_sig=[F32]), typed_tuner(), typed_packets()]
        # a typed handler and a typed msg_outputs are no mistake in the definition of a block
        self.assertEqual([str(w.message) for w in caught], [])
        # the default names
        self.assertEqual([blk.name() for blk in made], ["local", "stream", "typed_tuner", "typed_packets"])
        blk = made[2]
        inputs, outputs = gr.message_ports(blk)
        self.assertEqual(inputs.names(), ("careless", "freq", "system", "tune"))
        self.assertEqual([port.type for port in inputs], [int, float, None, Tune])
        self.assertEqual(outputs.names(), ("freq", "status"))
        self.assertEqual([port.type for port in outputs], [float, str])
        self.assertEqual(repr(outputs["status"]), "<gr.message_port output 'status' of typed_tuner 'typed_tuner': str>")
        # as before, the ports are those the block lists
        self.assertEqual(ports_in(blk), ["careless", "freq", "tune"])
        self.assertEqual(gr.message_ports(made[0]).outputs["out"].type, typing.Optional[float])
        result = gr_unittest.run_block(made[0], messages={"in": [[1, 2, 3]]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["out"]], [6.0])

    def test_081_message_ports_beside_stream_ports(self):
        blk = typed_packets()
        for ports, kind in ((gr.message_ports(blk), gr.message_port), (gr.stream_ports(blk), gr.stream_port)):
            # the pair, its two attributes, and each side a tuple of ports
            inputs, outputs = ports
            self.assertIs(ports.inputs, ports[0])
            self.assertIs(ports.outputs, ports[1])
            self.assertEqual(len(ports), 2)
            for side, direction in ((inputs, "input"), (outputs, "output")):
                self.assertIsInstance(side, tuple)
                for port in side:
                    self.assertIsInstance(port, kind)
                    self.assertIs(port.block, blk)
                    self.assertEqual(port.direction, direction)
                self.assertEqual(side.names(), tuple(port.name for port in side))
                with self.assertRaises(KeyError):
                    side["no such port"]
        self.assertEqual(gr.message_ports(blk).inputs.names(), ("gain", "system"))
        self.assertEqual(gr.message_ports(blk).inputs["gain"].type, int)
        self.assertEqual(gr.message_ports(blk).outputs["lengths"].type, int)
        # stream ports are found by name where they have one, and are not among the message ports
        named = declaring()
        self.assertEqual(gr.stream_ports(named).inputs.names(), ("x",))
        self.assertIs(gr.stream_ports(named).inputs["x"].dtype, gr.stream_ports(named)[0][0].dtype)
        self.assertEqual(gr.stream_ports(named).outputs["y"], named.outputs[0])
        self.assertEqual(gr.stream_ports(blk).inputs.names(), (None,))
        self.assertEqual(gr.stream_ports(blk), (blk.inputs, blk.outputs))
        self.assertEqual(gr.message_ports(named), ((gr.message_ports(named).inputs["system"],), ()))
        self.assertEqual(gr.stream_ports(typed_tuner()), ((), ()))

    def test_082_typed_ports_of_a_tagged_stream_block(self):
        blk = typed_packets()
        result = gr_unittest.run_block(blk, np.arange(1, 6, dtype=U8), in_tags=PACKET_TAGS, tags=True,
                                       messages={"gain": [1]}, timeout=TIMEOUT)
        self.assertEqual(result.data.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["lengths"]], [2, 3])
        # a message of another type is refused, by the port and by the name of the handler
        with self.assertRaises(gr.MessageTypeError) as raised:
            gr_unittest.run_block(typed_packets(), np.arange(2, dtype=U8), in_tags=[(0, "packet_len", 2)],
                                  messages={"gain": [1.5]}, timeout=TIMEOUT)
        self.assertEqual((raised.exception.expected, raised.exception.received), ("int", "float (1.5)"))
        for fragment in ("typed_packets", "'gain'", "set_gain"):
            self.assertIn(fragment, str(raised.exception))

    def test_083_run_block_with_typed_messages(self):
        blk = typed_tuner()
        result = gr_unittest.run_block(blk, messages={"freq": [1.5, 2], "tune": [{"freq": 3.0}, Tune(4.0, 1.0)]},
                                       timeout=TIMEOUT)
        self.assertCountEqual(blk.freqs, [1.5, 2, Tune(3.0), Tune(4.0, 1.0)])
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["freq"]], [3.0, 4])
        self.assertEqual(result.messages["status"], [])
        # the error of a handler is raised by run_block: for the message that arrives ...
        with self.assertRaisesRegex(gr.MessageTypeError, "handler set_freq: expected float, received str") as raised:
            gr_unittest.run_block(typed_tuner(), messages={"freq": ["fast"]}, timeout=TIMEOUT)
        self.assertIsInstance(raised.exception, TypeError)
        with self.assertRaisesRegex(gr.MessageTypeError, "Tune.freq: expected float, received str"):
            gr_unittest.run_block(typed_tuner(), messages={"tune": [{"freq": "fast"}]}, timeout=TIMEOUT)
        # ... and for the message that the handler sends
        with self.assertRaisesRegex(gr.MessageTypeError, "publish.*'status': expected str, received int"):
            gr_unittest.run_block(typed_tuner(), messages={"careless": [3]}, timeout=TIMEOUT)

    def test_084_message_type_error_with_raise_block_errors(self):
        for port, value, method in (("freq", "fast", "set_freq"), ("careless", 3, "careless")):
            tb = gr.top_block(raise_block_errors=True)
            blk, snk = typed_tuner(), keeper()
            tb.msg_connect(blk, "freq", snk, "in")
            tb.start()
            post(blk, value, port)
            # no stop(): the error ends the flowgraph, as that of every other handler does
            with self.assertRaises(gr.MessageTypeError) as raised:
                tb.wait()
            self.assertIs(raised.exception.block, blk)
            if hasattr(BaseException, "add_note"):
                self.assertEqual(
                    raised.exception.__notes__,
                    ["raised in message handler {}() of block 'typed_tuner' (id {})".format(method, blk.unique_id())])
            # the method is not called for a message of another type
            self.assertEqual(blk.freqs, [])
            self.assertEqual(snk.values, [])
            self.assertIsNone(blk._block_error_sink)

    def test_085_typed_msg_connect_and_msg_connections(self):
        src, dst, other = typed_tuner(), typed_tuner(), keeper()
        tb = gr.top_block()
        for args in ((src, "status", dst, "freq"), ((src, "status"), (dst, "freq")),
                     (src, pmt.intern("status"), dst, pmt.intern("freq")), (src["status"], dst["freq"])):
            with self.assertRaisesRegex(gr.MessageTypeError, "sends str.*takes float"):
                tb.msg_connect(*args)
        # nothing was connected, and nothing recorded
        self.assertEqual(tb.msg_connections(), [])
        self.assertEqual(tb.blocks(), [])
        tb.msg_connect(src, "freq", dst, "freq")
        tb.msg_connect((src, "status"), (other, "in"))      # a port without type takes anything
        self.assertEqual(tb.msg_connections(), [(src, "freq", dst, "freq"), (src, "status", other, "in")])
        self.assertEqual(tb.blocks(), [src, dst, other])
        with tb:
            post(src, 1.5, "freq")
            self.assertTrue(wait_until(lambda: dst.freqs == [3.0]))
        tb.msg_disconnect(src, "freq", dst, "freq")
        self.assertEqual(tb.msg_connections(), [(src, "status", other, "in")])
        # a hier block with typed ports: checked outside and inside
        hier = gr.hier_block2("hier", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
        hier.message_port_register_hier_in("freq", type=float)
        inner = typed_tuner()
        hier.msg_connect(hier, "freq", inner, "freq")
        with self.assertRaisesRegex(gr.MessageTypeError, "takes int"):
            hier.msg_connect(hier, "freq", inner, "careless")
        with self.assertRaisesRegex(gr.MessageTypeError, "sends str"):
            tb.msg_connect(src, "status", hier, "freq")
        tb.msg_connect(src, "freq", hier, "freq")
        self.assertEqual(hier.msg_connections(), [(hier, "freq", inner, "freq")])
        self.assertEqual(gr.message_ports(hier).inputs["freq"].type, float)

    def test_086_typed_message_function(self):
        @gr.message_function("in", "out")
        def double(freq: float, *, factor=2) -> float:
            return factor * freq

        @gr.message_function("in", "out")
        def untyped(msg):
            return msg

        @gr.message_function("in", "out")
        def careless(count: int) -> str:
            return count

        blk = double(factor=3)
        self.assertEqual(blk.name(), "double")
        self.assertEqual([gr.message_ports(blk).inputs["in"].type, gr.message_ports(blk).outputs["out"].type],
                         [float, float])
        self.assertEqual([port.type for side in gr.message_ports(untyped()) for port in side], [None, None, None])
        result = gr_unittest.run_block(blk, messages={"in": [1.5, 2]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["out"]], [4.5, 6])
        with self.assertRaisesRegex(gr.MessageTypeError, "double.*'in': expected float, received str"):
            gr_unittest.run_block(double(), messages={"in": ["fast"]}, timeout=TIMEOUT)
        with self.assertRaisesRegex(gr.MessageTypeError, "publish.*'out': expected str, received int"):
            gr_unittest.run_block(careless(), messages={"in": [3]}, timeout=TIMEOUT)
        with self.assertRaisesRegex(TypeError, "gr.message_function: .*set can't be the type of a message"):
            @gr.message_function("in")
            def unsupported(msg: set):
                pass
        # between a typed handler and a typed output, compared by msg_connect()
        src, blk, dst = typed_tuner(), double(factor=3), typed_tuner()
        tb = gr.top_block(raise_block_errors=True)
        with self.assertRaisesRegex(gr.MessageTypeError, "sends str.*takes float"):
            tb.msg_connect(src, "status", blk, "in")
        with self.assertRaisesRegex(gr.MessageTypeError, "sends str.*takes float"):
            tb.msg_connect(careless(), "out", dst, "freq")
        tb.msg_connect(src, "freq", blk, "in")
        tb.msg_connect(blk, "out", dst, "freq")
        tb.start()
        post(src, 1.0, "freq")
        self.assertTrue(wait_until(lambda: dst.freqs == [6.0]))
        # its error reaches the caller as that of a handler does
        post(blk, "fast")
        with self.assertRaises(gr.MessageTypeError) as raised:
            tb.wait()
        self.assertIs(raised.exception.block, blk)

    def test_087_publish_of_a_block_that_is_a_pubsub(self):
        class both(gr.msg_block, pubsub):
            msg_outputs = {"out": float}

            def __init__(self):
                gr.msg_block.__init__(self)
                pubsub.__init__(self)

        blk = both()
        # blk.publish is that of the block, and checks the type of the port
        self.assertEqual(both.publish, gr.msg_block.publish)
        blk.publish("out", 1.5)
        with self.assertRaisesRegex(gr.MessageTypeError, "both, message port 'out': expected float"):
            blk.publish("out", "high")
        # and pubsub.publish(blk, key, function) is the other
        pubsub.publish(blk, "level", lambda: 7)
        self.assertEqual(blk["level"], 7)

    # ------------------------------------------------------------------
    # Typed tag keys and declared tags
    # ------------------------------------------------------------------
    def test_090_declared_tags_with_named_ports(self):
        blk = declaring()
        self.assertEqual(blk.name(), "declaring")
        info = gr.tag_info(blk)
        self.assertEqual(repr(info), "<gr.tag_info of 'declaring': needs [mark: int], emits [seen: float]>")
        self.assertEqual([tag.key for tag in info.needs + info.emits], [MARK, SEEN_KEY])
        data = np.arange(10, dtype=F32)
        # run_block takes the tags by the name of the key or by the gr.tag_key
        for key in ("mark", MARK):
            blk = declaring()
            result = gr_unittest.run_block(blk, data, in_tags=[(3, key, 7), (8, key, 9)], tags=True)
            np.testing.assert_array_equal(result.data, data)
            self.assertEqual(blk.read, [("TypedWorkTag", 3, 7), ("TypedWorkTag", 8, 9)])
            self.assertEqual(sorted(plain(result.tags)),
                             [(3, "mark", 7), (3, "seen", 3.0), (8, "mark", 9), (8, "seen", 8.0)])
        # a tag whose value is not of the declared type, and a tag that was not declared
        with self.assertRaisesRegex(TypeError, "block 'declaring', input 0: the value of a tag 'mark' is int"):
            gr_unittest.run_block(declaring(), data, in_tags=[(3, "mark", "x")])
        with self.assertRaisesRegex(ValueError, "'other' is not among the tags.*out_tags: 'seen'"):
            gr_unittest.run_block(declaring(out_key="other"), data, in_tags=[(3, "mark", 7)])
        with self.assertRaisesRegex(TypeError, "the value of a tag 'mark' is int, not str"):
            gr_unittest.run_block(declaring(), data, in_tags=[(3, MARK, "x")])

    def test_091_declared_tags_with_gr_ports(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blk = declaring_ports()
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertEqual(blk.name(), "declaring_ports")
        self.assertEqual(repr(gr.tag_info(blk)),
                         "<gr.tag_info of 'declaring_ports': needs [0: mark: int], emits [0: twice: int]>")
        for kwargs in ({}, {"raise_block_errors": True}):
            blk = declaring_ports()
            snk = self.run_tagged(blk, **kwargs)
            self.assertEqual(snk.nitems, NITEMS)
            self.assertEqual(snk.seen["twice"], [(offset, 2 * offset, float(offset)) for offset in OFFSETS])

        class undeclared(declaring_ports):
            @gr.ports
            def work(self, x: F32) -> F32:
                self.add_tag(0, 0, "other", 1)
                return x

        blk = undeclared()
        with self.assertRaisesRegex(ValueError, "block 'undeclared', output 0: a tag 'other'") as raised:
            self.run_tagged(blk, raise_block_errors=True)
        self.assertIs(raised.exception.block, blk)

    def test_092_function_blocks_declare_no_tags(self):
        @gr.sync_function
        def copy(x: F32) -> F32:
            return x

        blk = copy()
        info = gr.tag_info(blk)
        self.assertFalse(info)
        self.assertIsNone(info.needs)
        self.assertIsNone(info.emits)
        with self.assertRaisesRegex(TypeError, "in_tags"):
            copy(in_tags={"mark": int})
        # a block that says nothing may emit anything: nothing is missing behind it
        src, snk = quiet("src", 0, 1, out_tags=[]), quiet("snk", 1, 0, in_tags=[MARK])
        tb = gr.top_block()
        tb.connect(src >> blk >> snk)
        self.assertEqual(gr.check_tags(tb), [])

    def test_093_declared_tags_of_a_tagged_stream_block(self):
        tags = PACKET_TAGS
        expected_read = [("TypedWorkTag", 1, 1, 7), ("TypedWorkTag", 2, 4, 9)]
        expected_tags = [(0, "packet_len", 2), (1, "mark", 8), (2, "packet_len", 3), (4, "mark", 10)]
        for declared in ({}, {"in_tags": [MARK], "out_tags": [MARK]},
                         {"in_tags": {0: {"mark": int}}, "out_tags": {0: [MARK, PACKET_LEN]}}):
            blk = declaring_packets(**declared)
            result = gr_unittest.run_block(blk, np.arange(1, 6, dtype=U8), in_tags=tags, tags=True)
            self.assertEqual(result.data.tolist(), [1, 2, 3, 4, 5])
            # index counts from the first item of the packet, with typed keys as without
            self.assertEqual(blk.read, expected_read)
            self.assertEqual(blk.keys, ["mark"])
            # the block writes the length tags and copies the tags of the packet, whatever out_tags says
            self.assertEqual(plain(result.tags), expected_tags)
            info = gr.tag_info(blk)
            self.assertEqual(bool(info), bool(declared))
            if declared:
                # the length tag is declared with the rest
                self.assertEqual(info.needs_on(0)["packet_len"].key, PACKET_LEN)
                self.assertEqual(info.emits_on(0)["packet_len"].key, PACKET_LEN)
                self.assertEqual(sorted(info.needs_on(0)), ["mark", "packet_len"])
                self.assertEqual(sorted(info.emits_on(0)), ["mark", "packet_len"])
        # what the block declares for the length tag itself is kept
        blk = declaring_packets(in_tags=[gr.tag_key("packet_len", np.uint32)])
        self.assertEqual(gr.tag_info(blk).needs_on(0)["packet_len"].type, np.uint32)
        self.assertIsNone(gr.tag_info(blk).emits)
        # a tag that was not declared, and a value of another type, in a packet
        blk = declaring_packets(in_tags=[], out_tags=[])
        with self.assertRaisesRegex(ValueError, "a tag 'mark' is not among the tags.*'packet_len'"):
            gr_unittest.run_block(blk, np.arange(1, 6, dtype=U8), in_tags=tags)
        with self.assertRaisesRegex(TypeError, "input 0: the value of a tag 'mark' is int"):
            gr_unittest.run_block(declaring_packets(), np.arange(1, 6, dtype=U8),
                                  in_tags=[(0, "packet_len", 5), (1, "mark", 1.5)])

    def test_094_check_tags_before_start(self):
        src = quiet("src", 0, 1, out_tags=[PACKET_LEN])
        mid = declaring()
        snk = quiet("snk", 1, 0, in_tags=[PACKET_LEN, SEEN_KEY, MARK])
        tb = gr.top_block()
        tb.connect(src >> mid >> snk)
        # known before the flowgraph was started: 'mark' is needed twice and emitted by no block
        self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "declaring", 0, "mark"), ("missing", "snk", 0, "mark")])
        self.assertEqual(kinds(gr.check_tags(connections=[(c.src, c.dst) for c in tb.connections()])),
                         [("missing", "declaring", 0, "mark"), ("missing", "snk", 0, "mark")])
        with self.assertRaisesRegex(ValueError, "needs a tag 'mark'"):
            gr.check_tags(tb, raise_errors=True)
        # it follows what is connected now
        tb.disconnect(src, mid)
        marking = quiet("marking", 0, 1, out_tags={"mark": str, "packet_len": int})
        tb.connect(marking, (mid, "x"))
        self.assertEqual(kinds(gr.check_tags(tb)), [("type", "declaring", 0, "mark"), ("type", "snk", 0, "mark")])
        tb.disconnect_all()
        with self.assertRaisesRegex(RuntimeError, "no stream connections"):
            gr.check_tags(tb)
        # a list in connect(): the tag is emitted by one of the two blocks that feed the adder
        both = quiet("both", 2, 1, out_tags=[])
        tb = gr.top_block()
        tb.connect([src, quiet("other", 0, 1, out_tags=[])], both, [snk, quiet("end", 1, 0, in_tags=[PACKET_LEN])])
        self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "snk", 0, "seen"), ("missing", "snk", 0, "mark")])
        both.set_tag_propagation_policy(gr.TPP_ONE_TO_ONE)
        self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "snk", 0, "seen"), ("missing", "snk", 0, "mark")])
        both.set_tag_propagation_policy(gr.TPP_DONT)
        self.assertEqual(kinds(gr.check_tags(tb)),
                         [("missing", "end", 0, "packet_len"), ("missing", "snk", 0, "packet_len"),
                          ("missing", "snk", 0, "seen"), ("missing", "snk", 0, "mark")])

    def test_095_check_tags_inside_hier_blocks(self):
        def flowgraph(src_tags, inner, depth):
            tb = gr.top_block()
            src, snk = quiet("src", 0, 1, out_tags=src_tags), quiet("snk", 1, 0, in_tags=[PACKET_LEN, MARK])
            hier = wrapped(inner, depth)
            tb.connect(src, hier, snk)
            tb.kept = (src, hier, snk)
            return tb

        for depth in (1, 2):
            # the block inside says what it emits: what is missing is known through the hier block
            tb = flowgraph([PACKET_LEN], quiet("inner", out_tags=[]), depth)
            self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "snk", 0, "mark")])
            tb = flowgraph([], quiet("inner", out_tags=[MARK]), depth)
            self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "snk", 0, "packet_len")])
            # ... and what the block inside needs
            tb = flowgraph([], quiet("inner", in_tags=[MARK], out_tags=[PACKET_LEN, MARK]), depth)
            self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "inner", 0, "mark")])
            # the block inside says nothing: nothing is missing
            tb = flowgraph([], quiet("inner"), depth)
            self.assertEqual(gr.check_tags(tb), [])
            # the same after the flowgraph has run
            tb = flowgraph([PACKET_LEN], quiet("inner", out_tags=[]), depth)
            tb.run()
            self.assertEqual(kinds(gr.check_tags(tb)), [("missing", "snk", 0, "mark")])

        # a hier block that does not list what is inside is a block that said nothing
        class opaque(gr.hier_block2):
            def __init__(self):
                super().__init__("opaque", gr.io_signature(1, 1, 4), gr.io_signature(1, 1, 4))
                self.inner = quiet("inner", out_tags=[])
                self.primitive_connect(self.to_basic_block(), 0, self.inner.to_basic_block(), 0)
                self.primitive_connect(self.inner.to_basic_block(), 0, self.to_basic_block(), 0)

        tb = gr.top_block()
        src, hier, snk = quiet("src", 0, 1, out_tags=[]), opaque(), quiet("snk", 1, 0, in_tags=[MARK])
        tb.connect(src, hier, snk)
        self.assertEqual(gr.check_tags(tb), [])

    def test_096_check_tags_through_a_tagged_stream_block(self):
        class u8(gr.sync_block):
            def __init__(self, name, nin=1, nout=1, **tags):
                super().__init__(name, [U8] * nin, [U8] * nout, **tags)

            def work(self, input_items, output_items):
                return -1

        src = u8("src", 0, 1, out_tags=[MARK])
        first = declaring_packets(in_tags=[], out_tags=[SEEN_KEY])
        second = declaring_packets(in_tags=[MARK, SEEN_KEY], out_tags=[])
        snk = u8("snk", 1, 0, in_tags=[PACKET_LEN, MARK, SEEN_KEY, gr.tag_key("other", int)])
        tb = gr.top_block()
        tb.connect(src >> first >> second >> snk)
        # the length tag is missing where no block emits it; behind a tagged stream block it is there, and
        # so are the tags of the packets, which the block copies
        self.assertEqual(kinds(gr.check_tags(tb)),
                         [("missing", "declaring_packets", 0, "packet_len"), ("missing", "snk", 0, "other")])
        self.assertCountEqual([finding.block for finding in gr.check_tags(tb)], [first, snk])

    def test_097_typed_keys_and_tag_t(self):
        freq = gr.tag_keys.RX_FREQ
        tag = gr.tag_t(10, freq, 915e6)
        # a tag made with a gr.tag_key is the tag made with the name of the key
        self.assertEqual(tag, gr.tag_t(10, "rx_freq", 915e6))
        self.assertEqual(hash(tag), hash(gr.tag_t(10, "rx_freq", 915e6)))
        self.assertEqual(repr(tag), "<gr.tag_t offset=10 key=rx_freq value=9.15e+08 srcid=#f>")
        self.assertNotEqual(tag, gr.tag_t(10, gr.tag_key("rx_freq", int), 915000000))
        self.assertEqual(gr.tag_t(offset=10, key=freq, value=915e6, srcid="usrp"),
                         gr.tag_t(10, "rx_freq", 915e6, "usrp"))
        with self.assertRaisesRegex(TypeError, "tag_t\\(\\): the value of a tag 'rx_freq' is float, not str"):
            gr.tag_t(10, freq, "high")
        # ordered by offset, unpacked into the fields, converted to Python values
        late, early = gr.tag_t(5, MARK, 1), gr.tag_t(2, PACKET_LEN, 4)
        self.assertEqual(sorted([late, early]), [early, late])
        offset, key, value, srcid = early
        self.assertEqual((offset, pmt.to_python(key), PACKET_LEN.to_python(value)), (2, "packet_len", 4))
        self.assertEqual(gr.tag_to_python(early).key, PACKET_LEN.name)
        # a value with a type of its own
        stamp = gr.tag_t(0, gr.tag_keys.RX_TIME, gr.time_tag(5, 0.25))
        self.assertEqual(stamp, gr.tag_t(0, "rx_time", pmt.make_tuple(pmt.from_uint64(5), pmt.from_double(0.25))))
        self.assertEqual(repr(stamp), "<gr.tag_t offset=0 key=rx_time value={5 0.25} srcid=#f>")
        typed = gr.TypedWorkTag(3, stamp, gr.tag_keys.RX_TIME.to_python(stamp.value))
        self.assertIsInstance(typed, gr.WorkTag)
        self.assertEqual(typed.value, gr.time_tag(5, 0.25))
        self.assertEqual((typed.index, typed.offset, typed.key, typed.tag), (3, 0, "rx_time", stamp))
        self.assertEqual(repr(typed), repr(gr.WorkTag(3, stamp)))

    def test_098_typed_keys_in_the_methods_of_a_block(self):
        # the methods that take the key of a tag as a str take a gr.tag_key, in every kind of work
        class methods(gr.sync_block):
            def __init__(self):
                super().__init__(in_sig={"x": F32}, out_sig={"y": F32})
                self.found = []

            def work(self, input_items, output_items):
                n = len(output_items.y)
                start = self.nitems_read(0)
                found = self.get_tags_in_range(0, start, start + n, MARK)
                assert [tag.offset for tag in found] == [
                    tag.offset for tag in self.get_tags_in_window(0, 0, n, MARK)]
                for tag in found:
                    self.found.append((tag.offset, MARK.to_python(tag.value)))
                    self.add_item_tag(0, tag.offset, SEEN_KEY, float(tag.offset))
                    if tag.offset == 1234:
                        self.add_item_tag(0, tag.offset, SEEN_KEY, "a str")
                output_items.y[:] = input_items.x
                return n

        blk = methods()
        with self.assertRaisesRegex(TypeError, "block 'methods': the value of a tag 'seen' is float") as raised:
            self.run_tagged(blk, raise_block_errors=True)
        self.assertIs(raised.exception.block, blk)
        self.assertEqual(blk.found, [(offset, offset) for offset in OFFSETS if offset <= 1234])
        # the tags given to run_block and to array_source are checked by their key as well
        with self.assertRaisesRegex(TypeError, "the value of a tag 'mark' is int, not str 'x'"):
            gr_unittest.array_source(np.arange(4, dtype=F32), tags=[(0, MARK, "x")])
        result = gr_unittest.run_block(methods(), np.arange(4, dtype=F32), in_tags=[(2, MARK, 5)], tags=True)
        self.assertEqual(sorted(plain(result.tags)), [(2, "mark", 5), (2, "seen", 2.0)])

    # ------------------------------------------------------------------
    # Windows, matrices, shapes of parameters and batches
    # ------------------------------------------------------------------
    def test_100_window_in_a_class_with_tags_and_messages(self):
        blk = window_of_matrices()
        streams, messages = gr.stream_ports(blk), gr.message_ports(blk)
        self.assertEqual((streams.inputs["x"].shape, streams.outputs[0].shape), ((2, 2), (2, 2)))
        self.assertEqual((messages.inputs["weights"].type, messages.outputs["peaks"].type),
                         (gr.Array[F32], gr.Array[F32]))
        self.assertEqual(gr.tag_info(blk).needs[0].name, 'mark')
        data = np.arange(40, dtype=F32).reshape(10, 2, 2)
        frames = np.concatenate([np.zeros((1, 2, 2), F32), data])[[[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8],
                                                                   [8, 9, 10]]]
        result = gr_unittest.run_block(blk, data, in_tags=[(3, 'mark', 7), (8, 'mark', 9)], tags=True,
                                       messages={"weights": [np.array([0, 0, 1], F32)]}, timeout=TIMEOUT)
        # the handler ran before work, as run_block has it: every output is the newest matrix of its frame
        np.testing.assert_array_equal(result.data, frames[:, 2])
        peaks = np.concatenate([pmt.to_python(msg) for msg in result.messages["peaks"]])
        np.testing.assert_array_equal(peaks, frames[:, 2].max(axis=(1, 2)))
        # tags(): the offset is that of the item in the stream; the item is in the frames that hold it
        self.assertEqual(blk.marks, [(3, 7, [data[3].tolist()] * 2), (8, 9, [data[8].tolist()])])
        # add_tag(): the index is that of the frame, which is the output item
        self.assertEqual(sorted(plain(result.tags)), [(1, 'frame', 7), (2, 'mark', 7), (4, 'frame', 9),
                                                      (4, 'mark', 9)])
        # a tag and a message of another type are refused as in any block
        with self.assertRaisesRegex(TypeError, "block 'window_of_matrices', input 0: the value of a tag 'mark' "
                                               "is int, not"):
            gr_unittest.run_block(window_of_matrices(), data, in_tags=[(3, 'mark', 'x')], timeout=TIMEOUT)
        with self.assertRaisesRegex(gr.MessageTypeError, "handler set_weights: expected array of float32"):
            gr_unittest.run_block(window_of_matrices(), data, messages={"weights": [np.zeros(3, np.complex64)]},
                                  timeout=TIMEOUT)
        # and an exception in work reaches the caller of a guarded flowgraph
        blk = window_of_matrices()
        blk.weights = np.ones(4, F32)
        tb = gr.top_block(raise_block_errors=True)
        src, snk = gr_unittest.array_source(data, gr.matrix(F32, 2, 2)), gr_unittest.array_sink(gr.matrix(F32, 2, 2))
        tb.connect(src, blk, snk)
        with self.assertRaises(ValueError) as raised:
            tb.run()
        self.assertIs(raised.exception.block, blk)
        with self.assertRaisesRegex(RuntimeError, "only while work"):
            blk.tags(0)

    def test_101_stream_shapes_are_not_message_types(self):
        # gr.Array is the array of a message, gr.vector, gr.matrix and gr.tensor are items of a stream
        for item in (gr.vector(F32, 4), gr.matrix(F32, 2, 2), gr.tensor(F32, (2, 2, 2)), gr.matrix(F32, "m", "n")):
            with self.assertRaisesRegex(TypeError, "can't be the type of a message"):
                class handler(gr.msg_block):
                    @gr.msg_handler("in")
                    def handle(self, value: item):
                        pass
            with self.assertRaisesRegex(TypeError, "the type of the message port 'out': .* can't be the type of a "
                                                   "message"):
                class outputs(gr.msg_block):
                    msg_outputs = {"out": item}
                outputs()
            with self.assertRaisesRegex(TypeError, "gr.message_function: .*can't be the type of a message"):
                @gr.message_function("in", "out")
                def function(value: gr.Array[F32]) -> item:
                    return value

    def test_102_declared_tags_around_shaped_function_blocks(self):
        # function blocks declare no tags, whatever their window, shapes and batches: the check
        # does not look through them, and the tags travel at the rate of the blocks (the scheduler
        # rounds offset / hop, so the tag of item 3 is on output item 1 with a hop of 6)
        for blk in (blocks_of(w=4), gram()):
            info = gr.tag_info(blk)
            self.assertEqual((info.needs, info.emits), (None, None))
        tb = gr.top_block()
        source, reader, sink = tag_source([3, 14, 31], nitems=60), declaring(), gr_unittest.array_sink(
            gr.matrix(F32, 3, 3))
        tb.connect(source >> reader >> blocks_of() >> gr.reshape((2, 3)) >> gr.transpose() >> gram(m=3, n=2) >> sink)
        self.assertEqual(gr.check_tags(tb), [])
        tb.run()
        self.assertEqual(sink.data().shape, (10, 3, 3))
        self.assertEqual(sorted((tag.offset, pmt.to_python(tag.value)) for tag in sink.tags()
                                if pmt.symbol_to_string(tag.key) == 'mark'), [(1, 3), (2, 14), (5, 31)])
        self.assertEqual([offset for _, offset, _ in reader.read], [3, 14, 31])

    # ------------------------------------------------------------------
    # state=, gr.record, shaped gr.Array messages and ports as attributes
    # ------------------------------------------------------------------
    def test_110_state_of_a_typed_message_function(self):
        @gr.message_function("in", "out", state=lambda: {"sum": 0.0})
        def accumulate(x: float, *, state, gain=1.0) -> float:
            state["sum"] += gain * x
            return state["sum"]

        @gr.message_function("in", "out", state=list)
        def pairs(x: float, *, state: list) -> typing.Optional[float]:
            state.append(x)
            return sum(state) if len(state) > 1 else None

        @gr.message_function("in", state=lambda rows: {"rows": rows, "got": []})
        def keep(w: gr.Array[C64, (None, 2)], *, state, rows=2):
            state["got"].append(w)

        blk = accumulate(gain=2.0)
        ports = gr.message_ports(blk)
        self.assertEqual((ports.inputs["in"].type, ports.outputs["out"].type), (float, float))
        result = gr_unittest.run_block(blk, messages={"in": [1.5, 2]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["out"]], [3.0, 7.0])
        self.assertEqual(blk.state, {"sum": 7.0})
        # a message of another type is refused before the function, and the state, see it
        other = accumulate()
        with self.assertRaisesRegex(gr.MessageTypeError, "accumulate.*'in': expected float, received str"):
            gr_unittest.run_block(other, messages={"in": [1.0, "fast"]}, timeout=TIMEOUT)
        self.assertEqual(other.state, {"sum": 1.0})
        self.assertEqual(blk.state, {"sum": 7.0})
        blk.reset_state()
        self.assertEqual(blk.state, {"sum": 0.0})
        # None of an Optional output is a message; the annotation of state is not a message type
        blk = pairs()
        result = gr_unittest.run_block(blk, messages={"in": [1.0, 2.0, 3.0]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["out"]], [None, 3.0, 6.0])
        self.assertEqual(sorted(port.name for port in gr.message_ports(blk).inputs), ["in", "system"])
        # the state from a parameter, the message a shaped array
        blk = keep(rows=3)
        self.assertEqual(gr.message_ports(blk).inputs["in"].type, gr.Array[C64, (None, 2)])
        gr_unittest.run_block(blk, messages={"in": [np.arange(6, dtype=C64).reshape(3, 2)]}, timeout=TIMEOUT)
        self.assertEqual((blk.state["rows"], blk.state["got"][0].shape), (3, (3, 2)))
        with self.assertRaisesRegex(gr.MessageTypeError, "expected array of complex64 with shape \\(any, 2\\)"):
            gr_unittest.run_block(keep(), messages={"in": [np.zeros(3, C64)]}, timeout=TIMEOUT)
        # the message is the positional parameter: it can't be called state
        with self.assertRaisesRegex(TypeError, "gr.message_function: .*'state' is a positional parameter"):
            @gr.message_function("in", "out", state=dict)
            def wrong(state: float) -> float:
                return state
        # in a flowgraph, between typed ports that msg_connect() compares
        src, blk, dst = typed_tuner(), accumulate(gain=3.0), typed_tuner()
        tb = gr.top_block(raise_block_errors=True)
        with self.assertRaisesRegex(gr.MessageTypeError, "sends str.*takes float"):
            tb.msg_connect(src, "status", blk, "in")
        tb.msg_connect(src, "freq", blk, "in")
        tb.msg_connect(blk, "out", dst, "freq")
        tb.start()
        post(src, 1.0, "freq")
        post(src, 2.0, "freq")      # typed_tuner sends twice what it gets
        self.assertTrue(wait_until(lambda: dst.freqs == [6.0, 18.0]))
        post(blk, "fast")
        with self.assertRaises(gr.MessageTypeError) as raised:
            tb.wait()
        self.assertIs(raised.exception.block, blk)
        self.assertEqual(blk.state, {"sum": 18.0})

    def test_111_state_beside_declared_tags(self):
        # a function block with state declares no tags and can add none: the tags pass it, the
        # check does not look through it, and the state is that of the block
        blk = running_sum()
        info = gr.tag_info(blk)
        self.assertEqual((info.needs, info.emits), (None, None))
        with self.assertRaisesRegex(TypeError, "in_tags"):
            running_sum(in_tags=[MARK])
        tb = gr.top_block()
        source, reader, sink = tag_source(OFFSETS), declaring(), tag_sink()
        blk.set_max_noutput_items(64)
        tb.connect(source >> reader >> blk >> sink)
        self.assertEqual(gr.check_tags(tb), [])
        tb.run()
        self.assertEqual(sink.nitems, NITEMS)
        self.assertEqual(blk.state["total"], NITEMS * (NITEMS - 1) / 2)
        self.assertGreater(blk.state["calls"], 1)
        self.assertEqual([(kind, offset, value) for kind, offset, value in reader.read],
                         [("TypedWorkTag", offset, offset) for offset in OFFSETS])
        # the tags of the typed keys behind the block, on the items they were put on
        self.assertEqual(sink.seen["mark"], [(offset, offset, offset * (offset + 1) / 2) for offset in OFFSETS])
        self.assertEqual(sink.seen["seen"], [(offset, float(offset), offset * (offset + 1) / 2)
                                             for offset in OFFSETS])
        # run_block checks the tags it is given by their key, state or not
        data = np.arange(4, dtype=F32)
        result = gr_unittest.run_block(running_sum(), data, in_tags=[(2, MARK, 5)], tags=True)
        self.assertEqual((result.data.tolist(), plain(result.tags)), ([0.0, 1.0, 3.0, 6.0], [(2, "mark", 5)]))
        with self.assertRaisesRegex(TypeError, "the value of a tag 'mark' is int, not str 'x'"):
            gr_unittest.run_block(running_sum(), data, in_tags=[(2, MARK, "x")])

    def test_112_record_stream_with_port_attributes_and_declared_tags(self):
        data = np.zeros(6, dtype=IQ16)
        data["i"], data["q"] = np.arange(6) + 1, -10 * (np.arange(6) + 1)
        blk = record_scaler()
        streams, messages = gr.stream_ports(blk), gr.message_ports(blk)
        self.assertEqual((streams.inputs["x"].dtype, streams.outputs["y"].dtype), (IQ16, np.dtype(C64)))
        self.assertIn("record(i=int16, q=int16)", repr(streams.inputs["x"]))
        self.assertEqual((messages.inputs["scale"].type, messages.outputs["peak"].type),
                         (int, gr.Array[np.int16, (2,)]))
        self.assertEqual((blk.scale.name, blk.peak.direction), ("scale", "output"))
        info = gr.tag_info(blk)
        self.assertEqual(([key.name for key in info.needs], [key.name for key in info.emits]), (["mark"], ["scaled"]))
        result = gr_unittest.run_block(blk, data, in_tags=[(2, MARK, 7)], tags=True, messages={"scale": [3]},
                                       timeout=TIMEOUT)
        np.testing.assert_array_equal(result.data, 3 * (data["i"] + 1j * data["q"]).astype(C64))
        self.assertEqual(blk.read, [(2, 7, 3)])
        self.assertEqual(sorted(plain(result.tags)), [(2, "mark", 7), (2, "scaled", 21)])
        peaks = np.array([pmt.to_python(msg) for msg in result.messages["peak"]])
        self.assertEqual((peaks.dtype, peaks[:, 0].max(), peaks[:, 1].min()), (np.int16, 6, -60))
        # a tag and a message of another type are refused as in any block
        with self.assertRaisesRegex(TypeError, "the value of a tag 'mark' is int, not str 'x'"):
            gr_unittest.run_block(record_scaler(), data, in_tags=[(2, MARK, "x")], timeout=TIMEOUT)
        with self.assertRaisesRegex(gr.MessageTypeError, "'scale', handler set_scale: expected int, received str"):
            gr_unittest.run_block(record_scaler(), data, messages={"scale": ["x"]}, timeout=TIMEOUT)

    def test_113_records_are_not_message_types(self):
        # a record is the item of a stream: as the type of a message it is refused where it is declared
        refused = "record\\(i=int16, q=int16\\)|dtype\\(\\[\\('i', '<i2'\\), \\('q', '<i2'\\)\\]\\)"
        for declare in (gr.MessageIn, gr.MessageOut):
            with self.assertRaisesRegex(TypeError, "(%s) can't be the type of a message" % refused):
                declare(IQ16)
        with self.assertRaisesRegex(TypeError, "can't be the type of a message"):
            class handler(gr.msg_block):
                @gr.msg_handler("in")
                def handle(self, value: IQ16):
                    pass
        with self.assertRaisesRegex(TypeError, "the type of the message port 'out': .* can't be the type of a "
                                               "message"):
            class outputs(gr.msg_block):
                msg_outputs = {"out": IQ16}
            outputs()
        with self.assertRaisesRegex(TypeError, "gr.message_function: .*can't be the type of a message"):
            @gr.message_function("in", state=list)
            def function(value: IQ16, *, state):
                pass
        # gr.Array takes any numpy dtype, so gr.Array[record] can be declared, as with a structured
        # dtype of numpy before gr.record; but a uniform vector has no fields, so such an array
        # can't be sent: publish() says so, with a TypeError
        self.assertEqual(gr.Array[IQ16], gr.Array[np.dtype([("i", np.int16), ("q", np.int16)])])

        class sender(gr.msg_block):
            out = gr.MessageOut(gr.Array[IQ16])
            pdu = gr.MessageOut(gr.PDU[IQ16])
            anything = gr.MessageOut()

        blk = sender()
        for port in (blk.out, blk.anything):
            with self.assertRaisesRegex(TypeError, "publish\\(\\): can't convert the ndarray for port '%s' to a PMT: "
                                                   "unsupported numpy array dtype" % port.name):
                port.publish(np.zeros(3, dtype=IQ16))
        with self.assertRaisesRegex(gr.MessageTypeError, "message port 'pdu': no uniform vector type"):
            blk.pdu.publish(({}, np.zeros(3, dtype=IQ16)))

    def test_114_shaped_arrays_between_port_attributes(self):
        src, dst, tb = weights_source(), weights_sink(), gr.top_block(raise_block_errors=True)
        self.assertEqual((src.out.type, dst.in_.type, dst.in_.name), (gr.Array[C64, (4, 4)],) * 2 + ("in_",))
        with self.assertRaises(gr.MessageTypeError) as raised:
            tb.msg_connect(src.wide, dst.in_)
        self.assertEqual(str(raised.exception),
                         "msg_connect: the message port 'wide' of weights_source 'weights_source' sends array of "
                         "complex64 with shape (2, 8), and the message port 'in_' of weights_sink 'weights_sink' "
                         "takes array of complex64 with shape (4, 4)")
        with self.assertRaisesRegex(gr.MessageTypeError, "sends array of float32 with shape \\(4, 4\\)"):
            tb.msg_connect(src.real, dst.in_)
        self.assertEqual(tb.msg_connections(), [])
        tb.msg_connect(src.out, dst.in_)
        self.assertEqual([(c.src is src, c.src_port, c.dst is dst, c.dst_port) for c in tb.msg_connections()],
                         [(True, "out", True, "in_")])
        weights = (np.arange(16) + 1j).astype(C64).reshape(4, 4)
        tb.start()
        src.out.publish(weights)
        src.out.publish(np.asfortranarray(weights.T))
        self.assertTrue(wait_until(lambda: len(dst.got) == 2))
        tb.stop()
        tb.wait()
        self.assertEqual([(got.shape, got.dtype) for got in dst.got], [((4, 4), np.dtype(C64))] * 2)
        np.testing.assert_array_equal(dst.got[0], weights)
        np.testing.assert_array_equal(dst.got[1], weights.T)
        # publish() checks the shape of the port; what arrives from elsewhere is checked by the handler
        with self.assertRaisesRegex(gr.MessageTypeError, "message port 'out': expected array of complex64 with "
                                                         "shape \\(4, 4\\), received .* with shape \\(2, 8\\)"):
            src.out.publish(weights.reshape(2, 8))
        with self.assertRaisesRegex(gr.MessageTypeError, "'in_', handler set_weights: expected array of complex64 "
                                                         "with shape \\(4, 4\\)"):
            gr_unittest.run_block(weights_sink(), messages={"in_": [np.zeros(8, C64)]}, timeout=TIMEOUT)

    def test_115_state_and_port_attributes_do_not_clash(self):
        # state is an attribute of the blocks that a function block decorator made with state=,
        # and of no other block: a class may call a message port state
        class machine(gr.msg_block):
            state = gr.MessageIn(str)
            reset_state = gr.MessageOut(str)

            @state.handler
            def set_state(self, state):
                self.reset_state.publish("was " + state)

        blk = machine()
        self.assertEqual((blk.state.name, blk.state.type, blk.reset_state.direction), ("state", str, "output"))
        result = gr_unittest.run_block(blk, messages={"state": ["idle"]}, timeout=TIMEOUT)
        self.assertEqual([pmt.to_python(msg) for msg in result.messages["reset_state"]], ["was idle"])
        for base in (gr.sync_block, gr.basic_block, gr.msg_block, gr.hier_block2, gr.top_block):
            self.assertFalse(hasattr(base, "state") or hasattr(base, "reset_state"), base.__name__)
        # the classes of function blocks have no message port attributes, and their state is no port
        blk = running_sum()
        self.assertEqual(blk.state, {"total": 0.0, "calls": 0})
        self.assertEqual(sorted(port.name for side in gr.message_ports(blk) for port in side), ["system"])
        self.assertFalse(any(isinstance(value, (gr.MessageIn, gr.MessageOut))
                             for cls in type(blk).__mro__ for value in vars(cls).values()))

        # a class derived from one may add ports, whose handlers see the state
        class controlled(running_sum):
            total = gr.MessageIn(float)

            @total.handler
            def set_total(self, total):
                self.state["total"] = total

        blk = controlled()
        result = gr_unittest.run_block(blk, np.ones(5, F32), messages={"total": [100.0]}, timeout=TIMEOUT)
        self.assertEqual((result.data.tolist(), blk.state["total"]), ([101.0, 102.0, 103.0, 104.0, 105.0], 105.0))
        # but not ports under the two names the block has: both are refused, with what to write instead
        with self.assertRaisesRegex(TypeError, "the block has an attribute 'reset_state' already.*"
                                               "reset_state_port = gr.MessageIn\\(..., name='reset_state'\\)"):
            class hides_reset(running_sum):
                reset_state = gr.MessageIn(float)

        class hides_state(running_sum):
            state = gr.MessageIn(float)

        with self.assertRaisesRegex(AttributeError, "state is the input message port 'state' and can't be set.*"
                                                    "state_port = gr.MessageIn\\(..., name='state'\\)"):
            hides_state()

    # ------------------------------------------------------------------
    # The namespace
    # ------------------------------------------------------------------
    def test_040_names(self):
        for name in ('msg_handler', 'pdu_handler', 'msg_block', 'ports', 'vector', 'chain', 'WorkTag',
                     'BlockDefinitionWarning', 'block_methods', 'message_function', 'stream_port'):
            self.assertTrue(hasattr(gr, name), name)
        for name in ('MessageTypeError', 'Array', 'PDU', 'message_class', 'message_port', 'message_ports',
                     'tag_key', 'tag_keys', 'time_tag', 'TypedWorkTag', 'declared_tags', 'optional_tag', 'tag_info',
                     'check_tags'):
            self.assertTrue(hasattr(gr, name), name)
        # the modules that only gr itself uses stay out of the way
        for name in ('_tag_types', 'typing', 'declared_tag', 'tag_finding'):
            self.assertFalse(hasattr(gr, name) and not name.startswith('_'), name)
        for name in ('tags', 'add_tag', 'publish', 'msg_outputs'):
            self.assertTrue(hasattr(gr.msg_block, name), name)
            self.assertFalse(hasattr(gr, name), name)


if __name__ == '__main__':
    gr_unittest.run(test_combined_pmt)
