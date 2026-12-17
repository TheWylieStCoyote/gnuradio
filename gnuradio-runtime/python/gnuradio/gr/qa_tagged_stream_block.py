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
import pmt

from gnuradio import gr, gr_unittest


KEY = "packet_len"


def as_tag(tag):
    return (tag.offset, pmt.symbol_to_string(tag.key), pmt.to_python(tag.value))


def length_tags(packets, key=KEY):
    """The (offset, key, value) length tags of back-to-back packets."""
    tags = []
    offset = 0
    for packet in packets:
        tags.append((offset, key, len(packet)))
        offset += len(packet)
    return tags


def flat(packets):
    return [x for packet in packets for x in packet]


class packet_source(gr.sync_block):
    """
    Emits packets as a tagged stream, at most chunk items per call to
    work. tags are extra (offset, key, value) tags; with length_tags
    given, those replace the correct length tags.
    """

    def __init__(self, packets, key=KEY, dtype=np.uint8, chunk=None, tags=(), length_tags=None):
        gr.sync_block.__init__(self, "packet_source", None, [dtype])
        self.data = np.array(flat(packets), dtype=np.dtype(dtype).base)
        if length_tags is None:
            self.tags = []
            offset = 0
            for packet in packets:
                self.tags.append((offset, pmt.intern(key), pmt.from_long(len(packet))))
                offset += len(packet)
        else:
            self.tags = list(length_tags)
        self.tags += list(tags)
        self.pos = 0
        self.chunk = chunk

    def work(self, input_items, output_items):
        out = output_items[0]
        n = min(len(out), len(self.data) - self.pos)
        if self.chunk:
            n = min(n, self.chunk)
        if n == 0:
            return -1
        for offset, key, value in self.tags:
            if self.pos <= offset < self.pos + n:
                self.add_item_tag(0, offset, key, value)
        out[:n] = self.data[self.pos:self.pos + n]
        self.pos += n
        return n


class recorder(gr.sync_block):
    """Records all items and tags of a stream."""

    def __init__(self, dtype=np.uint8):
        gr.sync_block.__init__(self, "recorder", [dtype], None)
        self.chunks = []
        self.tags = []

    def work(self, input_items, output_items):
        n = len(input_items[0])
        self.chunks.append(input_items[0].copy())
        self.tags.extend(as_tag(tag) for tag in self.get_tags_in_window(0, 0, n))
        return n

    def items(self):
        return np.concatenate(self.chunks).tolist() if self.chunks else []


class catching(object):
    """
    Mixin for the error tests: keeps the exception that the block
    raised and ends the block, so that the flowgraph finishes.
    """
    error = None

    def handle_general_work(self, *args):
        try:
            return super().handle_general_work(*args)
        except Exception as error:
            self.error = error
            return -1


class add_trailer(catching, gr.tagged_stream_block):
    """One input, one output; the output packet is n items longer."""

    def __init__(self, n=4, key=KEY, dtype=np.uint8):
        gr.tagged_stream_block.__init__(self, "add_trailer", [dtype], [dtype], key)
        self.n = n
        self.packet_lengths = []
        self.output_room = []

    def calculate_output_stream_length(self, ninput_items):
        return ninput_items[0] + self.n

    def work(self, input_items, output_items):
        packet = input_items[0]
        out = output_items[0]
        self.packet_lengths.append(len(packet))
        self.output_room.append(len(out))
        out[:len(packet)] = packet
        out[len(packet):len(packet) + self.n] = 255
        return len(packet) + self.n


class drop_head(catching, gr.tagged_stream_block):
    """Shortens packets by n items, with the default output length."""

    def __init__(self, n=2):
        gr.tagged_stream_block.__init__(self, "drop_head", [np.uint8], [np.uint8], KEY)
        self.n = n

    def work(self, input_items, output_items):
        packet = input_items[0][self.n:]
        output_items[0][:len(packet)] = packet
        return len(packet)


class concatenate(catching, gr.tagged_stream_block):
    """Two inputs, one output: packet of input 0, then packet of input 1."""

    def __init__(self, dtype=np.uint8):
        gr.tagged_stream_block.__init__(self, "concatenate", [dtype, dtype], [dtype], KEY)
        self.packet_lengths = []

    def calculate_output_stream_length(self, ninput_items):
        return sum(ninput_items)

    def work(self, input_items, output_items):
        a, b = input_items
        out = output_items[0]
        self.packet_lengths.append((len(a), len(b)))
        out[:len(a)] = a
        out[len(a):len(a) + len(b)] = b
        return len(a) + len(b)


class duplicate(gr.tagged_stream_block):
    """One input, two outputs."""

    def __init__(self):
        gr.tagged_stream_block.__init__(self, "duplicate", [np.uint8], [np.uint8, np.uint8], KEY)

    def work(self, input_items, output_items):
        packet = input_items[0]
        output_items[0][:len(packet)] = packet
        output_items[1][:len(packet)] = packet[::-1]
        return len(packet)


class packet_sink(catching, gr.tagged_stream_block):
    """No outputs: records packets and the tags the block is shown."""

    def __init__(self, key=KEY, dtype=np.uint8):
        gr.tagged_stream_block.__init__(self, "packet_sink", [dtype], None, key)
        self.packets = []
        self.tags = []
        self.range_tags = []

    def work(self, input_items, output_items):
        packet = input_items[0]
        self.packets.append(packet.tolist())
        self.tags.extend(as_tag(tag) for tag in self.get_tags_in_window(0, 0, len(packet)))
        start = self.nitems_read(0)
        self.range_tags.extend(
            as_tag(tag) for tag in self.get_tags_in_range(0, start, start + len(packet)))
        return len(packet)


class tsb_source(catching, gr.tagged_stream_block):
    """No inputs: emits one packet per call to work."""

    def __init__(self, packets, key=KEY):
        gr.tagged_stream_block.__init__(self, "tsb_source", None, [np.uint8], key)
        self.packets = list(packets)

    def calculate_output_stream_length(self, ninput_items):
        return len(self.packets[0]) if self.packets else 0

    def work(self, input_items, output_items):
        if not self.packets:
            return gr.WORK_DONE
        packet = self.packets.pop(0)
        output_items[0][:len(packet)] = packet
        return len(packet)


class test_tagged_stream_block(gr_unittest.TestCase):

    def setUp(self):
        self.tb = gr.top_block()

    def tearDown(self):
        self.tb = None

    def run_chain(self, *blocks):
        self.tb.connect(*blocks)
        self.tb.run()

    def test_001_one_in_one_out_longer(self):
        # Back-to-back packets of different sizes, each made longer.
        packets = [[1, 2, 3, 4, 5], [10], [20, 21, 22], list(range(100, 150)), [7, 8]]
        expected = [packet + [255] * 4 for packet in packets]
        src = packet_source(packets)
        block = add_trailer(4)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsNone(block.error)
        # work saw exactly one whole packet per call
        self.assertEqual(block.packet_lengths, [len(packet) for packet in packets])
        # and always had room for the output packet
        for room, packet in zip(block.output_room, expected):
            self.assertGreaterEqual(room, len(packet))
        self.assertEqual(snk.items(), flat(expected))
        # one length tag per output packet, on its first item, with the new length;
        # the input length tags are gone
        self.assertEqual(snk.tags, length_tags(expected))

    def test_002_one_in_one_out_shorter(self):
        packets = [[1, 2, 3, 4, 5], [10, 11, 12], list(range(40))]
        expected = [packet[2:] for packet in packets]
        src = packet_source(packets)
        block = drop_head(2)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsNone(block.error)
        self.assertEqual(snk.items(), flat(expected))
        self.assertEqual(snk.tags, length_tags(expected))

    def test_003_two_inputs(self):
        # One packet is taken from every input per call, whatever their sizes.
        packets_a = [[1, 2, 3], [4], [5, 6, 7, 8, 9]]
        packets_b = [[11], [12, 13, 14, 15], [16, 17]]
        expected = [a + b for a, b in zip(packets_a, packets_b)]
        src_a = packet_source(packets_a, dtype=np.float32, chunk=2)
        src_b = packet_source(packets_b, dtype=np.float32)
        block = concatenate(dtype=np.float32)
        snk = recorder(dtype=np.float32)
        self.tb.connect(src_a, (block, 0))
        self.tb.connect(src_b, (block, 1))
        self.tb.connect(block, snk)
        self.tb.run()

        self.assertIsNone(block.error)
        self.assertEqual(block.packet_lengths, [(3, 1), (1, 4), (5, 2)])
        self.assertEqual(snk.items(), flat(expected))
        self.assertEqual(snk.tags, length_tags(expected))

    def test_004_two_outputs(self):
        packets = [[1, 2, 3], [4, 5]]
        src = packet_source(packets)
        block = duplicate()
        snk0 = recorder()
        snk1 = recorder()
        self.tb.connect(src, block)
        self.tb.connect((block, 0), snk0)
        self.tb.connect((block, 1), snk1)
        self.tb.run()

        self.assertEqual(snk0.items(), flat(packets))
        self.assertEqual(snk1.items(), [3, 2, 1, 5, 4])
        self.assertEqual(snk0.tags, length_tags(packets))
        self.assertEqual(snk1.tags, length_tags(packets))

    def test_005_sink(self):
        packets = [[1, 2, 3], [], [4], list(range(30))]
        src = packet_source(packets, tags=[(3, pmt.intern("first"), pmt.from_long(7)),
                                           (5, pmt.intern("inside"), pmt.PMT_T)])
        snk = packet_sink()
        self.run_chain(src, snk)

        self.assertIsNone(snk.error)
        # the empty packet is skipped, see test_014
        self.assertEqual(snk.packets, [[1, 2, 3], [4], list(range(30))])
        # the block's get_tags_in_window and get_tags_in_range hide the length tags
        self.assertEqual(snk.tags, [(3, "first", 7), (5, "inside", True)])
        self.assertEqual(snk.range_tags, snk.tags)
        # the gateway's still show them
        self.assertEqual(len(snk.gateway.get_tags_in_range(0, 0, 100)), 6)

    def test_006_source(self):
        packets = [[1, 2, 3], [4], list(range(50, 90)), [5, 6]]
        src = tsb_source(packets)
        snk = recorder()
        self.run_chain(src, snk)

        self.assertIsNone(src.error)
        self.assertEqual(snk.items(), flat(packets))
        self.assertEqual(snk.tags, length_tags(packets))

    def test_007_chain_of_tagged_stream_blocks(self):
        packets = [[1, 2, 3], [4], list(range(50, 90)), [5, 6]]
        src = tsb_source(packets)
        first = add_trailer(1)
        second = add_trailer(2)
        snk = packet_sink()
        self.run_chain(src, first, second, snk)

        for block in (src, first, second, snk):
            self.assertIsNone(block.error)
        self.assertEqual(snk.packets, [packet + [255] * 3 for packet in packets])

    def test_008_packet_arrives_in_pieces(self):
        # The packets are longer than what the source emits per call, so the
        # block has to wait for the rest of each packet.
        rng = np.random.RandomState(0)
        packets = [rng.randint(0, 200, n).tolist() for n in (20000, 1, 3000, 12345)]
        expected = [packet + [255] * 4 for packet in packets]
        src = packet_source(packets, chunk=1000)
        block = add_trailer(4)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsNone(block.error)
        self.assertEqual(block.packet_lengths, [len(packet) for packet in packets])
        self.assertEqual(snk.items(), flat(expected))
        self.assertEqual(snk.tags, length_tags(expected))

    def test_009_packets_larger_than_default_buffer(self):
        # 100000 items do not fit the default 64 KiB buffers: the input
        # packet needs the upstream buffer, the output packet half of ours.
        rng = np.random.RandomState(1)
        packets = [rng.randint(0, 200, n).tolist() for n in (100000, 10, 100000)]
        expected = [packet + [255] * 4 for packet in packets]
        src = packet_source(packets)
        src.set_min_output_buffer(2 ** 17)
        block = add_trailer(4)
        block.set_min_output_buffer(2 ** 18)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsNone(block.error)
        self.assertEqual(block.packet_lengths, [100000, 10, 100000])
        self.assertTrue(np.array_equal(np.concatenate(snk.chunks), np.array(flat(expected))))
        self.assertEqual(snk.tags, length_tags(expected))

    def test_010_output_packet_larger_than_buffer(self):
        # Without the larger output buffer the block says what to do.
        packets = [[1] * 50000]
        src = packet_source(packets)
        block = add_trailer(4)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsInstance(block.error, RuntimeError)
        self.assertIn("add_trailer: a packet of 50004 output items does not fit", str(block.error))
        self.assertIn("set_min_output_buffer(100008)", str(block.error))
        self.assertEqual(snk.items(), [])

    def test_011_other_tags(self):
        # Tags on the first item of an input packet go to the first item of
        # the output packet; tags inside a packet are not propagated.
        packets = [[1, 2, 3], [4, 5], [6, 7, 8]]
        expected = [packet + [255] for packet in packets]
        tags = [(0, pmt.intern("a"), pmt.from_long(1)),
                (1, pmt.intern("inside"), pmt.PMT_T),
                (3, pmt.intern("b"), pmt.intern("x")),
                (5, pmt.intern("c"), pmt.from_double(0.5)),
                (7, pmt.intern("inside"), pmt.PMT_T)]
        # chunk=1: also when the block had to wait for the rest of the packet
        for chunk in (None, 1):
            src = packet_source(packets, tags=tags, chunk=chunk)
            block = add_trailer(1)
            snk = recorder()
            tb = gr.top_block()
            tb.connect(src, block, snk)
            tb.run()

            self.assertEqual(snk.items(), flat(expected))
            self.assertEqual(sorted(snk.tags), sorted(
                length_tags(expected) + [(0, "a", 1), (4, "b", "x"), (7, "c", 0.5)]))

    def test_012_other_tags_two_inputs_and_policy(self):
        packets_a = [[1, 2], [3]]
        packets_b = [[4], [5, 6]]
        expected = [[1, 2, 4], [3, 5, 6]]
        length = length_tags(expected)
        for policy, others in ((None, [(0, "a", 1), (0, "b", 2), (3, "c", 3)]),
                               (gr.TPP_DONT, [])):
            src_a = packet_source(packets_a, tags=[(0, pmt.intern("a"), pmt.from_long(1))])
            src_b = packet_source(packets_b, tags=[(0, pmt.intern("b"), pmt.from_long(2)),
                                                   (1, pmt.intern("c"), pmt.from_long(3))])
            block = concatenate()
            if policy is None:
                self.assertEqual(block.tag_propagation_policy(), gr.TPP_TSB)
            else:
                block.set_tag_propagation_policy(policy)
            snk = recorder()
            tb = gr.top_block()
            tb.connect(src_a, (block, 0))
            tb.connect(src_b, (block, 1))
            tb.connect(block, snk)
            tb.run()

            self.assertEqual(snk.items(), flat(expected))
            self.assertEqual(sorted(snk.tags), sorted(length + others))

    def test_013_length_tag_key(self):
        packets = [[1, 2, 3], [4, 5]]
        expected = [packet + [255] for packet in packets]
        for key in ("frame_len", pmt.intern("frame_len")):
            src = packet_source(packets, key="frame_len")
            block = add_trailer(1, key=key)
            snk = recorder()
            tb = gr.top_block()
            tb.connect(src, block, snk)
            tb.run()

            self.assertEqual(block.length_tag_key, "frame_len")
            self.assertEqual(snk.items(), flat(expected))
            self.assertEqual(snk.tags, length_tags(expected, "frame_len"))

        for key in (None, 5, b"frame_len", pmt.from_long(1)):
            with self.assertRaisesRegex(TypeError, "add_trailer: length_tag_key must be a str or a PMT symbol"):
                add_trailer(1, key=key)

    def test_014_empty_packet(self):
        # As in C++: the tags are read when the next item is there, and the
        # last length tag on it counts. An empty packet in front of another
        # packet is skipped; work is not called for it.
        packets = [[1, 2], [], [3, 4, 5], [], [], [6]]
        src = packet_source(packets)
        block = add_trailer(1)
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsNone(block.error)
        self.assertEqual(block.packet_lengths, [2, 3, 1])
        self.assertEqual(snk.items(), [1, 2, 255, 3, 4, 5, 255, 6, 255])
        self.assertEqual(snk.tags, [(0, KEY, 3), (3, KEY, 4), (7, KEY, 2)])

    def test_015_work_returns_zero(self):
        # Returning 0 consumes the packet and emits nothing.
        class odd_only(gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "odd_only", [np.uint8], [np.uint8], KEY)

            def work(self, input_items, output_items):
                packet = input_items[0]
                if len(packet) % 2 == 0:
                    return 0
                output_items[0][:len(packet)] = packet
                return len(packet)

        packets = [[1], [2, 2], [3, 3, 3], [4, 4, 4, 4], [5, 5, 5, 5, 5]]
        expected = [[1], [3, 3, 3], [5, 5, 5, 5, 5]]
        src = packet_source(packets)
        block = odd_only()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertEqual(snk.items(), flat(expected))
        self.assertEqual(snk.tags, length_tags(expected))

    def test_016_work_done(self):
        class two_packets(gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "two_packets", [np.uint8], [np.uint8], KEY)
                self.count = 0

            def work(self, input_items, output_items):
                if self.count == 2:
                    return gr.WORK_DONE
                self.count += 1
                output_items[0][:len(input_items[0])] = input_items[0]
                return len(input_items[0])

        packets = [[1], [2, 2], [3, 3, 3], [4, 4, 4, 4]]
        src = packet_source(packets)
        block = two_packets()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertEqual(snk.items(), [1, 2, 2])
        self.assertEqual(snk.tags, length_tags(packets[:2]))

    def test_017_missing_length_tag(self):
        # No tag at all.
        src = packet_source([[1, 2, 3]], length_tags=[])
        block = add_trailer()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsInstance(block.error, RuntimeError)
        self.assertEqual(
            str(block.error),
            "add_trailer: missing length tag 'packet_len' on input 0: a packet has to start at "
            "item 0, but that item has no length tag; there is none in the 3 items available")
        self.assertEqual(block.packet_lengths, [])
        self.assertEqual(snk.items(), [])

    def test_018_length_tag_not_on_first_item(self):
        # The first packet is fine; the tag of the second is one item late.
        key = pmt.intern(KEY)
        src = packet_source([[1, 2, 3, 4, 5, 6, 7]],
                            length_tags=[(0, key, pmt.from_long(3)), (4, key, pmt.from_long(3))])
        block = packet_sink()
        self.run_chain(src, block)

        self.assertEqual(block.packets, [[1, 2, 3]])
        self.assertIsInstance(block.error, RuntimeError)
        self.assertEqual(
            str(block.error),
            "packet_sink: missing length tag 'packet_len' on input 0: a packet has to start at "
            "item 3, but that item has no length tag; the next one is at item 4")

    def test_019_missing_length_tag_second_input(self):
        src_a = packet_source([[1, 2, 3]])
        src_b = packet_source([[4, 5]], key="other_len")
        block = concatenate()
        snk = recorder()
        self.tb.connect(src_a, (block, 0))
        self.tb.connect(src_b, (block, 1))
        self.tb.connect(block, snk)
        self.tb.run()

        self.assertIsInstance(block.error, RuntimeError)
        self.assertIn("concatenate: missing length tag 'packet_len' on input 1:", str(block.error))

    def test_020_bad_length_tag_value(self):
        key = pmt.intern(KEY)
        for value, error, message in (
                (pmt.intern("three"), ValueError,
                 "packet_sink: the value of the length tag 'packet_len' on input 0 at item 0 "
                 "is not an integer: three"),
                (pmt.from_long(-3), ValueError,
                 "packet_sink: negative packet length -3 in the length tag 'packet_len' on "
                 "input 0 at item 0")):
            src = packet_source([[1, 2, 3]], length_tags=[(0, key, value)])
            block = packet_sink()
            tb = gr.top_block()
            tb.connect(src, block)
            tb.run()

            self.assertIsInstance(block.error, error)
            self.assertEqual(str(block.error), message)
            self.assertEqual(block.packets, [])

    def test_021_bad_work_return(self):
        class returns_none(catching, gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "returns_none", [np.uint8], [np.uint8], KEY)

            def work(self, input_items, output_items):
                pass

        class returns_too_many(catching, gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "returns_too_many", [np.uint8], [np.uint8], KEY)

            def work(self, input_items, output_items):
                return len(output_items[0]) + 1

        for cls, error, message in (
                (returns_none, TypeError, "returns_none: work() must return the number of items"),
                (returns_too_many, RuntimeError, "returns_too_many: work() returned ")):
            src = packet_source([[1, 2, 3]])
            block = cls()
            snk = recorder()
            tb = gr.top_block()
            tb.connect(src, block, snk)
            tb.run()

            self.assertIsInstance(block.error, error)
            self.assertIn(message, str(block.error))
            self.assertEqual(snk.items(), [])

    def test_022_source_needs_output_length(self):
        class bad_source(catching, gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "bad_source", None, [np.uint8], KEY)

            def work(self, input_items, output_items):
                return 0

        src = bad_source()
        snk = recorder()
        self.run_chain(src, snk)

        self.assertIsInstance(src.error, NotImplementedError)
        self.assertIn("bad_source: a tagged stream block without inputs must override "
                      "calculate_output_stream_length()", str(src.error))

    def test_023_work_not_overridden(self):
        class no_work(catching, gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "no_work", [np.uint8], [np.uint8], KEY)

        src = packet_source([[1, 2, 3]])
        block = no_work()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertIsInstance(block.error, NotImplementedError)

    def test_024_overridden_length_tag_handling(self):
        # parse_length_tags and update_length_tags can be replaced: here the
        # length is counted in pairs of items on both sides.
        class pairs(gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "pairs", [np.uint8], [np.uint8], "pairs")

            def parse_length_tags(self, tags):
                lengths = gr.tagged_stream_block.parse_length_tags(self, tags)
                return [None if n is None else 2 * n for n in lengths]

            def update_length_tags(self, n_produced, n_ports):
                gr.tagged_stream_block.update_length_tags(self, n_produced // 2, n_ports)

            def work(self, input_items, output_items):
                packet = input_items[0]
                output_items[0][:len(packet)] = packet
                return len(packet)

        key = pmt.intern("pairs")
        src = packet_source([[1, 2, 3, 4, 5, 6]],
                            length_tags=[(0, key, pmt.from_long(1)), (2, key, pmt.from_long(2))])
        block = pairs()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertEqual(snk.items(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(snk.tags, [(0, "pairs", 1), (2, "pairs", 2)])

    def test_025_empty_length_tag_key(self):
        # As in C++: without a key, work is that of a general block.
        class passthrough(gr.tagged_stream_block):
            def __init__(self):
                gr.tagged_stream_block.__init__(self, "passthrough", [np.uint8], [np.uint8], "")

            def work(self, input_items, output_items):
                n = min(len(input_items[0]), len(output_items[0]))
                output_items[0][:n] = input_items[0][:n]
                self.consume(0, n)
                return n

        packets = [[1, 2, 3], [4, 5]]
        src = packet_source(packets)
        block = passthrough()
        snk = recorder()
        self.run_chain(src, block, snk)

        self.assertEqual(snk.items(), flat(packets))
        self.assertEqual(snk.tags, [])

    def test_026_vector_items(self):
        dtype = (np.float32, 2)
        packets = [[[1, 2], [3, 4], [5, 6]], [[7, 8]]]
        src = packet_source(packets, dtype=dtype)
        snk = packet_sink(dtype=dtype)
        self.run_chain(src, snk)

        self.assertIsNone(snk.error)
        self.assertEqual(snk.packets, packets)

    def test_027_cpp_class_still_matches(self):
        # gr.tagged_stream_block used to be the bound C++ base class;
        # isinstance and issubclass checks against it keep working.
        cpp = gr.gr_python.tagged_stream_block
        self.assertIsNot(gr.tagged_stream_block, cpp)
        self.assertTrue(issubclass(cpp, gr.tagged_stream_block))
        self.assertTrue(issubclass(add_trailer, gr.tagged_stream_block))
        self.assertFalse(issubclass(add_trailer, cpp))
        self.assertFalse(issubclass(cpp, add_trailer))
        self.assertFalse(issubclass(gr.gr_python.sync_block, gr.tagged_stream_block))
        self.assertFalse(issubclass(recorder, gr.tagged_stream_block))
        self.assertTrue(isinstance(add_trailer(), gr.tagged_stream_block))
        self.assertFalse(isinstance(recorder(), gr.tagged_stream_block))


if __name__ == '__main__':
    gr_unittest.run(test_tagged_stream_block)
