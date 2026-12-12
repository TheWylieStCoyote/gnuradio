#!/usr/bin/env python
#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

import contextlib
import io

import numpy
import pmt
from gnuradio import gr, gr_unittest
from gnuradio.gr import packet_utils


def tag_list(tags):
    """ Returns the tags as a list of (offset, key, value) tuples. """
    return [(t.offset, pmt.symbol_to_string(t.key), pmt.to_long(t.value))
            for t in tags]


def length_tags(*offsets_and_lengths, key='len'):
    """ Returns length tags for the given (offset, length) pairs. """
    return packet_utils.make_lengthtags(
        [length for _, length in offsets_and_lengths],
        [offset for offset, _ in offsets_and_lengths],
        key)


class test_packet_utils(gr_unittest.TestCase):

    def assertAllInstances(self, seq, cls):
        for item in seq:
            self.assertIs(type(item), cls)

    # Tests 0xx pin the behaviour the module had before bytes support was
    # added; they pass against the old code as well.

    def test_001_make_lengthtags(self):
        tags = packet_utils.make_lengthtags([3, 1], [0, 3])
        self.assertIsInstance(tags, list)
        self.assertAllInstances(tags, gr.tag_t)
        self.assertEqual(tag_list(tags), [(0, 'length', 3), (3, 'length', 1)])
        tags = packet_utils.make_lengthtags((4, 2), (0, 4), tagname='k', vlen=2)
        self.assertEqual(tag_list(tags), [(0, 'k', 2), (2, 'k', 1)])
        tags = packet_utils.make_lengthtags(numpy.array([3, 1]),
                                            numpy.array([0, 3]), 'k')
        self.assertEqual(tag_list(tags), [(0, 'k', 3), (3, 'k', 1)])

    def test_002_make_lengthtags_empty_and_mismatch(self):
        self.assertEqual(packet_utils.make_lengthtags([], []), [])
        with self.assertRaises(AssertionError):
            packet_utils.make_lengthtags([1], [])

    def test_003_string_to_vector_str(self):
        v = packet_utils.string_to_vector("ab")
        self.assertIsInstance(v, list)
        self.assertEqual(v, [97, 98])
        self.assertAllInstances(v, int)
        self.assertEqual(packet_utils.string_to_vector(""), [])
        # Characters are not limited to one byte
        self.assertEqual(packet_utils.string_to_vector("€\x00"), [8364, 0])
        # Any iterable of single characters goes through ord()
        self.assertEqual(packet_utils.string_to_vector(['a', 'b']), [97, 98])
        self.assertEqual(packet_utils.string_to_vector([b'a', b'b']), [97, 98])

    def test_004_string_to_vector_rejects_ints(self):
        with self.assertRaises(TypeError):
            packet_utils.string_to_vector([97, 98])

    def test_005_strings_to_vectors_str(self):
        result = packet_utils.strings_to_vectors(["ab", "c"], "len")
        self.assertIsInstance(result, tuple)
        data, tags = result
        self.assertIsInstance(data, list)
        self.assertEqual(data, [97, 98, 99])
        self.assertAllInstances(data, int)
        self.assertIsInstance(tags, list)
        self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 1)])
        data, tags = packet_utils.strings_to_vectors(("ab", "c"), tsb_tag_key="k")
        self.assertEqual(data, [97, 98, 99])
        self.assertEqual(tag_list(tags), [(0, 'k', 2), (2, 'k', 1)])

    def test_006_strings_to_vectors_empty(self):
        self.assertEqual(packet_utils.strings_to_vectors([], "len"), ([], []))
        data, tags = packet_utils.strings_to_vectors(["", "a"], "len")
        self.assertEqual(data, [97])
        self.assertEqual(tag_list(tags), [(0, 'len', 0), (0, 'len', 1)])

    def test_007_vector_to_string(self):
        s = packet_utils.vector_to_string([97, 98])
        self.assertIs(type(s), str)
        self.assertEqual(s, "ab")
        self.assertEqual(packet_utils.vector_to_string((97, 98)), "ab")
        self.assertEqual(packet_utils.vector_to_string(b"ab"), "ab")
        self.assertEqual(packet_utils.vector_to_string(bytearray(b"ab")), "ab")
        self.assertEqual(packet_utils.vector_to_string([]), "")
        self.assertEqual(packet_utils.vector_to_string([0, 255, 256, 8364]),
                         "\x00\xffĀ€")
        with self.assertRaises(ValueError):
            packet_utils.vector_to_string([-1])
        with self.assertRaises(TypeError):
            packet_utils.vector_to_string([97.0])

    def test_008_vector_to_string_numpy(self):
        for dtype in (numpy.uint8, numpy.int8, numpy.uint16, numpy.int32,
                      numpy.int64):
            s = packet_utils.vector_to_string(numpy.array([97, 98], dtype=dtype))
            self.assertIs(type(s), str)
            self.assertEqual(s, "ab")
        self.assertEqual(
            packet_utils.vector_to_string(numpy.array([], dtype=numpy.uint8)), "")
        with self.assertRaises(TypeError):
            packet_utils.vector_to_string(numpy.array([97], dtype=numpy.float32))

    def test_009_vectors_to_strings(self):
        tags = length_tags((0, 2), (2, 1))
        for data in ([97, 98, 99], (97, 98, 99), b"abc",
                     numpy.array([97, 98, 99], dtype=numpy.uint8)):
            strings = packet_utils.vectors_to_strings(data, tags, "len")
            self.assertIsInstance(strings, list)
            self.assertEqual(strings, ["ab", "c"])
            self.assertAllInstances(strings, str)
        self.assertEqual(
            packet_utils.vectors_to_strings([], tags, tsb_tag_key="len"), [])

    def test_010_strings_round_trip(self):
        strings = ["hello", "\x00\xff", "wörld", "!"]
        data, tags = packet_utils.strings_to_vectors(strings, "len")
        self.assertEqual(len(data), sum(len(s) for s in strings))
        self.assertEqual(packet_utils.vectors_to_strings(data, tags, "len"),
                         strings)

    def test_011_packets_to_vectors(self):
        result = packet_utils.packets_to_vectors([[1, 2, 3], [4]], "len")
        self.assertIsInstance(result, tuple)
        data, tags = result
        self.assertIsInstance(data, list)
        self.assertEqual(data, [1, 2, 3, 4])
        self.assertAllInstances(data, int)
        self.assertIsInstance(tags, list)
        self.assertAllInstances(tags, gr.tag_t)
        self.assertEqual(tag_list(tags), [(0, 'len', 3), (3, 'len', 1)])
        # Tuples of tuples, as the QA of other modules pass them
        data, tags = packet_utils.packets_to_vectors(((1, 2), (3,)), "k")
        self.assertIsInstance(data, list)
        self.assertEqual(data, [1, 2, 3])
        self.assertEqual(tag_list(tags), [(0, 'k', 2), (2, 'k', 1)])
        # Elements are passed through unconverted
        data, tags = packet_utils.packets_to_vectors([[1.5, 2 + 1j]], "k")
        self.assertEqual(data, [1.5, 2 + 1j])
        self.assertIs(type(data[0]), float)
        self.assertIs(type(data[1]), complex)

    def test_012_packets_to_vectors_empty(self):
        self.assertEqual(packet_utils.packets_to_vectors([], "len"), ([], []))
        data, tags = packet_utils.packets_to_vectors([[1], [], [2]], "len")
        self.assertEqual(data, [1, 2])
        self.assertEqual(tag_list(tags),
                         [(0, 'len', 1), (1, 'len', 0), (1, 'len', 1)])

    def test_013_packets_to_vectors_vlen(self):
        data, tags = packet_utils.packets_to_vectors(
            [[1, 2, 3, 4], [5, 6]], "len", vlen=2)
        self.assertEqual(data, [1, 2, 3, 4, 5, 6])
        self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 1)])

    def test_014_packets_to_vectors_bytes(self):
        data, tags = packet_utils.packets_to_vectors(
            [b"ab", bytearray(b"c")], "len")
        self.assertIsInstance(data, list)
        self.assertEqual(data, [97, 98, 99])
        self.assertAllInstances(data, int)
        self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 1)])

    def test_015_packets_to_vectors_numpy(self):
        # The elements of numpy packets stay numpy scalars
        for dtype in (numpy.uint8, numpy.int16, numpy.int64, numpy.float32,
                      numpy.complex64):
            packets = [numpy.array([1, 2], dtype=dtype),
                       numpy.array([3], dtype=dtype)]
            data, tags = packet_utils.packets_to_vectors(packets, "len")
            self.assertIsInstance(data, list)
            self.assertEqual(data, [1, 2, 3])
            self.assertAllInstances(data, dtype)
            self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 1)])
        # The rows of a two dimensional array are the packets
        data, tags = packet_utils.packets_to_vectors(
            numpy.array([[1, 2], [3, 4]], dtype=numpy.uint8), "len")
        self.assertIsInstance(data, list)
        self.assertEqual(data, [1, 2, 3, 4])
        self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 2)])

    def test_016_vectors_to_packets(self):
        tags = length_tags((0, 2), (2, 1))
        # Tags with other keys are ignored
        tags += length_tags((1, 7), key='other')
        packets = packet_utils.vectors_to_packets([7, 8, 9], tags, "len")
        self.assertIsInstance(packets, list)
        self.assertEqual(packets, [[7, 8], [9]])
        self.assertAllInstances(packets, list)
        self.assertAllInstances(packets[0], int)
        packets = packet_utils.vectors_to_packets((7, 8, 9), tags, tsb_tag_key="len")
        self.assertEqual(packets, [(7, 8), (9,)])
        self.assertAllInstances(packets, tuple)
        # No data: no packets, as long as there is a tag at offset 0
        self.assertEqual(packet_utils.vectors_to_packets([], tags, "len"), [])

    def test_017_vectors_to_packets_bytes_and_numpy(self):
        # Packets are slices of the data, so they keep its type
        tags = length_tags((0, 2), (2, 1))
        packets = packet_utils.vectors_to_packets(b"abc", tags, "len")
        self.assertEqual(packets, [b"ab", b"c"])
        self.assertAllInstances(packets, bytes)
        packets = packet_utils.vectors_to_packets(bytearray(b"abc"), tags, "len")
        self.assertEqual(packets, [bytearray(b"ab"), bytearray(b"c")])
        self.assertAllInstances(packets, bytearray)
        for dtype in (numpy.uint8, numpy.int32, numpy.float32, numpy.complex64):
            data = numpy.array([7, 8, 9], dtype=dtype)
            packets = packet_utils.vectors_to_packets(data, tags, "len")
            self.assertIsInstance(packets, list)
            self.assertAllInstances(packets, numpy.ndarray)
            self.assertEqual([p.dtype for p in packets], [data.dtype] * 2)
            self.assertEqual([p.tolist() for p in packets], [[7, 8], [9]])

    def test_018_vectors_to_packets_vlen(self):
        # Tag values are counted in vectors, tag offsets in elements
        tags = length_tags((0, 2), (4, 1))
        packets = packet_utils.vectors_to_packets(
            [0, 1, 2, 3, 4, 5], tags, "len", vlen=2)
        self.assertEqual(packets, [[0, 1, 2, 3], [4, 5]])
        data, tags = packet_utils.packets_to_vectors([[1, 2, 3, 4]], "len", vlen=2)
        self.assertEqual(
            packet_utils.vectors_to_packets(data, tags, "len", vlen=2),
            [[1, 2, 3, 4]])

    def test_019_vectors_to_packets_errors(self):
        cases = (
            # No tag at offset 0
            (length_tags((1, 2)),
             "There is no tag with key len and an offset of 0"),
            # No tag at all with this key
            (length_tags((0, 3), key='other'),
             "There is no tag with key len and an offset of 0"),
            # No tag where the second packet starts
            (length_tags((0, 2)),
             "There is no tag with key len and an offset of 2."
             "We were expecting one."),
            (length_tags((0, 0)),
             "Packets cannot have zero length."),
            (length_tags((0, 2), (2, 5)),
             "The final packet is incomplete."),
            (length_tags((0, 2), (0, 1)),
             "More than one tags with key len with the same offset=0."),
        )
        for tags, message in cases:
            with self.assertRaises(ValueError) as cm:
                packet_utils.vectors_to_packets([1, 2, 3], tags, "len")
            self.assertEqual(str(cm.exception), message)
            with self.assertRaises(ValueError) as cm:
                packet_utils.vectors_to_strings([1, 2, 3], tags, "len")
            self.assertEqual(str(cm.exception), message)
        with self.assertRaises(ValueError):
            packet_utils.vectors_to_packets([], [], "len")

    def test_020_packets_round_trip(self):
        packets = [[0, 1, 2], [3], [4, 5], list(range(6, 40))]
        data, tags = packet_utils.packets_to_vectors(packets, "len")
        self.assertEqual(data, list(range(40)))
        self.assertEqual(packet_utils.vectors_to_packets(data, tags, "len"),
                         packets)
        self.assertEqual(packet_utils.count_bursts(data, tags, "len"), 1)

    def test_021_count_bursts(self):
        # Two packets back to back, a gap, then a third packet
        tags = length_tags((0, 2), (2, 1), (5, 2))
        count = packet_utils.count_bursts([0] * 8, tags, "len")
        self.assertIs(type(count), int)
        self.assertEqual(count, 2)
        # Only the length of the data matters
        self.assertEqual(packet_utils.count_bursts((0,) * 8, tags, "len"), 2)
        self.assertEqual(packet_utils.count_bursts(bytes(8), tags, "len"), 2)
        self.assertEqual(
            packet_utils.count_bursts(numpy.zeros(8), tags, tsb_tag_key="len"), 2)
        # Three separate packets, none of them at the start
        tags = length_tags((1, 2), (4, 1), (6, 1))
        self.assertEqual(packet_utils.count_bursts([0] * 8, tags, "len"), 3)
        # A packet longer than the data still counts
        self.assertEqual(
            packet_utils.count_bursts([0] * 4, length_tags((0, 10)), "len"), 1)
        # Nothing to count
        self.assertEqual(packet_utils.count_bursts([], [], "len"), 0)
        self.assertEqual(packet_utils.count_bursts([], tags, "len"), 0)
        self.assertEqual(packet_utils.count_bursts([0] * 8, tags, "other"), 0)

    def test_022_count_bursts_vlen(self):
        tags = length_tags((0, 2), (4, 1), (7, 1))
        self.assertEqual(
            packet_utils.count_bursts([0] * 10, tags, "len", vlen=2), 2)
        self.assertEqual(
            packet_utils.count_bursts([0] * 10, tags, "len", vlen=1), 3)

    def test_023_count_bursts_errors(self):
        with self.assertRaises(ValueError) as cm:
            packet_utils.count_bursts(
                [1, 2, 3], length_tags((0, 2), (0, 1)), "len")
        self.assertEqual(
            str(cm.exception),
            "More than one tags with key len with the same offset=0.")
        # A tag inside a packet is raised; where it is, is reported with
        # it: on stdout or in the message
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            with self.assertRaises(Exception) as cm:
                packet_utils.count_bursts(
                    [1, 2, 3], length_tags((0, 3), (1, 1)), "len")
        self.assertIs(type(cm.exception), Exception)
        self.assertTrue(str(cm.exception).startswith(
            "Received packet tag while in packet."))
        self.assertIn("Got tag at pos 1 current packet_pos is 0",
                      output.getvalue() + str(cm.exception))

    # Tests 1xx cover bytes input and the bytes counterparts of the string
    # functions.

    def test_101_string_to_vector_bytes(self):
        for string in (b"ab\x00\xff", bytearray(b"ab\x00\xff")):
            v = packet_utils.string_to_vector(string)
            self.assertIsInstance(v, list)
            self.assertEqual(v, [97, 98, 0, 255])
            self.assertAllInstances(v, int)
        self.assertEqual(packet_utils.string_to_vector(b""), [])
        self.assertEqual(packet_utils.string_to_vector(bytearray()), [])

    def test_102_strings_to_vectors_bytes(self):
        data, tags = packet_utils.strings_to_vectors([b"ab", b"c"], "len")
        self.assertIsInstance(data, list)
        self.assertEqual(data, [97, 98, 99])
        self.assertAllInstances(data, int)
        self.assertEqual(tag_list(tags), [(0, 'len', 2), (2, 'len', 1)])
        # str, bytes and bytearray packets can be mixed
        data, tags = packet_utils.strings_to_vectors(
            ["ab", b"\x01", bytearray(b"\x02\x03")], "len")
        self.assertEqual(data, [97, 98, 1, 2, 3])
        self.assertAllInstances(data, int)
        self.assertEqual(tag_list(tags),
                         [(0, 'len', 2), (2, 'len', 1), (3, 'len', 2)])

    def test_103_vector_to_bytes(self):
        b = packet_utils.vector_to_bytes([97, 98, 0, 255])
        self.assertIs(type(b), bytes)
        self.assertEqual(b, b"ab\x00\xff")
        for v in ((97, 98), b"ab", bytearray(b"ab")):
            b = packet_utils.vector_to_bytes(v)
            self.assertIs(type(b), bytes)
            self.assertEqual(b, b"ab")
        self.assertEqual(packet_utils.vector_to_bytes([]), b"")
        self.assertEqual(packet_utils.vector_to_bytes(()), b"")

    def test_104_vector_to_bytes_numpy(self):
        # The values are used, whatever the item size of the array
        for dtype in (numpy.uint8, numpy.int8, numpy.uint16, numpy.int32,
                      numpy.int64):
            b = packet_utils.vector_to_bytes(numpy.array([97, 98], dtype=dtype))
            self.assertIs(type(b), bytes)
            self.assertEqual(b, b"ab")
        self.assertEqual(
            packet_utils.vector_to_bytes(numpy.array([], dtype=numpy.int32)), b"")
        self.assertEqual(
            packet_utils.vector_to_bytes(numpy.arange(256, dtype=numpy.uint8)),
            bytes(range(256)))

    def test_105_vector_to_bytes_errors(self):
        for v in ([256], [-1], numpy.array([300], dtype=numpy.uint16),
                  numpy.array([-1], dtype=numpy.int8)):
            with self.assertRaises(ValueError):
                packet_utils.vector_to_bytes(v)
        for v in ([97.0], numpy.array([97], dtype=numpy.float32), "ab", 5):
            with self.assertRaises(TypeError):
                packet_utils.vector_to_bytes(v)

    def test_106_vectors_to_bytes(self):
        tags = length_tags((0, 2), (2, 1))
        for data in ([97, 98, 99], (97, 98, 99), b"abc", bytearray(b"abc"),
                     numpy.array([97, 98, 99], dtype=numpy.uint8),
                     numpy.array([97, 98, 99], dtype=numpy.int64)):
            packets = packet_utils.vectors_to_bytes(data, tags, "len")
            self.assertIsInstance(packets, list)
            self.assertEqual(packets, [b"ab", b"c"])
            self.assertAllInstances(packets, bytes)
        self.assertEqual(
            packet_utils.vectors_to_bytes([], tags, tsb_tag_key="len"), [])
        # The errors are those of vectors_to_packets
        with self.assertRaises(ValueError) as cm:
            packet_utils.vectors_to_bytes([1, 2, 3], length_tags((0, 2)), "len")
        self.assertEqual(str(cm.exception),
                         "There is no tag with key len and an offset of 2."
                         "We were expecting one.")
        with self.assertRaises(ValueError):
            packet_utils.vectors_to_bytes([1, 256, 3], tags, "len")

    def test_107_bytes_round_trip(self):
        payload = bytes(range(256))
        v = packet_utils.string_to_vector(payload)
        self.assertEqual(v, list(range(256)))
        self.assertEqual(packet_utils.vector_to_bytes(v), payload)
        packets = [b"hello", b"\x00\xff", payload, b"!"]
        data, tags = packet_utils.strings_to_vectors(packets, "len")
        self.assertEqual(packet_utils.vectors_to_bytes(data, tags, "len"),
                         packets)
        data, tags = packet_utils.packets_to_vectors(packets, "len")
        self.assertEqual(packet_utils.vectors_to_bytes(data, tags, "len"),
                         packets)
        # A numpy array, as a vector sink returns it
        self.assertEqual(
            packet_utils.vectors_to_bytes(
                numpy.array(data, dtype=numpy.uint8), tags, "len"),
            packets)


if __name__ == '__main__':
    gr_unittest.run(test_packet_utils)
