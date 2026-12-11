#!/usr/bin/env python
#
# Copyright 2013 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

from gnuradio import gr
import pmt


def make_lengthtags(lengths, offsets, tagname='length', vlen=1):
    """ Returns a list of length tags, one per (length, offset) pair.
    Lengths and offsets are divided by vlen to give the tag values and
    tag offsets.

    >>> tags = make_lengthtags([3, 1], [0, 3], 'len')
    >>> [(t.offset, pmt.to_long(t.value)) for t in tags]
    [(0, 3), (3, 1)]
    """
    tags = []
    assert(len(offsets) == len(lengths))
    for offset, length in zip(offsets, lengths):
        tag = gr.tag_t()
        tag.offset = offset // vlen
        tag.key = pmt.string_to_symbol(tagname)
        tag.value = pmt.from_long(length // vlen)
        tags.append(tag)
    return tags


def string_to_vector(string):
    """ Returns the list of character codes of a str, or the list of
    byte values of a bytes or bytearray object, as Python ints.

    >>> string_to_vector("ab")
    [97, 98]
    >>> string_to_vector(b"\\x01\\x02")
    [1, 2]
    """
    if isinstance(string, (bytes, bytearray)):
        return list(string)
    return [ord(s) for s in string]


def strings_to_vectors(strings, tsb_tag_key):
    """ Returns a single data vector and a list of length tags for a
    sequence of packets given as str, bytes or bytearray objects.

    >>> data, tags = strings_to_vectors(["ab", b"c"], "len")
    >>> data
    [97, 98, 99]
    """
    vs = [string_to_vector(string) for string in strings]
    return packets_to_vectors(vs, tsb_tag_key)


def vector_to_string(v):
    """ Returns the str made of the characters whose codes are in v
    (a list, tuple, bytes or numpy integer array).

    >>> vector_to_string([97, 98])
    'ab'
    """
    return ''.join(map(chr, v))


def vector_to_bytes(v):
    """ Returns the bytes object made of the values in v (a list, tuple,
    bytes or numpy integer array). The bytes counterpart of
    vector_to_string(); a value outside 0..255 raises ValueError.

    >>> vector_to_bytes([1, 2, 255])
    b'\\x01\\x02\\xff'
    """
    return bytes(list(v))


def vectors_to_strings(data, tags, tsb_tag_key):
    """ Splits a tagged data vector into packets (see vectors_to_packets())
    and returns them as a list of str.

    >>> data, tags = strings_to_vectors(["ab", "c"], "len")
    >>> vectors_to_strings(data, tags, "len")
    ['ab', 'c']
    """
    packets = vectors_to_packets(data, tags, tsb_tag_key)
    return [vector_to_string(packet) for packet in packets]


def vectors_to_bytes(data, tags, tsb_tag_key):
    """ Splits a tagged data vector into packets (see vectors_to_packets())
    and returns them as a list of bytes. The bytes counterpart of
    vectors_to_strings().

    >>> data, tags = packets_to_vectors([b"ab", b"c"], "len")
    >>> vectors_to_bytes(data, tags, "len")
    [b'ab', b'c']
    """
    packets = vectors_to_packets(data, tags, tsb_tag_key)
    return [vector_to_bytes(packet) for packet in packets]


def count_bursts(data, tags, tsb_tag_key, vlen=1):
    """ Returns the number of bursts in a tagged data vector. A burst is
    a run of packets that follow each other without a gap. Only the
    length of data is used, so it may be any sequence or numpy array.

    >>> tags = make_lengthtags([2, 1, 2], [0, 2, 5], "len")
    >>> count_bursts([0] * 8, tags, "len")
    2
    """
    lengthtags = [t for t in tags
                  if pmt.symbol_to_string(t.key) == tsb_tag_key]
    lengths = {}
    for tag in lengthtags:
        if tag.offset in lengths:
            raise ValueError(
                "More than one tags with key {0} with the same offset={1}."
                .format(tsb_tag_key, tag.offset))
        lengths[tag.offset] = pmt.to_long(tag.value) * vlen
    in_burst = False
    in_packet = False
    packet_length = None
    packet_pos = None
    burst_count = 0
    for pos in range(len(data)):
        if pos in lengths:
            if in_packet:
                raise Exception(
                    "Received packet tag while in packet. "
                    "Got tag at pos {0} current packet_pos is {1}".format(
                        pos, packet_pos))
            packet_pos = -1
            packet_length = lengths[pos]
            in_packet = True
            if not in_burst:
                burst_count += 1
            in_burst = True
        elif not in_packet:
            in_burst = False
        if in_packet:
            packet_pos += 1
            if packet_pos == packet_length - 1:
                in_packet = False
                packet_pos = None
    return burst_count


def vectors_to_packets(data, tags, tsb_tag_key, vlen=1):
    """ Splits a tagged data vector into a list of packets, using the
    tags with key tsb_tag_key. Every packet is a slice of data, so it
    has the type of data (list, tuple, bytes, numpy array, ...).
    Raises ValueError if the tags do not describe back-to-back packets
    that cover all of data.

    >>> data, tags = packets_to_vectors([[1, 2, 3], [4]], "len")
    >>> vectors_to_packets(data, tags, "len")
    [[1, 2, 3], [4]]
    """
    lengthtags = [t for t in tags
                  if pmt.symbol_to_string(t.key) == tsb_tag_key]
    lengths = {}
    for tag in lengthtags:
        if tag.offset in lengths:
            raise ValueError(
                "More than one tags with key {0} with the same offset={1}."
                .format(tsb_tag_key, tag.offset))
        lengths[tag.offset] = pmt.to_long(tag.value) * vlen
    if 0 not in lengths:
        raise ValueError("There is no tag with key {0} and an offset of 0"
                         .format(tsb_tag_key))
    pos = 0
    packets = []
    while pos < len(data):
        if pos not in lengths:
            raise ValueError("There is no tag with key {0} and an offset of {1}."
                             "We were expecting one."
                             .format(tsb_tag_key, pos))
        length = lengths[pos]
        if length == 0:
            raise ValueError("Packets cannot have zero length.")
        if pos + length > len(data):
            raise ValueError("The final packet is incomplete.")
        packets.append(data[pos: pos + length])
        pos += length
    return packets


def packets_to_vectors(packets, tsb_tag_key, vlen=1):
    """ Returns a single data vector and a set of tags.
    If used with blocks.vector_source_X, this set of data
    and tags will produced a correct tagged stream.

    Every packet may be a list, tuple, bytes, bytearray or numpy array.
    The data vector is always a list; its elements are the elements of
    the packets, unconverted (ints for bytes, numpy scalars for numpy
    arrays).

    >>> data, tags = packets_to_vectors([[1, 2, 3], b"ab"], "len")
    >>> data
    [1, 2, 3, 97, 98]
    >>> [(t.offset, pmt.to_long(t.value)) for t in tags]
    [(0, 3), (3, 2)]
    """
    tags = []
    data = []
    offset = 0
    for packet in packets:
        data.extend(packet)
        tag = gr.tag_t()
        tag.offset = offset // vlen
        tag.key = pmt.string_to_symbol(tsb_tag_key)
        tag.value = pmt.from_long(len(packet) // vlen)
        tags.append(tag)
        offset = offset + len(packet)
    return data, tags
