#!/usr/bin/env python
#
# Copyright 2013 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Helpers for tagged streams, mostly used in QA code.

A tagged stream is a stream of packets in which the first item of each
packet has a tag, the length tag, whose value is the number of items of
the packet. These functions turn lists of packets into the data and the
tags of such a stream, and back.

    >>> from gnuradio.gr import packet_utils
    >>> data, tags = packet_utils.packets_to_vectors([[1, 2, 3], [4, 5]], "packet_len")
    >>> data
    [1, 2, 3, 4, 5]
    >>> [(tag.offset, tag.key, tag.value) for tag in tags]
    [(0, packet_len, 3), (3, packet_len, 2)]
    >>> packet_utils.vectors_to_packets(data, tags, "packet_len")
    [[1, 2, 3], [4, 5]]
"""

from gnuradio import gr
import pmt


def make_lengthtags(lengths, offsets, tagname='length', vlen=1):
    """
    Return a list of length tags, one for each packet.

    Args:

    lengths: the length of each packet.

    offsets: the offset of the first item of each packet; as many as there
    are lengths.

    tagname (str): the key of the tags.

    vlen (int): lengths and offsets are divided by vlen to give the tag
    values and tag offsets, for a stream whose items are vectors of that
    many elements.

        >>> tags = packet_utils.make_lengthtags([3, 2], [0, 3], "packet_len")
        >>> [(tag.offset, tag.key, tag.value) for tag in tags]
        [(0, packet_len, 3), (3, packet_len, 2)]
        >>> tags = packet_utils.make_lengthtags([4, 4], [0, 4], vlen=2)
        >>> [(tag.offset, tag.key, tag.value) for tag in tags]
        [(0, length, 2), (2, length, 2)]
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
    """
    Return the list of the code points of the characters of a str, or
    the list of the byte values of a bytes or bytearray object, as
    Python ints.

        >>> packet_utils.string_to_vector("abc")
        [97, 98, 99]
        >>> packet_utils.string_to_vector(b"\\x01\\x02")
        [1, 2]
    """
    if isinstance(string, (bytes, bytearray)):
        return list(string)
    return [ord(s) for s in string]


def strings_to_vectors(strings, tsb_tag_key):
    """
    Return the data and the length tags of a tagged stream that has one
    packet for each str, bytes or bytearray object, see
    packets_to_vectors().

        >>> data, tags = packet_utils.strings_to_vectors(["ab", "cde"], "packet_len")
        >>> data
        [97, 98, 99, 100, 101]
        >>> [(tag.offset, tag.value) for tag in tags]
        [(0, 2), (2, 3)]
        >>> data, tags = packet_utils.strings_to_vectors(["ab", b"c"], "packet_len")
        >>> data
        [97, 98, 99]
    """
    vs = [string_to_vector(string) for string in strings]
    return packets_to_vectors(vs, tsb_tag_key)


def vector_to_string(v):
    """
    Return the str made of the characters with the given code points (a
    list, tuple, bytes or numpy integer array); the reverse of
    string_to_vector().

        >>> packet_utils.vector_to_string([97, 98, 99])
        'abc'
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
    """
    Return the packets of a tagged stream as a list of str, see
    vectors_to_packets(); the reverse of strings_to_vectors().

        >>> data, tags = packet_utils.strings_to_vectors(["ab", "cde"], "packet_len")
        >>> packet_utils.vectors_to_strings(data, tags, "packet_len")
        ['ab', 'cde']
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
    """
    Return the number of bursts in a stream. A burst is a packet, or
    several packets that follow each other without items in between.

    Args:

    data: the items of the stream. Only its length is used, so it may be
    any sequence or numpy array.

    tags: the tags of the stream; those with another key than tsb_tag_key
    are ignored.

    tsb_tag_key (str): the key of the length tags.

    vlen (int): the values of the length tags are multiplied by vlen; the
    offsets of the tags are used as they are.

        >>> tags = packet_utils.make_lengthtags([3, 2], [0, 3], "packet_len")
        >>> packet_utils.count_bursts([1, 2, 3, 4, 5], tags, "packet_len")
        1
        >>> tags = packet_utils.make_lengthtags([3, 2], [0, 5], "packet_len")
        >>> packet_utils.count_bursts([1, 2, 3, 0, 0, 4, 5], tags, "packet_len")
        2
        >>> tags = packet_utils.make_lengthtags([2, 1, 2], [0, 2, 5], "len")
        >>> packet_utils.count_bursts([0] * 8, tags, "len")
        2

    Raises a ValueError for two length tags at the same offset, and an
    Exception for a length tag inside a packet.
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
    """
    Return the packets of a tagged stream, as a list with one slice of
    data for each packet; the reverse of packets_to_vectors().

    Args:

    data: the items of the stream. Every packet is a slice of data, so it
    has the type of data (list, tuple, bytes, numpy array, ...).

    tags: the tags of the stream; those with another key than tsb_tag_key
    are ignored.

    tsb_tag_key (str): the key of the length tags.

    vlen (int): the values of the length tags are multiplied by vlen; the
    offsets of the tags are used as they are.

        >>> tags = packet_utils.make_lengthtags([3, 2], [0, 3], "packet_len")
        >>> packet_utils.vectors_to_packets([1, 2, 3, 4, 5], tags, "packet_len")
        [[1, 2, 3], [4, 5]]
        >>> packet_utils.vectors_to_packets(b"abcde", tags, "packet_len")
        [b'abc', b'de']

    Raises a ValueError if the stream is not made of complete packets, one
    after the other from the first item on, that cover all of data: if a
    packet does not start with a length tag, has the length 0 or is cut
    off, and for two length tags at the same offset.

        >>> packet_utils.vectors_to_packets([1, 2, 3, 4], tags, "packet_len")
        Traceback (most recent call last):
            ...
        ValueError: The final packet is incomplete.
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

    Args:

    packets: a list of packets, each a sequence of items: a list, tuple,
    bytes, bytearray or numpy array.

    tsb_tag_key (str): the key of the length tags.

    vlen (int): the offsets and the values of the tags are divided by vlen,
    for a stream whose items are vectors of that many elements.

    The data is always a list, with the items of all packets, unconverted
    (ints for bytes, numpy scalars for numpy arrays). There is one tag
    for each packet, at the offset of its first item, with the length of
    the packet as its value.

        >>> data, tags = packet_utils.packets_to_vectors([[1, 2, 3], [4, 5]], "packet_len")
        >>> data
        [1, 2, 3, 4, 5]
        >>> [(tag.offset, tag.key, tag.value) for tag in tags]
        [(0, packet_len, 3), (3, packet_len, 2)]
        >>> data, tags = packet_utils.packets_to_vectors([[1, 2, 3, 4], [5, 6]], "packet_len", vlen=2)
        >>> [(tag.offset, tag.value) for tag in tags]
        [(0, 2), (2, 1)]
        >>> data, tags = packet_utils.packets_to_vectors([[1, 2, 3], b"ab"], "packet_len")
        >>> data
        [1, 2, 3, 97, 98]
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
