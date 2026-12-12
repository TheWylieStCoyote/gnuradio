#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Keys of stream tags that say what type of value the tag carries.

A stream tag is found by its key, a string, and carries any PMT as its
value: nothing says that the value of 'packet_len' is an integer. A
gr.tag_key holds the name and the type of the value:

    PACKET_LEN = gr.tag_key('packet_len', int)

    def work(self, input_items, output_items):
        self.add_tag(0, index, PACKET_LEN, 64)     # a TypeError for '64'
        for tag in self.tags(0, key=PACKET_LEN):   # the tags 'packet_len'
            tag.value                              # an int

The keys that the blocks of GNU Radio use, where all of them agree on the
type of the value, are defined here:

    for tag in self.tags(0, key=gr.tag_keys.RX_TIME):
        tag.value.full_secs, tag.value.frac_secs   # a gr.time_tag
        float(tag.value)

A key can be given wherever the key of a tag is given as a str: to tags()
and add_tag(), to add_item_tag(), get_tags_in_range() and
get_tags_in_window() of a block, and to gr.tag_t().

    >>> from gnuradio import gr
    >>> PACKET_LEN = gr.tag_key('packet_len', int)
    >>> PACKET_LEN == gr.tag_keys.PACKET_LEN
    True
    >>> gr.tag_t(0, PACKET_LEN, 64)
    <gr.tag_t offset=0 key=packet_len value=64 srcid=#f>
    >>> gr.tag_t(0, PACKET_LEN, '64')
    Traceback (most recent call last):
        ...
    TypeError: tag_t(): the value of a tag 'packet_len' is int, not str '64'
    >>> gr.tag_keys.RX_TIME, gr.tag_keys.RX_FREQ, gr.tag_keys.SQUELCH_SOB
    (gr.tag_key('rx_time', gr.time_tag), gr.tag_key('rx_freq', float), gr.tag_key('squelch_sob', None))
"""

import typing as _typing

import pmt as _pmt

from . import _tag_types

_T = _typing.TypeVar('_T')
_UINT64_MAX = (1 << 64) - 1


class tag_key(_typing.Generic[_T]):
    """
    The key of a stream tag together with the type of the value that tags
    with this key carry.

        PACKET_LEN = gr.tag_key('packet_len', int)
        PACKET_LEN.name       # 'packet_len'; also str(PACKET_LEN)
        PACKET_LEN.type       # int
        PACKET_LEN.symbol     # the key as it is in the tag: pmt.intern('packet_len')

    Args:
        name: the key, a str
        type: the type of the value; typing.Any, which is the default, for
            a key that says nothing about its value

    ==========================  ===========================================
    type                        PMT
    ==========================  ===========================================
    int                         integer, or uint64 (a bool is no int)
    float                       real; an int is taken, an integer PMT read
    complex                     complex; int and float are taken and read
    bool                        bool
    str                         symbol
    bytes                       u8vector
    None                        the null PMT, for a tag that only marks an
                                item; its value is None
    numpy.uint64, numpy.int8..  integer of that range, read as an int;
                                numpy.uint64 is written as a uint64 PMT
    numpy.ndarray               uniform vector of any dtype
    numpy.typing.NDArray[T]     uniform vector of dtype T
    typing.Tuple[A, B]          tuple with these items
    typing.Tuple[A, ...]        tuple of any length
    a typing.NamedTuple         tuple with its fields; read as the NamedTuple
    gr.time_tag                 tuple of uint64 and real, as 'rx_time' is
    typing.Any                  anything, as pmt.to_pmt() and
                                pmt.to_python() convert it
    pmt.pmt_base                the PMT itself, not converted
    ==========================  ===========================================

    A block written in Python gives the key to add_tag() and tags(), see
    there. Where there is no such helper, the key converts and checks:

        p = PACKET_LEN.to_pmt(64)         # TypeError for '64'
        n = PACKET_LEN.to_python(p)       # TypeError if p is no integer

    Keys can't be changed. Two keys are equal if their names and their types
    are, and they can be keys of a dict. A key is not equal to its name: a
    str and a key that were equal would have to be one key of a dict, and
    two keys of one name and different types would both be equal to the
    name, but not to each other. Compare key.name.

    For a type checker, tag_key is generic in the type of the value:
    gr.tag_key('packet_len', int) is a gr.tag_key[int], and the value of a
    tag that tags(0, key=PACKET_LEN) gives is an int.

    This block adds the lengths of the packets it is told of, and marks
    the long ones; gr_unittest.run_block() runs it:

        >>> import numpy
        >>> from gnuradio import gr_unittest
        >>> PACKET_LEN = gr.tag_key('packet_len', int)
        >>> LONG = gr.tag_key('long', bool)
        >>> class lengths(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "lengths", [numpy.uint8], [numpy.uint8])
        ...         self.total = 0
        ...     def work(self, input_items, output_items):
        ...         for tag in self.tags(0, key=PACKET_LEN):
        ...             self.total += tag.value
        ...             if tag.value > 2:
        ...                 self.add_tag(0, tag.index, LONG, True)
        ...         output_items[0][:] = input_items[0]
        ...         return len(output_items[0])
        >>> blk = lengths()
        >>> result = gr_unittest.run_block(blk, numpy.arange(5, dtype=numpy.uint8),
        ...                                in_tags=[(0, PACKET_LEN, 2), (2, PACKET_LEN, 3)], tags=True)
        >>> blk.total
        5
        >>> [(tag.offset, tag.key, tag.value) for tag in result.tags if LONG.name == str(tag.key)]
        [(2, long, #t)]
        >>> PACKET_LEN.name, PACKET_LEN.type, PACKET_LEN.symbol
        ('packet_len', <class 'int'>, packet_len)
        >>> PACKET_LEN == gr.tag_key('packet_len', int), PACKET_LEN == 'packet_len'
        (True, False)
    """

    __slots__ = ('_name', '_type', '_codec', '_symbol', '_hash')

    _name: str
    _codec: _tag_types.Codec
    _symbol: _pmt.pmt_base
    _hash: int

    @_typing.overload
    def __init__(self: 'tag_key[None]', name: str, type: None) -> None:
        ...

    @_typing.overload
    def __init__(self, name: str, type: '_typing.Type[_T]') -> None:
        ...

    @_typing.overload
    def __init__(self: 'tag_key[_typing.Any]', name: str, type: _typing.Any = ...) -> None:
        ...

    def __init__(self, name, type=_typing.Any):
        """
        name: the key, a str. type: the type of the value, see the class;
        a TypeError for what is none of these types.

            >>> gr.tag_key('frame_len', int)
            gr.tag_key('frame_len', int)
            >>> gr.tag_key('note')
            gr.tag_key('note', Any)
            >>> gr.tag_key('frame_len', set)        # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            TypeError: gr.tag_key('frame_len'): ...
        """
        if not isinstance(name, str):
            raise TypeError("gr.tag_key(): the name of a key is a str, not %r" % (name,))
        try:
            codec = _tag_types.codec(type)
        except TypeError as e:
            raise TypeError("gr.tag_key(%r): %s" % (name, e)) from None
        set_field = object.__setattr__
        set_field(self, '_name', name)
        set_field(self, '_type', type)
        set_field(self, '_codec', codec)
        set_field(self, '_symbol', _pmt.intern(name))
        set_field(self, '_hash', hash((name, id(codec))))

    name = property(lambda self: self._name, doc="The key: a str.")
    type = property(lambda self: self._type, doc="The type of the value of the tags with this key.")
    symbol = property(lambda self: self._symbol,
                      doc="The key as tags have it: the symbol PMT pmt.intern(name).")

    def to_pmt(self, value: _T) -> _pmt.pmt_base:
        """
        The PMT for value as the value of a tag with this key. Raises a
        TypeError if value is not of the type of the key. A PMT is taken as
        it is, if it is what a value of the type is converted to.

            >>> gr.tag_key('rx_freq', float).to_pmt(915e6)
            9.15e+08
        """
        try:
            if isinstance(value, _pmt.pmt_base):
                self._codec.decode(value)
                return value
            return self._codec.encode(value)
        except _tag_types.Mismatch:
            raise TypeError(self._mismatch(value)) from None

    def to_python(self, value: _pmt.pmt_base) -> _T:
        """
        The Python value of the PMT that is the value of a tag with this key.
        Raises a TypeError if the PMT is not what a value of the type of the
        key is converted to.

            >>> key = gr.tag_key('rx_freq', float)
            >>> tag = gr.tag_t(0, 'rx_freq', 915e6)
            >>> key.to_python(tag.value)
            915000000.0
            >>> key.to_python(pmt.intern('high'))
            Traceback (most recent call last):
                ...
            TypeError: the value of a tag 'rx_freq' is float, not the symbol PMT high
        """
        try:
            return self._codec.decode(value)
        except _tag_types.Mismatch:
            raise TypeError(self._mismatch(value)) from None

    def _mismatch(self, value):
        """ What is wrong about value, for the message of a TypeError """
        return "the value of a tag %r is %s, not %s" % (
            self._name, self._codec.name, _tag_types.describe(value))

    def __pmt__(self):
        """ What pmt.to_pmt(key) gives: the symbol, as the key of a tag is. """
        return self._symbol

    def __str__(self):
        """ The name of the key. """
        return self._name

    def __repr__(self):
        """ As the key is written: gr.tag_key('packet_len', int). """
        tp = self._type
        if tp is None or isinstance(tp, type) and tp is not _pmt.pmt_base:
            # int, numpy.uint64, gr.time_tag
            written = self._codec.name
        else:
            written = repr(tp).replace('typing.', '')
        return "gr.tag_key(%r, %s)" % (self._name, written)

    def __eq__(self, other):
        """ Keys are equal if their names and their types are; a key is not equal to a str. """
        if isinstance(other, tag_key):
            return self._name == other._name and self._codec is other._codec
        return NotImplemented

    def __ne__(self, other):
        """ The opposite of ==. """
        if isinstance(other, tag_key):
            return not (self._name == other._name and self._codec is other._codec)
        return NotImplemented

    def __hash__(self):
        """ By name and type, as ==: keys can be keys of a dict. """
        return self._hash

    def __setattr__(self, name, value):
        """ An AttributeError: a key can't be changed. """
        raise AttributeError("a gr.tag_key can't be changed")

    def __delattr__(self, name):
        """ An AttributeError: a key can't be changed. """
        raise AttributeError("a gr.tag_key can't be changed")

    def __reduce__(self):
        """ For pickle and copy: the key is made anew from its name and type. """
        return (tag_key, (self._name, self._type))


class time_tag(_typing.NamedTuple):
    """
    A time as the tags 'rx_time' and 'tx_time' carry it: a whole number of
    seconds and the fraction of a second after it. The PMT is a tuple of a
    uint64 and a real, which is what gr-uhd, gr-soapy and the file meta
    blocks write and read.

        >>> t = gr.time_tag(1700000000, 0.25)
        >>> t.full_secs, t.frac_secs
        (1700000000, 0.25)
        >>> float(t)
        1700000000.25
        >>> t.after(1.5)
        time_tag(full_secs=1700000001, frac_secs=0.75)
        >>> gr.time_tag.from_float(2.5)
        time_tag(full_secs=2, frac_secs=0.5)

    A float holds the seconds since 1970 to about a quarter of a microsecond
    only; after() keeps the fraction to itself.

    It is the type of gr.tag_keys.RX_TIME and TX_TIME. Where a key of this
    type is written, a tuple (full_secs, frac_secs) will also do.
    """

    full_secs: int
    frac_secs: float = 0.0

    def __float__(self):
        """ The seconds as one float, which holds them less exactly. """
        return self.full_secs + self.frac_secs

    def after(self, seconds):
        """ The time this many seconds later, with a fraction from 0 to 1 """
        whole = int(seconds // 1)
        frac = self.frac_secs + (seconds - whole)
        carry = int(frac // 1)
        return time_tag(self.full_secs + whole + carry, frac - carry)

    @classmethod
    def from_float(cls, seconds):
        """ The time that is this many seconds, a float """
        whole = int(seconds // 1)
        return cls(whole, seconds - whole)


def _encode_time(value):
    if not isinstance(value, tuple) or len(value) != 2:
        raise _tag_types.Mismatch
    full, frac = value
    if isinstance(full, bool) or isinstance(frac, bool) or not (
            isinstance(full, _tag_types._INTS) and isinstance(frac, _tag_types._REALS)):
        raise _tag_types.Mismatch
    if not 0 <= full <= _UINT64_MAX:
        raise _tag_types.Mismatch
    return _pmt.make_tuple(_pmt.from_uint64(int(full)), _pmt.from_double(float(frac)))


def _decode_time(p):
    if not _pmt.is_tuple(p) or _pmt.length(p) != 2:
        raise _tag_types.Mismatch
    full = _pmt.tuple_ref(p, 0)
    frac = _pmt.tuple_ref(p, 1)
    if _pmt.is_uint64(full):
        full = _pmt.to_uint64(full)
    elif _pmt.is_integer(full) and _pmt.to_long(full) >= 0:
        # not what is written, but what pmt::to_uint64() of the readers takes
        full = _pmt.to_long(full)
    else:
        raise _tag_types.Mismatch
    if not _pmt.is_real(frac):
        raise _tag_types.Mismatch
    return time_tag(full, _pmt.to_double(frac))


_tag_types.register(time_tag, 'gr.time_tag', _encode_time, _decode_time)


# ---------------------------------------------------------------------------
# The keys that the blocks of GNU Radio use
#
# Only those that all the blocks which write and read them agree about.
# ---------------------------------------------------------------------------

#: When the tagged item was received: gr-uhd and gr-soapy sources, file meta
#: source; read by the file sinks and by the tags to PDU block.
RX_TIME = tag_key('rx_time', time_tag)
#: The sample rate from the tagged item on, in Hz: gr-uhd and gr-soapy
#: sources, file meta source; read by the throttle and the file meta sink.
RX_RATE = tag_key('rx_rate', float)
#: The centre frequency from the tagged item on, in Hz: gr-uhd and gr-soapy
#: sources.
RX_FREQ = tag_key('rx_freq', float)
#: The tagged item is the last of a burst that was received: RFNoC rx streamer.
RX_EOB = tag_key('rx_eob', bool)

#: When to send the tagged item: read by the gr-uhd sink, written by the PDU
#: to stream block.
TX_TIME = tag_key('tx_time', time_tag)
#: The tagged item is the first of a burst to send, if the value is True.
TX_SOB = tag_key('tx_sob', bool)
#: The tagged item is the last of a burst to send, if the value is True.
TX_EOB = tag_key('tx_eob', bool)
#: Tune the gr-uhd sink to this frequency, in Hz, from the tagged item on.
TX_FREQ = tag_key('tx_freq', float)

#: The number of items of the packet that the tagged item is the first of.
#: 'packet_len' is what the blocks for tagged streams use if they are told
#: nothing else: the key of the length tag is a parameter of each block. For
#: another one, make a key: gr.tag_key('frame_len', int).
PACKET_LEN = tag_key('packet_len', int)

#: The squelch blocks of gr-analog mark the first and the last item they let
#: through. The value is the null PMT.
SQUELCH_SOB = tag_key('squelch_sob', None)
SQUELCH_EOB = tag_key('squelch_eob', None)

#: What the correlation estimator of gr-digital found at the tagged item; the
#: clock recovery blocks read 'time_est', the Costas loop 'phase_est'.
TIME_EST = tag_key('time_est', float)
PHASE_EST = tag_key('phase_est', float)
AMP_EST = tag_key('amp_est', float)
CORR_EST = tag_key('corr_est', float)
CORR_START = tag_key('corr_start', float)

__all__ = ['tag_key', 'time_tag'] + sorted(
    _name for _name, _key in list(globals().items()) if isinstance(_key, tag_key))
