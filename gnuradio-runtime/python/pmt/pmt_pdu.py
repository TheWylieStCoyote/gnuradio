#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Helpers for PDUs.

A PDU is the usual form of a message that carries data: a pair of a dict PMT
with the metadata and a uniform vector PMT with the data, see ``pmt.is_pdu()``.
The functions here make, take apart and modify PDUs with Python dicts and
numpy arrays, instead of with ``pmt.cons()``, ``pmt.car()`` and ``pmt.cdr()``:

    >>> pdu = pmt.make_pdu({'freq': 915e6}, numpy.arange(4, dtype=numpy.uint8))
    >>> meta, data = pmt.split_pdu(pdu)
    >>> meta
    {'freq': 915000000.0}
    >>> data
    array([0, 1, 2, 3], dtype=uint8)
    >>> pmt.pdu_with_meta(pdu, seq=1).pdu_meta
    ((seq . 1) (freq . 9.15e+08))

A PDU is not changed by any of these: a message may be in use by other blocks,
so the functions that modify return a new PDU. The parts that stay the same
are shared with the original, not copied.
"""

import collections.abc

import numpy

from . import pmt_python as pmt
from .pmt_extensions import from_numpy, to_numpy
from .pmt_to_python import python_to_pmt, pmt_to_python

pmt_base = pmt.pmt_base
PMT_NIL = pmt.get_PMT_NIL()


def _describe(value):
    if isinstance(value, pmt_base):
        return "PMT %s" % value.type_name()
    return type(value).__name__


def _meta_to_pmt(meta):
    if meta is None:
        return PMT_NIL
    if isinstance(meta, pmt_base):
        if not pmt.is_dict(meta):
            raise TypeError("the metadata of a PDU is a dict, not a %s" % _describe(meta))
        return meta
    if not isinstance(meta, collections.abc.Mapping):
        raise TypeError("the metadata of a PDU is a dict, not %s" % _describe(meta))
    result = pmt.make_dict()
    for key, value in meta.items():
        result = pmt.dict_add(result, python_to_pmt(key), python_to_pmt(value))
    return result


def _data_to_pmt(data, dtype):
    if isinstance(data, pmt_base):
        if not pmt.is_uniform_vector(data):
            raise TypeError("the data of a PDU is a uniform vector, not a %s" % _describe(data))
        if dtype is None or numpy.dtype(dtype) == data.dtype:
            return data
        data = data.view()
    elif isinstance(data, (bytes, bytearray)):
        data = numpy.frombuffer(data, dtype=numpy.uint8)
    elif isinstance(data, memoryview):
        data = numpy.asarray(data)
    elif not isinstance(data, numpy.ndarray):
        if dtype is None:
            # numpy would pick one, but which depends on values and platform
            raise TypeError("the data of a PDU is a numpy array, a uniform vector PMT or "
                            "bytes; to make it from %s, give the dtype" % _describe(data))
        if isinstance(data, (str, collections.abc.Mapping)) or \
                not isinstance(data, collections.abc.Iterable):
            raise TypeError("the data of a PDU can't be made from %s" % _describe(data))
        data = list(data)
    array = numpy.asarray(data, dtype=dtype)
    if array.ndim != 1:
        raise ValueError("the data of a PDU has one dimension, not %d" % array.ndim)
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder('='))
    return from_numpy(array)


def _check_pdu(pdu, what="a PDU"):
    if not isinstance(pdu, pmt_base):
        raise TypeError("%s is needed, not %s" % (what, _describe(pdu)))
    if not pmt.is_pdu(pdu):
        raise TypeError("%s is needed (a pair of a dict and a uniform vector), not a %s" %
                        (what, _describe(pdu)))
    return pdu


def make_pdu(meta=None, data=b'', dtype=None):
    """
    A PDU: the pair of a dict PMT with the metadata and a uniform vector PMT
    with the data.

    meta is a dict (or other mapping), whose keys and values are converted
    with ``pmt.to_pmt()``, a dict PMT, or None for no metadata.

    data is a numpy array of one dimension, whose dtype selects the type of
    the uniform vector (uint8 -> u8vector, complex64 -> c32vector, ...), a
    uniform vector PMT, or bytes, which make a u8vector. Given a dtype, data
    is converted to it and may also be a list or other iterable of numbers.

    Raises a TypeError if meta or data is something else, or if there is no
    uniform vector type for the dtype, and a ValueError for an array that does
    not have exactly one dimension. PMTs given as meta or data are used as
    they are, not copied.

        >>> pmt.make_pdu({'seq': 1}, b'ab')
        (((seq . 1)) . #[97 98])
        >>> pmt.make_pdu(data=numpy.array([0.5, 1.5], dtype=numpy.float32))
        (() . #[0.500000 1.500000])
        >>> pmt.make_pdu({'seq': 1}, [1, 2, 3], dtype=numpy.int16).pdu_data.type_name()
        's16vector'
    """
    return pmt.cons(_meta_to_pmt(meta), _data_to_pmt(data, dtype))


def split_pdu(pdu, copy=True):
    """
    The metadata and the data of a PDU, as a Python dict and a numpy array:

        >>> pdu = pmt.make_pdu({'seq': 1}, b'ab')
        >>> meta, data = pmt.split_pdu(pdu)
        >>> meta
        {'seq': 1}
        >>> data
        array([97, 98], dtype=uint8)

    The dict is what ``pmt.to_python()`` makes of the metadata, an empty dict
    if there is none. The array is a copy of the data; with copy=False it is
    a read-only view sharing the memory of the PDU instead, see ``p.view()``.

    Raises a TypeError for anything that is not a PDU.
    """
    _check_pdu(pdu)
    meta = pmt.car(pdu)
    data = pmt.cdr(pdu)
    return ({} if pmt.is_null(meta) else pmt_to_python(meta),
            to_numpy(data) if copy else data.view())


def pdu_with_meta(pdu, meta=None, **items):
    """
    A PDU like the given one, with items added to its metadata, or replaced
    in it. The items are given as a dict, as keyword arguments, or both:

        >>> pdu = pmt.make_pdu({'seq': 1}, b'ab')
        >>> pmt.pdu_with_meta(pdu, {'seq': 7}, rx_time=1.5)
        (((rx_time . 1.5) (seq . 7)) . #[97 98])
        >>> pdu
        (((seq . 1)) . #[97 98])

    The data is shared with the given PDU, which is left as it is.
    """
    _check_pdu(pdu)
    result = pmt.car(pdu)
    if meta is not None:
        if isinstance(meta, pmt_base) and pmt.is_dict(meta):
            result = pmt.dict_update(result, meta)
        elif isinstance(meta, collections.abc.Mapping):
            for key, value in meta.items():
                result = pmt.dict_add(result, python_to_pmt(key), python_to_pmt(value))
        else:
            raise TypeError("the metadata of a PDU is a dict, not %s" % _describe(meta))
    for key, value in items.items():
        result = pmt.dict_add(result, pmt.intern(key), python_to_pmt(value))
    return pmt.cons(result, pmt.cdr(pdu))


def pdu_without_meta(pdu, *keys):
    """
    A PDU like the given one, without the items of the given keys in its
    metadata. Keys the metadata does not have are ignored.

        >>> pdu = pmt.make_pdu({'seq': 1, 'crc_ok': True}, b'ab')
        >>> pmt.pdu_without_meta(pdu, 'crc_ok', 'no_such_key')
        (((seq . 1)) . #[97 98])

    The data is shared with the given PDU, which is left as it is.
    """
    _check_pdu(pdu)
    result = pmt.car(pdu)
    for key in keys:
        result = pmt.dict_delete(result, python_to_pmt(key))
    return pmt.cons(result, pmt.cdr(pdu))


def pdu_with_data(pdu, data, dtype=None):
    """
    A PDU with the metadata of the given one and other data; data and dtype
    are as for ``pmt.make_pdu()``.

        >>> pdu = pmt.make_pdu({'seq': 1}, b'ab')
        >>> pmt.pdu_with_data(pdu, b'xyz')
        (((seq . 1)) . #[120 121 122])

    The metadata is shared with the given PDU, which is left as it is.
    """
    _check_pdu(pdu)
    return pmt.cons(pmt.car(pdu), _data_to_pmt(data, dtype))


# p.pdu_meta and p.pdu_data are properties, as p.dtype is. For a PMT that is
# not a PDU they raise an AttributeError, so that hasattr() tells.
def _pdu_meta(self):
    """
    The metadata of a PDU: a dict PMT. Other PMTs have no pdu_meta: reading
    it raises an AttributeError, so ``hasattr(p, 'pdu_meta')`` tells.

        >>> pmt.make_pdu({'seq': 1}, b'ab').pdu_meta
        ((seq . 1))
        >>> hasattr(pmt.from_long(7), 'pdu_meta')
        False
    """
    if not pmt.is_pdu(self):
        raise AttributeError("PMT %s is not a PDU, it has no pdu_meta" % self.type_name())
    return pmt.car(self)


def _pdu_data(self):
    """
    The data of a PDU: a uniform vector PMT. Other PMTs have no pdu_data:
    reading it raises an AttributeError, so ``hasattr(p, 'pdu_data')`` tells.

        >>> pmt.make_pdu({'seq': 1}, b'ab').pdu_data
        #[97 98]
        >>> pmt.make_pdu({'seq': 1}, b'ab').pdu_data.view()
        array([97, 98], dtype=uint8)
    """
    if not pmt.is_pdu(self):
        raise AttributeError("PMT %s is not a PDU, it has no pdu_data" % self.type_name())
    return pmt.cdr(self)


pmt_base.pdu_meta = property(_pdu_meta)
pmt_base.pdu_data = property(_pdu_data)
