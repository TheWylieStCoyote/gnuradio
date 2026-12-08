#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Pythonic methods for PMT objects.

All PMTs are instances of the one wrapped C++ class, ``pmt.pmt_base``. This
module adds methods to that class. Everything here is additive: the
functional API (``pmt.to_long(p)``, ``pmt.dict_ref(d, k, default)``, ...) is
untouched, and identity comparison, hashing, truthiness and ``repr()`` of PMT
objects keep working as they always did.
"""

from . import pmt_python as pmt
from .pmt_to_python import pmt_to_python

pmt_base = pmt.pmt_base


def _method(func, name=None):
    """ Attach func as a method of pmt_base """
    name = name or func.__name__.lstrip('_')
    func.__name__ = name
    func.__qualname__ = 'pmt_base.' + name
    setattr(pmt_base, name, func)
    return func


@_method
def _to_python(self):
    """
    Convert this PMT, including everything nested in it, to plain Python
    objects (dict, list, tuple, str, int, float, complex, bool, None), with
    uniform vectors becoming numpy arrays. Same as ``pmt.to_python(p)``.
    """
    return pmt_to_python(self)
