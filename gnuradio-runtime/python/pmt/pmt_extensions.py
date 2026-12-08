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


def _method(func):
    """ Attach func as a public method of pmt_base (_name becomes name) """
    name = func.__name__
    if not name.startswith('__'):
        name = name.lstrip('_')
    return _attach(func, name)


def _private_method(func):
    """ Attach func as a method of pmt_base, keeping its name """
    return _attach(func, func.__name__)


def _attach(func, name):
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


# ---------------------------------------------------------------------------
# Container protocols
#
# Dict PMTs behave as read-only mappings, vector, tuple and uniform vector
# PMTs as sequences. PMT dicts and tuples are immutable, so only vectors and
# uniform vectors support item assignment.
#
# Note that p[key] is not implemented through a __getitem__ method, see
# bindings/pmt_protocols_python.cc for the reason; there is no __eq__ and
# bool(p) stays True for every PMT, also for empty containers.
# ---------------------------------------------------------------------------

# (type name, type check, element getter, element setter, all elements)
_uvector_types = tuple(
    (tag + 'vector',
     getattr(pmt, 'is_%svector' % tag),
     getattr(pmt, '%svector_ref' % tag),
     getattr(pmt, '%svector_set' % tag),
     getattr(pmt, '%svector_elements' % tag))
    for tag in ('u8', 's8', 'u16', 's16', 'u32', 's32', 'u64', 's64',
                'f32', 'f64', 'c32', 'c64'))

# (type name, type check); the first match names the type
_type_names = (
    ('null', pmt.is_null),
    ('bool', pmt.is_bool),
    ('symbol', pmt.is_symbol),
    ('integer', pmt.is_integer),
    ('uint64', pmt.is_uint64),
    ('real', pmt.is_real),
    ('complex', pmt.is_complex),
    ('dict', pmt.is_dict),
    ('pair', pmt.is_pair),
    ('tuple', pmt.is_tuple),
    ('vector', pmt.is_vector),
) + tuple((name, check) for name, check, _, _, _ in _uvector_types) + (
    ('any', pmt.is_any),
    ('eof', pmt.is_eof_object),
)


def _type_name(p):
    for name, check in _type_names:
        if check(p):
            return name
    return 'unknown'


def _uvector_type(p):
    for entry in _uvector_types:
        if entry[1](p):
            return entry
    raise TypeError("unsupported uniform vector type")


def _is_mapping(p):
    # the null PMT is the empty dict
    return pmt.is_dict(p)


def _is_sequence(p):
    return pmt.is_vector(p) or pmt.is_tuple(p) or pmt.is_uniform_vector(p)


def _key_to_pmt(key):
    """ Convert a dict key to a PMT; None if it can't be one """
    from .pmt_to_python import python_to_pmt
    try:
        return python_to_pmt(key)
    except (ValueError, TypeError):
        return None


def _dict_pairs(d):
    """ The (key, value) PMT pairs of a dict PMT, as a list """
    pairs = []
    while pmt.is_pair(d):
        pair = pmt.car(d)
        pairs.append((pmt.car(pair), pmt.cdr(pair)))
        d = pmt.cdr(d)
    return pairs


def _sequence_index(p, index):
    if isinstance(index, slice):
        raise TypeError("PMT %s does not support slicing" % _type_name(p))
    try:
        i = index.__index__()
    except AttributeError:
        raise TypeError("PMT %s indices must be integers, not %s" %
                        (_type_name(p), type(index).__name__)) from None
    n = pmt.length(p)
    if i < 0:
        i += n
    if not 0 <= i < n:
        raise IndexError("PMT %s index out of range" % _type_name(p))
    return i


# Marker for "key not found"; a fresh pair is identical to no other PMT
_missing = pmt.cons(pmt.get_PMT_NIL(), pmt.get_PMT_NIL())


@_method
def __len__(self):
    if pmt.is_null(self):
        return 0
    if _is_mapping(self) or _is_sequence(self):
        return pmt.length(self)
    raise TypeError("PMT %s has no len()" % _type_name(self))


@_method
def __bool__(self):
    # Unchanged behaviour: all PMTs are truthy, whatever their value or
    # length. Use len(), pmt.is_true(), pmt.is_null() or to_python().
    return True


@_private_method
def _getitem(self, key):
    """ Implements p[key] """
    if _is_mapping(self):
        k = _key_to_pmt(key)
        value = _missing if k is None else pmt.dict_ref(self, k, _missing)
        if value is _missing:
            raise KeyError(key)
        return value
    if pmt.is_vector(self):
        return pmt.vector_ref(self, _sequence_index(self, key))
    if pmt.is_tuple(self):
        return pmt.tuple_ref(self, _sequence_index(self, key))
    if pmt.is_uniform_vector(self):
        return _uvector_type(self)[2](self, _sequence_index(self, key))
    raise TypeError("PMT %s is not subscriptable" % _type_name(self))


@_private_method
def _setitem(self, key, value):
    """ Implements p[key] = value """
    from .pmt_to_python import python_to_pmt
    if pmt.is_vector(self):
        pmt.vector_set(self, _sequence_index(self, key), python_to_pmt(value))
    elif pmt.is_uniform_vector(self):
        _uvector_type(self)[3](self, _sequence_index(self, key), value)
    elif _is_mapping(self):
        raise TypeError("PMT dicts are immutable; pmt.dict_add(d, key, value) "
                        "returns a new dict with the item added")
    else:
        raise TypeError("PMT %s does not support item assignment" % _type_name(self))


@_private_method
def _delitem(self, key):
    """ Implements del p[key] """
    if _is_mapping(self):
        raise TypeError("PMT dicts are immutable; pmt.dict_delete(d, key) "
                        "returns a new dict without the item")
    raise TypeError("PMT %s does not support item deletion" % _type_name(self))


@_method
def __iter__(self):
    if _is_mapping(self):
        return iter([k for k, _ in _dict_pairs(self)])
    if pmt.is_vector(self):
        return iter([pmt.vector_ref(self, i) for i in range(pmt.length(self))])
    if pmt.is_tuple(self):
        return iter([pmt.tuple_ref(self, i) for i in range(pmt.length(self))])
    if pmt.is_uniform_vector(self):
        return iter(_uvector_type(self)[4](self))
    raise TypeError("PMT %s is not iterable" % _type_name(self))


@_method
def __contains__(self, item):
    if _is_mapping(self):
        k = _key_to_pmt(item)
        return k is not None and pmt.dict_has_key(self, k)
    if pmt.is_vector(self) or pmt.is_tuple(self):
        k = _key_to_pmt(item)
        return k is not None and any(pmt.equal(k, e) for e in self)
    if pmt.is_uniform_vector(self):
        if isinstance(item, pmt_base):
            return False
        return item in _uvector_type(self)[4](self)
    raise TypeError("PMT %s is not a container" % _type_name(self))


def _require_mapping(p, what):
    if not _is_mapping(p):
        raise TypeError("PMT %s is not a dict, it has no %s()" % (_type_name(p), what))


@_method
def _keys(self):
    """ The keys of a dict PMT, as a list of PMTs """
    _require_mapping(self, 'keys')
    return [k for k, _ in _dict_pairs(self)]


@_method
def _values(self):
    """ The values of a dict PMT, as a list of PMTs """
    _require_mapping(self, 'values')
    return [v for _, v in _dict_pairs(self)]


@_method
def _items(self):
    """ The items of a dict PMT, as a list of (key, value) tuples of PMTs """
    _require_mapping(self, 'items')
    return _dict_pairs(self)


@_method
def _get(self, key, default=None):
    """
    The value for key in a dict PMT, or default if the key is not present.
    The key may be a PMT or a Python value (e.g. a str for a symbol).
    """
    _require_mapping(self, 'get')
    k = _key_to_pmt(key)
    value = _missing if k is None else pmt.dict_ref(self, k, _missing)
    return default if value is _missing else value
