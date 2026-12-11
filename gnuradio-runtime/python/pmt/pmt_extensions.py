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

    >>> p = pmt.to_pmt({'freq': 915e6, 'gains': [10, 2.5]})
    >>> p.type_name()
    'dict'
    >>> len(p), 'freq' in p
    (2, True)
    >>> p['gains'][1]
    2.5
    >>> float(p['freq'])
    915000000.0
    >>> p['gains'].to_python()
    [10, 2.5]
    >>> pmt.from_bytes(p.to_bytes())['gains']
    #(10 2.5)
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

        >>> pmt.to_pmt({'gains': [10, 2.5]}).to_python()
        {'gains': [10, 2.5]}
        >>> pmt.intern("rx").to_python()
        'rx'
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
    ('eof', pmt.is_eof_object),
    ('dict', pmt.is_dict),
    ('pair', pmt.is_pair),
    ('tuple', pmt.is_tuple),
    ('vector', pmt.is_vector),
) + tuple((name, check) for name, check, _, _, _ in _uvector_types) + (
    ('any', pmt.is_any),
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


def _slice_indices(p, index):
    """ The indices of the elements of a sequence PMT that a slice selects """
    return range(*index.indices(pmt.length(p)))


def _sequence_index(p, index):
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
    """
    The number of items of a dict PMT, or of elements of a vector, tuple or
    uniform vector PMT. The null PMT, being the empty dict, has length 0.
    Raises a TypeError for other PMTs, also for pairs and lists (use
    ``pmt.length()`` for those).

        >>> len(pmt.to_pmt({'a': 1, 'b': 2}))
        2
        >>> len(pmt.init_u8vector(3, [1, 2, 3]))
        3
    """
    if pmt.is_null(self):
        return 0
    if _is_mapping(self) or _is_sequence(self):
        return pmt.length(self)
    raise TypeError("PMT %s has no len()" % _type_name(self))


@_method
def __bool__(self):
    """
    Always True, as it was before PMTs had a length: an empty vector, the
    null PMT and ``pmt.PMT_F`` are all true. Use ``len(p)``,
    ``pmt.is_null(p)``, ``pmt.is_true(p)`` or ``p.to_python()``.

        >>> bool(pmt.PMT_F), pmt.is_true(pmt.PMT_F)
        (True, False)
    """
    # Unchanged behaviour: all PMTs are truthy, whatever their value or
    # length. Use len(), pmt.is_true(), pmt.is_null() or to_python().
    return True


@_private_method
def _getitem(self, key):
    """
    Implements ``p[key]``: the value for a key of a dict PMT, or the element
    at an index of a vector, tuple or uniform vector PMT.

    A key may be a PMT or a Python value (a str for a symbol), a missing one
    raises a KeyError. An index may be negative, one out of range raises an
    IndexError. Elements of vectors and tuples are PMTs, elements of uniform
    vectors are Python numbers.

    A slice gives a new PMT of the same type with the selected elements: a
    vector of a vector, a tuple of a tuple, and a uniform vector of the same
    kind of a uniform vector. The elements of a uniform vector are copied,
    those of a vector or tuple are the same PMTs as in the original. For a
    numpy array that shares the memory of a uniform vector instead, slice
    ``p.view()``.

        >>> d = pmt.to_pmt({'freq': 915e6})
        >>> d['freq']
        9.15e+08
        >>> d[pmt.intern('freq')]
        9.15e+08
        >>> pmt.to_pmt((1, 2, 3))[-1]
        3
        >>> pmt.init_f32vector(2, [0.5, 1.5])[1]
        1.5
        >>> pmt.to_pmt((1, 2, 3))[1:]
        {2 3}
        >>> pmt.to_pmt([1, 2, 3, 4])[::-1]
        #(4 3 2 1)
        >>> pmt.init_u8vector(5, [1, 2, 3, 4, 5])[:2].to_repr()
        'pmt.init_u8vector(2, [1, 2])'
    """
    if _is_mapping(self):
        k = _key_to_pmt(key)
        value = _missing if k is None else pmt.dict_ref(self, k, _missing)
        if value is _missing:
            raise KeyError(key)
        return value
    if isinstance(key, slice):
        return _getslice(self, key)
    if pmt.is_vector(self):
        return pmt.vector_ref(self, _sequence_index(self, key))
    if pmt.is_tuple(self):
        return pmt.tuple_ref(self, _sequence_index(self, key))
    if pmt.is_uniform_vector(self):
        return _uvector_type(self)[2](self, _sequence_index(self, key))
    raise TypeError("PMT %s is not subscriptable" % _type_name(self))


def _getslice(p, index):
    if pmt.is_vector(p):
        indices = _slice_indices(p, index)
        result = pmt.make_vector(len(indices), pmt.get_PMT_NIL())
        for k, i in enumerate(indices):
            pmt.vector_set(result, k, pmt.vector_ref(p, i))
        return result
    if pmt.is_tuple(p):
        from .pmt_to_python import tuple_from_pmts
        return tuple_from_pmts([pmt.tuple_ref(p, i) for i in _slice_indices(p, index)])
    if pmt.is_uniform_vector(p):
        return from_numpy(pmt._uvector_view(p)[index])
    raise TypeError("PMT %s is not subscriptable" % _type_name(p))


def _setslice(p, index, values):
    """
    Set the elements of a vector or uniform vector PMT that a slice selects.
    Either all of them are set or, if there is an error, none.
    """
    from .pmt_to_python import python_to_pmt
    name = _type_name(p)
    indices = _slice_indices(p, index)
    try:
        values = list(values)
    except TypeError:
        raise TypeError("a slice of a PMT %s is assigned from an iterable, not from %s" %
                        (name, type(values).__name__)) from None
    if len(values) != len(indices):
        raise ValueError("PMT %s has a fixed length: a slice of %d elements can't be "
                         "assigned %d" % (name, len(indices), len(values)))
    if pmt.is_vector(p):
        values = [python_to_pmt(value) for value in values]
        for i, value in zip(indices, values):
            pmt.vector_set(p, i, value)
        return
    _, _, ref, set_, _ = _uvector_type(p)
    old = [ref(p, i) for i in indices]
    try:
        for i, value in zip(indices, values):
            set_(p, i, value)
    except BaseException:
        for i, value in zip(indices, old):
            set_(p, i, value)
        raise


@_private_method
def _setitem(self, key, value):
    """
    Implements ``p[index] = value`` for vector and uniform vector PMTs,
    which are changed in place. The value for a vector may be a PMT or a
    Python object, which is converted with ``pmt.to_pmt()``.

    A slice is assigned from an iterable of as many values as it selects
    elements; vectors have a fixed length, so that any other number raises a
    ValueError.

    Dict and tuple PMTs are immutable and raise a TypeError;
    ``pmt.dict_add(d, key, value)`` returns a new dict.

        >>> v = pmt.to_pmt([1, 2, 3])
        >>> v[0] = 'a'
        >>> v
        #(a 2 3)
        >>> u = pmt.init_u8vector(3, [1, 2, 3])
        >>> u[-1] = 9
        >>> u
        #[1 2 9]
        >>> u[:2] = [7, 8]
        >>> u
        #[7 8 9]
        >>> v[1:] = ['b', 2.5]
        >>> v
        #(a b 2.5)
        >>> v[:] = [0]
        Traceback (most recent call last):
            ...
        ValueError: PMT vector has a fixed length: a slice of 3 elements can't be assigned 1
    """
    from .pmt_to_python import python_to_pmt
    if isinstance(key, slice) and (pmt.is_vector(self) or pmt.is_uniform_vector(self)):
        _setslice(self, key, value)
    elif pmt.is_vector(self):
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
    """
    Implements ``del p[key]``, which raises a TypeError for every PMT: dicts
    are immutable (``pmt.dict_delete(d, key)`` returns a new dict), and
    vectors have a fixed length.
    """
    if _is_mapping(self):
        raise TypeError("PMT dicts are immutable; pmt.dict_delete(d, key) "
                        "returns a new dict without the item")
    raise TypeError("PMT %s does not support item deletion" % _type_name(self))


@_method
def __iter__(self):
    """
    Iterate over the keys of a dict PMT, or over the elements of a vector,
    tuple or uniform vector PMT. Keys and the elements of vectors and tuples
    are PMTs, elements of uniform vectors are Python numbers. Raises a
    TypeError for other PMTs, also for pairs and lists.

        >>> [key for key in pmt.to_pmt({'freq': 915e6})]
        [freq]
        >>> list(pmt.init_u8vector(3, [1, 2, 3]))
        [1, 2, 3]
        >>> [pmt.to_python(e) for e in pmt.to_pmt((1, 'a'))]
        [1, 'a']
    """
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
    """
    Implements ``item in p``: whether a dict PMT has the key, or a vector,
    tuple or uniform vector PMT has an element equal to item. The item may
    be a PMT or a Python value; PMTs are compared with ``pmt.equal()``.

        >>> 'freq' in pmt.to_pmt({'freq': 915e6})
        True
        >>> pmt.intern('gain') in pmt.to_pmt({'freq': 915e6})
        False
        >>> 'a' in pmt.to_pmt([1, 'a'])
        True
        >>> 3 in pmt.init_u8vector(3, [1, 2, 3])
        True
    """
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
    """
    The keys of a dict PMT, as a list of PMTs. Raises a TypeError for a PMT
    that is not a dict.

        >>> pmt.to_pmt({'freq': 915e6}).keys()
        [freq]
    """
    _require_mapping(self, 'keys')
    return [k for k, _ in _dict_pairs(self)]


@_method
def _values(self):
    """
    The values of a dict PMT, as a list of PMTs. Raises a TypeError for a
    PMT that is not a dict.

        >>> pmt.to_pmt({'freq': 915e6}).values()
        [9.15e+08]
    """
    _require_mapping(self, 'values')
    return [v for _, v in _dict_pairs(self)]


@_method
def _items(self):
    """
    The items of a dict PMT, as a list of (key, value) tuples of PMTs.
    Raises a TypeError for a PMT that is not a dict.

        >>> for key, value in pmt.to_pmt({'freq': 915e6}).items():
        ...     print(key, float(value))
        freq 915000000.0
    """
    _require_mapping(self, 'items')
    return _dict_pairs(self)


@_method
def _get(self, key, default=None):
    """
    The value for key in a dict PMT, or default if the key is not present.
    The key may be a PMT or a Python value (e.g. a str for a symbol).
    The value is returned as a PMT, the default as it was given.

        >>> d = pmt.to_pmt({'freq': 915e6})
        >>> d.get('freq')
        9.15e+08
        >>> d.get('gain', 10)
        10
        >>> d.get('gain') is None
        True
    """
    _require_mapping(self, 'get')
    k = _key_to_pmt(key)
    value = _missing if k is None else pmt.dict_ref(self, k, _missing)
    return default if value is _missing else value


# ---------------------------------------------------------------------------
# Dict and list helpers
#
# Dict PMTs are immutable: set(), without() and merged() return a new dict
# and leave the one they are called on as it is. Lists are chains of pairs
# that end in the null PMT.
# ---------------------------------------------------------------------------

def _argument_to_pmt(value, what):
    """ A PMT for a key, value or item given to one of the helpers """
    if isinstance(value, pmt_base):
        return value
    if value is None:
        # as for the functions of the library, see pmt_functions.py
        raise TypeError("%s: None is not a PMT; use pmt.PMT_NIL for the null PMT" % what)
    from .pmt_to_python import python_to_pmt
    return python_to_pmt(value)


def _add_items(d, items, what):
    """ The dict PMT d with the items of a dict PMT or a Python mapping added """
    import collections.abc
    if isinstance(items, pmt_base):
        if not pmt.is_dict(items):
            raise TypeError("%s needs a dict, not a PMT %s" % (what, _type_name(items)))
        return pmt.dict_update(d, items)
    if not isinstance(items, collections.abc.Mapping):
        raise TypeError("%s needs a dict, not %s" % (what, type(items).__name__))
    from .pmt_to_python import python_to_pmt
    for key, value in items.items():
        d = pmt.dict_add(d, python_to_pmt(key), python_to_pmt(value))
    return d


def _add_keywords(d, items):
    from .pmt_to_python import python_to_pmt
    for key, value in items.items():
        d = pmt.dict_add(d, pmt.intern(key), python_to_pmt(value))
    return d


def make_dict(items=None, **more_items):
    """
    A dict PMT. Without arguments it is the empty dict, as it always was.
    The items can be given as a Python dict (or other mapping, or a dict
    PMT), as keyword arguments, whose names become symbols, or both. Keys
    and values are converted as ``pmt.to_pmt()`` does.

        >>> pmt.make_dict()
        ()
        >>> pmt.make_dict({'freq': 915e6})
        ((freq . 9.15e+08))
        >>> pmt.make_dict(freq=915e6, gains=[10, 2.5])
        ((gains . #(10 2.5)) (freq . 9.15e+08))
        >>> pmt.make_dict({1: 'one'}, name='rx')
        ((name . rx) (1 . one))

    Raises a TypeError if items is not a dict.
    """
    d = pmt.make_dict()
    if items is not None:
        d = _add_items(d, items, "make_dict()")
    return _add_keywords(d, more_items)


def make_list(*items):
    """
    A list PMT of the given items, which are converted as ``pmt.to_pmt()``
    does; the null PMT if there are none. In contrast to ``pmt.list1()`` to
    ``pmt.list6()``, it takes any number of items.

        >>> pmt.make_list(1, 'two', 3.0)
        (1 two 3)
        >>> pmt.make_list(*range(8))
        (0 1 2 3 4 5 6 7)
        >>> pmt.is_null(pmt.make_list())
        True

    A list is a chain of pairs, not a vector: ``pmt.to_pmt([1, 2])`` makes a
    vector. Read a list with ``p.to_list()``, ``pmt.nth()`` or ``p.car``
    and ``p.cdr``.
    """
    result = pmt.get_PMT_NIL()
    for item in reversed([_argument_to_pmt(item, "make_list()") for item in items]):
        result = pmt.cons(item, result)
    return result


@_method
def _set(self, key, value):
    """
    A dict PMT like this one, with the item added, or the value replaced if
    the key is there already. This dict is left as it is. Key and value
    may be PMTs or Python values. Same as ``pmt.dict_add(d, key, value)``.

        >>> d = pmt.make_dict(freq=915e6)
        >>> d.set('gain', 10)
        ((gain . 10) (freq . 9.15e+08))
        >>> d.set('freq', 433e6)
        ((freq . 4.33e+08))
        >>> d
        ((freq . 9.15e+08))

    Raises a TypeError for a PMT that is not a dict, and for None as key or
    value (use ``pmt.PMT_NIL``).
    """
    _require_mapping(self, 'set')
    return pmt.dict_add(self, _argument_to_pmt(key, "set()"), _argument_to_pmt(value, "set()"))


@_method
def _without(self, *keys):
    """
    A dict PMT like this one, without the items of the given keys. Keys the
    dict does not have are ignored. This dict is left as it is. Same as
    ``pmt.dict_delete(d, key)`` for every key.

        >>> d = pmt.make_dict(freq=915e6, gain=10, name='rx')
        >>> d.without('gain', 'name', 'no_such_key')
        ((freq . 9.15e+08))

    Raises a TypeError for a PMT that is not a dict.
    """
    _require_mapping(self, 'without')
    result = self
    for key in keys:
        result = pmt.dict_delete(result, _argument_to_pmt(key, "without()"))
    return result


@_method
def _merged(self, items=None, **more_items):
    """
    A dict PMT like this one, with items added, or replaced where the key
    is there already. The items are given as a dict PMT, a Python dict (or
    other mapping), keyword arguments, or both. This dict is left as it is.
    Like ``pmt.dict_update(d, other)``.

        >>> d = pmt.make_dict(freq=915e6, gain=10)
        >>> d.merged({'gain': 20}, name='rx')
        ((name . rx) (gain . 20) (freq . 9.15e+08))
        >>> d.merged(pmt.make_dict(rate=1e6))['rate']
        1e+06

    Raises a TypeError for a PMT that is not a dict, and if items is not one.
    """
    _require_mapping(self, 'merged')
    result = self
    if items is not None:
        result = _add_items(result, items, "merged()")
    return _add_keywords(result, more_items)


@_method
def _to_list(self):
    """
    The elements of a list, vector or tuple PMT, as a Python list of PMTs.

        >>> pmt.make_list(1, 'two', 3.0).to_list()
        [1, two, 3]
        >>> [e.to_python() for e in pmt.list2(pmt.intern('a'), pmt.from_long(1)).to_list()]
        ['a', 1]
        >>> pmt.PMT_NIL.to_list()
        []

    ``p.to_python()`` can't tell a list from pairs, and gives nested tuples
    like ``(1, ('two', (3.0, None)))`` for it. As a dict PMT is a list of
    its items, this gives the (key . value) pairs for one.

    Raises a TypeError for other PMTs, also for a chain of pairs that does
    not end in the null PMT, like ``pmt.cons(a, b)``.
    """
    if pmt.is_vector(self) or pmt.is_tuple(self):
        return list(self)
    elements = []
    p = self
    while pmt.is_pair(p):
        elements.append(pmt.car(p))
        p = pmt.cdr(p)
    if not pmt.is_null(p):
        raise TypeError("PMT %s is not a list" % _type_name(self))
    return elements


# p.car and p.cdr are properties, as p.dtype is: for a PMT that is not a pair
# they raise an AttributeError, so that hasattr() tells.
def _car(self):
    """
    The first element of a pair PMT; the first element of a list. Same as
    ``pmt.car(p)``, but other PMTs have no car: reading it raises an
    AttributeError.

        >>> p = pmt.cons(pmt.intern('a'), pmt.from_long(1))
        >>> p.car, p.cdr
        (a, 1)
        >>> pmt.make_list(1, 2, 3).car
        1
    """
    if not pmt.is_pair(self):
        raise AttributeError("PMT %s is not a pair, it has no car" % _type_name(self))
    return pmt.car(self)


def _cdr(self):
    """
    The second element of a pair PMT; the rest of a list. Same as
    ``pmt.cdr(p)``, but other PMTs have no cdr: reading it raises an
    AttributeError.

        >>> pmt.make_list(1, 2, 3).cdr
        (2 3)
        >>> hasattr(pmt.from_long(1), 'cdr')
        False
    """
    if not pmt.is_pair(self):
        raise AttributeError("PMT %s is not a pair, it has no cdr" % _type_name(self))
    return pmt.cdr(self)


pmt_base.car = property(_car)
pmt_base.cdr = property(_cdr)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

@_method
def _to_bytes(self):
    """
    Serialize this PMT to bytes, in the portable PMT wire format. Same as
    ``pmt.serialize_str(p)``; read back with ``pmt.from_bytes(data)``.

        >>> pmt.from_long(7).to_bytes()
        b'\\x03\\x00\\x00\\x00\\x07'
        >>> pmt.from_bytes(pmt.to_pmt({'a': [1, 2]}).to_bytes())
        ((a . #(1 2)))
    """
    return pmt.serialize_str(self)


# wire format tags, see pmt_serial_tags.h
_PST_TRUE = 0x00
_PST_FALSE = 0x01
_PST_SYMBOL = 0x02
_PST_INT32 = 0x03
_PST_DOUBLE = 0x04
_PST_COMPLEX = 0x05
_PST_NULL = 0x06
_PST_PAIR = 0x07
_PST_VECTOR = 0x08
_PST_DICT = 0x09
_PST_UNIFORM_VECTOR = 0x0a
_PST_UINT64 = 0x0b
_PST_TUPLE = 0x0c
_PST_INT64 = 0x0d

# payload sizes of the fixed-size types
_fixed_sizes = {
    _PST_TRUE: 0,
    _PST_FALSE: 0,
    _PST_NULL: 0,
    _PST_INT32: 4,
    _PST_DOUBLE: 8,
    _PST_COMPLEX: 16,
    _PST_UINT64: 8,
    _PST_INT64: 8,
}

# item sizes of the uniform vector types, indexed by their UVI_* tag
_uvector_itemsizes = (1, 1, 2, 2, 4, 4, 8, 8, 4, 8, 8, 16)

# longest symbol pmt::deserialize() reads
_MAX_SYMBOL_LENGTH = 1024

# Deepest nesting of containers accepted by from_bytes(). pmt::deserialize()
# recurses for every level, so this bounds its stack usage.
_MAX_DEPTH = 200


def _malformed(what, pos):
    return ValueError("malformed serialized PMT: %s at byte %d" % (what, pos))


def _scan(data, pos, depth):
    """
    Check the serialized PMT starting at data[pos], without building it.
    Returns the position of the first byte behind it.
    """
    size = len(data)

    def need(n, what):
        if size - pos < n:
            raise _malformed("truncated " + what, pos)

    def be(n):
        return int.from_bytes(data[pos:pos + n], 'big')

    if depth > _MAX_DEPTH:
        raise _malformed("nested deeper than %d levels" % _MAX_DEPTH, pos)

    need(1, "data")
    tag = data[pos]
    pos += 1

    if tag in _fixed_sizes:
        need(_fixed_sizes[tag], "number")
        return pos + _fixed_sizes[tag]

    if tag == _PST_SYMBOL:
        need(2, "symbol")
        length = be(2)
        pos += 2
        if length > _MAX_SYMBOL_LENGTH:
            raise _malformed("symbol longer than %d bytes" % _MAX_SYMBOL_LENGTH, pos)
        need(length, "symbol")
        return pos + length

    if tag in (_PST_PAIR, _PST_DICT):
        # a chain of cells, each holding a car; the tag behind the car says
        # how the chain goes on
        while True:
            pos = _scan(data, pos, depth + 1)
            need(1, "pair" if tag == _PST_PAIR else "dict")
            cdr_tag = data[pos]
            if cdr_tag == _PST_PAIR or (cdr_tag == _PST_DICT and tag == _PST_DICT):
                pos += 1
            elif cdr_tag == _PST_NULL:
                return pos + 1
            else:
                return _scan(data, pos, depth + 1)

    if tag in (_PST_VECTOR, _PST_TUPLE):
        what = "vector" if tag == _PST_VECTOR else "tuple"
        need(4, what)
        nitems = be(4)
        if tag == _PST_TUPLE and nitems == 0:
            # pmt::deserialize() can't read these
            raise _malformed("empty tuple", pos)
        pos += 4
        need(nitems, what)  # every item takes at least one byte
        for _ in range(nitems):
            pos = _scan(data, pos, depth + 1)
        return pos

    if tag == _PST_UNIFORM_VECTOR:
        need(6, "uniform vector")
        utag = data[pos]
        if utag >= len(_uvector_itemsizes):
            raise _malformed("unknown uniform vector type 0x%02x" % utag, pos)
        pos += 1
        nitems = be(4)
        npad = data[pos + 4]
        pos += 5
        need(npad + nitems * _uvector_itemsizes[utag], "uniform vector")
        return pos + npad + nitems * _uvector_itemsizes[utag]

    raise _malformed("unknown type tag 0x%02x" % tag, pos - 1)


def from_bytes(data):
    """
    Deserialize a PMT from bytes, as written by ``p.to_bytes()`` or
    ``pmt.serialize_str(p)``.

    In contrast to ``pmt.deserialize_str()``, the input is checked before
    anything is built from it: data that is empty, truncated or malformed,
    or that has extra bytes behind the PMT, raises a ValueError.

        >>> pmt.from_bytes(b'\\x03\\x00\\x00\\x00\\x07')
        7
        >>> pmt.from_bytes(b'\\x03\\x00')
        Traceback (most recent call last):
            ...
        ValueError: malformed serialized PMT: truncated number at byte 1
    """
    if isinstance(data, str):
        raise TypeError("a bytes-like object is required, not 'str'")
    data = bytes(data)
    if not data:
        raise ValueError("malformed serialized PMT: no data")
    end = _scan(data, 0, 0)
    if end != len(data):
        raise ValueError("malformed serialized PMT: %d extra bytes behind the PMT" %
                         (len(data) - end))
    try:
        return pmt.deserialize_str(data)
    except (RuntimeError, ValueError) as e:
        raise ValueError("malformed serialized PMT: %s" % e) from None


def _eof():
    return pmt.get_PMT_EOF()


@_method
def __reduce__(self):
    """
    Support for pickle and the copy module, which go through the wire format
    of ``p.to_bytes()``. The copy is a new PMT that is ``pmt.equal()`` to
    this one; ``copy.copy()`` copies nested PMTs too, as
    ``copy.deepcopy()`` does.

        >>> import pickle
        >>> p = pmt.to_pmt({'a': [1, 2]})
        >>> q = pickle.loads(pickle.dumps(p))
        >>> q is p, pmt.equal(q, p)
        (False, True)
    """
    # pickle, copy.copy() and copy.deepcopy() go through the wire format.
    # Note that this makes copy.copy() a deep copy.
    if pmt.is_eof_object(self):
        # the EOF object has no representation of its own in the wire format
        return (_eof, ())
    return (from_bytes, (pmt.serialize_str(self),))


# ---------------------------------------------------------------------------
# Numbers and arrays
#
# There is no __index__: pybind11 takes any object with an __index__ for an
# integer, without considering further overloads. pmt.mp(pmt.from_long(1)),
# for instance, would then no longer make a tuple of that PMT.
#
# There is no __array__ and no buffer interface either: numpy would use them
# when it finds PMTs inside of lists, so numpy.array([p, q]) would no longer
# be an array of two PMT objects. Use p.view() and p.to_numpy().
# ---------------------------------------------------------------------------

@_method
def __int__(self):
    """
    Implements ``int(p)`` for integer and uint64 PMTs. Raises a TypeError
    for other PMTs, also for real ones: use ``int(float(p))`` to truncate.

        >>> int(pmt.from_long(7))
        7
        >>> int(pmt.from_uint64(2**64 - 1))
        18446744073709551615
    """
    if pmt.is_integer(self):
        return pmt.to_long(self)
    if pmt.is_uint64(self):
        return pmt.to_uint64(self)
    # Not for real PMTs: bound C++ functions use __int__ to convert their
    # arguments, and would silently truncate them. Use int(float(p)).
    raise TypeError("can't convert PMT %s to int" % _type_name(self))


@_method
def __float__(self):
    """
    Implements ``float(p)`` for real, integer and uint64 PMTs. Raises a
    TypeError for other PMTs.

        >>> float(pmt.from_double(2.5)), float(pmt.from_long(7))
        (2.5, 7.0)
    """
    if pmt.is_integer(self):
        return float(pmt.to_long(self))
    if pmt.is_uint64(self):
        return float(pmt.to_uint64(self))
    if pmt.is_real(self):
        return pmt.to_double(self)
    raise TypeError("can't convert PMT %s to float" % _type_name(self))


@_method
def __complex__(self):
    """
    Implements ``complex(p)`` for complex, real, integer and uint64 PMTs.
    Raises a TypeError for other PMTs.

        >>> complex(pmt.from_complex(1, 2)), complex(pmt.from_long(7))
        ((1+2j), (7+0j))
    """
    if pmt.is_complex(self):
        return pmt.to_complex(self)
    if pmt.is_integer(self) or pmt.is_uint64(self) or pmt.is_real(self):
        return complex(float(self))
    raise TypeError("can't convert PMT %s to complex" % _type_name(self))


def _require_uniform_vector(p, what):
    if not isinstance(p, pmt_base):
        raise TypeError("%s() needs a uniform vector PMT, not %s" % (what, type(p).__name__))
    if not pmt.is_uniform_vector(p):
        raise TypeError("PMT %s is not a uniform vector, it has no %s()" % (_type_name(p), what))


@_method
def _view(self):
    """
    A read-only numpy array that shares the memory of this uniform vector
    PMT: nothing is copied, and changes made to the PMT show in the array.
    The array keeps the PMT alive.

    Use to_numpy() for an independent, writable array. Raises a TypeError
    for a PMT that is not a uniform vector.

        >>> p = pmt.init_u8vector(3, [1, 2, 3])
        >>> a = p.view()
        >>> a
        array([1, 2, 3], dtype=uint8)
        >>> p[0] = 9
        >>> a
        array([9, 2, 3], dtype=uint8)
        >>> a.flags.writeable
        False
    """
    _require_uniform_vector(self, 'view')
    return pmt._uvector_view(self)


def to_numpy(p):
    """
    The elements of a uniform vector PMT as a new numpy array of the
    matching dtype (u8vector -> uint8, c32vector -> complex64, ...).
    Available as ``pmt.to_numpy(p)`` and ``p.to_numpy()``. Raises a
    TypeError for anything that is not a uniform vector PMT.

        >>> pmt.to_numpy(pmt.init_f32vector(2, [0.5, 1.5]))
        array([0.5, 1.5], dtype=float32)
        >>> pmt.init_s16vector(2, [-1, 1]).to_numpy()
        array([-1,  1], dtype=int16)
    """
    _require_uniform_vector(p, 'to_numpy')
    return pmt._uvector_view(p).copy()


_method(to_numpy)


def from_numpy(array):
    """
    A uniform vector PMT holding a copy of the elements of a numpy array,
    of the type matching its dtype (uint8 -> u8vector, complex64 ->
    c32vector, ...). Arrays of more than one dimension are flattened.

    All twelve uniform vector types are supported. Arrays of other dtypes
    (bool, float16, ...) raise a TypeError; they are not converted silently.

        >>> p = pmt.from_numpy(numpy.array([1, 2, 3], dtype=numpy.uint8))
        >>> p
        #[1 2 3]
        >>> p.type_name()
        'u8vector'
        >>> pmt.from_numpy(numpy.array([1 + 2j], dtype=numpy.complex64)).type_name()
        'c32vector'
    """
    import numpy
    if not isinstance(array, numpy.ndarray):
        raise TypeError("from_numpy() needs a numpy array, not %s" % type(array).__name__)
    if not array.dtype.isnative:
        raise TypeError("no uniform vector type for numpy arrays of "
                        "non-native byte order (dtype %s)" % array.dtype)
    return pmt._uvector_from_array(numpy.ascontiguousarray(array).reshape(-1))


# p.dtype is a property, as it is for numpy arrays
def _dtype_property(self):
    """
    The numpy dtype of the elements of a uniform vector PMT. Other PMTs have
    no dtype: reading it raises an AttributeError, so ``hasattr(p, 'dtype')``
    tells the two apart.

        >>> pmt.init_c32vector(1, [1j]).dtype
        dtype('complex64')
        >>> hasattr(pmt.from_long(7), 'dtype')
        False
    """
    if not pmt.is_uniform_vector(self):
        # an AttributeError, so that hasattr(p, 'dtype') tells
        raise AttributeError("PMT %s has no dtype" % _type_name(self))
    return pmt._uvector_view(self).dtype


pmt_base.dtype = property(_dtype_property)


# ---------------------------------------------------------------------------
# The value of a PMT
# ---------------------------------------------------------------------------

def _value(self):
    """
    The contents of this PMT as Python objects; read-only. Same as
    ``p.to_python()``: the conversion is done, in full, on every access.

        >>> pmt.from_long(7).value
        7
        >>> pmt.to_pmt({'gains': [10, 2.5]}).value
        {'gains': [10, 2.5]}

    What is returned is a copy; changing it does not change the PMT.
    """
    return pmt_to_python(self)


pmt_base.value = property(_value)


# ---------------------------------------------------------------------------
# Introspection
#
# repr(p) and str(p) are what they always were, the output of
# pmt.write_string(p), in which pmt.from_long(7) and pmt.intern("7") look
# the same. type_name() and to_repr() tell them apart.
# ---------------------------------------------------------------------------

def _pmt_type_name(self):
    """
    The name of the type of this PMT: 'null', 'bool', 'symbol', 'integer',
    'uint64', 'real', 'complex', 'pair', 'dict', 'tuple', 'vector',
    'u8vector' ... 'c64vector', 'any' or 'eof'.

    The null PMT, which is also the empty dict and the empty list, is 'null'.

        >>> pmt.from_long(7).type_name(), pmt.intern("7").type_name()
        ('integer', 'symbol')
        >>> pmt.to_pmt({'a': 1}).type_name(), pmt.to_pmt({}).type_name()
        ('dict', 'null')
        >>> pmt.init_u8vector(1, [0]).type_name()
        'u8vector'
    """
    return _type_name(self)


_attach(_pmt_type_name, 'type_name')


def _symbol_repr(p):
    try:
        return 'pmt.intern(%r)' % pmt.symbol_to_string(p)
    except UnicodeDecodeError:
        return '<pmt symbol, not UTF-8>'


def _scalar_repr(p):
    """ The expression for a PMT that is not a container, or None """
    if pmt.is_null(p):
        return 'pmt.PMT_NIL'
    if pmt.is_eof_object(p):
        return 'pmt.PMT_EOF'
    if pmt.is_bool(p):
        return 'pmt.PMT_T' if pmt.is_true(p) else 'pmt.PMT_F'
    if pmt.is_symbol(p):
        return _symbol_repr(p)
    if pmt.is_integer(p):
        return 'pmt.from_long(%r)' % pmt.to_long(p)
    if pmt.is_uint64(p):
        return 'pmt.from_uint64(%r)' % pmt.to_uint64(p)
    if pmt.is_real(p):
        return 'pmt.from_double(%s)' % _float_repr(pmt.to_double(p))
    if pmt.is_complex(p):
        z = pmt.to_complex(p)
        return 'pmt.from_complex(%s, %s)' % (_float_repr(z.real), _float_repr(z.imag))
    if pmt.is_uniform_vector(p):
        name, _, _, _, elements = _uvector_type(p)
        values = ', '.join(_number_repr(x) for x in elements(p))
        return 'pmt.init_%s(%d, [%s])' % (name, pmt.length(p), values)
    if not (pmt.is_pair(p) or pmt.is_tuple(p) or pmt.is_vector(p)):
        return '<pmt %s>' % _type_name(p)
    return None


def _float_repr(x):
    # inf and nan are not Python expressions
    return repr(x) if x == x and x not in (float('inf'), float('-inf')) else "float('%r')" % x


def _number_repr(x):
    if isinstance(x, complex):
        return 'complex(%s, %s)' % (_float_repr(x.real), _float_repr(x.imag))
    if isinstance(x, float):
        return _float_repr(x)
    return repr(x)


@_method
def _to_repr(self):
    """
    An unambiguous representation of this PMT, as the Python expression
    that builds it::

        >>> pmt.from_long(7).to_repr()
        'pmt.from_long(7)'
        >>> pmt.intern("7").to_repr()
        "pmt.intern('7')"
        >>> pmt.to_pmt({'a': [1, 2.5]}).to_repr()
        "pmt.to_pmt({pmt.intern('a'): pmt.to_pmt([pmt.from_long(1), pmt.from_double(2.5)])})"

    repr(p) and str(p) keep giving the traditional, compact form
    (``pmt.write_string(p)``), which doesn't tell the types of numbers and
    symbols. Uniform vectors are written out in full here.
    """
    # Iterative, as lists are chains of pairs of any length. The work list
    # holds PMTs still to be written and str pieces to be emitted as is.
    out = []
    todo = [self]
    while todo:
        p = todo.pop()
        if isinstance(p, str):
            out.append(p)
            continue
        text = _scalar_repr(p)
        if text is not None:
            out.append(text)
        elif pmt.is_dict(p):
            # written in reverse: pmt.to_pmt() adds the items one by one,
            # and each item added goes to the front of the dict
            pieces = ['pmt.to_pmt({']
            for k, v in reversed(_dict_pairs(p)):
                pieces += [k, ': ', v, ', ']
            todo.extend(reversed(pieces[:-1] + ['})']))
        elif pmt.is_pair(p):
            todo.extend(reversed(['pmt.cons(', pmt.car(p), ', ', pmt.cdr(p), ')']))
        else:
            # tuple or vector
            elements = list(p)
            pieces = ['pmt.to_pmt(' + ('(' if pmt.is_tuple(p) else '[')]
            for e in elements:
                pieces += [e, ', ']
            if pmt.is_tuple(p):
                # keep the comma behind the only element of a 1-tuple
                closing = '))' if len(elements) != 1 else ',))'
                pieces = (pieces[:-1] if elements else pieces) + [closing]
            else:
                pieces = (pieces[:-1] if elements else pieces) + ['])']
            todo.extend(reversed(pieces))
    return ''.join(out)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

@_method
def __format__(self, spec):
    """
    Implements ``format(p, spec)`` and ``f"{p:spec}"``. Without a format
    spec this is ``str(p)``, as it always was. With one, a number PMT
    (integer, uint64, real or complex) is formatted as the Python number it
    holds, and any other PMT as the text ``str(p)`` gives:

        >>> freq = pmt.from_double(915.123456e6)
        >>> f"{freq}"
        '9.15123e+08'
        >>> f"{freq:.1f} Hz, {freq:.3e}"
        '915123456.0 Hz, 9.151e+08'
        >>> f"{pmt.from_long(255):#06x}"
        '0x00ff'
        >>> f"[{pmt.intern('rx'):>6}]"
        '[    rx]'
        >>> f"[{pmt.to_pmt([1, 2]):<10}]"
        '[#(1 2)    ]'

    A spec that fits neither raises a ValueError, as it does for Python
    numbers and strings. (Any spec used to raise a TypeError.)
    """
    if not spec:
        return str(self)
    if pmt.is_integer(self) or pmt.is_uint64(self):
        number = int(self)
    elif pmt.is_real(self):
        number = pmt.to_double(self)
    elif pmt.is_complex(self):
        number = pmt.to_complex(self)
    else:
        return format(str(self), spec)
    try:
        return format(number, spec)
    except ValueError as error:
        # a spec for text, like '>10s'
        try:
            return format(str(self), spec)
        except ValueError:
            raise error from None


def _is_list(p):
    """ Whether a pair PMT is a list: a chain of pairs that ends with the null PMT """
    while pmt.is_pair(p):
        p = pmt.cdr(p)
    return pmt.is_null(p)


def _short(p, max_items):
    """
    What str(p) gives, with uniform vectors of more than max_items elements
    (if not None) cut short.
    """
    if pmt.is_uniform_vector(p):
        n = pmt.length(p)
        if max_items is None or n <= max_items:
            return str(p)
        shown = str(from_numpy(pmt._uvector_view(p)[:max_items]))[:-1]
        return "%s%s... (%d more)]" % (shown, " " if max_items else "", n - max_items)
    if pmt.is_vector(p):
        elements = [_short(pmt.vector_ref(p, i), max_items) for i in range(pmt.length(p))]
        return "#(%s)" % " ".join(elements)
    if pmt.is_tuple(p):
        elements = [_short(pmt.tuple_ref(p, i), max_items) for i in range(pmt.length(p))]
        return "{%s}" % " ".join(elements)
    if pmt.is_pair(p):
        # as the library writes pairs: lists without the dots
        pieces = []
        while True:
            pieces.append(_short(pmt.car(p), max_items))
            p = pmt.cdr(p)
            if pmt.is_null(p):
                break
            if not pmt.is_pair(p):
                pieces.append(".")
                pieces.append(_short(p, max_items))
                break
        return "(%s)" % " ".join(pieces)
    return str(p)


@_method
def _pretty(self, indent=2, width=80, max_items=10):
    """
    The PMT as text over several lines, for messages too large to be read
    in the one line ``str(p)`` gives. What fits into the width is written as
    ``str(p)`` writes it; a container that does not is taken apart:

    - a dict has a line ``key: value`` for each of its items
    - a vector, a tuple and a list have their elements under a line that
      tells which of them it is and how many elements it has: those that fit
      into a line next to each other, one that does not after a ``-`` and
      taken apart itself

    and so on for what is in them, indented by ``indent`` spaces a level.
    Uniform vectors are written with their first ``max_items`` elements
    only, so that sample data does not bury the rest. Pass ``max_items=None``
    for all of them.

        >>> msg = pmt.to_pmt({'radio': {'gains': [10, 2.5], 'name': 'rx'},
        ...                   'samples': numpy.arange(100, dtype=numpy.uint8)})
        >>> print(msg)  # doctest: +ELLIPSIS
        ((samples . #[0 1 2 3 4 5 6 7 8 9 10 11 12 13 ... 98 99]) (radio (name . rx) (gains . #(10 2.5))))
        >>> print(msg.pretty(width=30))
        samples: #[0 1 2 3 4 5 6 7 8 9 ... (90 more)]
        radio:
          name: rx
          gains: #(10 2.5)
        >>> print(pmt.to_pmt({'taps': list(range(12)), 'on': True}).pretty(width=20))
        on: #t
        taps: vector(12):
          0 1 2 3 4 5 6 7 8
          9 10 11
        >>> print(pmt.to_pmt({'freq': 915e6}).pretty())
        ((freq . 9.15e+08))

    The text is for reading, and can't be turned back into a PMT.
    """
    indent, width = int(indent), int(width)
    if indent < 0:
        raise ValueError("indent can't be negative")
    if max_items is not None:
        max_items = int(max_items)
        if max_items < 0:
            raise ValueError("max_items can't be negative")
    lines = []

    def breaks(p):
        """ The kind of container that is taken apart if it does not fit, if p is one """
        if pmt.is_null(p) or pmt.is_eof_object(p):
            return None
        if pmt.is_dict(p):
            return "dict"
        if pmt.is_vector(p):
            return "vector" if pmt.length(p) else None
        if pmt.is_tuple(p):
            return "tuple" if pmt.length(p) else None
        if pmt.is_pair(p) and _is_list(p):
            return "list"
        return None

    def add(p, depth, prefix):
        pad = " " * (indent * depth)
        text = _short(p, max_items)
        kind = breaks(p)
        if kind is None or len(pad) + len(prefix) + len(text) <= width:
            lines.append(pad + prefix + text)
        elif kind == "dict":
            if prefix:
                lines.append(pad + prefix.rstrip())
                depth += 1
            for key, value in _dict_pairs(p):
                add(value, depth, _short(key, max_items) + ": ")
        else:
            lines.append("%s%s%s(%d):" % (pad, prefix, kind, pmt.length(p)))
            if kind == "vector":
                elements = (pmt.vector_ref(p, i) for i in range(pmt.length(p)))
            elif kind == "tuple":
                elements = (pmt.tuple_ref(p, i) for i in range(pmt.length(p)))
            else:
                elements = _list_elements(p)
            # elements that fit into a line share lines, the others get
            # lines of their own
            pad = " " * (indent * (depth + 1))
            line = ""
            for element in elements:
                text = _short(element, max_items)
                if len(pad) + 2 + len(text) > width and breaks(element):
                    if line:
                        lines.append(pad + line)
                        line = ""
                    add(element, depth + 1, "- ")
                elif line and len(pad) + len(line) + 1 + len(text) > width:
                    lines.append(pad + line)
                    line = text
                else:
                    line = line + " " + text if line else text
            if line:
                lines.append(pad + line)

    add(self, 0, "")
    return "\n".join(lines)


def _list_elements(p):
    while pmt.is_pair(p):
        yield pmt.car(p)
        p = pmt.cdr(p)


# For "match" statements: case pmt.pmt_base(str() as s) matches on p.value
pmt_base.__match_args__ = ('value',)


pmt_base.__doc__ = (pmt_base.__doc__ + "\n\n" if pmt_base.__doc__ else "") + """\
A polymorphic type: the one class all PMTs are instances of.

What a PMT holds (a number, a symbol, a dict, a vector, ...) is not told by
its class but by the ``is_...()`` methods and by ``type_name()``. PMTs are
made with ``pmt.to_pmt()`` and the functions of the pmt module, such as
``pmt.intern()``, ``pmt.from_long()`` and ``pmt.make_dict()``, not by calling
this class.

Besides the type checks, a PMT has

- ``to_python()`` and ``value``, its contents as Python objects,
- ``int(p)``, ``float(p)`` and ``complex(p)`` for numbers,
- ``len(p)``, ``p[key]``, ``key in p`` and iteration for dicts, vectors,
  tuples and uniform vectors, and ``keys()``, ``values()``, ``items()`` and
  ``get()`` for dicts,
- ``set()``, ``without()`` and ``merged()`` for dicts, which return a new
  dict, as dicts are immutable,
- ``to_list()``, ``car`` and ``cdr`` for lists and pairs,
- ``view()``, ``to_numpy()`` and ``dtype`` for uniform vectors,
- ``pdu_meta`` and ``pdu_data`` for PDUs,
- ``to_bytes()`` and support for pickle and copy, and ``to_json()``,
- ``type_name()`` and ``to_repr()``, which tell what it is,
- ``format(p, spec)`` for numbers and ``pretty()`` for large messages,
- ``to_dataclass()`` and ``to_typed()``, which read it into a dataclass or
  another typed value.

Two PMTs are compared with ``pmt.equal(a, b)``. ``a == b`` is true only for
the very same object, and every PMT is true in a boolean context, also
``pmt.PMT_F`` and empty containers.
"""
