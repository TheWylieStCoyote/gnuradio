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


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

@_method
def _to_bytes(self):
    """
    Serialize this PMT to bytes, in the portable PMT wire format. Same as
    ``pmt.serialize_str(p)``; read back with ``pmt.from_bytes(data)``.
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
    if pmt.is_integer(self):
        return pmt.to_long(self)
    if pmt.is_uint64(self):
        return pmt.to_uint64(self)
    # Not for real PMTs: bound C++ functions use __int__ to convert their
    # arguments, and would silently truncate them. Use int(float(p)).
    raise TypeError("can't convert PMT %s to int" % _type_name(self))


@_method
def __float__(self):
    if pmt.is_integer(self):
        return float(pmt.to_long(self))
    if pmt.is_uint64(self):
        return float(pmt.to_uint64(self))
    if pmt.is_real(self):
        return pmt.to_double(self)
    raise TypeError("can't convert PMT %s to float" % _type_name(self))


@_method
def __complex__(self):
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

    Use to_numpy() for an independent, writable array.
    """
    _require_uniform_vector(self, 'view')
    return pmt._uvector_view(self)


def to_numpy(p):
    """
    The elements of a uniform vector PMT as a new numpy array of the
    matching dtype (u8vector -> uint8, c32vector -> complex64, ...).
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
    """ The numpy dtype of the elements of a uniform vector PMT """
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


# For "match" statements: case pmt.pmt_base(str() as s) matches on p.value
pmt_base.__match_args__ = ('value',)
