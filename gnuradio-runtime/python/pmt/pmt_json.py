#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
PMTs as JSON, for logs and for programs that are not GNU Radio.

``p.to_json()`` writes a PMT as JSON text, ``pmt.from_json(text)`` makes a
PMT from JSON text:

    >>> msg = pmt.to_pmt({'freq': 915e6, 'gains': [10, 2.5], 'name': 'rx'})
    >>> msg.to_json(sort_keys=True)
    '{"freq": 915000000.0, "gains": [10, 2.5], "name": "rx"}'
    >>> pmt.from_json('{"freq": 915000000.0, "on": true}')
    ((freq . 9.15e+08) (on . #t))

JSON has fewer types than there are PMTs. What it has is used as it is:

==========================  ==========================================
PMT                         JSON
==========================  ==========================================
null                        null
bool                        true, false
symbol                      string
integer                     number without a fraction
real                        number with a fraction or an exponent
vector                      array
dict with symbols as keys   object
==========================  ==========================================

For the other PMTs there are two ways of writing.

Plain, which is the default, writes what a reader who knows nothing about
PMTs expects. It does not keep the type: a tuple, a list and a uniform
vector are written as arrays, as a vector is, a uint64 as a number, a
complex number as the array ``[real, imaginary]``, a pair as an array of
two, and dict keys that are numbers, bools or null as strings. Read back,
the tuple is a vector and the uint64 an integer.

    >>> rx_time = pmt.make_tuple(pmt.from_uint64(1700000000), pmt.from_double(0.25))
    >>> rx_time.to_json()
    '[1700000000, 0.25]'
    >>> pmt.init_c32vector(2, [1 + 2j, 3]).to_json()
    '[[1.0, 2.0], [3.0, 0.0]]'

Typed (``typed=True``) keeps the type. A PMT that JSON has no type for is
written as an object with the name of its type and its value, and
``pmt.from_json()`` makes that very PMT from it again:

    >>> rx_time.to_json(typed=True)
    '{"__pmt__": "tuple", "value": [{"__pmt__": "uint64", "value": 1700000000}, 0.25]}'
    >>> pmt.equal(pmt.from_json(rx_time.to_json(typed=True)), rx_time)
    True

The names are those of ``p.type_name()``: uint64, complex, pair, tuple,
u8vector to c64vector and eof, and also list (a chain of pairs that ends in
the null PMT), dict (one that is not written as an object: its value is an
array of ``[key, value]`` arrays) and real (for infinity and NaN, whose
value is the string "inf", "-inf" or "nan"). Complex numbers are
``[real, imaginary]`` here too.
"""

import json
import math

from . import pmt_python as pmt
from .pmt_extensions import _type_name, _uvector_type, _dict_pairs
from .pmt_to_python import pmt_from_int

pmt_base = pmt.pmt_base

# the key that marks a JSON object as a typed PMT
TYPE_KEY = '__pmt__'
VALUE_KEY = 'value'

_NONFINITE = {'inf': float('inf'), '-inf': float('-inf'), 'nan': float('nan')}


def _symbol(p):
    try:
        return pmt.symbol_to_string(p)
    except UnicodeDecodeError:
        raise ValueError("can't write a symbol that is not UTF-8 as JSON") from None


def _list_elements(p):
    """ The elements of a chain of pairs, and what it ends in """
    elements = []
    while pmt.is_pair(p) and not pmt.is_eof_object(p):
        elements.append(pmt.car(p))
        p = pmt.cdr(p)
    return elements, p


# ---------------------------------------------------------------------------
# PMT -> JSON
# ---------------------------------------------------------------------------

def _plain_key(key):
    """ The string a dict key is written as in plain JSON """
    if pmt.is_symbol(key):
        return _symbol(key)
    # as json.dumps() writes keys that are not strings
    if pmt.is_null(key):
        return 'null'
    if pmt.is_bool(key):
        return 'true' if pmt.is_true(key) else 'false'
    if pmt.is_integer(key):
        return str(pmt.to_long(key))
    if pmt.is_uint64(key):
        return str(pmt.to_uint64(key))
    if pmt.is_real(key):
        return repr(pmt.to_double(key))
    raise TypeError("can't write a PMT %s as the key of a JSON object; "
                    "to_json(typed=True) can" % _type_name(key))


def _plain(p):
    """ The Python object json.dumps() writes plain JSON for a PMT from """
    if pmt.is_null(p):
        return None
    if pmt.is_bool(p):
        return pmt.is_true(p)
    if pmt.is_symbol(p):
        return _symbol(p)
    if pmt.is_integer(p):
        return pmt.to_long(p)
    if pmt.is_uint64(p):
        return pmt.to_uint64(p)
    if pmt.is_real(p):
        return pmt.to_double(p)
    if pmt.is_complex(p):
        z = pmt.to_complex(p)
        return [z.real, z.imag]
    if pmt.is_uniform_vector(p):
        elements = _uvector_type(p)[4](p)
        if elements and isinstance(elements[0], complex):
            return [[z.real, z.imag] for z in elements]
        return list(elements)
    if pmt.is_vector(p) or pmt.is_tuple(p):
        return [_plain(e) for e in p]
    if pmt.is_dict(p):
        return {_plain_key(k): _plain(v) for k, v in _dict_pairs(p)}
    if pmt.is_pair(p) and not pmt.is_eof_object(p):
        elements, end = _list_elements(p)
        result = [_plain(e) for e in elements]
        if not pmt.is_null(end):
            # a pair, or a list with something behind its last element
            result.append(_plain(end))
        return result
    raise ValueError("can't write a PMT %s as JSON%s" % (
        _type_name(p), "; to_json(typed=True) can" if pmt.is_eof_object(p) else ""))


def _tagged(name, value=None):
    return {TYPE_KEY: name} if value is None else {TYPE_KEY: name, VALUE_KEY: value}


def _typed_float(x):
    """ A float as it is in typed JSON, which has no infinity and no NaN """
    if math.isfinite(x):
        return x
    return 'nan' if x != x else ('inf' if x > 0 else '-inf')


def _typed(p):
    """ The Python object json.dumps() writes typed JSON for a PMT from """
    if pmt.is_null(p):
        return None
    if pmt.is_bool(p):
        return pmt.is_true(p)
    if pmt.is_symbol(p):
        return _symbol(p)
    if pmt.is_integer(p):
        return pmt.to_long(p)
    if pmt.is_uint64(p):
        return _tagged('uint64', pmt.to_uint64(p))
    if pmt.is_real(p):
        x = pmt.to_double(p)
        return x if math.isfinite(x) else _tagged('real', _typed_float(x))
    if pmt.is_complex(p):
        z = pmt.to_complex(p)
        return _tagged('complex', [_typed_float(z.real), _typed_float(z.imag)])
    if pmt.is_uniform_vector(p):
        name, _, _, _, elements = _uvector_type(p)
        elements = elements(p)
        if name in ('c32vector', 'c64vector'):
            elements = [[_typed_float(z.real), _typed_float(z.imag)] for z in elements]
        elif name in ('f32vector', 'f64vector'):
            elements = [_typed_float(x) for x in elements]
        return _tagged(name, list(elements))
    if pmt.is_vector(p):
        return [_typed(e) for e in p]
    if pmt.is_tuple(p):
        return _tagged('tuple', [_typed(e) for e in p])
    if pmt.is_eof_object(p):
        return _tagged('eof')
    if pmt.is_dict(p):
        pairs = _dict_pairs(p)
        if all(pmt.is_symbol(k) for k, _ in pairs):
            keys = [_symbol(k) for k, _ in pairs]
            if TYPE_KEY not in keys and len(set(keys)) == len(keys):
                return {key: _typed(v) for key, (_, v) in zip(keys, pairs)}
        return _tagged('dict', [[_typed(k), _typed(v)] for k, v in pairs])
    if pmt.is_pair(p):
        elements, end = _list_elements(p)
        if pmt.is_null(end):
            return _tagged('list', [_typed(e) for e in elements])
        return _tagged('pair', [_typed(pmt.car(p)), _typed(pmt.cdr(p))])
    raise ValueError("can't write a PMT %s as JSON" % _type_name(p))


def to_json(p, typed=False, **kwargs):
    """
    A PMT as JSON text. Available as ``p.to_json()``.

    Plain JSON, the default, is what a reader who does not know PMTs
    expects, and does not keep every type: tuples, lists and uniform
    vectors are arrays, as vectors are, complex numbers the array
    ``[real, imaginary]``.

        >>> pmt.to_pmt({'freq': 915e6, 'gains': [10, 2.5]}).to_json(sort_keys=True)
        '{"freq": 915000000.0, "gains": [10, 2.5]}'
        >>> pmt.to_pmt((1, 'a', None, True)).to_json()
        '[1, "a", null, true]'
        >>> pmt.init_u8vector(3, [1, 2, 3]).to_json()
        '[1, 2, 3]'
        >>> pmt.from_complex(1, 2).to_json()
        '[1.0, 2.0]'

    With ``typed=True`` the types are kept, and ``pmt.from_json()`` gives a
    PMT that is ``pmt.equal()`` to this one. PMTs that JSON has no type for
    are objects with the name of the type and the value:

        >>> pmt.to_pmt((1, 'a')).to_json(typed=True)
        '{"__pmt__": "tuple", "value": [1, "a"]}'
        >>> pmt.init_u8vector(3, [1, 2, 3]).to_json(typed=True)
        '{"__pmt__": "u8vector", "value": [1, 2, 3]}'
        >>> pmt.to_pmt({'gains': [10, 2.5]}).to_json(typed=True)
        '{"gains": [10, 2.5]}'

    Other keyword arguments are those of ``json.dumps()``, like ``indent``
    and ``sort_keys``:

        >>> print(pmt.to_pmt({'freq': 915e6, 'on': True}).to_json(indent=2, sort_keys=True))
        {
          "freq": 915000000.0,
          "on": true
        }

    Plain JSON writes infinity and NaN as ``Infinity`` and ``NaN``, as
    Python does. These are not JSON, and many other readers reject them;
    with ``allow_nan=False`` a ValueError is raised instead. Typed JSON is
    always valid.

    Raises a ValueError for a PMT that can't be written: one that holds a
    C++ object, a symbol that is not UTF-8 and, in plain JSON, the EOF
    object. In plain JSON, a dict with a key that is not a symbol, a number,
    a bool or null raises a TypeError. See the module documentation of
    pmt.pmt_json for all of the format.
    """
    if not isinstance(p, pmt_base):
        raise TypeError("to_json() needs a PMT, not %s" % type(p).__name__)
    if typed:
        kwargs.setdefault('allow_nan', False)
        return json.dumps(_typed(p), **kwargs)
    return json.dumps(_plain(p), **kwargs)


def _to_json_method(self, typed=False, **kwargs):
    return to_json(self, typed, **kwargs)


_to_json_method.__name__ = 'to_json'
_to_json_method.__qualname__ = 'pmt_base.to_json'
_to_json_method.__doc__ = to_json.__doc__
pmt_base.to_json = _to_json_method


# ---------------------------------------------------------------------------
# JSON -> PMT
# ---------------------------------------------------------------------------

def _malformed(problem):
    return ValueError("malformed typed PMT in JSON: %s" % problem)


def _read_float(x, name):
    if isinstance(x, str) and x in _NONFINITE:
        return _NONFINITE[x]
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise _malformed("%r is not a number, in a %s" % (x, name))
    return float(x)


def _read_complex(x, name):
    if not isinstance(x, list) or len(x) != 2:
        raise _malformed("%r is not [real, imaginary], in a %s" % (x, name))
    return complex(_read_float(x[0], name), _read_float(x[1], name))


def _read_array(value, name):
    if not isinstance(value, list):
        raise _malformed("the value of a %s is an array" % name)
    return value


def _read_int(x, name):
    if isinstance(x, bool) or not isinstance(x, int):
        raise _malformed("%r is not an integer, in a %s" % (x, name))
    return x


_typed_names = frozenset(
    ['uint64', 'real', 'complex', 'tuple', 'list', 'pair', 'dict', 'eof'] +
    [tag + 'vector' for tag in ('u8', 's8', 'u16', 's16', 'u32', 's32', 'u64', 's64',
                                'f32', 'f64', 'c32', 'c64')])


def _read_uvector(name, value):
    values = _read_array(value, name)
    if name[0] == 'c':
        values = [_read_complex(x, name) for x in values]
    elif name[0] == 'f':
        values = [_read_float(x, name) for x in values]
    else:
        values = [_read_int(x, name) for x in values]
    try:
        return getattr(pmt, 'init_' + name)(len(values), values)
    except (TypeError, OverflowError):
        raise _malformed("a number is out of range for a %s" % name) from None


def _from_typed(obj):
    name = obj[TYPE_KEY]
    if not isinstance(name, str):
        raise _malformed("%r is not the name of a type" % (name,))
    if name not in _typed_names:
        raise _malformed("unknown type %r" % name)
    extra = set(obj) - {TYPE_KEY, VALUE_KEY}
    if extra:
        raise _malformed("unknown key %r in a %s" % (sorted(extra)[0], name))
    if name == 'eof':
        if VALUE_KEY in obj:
            raise _malformed("eof has no value")
        return pmt.get_PMT_EOF()
    if VALUE_KEY not in obj:
        raise _malformed("%s without a value" % name)
    value = obj[VALUE_KEY]

    if name == 'uint64':
        x = _read_int(value, name)
        if not 0 <= x < (1 << 64):
            raise _malformed("%d is out of range for a uint64" % x)
        return pmt.from_uint64(x)
    if name == 'real':
        return pmt.from_double(_read_float(value, name))
    if name == 'complex':
        return pmt.from_complex(_read_complex(value, name))
    if name.endswith('vector'):
        return _read_uvector(name, value)
    if name == 'tuple':
        elements = [_from_json(e) for e in _read_array(value, name)]
        if len(elements) > 10:
            return pmt.to_tuple(_make_vector(elements))
        return pmt.make_tuple(*elements)
    if name == 'list':
        result = pmt.get_PMT_NIL()
        for e in reversed(_read_array(value, name)):
            result = pmt.cons(_from_json(e), result)
        return result
    if name == 'pair':
        if len(_read_array(value, name)) != 2:
            raise _malformed("the value of a pair is an array of two")
        return pmt.cons(_from_json(value[0]), _from_json(value[1]))
    if name == 'dict':
        result = pmt.make_dict()
        for item in reversed(_read_array(value, name)):
            if not isinstance(item, list) or len(item) != 2:
                raise _malformed("the value of a dict is an array of [key, value] arrays")
            # not dict_add(): the dict is made as it was written, also
            # with a key that is there twice
            result = pmt.acons(_from_json(item[0]), _from_json(item[1]), result)
        return result
    raise AssertionError(name)


def _make_vector(elements):
    v = pmt.make_vector(len(elements), pmt.get_PMT_NIL())
    for i, e in enumerate(elements):
        pmt.vector_set(v, i, e)
    return v


def _from_json(obj):
    if obj is None:
        return pmt.get_PMT_NIL()
    if isinstance(obj, bool):
        return pmt.from_bool(obj)
    if isinstance(obj, str):
        return pmt.intern(obj)
    if isinstance(obj, int):
        try:
            return pmt_from_int(obj)
        except OverflowError:
            raise ValueError("integer %d in JSON is out of range for a PMT" % obj) from None
    if isinstance(obj, float):
        return pmt.from_double(obj)
    if isinstance(obj, list):
        return _make_vector([_from_json(e) for e in obj])
    if TYPE_KEY in obj:
        return _from_typed(obj)
    result = pmt.make_dict()
    # last key first: every item goes to the front of the dict, which then
    # has its items in the order of the object
    for key in reversed(list(obj)):
        result = pmt.acons(pmt.intern(key), _from_json(obj[key]), result)
    return result


def from_json(text):
    """
    A PMT from JSON text (a str, or UTF-8 in bytes or a bytearray).

    =======================  =============================================
    JSON                     PMT
    =======================  =============================================
    null                     null
    true, false              bool
    string                   symbol
    number                   integer if it has neither fraction nor
                             exponent (uint64 if too large for that),
                             else real
    array                    vector
    object                   dict with symbols as keys
    =======================  =============================================

        >>> pmt.from_json('{"freq": 915e6, "gains": [10, 2.5], "name": "rx"}')
        ((freq . 9.15e+08) (gains . #(10 2.5)) (name . rx))
        >>> pmt.from_json('[1, 1.0, "1", true, null]').to_repr()
        "pmt.to_pmt([pmt.from_long(1), pmt.from_double(1.0), pmt.intern('1'), pmt.PMT_T, pmt.PMT_NIL])"

    An object with the key ``"__pmt__"`` is a typed PMT, as
    ``p.to_json(typed=True)`` writes them, and gives a PMT of that type:

        >>> pmt.from_json('{"__pmt__": "u8vector", "value": [1, 2, 3]}')
        #[1 2 3]
        >>> p = pmt.to_pmt({'t': (pmt.from_uint64(7), 0.5), 'z': 1 + 2j})
        >>> pmt.equal(pmt.from_json(p.to_json(typed=True)), p)
        True

    What plain JSON was written from is not always what is read back, see
    ``p.to_json()``. The empty object gives the null PMT, which is the
    empty dict.

    Raises a ValueError for text that is not JSON (it is a
    ``json.JSONDecodeError``), for an integer no PMT can hold and for a
    typed PMT that is malformed.
    """
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode('utf-8')
    elif not isinstance(text, str):
        raise TypeError("from_json() needs JSON text as str or bytes, not %s" % type(text).__name__)
    return _from_json(json.loads(text))
