#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Python values as arguments of the functions of the PMT library.

The functions of the wrapped C++ library take PMTs only, so that keys,
values and elements have to be converted by hand:

    >>> d = pmt.dict_add(pmt.make_dict(), pmt.intern('freq'), pmt.from_double(915e6))

The functions listed in ``ACCEPTING_PYTHON`` are wrapped here. Where they
take a key, a value, an element or an object to look for, they also take a
Python value, which is converted as ``pmt.to_pmt()`` does:

    >>> d = pmt.dict_add(pmt.make_dict(), 'freq', 915e6)
    >>> pmt.dict_ref(d, 'freq', 0)
    9.15e+08
    >>> pmt.dict_ref(d, 'gain', 0)
    0
    >>> pmt.equal(pmt.cons('a', 1), pmt.cons(pmt.intern('a'), pmt.from_long(1)))
    True

The container a function works on (the dict of ``dict_add()``, the list of
``list_add()``, ...) still has to be a PMT.

``make_tuple()`` also takes any number of elements; the function of the C++
library takes ten at most:

    >>> len(pmt.make_tuple(*range(12)))
    12

None is not converted. It is rejected with a TypeError wherever a PMT is
expected, as it always was, so that a value that is missing by mistake does
not turn into the null PMT unnoticed. Write ``pmt.PMT_NIL`` for that:

    >>> pmt.dict_ref(d, 'gain', pmt.PMT_NIL)
    ()
    >>> pmt.dict_ref(d, 'gain', None)
    Traceback (most recent call last):
        ...
    TypeError: dict_ref(): None is not a PMT; use pmt.PMT_NIL for the null PMT

A wrapped function calls the C++ function with the arguments as they are
first. Only if that rejects them with a TypeError, which it did for every
argument that is not a PMT, are the arguments converted and the call made
again. Calls with PMTs therefore do what they always did. The C++ functions
themselves are still available from ``pmt.pmt_python``.
"""

from . import pmt_python as pmt
from .pmt_to_python import python_to_pmt, tuple_from_pmts

pmt_base = pmt.pmt_base

# function name -> (its parameters, those that may be given as Python values)
ACCEPTING_PYTHON = {
    'cons': (('x', 'y'), ('x', 'y')),
    'acons': (('x', 'y', 'a'), ('x', 'y')),
    'set_car': (('pair', 'value'), ('value',)),
    'set_cdr': (('pair', 'value'), ('value',)),
    'eq': (('x', 'y'), ('x', 'y')),
    'eqv': (('x', 'y'), ('x', 'y')),
    'equal': (('x', 'y'), ('x', 'y')),
    'assq': (('obj', 'alist'), ('obj',)),
    'assv': (('obj', 'alist'), ('obj',)),
    'assoc': (('obj', 'alist'), ('obj',)),
    'memq': (('obj', 'list'), ('obj',)),
    'memv': (('obj', 'list'), ('obj',)),
    'member': (('obj', 'list'), ('obj',)),
    'dict_add': (('dict', 'key', 'value'), ('key', 'value')),
    'dict_delete': (('dict', 'key'), ('key',)),
    'dict_has_key': (('dict', 'key'), ('key',)),
    'dict_ref': (('dict', 'key', 'not_found'), ('key', 'not_found')),
    'list1': (('x1',), ('x1',)),
    'list2': (('x1', 'x2'), ('x1', 'x2')),
    'list3': (('x1', 'x2', 'x3'), ('x1', 'x2', 'x3')),
    'list4': (('x1', 'x2', 'x3', 'x4'), ('x1', 'x2', 'x3', 'x4')),
    'list5': (('x1', 'x2', 'x3', 'x4', 'x5'), ('x1', 'x2', 'x3', 'x4', 'x5')),
    'list6': (('x1', 'x2', 'x3', 'x4', 'x5', 'x6'), ('x1', 'x2', 'x3', 'x4', 'x5', 'x6')),
    'list_add': (('list', 'item'), ('item',)),
    'list_has': (('list', 'item'), ('item',)),
    'list_rm': (('list', 'item'), ('item',)),
    'make_vector': (('k', 'fill'), ('fill',)),
    'vector_fill': (('vector', 'fill'), ('fill',)),
    'vector_set': (('vector', 'k', 'obj'), ('obj',)),
    # all arguments of make_tuple() are elements, and there may be any number
    # of them; it has no keyword arguments
    'make_tuple': (('*elements',), ('*elements',)),
}

_NOTE = """

Arguments that are a key, a value, an element or an object to look for (%s)
may also be Python values other than None, which are converted as pmt.to_pmt()
does.
"""

_TUPLE_NOTE = """
There may be any number of elements, not only the ten at most that the
function of the C++ library takes.
"""

# what a wrapper is made from; the C++ function is called with the arguments
# as they are, and they are only looked at if it rejects them
_TEMPLATE = """
def {name}({params}):
    try:
        return _function({params})
    except TypeError as error:
        _converted = _convert({name!r}, {args}, {positions})
        if _converted is None:
            raise
        _rejected = error
    try:
        return _function(*_converted)
    except TypeError:
        # still not what the function takes: report the arguments as given
        raise _rejected from None
"""


def _convert(name, args, positions):
    """
    The arguments, with those at the given positions (all of them if None)
    that are Python values converted to PMTs. None if there is nothing to
    convert or one can't be converted: the TypeError of the C++ function
    then stands.
    """
    args = list(args)
    changed = False
    for i in (range(len(args)) if positions is None else positions):
        if isinstance(args[i], pmt_base):
            continue
        if args[i] is None:
            raise TypeError("%s(): None is not a PMT; use pmt.PMT_NIL for the null PMT" %
                            name) from None
        try:
            args[i] = python_to_pmt(args[i])
        except (ValueError, TypeError, OverflowError):
            return None
        changed = True
    return args if changed else None


def _accept_python(name):
    function = getattr(pmt, name)
    params, convertible = ACCEPTING_PYTHON[name]
    source = _TEMPLATE.format(name=name, params=', '.join(params),
                              args='(%s,)' % ', '.join(params),
                              positions=tuple(params.index(p) for p in convertible))
    namespace = {'_function': function, '_convert': _convert}
    exec(source, namespace)
    wrapper = namespace[name]
    wrapper.__module__ = __name__
    wrapper.__doc__ = (function.__doc__ or '').rstrip() + _NOTE % (
        ', '.join(convertible))
    return wrapper


def _accept_python_elements(function):
    def make_tuple(*elements):
        try:
            return function(*elements)
        except TypeError:
            # a Python value among the elements, or more than ten of them
            converted = _convert('make_tuple', elements, None)
            if converted is None:
                if not all(isinstance(e, pmt_base) for e in elements):
                    raise
                converted = elements
        return tuple_from_pmts(converted)

    make_tuple.__module__ = __name__
    make_tuple.__doc__ = (function.__doc__ or '').rstrip() + _NOTE % 'all of them' + _TUPLE_NOTE
    return make_tuple


for _name in ACCEPTING_PYTHON:
    if _name == 'make_tuple':
        make_tuple = _accept_python_elements(pmt.make_tuple)
    else:
        globals()[_name] = _accept_python(_name)
del _name
