"""
Conversions between stream tags and Python objects.

A stream tag, a gr.tag_t, marks one item of a stream: it has the offset of
the item, counted from the start of the stream, a key and a value, which
are PMTs, and the srcid, a PMT that tells who made the tag. The functions
of this module are available as gr.tag_to_python and gr.python_to_tag.

    >>> tag = gr.python_to_tag((10, pmt.intern("freq"), pmt.from_double(915e6)))
    >>> tag
    <gr.tag_t offset=10 key=freq value=9.15e+08 srcid=#f>
    >>> ptag = gr.tag_to_python(tag)
    >>> ptag.offset, ptag.key, ptag.value
    (10, 'freq', 915000000.0)

A gr.tag_t can also be made from its offset, key and value, which may be
Python values, and two of them are equal if all their parts are:

    >>> gr.tag_t(10, "freq", 915e6) == tag
    True

In the work function of a block written in Python, self.tags() gives the
tags of the input as gr.WorkTag, which has the Python values and the index
of the tagged item, and self.add_tag() puts a tag on an output item.

The key of a tag may be a gr.tag_key, which also says of what type the
value is, see gr.tag_keys: the value is then checked, and self.tags() with
such a key gives gr.TypedWorkTag, whose values are of that type.

    >>> gr.tag_t(10, gr.tag_keys.RX_FREQ, 915e6) == tag
    False
    >>> gr.tag_t(10, gr.tag_key("freq", float), 915e6) == tag
    True
"""

import typing as _typing

import numpy as _numpy
import pmt

from . import gr_python as gr
from . import tag_keys as _tag_keys

_T = _typing.TypeVar('_T')


def _python_values_equal(x, y):
    """ x == y for the Python values of tags, which may be or hold numpy arrays """
    if isinstance(x, _numpy.ndarray) or isinstance(y, _numpy.ndarray):
        return (isinstance(x, _numpy.ndarray) and isinstance(y, _numpy.ndarray) and
                x.dtype == y.dtype and x.shape == y.shape and bool((x == y).all()))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(_python_values_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(
            _python_values_equal(i, j) for i, j in zip(x, y))
    return bool(x == y)


class PythonTag(object):
    """
    Python container for tags: what gr.tag_to_python() makes of a gr.tag_t,
    with the key, the value and the srcid as Python values.

    It has the attributes of a gr.tag_t, with Python values in place of
    PMTs: offset, key, value and srcid. tag_to_python() returns one. A new
    one is empty:

        >>> ptag = gr.PythonTag()
        >>> ptag.offset, ptag.key, ptag.value, ptag.srcid
        (None, None, None, False)

    Two of them are equal if their offsets, keys, values and srcids are. They
    are hashed by their offset, so that equal ones have equal hashes: don't
    change the offset of one that is a key of a dict or in a set.
    """

    def __init__(self):
        self.offset = None
        self.key = None
        self.value = None
        self.srcid = False

    def __repr__(self):
        """
        The four attributes.

            >>> gr.tag_to_python(gr.tag_t(10, "freq", 915e6))
            <gr.PythonTag offset=10 key='freq' value=915000000.0 srcid=False>
        """
        return "<gr.PythonTag offset=%r key=%r value=%r srcid=%r>" % (
            self.offset, self.key, self.value, self.srcid)

    def __eq__(self, other):
        """
        Equal if the offsets, keys, values and srcids are; values that are
        or hold numpy arrays are compared element by element.

            >>> tag = gr.tag_t(10, "taps", numpy.array([1.0, 2.0]))
            >>> gr.tag_to_python(tag) == gr.tag_to_python(tag)
            True
            >>> gr.tag_to_python(tag) == gr.tag_to_python(gr.tag_t(11, "taps", numpy.array([1.0, 2.0])))
            False
        """
        if not isinstance(other, PythonTag):
            return NotImplemented
        return all(_python_values_equal(getattr(self, name), getattr(other, name))
                   for name in ('offset', 'key', 'value', 'srcid'))

    def __hash__(self):
        """The hash of the offset, which equal tags have in common."""
        return hash(self.offset)


def tag_to_python(tag):
    """
    Convert a stream tag to a Python-readable object

    Returns a PythonTag with the offset of the tag, and its key, value and
    srcid converted with pmt.to_python(): the key is a str, the value
    whatever the PMT holds. The srcid of a tag that has none is False.

        >>> tag = gr.tag_t()
        >>> tag.offset = 10
        >>> tag.key = pmt.intern("freq")
        >>> tag.value = pmt.from_double(915e6)
        >>> ptag = gr.tag_to_python(tag)
        >>> ptag.offset, ptag.key, ptag.value, ptag.srcid
        (10, 'freq', 915000000.0, False)

    The work function of a block gets the tags of its input from
    self.get_tags_in_window(which_input, 0, len(input_items[which_input])),
    see gr.gateway.gateway_block; self.tags(which_input) gives them with
    Python values right away, as gr.WorkTag.
    """
    newtag = PythonTag()
    newtag.offset = tag.offset
    newtag.key = pmt.to_python(tag.key)
    newtag.value = pmt.to_python(tag.value)
    newtag.srcid = pmt.to_python(tag.srcid)
    return newtag


class WorkTag(object):
    """
    A stream tag as work() of a block written in Python sees it: what
    self.tags() of the block gives. It can be read, not changed.

      index   --> where the tagged item is in the array of input items
      offset  --> the absolute offset of the tagged item in the stream
      key     --> the key as a Python value: a str
      value   --> the value as a Python value, as pmt.to_python() gives it
      srcid   --> the srcid as a Python value; False if the tag has none

    Key, value and srcid are converted when they are read. The PMTs they
    are made from are pmt_key, pmt_value and pmt_srcid: for a value that has
    no Python counterpart, which raises a ValueError when read, and to save
    the conversion. The gr.tag_t itself is tag.

    A block gets them from self.tags(); made by hand for a tag at offset
    1000 whose item is the fourth of the input items:

        >>> tag = gr.WorkTag(3, gr.tag_t(1000, "rx_freq", 915e6))
        >>> tag
        <gr.WorkTag index=3 offset=1000 key='rx_freq' value=915000000.0 srcid=False>
        >>> tag.index, tag.offset, tag.key, tag.value
        (3, 1000, 'rx_freq', 915000000.0)
        >>> tag.pmt_key, tag.pmt_value
        (rx_freq, 9.15e+08)
        >>> tag.tag
        <gr.tag_t offset=1000 key=rx_freq value=9.15e+08 srcid=#f>
    """

    __slots__ = ('_index', '_tag')

    def __init__(self, index, tag):
        """
        index: where the tagged item is in the array of input items.
        tag: the gr.tag_t. self.tags() of a block makes these.
        """
        self._index = index
        self._tag = tag

    index = property(lambda self: self._index,
                     doc="Where the tagged item is in the array of input items.")
    tag = property(lambda self: self._tag, doc="The gr.tag_t this was made from.")
    offset = property(lambda self: self._tag.offset,
                      doc="The absolute offset of the tagged item in the stream.")
    key = property(lambda self: pmt.to_python(self._tag.key),
                   doc="The key of the tag as a Python value: a str.")
    value = property(lambda self: pmt.to_python(self._tag.value),
                     doc="The value of the tag as a Python value.")
    srcid = property(lambda self: pmt.to_python(self._tag.srcid),
                     doc="The srcid of the tag as a Python value; False if it has none.")
    pmt_key = property(lambda self: self._tag.key, doc="The key of the tag: a PMT.")
    pmt_value = property(lambda self: self._tag.value, doc="The value of the tag: a PMT.")
    pmt_srcid = property(lambda self: self._tag.srcid, doc="The srcid of the tag: a PMT.")

    def __repr__(self):
        """
        The index, the offset and the Python values; a part that has no
        Python counterpart as the PMT writes itself.
        """
        fields = []
        for name in ('key', 'value', 'srcid'):
            p = getattr(self._tag, name)
            try:
                fields.append("%s=%r" % (name, pmt.to_python(p)))
            except ValueError:
                # no Python counterpart: as the PMT writes itself
                fields.append("%s=%s" % (name, p))
        return "<gr.WorkTag index=%d offset=%d %s>" % (
            self._index, self._tag.offset, ' '.join(fields))


class TypedWorkTag(WorkTag, _typing.Generic[_T]):
    """
    A gr.WorkTag that was asked for with a gr.tag_key: what
    self.tags(port, key=PACKET_LEN) of a block written in Python gives.

      value   --> the value, of the type of the key: converted and checked
                  when tags() was called

    The rest is as it is for a gr.WorkTag: key is a str, the name of the
    key. For a type checker, the tags for a gr.tag_key[int] are
    gr.TypedWorkTag[int], with an int as value.

    A block gets them from self.tags(port, key=a_tag_key); made by hand
    for a tag 'rx_time', whose value is a tuple that the key
    gr.tag_keys.RX_TIME reads as a gr.time_tag:

        >>> RX_TIME = gr.tag_keys.RX_TIME
        >>> tag = gr.tag_t(1000, RX_TIME, gr.time_tag(5, 0.25))
        >>> typed = gr.TypedWorkTag(3, tag, RX_TIME.to_python(tag.value))
        >>> typed.value
        time_tag(full_secs=5, frac_secs=0.25)
        >>> typed.index, typed.offset, typed.key, typed.pmt_value
        (3, 1000, 'rx_time', {5 0.25})
        >>> gr.WorkTag(3, tag).value
        (5, 0.25)
        >>> isinstance(typed, gr.WorkTag)
        True
    """

    __slots__ = ('_value',)

    def __init__(self, index, tag, value: _T) -> None:
        """
        index: where the tagged item is in the array of input items.
        tag: the gr.tag_t. value: its value, as the gr.tag_key converted
        it. self.tags() of a block makes these.
        """
        self._index = index
        self._tag = tag
        self._value = value

    @property
    def value(self) -> _T:
        """ The value of the tag, of the type of the key it was asked for with. """
        return self._value


def python_to_tag(tag_struct):
    """
    Convert a Python list/tuple/dictionary to a stream tag.

    When using a list or tuple format, this function expects the format:
      tag_struct[0] --> tag's offset (as an integer)
      tag_struct[1] --> tag's key (as a PMT)
      tag_struct[2] --> tag's value (as a PMT)
      tag_struct[3] --> tag's srcid (as a PMT)

    When using a dictionary, we specify the dictionary keys using:
      tag_struct['offset'] --> tag's offset (as an integer)
      tag_struct['key'] --> tag's key (as a PMT)
      tag_struct['value'] --> tag's value (as a PMT)
      tag_struct['srcid'] --> tag's srcid (as a PMT)

    If the function can take the Python object and successfully
    construct a tag, it will return the tag. Otherwise, it will return
    None.

    A list or tuple has three or four elements; with three, the srcid is
    pmt.PMT_F. A dictionary need not have all four keys.

        >>> tag = gr.python_to_tag((10, pmt.intern("freq"), pmt.from_double(915e6)))
        >>> tag.offset, tag.key, tag.value, tag.srcid
        (10, freq, 9.15e+08, #f)
        >>> tag = gr.python_to_tag({'offset': 10, 'key': pmt.intern("freq"),
        ...                         'value': pmt.from_double(915e6), 'srcid': pmt.intern("me")})
        >>> tag.offset, tag.key, tag.value, tag.srcid
        (10, freq, 9.15e+08, me)

    The offset has to be an int, and key, value and srcid have to be PMTs:
    Python values are not converted here (gr.tag_t(10, "freq", 915e6)
    converts them, as do add_item_tag() and add_tag() of a block). An
    element of another type is not
    used, and that field of the tag keeps its default, which is 0 for the
    offset, the null PMT for key and value and pmt.PMT_F for the srcid.
    None is returned if no element could be used, and for a list or tuple
    of another length.

        >>> tag = gr.python_to_tag((10, "freq", 915e6))
        >>> tag.offset, tag.key, tag.value
        (10, (), ())
        >>> gr.python_to_tag(("10", "freq", 915e6)) is None
        True
        >>> gr.python_to_tag((10, pmt.intern("freq"))) is None
        True

    A block puts the tag on its output with self.add_item_tag(which_output, tag),
    or without making a gr.tag_t with self.add_item_tag(which_output, offset,
    "freq", 915e6) and, in work(), self.add_tag(which_output, index, "freq", 915e6).
    """
    good = False
    tag = gr.tag_t()
    if(type(tag_struct) == dict):
        if('offset' in tag_struct):
            if(isinstance(tag_struct['offset'], int)):
                tag.offset = tag_struct['offset']
                good = True

        if('key' in tag_struct):
            if(isinstance(tag_struct['key'], pmt.pmt_base)):
                tag.key = tag_struct['key']
                good = True

        if('value' in tag_struct):
            if(isinstance(tag_struct['value'], pmt.pmt_base)):
                tag.value = tag_struct['value']
                good = True

        if('srcid' in tag_struct):
            if(isinstance(tag_struct['srcid'], pmt.pmt_base)):
                tag.srcid = tag_struct['srcid']
                good = True

    elif(type(tag_struct) == list or type(tag_struct) == tuple):
        if(len(tag_struct) == 4):
            if(isinstance(tag_struct[0], int)):
                tag.offset = tag_struct[0]
                good = True

            if(isinstance(tag_struct[1], pmt.pmt_base)):
                tag.key = tag_struct[1]
                good = True

            if(isinstance(tag_struct[2], pmt.pmt_base)):
                tag.value = tag_struct[2]
                good = True

            if(isinstance(tag_struct[3], pmt.pmt_base)):
                tag.srcid = tag_struct[3]
                good = True

        elif(len(tag_struct) == 3):
            if(isinstance(tag_struct[0], int)):
                tag.offset = tag_struct[0]
                good = True

            if(isinstance(tag_struct[1], pmt.pmt_base)):
                tag.key = tag_struct[1]
                good = True

            if(isinstance(tag_struct[2], pmt.pmt_base)):
                tag.value = tag_struct[2]
                good = True

            tag.srcid = pmt.PMT_F

    if(good):
        return tag
    else:
        return None


# ---------------------------------------------------------------------------
# Python values in tags
#
# The key, value and srcid of a gr.tag_t are PMTs, and reading them gives
# PMTs. They may be given as Python values, though, which are converted as
# pmt.to_pmt() does:
#
#     tag = gr.tag_t(offset=10, key='rx_freq', value=915e6)
#     tag.value = {'freq': 915e6, 'gain': 10}
#
# What is added here is only tried where the tag_t of the C++ library
# rejects what it is given with a TypeError: tag_t(), tag_t(other_tag) and
# assigning a PMT, or None, do what they always did.
#
# A tag is a value (this is in bindings/tags_python.cc): tags are equal if
# they have the same offset and keys, values and srcids that are pmt.equal(),
# they are hashed by their offset, and they unpack into their four fields:
#
#     gr.tag_t(10, 'rx_freq', 915e6) == gr.tag_t(10, 'rx_freq', 915e6)
#     offset, key, value, srcid = tag
#
# Tags are ordered by their offset alone, as they always were, so that ==
# is stricter than the ordering: of two tags at the same offset neither is
# less than the other, and they are equal only if the other fields are.
# ---------------------------------------------------------------------------

_TAG_FIELDS = ('offset', 'key', 'value', 'srcid')
_tag_init = gr.tag_t.__init__
_tag_set = {name: getattr(gr.tag_t, name).fset for name in _TAG_FIELDS}


def _tag_field_setter(name):
    native = _tag_set[name]

    def setter(self, value):
        # a PMT, and None, are what was always taken
        if not (isinstance(value, pmt.pmt_base) or value is None):
            try:
                value = pmt.to_pmt(value)
            except (ValueError, TypeError, OverflowError):
                # no PMT for it: the TypeError for the value as given
                pass
        return native(self, value)
    return setter


def _tag_fields(args, kwargs):
    """
    The fields of a tag given as arguments of gr.tag_t(), by name; None if
    the arguments are not (offset, key, value, srcid), all of them optional.
    """
    if len(args) > len(_TAG_FIELDS) or not set(kwargs) <= set(_TAG_FIELDS[len(args):]):
        return None
    fields = dict(zip(_TAG_FIELDS, args))
    fields.update(kwargs)
    key = fields.get('key')
    if isinstance(key, _tag_keys.tag_key):
        # a key that says what the value is: the value is checked
        fields['key'] = key.symbol
        if 'value' in fields:
            try:
                fields['value'] = key.to_pmt(fields['value'])
            except TypeError as e:
                raise TypeError("tag_t(): %s" % e) from None
    for name, value in fields.items():
        if name == 'offset':
            continue
        if value is None:
            raise TypeError("tag_t(): the %s of a tag can't be None; use pmt.PMT_NIL "
                            "for the null PMT" % name)
        elif not isinstance(value, pmt.pmt_base):
            try:
                fields[name] = pmt.to_pmt(value)
            except (ValueError, TypeError, OverflowError):
                raise TypeError("tag_t(): the %s of a tag is a PMT or a Python value that "
                                "pmt.to_pmt() converts, not %r" % (name, value)) from None
    return fields


def _tag_t_init(self, *args, **kwargs):
    """
    gr.tag_t() makes a tag with offset 0, the null PMT as its key and its
    value and pmt.PMT_F as its srcid; gr.tag_t(other_tag) makes a copy of
    another tag.

    gr.tag_t(offset, key, value, srcid) sets these, where each is optional
    and may be given by name. Key, value and srcid are PMTs or Python values,
    which are converted as pmt.to_pmt() does:

        tag = gr.tag_t(offset=10, key='rx_freq', value=915e6)

    The key may be a gr.tag_key. The value is then converted as the type of
    the key says, and one of another type is a TypeError:

        tag = gr.tag_t(offset=10, key=gr.tag_keys.RX_FREQ, value=915e6)

    Tags are equal if their offsets are the same and their keys, values and
    srcids are equal as pmt.equal() has it; they are hashed by their offset.
    They are ordered (<, sorted(), min(), max()) by their offset alone, so
    that tags which are neither less nor greater than each other need not be
    equal. A tag unpacks into its fields:

        offset, key, value, srcid = tag
    """
    # no arguments, or a tag to copy, are what was always taken
    if not (args or kwargs) or 'rhs' in kwargs or (
            len(args) == 1 and isinstance(args[0], gr.tag_t)):
        return _tag_init(self, *args, **kwargs)
    fields = _tag_fields(args, kwargs)
    if fields is None:
        # not what a tag is made of: the TypeError for the arguments as given
        return _tag_init(self, *args, **kwargs)
    _tag_init(self)
    for name, value in fields.items():
        try:
            _tag_set[name](self, value)
        except TypeError:
            raise TypeError("tag_t(): the offset of a tag is an integer from 0 to "
                            "2**64 - 1, not %r" % (value,)) from None


def _tag_t_repr(self):
    return "<gr.tag_t offset=%d key=%s value=%s srcid=%s>" % (
        self.offset, self.key, self.value, self.srcid)


def _extend_tag_t(tag_t):
    for name in ('key', 'value', 'srcid'):
        setattr(tag_t, name, property(
            getattr(tag_t, name).fget, _tag_field_setter(name),
            doc="The %s of the tag: a PMT. It may be assigned a Python value, which is "
                "converted as pmt.to_pmt() does." % name))
    _tag_t_init.__name__ = '__init__'
    _tag_t_repr.__name__ = '__repr__'
    tag_t.__init__ = _tag_t_init
    tag_t.__repr__ = _tag_t_repr


_extend_tag_t(gr.tag_t)
