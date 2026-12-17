#
# Copyright 2026 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Python values as arguments of the methods of blocks.

The methods of blocks that deal with messages and stream tags take PMTs: the
name of a message port is a symbol, and a message, the key and the value of
a tag are PMTs of any kind.

    self.message_port_register_out(pmt.intern('out'))
    self.message_port_pub(pmt.intern('out'), pmt.to_pmt({'freq': 915e6}))
    self.add_item_tag(0, offset, pmt.intern('rx_freq'), pmt.from_double(915e6))

The methods listed in ``ACCEPTING_PYTHON`` are wrapped here, for the blocks
written in Python as for those of the C++ library. They also take a str for
the name of a message port or the key of a tag, and any Python value that
``pmt.to_pmt()`` converts for a message and for the value and the srcid of a
tag:

    self.message_port_register_out('out')
    self.message_port_pub('out', {'freq': 915e6})
    self.add_item_tag(0, offset, 'rx_freq', 915e6)

PMTs are passed on as they are, so that calls with PMTs do what they always
did. Arguments that are no PMTs were rejected with a TypeError; those that
can't be converted still are.

None is not converted: write ``pmt.PMT_NIL`` for the null PMT.

The key of a tag may also be a ``gr.tag_key``, which says what type the
value of the tag has. Where there is a value, in ``add_item_tag()``, it is
checked and converted as the key says, and is a TypeError if it is of
another type:

    self.add_item_tag(0, offset, gr.tag_keys.RX_FREQ, 915e6)
    self.get_tags_in_range(0, start, end, gr.tag_keys.RX_FREQ)

    >>> import pmt
    >>> from gnuradio import gr
    >>> blk = gr.msg_block("demo")
    >>> blk.message_port_register_in("in")
    >>> blk.message_port_register_out(pmt.intern("out"))        # as before
    >>> blk.has_msg_port("in"), blk.has_msg_port("out"), blk.has_msg_port("other")
    (True, True, False)
    >>> blk.to_basic_block()._post("in", {"freq": 915e6})
    >>> blk.nmsgs("in")
    1
    >>> blk.delete_head_nowait("in")
    ((freq . 9.15e+08))
    >>> blk.message_port_pub("out", None)
    Traceback (most recent call last):
        ...
    TypeError: message_port_pub(): None is not a PMT; use pmt.PMT_NIL for the null PMT
    >>> gr.block_methods.ACCEPTING_PYTHON["basic_block"]["message_port_pub"]
    (('port_id', 'msg'), {'port_id': 'name', 'msg': 'value'})
"""

import pmt

from . import gr_python
from .tag_keys import tag_key as _tag_key

_NAME = 'name'      # a str is made a symbol: names of message ports, keys of tags
_VALUE = 'value'    # any Python value is converted: messages, values of tags

# class -> method -> (its parameters, those that may be given as Python values)
#
# The parameters are those of the overload that takes the most; where a method
# has no names for them, they are given in brackets.
ACCEPTING_PYTHON = {
    'msg_accepter': {
        'post': (('which_port', 'msg'), {'which_port': _NAME, 'msg': _VALUE}),
    },
    'basic_block': {
        'message_port_register_in': (('port_id',), {'port_id': _NAME}),
        'message_port_register_out': (('port_id',), {'port_id': _NAME}),
        'message_port_pub': (('port_id', 'msg'), {'port_id': _NAME, 'msg': _VALUE}),
        'message_port_sub': (('port_id', 'target'), {'port_id': _NAME}),
        'message_port_unsub': (('port_id', 'target'), {'port_id': _NAME}),
        'message_port_is_hier': (('port_id',), {'port_id': _NAME}),
        'message_port_is_hier_in': (('port_id',), {'port_id': _NAME}),
        'message_port_is_hier_out': (('port_id',), {'port_id': _NAME}),
        '_post': (('which_port', 'msg'), {'which_port': _NAME, 'msg': _VALUE}),
        'empty_p': (('which_port',), {'which_port': _NAME}),
        'empty_handled_p': (('which_port',), {'which_port': _NAME}),
        'nmsgs': (('which_port',), {'which_port': _NAME}),
        'insert_tail': (('which_port', 'msg'), {'which_port': _NAME, 'msg': _VALUE}),
        'delete_head_nowait': (('which_port',), {'which_port': _NAME}),
        'has_msg_port': (('which_port',), {'which_port': _NAME}),
    },
    'block_gateway': {
        'add_item_tag': (('which_output', 'abs_offset', 'key', 'value', 'srcid'),
                         {'key': _NAME, 'value': _VALUE, 'srcid': _VALUE}),
        'get_tags_in_range': (('which_input', 'abs_start', 'abs_end', 'key'), {'key': _NAME}),
        'get_tags_in_window': (('which_input', 'rel_start', 'rel_end', 'key'), {'key': _NAME}),
        'get_first_tag_in_range': (('[which_input]', '[start]', '[end]', '[key]'),
                                   {'[key]': _NAME}),
        'set_msg_handler_pybind': (('which_port', 'handler_name'), {'which_port': _NAME}),
    },
}

_NOTE = """

Arguments that are PMTs may also be Python values: a str for the name of a
message port or the key of a tag (%s), and any value other than None that
pmt.to_pmt() converts for a message, the value or the srcid of a tag (%s).
"""


def _to_pmt(kind, value):
    """ The PMT for an argument; the argument itself if there is none """
    if kind is _NAME:
        return pmt.intern(value) if isinstance(value, str) else value
    try:
        return pmt.to_pmt(value)
    except (ValueError, TypeError, OverflowError):
        return value


def _with_tag_key(block, name, key_at, value_at, args, kwargs):
    """
    The arguments of a call that has a gr.tag_key as the key of a tag, with
    the symbol in its place and the value as the key converts it; None if
    the key is no gr.tag_key.
    """
    key = args[key_at] if key_at < len(args) else kwargs.get('key')
    if not isinstance(key, _tag_key):
        return None
    args = list(args)
    kwargs = dict(kwargs)

    def replace(at, param, value):
        if at < len(args):
            args[at] = value
        else:
            kwargs[param] = value

    replace(key_at, 'key', key.symbol)
    if value_at is not None and (value_at < len(args) or 'value' in kwargs):
        value = args[value_at] if value_at < len(args) else kwargs['value']
        try:
            replace(value_at, 'value', key.to_pmt(value))
        except TypeError as e:
            raise TypeError("%s(): block %r: %s" % (name, block.name(), e)) from None
    return args, kwargs


def _accept_python(method, name, params, kinds):
    by_position = tuple((i, kinds[p]) for i, p in enumerate(params) if p in kinds)
    by_name = {p: kind for p, kind in kinds.items() if not p.startswith('[')}
    pmt_base = pmt.pmt_base
    # where the key of a tag is, and its value, if the method has these
    names = [p.strip('[]') for p in params]
    key_at = names.index('key') if 'key' in names else None
    value_at = names.index('value') if 'value' in names else None

    def wrapper(self, *given, **given_kwargs):
        args = given
        kwargs = given_kwargs
        converted = False
        none = False
        for i, kind in by_position:
            if i >= len(args):
                break
            value = args[i]
            if value is None:
                none = True
            elif not isinstance(value, pmt_base):
                value = _to_pmt(kind, value)
                if value is not args[i]:
                    if not converted:
                        args = list(args)
                        converted = True
                    args[i] = value
        if kwargs:
            for key, value in kwargs.items():
                kind = by_name.get(key)
                if kind is None:
                    continue
                if value is None:
                    none = True
                elif not isinstance(value, pmt_base):
                    value = _to_pmt(kind, value)
                    if value is not kwargs[key]:
                        if not converted:
                            kwargs = dict(kwargs)
                        converted = True
                        kwargs[key] = value
        if converted and none:
            # this was a TypeError, and does not become a call without a PMT
            raise TypeError("%s(): None is not a PMT; use pmt.PMT_NIL for the null PMT" % name)
        try:
            return method(self, *args, **kwargs)
        except TypeError:
            # only looked at once the call was rejected: a gr.tag_key as the key
            if key_at is None:
                raise
            call = _with_tag_key(self, name, key_at, value_at, given, given_kwargs)
            if call is None:
                raise
        return wrapper(self, *call[0], **call[1])

    wrapper.__name__ = name
    wrapper.__qualname__ = name
    wrapper.__doc__ = (method.__doc__ or '').rstrip() + _NOTE % (
        ', '.join(p.strip('[]') for p in params if kinds.get(p) is _NAME) or 'none here',
        ', '.join(p.strip('[]') for p in params if kinds.get(p) is _VALUE) or 'none here')
    return wrapper


def _extend(module):
    for class_name, methods in ACCEPTING_PYTHON.items():
        cls = getattr(module, class_name)
        for name, (params, kinds) in methods.items():
            # the method of this class, not one it inherits
            setattr(cls, name, _accept_python(cls.__dict__[name], name, params, kinds))


_extend(gr_python)
