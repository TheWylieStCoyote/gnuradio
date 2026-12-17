#
# Copyright 2026 Wylie Standage-Beier
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
The stream tags that a block written in Python says it emits and needs.

The stream ports of a block have types; the tags it writes and the tags it
reads were not said anywhere. A block written in Python can say them:

    class burst(gr.sync_block):
        def __init__(self):
            gr.sync_block.__init__(
                self, "burst", in_sig=[np.complex64], out_sig=[np.complex64],
                in_tags={'packet_len': int}, out_tags={'burst_start': bool})

in_tags and out_tags are a mapping of the name of a key to the type of its
value, or a list of gr.tag_key, such as [gr.tag_keys.PACKET_LEN]. That is
for all the inputs, or outputs; a mapping of the number of a port to such
declarations says them for each port, and nothing for a port it leaves out:

    out_tags={0: {'burst_start': bool}, 1: [gr.tag_keys.RX_TIME]}

A block that was given out_tags adds only what it declared: add_tag() and
add_item_tag() with another key are a ValueError, with a value of another
type a TypeError. The tags that the scheduler copies from the inputs are
not the block's own, and are not looked at. A block that was given in_tags
is given the values as the types say: self.tags(0, key='packet_len') is as
self.tags(0, key=gr.tag_key('packet_len', int)). Tags that the block may
read, but does not need, are gr.optional_tag(key).

    gr.tag_info(blk)            # what a block declared; of any block
    gr.check_tags(tb)           # what is needed and emitted by no block

A block that was given neither, and so every block of the C++ library, is
not known to emit or need anything, and nothing about it is checked.

A source that says it emits no tags, a block that needs the tag
'packet_len' and marks the long packets, and what gr.check_tags() makes of
the two:

    >>> import numpy
    >>> from gnuradio import gr, gr_unittest
    >>> class zeros(gr.sync_block):
    ...     def __init__(self):
    ...         gr.sync_block.__init__(self, "zeros", None, [numpy.uint8], out_tags=[])
    ...     def work(self, input_items, output_items):
    ...         return -1
    >>> class mark_long(gr.sync_block):
    ...     def __init__(self):
    ...         gr.sync_block.__init__(self, "mark_long", [numpy.uint8], [numpy.uint8],
    ...                                in_tags={'packet_len': int}, out_tags={'long': bool})
    ...     def work(self, input_items, output_items):
    ...         for tag in self.tags(0, key='packet_len'):      # the values are ints
    ...             if tag.value > 2:
    ...                 self.add_tag(0, tag.index, 'long', True)
    ...         output_items[0][:] = input_items[0]
    ...         return len(output_items[0])
    >>> src, blk = zeros(), mark_long()
    >>> gr.tag_info(blk)
    <gr.tag_info of 'mark_long': needs [packet_len: int], emits [long: bool]>
    >>> tb = gr.top_block()
    >>> tb.connect(src, blk)
    >>> gr.check_tags(tb)       # doctest: +NORMALIZE_WHITESPACE
    [<gr.check_tags(): block 'mark_long' needs a tag 'packet_len' (int) at input 0,
    and no block upstream emits it>]
    >>> result = gr_unittest.run_block(mark_long(), numpy.arange(5, dtype=numpy.uint8),
    ...                                in_tags=[(0, 'packet_len', 2), (2, 'packet_len', 3)], tags=True)
    >>> sorted((tag.offset, str(tag.key), str(tag.value)) for tag in result.tags)
    [(0, 'packet_len', '2'), (2, 'long', '#t'), (2, 'packet_len', '3')]
    >>> blk.add_item_tag(0, 0, 'other', 1)      # doctest: +NORMALIZE_WHITESPACE
    Traceback (most recent call last):
        ...
    ValueError: add_item_tag(): block 'mark_long', output 0: a tag 'other' is not
    among the tags that the block declared for this output with out_tags: 'long'
"""

import re as _re
import typing as _typing
import weakref as _weakref

import numpy as _numpy
import pmt as _pmt

from . import gr_python as _gr
from . import _tag_types
from .tag_keys import tag_key as _tag_key

__all__ = ['optional_tag', 'tag_info', 'check_tags']


class optional_tag(object):
    """
    In the in_tags of a block: a tag that the block reads if it is there,
    and can do without. gr.check_tags() does not ask for a block that emits
    it.

        in_tags=[gr.tag_keys.PACKET_LEN, gr.optional_tag(gr.tag_keys.RX_TIME)]
        in_tags=[gr.optional_tag('rx_freq', float)]

    Args:
        key: a gr.tag_key, or the name of a key
        type: the type of the value, if key is a name

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> gr.optional_tag('rx_freq', float)
        gr.optional_tag(gr.tag_key('rx_freq', float))
        >>> gr.optional_tag(gr.tag_keys.RX_TIME).key
        gr.tag_key('rx_time', gr.time_tag)
        >>> blk = demo("demo", [numpy.float32], None, in_tags=[gr.optional_tag('rx_freq', float)])
        >>> gr.tag_info(blk).needs
        (<tag 'rx_freq' at all inputs: float, optional>,)
    """

    __slots__ = ('key',)

    def __init__(self, key, type=None):
        """
        key: a gr.tag_key, or the name of a key with its type. A TypeError
        for what is neither, and for a gr.tag_key given another type.
        """
        if isinstance(key, _tag_key):
            if type is not None and type is not key.type:
                raise TypeError("gr.optional_tag(): %r has its type" % (key,))
        elif isinstance(key, str):
            key = _tag_key(key, type) if type is not None else _tag_key(key)
        else:
            raise TypeError("gr.optional_tag(): a gr.tag_key or the name of a key, not %r" % (key,))
        self.key = key

    def __repr__(self):
        """ As it is written: gr.optional_tag(gr.tag_key('rx_freq', float)). """
        return "gr.optional_tag(%r)" % (self.key,)


class declared_tag(object):
    """
    A tag that a block declared: one of gr.tag_info(block).emits or .needs.

      key       --> the gr.tag_key
      name      --> the name of the key
      type      --> the type of the value
      port      --> the number of the output, or input; None for all of them
      direction --> 'out' for a tag the block emits, 'in' for one it needs
      required  --> for a tag it needs: False if it was a gr.optional_tag

    They can't be changed, and two are equal if all of these are.

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> blk = demo("demo", None, [numpy.float32, numpy.float32], out_tags={1: {'peak': float}})
        >>> tag = gr.tag_info(blk).emits[0]
        >>> tag
        <tag 'peak' on output 1: float>
        >>> tag.key, tag.name, tag.type, tag.port, tag.direction, tag.required
        (gr.tag_key('peak', float), 'peak', <class 'float'>, 1, 'out', True)
        >>> tag == gr.tag_info(blk).emits_on(1)['peak']
        True
    """

    __slots__ = ('_key', '_port', '_direction', '_required')

    def __init__(self, key, port, direction, required=True):
        """
        Made by the constructor of a block from its in_tags and out_tags,
        not by user code.
        """
        set_field = object.__setattr__
        set_field(self, '_key', key)
        set_field(self, '_port', port)
        set_field(self, '_direction', direction)
        set_field(self, '_required', required)

    key = property(lambda self: self._key, doc="The gr.tag_key.")
    name = property(lambda self: self._key.name, doc="The name of the key.")
    type = property(lambda self: self._key.type, doc="The type of the value.")
    port = property(lambda self: self._port, doc="The number of the port; None for all.")
    direction = property(lambda self: self._direction, doc="'out' if emitted, 'in' if needed.")
    required = property(lambda self: self._required, doc="False for a gr.optional_tag.")

    def __setattr__(self, name, value):
        """ An AttributeError: a declared tag can't be changed. """
        raise AttributeError("a declared tag can't be changed")

    def __eq__(self, other):
        """ Equal if key, port, direction and required are. """
        if isinstance(other, declared_tag):
            return self._fields() == other._fields()
        return NotImplemented

    def __hash__(self):
        """ By key, port, direction and required, as ==. """
        return hash(self._fields())

    def _fields(self):
        return (self._key, self._port, self._direction, self._required)

    def __repr__(self):
        """ The name, the port and the type: <tag 'peak' on output 1: float>. """
        return "<tag %r %s %s: %s%s>" % (
            self._key.name, 'on' if self._direction == 'out' else 'at',
            ('all %sputs' if self._port is None else '%sput %d') % (
                (self._direction,) if self._port is None else (self._direction, self._port)),
            self._key._codec.name, '' if self._required else ', optional')


class _port_tags(object):
    """ What was declared for the inputs, or for the outputs, of a block """

    __slots__ = ('direction', 'default', 'ports')

    def __init__(self, direction, default, ports):
        self.direction = direction
        self.default = default      # {name: declared_tag}, of the ports not in ports
        self.ports = ports          # {port: {name: declared_tag}}

    def on(self, port):
        """ {name: declared_tag} of a port """
        return self.ports.get(port, self.default)

    def all(self):
        found = list(self.default.values())
        for port in sorted(self.ports):
            found += self.ports[port].values()
        return tuple(found)

    def typed(self, port, key):
        """ For tags(): the gr.tag_key declared for a key given as a str; else the key """
        if isinstance(key, str):
            found = self.on(port).get(key)
            if found is not None:
                return found._key
        return key

    def checked(self, block, port, key, what):
        """
        For add_tag(): the gr.tag_key that was declared for the key, which
        is a str, a symbol or a gr.tag_key. A ValueError if none was, a
        TypeError if the key is a gr.tag_key of another type.
        """
        if isinstance(key, _tag_key):
            name = key._name
        elif isinstance(key, str):
            name = key
        elif isinstance(key, _pmt.pmt_base) and _pmt.is_symbol(key):
            name = _pmt.symbol_to_string(key)
        else:
            # no key: the TypeError for it
            return key
        declared = self.on(port)
        found = declared.get(name)
        if found is None:
            raise ValueError(
                "%s(): block %r, output %d: a tag %r is not among the tags that the block "
                "declared for this output with out_tags: %s" % (
                    what, block.name(), port, name,
                    ', '.join(repr(n) for n in declared) or 'none'))
        if isinstance(key, _tag_key) and key != found._key:
            raise TypeError(
                "%s(): block %r, output %d: the value of a tag %r was declared with out_tags "
                "to be %s, and the key given says %s" % (
                    what, block.name(), port, name, found._key._codec.name, key._codec.name))
        return found._key


def _declarations(what, given, direction, port):
    """ {name: declared_tag} of a mapping name -> type, or of a list of keys """
    found = {}
    if isinstance(given, dict):
        items = []
        for name, tp in given.items():
            if not isinstance(name, str):
                raise TypeError("%s: the name of a key is a str, not %r" % (what, name))
            if isinstance(tp, optional_tag) or isinstance(tp, _tag_key):
                raise TypeError("%s: %r is given a type, not %r; or give a list of keys" % (
                    what, name, tp))
            try:
                items.append(_tag_key(name, tp))
            except TypeError as e:
                raise TypeError("%s: %s" % (what, e)) from None
    elif isinstance(given, (list, tuple, set, frozenset)):
        items = given
    elif isinstance(given, (_tag_key, optional_tag)):
        items = [given]
    else:
        raise TypeError("%s is a mapping of names to types or a list of gr.tag_key, not %r" % (
            what, given))
    for item in items:
        required = True
        if isinstance(item, optional_tag):
            if direction == 'out':
                raise TypeError("%s: gr.optional_tag() is for in_tags; a tag in out_tags is one "
                                "that the block may emit" % what)
            item, required = item.key, False
        if not isinstance(item, _tag_key):
            raise TypeError("%s: a list of gr.tag_key, not of %r" % (what, item))
        other = found.get(item._name)
        if other is not None and other._key != item:
            raise TypeError("%s: the tag %r is declared as %s and as %s" % (
                what, item._name, other._key._codec.name, item._codec.name))
        found[item._name] = declared_tag(item, port, direction, required)
    return found


def _declare(what, given, direction):
    """ The _port_tags for in_tags or out_tags as they were given; None for None """
    if given is None:
        return None
    if isinstance(given, dict) and given and all(
            isinstance(port, int) and not isinstance(port, bool) for port in given):
        ports = {}
        for port, declared in given.items():
            if port < 0:
                raise ValueError("%s: there is no %sput %d" % (what, direction, port))
            ports[port] = _declarations("%s[%d]" % (what, port), declared, direction, port)
        return _port_tags(direction, {}, ports)
    return _port_tags(direction, _declarations(what, given, direction, None), {})


# The blocks that declared tags, to find them by their alias in the list of
# edges of a flowgraph
_declaring = _weakref.WeakSet()


def _declare_block(block, in_tags, out_tags):
    """ For the constructor of a block written in Python """
    block._in_tags = _declare('in_tags', in_tags, 'in')
    block._out_tags = _declare('out_tags', out_tags, 'out')
    if out_tags is not None:
        # only for a block that declares: add_item_tag() of the others stays
        # that of the C++ library
        ref = _weakref.ref(block)
        block.add_item_tag = lambda *args, **kwargs: _add_item_tag(ref(), *args, **kwargs)
    if in_tags is not None or out_tags is not None:
        _declaring.add(block)


def _declare_length_tag(block, name):
    """
    For a tagged stream block that declared tags: it needs the length tag
    at its inputs and puts it on its outputs, whether it says so or not.
    What the block itself declared for that key is kept.
    """
    key = _tag_key(name, int)
    for tags in (block._in_tags, block._out_tags):
        if tags is None:
            continue
        tags.default.setdefault(name, declared_tag(key, None, tags.direction))
        for port, declared in tags.ports.items():
            declared.setdefault(name, declared_tag(key, port, tags.direction))


def _add_item_tag(block, *args, **kwargs):
    """ add_item_tag() of a block that was given out_tags """
    gateway = block.gateway
    names = ('which_output', 'abs_offset', 'key', 'value', 'srcid')
    call = dict(zip(names, args))
    call.update(kwargs)
    port = call.get('which_output')
    declared = block._out_tags
    if len(args) == 2 and not kwargs and hasattr(args[1], 'key') and hasattr(args[1], 'value'):
        # (which_output, tag)
        tag = args[1]
        key = declared.checked(block, port, tag.key, 'add_item_tag')
        if isinstance(key, _tag_key):
            try:
                key._codec.decode(tag.value)
            except _tag_types.Mismatch:
                raise TypeError("add_item_tag(): block %r, output %d: %s" % (
                    block.name(), port, key._mismatch(tag.value))) from None
        return gateway.add_item_tag(*args)
    if len(args) > len(names) or 'key' not in call or 'value' not in call or not isinstance(port, int):
        # not a call of add_item_tag(): the TypeError for it
        return gateway.add_item_tag(*args, **kwargs)
    key = declared.checked(block, port, call['key'], 'add_item_tag')
    if isinstance(key, _tag_key):
        try:
            call['value'] = key.to_pmt(call['value'])
        except TypeError as e:
            raise TypeError("add_item_tag(): block %r, output %d: %s" % (
                block.name(), port, e)) from None
        call['key'] = key._symbol
    return gateway.add_item_tag(**call)


# ---------------------------------------------------------------------------
# what a block declared
# ---------------------------------------------------------------------------

class block_tag_info(object):
    """
    The stream tags that a block declared: what gr.tag_info(block) gives.

      emits    --> the tags it emits, a tuple of declared tags; None if the
                   block did not say (out_tags)
      needs    --> the tags it needs, likewise (in_tags)
      declared --> whether it said either

    emits_on(port) and needs_on(port) are those of one port, by the name of
    the key: a dict; None if the block did not say.

    A declared tag has key, name, type, port (None: all ports), direction
    and required.

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> blk = demo("demo", [numpy.float32], [numpy.float32], out_tags={'peak': float})
        >>> info = gr.tag_info(blk)
        >>> info
        <gr.tag_info of 'demo': needs unknown, emits [peak: float]>
        >>> info.declared, bool(info), info.needs, info.emits
        (True, True, None, (<tag 'peak' on all outputs: float>,))
        >>> info.emits_on(0), info.needs_on(0)
        ({'peak': <tag 'peak' on all outputs: float>}, None)
        >>> bool(gr.tag_info(gr.top_block()))
        False
    """

    __slots__ = ('_block', '_emits', '_needs')

    def __init__(self, block, needs, emits):
        """ Made by gr.tag_info(), not by user code. """
        set_field = object.__setattr__
        set_field(self, '_block', block)
        set_field(self, '_needs', needs)
        set_field(self, '_emits', emits)

    emits = property(lambda self: None if self._emits is None else self._emits.all(),
                     doc="The tags the block emits; None if it did not say.")
    needs = property(lambda self: None if self._needs is None else self._needs.all(),
                     doc="The tags the block needs; None if it did not say.")
    declared = property(lambda self: self._emits is not None or self._needs is not None,
                        doc="Whether the block said what it emits or what it needs.")

    def emits_on(self, port):
        """ {name: declared tag} of the tags emitted on an output; None if not said """
        return None if self._emits is None else dict(self._emits.on(port))

    def needs_on(self, port):
        """ {name: declared tag} of the tags needed at an input; None if not said """
        return None if self._needs is None else dict(self._needs.on(port))

    def __setattr__(self, name, value):
        """ An AttributeError: it can't be changed. """
        raise AttributeError("gr.tag_info() of a block can't be changed")

    def __bool__(self):
        """ Whether the block declared anything: declared. """
        return self.declared

    def __repr__(self):
        """ The block, what it needs and what it emits; 'unknown' for what it did not say. """
        def written(decls):
            return 'unknown' if decls is None else '[%s]' % ', '.join(
                '%s%s: %s%s' % (
                    '' if d.port is None else '%d: ' % d.port, d.name, d.key._codec.name,
                    '' if d.required else ' (optional)') for d in decls)
        return "<gr.tag_info of %s: needs %s, emits %s>" % (
            self._block, written(self.needs), written(self.emits))


def _name_of(block):
    try:
        return repr(block.name())
    except Exception:
        return repr(block)


def tag_info(block):
    """
    The stream tags that a block declared with in_tags and out_tags.

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> blk = demo("burst", [numpy.complex64], [numpy.complex64],
        ...             in_tags={'packet_len': int}, out_tags={'burst_start': bool})
        >>> info = gr.tag_info(blk)
        >>> info
        <gr.tag_info of 'burst': needs [packet_len: int], emits [burst_start: bool]>
        >>> info.emits
        (<tag 'burst_start' on all outputs: bool>,)
        >>> info.emits[0].key
        gr.tag_key('burst_start', bool)
        >>> info.needs_on(0)['packet_len'].type
        <class 'int'>

    emits and needs are None for a block that did not say: it is not known
    what it emits or needs. That is so for every block of the C++ library
    and for hierarchical blocks. An empty tuple is a block that said it
    emits, or needs, nothing.

        >>> gr.tag_info(demo("plain", [numpy.float32], None))
        <gr.tag_info of 'plain': needs unknown, emits unknown>
        >>> gr.tag_info(demo("quiet", None, [numpy.float32], out_tags=[])).emits
        ()

    A gr.tagged_stream_block that declares tags also declares its length
    tag, see there.
    """
    needs = emits = None
    if hasattr(type(block), '_in_tags') and hasattr(type(block), '_out_tags'):
        # a block written in Python
        needs = block._in_tags
        emits = block._out_tags
    return block_tag_info(_name_of(block), needs, emits)


# ---------------------------------------------------------------------------
# the check of a flowgraph
# ---------------------------------------------------------------------------

class tag_finding(object):
    """
    What gr.check_tags() found: a tag that a block needs and no block
    emits, or one that is emitted with another type than it is needed with.

      kind        --> 'missing' or 'type'
      block, port --> the block that needs the tag, and its input
      key         --> the gr.tag_key it needs
      source, source_port, source_key
                  --> for 'type': the block that emits the tag, its output
                      and the gr.tag_key it emits
      message     --> all of that in words; also str() of the finding

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> src = demo("src", None, [numpy.float32], out_tags={'peak': str})
        >>> snk = demo("snk", [numpy.float32], None, in_tags={'peak': float})
        >>> finding, = gr.check_tags(connections=[(src, snk)])
        >>> finding.kind, finding.block is snk, finding.port, finding.key
        ('type', True, 0, gr.tag_key('peak', float))
        >>> finding.source is src, finding.source_port, finding.source_key
        (True, 0, gr.tag_key('peak', str))
        >>> print(finding)
        block 'snk' needs a tag 'peak' to be float at input 0, and block 'src' emits it as str on output 0
    """

    __slots__ = ('kind', 'block', 'port', 'key', 'source', 'source_port', 'source_key', 'message')

    def __init__(self, kind, block, port, key, source=None, source_port=None, source_key=None):
        """ Made by gr.check_tags(), not by user code. """
        self.kind = kind
        self.block = block
        self.port = port
        self.key = key
        self.source = source
        self.source_port = source_port
        self.source_key = source_key
        if kind == 'missing':
            self.message = (
                "block %s needs a tag %r (%s) at input %d, and no block upstream emits it" % (
                    _name_of(block), key.name, key._codec.name, port))
        else:
            self.message = (
                "block %s needs a tag %r to be %s at input %d, and block %s emits it as %s on "
                "output %d" % (_name_of(block), key.name, key._codec.name, port,
                               _name_of(source), source_key._codec.name, source_port))

    def __str__(self):
        """ The finding in words: message. """
        return self.message

    def __repr__(self):
        """ <gr.check_tags(): the finding in words>. """
        return "<gr.check_tags(): %s>" % self.message


_EDGE = _re.compile(r'^(.*):(\d+)->(.*):(\d+)$')

# what a value written as the first is also read as
_READ_AS = {int: (float, complex), float: (complex,)}


def _plain(tp):
    """ int for the numpy integer types, float and complex for those of numpy """
    if isinstance(tp, type):
        for plain, of_numpy in ((int, _numpy.integer), (float, _numpy.floating),
                                (complex, _numpy.complexfloating)):
            if issubclass(tp, of_numpy):
                return plain
    return tp


def _fits(emitted, needed):
    """ Whether a tag emitted with one key can be read with another """
    if emitted._codec is needed._codec:
        return True
    for key in (emitted, needed):
        if key._codec is _tag_types.codec(_typing.Any) or key.type is _pmt.pmt_base:
            return True
    emitted, needed = _plain(emitted.type), _plain(needed.type)
    return emitted is needed or needed in _READ_AS.get(emitted, ())


def _endpoint(what):
    """ (block, port) of a block, or of (block, port) """
    if isinstance(what, tuple) and len(what) == 2 and isinstance(what[1], int):
        return what
    return what, 0


def _edges_of(tb):
    """ The stream connections of a flowgraph that was started, by its list of edges """
    text = tb.edge_list()
    if not text:
        raise RuntimeError(
            "gr.check_tags(): the flowgraph has no stream connections made with connect(), and "
            "others are known only after it was started; before, give them: "
            "gr.check_tags(connections=[(src, dst), ...])")
    by_alias = {}
    for block in list(_declaring):
        try:
            alias = block.gateway.alias()
        except Exception:
            continue
        # two blocks of one alias: neither is known to be the one
        by_alias[alias] = None if alias in by_alias else block
    edges = []
    for line in text.splitlines():
        match = _EDGE.match(line)
        if match is None:
            continue
        src, src_port, dst, dst_port = match.groups()
        edges.append((by_alias.get(src) or src, int(src_port), by_alias.get(dst) or dst, int(dst_port)))
    return edges


def _recorded_edges(tb):
    """
    The stream connections of a flowgraph as its connect() recorded them,
    and those of the hierarchical blocks written in Python that it is made
    of, in place of these blocks. None if tb records none.

    A hierarchical block that tells nothing of what is inside, or does not
    tell where one of its ports leads, stays in the list as a block: one
    that has not said what it emits.
    """
    try:
        top = tb.connections()
    except Exception:
        return None
    if not top:
        return None
    # every connection, with the hierarchical block that made it
    raw = []
    inside = {}

    def collect(owner, connections):
        for src, src_port, dst, dst_port in connections:
            raw.append((owner, src, src_port, dst, dst_port))
            for block in (src, dst):
                if block is owner or id(block) in inside:
                    continue
                inside[id(block)] = None
                try:
                    inner = block.connections()
                except Exception:
                    continue    # no hierarchical block written in Python
                if inner:
                    inside[id(block)] = inner
                    collect(block, inner)

    inside[id(tb)] = top
    collect(tb, top)

    def opened(block):
        return inside.get(id(block)) is not None

    def sources(owner, src, src_port, seen):
        """ The outputs of blocks that the output src_port of src, in owner, stands for """
        key = (id(owner), id(src), src_port)
        if key in seen:
            return []
        seen.add(key)
        if src is owner:
            # an input of the hierarchical block: what is connected to it outside
            feeding = [edge for edge in raw
                       if edge[0] is not owner and edge[3] is owner and edge[4] == src_port]
        elif opened(src):
            # an output of a hierarchical block: what is connected to it inside
            feeding = [edge for edge in raw
                       if edge[0] is src and edge[3] is src and edge[4] == src_port]
        else:
            return [(src, src_port)]
        if not feeding:
            # not known where it leads: the hierarchical block, which says nothing
            return [(src, src_port)]
        found = []
        for edge in feeding:
            found += sources(edge[0], edge[1], edge[2], seen)
        return found

    edges = []
    for owner, src, src_port, dst, dst_port in raw:
        if dst is owner or opened(dst):
            continue    # leads on: followed from the blocks at the end
        for block, port in sources(owner, src, src_port, set()):
            edges.append((block, port, dst, dst_port))
    return edges


def check_tags(tb=None, connections=None, raise_errors=False):
    """
    Look for the tags that the blocks of a flowgraph need and that no block
    gives them. Nothing is checked unless this is called.

        >>> class demo(gr.sync_block):
        ...     def work(self, input_items, output_items):
        ...         return -1
        >>> src = demo("src", None, [numpy.complex64], out_tags=[])
        >>> blk = demo("burst", [numpy.complex64], None, in_tags={'packet_len': int})
        >>> tb = gr.top_block()
        >>> tb.connect(src, blk)
        >>> gr.check_tags(tb)       # doctest: +NORMALIZE_WHITESPACE
        [<gr.check_tags(): block 'burst' needs a tag 'packet_len' (int) at input 0, and no
        block upstream emits it>]
        >>> [str(finding) for finding in gr.check_tags(connections=[(src, (blk, 0))])] == [
        ...     str(finding) for finding in gr.check_tags(tb)]
        True
        >>> gr.check_tags(tb, raise_errors=True)        # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
            ...
        ValueError: gr.check_tags(): block 'burst' needs a tag 'packet_len' (int) at
        input 0, and no block upstream emits it

    Args:
        tb: a top block; it need not have been started
        connections: instead, the stream connections: a list of
            (source, destination), each of them a block, for its port 0, or
            (block, port)
        raise_errors: raise a ValueError with the findings, if there are any

    Gives a list of findings, each with kind, block, port, key and message:

      'missing'  a block needs a tag at an input (in_tags), every block
                 upstream of that input has said what it emits (out_tags),
                 and none of them emits it
      'type'     a block upstream emits the tag with a type that it can't
                 be read as: a str where an int is needed. An int is read
                 as a float; typing.Any goes with every type.

    The check only says what it knows. A block upstream that has not said
    what it emits, as all blocks of the C++ library and hierarchical blocks
    given in connections, may emit anything: then nothing is missing. Tags
    go through a block from its inputs as its tag propagation policy says:
    from all of them with TPP_ALL_TO_ALL, from the input of the same number
    with TPP_ONE_TO_ONE, from all of them in a tagged stream block
    (TPP_TSB), from none with TPP_DONT and TPP_CUSTOM, where the
    block adds what it lets through itself, and declares it. Whether a tag
    is on the item where it is needed is not looked at. A gr.optional_tag is
    never missing.

    The connections of a top block are those that tb.connections() lists,
    which connect() recorded, so that the check can be made before the
    flowgraph is started. A hierarchical block written in Python is
    replaced by what it is made of, as its own connections() tells; any
    other hierarchical block is a block that said nothing.

    A top block that was connected in another way, with
    primitive_connect(), lists no connections. The blocks are then found
    by their alias in tb.edge_list(), which is there once the flowgraph
    was started and has hierarchical blocks replaced by what they are made
    of; before, this is a RuntimeError. A block is not found there, and
    taken to be one that said nothing, if another block that declares tags
    has the same alias.
    """
    if (tb is None) == (connections is None):
        raise TypeError("gr.check_tags(): give a top block or connections=[(src, dst), ...]")
    if connections is None:
        edges = _recorded_edges(tb)
        if edges is None:
            edges = _edges_of(tb)
    else:
        edges = []
        for connection in connections:
            if not (isinstance(connection, (tuple, list)) and len(connection) == 2):
                raise TypeError("gr.check_tags(): a connection is (source, destination), "
                                "not %r" % (connection,))
            (src, src_port), (dst, dst_port) = _endpoint(connection[0]), _endpoint(connection[1])
            edges.append((src, src_port, dst, dst_port))

    # (block, input) -> [(block, output)], blocks by identity
    into = {}
    blocks = {}
    for src, src_port, dst, dst_port in edges:
        blocks[_node(src)] = src
        blocks[_node(dst)] = dst
        into.setdefault((_node(dst), dst_port), []).append((src, src_port))

    def inputs_of(block):
        return sorted(port for node, port in into if node == _node(block))

    def emitters(block, port, name, seen):
        """ ([(block, output, key)] that emit the tag upstream, whether all is known) """
        found, known = [], True
        for src, src_port in into.get((_node(block), port), ()):
            if (_node(src), src_port) in seen:
                continue
            seen.add((_node(src), src_port))
            emits = tag_info(src)._emits
            if emits is None:
                known = False
                continue
            declared = emits.on(src_port).get(name)
            if declared is not None:
                found.append((src, src_port, declared.key))
            policy = src.gateway.tag_propagation_policy()
            if policy == _gr.TPP_ALL_TO_ALL or policy == _gr.TPP_TSB:
                # a tagged stream block puts the tags of the packets on all outputs
                through = inputs_of(src)
            elif policy == _gr.TPP_ONE_TO_ONE:
                through = [p for p in inputs_of(src) if p == src_port]
            else:
                through = []
            for src_input in through:
                more, more_known = emitters(src, src_input, name, seen)
                found += more
                known = known and more_known
        return found, known

    findings = []
    for (node, port), sources in sorted(into.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        block = blocks[node]
        needs = tag_info(block)._needs
        if needs is None:
            continue
        for declared in needs.on(port).values():
            found, known = emitters(block, port, declared.name, set())
            for source, source_port, source_key in found:
                if not _fits(source_key, declared.key):
                    findings.append(tag_finding('type', block, port, declared.key,
                                                source, source_port, source_key))
            if not found and known and declared.required:
                findings.append(tag_finding('missing', block, port, declared.key))
    if findings and raise_errors:
        raise ValueError("gr.check_tags(): " + "; ".join(f.message for f in findings))
    return findings


def _node(block):
    """ What a block is known by in the graph: a str for one of the list of edges """
    return block if isinstance(block, str) else id(block)
