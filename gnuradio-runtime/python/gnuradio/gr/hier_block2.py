#
# Copyright 2006,2007,2014 Free Software Foundation, Inc.
# Copyright 2023 Marcus Müller
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#

"""
Hierarchical blocks: blocks made by connecting other blocks.

hier_block2 is available as gr.hier_block2; see its docstring and that of
its connect() method for examples.
"""

import collections.abc as _abc
import contextlib as _contextlib
import functools
from collections import namedtuple as _namedtuple
import operator as _operator
import weakref as _weakref
import warnings as _warnings

from .gr_python import hier_block2_pb
from .gr_python import io_signature as _io_signature
from .gr_python import logger
from .gateway import gateway_block as _gateway_block
from .gateway import _check_port_names
from .gateway import _hier_port_types
from .gateway import _make_stream_ports
from .gateway import PortTypeWarning
from .gateway import py_io_signature as _py_io_signature
from .gateway import _missing_arguments
from .gateway import _split_signature
from .gateway import _to_py_io_signature
from .gateway import _UNSET
from .adapters import _adapter
from .adapters import _declaration
from .adapters import _index
from . import connect_syntax as _connect_syntax

import pmt
import typing as _typing

from . import _msg_types
from . import _port_attributes
from ._port_attributes import MessageIn as _MessageIn, MessageOut as _MessageOut

_T = _typing.TypeVar('_T')
# what msg_connect() takes besides port objects: (block, port), and the name of a port
_MsgEndpoint = _typing.Union[_typing.Tuple[_typing.Any, _typing.Any], _typing.List[_typing.Any]]
_MsgPortName = _typing.Union[str, pmt.pmt_base]

#: A stream connection, as listed by hier_block2.connections()
stream_connection = _namedtuple("stream_connection", ["src", "src_port", "dst", "dst_port"])

#: A message connection, as listed by hier_block2.msg_connections()
msg_connection = _namedtuple("msg_connection", ["src", "src_port", "dst", "dst_port"])

# Kinds of entries in hier_block2._connection_log
_STREAM, _MSG, _BLOCK = range(3)


def _block_key(basic_block):
    """
    Identify a block independently of the Python object that refers to it.
    """
    try:
        return basic_block.unique_id()
    except AttributeError:
        return id(basic_block)


def _same_msg_port(port_a, port_b):
    """
    Compare two message ports, each given as a string or as a PMT.
    """
    if isinstance(port_a, str):
        port_a = pmt.intern(port_a)
    if isinstance(port_b, str):
        port_b = pmt.intern(port_b)
    return pmt.equal(port_a, port_b)


def _is_fan(point):
    """
    Tell whether an argument of connect() is a fan, i.e. a list of endpoints.

    Only a list can be a fan. A list that starts with a block and an integer
    is the endpoint [block, port], which was accepted before lists got a
    meaning of their own, and stays an endpoint.
    """
    if not isinstance(point, list):
        return False
    if len(point) >= 2 and hasattr(point[0], "to_basic_block"):
        try:
            _operator.index(point[1])
        except TypeError:
            return True
        return False
    return True


def _endpoint_block(point):
    """The block of an endpoint as the caller passed it: the endpoint itself, or the block of (block, port)."""
    return point if hasattr(point, "to_basic_block") else point[0]


def _coerce_endpoint(point):
    if hasattr(point, "to_basic_block"):
        return (point.to_basic_block(), 0)
    return (point[0].to_basic_block(), point[1])


def _coerce_fan(fan, name):
    if not fan:
        raise ValueError("An empty list of endpoints (fan) can not be used in " + name)
    endpoints = []
    for element in fan:
        try:
            if _is_fan(element):
                raise TypeError("a list of endpoints can not contain another one")
            endpoints.append(_coerce_endpoint(element))
        except (ValueError, TypeError, AttributeError, LookupError) as err:
            raise ValueError(
                "Unable to coerce {!r} in a list of endpoints (fan) for {}: every element has to be "
                "a block or a (block, port) tuple: {}".format(element, name, err))
    return endpoints


def _remember_python_blocks(parent, candidates):
    """
    Note which endpoints of a connection are blocks written in Python.

    Python blocks (gr.sync_block and friends) and Python hierarchical blocks are remembered by weak reference in
    `parent._python_blocks`, so that a top block can find the Python blocks of its flowgraph later on (see
    `top_block`'s `raise_block_errors`). Nothing is kept alive by this, and nothing else is done with the blocks.
    """
    try:
        known = parent._python_blocks
    except AttributeError:
        return
    for candidate in candidates:
        if candidate is parent or not isinstance(candidate, (_gateway_block, hier_block2)):
            continue
        key = id(candidate)
        if key in known:
            continue

        def forget(ref, known=known, key=key):
            if known.get(key) is ref:
                del known[key]

        try:
            known[key] = _weakref.ref(candidate, forget)
        except TypeError:
            pass


def _named(name):
    """
    Give a function the name of the public method it implements, so that the error messages of the
    decorators below keep naming that method.
    """
    def decorator(func):
        func.__name__ = name
        return func
    return decorator


def _describe_block(block):
    try:
        return "{} '{}'".format(type(block).__name__, block.name())
    except Exception:
        return type(block).__name__


def _port_index(hier, func_name, block, name, as_source):
    """
    The number of the stream port of block called name. A source is
    looked up among the outputs of the block and a destination among
    its inputs; for the hier block itself it is the other way round,
    since its inputs are sources inside it.
    """
    names = getattr(block, '_gr_port_names', None)
    if type(names) is not tuple or len(names) != 2:
        names = ((), ())
    inputs, outputs = (names[0] or (), names[1] or ())
    if as_source is (block is hier):
        kind, other_kind, ports, other_ports = 'input', 'output', inputs, outputs
    else:
        kind, other_kind, ports, other_ports = 'output', 'input', outputs, inputs

    if name in ports:
        return ports.index(name)
    if not any(ports) and not any(other_ports):
        raise ValueError("{}: the ports of {} have no names; use a port number instead of '{}'".format(
            func_name, _describe_block(block), name))
    if name in other_ports:
        hint = " ('{}' is one of its {} ports, but here the block is used as a {})".format(
            name, other_kind, 'source' if as_source else 'destination')
    else:
        hint = ''
    if any(ports):
        listed = "its {} ports are: {}".format(
            kind, ', '.join(str(i) if port is None else port for i, port in enumerate(ports)))
    else:
        listed = "none of its {} ports has a name, use a port number".format(kind)
    raise ValueError("{}: {} has no {} port named '{}'{}; {}".format(
        func_name, _describe_block(block), kind, name, hint, listed))


def _hier_port_names(names, impl, name, which):
    """Check the names given for the inputs or outputs of a hier block."""
    if names is None:
        return None
    what = "hier_block2 '{}': {}_names".format(name, which)
    if isinstance(names, str):
        raise ValueError("{} must be a sequence with one name per port, not the string '{}'".format(what, names))
    names = _check_port_names(names, what)
    signature = impl.input_signature() if which == 'input' else impl.output_signature()
    if not signature.min_streams() == signature.max_streams() == len(names):
        raise ValueError("{} has {} name{}, but the {} signature has {} port{}".format(
            what, len(names), '' if len(names) == 1 else 's', which, signature.max_streams(),
            '' if signature.max_streams() == 1 else 's'))
    return names


def _hier_signature(sig, name, which):
    """
    Read the input or output signature given to a hier block. Returns
    (signature, types, names): the object to make the C++ block with,
    and, if sig gives numpy types, their gr.py_io_signature and the
    names of a mapping. A gr.io_signature, and anything that is not one
    of the forms with numpy types, is returned as it is, for the C++
    constructor to take or to reject.
    """
    what = "hier_block2 '{}': {} signature".format(name, which)
    if sig is None:
        sig = ()
    if isinstance(sig, _abc.Mapping):
        for key in sig:
            if not isinstance(key, str):
                raise ValueError("{}: the keys of a mapping are the names of the ports, as in "
                                 "{{'iq': numpy.complex64}}; {!r} is not a name".format(what, key))
        plain, names = _split_signature(sig, what)
    elif isinstance(sig, (list, tuple, _py_io_signature)):
        plain, names = sig, None
    else:
        return sig, None, None

    if type(plain) is not _py_io_signature:
        if any(item is None for item in plain):
            raise ValueError("{}: every port needs an item type, not None".format(what))
    try:
        types = _to_py_io_signature(plain)
    except Exception as err:
        raise type(err)("{}: {}".format(what, err)) from None
    if type(plain) is not _py_io_signature:
        for port, item in enumerate(types.port_types(len(plain))):
            if item.itemsize == 0 or item.hasobject:
                raise ValueError("{}: {!r}, given for port {}, is not an item type of fixed size".format(
                    what, plain[port], port))
    return types.gr_io_signature(), types, names


def _merge_port_names(keyword_names, mapping_names, name, which):
    """The names of one side of a hier block, from {which}_names and from a mapping signature."""
    if mapping_names is None or keyword_names is None:
        return mapping_names if keyword_names is None else keyword_names
    if keyword_names != mapping_names:
        raise ValueError("hier_block2 '{}': {}_names ({}) differs from the names in the mapping given as {} "
                         "signature ({}); give the names once".format(
                             name, which, ', '.join(keyword_names), which, ', '.join(mapping_names)))
    return mapping_names


def _mismatch_error(hier, err, src_point, src_port, dst_point, dst_port):
    """
    For the 'itemsize mismatch' error of the C++ connect: an exception of
    the same type whose message is the original one followed by what
    each side is and, where a gr-blocks conversion would fit, which one.
    None for any other error, or if nothing can be added.
    """
    original = str(err)
    if not original.startswith('itemsize mismatch: '):
        return None
    try:
        src_block, dst_block = _endpoint_block(src_point), _endpoint_block(dst_point)
        # Inside a hier block its own inputs are sources, its outputs destinations
        src = _make_stream_ports(src_block, 'input' if src_block is hier else 'output', src_port)
        dst = _make_stream_ports(dst_block, 'output' if dst_block is hier else 'input', dst_port)
        known = src.dtype is not None and dst.dtype is not None
        message = '{}; {} is {}, {} expects {}'.format(
            original,
            src._port_text(), src._type_text(known, not known and src.dtype is not None),
            dst._port_text(), dst._type_text(known, not known and dst.dtype is not None))
        if known and src.dtype == dst.dtype:
            have, want = src.vlen, dst.vlen
            if want == 1 and have > 1:
                message += '. Insert a vector-to-stream conversion (blocks.vector_to_stream)'
            elif have == 1 and want > 1:
                message += '. Insert a stream-to-vector conversion (blocks.stream_to_vector)'
            elif want and have > want and have % want == 0:
                message += ('. Insert a conversion to shorter vectors (blocks.vector_to_stream splits each '
                            'vector of {} into {} of {})'.format(have, have // want, want))
            elif have and want > have and want % have == 0:
                message += ('. Insert a conversion to longer vectors (blocks.stream_to_vector joins {} '
                            'vectors of {} into one of {})'.format(want // have, have, want))
        longer = type(err)(message)
        if type(longer) is not type(err) or str(longer) != message:
            return None
        return longer
    except Exception:
        return None


def _adapter_of(point):
    """The adapter of an endpoint as given to connect, if it has one."""
    if isinstance(point, _adapter):
        return point
    if (type(point) is tuple or type(point) is list) and len(point) > 0 and isinstance(point[0], _adapter):
        return point[0]
    return None


def _check_fan_adapters(func_name, fan):
    """
    Refuse an adapter that is not a block yet as an element of a list of endpoints (fan): it takes its
    item size from one endpoint before and one after it. Once it is a block it is an element like any other.
    """
    for element in fan:
        adapter = _adapter_of(element)
        if isinstance(adapter, _declaration):
            raise ValueError(
                "{0}: {1} cannot be an element of a list of endpoints (fan): it says what shape the items "
                "between the one endpoint before and the one after it have. Write it in a call of its own, as "
                "in connect(src, {1}, dst)".format(func_name, adapter._call_text()))
        if adapter is not None and adapter._block is None:
            raise ValueError(
                "{0}: {1} cannot be an element of a list of endpoints (fan) before it is a block: it takes its "
                "item size from the one endpoint before and the one after it. Connect it in a call of its "
                "own, as in connect(src, {1}, dst), and use it in the list afterwards".format(
                    func_name, adapter._call_text()))


def _neighbour_port(hier, func_name, adapter, point, as_source):
    """
    The gr.stream_port of the endpoint before (as_source) or after an
    adapter, from which the adapter takes its item size.
    """
    if _is_fan(point):
        raise ValueError(
            "{}: {} takes its {} from the endpoint {} it, which is a list of endpoints (fan); an "
            "adapter goes between two single endpoints. Use one adapter per element, each in a call of "
            "its own".format(func_name, adapter._call_text(), adapter._takes, 'before' if as_source else 'after'))
    try:
        block = _endpoint_block(point)
        port = 0 if block is point else point[1]
        if isinstance(port, str):
            port = _port_index(hier, func_name, block, port, as_source)
        elif _index(port) is None:
            raise TypeError("a port is a number or a name, not {!r}".format(port))
        # Inside a hier block its own inputs are sources, its outputs destinations
        return _make_stream_ports(block, 'input' if as_source is (block is hier) else 'output', _index(port))
    except (TypeError, IndexError, AttributeError) as err:
        raise ValueError("{}: {} takes its {} from the endpoint {} it, which cannot be used: {}".format(
            func_name, adapter._call_text(), adapter._takes, 'before' if as_source else 'after', err)) from None


def _resolve_adapters(hier, func_name, points):
    """
    The endpoints of a connect or disconnect call that has adapters
    among them, as (points, pending, reshaped). In points every adapter
    that is or becomes a block (gr.to_vector, gr.to_stream,
    gr.transpose, gr.moveaxis) is replaced by its block, and every
    adapter that only declares a shape (gr.reshape, gr.flatten) is left
    out, so that its two neighbours are next to each other. pending is
    the list of (adapter, block, made) of the adapters that become a
    block in this call. Those are not changed here: the caller does
    that once nothing else can fail before the first edge. reshaped is
    the set of the positions in points of the endpoints that had a
    declaration in front of them.
    """
    points = list(points)
    last = len(points) - 1
    fresh = {}
    declared = {}
    for i, point in enumerate(points):
        adapter = None if _is_fan(point) else _adapter_of(point)
        if adapter is None:
            continue
        if isinstance(adapter, _declaration):
            text = adapter._call_text()
            if adapter is not point:
                raise ValueError("{}: {} is not a block and has no ports: give it as it is, not as {!r}".format(
                    func_name, text, point))
            if i == 0 or i == last:
                raise ValueError(
                    "{}: {} cannot be the {} endpoint: it says what shape the items between the endpoints before "
                    "and after it have, as in {}(src, {}, dst)".format(
                        func_name, text, 'only' if last == 0 else 'last' if i else 'first', func_name, text))
            if i - 1 in declared:
                raise ValueError("{}: {} and {} are next to each other; the items between two endpoints have "
                                 "one shape. Write the one that is meant".format(
                                     func_name, declared[i - 1]._call_text(), text))
            declared[i] = adapter
            continue
        if adapter is not point:
            if len(point) != 2 or _index(point[1]) != 0:
                raise ValueError("{}: {} has one input and one output, port 0: give it as it is or as "
                                 "(adapter, 0), not as {!r}".format(func_name, adapter._call_text(), point))
        if adapter._block is not None:
            points[i] = adapter._block if adapter is point else (adapter._block, 0)
            continue
        if func_name != 'connect':
            raise ValueError("{}: {}".format(func_name, adapter._not_yet()))
        if any(adapter is other for other in fresh.values()):
            raise ValueError("{}: the same {} is used twice; one adapter is one block. Make another one for "
                             "the second place".format(func_name, adapter._call_text()))
        if i == 0 or i == last:
            raise ValueError(
                "{}: {} cannot be the {} endpoint: it takes its {} from the endpoints before and after "
                "it, as in connect(src, {}, dst)".format(
                    func_name, adapter._call_text(), 'only' if last == 0 else 'last' if i else 'first',
                    adapter._takes, adapter._call_text()))
        before = i - 1 if i - 1 in fresh else i - 2 if i - 1 in declared and i - 2 in fresh else None
        if before is not None:
            raise ValueError(
                "{}: {} and {} are next to each other; an adapter takes its {} from the blocks before "
                "and after it. Put a block between them, or connect the first one in a call of its own and "
                "use it as a block afterwards".format(
                    func_name, fresh[before]._call_text(), adapter._call_text(), adapter._takes))
        fresh[i] = adapter

    def neighbour(adapter, i, as_source):
        return _neighbour_port(hier, func_name, adapter, points[i], as_source)

    # The sizes of all of them, then the blocks: no block is made if
    # one of the adapters does not fit. A declaration next to an adapter
    # that becomes a block tells that one what it is given (in front of
    # it), or stands for whatever follows (after it).
    check = func_name == 'connect'
    sized = []
    for i, adapter in fresh.items():
        if i - 1 in declared:
            upstream = declared[i - 1]._declare(func_name, neighbour(declared[i - 1], i - 2, True), None)
        else:
            upstream = neighbour(adapter, i - 1, True)
        if i + 1 in declared:
            downstream = neighbour(declared[i + 1], i + 2, False)
            downstream = type(downstream)(downstream.block, downstream.direction, downstream.index, downstream.name,
                                          downstream.itemsize)
        else:
            downstream = neighbour(adapter, i + 1, False)
        sized.append((i, adapter, upstream, downstream, adapter._sizes(func_name, upstream, downstream)))
    for i, adapter in declared.items():
        if check and i - 1 not in fresh and i + 1 not in fresh:
            adapter._declare(func_name, neighbour(adapter, i - 1, True), neighbour(adapter, i + 1, False))
    pending = []
    for i, adapter, upstream, downstream, made in sized:
        points[i] = adapter._make(func_name, upstream, downstream, made)
        pending.append((adapter, points[i], made))
    for i, adapter in declared.items():
        if i - 1 in fresh:
            # what the new block before it makes is known now
            adapter._declare(func_name, _make_stream_ports(points[i - 1], 'output', 0),
                             neighbour(adapter, i + 1, False))
    # The declarations have said what they had to say
    reshaped = {i - position for position, i in enumerate(sorted(declared))}
    points = [point for i, point in enumerate(points) if i not in declared]
    return points, pending, reshaped


def _item_type(hier, block, port, as_source):
    """
    The numpy dtype of the items (with their shape) of a port of block
    in a connection made in hier; None if only their size is known.
    """
    if isinstance(block, _gateway_block):
        signature = block.out_sig() if as_source else block.in_sig()
    else:
        # Inside a hier block its own inputs are sources, its outputs destinations
        signature = _hier_port_types(block, 'input' if as_source is (block is hier) else 'output')
        if signature is None:
            return None
    return signature.port_types(port + 1)[port]


def _connect_warning(hier, src_block, src_port, dst_block, dst_port, reshaped=False):
    """
    The text of the gr.PortTypeWarning for a connection made in hier,
    or None. There are three: items of the same size but another type on
    two ports whose types are known (Python blocks and Python hier
    blocks declared with numpy types); items of the same type on two
    such ports that both declare a shape of more than one dimension, and
    not the same one; and a port of hier itself,
    declared with a numpy type, connected inside to a port of any block
    with items of another size, which the C++ connect does not check.
    reshaped: the connection was written with a gr.reshape or a
    gr.flatten, which has checked the shapes.
    """
    try:
        src_type = _item_type(hier, src_block, src_port, True)
        dst_type = _item_type(hier, dst_block, dst_port, False)
        if src_type is None or dst_type is None:
            if not (src_block is hier and src_type is not None or dst_block is hier and dst_type is not None):
                return None
        elif src_type == dst_type:
            return None
        src = _make_stream_ports(src_block, 'input' if src_block is hier else 'output', src_port)
        dst = _make_stream_ports(dst_block, 'output' if dst_block is hier else 'input', dst_port)
        if src.itemsize != dst.itemsize:
            if src_block is not hier and dst_block is not hier:
                return None
            known = src.dtype is not None and dst.dtype is not None
            return ("connect: inside {}, {} is {} and is connected to {}, which {} {}: the item sizes differ. "
                    "This connection is accepted now, but the flowgraph will not start with it".format(
                        _describe_block(hier), src._port_text(),
                        src._type_text(known, not known and src.dtype is not None), dst._port_text(),
                        'is' if dst_block is hier else 'expects',
                        dst._type_text(known, not known and dst.dtype is not None)))
        if src_type is None or dst_type is None:
            return None
        # The same samples, or bytes: int8 and uint8 are both used for a byte
        if src_type.base == dst_type.base or (
                src_type.base.kind in 'iu' and dst_type.base.kind in 'iu' and
                src_type.base.itemsize == dst_type.base.itemsize == 1):
            # In another arrangement. A vector does not say how its
            # samples are arranged, so (4, 8) and 32 go together; two
            # shapes of more than one dimension have to be the same.
            if reshaped or len(src_type.shape) < 2 or len(dst_type.shape) < 2 or src_type.shape == dst_type.shape:
                return None
            return ("connect: {} is {} and {} {} {}: both are {} bytes per item, so they are connected, but "
                    "the items will be read with the other shape, sample by sample in the same order (the "
                    "last axis varies fastest). If this is intended, say so with gr.reshape({}) between the "
                    "two in connect; gr.transpose changes the order of the axes".format(
                        src._port_text(), src._type_text(True), dst._port_text(),
                        'is' if dst_block is hier else 'expects', dst._type_text(True), src.itemsize,
                        dst.shape))
        return ("connect: {} is {} and {} {} {}: both are {} bytes per item, so they are connected, but "
                "the items will be read as the other type. If this is intended, ignore gr.PortTypeWarning "
                "with warnings.filterwarnings".format(src._port_text(), src._type_text(True), dst._port_text(),
                                                      'is' if dst_block is hier else 'expects',
                                                      dst._type_text(True), src.itemsize))
    except Exception:
        return None


def _chain_endpoints(func_name, points):
    """
    The endpoints of a connect or disconnect call: those of the chain made with >>, if one was given, in
    place of the chain. This comes before everything else that looks at the endpoints, so that what is in
    a chain (ports by name, adapters, typed hier blocks) is treated as if it had been given one by one.
    """
    if any(type(p) is _connect_syntax.port_chain for p in points):
        # a >> b >> c stands for the endpoints a, b, c
        if len(points) != 1:
            raise ValueError(
                "{0}: a chain made with >> must be the only argument: write {0}(a >> b >> c) or {0}(a, b, c), "
                "and call {0} once for each chain".format(func_name))
        points = points[0].endpoints
    return points


def _multiple_endpoints(func):
    # connect, and not disconnect, explains an item size mismatch and
    # warns about items of the same size but another type
    explain = func.__name__ == 'connect'
    # From wrapped() to the caller of connect(): wrapped, _call_with_passed_blocks, connect
    _WARN_STACKLEVEL = 4

    @functools.wraps(func)
    def wrapped(self, *points):
        adapters = ()
        reshaped = ()
        has_adapters = False
        for point in points:
            if type(point) is list and _is_fan(point):
                _check_fan_adapters(func.__name__, point)
            elif isinstance(point, _adapter) or ((type(point) is tuple or type(point) is list) and
                                                 len(point) > 0 and isinstance(point[0], _adapter)):
                has_adapters = True
        if has_adapters:
            # gr.to_vector, gr.to_stream, gr.transpose: from here on
            # the blocks they stand for are the endpoints. gr.reshape,
            # gr.flatten: checked and left out, the endpoint after each
            # is noted in reshaped.
            points, adapters, reshaped = _resolve_adapters(self, func.__name__, points)

        if not points:
            raise ValueError("At least one block required for " + func.__name__)
        if len(points) == 1:
            try:
                block = points[0].to_basic_block()
            except AttributeError:
                raise ValueError("At least two endpoints required for " + func.__name__)
            func(self, block)
            _remember_python_blocks(self, points)
        else:
            # All arguments are checked and coerced before func is called for the first time
            fans = [_is_fan(p) for p in points]
            if any(fan and next_fan for fan, next_fan in zip(fans, fans[1:])):
                raise ValueError(
                    "Two lists of endpoints (fans) next to each other are ambiguous in " + func.__name__ +
                    ": use separate calls to say which endpoints are to be joined")
            endp = []
            for p, fan in zip(points, fans):
                if fan:
                    endp.append(_coerce_fan(p, func.__name__))
                else:
                    try:
                        endp.append(_coerce_endpoint(p))
                    except (ValueError, TypeError, AttributeError) as err:
                        raise ValueError("Unable to coerce endpoints: " + str(err))

            # Ports given by name: the numbers of all of them are found before the first
            # connection is made. An endpoint in the middle is looked up once as a
            # destination and once as a source.
            def number(block, port, as_source):
                if isinstance(port, str):
                    return _port_index(self, func.__name__, block, port, as_source)
                return port

            passed = [[_endpoint_block(e) for e in p] if fan else _endpoint_block(p)
                      for p, fan in zip(points, fans)]
            # Each edge: the four arguments of func, then the blocks as they were passed,
            # and whether a gr.reshape or gr.flatten was written between the two
            edges = []
            for position, (src, src_is_fan, src_blk, dst, dst_is_fan, dst_blk) in enumerate(zip(
                    endp, fans, passed, endp[1:], fans[1:], passed[1:]), 1):
                if src_is_fan:
                    # fan-in: element i goes to input (given port + i) of dst
                    dst, dst_port = dst
                    dst_port = number(dst_blk, dst_port, False)
                    for i, ((elem, elem_port), elem_blk) in enumerate(zip(src, src_blk)):
                        edges.append((elem, number(elem_blk, elem_port, True),
                                      dst, (dst_port + i) if i else dst_port, elem_blk, dst_blk, False))
                elif dst_is_fan:
                    # fan-out: the one output of src goes to every element
                    src, src_port = src
                    src_port = number(src_blk, src_port, True)
                    for (elem, elem_port), elem_blk in zip(dst, dst_blk):
                        edges.append((src, src_port, elem, number(elem_blk, elem_port, False), src_blk, elem_blk,
                                      False))
                else:
                    (src, src_port), (dst, dst_port) = src, dst
                    edges.append((src, number(src_blk, src_port, True),
                                  dst, number(dst_blk, dst_port, False), src_blk, dst_blk, position in reshaped))

            # Nothing was connected so far and all that can be checked
            # was: the new adapters are blocks of this flowgraph now
            for adapter, block, made in adapters:
                adapter._block, adapter._made = block, made
                # connections() and blocks() list what the caller passed: the adapter
                passed_blocks = getattr(self, '_passed_blocks', None)
                if passed_blocks is not None:
                    passed_blocks[_block_key(block.to_basic_block())] = adapter

            for src, src_port, dst, dst_port, src_block, dst_block, is_reshaped in edges:
                if not explain:
                    func(self, src, src_port, dst, dst_port)
                    continue
                try:
                    func(self, src, src_port, dst, dst_port)
                except Exception as err:
                    longer = _mismatch_error(self, err, src_block, src_port, dst_block, dst_port)
                    if longer is None:
                        raise
                    try:
                        raise longer from err
                    finally:
                        # or this frame and the traceback keep each
                        # other, and with them the blocks, alive
                        del longer
                # Both ends Python blocks or Python hier blocks, whose
                # item types may be known, or one end this block itself.
                # Written out to cost next to nothing for C++ blocks.
                if dst_block is self or (isinstance(src_block, _typed_blocks) and
                                         (src_block is self or isinstance(dst_block, _typed_blocks))):
                    message = _connect_warning(self, src_block, src_port, dst_block, dst_port, is_reshaped)
                    if message is not None:
                        _warnings.warn(message, PortTypeWarning, stacklevel=_WARN_STACKLEVEL)
            _remember_python_blocks(self, [
                e if hasattr(e, "to_basic_block") else e[0]
                for p in points for e in (p if _is_fan(p) else (p,))])

    return wrapped


def _optional_endpoints(func, check=None):
    @functools.wraps(func)
    def wrapped(self, src, srcport, dst=None, dstport=None):
        if dst is None and dstport is None:
            try:
                (src, srcport), (dst, dstport) = src, srcport
            except (ValueError, TypeError) as err:
                reason = str(err)
                for point in (src, srcport):
                    # A block is no more iterable than it was, but since it has block[port] Python words
                    # the failure differently. Keep the message.
                    if (getattr(type(point), '__iter__', False) is None and
                            reason.startswith("'") and reason.endswith("' object is not iterable")):
                        reason = "cannot unpack non-iterable {} object".format(reason[1:].rsplit("'", 1)[0])
                        break
                raise ValueError("Unable to coerce endpoints: " + reason)
        if check is not None:
            check(self, src, srcport, dst, dstport)
        func(self, src.to_basic_block(), srcport, dst.to_basic_block(), dstport)
        _remember_python_blocks(self, (src, dst))

    return wrapped


def _typed_endpoints(func):
    """ As _optional_endpoints, and the declared types of the two message ports are compared """
    return _optional_endpoints(func, _msg_types.check_connection)


# This makes a 'has-a' relationship to look like an 'is-a' one.
#
# It allows Python classes to subclass this one, while passing through
# method calls to the C++ class shared pointer from SWIG.
#
# It also allows us to intercept method calls if needed
#
class hier_block2(object):
    """
    Subclass this to create a python hierarchical block.

    This is a python wrapper around the C++ hierarchical block implementation.
    Provides convenience functions and allows proper Python subclassing.

    A hierarchical block is a block made of other blocks. Its constructor
    makes the inner blocks and connects them, to each other and, with
    'self' as an endpoint, to the inputs and outputs of the hierarchical
    block itself. The block is then used like any other block:

        >>> class scale(gr.sync_block):
        ...     def __init__(self, factor):
        ...         gr.sync_block.__init__(self, "scale", [numpy.float32], [numpy.float32])
        ...         self.factor = factor
        ...     def work(self, input_items, output_items):
        ...         output_items[0][:] = self.factor * input_items[0]
        ...         return len(output_items[0])
        >>> class scale_twice(gr.hier_block2):
        ...     def __init__(self, factor):
        ...         gr.hier_block2.__init__(self, "scale_twice",
        ...                                 gr.io_signature(1, 1, gr.sizeof_float),
        ...                                 gr.io_signature(1, 1, gr.sizeof_float))
        ...         self.first = scale(factor)
        ...         self.second = scale(factor)
        ...         self.connect(self, self.first, self.second, self)
        >>> class source(gr.sync_block):
        ...     def __init__(self, data):
        ...         gr.sync_block.__init__(self, "source", None, [numpy.float32])
        ...         self.data = list(data)
        ...     def work(self, input_items, output_items):
        ...         n = min(len(self.data), len(output_items[0]))
        ...         output_items[0][:n] = self.data[:n]
        ...         del self.data[:n]
        ...         return n or -1
        >>> class sink(gr.sync_block):
        ...     def __init__(self):
        ...         gr.sync_block.__init__(self, "sink", [numpy.float32], None)
        ...         self.data = []
        ...     def work(self, input_items, output_items):
        ...         self.data.extend(input_items[0].tolist())
        ...         return len(input_items[0])
        >>> tb = gr.top_block()
        >>> src, blk, snk = source([1, 2, 3]), scale_twice(3), sink()
        >>> tb.connect(src, blk, snk)
        >>> tb.run()
        >>> snk.data
        [9.0, 18.0, 27.0]
        >>> print(blk)
        Python hierarchical block scale_twice

    The stream ports are declared as for a Python block, with numpy types, and a mapping also names them:

        class channel(gr.hier_block2):
            def __init__(self):
                gr.hier_block2.__init__(self, "channel",
                                        in_sig=[numpy.complex64],
                                        out_sig={"power": numpy.float32, "spectrum": (numpy.float32, 1024)})
                self.detector = detector()
                self.connect(self, self.detector)
                self.connect((self.detector, 0), (self, "power"))
                self.connect((self.detector, 1), (self, "spectrum"))

        blk = channel()
        tb.connect(src, blk)
        tb.connect((blk, "power"), snk)
        gr.stream_ports(blk)[1][1].vlen     # 1024; and .dtype, .name, .itemsize

    or with gr.io_signature objects, which give the size of the items in bytes only:

        gr.hier_block2.__init__(self, "channel", gr.io_signature(1, 1, gr.sizeof_gr_complex),
                                gr.io_signature.makev(2, 2, [gr.sizeof_float, 1024 * gr.sizeof_float]))

    The public methods of the C++ hierarchical block are made attributes of
    the object when it is created, so they can be called on it: name(),
    symbol_name(), unique_id(), input_signature(), output_signature(),
    to_basic_block(), lock(), unlock(),
    message_port_register_in() and the other message port methods,
    set_processor_affinity(), set_min_output_buffer(),
    set_max_output_buffer(), set_log_level() and more. A method that a
    subclass defines under one of these names is kept.

        >>> blk.name()
        'scale_twice'
        >>> blk.input_signature().sizeof_stream_item(0)
        4

    connect(), disconnect(), disconnect_all(), msg_connect() and
    msg_disconnect() are defined here; they take Python blocks and the
    endpoint forms described in their docstrings. connections(),
    msg_connections() and blocks() list what was connected, and locked()
    is lock() and unlock() as a context manager.

    Attributes:

    logger (gr.logger): a logger named after the block.
    """

    def __init__(self, name: str, input_signature=_UNSET, output_signature=_UNSET, underlying_impl=None,
                 *, input_names=None, output_names=None, in_sig=_UNSET, out_sig=_UNSET):
        """
        Create a hierarchical block with a given name and I/O signatures.

        Wrap the methods of the underlying C++ `hier_block_pb` in an impl
        object, and add the methods of that to this object.

        Add a python-side logger, to allow Python hierarchical blocks to do their own identifiable logging.

        Args:

        name (str): block name, returned by name().

        input_signature: number and item types, or item sizes, of the
        stream inputs.

        output_signature: number and item types, or item sizes, of the
        stream outputs.

        underlying_impl: the C++ block to wrap in place of a new
        hierarchical block; top_block uses it, and then the signatures are
        not used, whatever they are.

        input_signature and output_signature are required. in_sig and out_sig (keyword only) are other
        names for them, the names that Python blocks use: `gr.hier_block2("name", in_sig=..., out_sig=...)`.
        Each of the two is, independently of the other, one of:

        - a gr.io_signature: the number of ports and the size of their items in bytes, made from the
          minimum and maximum number of ports and the size of an item. The type of the items is not known.
        - a list or tuple with one numpy type per port, as for a Python block: `[numpy.complex64]`,
          `[numpy.float32, (numpy.float32, 1024)]` (the second port carries vectors of 1024), `[]` for no
          ports.
        - a mapping from port name to numpy type, which also names the ports:
          `{"power": numpy.float32, "spectrum": (numpy.float32, 1024)}`.
        - a gr.py_io_signature.
        - None: no ports, as gr.io_signature(0, 0, 0).

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0),
            ...                      gr.io_signature(2, 2, gr.sizeof_gr_complex))
            >>> blk.output_signature().max_streams()
            2
            >>> blk.output_signature().sizeof_stream_item(0)
            8

        With numpy types the block knows what its ports carry: gr.stream_ports(block) gives the dtype,
        shape and vlen of each port, and connect() uses them to explain an item size mismatch and for
        gr.PortTypeWarning (see connect). A hier block has a fixed number of ports in every form.

        input_names and output_names (keyword only, optional) name the stream ports: a sequence with one
        name per port of the signature, each a valid Python identifier. A mapping does the same; names
        given both ways must be the same. connect() and disconnect() then accept the name in place of
        the port number, outside the block as in `tb.connect(src, (hier, "iq"))` and inside it as in
        `self.connect((self, "iq"), blk)`.
        """
        if in_sig is not _UNSET:
            if input_signature is not _UNSET:
                raise TypeError("hier_block2.__init__() got both input_signature and in_sig, which are two "
                                "names for the same argument")
            input_signature = in_sig
        if out_sig is not _UNSET:
            if output_signature is not _UNSET:
                raise TypeError("hier_block2.__init__() got both output_signature and out_sig, which are two "
                                "names for the same argument")
            output_signature = out_sig
        missing = [which for which, given in (('input_signature', input_signature),
                                              ('output_signature', output_signature)) if given is _UNSET]
        if missing:
            raise _missing_arguments('hier_block2', missing)

        in_types = out_types = in_names = out_names = None
        if not underlying_impl:
            input_signature, in_types, in_names = _hier_signature(input_signature, name, 'input')
            output_signature, out_types, out_names = _hier_signature(output_signature, name, 'output')
        self._impl = underlying_impl or hier_block2_pb(name, input_signature, output_signature)
        # The numpy types of the ports, as gr.py_io_signature, where they were given
        self._gr_port_types = (in_types, out_types)
        self._gr_port_names = (
            _merge_port_names(_hier_port_names(input_names, self._impl, name, 'input'), in_names, name, 'input'),
            _merge_port_names(_hier_port_names(output_names, self._impl, name, 'output'), out_names, name, 'output'))
        self.logger = logger(f"Py Hier Blk {name}")
        # What was connected through this Python object, in the order it was connected. Each entry is
        # (kind, record, key of src, key of dst); see connections(), msg_connections() and blocks().
        self._connection_log = []
        # Keys of the blocks the C++ hier block holds in its list of blocks without stream connections
        self._unwired_keys = []
        # While a connect or disconnect call runs: the object the caller passed for each block, by key
        self._passed_blocks = {}
        # id -> weak reference of the Python blocks and Python hier blocks that were connected in here
        self._python_blocks = {}
        self._forward_impl_members()
        # The message ports that the class declares with gr.MessageIn and gr.MessageOut
        inputs, outputs = _port_attributes.declared(type(self))
        for register, ports in ((self.message_port_register_hier_in, inputs),
                                (self.message_port_register_hier_out, outputs)):
            for portname, port in ports.items():
                if port._handlers:
                    raise TypeError(
                        "{}: {} has a handler, {}, and a hier block has none: connect the port to a block "
                        "inside, self.msg_connect(self.{}, block.port)".format(
                            type(self).__name__, port._declaration_text(), port._handlers[0].__name__,
                            port._attribute))
                register(portname, _typing.Any if port.type is None else port.type)

    def _forward_impl_members(self):
        """
        Make all public-facing function of the underlying hier block implementation available as members.

        Does not take the __getattr__ route, as that doesn't permit autocompletion to work.
        """
        for member in dir(self._impl):
            # can't necessarily use hasattr on an object that hasn't finished going through the __init__ chain
            if member.startswith("_") or member in dir(self):
                continue
            setattr(self, member, getattr(self._impl, member))

    def _python_gateway_blocks(self):
        """
        Return the Python blocks (not hier blocks) connected in this block and in its nested Python hier blocks.
        """
        found = []
        seen = {id(self)}
        todo = [self]
        while todo:
            for ref in list(getattr(todo.pop(), "_python_blocks", {}).values()):
                block = ref()
                if block is None or id(block) in seen:
                    continue
                seen.add(id(block))
                if isinstance(block, hier_block2):
                    todo.append(block)
                else:
                    found.append(block)
        return found

    # block[port] and >> for connect(), see connect_syntax.py. A block is not iterable.
    __getitem__ = _connect_syntax._getitem
    __iter__ = None
    __rshift__ = _connect_syntax._rshift
    __rrshift__ = _connect_syntax._rrshift

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # A container listed after this class, as in class app(gr.top_block, pubsub), keeps its own
        # self[key], iteration and >>.
        _connect_syntax._keep_mixin_methods(cls)
        # A port declared with gr.MessageIn or gr.MessageOut must not hide what the block has
        _port_attributes.check_names(cls, hier_block2_pb)

    def __repr__(self):
        """
        Return a representation of the block useful for debugging

        It has the name and the address of the wrapped C++ object:

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            >>> repr(blk).split(" object ")[0]
            '<python hier block demo wrapping GNU Radio hier_block2_pb'
        """
        return f"<python hier block {self.name()} wrapping GNU Radio hier_block2_pb object {id(self._impl):x}>"

    def __str__(self):
        """
        Return a string representation useful for human-aimed printing

            >>> str(gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0)))
            'Python hierarchical block demo'
        """
        return f"Python hierarchical block {self.name()}"

    def input_names(self):
        """
        The names of the input stream ports: a tuple with one entry per port, in port order, which is the
        name (str) or None for a port without name. The ports of a hier block have names if the input
        signature was given as a mapping or input_names was given when it was made.
        """
        names = self._gr_port_names[0]
        if names is None:
            names = (None,) * self._impl.input_signature().min_streams()
        return names

    def output_names(self):
        """
        The names of the output stream ports; see input_names.
        """
        names = self._gr_port_names[1]
        if names is None:
            names = (None,) * self._impl.output_signature().min_streams()
        return names

    # FIXME: these should really be implemented
    # in the original C++ class (gr_hier_block2), then they would all be inherited here

    def connect(self, *points):
        """
        Connect two or more block endpoints.  An endpoint is either a (block, port)
        tuple or a block instance.  In the latter case, the port number is assumed
        to be zero.

        To connect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If multiple arguments are provided, connect will attempt to wire them in series,
        interpreting the endpoints as inputs or outputs as appropriate.

        The blocks of these examples only have ports, they do no work:

            >>> class ports(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         return -1
            >>> src = ports("src", None, [numpy.float32])
            >>> split = ports("split", [numpy.float32], [numpy.float32, numpy.float32])
            >>> add = ports("add", [numpy.float32, numpy.float32], [numpy.float32])
            >>> dst = ports("dst", [numpy.float32], None)
            >>> tb = gr.top_block()

        Two blocks: output 0 of the first is connected to input 0 of the
        second. The second line says the same with (block, port) tuples.

            >>> tb.connect(src, split)
            >>> tb.disconnect((src, 0), (split, 0))

        A chain of blocks is connected in series, here src to split, split
        to add and add to dst:

            >>> tb.connect(src, split, add, dst)

        Other ports than 0 are given as (block, port) tuples. In a chain,
        the port number of an endpoint that has a block before and after
        it is used for its input and for its output.

            >>> tb.connect((split, 1), (add, 1))

        An output can be connected to several inputs, an input to one
        output only. With a single argument, a block that has no stream
        ports is added to the flowgraph without connecting it:

            >>> control = gr.basic_block("control", None, None)
            >>> tb.connect(control)

        A ValueError is raised if there are no arguments, if the arguments
        cannot be used as endpoints, if a port number is too large
        (gr.InvalidPortError), if the item sizes of the two ports differ
        (gr.ItemsizeMismatchError) and if the input is already connected
        (gr.AlreadyConnectedError); the three classes are ValueErrors. That
        every port of a block is connected is checked when the flowgraph is
        started.

            >>> tb.connect()
            Traceback (most recent call last):
                ...
            ValueError: At least one block required for connect
            >>> tb.connect("src", "dst")
            Traceback (most recent call last):
                ...
            ValueError: Unable to coerce endpoints: 'str' object has no attribute 'to_basic_block'
            >>> try:
            ...     tb.connect(add, (dst, 1))
            ... except gr.InvalidPortError as error:        # a ValueError
            ...     print(error)
            port number 1 exceeds max of 0

        Connecting a block written in Python does not keep its Python
        object alive: keep a reference to it, in a variable or an attribute,
        for as long as the flowgraph is used.

        See the docstring of the class for a flowgraph that runs, and for
        connections to 'self' in a hierarchical block.

        The port of a (block, port) tuple may be the name of a stream port instead of its
        number, if the block has port names: a Python block whose signature is a mapping
        (in_sig={"iq": numpy.complex64}) or whose work is a gr.ports function, and a Python
        hier block whose signature is a mapping or that was made with input_names /
        output_names:

            tb.connect((src, 0), (blk, "iq"))
            tb.connect((blk, "power"), snk)

        The position gives the direction: the name of a source is looked up among the
        outputs of the block, the name of a destination among its inputs, so an input and
        an output may have the same name. An endpoint in the middle of a chain is both, and
        its name must exist in both directions. For 'self' it is the other way round
        (`self.connect((self, "iq"), blk)` names an input of the hier block). Names and
        numbers can be mixed. An unknown name, or a name for a block whose ports have none
        (all C++ blocks), raises ValueError before anything is connected. Message ports are
        connected with msg_connect.

        block[port] is a shorter way to write the tuple (block, port), and a >> b >> c a
        way to write the endpoints a, b, c:

            tb.connect(src >> filt >> sink)
            tb.connect(src[1] >> (adder, 1))
            tb.connect(src["iq"] >> det["samples"] >> snk)
            self.connect(self["iq"] >> blk >> self)       # inside a hier block

        >> DOES NOT CONNECT ANYTHING: it only makes the list (a gr.port_chain) that is given
        here. A line `src >> sink` on its own does nothing. A chain must be the only
        argument. This works for Python blocks, hier blocks and C++ blocks, except for a
        class that also derives from a container which has its own self[key] or >> (such as
        a hier block that is also a pubsub): use the tuple form for those. The endpoints of
        a chain are treated as if they had been given one by one, so an adapter can be one
        of them (`src >> gr.to_vector(1024) >> fft`). A list of endpoints (fan, see below)
        is not accepted by >>: give it to connect as an argument.

        The two ends of a connection must have items of the same size in bytes. If they
        do not, the ValueError says what each side is and, where one would fit, which
        gr-blocks conversion to insert:

            itemsize mismatch: fft0:0 using 8192, sink0:0 using 8; output 0 of fft 'fft'
            is complex64 x 1024, input 0 of sink 'sink' expects complex64 (a stream).
            Insert a vector-to-stream conversion (blocks.vector_to_stream)

        Python blocks know the type of their items, and so do Python hier blocks whose
        ports were declared with numpy types; a C++ block, or a hier block made with a
        gr.io_signature, is described by its item size (see gr.stream_ports). Between two
        blocks that know their types, items of the same size but of another type
        (4 x complex64 into 8 x float32, float32 into int32) are connected as before, with
        a gr.PortTypeWarning.

        The same goes for the shape of the items (gr.matrix, gr.tensor, gr.vector with a
        shape): two ports of the same type that both declare a shape of more than one
        dimension, and not the same one, as (4, 8) into (8, 4), are connected with a
        gr.PortTypeWarning. A plain vector goes with any shape of as many samples (32 into
        (4, 8) and back) without a warning. Nothing is known of the shapes of a C++ block.
        To say that another shape is meant, write gr.reshape(shape) between the two.

        Inside a hier block, the item size of its own ports is not compared with that of
        the inner ports when they are connected, only when the flowgraph is started. If the
        ports of the hier block were declared with numpy types, such a connection
        (`self.connect(self, inner)` with other item sizes) gets a gr.PortTypeWarning that
        says what both sides are.

        A conversion between a stream and vectors can be written in the chain as an
        adapter, gr.to_vector(n) or gr.to_stream(), which takes its item size from the
        endpoints before and after it and becomes one gr-blocks block:

            tb.connect(src, gr.to_vector(1024), fft, gr.to_stream(), sink)

        Nothing is inserted unless it is written. All adapters of a call are worked out,
        and their errors raised, before anything is connected. See gr.to_vector.

        Adapters for the shape of the items, between blocks that declare one (gr.matrix,
        gr.tensor, gr.vector with a shape):

            tb.connect(src, gr.reshape((4, 8)), blk)        # read with another shape
            tb.connect(blk, gr.flatten(), sink)             # read as a plain vector
            tb.connect(blk, gr.transpose(1, 0), sink2)      # rows and columns swapped

        gr.reshape and gr.flatten move nothing and insert no block: they say that the
        shape of the next input is meant, are checked (same number of elements, the shape
        the input declares), and the two neighbours are connected to each other, without
        the gr.PortTypeWarning for two shapes that differ. connections() and blocks() list
        what was connected: the two neighbours. gr.transpose and gr.moveaxis move the
        elements and become one Python block of the runtime. See gr.reshape, gr.transpose.

        A list of endpoints in place of an endpoint is a fan, and wires its elements
        in parallel:

            tb.connect(src, [sink_a, sink_b])       # fan-out
            tb.connect([a, b], adder)               # fan-in
            tb.connect(src, [f1, f2], adder, sink)  # both, in a chain

        Fan-out: the one output of the endpoint in front of the list (output 0 of a
        block, output p of (block, p)) is connected to every element of the list.

        Fan-in: element i of the list is connected to input q + i of the endpoint
        after the list, where q is the port of that endpoint: a and b above go to the
        inputs 0 and 1 of adder, and with (adder, 2) they would go to inputs 2 and 3.

        In a chain every pair of neighbours is wired by these rules, so the last
        example connects src to f1 and to f2, f1 to input 0 and f2 to input 1 of adder,
        and adder to sink.

        Only a list is a fan; a tuple is always an endpoint. Each element of a fan is
        an endpoint itself: a block or a (block, port) tuple. A list of a block
        followed by an integer, [block, port], has always been accepted as the endpoint
        (block, port) and still is one, not a fan; use (block, port) in new code.

        A ValueError is raised, and nothing is connected, if a fan is empty, if one of
        its elements is not an endpoint, if two fans are next to each other (it is
        ambiguous which elements belong together: use separate calls), or if a fan is
        the only argument. All arguments are checked before the first connection is
        made.

        If the flowgraph refuses one of the connections, its exception is passed on
        unchanged; the connections made before it, of a chain or of a fan, stay in
        place.
        """
        points = _chain_endpoints('connect', points)
        self._call_with_passed_blocks(self._connect_and_log, points, points)

    def disconnect(self, *points):
        """
        Disconnect two or more endpoints in the flowgraph.

        To disconnect the hierarchical block external inputs or outputs to internal block
        inputs or outputs, use 'self' in the connect call.

        If more than two arguments are provided, they are disconnected successively.

        The arguments are those of connect(): blocks, (block, port) tuples,
        a chain of them, or a single block that was added on its own. A
        gr.NotConnectedError, which is a ValueError, is raised for a
        connection that does not exist.

            >>> class ports(gr.sync_block):
            ...     def work(self, input_items, output_items):
            ...         return -1
            >>> src = ports("src", None, [numpy.float32])
            >>> mid = ports("mid", [numpy.float32], [numpy.float32])
            >>> dst = ports("dst", [numpy.float32], None)
            >>> tb = gr.top_block()
            >>> tb.connect(src, mid, dst)
            >>> tb.disconnect(mid, dst)
            >>> tb.disconnect((src, 0), (mid, 0))
            >>> tb.connect(src, mid, dst)
            >>> tb.disconnect(src, mid, dst)
            >>> tb.disconnect()
            Traceback (most recent call last):
                ...
            ValueError: At least one block required for disconnect

        disconnect_all() removes all connections at once. To change the
        connections of a flowgraph that is running, see top_block.unlock().

        As in connect, the port of a (block, port) tuple may be the name of a stream port,
        and block[port] and a chain made with >> are accepted: tb.disconnect(src >> filt).
        An adapter (gr.to_vector, gr.to_stream, gr.transpose, gr.moveaxis) that was used in
        connect stands for its block. A gr.reshape or gr.flatten is not a block and is left
        out: disconnect(src, gr.reshape((4, 8)), blk) is disconnect(src, blk).

        A list of endpoints is a fan, with the same rules as in connect: the arguments
        that were given to connect, given to disconnect, undo what that call connected.
        """
        points = _chain_endpoints('disconnect', points)
        self._call_with_passed_blocks(self._disconnect_and_log, points, points)

    @_typing.overload
    def msg_connect(self, src: '_MessageOut[_T]', srcport: '_MessageIn[_T]') -> None:
        ...

    @_typing.overload
    def msg_connect(self, src: '_MessageOut[_typing.Any]', srcport: _MsgEndpoint) -> None:
        ...

    @_typing.overload
    def msg_connect(self, src: _MsgEndpoint, srcport: '_typing.Union[_MessageIn[_typing.Any], _MsgEndpoint]') -> None:
        ...

    @_typing.overload
    def msg_connect(self, src: _typing.Any, srcport: _MsgPortName, dst: _typing.Any, dstport: _MsgPortName) -> None:
        ...

    def msg_connect(self, src, srcport, dst=None, dstport=None):
        """
        Connect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)

        An endpoint can also be a port object, a gr.message_port: the
        attribute of a block that declares its ports with gr.MessageOut
        and gr.MessageIn, or a port from gr.message_ports():

            tb.msg_connect(detector.detections, tuner.freq)
            tb.msg_connect(detector.detections, (other, "in"))

        The first is the output and the second the input; an input given
        as the source, or two outputs, is a ValueError that names both. A
        port object is not accepted among four arguments. A type checker
        compares the types of two such ports: see gr.MessageOut.

        If both ports have a declared type (see gr.message_ports()) and no
        message that the source may send is one the destination accepts, a
        gr.MessageTypeError, a TypeError, is raised and nothing is connected:

            msg_connect: the message port 'status' of detector 'detector'
            sends str, and the message port 'freq' of tuner 'tuner' takes
            float

        A port without declared type, as every port of a C++ block is,
        connects to anything.

        The call forms are msg_connect(src, srcport, dst, dstport) and
        msg_connect((src, srcport), (dst, dstport)), where src is the block
        with the message output port and dst the one with the message input
        port. The two port names are given both as str, or both as PMT
        symbols. An output port can be connected to several input ports,
        and an input port to several output ports.

            >>> class receiver(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "receiver", None, None)
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle)
            ...         self.messages = []
            ...     def handle(self, msg):
            ...         self.messages.append(pmt.to_python(msg))
            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> rx = receiver()
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", rx, "in")
            >>> tb.start()
            >>> tx.message_port_pub(pmt.intern("out"), pmt.to_pmt("hello"))
            >>> while not rx.messages:      # the handler runs in the thread of the block
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> rx.messages
            ['hello']

        The two-argument form, and what is raised for a port that a block
        does not have:

            >>> other = receiver()
            >>> tb.msg_connect((tx, "out"), (other, "in"))
            >>> try:
            ...     tb.msg_connect(tx, "nope", other, "in")
            ... except gr.InvalidPortError as error:        # a ValueError
            ...     print(error)
            invalid msg port in connect() or disconnect()

        In a hierarchical block, 'self' with a port registered by
        message_port_register_hier_in() or message_port_register_hier_out()
        connects a message port of the hierarchical block to one of an
        inner block; see message_port_register_hier_in().
        """
        src, srcport, dst, dstport = _port_attributes.endpoints(self, "msg_connect", src, srcport, dst, dstport)
        points = (src, srcport) if dst is None and dstport is None else (src, dst)
        self._call_with_passed_blocks(self._msg_connect_and_log, points, (src, srcport, dst, dstport))

    def msg_disconnect(self, src, srcport, dst=None, dstport=None):
        """
        Disconnect two message ports in the flowgraph.

        If only two arguments are provided, they must be endpoints (block, port)

        The arguments are those of msg_connect(), port objects included:
        tb.msg_disconnect(detector.detections, tuner.freq). A RuntimeError
        is raised for a connection that does not exist.

            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> rx = gr.basic_block("receiver", None, None)
            >>> rx.message_port_register_in(pmt.intern("in"))
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", rx, "in")
            >>> tb.msg_disconnect(tx, "out", rx, "in")
            >>> tb.msg_connect((tx, "out"), (rx, "in"))
            >>> tb.msg_disconnect((tx, "out"), (rx, "in"))
            >>> tb.msg_disconnect(tx, "out", rx, "in")
            Traceback (most recent call last):
                ...
            RuntimeError: disconnect called on non-connected edge!
        """
        src, srcport, dst, dstport = _port_attributes.endpoints(self, "msg_disconnect", src, srcport, dst, dstport)
        points = (src, srcport) if dst is None and dstport is None else (src, dst)
        self._call_with_passed_blocks(self._msg_disconnect_and_log, points, (src, srcport, dst, dstport))

    def disconnect_all(self):
        """
        Disconnect all stream connections in the internal flowgraph, and all blocks connected alone.

        Message connections are not affected.
        """
        self._impl.disconnect_all()
        self._connection_log = [entry for entry in self._connection_log if entry[0] == _MSG]
        self._unwired_keys = []

    def connections(self):
        """
        Return the stream connections of this flowgraph, in the order they were made.

        Each element is a `stream_connection` named tuple (src, src_port, dst, dst_port). src and dst are
        the objects that were passed to connect(); for the external ports of a hierarchical block that is
        the hierarchical block itself. A new list is returned on every call.

            tb.connect(src, filt, sink)
            for src, src_port, dst, dst_port in tb.connections():
                print(src, src_port, "->", dst, dst_port)

        Only what was connected through connect() of this Python object is listed. Connections made with
        primitive_connect(), and those inside the hierarchical blocks used in this flowgraph, are not.
        """
        return [entry[1] for entry in self._connection_log if entry[0] == _STREAM]

    def msg_connections(self):
        """
        Return the message connections of this flowgraph, in the order they were made.

        Each element is a `msg_connection` named tuple (src, src_port, dst, dst_port). src and dst are the
        objects, and the ports the strings or PMTs, that were passed to msg_connect(). A new list is
        returned on every call.

            tb.msg_connect(strobe, "strobe", debug, "print")
            for conn in tb.msg_connections():
                print(conn.src, conn.src_port, "->", conn.dst, conn.dst_port)

        Only what was connected through msg_connect() of this Python object is listed. Connections made
        with primitive_msg_connect(), and those inside the hierarchical blocks used in this flowgraph, are
        not.
        """
        return [entry[1] for entry in self._connection_log if entry[0] == _MSG]

    def blocks(self):
        """
        Return the blocks of this flowgraph: every block that takes part in one of connections() or
        msg_connections(), or that was connected alone with connect(block).

        Each block is listed once, in the order in which the blocks first appear in what is currently
        connected. The elements are the objects that were passed to connect() or msg_connect(). The
        hierarchical block itself is not listed, and a hierarchical block used in this flowgraph is listed
        as one block. A new list is returned on every call.

            tb.connect(src, filt, sink)
            print(tb.blocks())  # [src, filt, sink]

        Like connections(), this only knows what was connected through this Python object.
        """
        seen = {_block_key(self._impl)}
        blocks = []
        for kind, record, src_key, dst_key in self._connection_log:
            if kind == _BLOCK:
                endpoints = ((record, src_key),)
            else:
                endpoints = ((record.src, src_key), (record.dst, dst_key))
            for block, key in endpoints:
                if key not in seen:
                    seen.add(key)
                    blocks.append(block)
        return blocks

    # The methods below keep _connection_log in step with the underlying flowgraph. The decorators hand
    # them basic blocks; _passed_blocks gives back the objects the caller used for these.

    def _call_with_passed_blocks(self, func, points, args):
        """
        Call func(*args), and let it find the objects the caller passed as the block of each of points.
        """
        passed = {}
        for point in points:
            # The elements of a fan (a list of endpoints) are endpoints themselves
            for endpoint in (point if _is_fan(point) else (point,)):
                try:
                    block = endpoint if hasattr(endpoint, "to_basic_block") else endpoint[0]
                    passed.setdefault(_block_key(block.to_basic_block()), block)
                except Exception:
                    # Not usable as an endpoint. The decorator of func raises the error for that.
                    pass
        self._passed_blocks = passed
        try:
            func(*args)
        finally:
            self._passed_blocks = {}

    def _passed_block(self, basic_block):
        return self._passed_blocks.get(_block_key(basic_block), basic_block)

    @_multiple_endpoints
    @_named("connect")
    def _connect_and_log(self, *args):
        self.primitive_connect(*args)
        if len(args) == 1:
            key = _block_key(args[0])
            self._connection_log.append((_BLOCK, self._passed_block(args[0]), key, key))
            self._unwired_keys.append(key)
        else:
            src, src_port, dst, dst_port = args
            record = stream_connection(self._passed_block(src), int(src_port),
                                       self._passed_block(dst), int(dst_port))
            self._connection_log.append((_STREAM, record, _block_key(src), _block_key(dst)))

    @_multiple_endpoints
    @_named("disconnect")
    def _disconnect_and_log(self, *args):
        self.primitive_disconnect(*args)
        log = self._connection_log
        if len(args) == 1:
            key = _block_key(args[0])
            if key in self._unwired_keys:
                # The block was in the list of blocks without stream connections: it is only taken off that
                self._unwired_keys.remove(key)
                self._connection_log = [entry for entry in log if entry[0] != _BLOCK or entry[2] != key]
            else:
                # All stream connections of the block are removed, except those to the external ports
                owner = _block_key(self._impl)
                self._connection_log = [entry for entry in log
                                        if entry[0] != _STREAM or key not in entry[2:] or owner in entry[2:]]
        else:
            src, src_port, dst, dst_port = args
            src_key, dst_key = _block_key(src), _block_key(dst)
            for pos, (kind, record, entry_src, entry_dst) in enumerate(log):
                if (kind == _STREAM and entry_src == src_key and entry_dst == dst_key and
                        record.src_port == int(src_port) and record.dst_port == int(dst_port)):
                    del log[pos]
                    break

    @_typed_endpoints
    def _msg_connect_and_log(self, *args):
        src, src_port, dst, dst_port = args
        src_key, dst_key = _block_key(src), _block_key(dst)
        try:
            self.primitive_msg_connect(*args)
        except TypeError:
            # The arguments did not fit: the C++ hier block was not reached
            raise
        except Exception:
            # The C++ hier block puts the blocks on its list before it checks the ports
            self._add_unwired(src_key, dst_key)
            raise
        self._add_unwired(src_key, dst_key)
        record = msg_connection(self._passed_block(src), src_port, self._passed_block(dst), dst_port)
        self._connection_log.append((_MSG, record, src_key, dst_key))

    def _add_unwired(self, src_key, dst_key):
        if dst_key not in self._unwired_keys:
            self._unwired_keys += [src_key, dst_key]

    @_optional_endpoints
    def _msg_disconnect_and_log(self, *args):
        self.primitive_msg_disconnect(*args)
        src, src_port, dst, dst_port = args
        src_key, dst_key = _block_key(src), _block_key(dst)
        for pos, (kind, record, entry_src, entry_dst) in enumerate(self._connection_log):
            if (kind == _MSG and entry_src == src_key and entry_dst == dst_key and
                    _same_msg_port(record.src_port, src_port) and _same_msg_port(record.dst_port, dst_port)):
                del self._connection_log[pos]
                break

    def message_port_register_hier_in(self, portname, type=_msg_types.typing.Any):
        """
        Register a message port for this hier block

        This makes a message input port of the hierarchical block. It
        is connected to the message input ports of inner blocks with
        msg_connect(self, portname, block, port). The name is a str; a
        ValueError is raised if the port is already registered.

            >>> class counter(gr.basic_block):
            ...     def __init__(self):
            ...         gr.basic_block.__init__(self, "counter", None, None)
            ...         self.message_port_register_in(pmt.intern("in"))
            ...         self.message_port_register_out(pmt.intern("out"))
            ...         self.set_msg_handler(pmt.intern("in"), self.handle)
            ...         self.count = 0
            ...     def handle(self, msg):
            ...         self.count += 1
            ...         self.message_port_pub(pmt.intern("out"), pmt.to_pmt(self.count))
            >>> class counting(gr.hier_block2):
            ...     def __init__(self):
            ...         gr.hier_block2.__init__(self, "counting", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            ...         self.message_port_register_hier_in("in")
            ...         self.message_port_register_hier_out("count")
            ...         self.inner = counter()
            ...         self.msg_connect(self, "in", self.inner, "in")
            ...         self.msg_connect(self.inner, "out", self, "count")
            >>> tx = gr.basic_block("sender", None, None)
            >>> tx.message_port_register_out(pmt.intern("out"))
            >>> blk, last = counting(), counter()
            >>> tb = gr.top_block()
            >>> tb.msg_connect(tx, "out", blk, "in")
            >>> tb.msg_connect(blk, "count", last, "in")
            >>> tb.start()
            >>> tx.message_port_pub(pmt.intern("out"), pmt.intern("a message"))
            >>> while last.count == 0:
            ...     time.sleep(0.01)
            >>> tb.stop()
            >>> tb.wait()
            >>> blk.inner.count, last.count
            (1, 1)
            >>> blk.message_port_register_hier_in("in")
            Traceback (most recent call last):
                ...
            ValueError: hier msg in port by this name already registered

        type is the type of the messages the port takes, one of the types
        of gr.msg_handler(): msg_connect() compares it with the types of
        the ports it is connected to, outside and inside of the hier block,
        and gr.message_ports() shows it. Nothing checks the messages that
        pass. Without it the type is unknown.
        """
        _msg_types.port_spec(type)
        self.primitive_message_port_register_hier_in(pmt.intern(portname))
        _msg_types.add_hier_port(self, 'input', portname, type)

    def message_port_register_hier_out(self, portname, type=_msg_types.typing.Any):
        """
        Register a message port for this hier block

        This makes a message output port of the hierarchical block. The
        message output ports of inner blocks are connected to it with
        msg_connect(block, port, self, portname). The name is a str. See
        message_port_register_hier_in() for an example.

            >>> blk = gr.hier_block2("demo", gr.io_signature(0, 0, 0), gr.io_signature(0, 0, 0))
            >>> blk.message_port_register_hier_out("out")
            >>> blk.message_port_is_hier_out(pmt.intern("out"))
            True

        type is the type of the messages the port sends; see
        message_port_register_hier_in().
        """
        _msg_types.port_spec(type)
        self.primitive_message_port_register_hier_out(pmt.intern(portname))
        _msg_types.add_hier_port(self, 'output', portname, type)

    @_contextlib.contextmanager
    def locked(self):
        """
        Return a context manager that locks the flowgraph for reconfiguration.

        `lock()` is called when the `with` block is entered, and `unlock()` when it is left, be it normally or through
        an exception; an exception from the body is not suppressed. This allows for reconnecting blocks in a running
        flowgraph without forgetting to unlock it afterwards:

            with tb.locked():
                tb.disconnect(src, old)
                tb.connect(src, new)

        As with `lock()` and `unlock()`, this must not be used from within a flowgraph thread (e.g., a block's work
        function), and the flowgraph is only restarted once the outermost lock is released.

        This is exactly as (un)safe as calling `lock()` and `unlock()` by hand. In particular, only the `unlock()` of a
        top block releases Python's global interpreter lock while the flowgraph is restarted; a running flowgraph that
        contains blocks written in Python should hence be locked through its top block, not through a hier block in it.
        """
        self.lock()
        try:
            yield self
        finally:
            self.unlock()

    # def dot_graph(self):
    #     """
    #     Return graph representation in dot language
    #     """
    #     return dot_graph(self._impl)


def _chain_port_sizes(signature):
    """
    Return the item sizes of the ports that a chain exposes for one of its ends.

    The number of ports is min_streams() of the signature, but at least one if
    the signature allows any port at all (max_streams() is not zero).
    """
    nports = signature.min_streams()
    if nports < 1 and signature.max_streams() != 0:
        nports = 1
    return [signature.sizeof_stream_item(port) for port in range(nports)]


def _chain_io_signature(sizes):
    """
    Make an io_signature with exactly one port per entry of sizes.

    A non-empty list of sizes is required, even if there are no ports.
    """
    return _io_signature.makev(len(sizes), len(sizes), sizes or [0])


def chain(name, *blocks):
    """
    Make a hierarchical block from blocks connected in series.

    This replaces the hier_block2 subclass that is otherwise needed for the
    most common case, a few blocks one after the other:

        front_end = gr.chain("front_end", filt, demod)
        tb.connect(src, front_end, sink)

    Args:

    name (str): name of the hierarchical block.

    blocks: one or more blocks, in the order the samples pass through them.
    Anything that can be passed to connect() as a block works: C++ blocks,
    Python blocks, hierarchical blocks and other chains. (block, port) tuples
    are not accepted.

    Returns a gr.hier_block2. It holds references to the blocks, so the caller
    does not have to keep them. They are available, in order, as the tuple
    `_chain_blocks` of the returned block.

    Port rules:

    - Between neighbours, output 0 of a block is connected to input 0 of the
      next one, exactly as connect(blocks[0], blocks[1], ...) does.
    - The inputs of the chain are the inputs of the first block and the
      outputs of the chain are the outputs of the last block: port i of the
      chain is connected to port i of that block and has the same item size.
    - The number of ports is taken from the input signature of the first block
      and from the output signature of the last block. It is min_streams() of
      that signature: a source as first block gives a chain without inputs, a
      sink as last block gives a chain without outputs, and a block that needs
      two inputs gives a chain with two inputs.
    - For a block with a variable number of ports the chain gets the minimum
      number, but at least one if the block allows any port (so a signature of
      1 to unlimited, or 0 to unlimited, streams gives one port). Subclass
      hier_block2 if more of the optional ports are needed.

    The buffer types of the signatures are not carried over; the chain uses
    the default buffer type on its ports. Message ports are not handled: the
    chain has none, and message ports of the blocks are not connected.
    """
    if not isinstance(name, str):
        raise TypeError(f"chain name must be a str, not {type(name).__name__}")
    if not blocks:
        raise ValueError("At least one block required for chain")
    for position, block in enumerate(blocks):
        if not hasattr(block, "to_basic_block"):
            raise TypeError(
                f"chain element {position} is not a block: {type(block).__name__} object has no to_basic_block()")

    first = blocks[0].to_basic_block()
    last = blocks[-1].to_basic_block()
    in_sizes = _chain_port_sizes(first.input_signature())
    out_sizes = _chain_port_sizes(last.output_signature())

    hier = hier_block2(name, _chain_io_signature(in_sizes), _chain_io_signature(out_sizes))
    # Python blocks that are only referenced from C++ get garbage collected.
    hier._chain_blocks = tuple(blocks)

    if len(blocks) > 1:
        hier.connect(*blocks)
    elif not in_sizes and not out_sizes:
        hier.connect(blocks[0])
    for port in range(len(in_sizes)):
        hier.connect((hier, port), (first, port))
    for port in range(len(out_sizes)):
        hier.connect((last, port), (hier, port))
    return hier


# What can know the type of its items: Python blocks and Python hier blocks
_typed_blocks = (_gateway_block, hier_block2)
