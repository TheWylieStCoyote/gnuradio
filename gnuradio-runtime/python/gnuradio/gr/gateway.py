#
# Copyright 2011-2012, 2018, 2020 Free Software Foundation, Inc.
#
# This file is part of GNU Radio
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
#


import collections
import collections.abc
import ctypes
import functools
import inspect
import keyword
import sys

import numpy

from . import gr_python as gr
from .gr_python import io_signature  # , io_signaturev
from .gr_python import block_gateway


########################################################################
# Magic to turn pointers into numpy arrays
# http://docs.scipy.org/doc/numpy/reference/arrays.interface.html
########################################################################
def pointer_to_ndarray(addr, dtype, nitems):
    class array_like(object):
        __array_interface__ = {
            'data': (int(addr), False),
            'typestr': dtype.base.str,
            'descr': dtype.base.descr,
            'shape': (nitems,) + dtype.shape,
            'strides': None,
            'version': 3
        }
    return numpy.asarray(array_like()).view(dtype.base)

########################################################################
# io_signature for Python
########################################################################


class py_io_signature(object):
    """
    Describes the type/number of ports for block input or output.
    """

    # Minimum and maximum number of ports, and a list of numpy types.
    def __init__(self, min_ports, max_ports, type_list):
        """
        Args:

        min_ports (int): minimum number of connected ports.

        max_ports (int): maximum number of connected ports. -1 indicates
        no limit.

        type_list (list[str]): numpy type names for each port. If the
        number of connected ports is greater than the number of types
        provided, the last type in the list is repeated.
        """
        self.__min_ports = min_ports
        self.__max_ports = max_ports
        self.__types = tuple(numpy.dtype(t) for t in type_list)

    def gr_io_signature(self):
        """
        Make/return a gr.io_signature. A non-empty list of sizes is
        required, even if there are no ports.
        """
        return io_signature.makev(self.__min_ports, self.__max_ports,
                                  [t.itemsize for t in self.__types] or [0])

    def port_types(self, nports):
        """
        Return data types for the first nports ports. If nports is
        smaller than the provided type list, return a truncated list. If
        larger, fill with the last type.
        """
        ntypes = len(self.__types)
        if ntypes == 0:
            return ()
        if nports <= ntypes:
            return self.__types[:nports]
        return self.__types + (self.__types[-1],) * (nports - ntypes)

    def __iter__(self):
        """
        Return the iterator over the maximum ports type list.
        """
        return iter(self.port_types(self.__max_ports))

    def __hash__(self):
        return hash((self.__min_ports, self.__max_ports, self.__types))

########################################################################
# Named stream ports
########################################################################


def _check_port_names(names, what):
    """
    Return names as a tuple, after checking that every one is a valid
    Python identifier and that none is repeated. Raises ValueError.
    """
    names = tuple(names)
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError("{}: port name {!r} is not a valid Python identifier".format(what, name))
        if names.count(name) > 1:
            raise ValueError("{}: port name '{}' is used more than once".format(what, name))
    return names


_list_getitem = list.__getitem__


class _named_items(list):
    """
    The list of port buffers that work() receives from a block whose
    signature is a mapping. It is a list in every respect; in addition a
    buffer is found under the name of its port, as an attribute
    (``x.iq``) and as ``x["iq"]``. Each such block has its own subclass,
    made by _named_items_class.
    """
    __slots__ = ()
    _gr_names = {}
    _gr_kind = 'input'

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                key = self._gr_names[key]
            except KeyError:
                raise KeyError("no {} port named '{}'; the {} ports are: {}".format(
                    self._gr_kind, key, self._gr_kind, ', '.join(self._gr_names))) from None
        return _list_getitem(self, key)

    def __getattr__(self, name):
        raise AttributeError("'{}' object has no attribute '{}'; the {} ports are: {}".format(
            type(self).__name__, name, self._gr_kind, ', '.join(self._gr_names)))


def _named_items_class(names, kind, what):
    """Make the subclass of _named_items for the ports called names."""
    def buffer_property(index, name):
        def get(self):
            return _list_getitem(self, index)

        def set(self, value):
            raise AttributeError("'{0}' is the buffer of an {1} port and cannot be replaced; write into "
                                 "it, as in x.{0}[:] = ...".format(name, kind))

        return property(get, set, doc="The buffer of {} port '{}'.".format(kind, name))

    namespace = {'__slots__': (), '_gr_names': {name: i for i, name in enumerate(names)}, '_gr_kind': kind}
    for index, name in enumerate(names):
        if hasattr(_named_items, name):
            raise ValueError("{}: port name '{}' is also an attribute of the list that work() receives; "
                             "choose another name".format(what, name))
        namespace[name] = buffer_property(index, name)
    return type('named_items', (_named_items,), namespace)


def _split_signature(sig, what):
    """
    Give (signature, names) for an in_sig or out_sig as passed by the
    user. A mapping with string keys names its ports: the item types are
    its values, in order. Anything else has no names (names is None) and
    is returned as it is.
    """
    if isinstance(sig, collections.abc.Mapping) and sig and all(isinstance(key, str) for key in sig):
        names = _check_port_names(sig, what)
        for name in names:
            if sig[name] is None:
                raise ValueError("{}: port '{}' needs an item type, not None".format(what, name))
        return [sig[name] for name in names], names
    return sig, None


def _to_py_io_signature(sig):
    """
    The py_io_signature of an in_sig or out_sig that _split_signature
    has been through: itself, or one port per entry of a sequence of
    numpy types. Used for Python blocks and for Python hier blocks.
    """
    if type(sig) is py_io_signature:
        return sig
    return py_io_signature(len(sig), len(sig), sig)


########################################################################
# Stream port objects: what is known about each stream port of a block
########################################################################


class PortTypeWarning(UserWarning):
    """
    Issued by connect() when an output and an input of two Python blocks
    have items of the same size in bytes but of a different type, as in
    4 x complex64 into 8 x float32, or float32 into int32. The connection
    is made, as it always was; the items are read as the other type. If
    that is intended, silence it with
    ``warnings.filterwarnings('ignore', category=gr.PortTypeWarning)``.

    No warning for the same element type in another arrangement (an item
    of shape (4, 8) into a vector of 32) nor between int8 and uint8, the
    two spellings of a byte. Connections that involve a C++ block, or a
    hier block whose signature is a gr.io_signature, are not checked:
    only the item size is known there. A Python hier block declared with
    numpy types counts as a Python block, seen from outside and, for its
    own ports, from inside.

    Also issued inside a hier block declared with numpy types, when one
    of its own ports is connected to a port of an inner block with items
    of another size, as in ``self.connect(self, inner)`` with a float32
    input and an inner block that takes complex64. That connection is
    accepted when it is made and rejected only when the flowgraph is
    started, with an error that names neither the hier block nor its
    port.
    """


def _block_text(block):
    try:
        return "{} '{}'".format(type(block).__name__, block.name())
    except Exception:
        return type(block).__name__


class stream_port(object):
    """
    One stream port of a block: what is known about the items it carries.
    Read-only; obtained from gr.stream_ports(block), gr.stream_port_of(
    endpoint, direction), or the inputs / outputs attributes of a Python
    block. Message ports are a different thing and are not described.

    Attributes:

    block: the block, as it was given.

    direction: 'input' or 'output'.

    index: the port number, as used by connect().

    name: the name of the port (str), or None if it has none.

    itemsize: the size of one item in bytes. Always known.

    dtype: the numpy.dtype of one sample, e.g. dtype('complex64'). None
    if only the item size is known, which is the case for C++ blocks and
    for hier blocks whose signature is a gr.io_signature.

    shape: the shape of one item: () for a plain stream, (1024,) for a
    vector of 1024, (4, 8) for a two-dimensional item. None if dtype is.

    vlen: the number of samples in one item: 1 for a plain stream, 1024
    for a vector of 1024, 32 for shape (4, 8). None if dtype is None.

    Two ports are equal if they are the same port of the same block.
    """
    __slots__ = ('_block', '_direction', '_index', '_name', '_itemsize', '_dtype', '_shape')

    def __init__(self, block, direction, index, name, itemsize, dtype=None):
        if dtype is not None:
            dtype = numpy.dtype(dtype)
            self._shape = tuple(int(n) for n in dtype.shape)
            self._dtype = dtype.base
        else:
            self._shape = None
            self._dtype = None
        self._block = block
        self._direction = direction
        self._index = index
        self._name = name
        self._itemsize = int(itemsize)

    block = property(lambda self: self._block, doc="The block of this port.")
    direction = property(lambda self: self._direction, doc="'input' or 'output'.")
    index = property(lambda self: self._index, doc="The port number.")
    name = property(lambda self: self._name, doc="The name of the port, or None.")
    itemsize = property(lambda self: self._itemsize, doc="The size of one item in bytes.")
    dtype = property(lambda self: self._dtype, doc="The numpy.dtype of one sample, or None if unknown.")
    shape = property(lambda self: self._shape, doc="The shape of one item, () for a stream; None if unknown.")

    @property
    def vlen(self):
        """The number of samples in one item, 1 for a stream; None if unknown."""
        if self._shape is None:
            return None
        vlen = 1
        for n in self._shape:
            vlen *= n
        return vlen

    def _type_text(self, stream_note=False, with_bytes=False):
        # 'complex64', 'complex64 x 1024', 'complex64 x (4, 8)' or, if
        # the type is unknown, '8192 bytes per item'
        if self._dtype is None:
            return '{} bytes per item'.format(self._itemsize)
        text = self._dtype.name if self._dtype.names is None else str(self._dtype)
        if len(self._shape) == 1:
            text += ' x {}'.format(self._shape[0])
        elif self._shape:
            text += ' x {}'.format(self._shape)
        elif stream_note:
            text += ' (a stream)'
        if with_bytes:
            text += ' ({} bytes per item)'.format(self._itemsize)
        return text

    def _port_text(self):
        # "output 0 'power' of power 'power'"
        return '{} {}{} of {}'.format(self._direction, self._index,
                                      '' if self._name is None else " '{}'".format(self._name),
                                      _block_text(self._block))

    def __repr__(self):
        return '<gr.stream_port {}: {}>'.format(self._port_text(), self._type_text())

    def __eq__(self, other):
        if not isinstance(other, stream_port):
            return NotImplemented
        return (self._block is other._block and self._direction == other._direction and
                self._index == other._index)

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self):
        return hash((id(self._block), self._direction, self._index))


class _stream_port_tuple(tuple):
    """
    The stream ports of one side of a block: a tuple of gr.stream_port
    with two more attributes, min_streams and max_streams, the least and
    the greatest number of ports that may be connected, as in the
    io_signature of the block (max_streams is -1 for no limit).
    """

    def __new__(cls, ports, min_streams, max_streams):
        self = tuple.__new__(cls, ports)
        self.min_streams = min_streams
        self.max_streams = max_streams
        return self


def _port_signature(block, direction):
    try:
        signature = block.input_signature() if direction == 'input' else block.output_signature()
        return signature, signature.min_streams(), signature.max_streams()
    except AttributeError:
        raise TypeError("{!r} is not a block: it has no stream signature".format(block)) from None


def _port_names(block, direction):
    names = getattr(block, '_gr_port_names', None)
    if type(names) is not tuple or len(names) != 2:
        return ()
    return names[0 if direction == 'input' else 1] or ()


def _hier_port_types(block, direction):
    # The py_io_signature of one side of a Python hier block that was
    # declared with numpy types; None for anything else.
    types = getattr(block, '_gr_port_types', None)
    if type(types) is not tuple or len(types) != 2:
        return None
    return types[0 if direction == 'input' else 1]


def _make_stream_ports(block, direction, only=None):
    """
    The declared ports of one side of block as a _stream_port_tuple; or,
    with only, just the port of that number (IndexError if the block
    cannot have it).
    """
    signature, min_streams, max_streams = _port_signature(block, direction)
    if only is None:
        indices = range(max_streams if max_streams >= 0 else max(min_streams, 1))
    else:
        if only < 0 or (max_streams >= 0 and only >= max_streams):
            raise IndexError("{} has no {} port {} (number of {} ports: {})".format(
                _block_text(block), direction, only, direction,
                max_streams if min_streams == max_streams else
                '{} or more'.format(min_streams) if max_streams < 0 else
                '{} to {}'.format(min_streams, max_streams)))
        indices = (only,)

    types = ()
    if indices:
        if isinstance(block, gateway_block):
            py_signature = block.in_sig() if direction == 'input' else block.out_sig()
        else:
            py_signature = _hier_port_types(block, direction)
        if py_signature is not None:
            types = py_signature.port_types(indices[-1] + 1)
    names = _port_names(block, direction)
    ports = [stream_port(block, direction, i,
                         names[i] if i < len(names) else None,
                         signature.sizeof_stream_item(i),
                         types[i] if i < len(types) else None)
             for i in indices]
    if only is not None:
        return ports[0]
    return _stream_port_tuple(ports, min_streams, max_streams)


def stream_ports(block):
    """
    The stream ports of any block as a pair (inputs, outputs). Each is a
    tuple of gr.stream_port objects, one per declared port:

        inputs, outputs = gr.stream_ports(blk)
        outputs[0].itemsize     # 8192
        outputs[0].dtype        # dtype('complex64'), or None
        outputs[0].vlen         # 1024, or None

    A Python block (gr.sync_block and the like) knows the numpy type of
    its items, so dtype, shape and vlen are set, and so does a Python
    hier block whose ports were declared with numpy types
    (gr.hier_block2("name", in_sig=[numpy.complex64], ...)). For a C++
    block and for a hier block whose signature is a gr.io_signature only
    itemsize is known and dtype, shape and vlen are None. Names are
    those of input_names() / output_names() of Python blocks and Python
    hier blocks; None elsewhere.

    A block that takes a variable number of streams has, in addition to
    the ports listed, inputs.min_streams and inputs.max_streams (and the
    same for outputs): the least and the greatest number of ports that
    may be connected, max_streams being -1 for no limit. Listed are all
    the ports up to max_streams; without a limit, the ports that must be
    connected, and at least one. gr.stream_port_of gives any single
    port, including those past the end of such a list.

    Message ports are not included (see message_ports_in()).
    """
    return _make_stream_ports(block, 'input'), _make_stream_ports(block, 'output')


def stream_port_of(endpoint, direction):
    """
    The gr.stream_port of an endpoint as connect() takes it: a block
    (its port 0) or a (block, port) pair, where port is a number or,
    for a block with port names, a name. direction is 'output' for an
    endpoint used as a source and 'input' for one used as a destination:

        port = gr.stream_port_of((fft, 0), 'output')
        port.itemsize, port.dtype, port.vlen

    Works for every block; see gr.stream_ports for what is known of
    each kind. The block is described as seen from outside: inside a
    hier block, a source that is the hier block itself is one of its
    'input' ports.

    Raises IndexError for a port number the block cannot have, ValueError
    for an unknown name or direction, TypeError for anything that is not
    an endpoint.
    """
    if direction not in ('input', 'output'):
        raise ValueError("direction must be 'input' or 'output', not {!r}".format(direction))
    if hasattr(endpoint, 'to_basic_block'):
        block, port = endpoint, 0
    else:
        try:
            block, port = endpoint
        except (TypeError, ValueError):
            raise TypeError("an endpoint is a block or a (block, port) pair, not {!r}".format(endpoint)) from None
    if isinstance(port, str):
        _port_signature(block, direction)
        names = _port_names(block, direction)
        if port not in names:
            raise ValueError("{} has no {} port named '{}'{}".format(
                _block_text(block), direction, port,
                '; its {} ports are: {}'.format(direction, ', '.join(
                    str(i) if name is None else name for i, name in enumerate(names))) if any(names) else ''))
        port = names.index(port)
    elif isinstance(port, bool) or not hasattr(port, '__index__'):
        raise TypeError("a port is a number or a name, not {!r}".format(port))
    return _make_stream_ports(block, direction, int(port))


class _stream_ports_attribute(object):
    # The inputs / outputs attributes of Python blocks. Deliberately not
    # a property: without __set__ an instance attribute of the same name
    # takes precedence, so a block that keeps its own self.inputs or
    # self.outputs works as it did.
    def __init__(self, direction):
        self._direction = direction
        self.__doc__ = (
            "The {0} stream ports of this block: a tuple of gr.stream_port, one per port, each with dtype, "
            "vlen, shape, itemsize, name, index, direction and block; see gr.stream_ports. Message ports are "
            "not included. A block may use the name `{0}s` for an attribute of its own, which then replaces "
            "this one; gr.stream_ports(block) works regardless.".format(direction))

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return _make_stream_ports(obj, self._direction)


########################################################################
# gr.ports: the ports of a block, taken from the signature of work()
########################################################################


class _unset_type(object):
    # The default of in_sig/out_sig: "not given". None cannot be used for
    # this, because in_sig=None has always meant "no ports".
    __slots__ = ()

    def __repr__(self):
        return '<not given>'


_UNSET = _unset_type()

_ports_spec = collections.namedtuple(
    '_ports_spec', 'in_names in_types out_types out_tuple size_param out_names in_place general')


class _ports_info(object):
    """
    What gr.ports found in the signature of a work function. Reachable
    as ``type(blk).work.__gr_ports__``. Read-only and provisional: the
    attributes may change when ports become objects of their own.

    in_names (tuple[str]): the names of the input ports (parameter names).

    in_types (tuple[numpy.dtype]): the item types of the input ports.

    out_types (tuple[numpy.dtype]): the item types of the output ports.

    size_param (str or None): the name of the ``int`` parameter of a
    source, which receives the number of items wanted.

    out_names (tuple[str]): the names of the output ports, if they are
    keyword-only parameters; empty if the function returns its items.

    in_place (bool): True if the function fills its output buffers
    (keyword-only parameters, or general_work), False if it returns
    its items.
    """
    __slots__ = ('_fn', '_spec')

    def __init__(self, fn, spec=None):
        self._fn = fn
        self._spec = spec

    def _resolve(self):
        # Only does work when an annotation was a string that could not
        # be evaluated when the function was decorated.
        if self._spec is None:
            try:
                self._spec = _parse_ports(self._fn)
            except NameError as e:
                raise TypeError("gr.ports: cannot evaluate the annotations of {}(): {}".format(
                    self._fn.__qualname__, e)) from None
        return self._spec

    in_names = property(lambda self: self._resolve().in_names)
    in_types = property(lambda self: self._resolve().in_types)
    out_types = property(lambda self: self._resolve().out_types)
    size_param = property(lambda self: self._resolve().size_param)
    out_names = property(lambda self: self._resolve().out_names)
    in_place = property(lambda self: self._resolve().in_place)

    def __repr__(self):
        if self._spec is None:
            return '<gr.ports of {}: annotations not evaluated yet>'.format(self._fn.__qualname__)
        if self.out_names:
            outputs = ', '.join('{}: {}'.format(n, t) for n, t in zip(self.out_names, self.out_types))
        else:
            outputs = ', '.join(str(t) for t in self.out_types)
        return '<gr.ports of {}: in ({}) out ({}){}>'.format(
            self._fn.__qualname__,
            ', '.join('{}: {}'.format(n, t) for n, t in zip(self.in_names, self.in_types)),
            outputs, ' in place' if self.in_place else '')


def _eval_str_signature(fn):
    """inspect.signature(fn, eval_str=True) for Python < 3.10."""
    def evaluate(annotation):
        if isinstance(annotation, str):
            return eval(annotation, fn.__globals__)
        return annotation

    sig = inspect.signature(fn)
    return sig.replace(
        parameters=[p.replace(annotation=evaluate(p.annotation)) for p in sig.parameters.values()],
        return_annotation=evaluate(sig.return_annotation))


def _port_dtype(annotation, where):
    """Turn the annotation of one port into a numpy dtype."""
    hint = ''
    if annotation is inspect.Signature.empty:
        raise TypeError("gr.ports: {} needs an annotation giving the item type of the port, "
                        "such as numpy.float32 or (numpy.complex64, 1024)".format(where))
    if annotation is None:
        raise TypeError("gr.ports: {} is annotated None, which is not an item type".format(where))
    if isinstance(annotation, tuple):
        # numpy reads (A, B) with two types as "A viewed as B"; only the
        # vector form (type, length) is a port.
        shape = annotation[1] if len(annotation) == 2 else None
        if not (type(shape) is int or (
                isinstance(shape, tuple) and shape and all(type(n) is int for n in shape))):
            raise TypeError("gr.ports: {} is annotated {!r}; a tuple is a vector port (type, length). "
                            "For several output ports write -> tuple[A, B]".format(where, annotation))
        annotation = tuple(annotation)
    elif getattr(annotation, '__origin__', None) is tuple or annotation is tuple:
        hint = " (tuple[A, B] is only understood as the whole return annotation)"
    try:
        dtype = numpy.dtype(annotation)
    except Exception as e:
        raise TypeError("gr.ports: {} is annotated {!r}, which numpy cannot use as an item type: {}".format(
            where, annotation, e)) from None
    if dtype.itemsize == 0 or dtype.hasobject:
        raise TypeError("gr.ports: {} is annotated {!r}, which is not an item type of fixed size{}".format(
            where, annotation, hint))
    return dtype


def _port_parameters(fn, sig):
    """
    Check the parameter list of fn; return the parameters after self as
    two lists: the positional ones (inputs) and the keyword-only ones
    (outputs that are filled in place).
    """
    name = fn.__qualname__
    params = list(sig.parameters.values())
    if not params or params[0].kind not in (inspect.Parameter.POSITIONAL_ONLY,
                                            inspect.Parameter.POSITIONAL_OR_KEYWORD):
        raise TypeError("gr.ports: {}() must be a method: its first parameter must be self".format(name))
    params = params[1:]
    for p in params:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError("gr.ports: {}(): '{}{}' is not supported, every input port needs a "
                            "parameter of its own".format(
                                name, '*' if p.kind is inspect.Parameter.VAR_POSITIONAL else '**', p.name))
        if p.default is not inspect.Parameter.empty:
            raise TypeError("gr.ports: {}(): parameter '{}' must not have a default value".format(name, p.name))
    return ([p for p in params if p.kind is not inspect.Parameter.KEYWORD_ONLY],
            [p for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY])


def _parse_ports(fn):
    """
    Read the ports of a block from the signature of its work function.
    Raises TypeError for what is not understood, and NameError if an
    annotation is a string naming something that is not defined (yet).
    """
    name = fn.__qualname__
    try:
        if sys.version_info >= (3, 10):
            sig = inspect.signature(fn, eval_str=True)
        else:
            sig = _eval_str_signature(fn)
    except NameError:
        raise
    except Exception as e:
        raise TypeError("gr.ports: cannot evaluate the annotations of {}(): {}: {}".format(
            name, type(e).__name__, e)) from None

    general = fn.__name__ == 'general_work'
    positional, keyword_only = _port_parameters(fn, sig)
    if keyword_only or general:
        return _parse_in_place_ports(fn, sig, positional, keyword_only, general)

    in_names = []
    in_types = []
    size_param = None
    for p in positional:
        if p.annotation is int:
            if size_param is not None:
                raise TypeError("gr.ports: {}(): only one int parameter is allowed, got '{}' and '{}'".format(
                    name, size_param, p.name))
            size_param = p.name
        else:
            in_names.append(p.name)
            in_types.append(_port_dtype(p.annotation, "{}(): parameter '{}'".format(name, p.name)))
    if size_param is not None and in_names:
        raise TypeError("gr.ports: {}(): int parameter '{}' is only allowed in a source, that is without "
                        "input ports; int means 'the number of items wanted' here. For a port of "
                        "integers use a numpy type such as numpy.int32".format(name, size_param))

    ret = sig.return_annotation
    out_tuple = False
    if ret is inspect.Signature.empty or ret is None:
        out_types = []
    elif getattr(ret, '__origin__', None) is tuple and not isinstance(ret, tuple):
        # tuple[A, B] or typing.Tuple[A, B]: one output port per entry
        args = tuple(getattr(ret, '__args__', ()))
        if not args or args == ((),) or Ellipsis in args:
            raise TypeError("gr.ports: {}(): return annotation {!r} must list one item type per output "
                            "port, as in tuple[A, B]; use -> None for a block without outputs".format(name, ret))
        out_tuple = True
        out_types = [_port_dtype(a, "{}(): entry {} of the return annotation".format(name, i))
                     for i, a in enumerate(args)]
    else:
        out_types = [_port_dtype(ret, "{}(): the return annotation".format(name))]

    if size_param is not None and not out_types:
        raise TypeError("gr.ports: {}(): int parameter '{}' asks for the number of items wanted, but "
                        "there is no output port; add a return annotation".format(name, size_param))
    if not in_names and not out_types:
        raise TypeError("gr.ports: {}() declares neither input nor output ports".format(name))
    return _ports_spec(tuple(in_names), tuple(in_types), tuple(out_types), out_tuple, size_param,
                       (), False, False)


def _parse_in_place_ports(fn, sig, positional, keyword_only, general):
    """
    The ports of a function that fills its output buffers: positional
    parameters are the inputs, keyword-only parameters the outputs.
    """
    name = fn.__qualname__
    for p in positional:
        if p.annotation is int:
            if general:
                why = "general_work finds the number of items wanted as the length of its output buffers"
            else:
                why = ("the keyword-only parameters are the output buffers, and their length is the "
                       "number of items wanted")
            raise TypeError("gr.ports: {}(): int parameter '{}' is not needed here: {}. For a port of "
                            "integers use a numpy type such as numpy.int32".format(name, p.name, why))
    ret = sig.return_annotation
    if not (ret is inspect.Signature.empty or ret is None or ret is int):
        if general and not keyword_only:
            raise TypeError("gr.ports: {}(): general_work cannot return its items (return annotation {!r}), "
                            "since it must also say what it consumed. Make every output port a "
                            "keyword-only parameter, fill it, call self.consume() or "
                            "self.consume_each(), and return the number of items produced".format(name, ret))
        raise TypeError("gr.ports: {}() mixes the two forms: it has keyword-only parameters ({}), which "
                        "are output buffers to fill, and the return annotation {!r}. Either return the "
                        "items (-> item type, no keyword-only parameters), or fill the buffers and "
                        "return the number of items (no return annotation, -> None or -> int)".format(
                            name, ', '.join("'{}'".format(p.name) for p in keyword_only), ret))
    in_types = [_port_dtype(p.annotation, "{}(): parameter '{}'".format(name, p.name)) for p in positional]
    out_types = [_port_dtype(p.annotation, "{}(): keyword-only parameter '{}'".format(name, p.name))
                 for p in keyword_only]
    if not positional and not keyword_only:
        raise TypeError("gr.ports: {}() declares neither input nor output ports".format(name))
    return _ports_spec(tuple(p.name for p in positional), tuple(in_types), tuple(out_types), False, None,
                       tuple(p.name for p in keyword_only), True, general)


def _block_desc(blk):
    try:
        return "{} '{}'".format(type(blk).__name__, blk.name())
    except Exception:
        return type(blk).__name__


def _is_work_done(result):
    if type(result) is int:
        return result == -1
    return isinstance(result, gr.work_return_t) and result == gr.WORK_DONE


def _store_outputs(blk, spec, input_items, output_items, result):
    """Copy what a gr.ports work function returned into the output buffers."""
    nout = len(spec.out_types)
    if type(result) is not numpy.ndarray and _is_work_done(result):
        return -1
    if nout == 0:
        if result is not None:
            raise TypeError("{}: work() has no output ports, so it must return None (all input items "
                            "are consumed) or gr.WORK_DONE, not {!r}".format(_block_desc(blk), result))
        # What the gateway expects from a block that used all its input:
        # the number of output items this call was made for.
        return (len(input_items[0]) - (blk.history() - 1)) * blk._interp // blk._decim
    if result is None:
        raise TypeError("{}: work() returned None; it must return the items of its output port{} "
                        "(or gr.WORK_DONE to finish)".format(_block_desc(blk), 's' if nout > 1 else ''))
    if len(output_items) != nout:
        raise ValueError("{}: work() got {} output buffers for its {} output ports".format(
            _block_desc(blk), len(output_items), nout))
    if spec.out_tuple:
        if not isinstance(result, (tuple, list)) or len(result) != nout:
            raise TypeError("{}: work() must return a tuple of {} arrays, one per output port, not {}".format(
                _block_desc(blk), nout,
                "{} of them".format(len(result)) if isinstance(result, (tuple, list))
                else type(result).__name__))
    else:
        result = (result,)

    produced = None
    for port in range(nout):
        out = output_items[port]
        res = numpy.asarray(result[port])
        if res.ndim == 0:
            raise TypeError("{}: output port {}: work() returned a single value ({!r}); it must return "
                            "an array with one entry per item".format(_block_desc(blk), port, result[port]))
        k = res.shape[0]
        if produced is None:
            produced = k
        elif k != produced:
            raise ValueError("{}: output port {}: work() returned {} items, but {} items for output "
                             "port 0; all output ports must get the same number of items".format(
                                 _block_desc(blk), port, k, produced))
        if k == 0:
            continue
        if k > out.shape[0]:
            interp, decim = blk._interp, blk._decim
            if decim != 1:
                why = " ({} input items offered, decimation {})".format(out.shape[0] * decim, decim)
            elif interp != 1:
                why = " ({} input items to use, interpolation {})".format(out.shape[0] // interp, interp)
            else:
                why = ""
            raise ValueError("{}: output port {}: work() returned {} items, but the output buffer "
                             "takes at most {}{}".format(_block_desc(blk), port, k, out.shape[0], why))
        if res.shape[1:] != out.shape[1:]:
            raise ValueError("{}: output port {}: work() returned items of shape {}, but the port's "
                             "items have shape {} ({})".format(
                                 _block_desc(blk), port, res.shape[1:], out.shape[1:], spec.out_types[port]))
        if res.dtype != out.dtype and not numpy.can_cast(res.dtype, out.dtype, 'same_kind'):
            raise TypeError("{}: output port {}: work() returned {} items, which cannot be stored in "
                            "a {} port without losing information; convert explicitly".format(
                                _block_desc(blk), port, res.dtype, out.dtype))
        numpy.copyto(out[:k], res, casting='same_kind')

    if blk._interp != 1 and produced % blk._interp:
        raise ValueError("{}: work() returned {} items; an interp_block must return a multiple of its "
                         "interpolation {} ({} items for each input item used)".format(
                             _block_desc(blk), produced, blk._interp, blk._interp))
    return produced


_TWO_FORMS = ("either fill the output buffers (keyword-only parameters) and return the number of items, "
              "or return the items (declare the outputs as the return annotation instead, without "
              "keyword-only parameters)")


def _in_place_result(blk, method, general, output_items, result):
    """The number of items produced, from what an in-place gr.ports function returned."""
    space = len(output_items[0]) if output_items else 0
    if result is None:
        return space
    if type(result) is not int:
        if isinstance(result, gr.work_return_t) or isinstance(result, numpy.integer):
            result = int(result)
        elif isinstance(result, (numpy.ndarray, tuple, list)):
            raise TypeError("{}: {}() fills its output buffers in place, so it must return the number of "
                            "items produced (or None for all of them, or gr.WORK_DONE), not {}. A block "
                            "does one or the other: {}".format(
                                _block_desc(blk), method,
                                'an array' if isinstance(result, numpy.ndarray) else 'a ' + type(result).__name__,
                                _TWO_FORMS))
        else:
            raise TypeError("{}: {}() must return the number of items produced as an int (or None for all "
                            "{} of them, or gr.WORK_DONE to finish), not {!r} ({})".format(
                                _block_desc(blk), method, space, result, type(result).__name__))
    if 0 <= result <= space:
        if blk._interp != 1 and result % blk._interp:
            raise ValueError("{}: {}() returned {}; an interp_block must produce a multiple of its "
                             "interpolation {} ({} items for each input item used)".format(
                                 _block_desc(blk), method, result, blk._interp, blk._interp))
        return result
    if result == -1 or (result == -2 and general):
        return result
    if result == -2:
        raise ValueError("{}: {}() returned gr.WORK_CALLED_PRODUCE (-2), which is only understood from "
                         "general_work of a gr.basic_block".format(_block_desc(blk), method))
    if result < 0:
        raise ValueError("{}: {}() returned {}; the number of items produced cannot be negative (to "
                         "finish return gr.WORK_DONE, which is -1)".format(_block_desc(blk), method, result))
    if not output_items:
        raise ValueError("{}: {}() returned {}, but the block has no output ports: return None or 0".format(
            _block_desc(blk), method, result))
    interp, decim = blk._interp, blk._decim
    if decim != 1:
        why = " ({} input items offered, decimation {})".format(space * decim, decim)
    elif interp != 1:
        why = " ({} input items to use, interpolation {})".format(space // interp, interp)
    else:
        why = ""
    raise ValueError("{}: {}() returned {}, but the output buffer{} only {} items{}".format(
        _block_desc(blk), method, result, 's take' if len(output_items) > 1 else ' takes', space, why))


def _in_place_work(fn, info, nin, out_names):
    """The classic (input_items, output_items) method around an in-place gr.ports function."""
    nout = len(out_names)
    method = fn.__name__
    general = method == 'general_work'

    def count_error(self, input_items, output_items):
        return ValueError("{}: {}() got {} input and {} output buffers for its {} input and {} output "
                          "ports".format(_block_desc(self), method, len(input_items), len(output_items),
                                         nin, nout))

    # Each of the common shapes gets a body without loops: this runs
    # once per call of work.
    if nout == 1:
        out_name, = out_names

        @functools.wraps(fn)
        def work(self, input_items, output_items):
            if len(input_items) != nin or len(output_items) != 1:
                raise count_error(self, input_items, output_items)
            out = output_items[0]
            result = fn(self, *input_items, **{out_name: out})
            if result is None:
                return len(out)
            if type(result) is int and 0 <= result <= len(out) and self._interp == 1:
                return result
            return _in_place_result(self, method, general, output_items, result)
    else:
        @functools.wraps(fn)
        def work(self, input_items, output_items):
            if len(input_items) != nin or len(output_items) != nout:
                raise count_error(self, input_items, output_items)
            result = fn(self, *input_items, **dict(zip(out_names, output_items)))
            if result is None:
                return len(output_items[0]) if nout else 0
            return _in_place_result(self, method, general, output_items, result)

    work.__gr_ports__ = info
    return work


def _ports_work(fn):
    if not inspect.isfunction(fn):
        raise TypeError("gr.ports must decorate the work method of a block, not {!r}".format(fn))
    spec = None
    positional, keyword_only = _port_parameters(fn, inspect.signature(fn))
    try:
        spec = _parse_ports(fn)
    except NameError:
        # A string annotation names something that is not defined yet:
        # try again when the first block is made.
        pass
    info = _ports_info(fn, spec)
    if keyword_only or fn.__name__ == 'general_work':
        return _in_place_work(fn, info, len(positional), tuple(p.name for p in keyword_only))

    @functools.wraps(fn)
    def work(self, input_items, output_items):
        spec = info._spec or info._resolve()
        if spec.size_param is not None:
            result = fn(self, len(output_items[0]))
        else:
            if len(input_items) != len(spec.in_names):
                raise ValueError("{}: work() got {} input buffers for its {} input ports".format(
                    _block_desc(self), len(input_items), len(spec.in_names)))
            result = fn(self, *input_items)
        return _store_outputs(self, spec, input_items, output_items, result)

    work.__gr_ports__ = info
    return work


def ports(*args, **kwargs):
    """
    Declare the ports of a Python block on its work method.

    Without the decorator a block states its ports twice: as in_sig and
    out_sig in __init__, and again in work, which indexes input_items
    and output_items. With it, work is a function of its input ports
    that returns its output, and the block's signature is read from the
    annotations::

        class scaled_power(gr.sync_block):
            def __init__(self, gain=1.0):
                gr.sync_block.__init__(self, "scaled_power")
                self.gain = gain

            @gr.ports
            def work(self, iq: np.complex64, ref: np.float32) -> np.float32:
                return self.gain * np.abs(iq) ** 2 * ref

    Inputs: every parameter after self is one input port, in order. Its
    annotation is the item type: anything numpy.dtype() accepts in an
    io signature, including (np.complex64, 1024) for a port of vectors.
    The parameter receives the numpy view of the input buffer that the
    classic work finds in input_items[i], of shape (n,) or (n, 1024).
    The parameter name is the name of the port, which connect accepts
    in place of the port number: tb.connect(src, (blk, "ref")). In a string
    annotation (from __future__ import annotations) write an expression
    such as "np.float32", not a numpy type name such as "float32".

    Outputs: the return annotation. One type is one output port, and
    work returns one array (or anything numpy.asarray() accepts) with
    one entry per item. ``-> tuple[A, B]`` (or typing.Tuple[A, B]) is
    one output port per entry, and work returns a tuple of that many
    arrays, all of the same length. A plain tuple ``-> (np.float32,
    1024)`` is one port of vectors, as in out_sig; among several
    outputs it needs the builtin form, ``-> tuple[(np.float32, 1024),
    np.float32]`` (Python 3.9), since typing.Tuple refuses it.

    Sinks: without return annotation, or with ``-> None``, the block has
    no outputs. work returns None, and all the input items it was given
    count as consumed.

    Sources: a block without input ports may take one parameter
    annotated int, as in ``def work(self, n: int) -> np.float32``. It
    receives the number of items the output buffer can take; int is
    only understood this way in a source. Returning fewer than n items
    is fine. A source returning no items is called again after a pause
    (the block's blkd_input_timer_value(), 250 ms unless changed).

    Finishing: work returns gr.WORK_DONE (or -1) instead of data, which
    means the same as in the classic form: the block is done and
    produces nothing in this call. This holds for every kind of block.

    The result: the number of items returned is the number of items
    produced; it may be less than the output buffer takes, but not
    more, and the item shape must be the port's. The data is copied
    into the output buffer with numpy's 'same_kind' casting: float64
    results are stored in a float32 port, since numpy arithmetic often
    promotes, but complex results in a float port, or float results in
    an integer port, raise TypeError. A single value (scalar) is an
    error. An empty result produces nothing. Returning (a view of) an
    input array is fine.

    Kinds of blocks: in a gr.sync_block the items returned are also the
    input items consumed. In a gr.decim_block, work is given
    k * decim input items and returns at most k items; each item
    returned consumes decim input items. In a gr.interp_block, work is
    given k input items and returns at most k * interp items, a
    multiple of interp; every interp items returned consume one input
    item. A block with history gets history() - 1 more input items than
    that, as in the classic form.

    Filling the outputs in place: instead of returning its items, work
    may take its output buffers as keyword-only parameters and write
    into them, which saves the copy::

        @gr.ports
        def work(self, x: np.complex64, *, out: np.complex64):
            np.multiply(x, 2, out=out)

    Every keyword-only parameter is one output port, in order; the
    annotation is the item type and the name is the name of the port,
    as for the inputs. The parameter receives the numpy view of the output
    buffer that the classic work finds in output_items[i]; assign to
    its items (``out[:] = ...``, ``out[:n] = ...``, ``out=out``), since
    ``out = ...`` only rebinds the name. work then returns the number
    of items produced, as the classic work does: None (or no return
    statement) means all of len(out); an int n means the first n items
    of every output, 0 <= n <= len(out), and a multiple of interp in an
    interp_block; gr.WORK_DONE (or -1) finishes. Anything else is an
    error: a bool, a float, a negative number, more than len(out), and
    an array (TypeError: the items are either returned or filled in).
    Such a work has no return annotation, or ``-> None`` or ``-> int``;
    keyword-only parameters together with an item type as return
    annotation are refused when the class is made. A source is
    ``def work(self, *, out: np.float32)``: len(out) is the number of
    items wanted, so there is no int parameter. A block without output
    ports has nothing to fill and is written in the returning form.
    The lengths are those of the classic work: len(x) == len(out) in a
    sync_block, len(out) * decim in a decim_block, len(out) // interp
    in an interp_block, plus history() - 1.

    general_work of a gr.basic_block only has the in-place form, since
    it must also say what it consumed::

        @gr.ports
        def general_work(self, a: np.float32, b: np.float32, *, out: np.float32):
            n = min(len(a), len(b), len(out))
            out[:n] = a[:n] + b[:n]
            self.consume_each(n)
            return n

    It is the classic general_work with its arguments spread out: the
    positional parameters are the input buffers, each with its own
    length; the keyword-only parameters are the output buffers;
    self.consume(i, n) or self.consume_each(n) report what was used;
    the return value is the number of items produced, with the rules
    above (None: all of len(out), or nothing in a block without
    outputs), and gr.WORK_CALLED_PRODUCE after self.produce(). forecast
    stays the block's own method. A general_work without keyword-only
    parameters is a block without output ports.

    Not supported yet: arguments to the decorator (reserved). Message
    ports are declared as before.

    Cost: the returning form makes one copy per output port and call;
    the in-place form makes none and costs about as much as the
    classic work(self, input_items, output_items), which remains, and
    every decorated work can still be called that way.

    in_sig and out_sig may then be left out of __init__; if given, they
    must agree with the annotations, and a mapping must also give the
    ports the names of the parameters. The outputs of a work that
    returns its items have no names, unless out_sig is given as a
    mapping: out_sig={"power": np.float32}. What was found is available as
    ``type(blk).work.__gr_ports__`` (provisional).
    gr.basic_block takes its signatures from general_work in the same way.
    """
    if kwargs:
        raise TypeError("gr.ports: arguments ({}) are not supported yet; use a bare @gr.ports".format(
            ', '.join(sorted(kwargs))))
    if not args:
        return _ports_work
    if len(args) != 1:
        raise TypeError("gr.ports: arguments are not supported yet; use a bare @gr.ports")
    return _ports_work(args[0])


def _missing_arguments(blk_class, names):
    """The TypeError Python raises for missing required arguments."""
    quoted = ["'{}'".format(n) for n in names]
    if len(quoted) > 2:
        listed = ', '.join(quoted[:-1]) + ', and ' + quoted[-1]
    else:
        listed = ' and '.join(quoted)
    return TypeError("{}__init__() missing {} required positional argument{}: {}".format(
        blk_class + '.' if sys.version_info >= (3, 10) else '', len(quoted),
        's' if len(quoted) > 1 else '', listed))


def _same_signature(sig, types):
    if type(sig) is py_io_signature:
        gr_sig = sig.gr_io_signature()
        return (gr_sig.min_streams() == gr_sig.max_streams() == len(types) and
                tuple(sig.port_types(len(types))) == types)
    return tuple(numpy.dtype(t) for t in (sig or ())) == types


def _block_signatures(blk, blk_class, name, in_sig, out_sig, method='work', **required):
    """
    Give the io signatures to make blk with: those passed to __init__,
    or those of a work method (general_work in a basic_block) decorated
    with gr.ports.
    """
    info = getattr(getattr(type(blk), method), '__gr_ports__', None)
    if method == 'work':
        if getattr(type(blk).general_work, '__gr_ports__', None) is not None:
            raise TypeError("{} '{}': gr.ports is on general_work, which only a gr.basic_block calls; a "
                            "gr.{} calls work".format(type(blk).__name__, name, blk_class))
    elif info is not None and not info._fn.__name__ == 'general_work':
        raise TypeError("{} '{}': the general_work decorated with gr.ports must be a function named "
                        "general_work, not {}()".format(type(blk).__name__, name, info._fn.__qualname__))
    if info is None:
        missing = [n for n, v in (('in_sig', in_sig), ('out_sig', out_sig)) if v is _UNSET]
    else:
        missing = []
    missing += [n for n, v in required.items() if v is _UNSET]
    if missing:
        raise _missing_arguments(blk_class, missing)
    if info is None:
        return in_sig, out_sig

    spec = info._spec or info._resolve()
    signatures = []
    # The outputs of a function that returns its items have no names of
    # their own: a mapping given as out_sig may name them.
    for which, given, types, names, named in (('in_sig', in_sig, spec.in_types, spec.in_names, True),
                                              ('out_sig', out_sig, spec.out_types, spec.out_names, spec.in_place)):
        if given is not _UNSET:
            plain, given_names = _split_signature(given, "{} '{}': {}".format(type(blk).__name__, name, which))
            if not _same_signature(plain, types):
                raise ValueError("{} '{}': {}={!r} differs from the ports that gr.ports found on {}(): [{}]. "
                                 "Leave {} out, or make them agree".format(
                                     type(blk).__name__, name, which, given, info._fn.__qualname__,
                                     ', '.join(str(t) for t in types), which))
            if not named:
                names = given_names or ()
            elif given_names is not None and given_names != names:
                raise ValueError("{} '{}': {} names its ports {}, but the parameters of {}() name them {}. "
                                 "Leave {} out, or make them agree".format(
                                     type(blk).__name__, name, which, ', '.join(given_names),
                                     info._fn.__qualname__, ', '.join(names), which))
        signatures.append(dict(zip(names, types)) if names else list(types))
    return signatures


def _reject_ports(work, what):
    if getattr(work, '__gr_ports__', None) is not None:
        raise TypeError("{}: gr.ports is on work, but a gr.basic_block calls general_work. Decorate "
                        "general_work (outputs as keyword-only parameters; it must report what it "
                        "consumed on each input), or use gr.sync_block, gr.decim_block or "
                        "gr.interp_block".format(what))


########################################################################
# The guts that make this into a gr block
########################################################################


class gateway_block(object):

    def __init__(self, name, in_sig, out_sig, block_type):
        self._decim = 1
        self._interp = 1
        self._block_type = block_type

        # Normalize the many Python ways of saying 'nothing' to '()'
        in_sig = in_sig or ()
        out_sig = out_sig or ()

        # A mapping names its ports: {"iq": numpy.complex64}
        what = "{} '{}'".format(type(self).__name__, name)
        in_sig, in_names = _split_signature(in_sig, what + ': in_sig')
        out_sig, out_names = _split_signature(out_sig, what + ': out_sig')

        # Backward compatibility: array of type strings -> py_io_signature
        self.__in_sig = _to_py_io_signature(in_sig)
        self.__out_sig = _to_py_io_signature(out_sig)

        gr_in_sig = self.__in_sig.gr_io_signature()
        gr_out_sig = self.__out_sig.gr_io_signature()

        # work() receives lists that know the names, unless it is a
        # gr.ports function, which gets each buffer as a parameter.
        self._gr_named_items = None
        if in_names or out_names:
            method = 'general_work' if block_type == gr.GW_BLOCK_GENERAL else 'work'
            if getattr(getattr(type(self), method, None), '__gr_ports__', None) is None:
                self._gr_named_items = (
                    _named_items_class(in_names, 'input', what + ': in_sig') if in_names else None,
                    _named_items_class(out_names, 'output', what + ': out_sig') if out_names else None)
        self._gr_port_names = (in_names or (None,) * gr_in_sig.min_streams(),
                               out_names or (None,) * gr_out_sig.min_streams())

        self.gateway = block_gateway(self, name, gr_in_sig, gr_out_sig)

        self.msg_handlers = {}

    def __getattr__(self, name):
        """
        Pass-through member requests to the C++ object.
        """
        if not hasattr(self, "gateway"):
            raise RuntimeError(
                "{0}: invalid state -- did you forget to call {0}.__init__ in "
                "a derived class?".format(self.__class__.__name__))
        return getattr(self.gateway, name)

    def to_basic_block(self):
        """
        Makes this block connectable by hier/top block python
        """
        return self.gateway.to_basic_block()

    def fixed_rate_noutput_to_ninput(self, noutput_items):
        return int((noutput_items * self._decim / self._interp) + self.gateway.history() - 1)

    def handle_forecast(self, noutput_items, ninputs):
        """
        This is the handler function for forecast calls from
        block_gateway in c++ across pybind11 wrappers
        """
        return self.forecast(noutput_items, ninputs)

        # return ninput_items_required

    def forecast(self, noutput_items, ninputs):
        """
        forecast is only called from a general block
        this is the default implementation
        """
        ninput_items_required = [0] * ninputs
        for i in range(ninputs):
            ninput_items_required[i] = noutput_items + \
                self.gateway.history() - 1

        return ninput_items_required

    def handle_general_work(self, noutput_items,
                            ninput_items,
                            input_items,
                            output_items):

        ninputs = len(input_items)
        noutputs = len(output_items)
        in_types = self.in_sig().port_types(ninputs)
        out_types = self.out_sig().port_types(noutputs)

        ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
        ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [
            ctypes.py_object, ctypes.c_char_p]

        if self._block_type != gr.GW_BLOCK_GENERAL:
            ii = [pointer_to_ndarray(
                ctypes.pythonapi.PyCapsule_GetPointer(input_items[i], None),
                in_types[i],
                self.fixed_rate_noutput_to_ninput(noutput_items)
            ) for i in range(ninputs)]
        else:
            ii = [pointer_to_ndarray(
                ctypes.pythonapi.PyCapsule_GetPointer(input_items[i], None),
                in_types[i],
                ninput_items[i]
            ) for i in range(ninputs)]

        oo = [pointer_to_ndarray(
            ctypes.pythonapi.PyCapsule_GetPointer(output_items[i], None),
            out_types[i],
            noutput_items
        ) for i in range(noutputs)]

        named = self._gr_named_items
        if named is not None:
            if named[0] is not None:
                ii = named[0](ii)
            if named[1] is not None:
                oo = named[1](oo)

        if self._block_type != gr.GW_BLOCK_GENERAL:
            r = self.work(ii, oo)
            self.consume_items(r)
        else:
            r = self.general_work(ii, oo)

        return r

    def general_work(self, *args, **kwargs):
        """general work to be overloaded in a derived class"""
        raise NotImplementedError("general work not implemented")

    def work(self, *args, **kwargs):
        """work to be overloaded in a derived class"""
        raise NotImplementedError("work not implemented")

    def start(self):
        return True

    def stop(self):
        return True

    def in_sig(self):
        return self.__in_sig

    def out_sig(self):
        return self.__out_sig

    def input_names(self):
        """
        The names of the input stream ports: a tuple with one entry per
        port, in port order, which is the name (str) or None for a port
        without name. Ports have names if in_sig was given as a mapping
        or if work is a gr.ports function. A signature with a variable
        number of ports has no names and gives one None per port that
        must be connected.
        """
        return self._gr_port_names[0]

    def output_names(self):
        """
        The names of the output stream ports; see input_names.
        """
        return self._gr_port_names[1]

    # blk.inputs[0].dtype, blk.outputs[0].vlen: the stream ports
    inputs = _stream_ports_attribute('input')
    outputs = _stream_ports_attribute('output')

    def set_msg_handler(self, which_port, handler_function):
        self.gateway.set_msg_handler_pybind(
            which_port, handler_function.__name__)
        # Save handler object in class so it's not garbage collected
        self.msg_handlers[which_port] = handler_function

    # TODO: Make gateway_block have an is-a instead of has-a relationship
    #  That way we don't have to wrap all these functions

    # def message_port_register_in(self, port_id):
    #     return self.gateway.message_port_register_in(port_id)

    # def message_port_register_out(self, port_id):
    #     return self.gateway.message_port_register_out(port_id)

    # def consume_each(self, how_many_items):
    #     return self.gateway.consume_each( how_many_items)

    # def consume(self, which_input, how_many_items):
    #     return self.gateway.consume(which_input, how_many_items)

    # def produce(self, which_output, how_many_items):
    #     return self.gateway.produce(which_output, how_many_items)


########################################################################
# Wrappers for the user to inherit from
########################################################################
class basic_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    general_work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may be left out if general_work is decorated with
    gr.ports, which takes the ports from the signature of general_work:
    positional parameters are the inputs, keyword-only parameters the
    output buffers to fill. gr.ports on work is an error here.
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET):
        _reject_ports(type(self).work, "{} '{}'".format(type(self).__name__, name))
        in_sig, out_sig = _block_signatures(self, 'basic_block', name, in_sig, out_sig, method='general_work')
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_GENERAL
                               )

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _reject_ports(cls.work, cls.__qualname__)

    def consume_items(self, nitems):
        pass


class sync_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'sync_block', name, in_sig, out_sig)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_SYNC
                               )
        self._decim = 1
        self._interp = 1

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(nitems)


class decim_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    decim is then passed by keyword: decim_block.__init__(self, name, decim=4).
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET, decim=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'decim_block', name, in_sig, out_sig, decim=decim)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM
                               )
        self._decim = decim
        self._interp = 1
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(int(nitems * self._decim))

    def forecast(self, noutput_items, ninputs):
        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]


class interp_block(gateway_block):
    """
    Args:
    name (str): block name

    in_sig (gr.py_io_signature): input port signature

    out_sig (gr.py_io_signature): output port signature

    For backward compatibility, a sequence of numpy type names is also
    accepted as an io signature.

    A signature may also be a mapping from port names to types, such as
    in_sig={"iq": numpy.complex64}. The order of the mapping is the
    order of the ports. The names are valid Python identifiers, and
    none may be an attribute of list (count, index, ...). Then
    work receives lists that also find a buffer by the name of its
    port (input_items.iq, input_items["iq"], besides input_items[0]),
    and connect accepts the name in place of the port number:
    tb.connect(src, (blk, "iq")). input_names() and output_names()
    return the names.

    in_sig and out_sig may be left out if work is decorated with
    gr.ports, which takes the ports from the signature of work.
    interp is then passed by keyword: interp_block.__init__(self, name, interp=4).
    """

    def __init__(self, name, in_sig=_UNSET, out_sig=_UNSET, interp=_UNSET):
        in_sig, out_sig = _block_signatures(self, 'interp_block', name, in_sig, out_sig, interp=interp)
        gateway_block.__init__(self,
                               name=name,
                               in_sig=in_sig,
                               out_sig=out_sig,
                               block_type=gr.GW_BLOCK_DECIM
                               )
        self._decim = 1
        self._interp = interp
        self.gateway.set_relative_rate(self._interp, self._decim)
        self.gateway.set_output_multiple(self._interp)

    def consume_items(self, nitems):
        if (nitems > 0):
            self.gateway.consume_each(int(nitems / self._interp))

    def forecast(self, noutput_items, ninputs):
        # print("{},{},{}".format(noutput_items, ninputs, [self.fixed_rate_noutput_to_ninput(noutput_items)  for ii in range(ninputs)]))

        return [self.fixed_rate_noutput_to_ninput(noutput_items) for ii in range(ninputs)]
